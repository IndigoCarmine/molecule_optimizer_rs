//! Collider model: very fast clash removal and energy evaluation for large
//! systems (10⁵ atoms and more), trading molecular-mechanics accuracy for
//! speed in the way game physics engines do.
//!
//! * **Atoms are soft spheres.** Two atoms closer than the sum of their
//!   contact radii (`radius_scale · r_vdw`, with a smaller radius for
//!   polar hydrogens so that hydrogen bonds are not counted as clashes)
//!   repel with `E = ½ k_rep (d₀ − r)²`. The energy is a finite quadratic
//!   in the penetration depth, so even badly overlapped starting
//!   structures stay well behaved. There is no attraction and no
//!   electrostatics.
//! * **Molecules are spring networks.** 1-2 and 1-3 (optionally 1-4)
//!   neighbors are joined by harmonic distance springs whose rest lengths
//!   are taken from the input coordinates, so no atom typing or parameter
//!   lookup is needed and the setup is O(N).
//! * **Broad phase, then narrow phase.** A uniform cell grid (counting
//!   sort, O(N)) finds candidate pairs; the list is buffered by a skin and
//!   rebuilt only when an atom moved more than half the skin. Atoms are
//!   stored in grid order and evaluated in `f32`.
//! * **Per-atom gather.** Each atom sums the forces on itself from a full
//!   neighbor list, in parallel, without locks or per-thread gradient
//!   buffers; the result does not depend on the number of threads.
//!
//! [`ColliderForceField`] implements [`ForceField`], so it works with every
//! minimizer; [`relax`] runs the FIRE minimizer ([`crate::optim::fire`])
//! until no clash remains. Absolute energies have no physical meaning.
//!
//! Periodic systems (an orthorhombic [`crate::core::UnitCell`] in
//! [`Molecule::cell`]) use the minimum-image convention for every distance,
//! springs included, so molecules may be split across the box boundary.
//!
//! ```no_run
//! use molecule_optimizer_rs::collider::{ColliderOptions, RelaxOptions, relax};
//! # fn main() -> molecule_optimizer_rs::Result<()> {
//! let mut mol = molecule_optimizer_rs::io::read_file("packed.pdb")?.remove(0);
//! let report = relax(&mut mol, &ColliderOptions::default(), &RelaxOptions::default())?;
//! println!("{report:?}");
//! # Ok(()) }
//! ```

pub mod grid;
pub mod kernel;
pub mod topology;

use crate::core::Molecule;
use crate::error::{Error, Result};
use crate::ff::ForceField;
use crate::optim::fire::{FireOptions, fire_impl};
use crate::optim::{IterationInfo, MinimizeStatus};
use grid::List;
use kernel::Soa;
use rayon::prelude::*;
use std::ops::ControlFlow;
use std::sync::Mutex;
use std::time::{Duration, Instant};
use topology::Topology;

/// Rest length of the 1-2 springs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BondRest {
    /// Bond lengths of the input coordinates.
    #[default]
    Input,
    /// Sum of the covalent radii (for inputs with distorted bonds); the
    /// 1-3 rest lengths keep the input angles.
    Covalent,
}

/// Options of the collider model.
#[derive(Debug, Clone, PartialEq)]
pub struct ColliderOptions {
    /// Contact radius = `radius_scale · r_vdw` (default 0.8).
    pub radius_scale: f64,
    /// van der Waals radius used for hydrogens bonded to N, O or S
    /// (before scaling); `None` = the element's radius. Default 0.6 Å, so
    /// that hydrogen bonds are not treated as clashes.
    pub polar_h_radius: Option<f64>,
    /// Repulsion force constant (kcal/mol/Å², default 100).
    pub k_repulsion: f64,
    /// 1-2 spring constant (default 500).
    pub k_bond: f64,
    /// 1-3 spring constant (default 100).
    pub k_angle: f64,
    /// 1-4 spring constant (default 0 = no 1-4 springs, torsions free).
    pub k_torsion: f64,
    /// Never let 1-4 neighbors repel each other (default `true`). 1-2 and
    /// 1-3 neighbors never repel.
    pub exclude_14: bool,
    /// Verlet buffer of the neighbor list (Å, default 0.5).
    pub skin: f64,
    pub bond_rest: BondRest,
    /// Atoms that must not move.
    pub fixed: Vec<usize>,
}

impl Default for ColliderOptions {
    fn default() -> Self {
        ColliderOptions {
            radius_scale: 0.8,
            polar_h_radius: Some(0.6),
            k_repulsion: 100.0,
            k_bond: 500.0,
            k_angle: 100.0,
            k_torsion: 0.0,
            exclude_14: true,
            skin: 0.5,
            bond_rest: BondRest::Input,
            fixed: Vec::new(),
        }
    }
}

/// Orthorhombic box lengths (zero when not periodic).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Periodic {
    pub len: [f64; 3],
}

impl Periodic {
    fn len_f32(&self) -> [f32; 3] {
        self.len.map(|l| l as f32)
    }
    fn inv_f32(&self) -> [f32; 3] {
        self.len
            .map(|l| if l > 0.0 { (1.0 / l) as f32 } else { 0.0 })
    }
}

/// A pair of atoms closer than their contact distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Clash {
    /// Original atom indices, `i < j`.
    pub i: usize,
    pub j: usize,
    pub distance: f64,
    /// Sum of the contact radii.
    pub contact: f64,
}

impl Clash {
    /// Penetration depth `contact − distance` (Å).
    pub fn overlap(&self) -> f64 {
        self.contact - self.distance
    }
}

/// Size of the model and of the current neighbor list.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColliderStats {
    pub atoms: usize,
    /// 1-2, 1-3 and 1-4 springs.
    pub springs: [usize; 3],
    /// Atom pairs in the neighbor list (each counted once).
    pub list_pairs: usize,
    pub list_builds: usize,
    pub grid: [usize; 3],
}

#[derive(Default)]
struct State {
    list: List,
    x: Vec<f32>,
    y: Vec<f32>,
    z: Vec<f32>,
    g: Vec<[f32; 3]>,
}

/// Atoms per parallel task of the kernel (fixed, so that the energy sum
/// does not depend on the number of threads).
const EVAL_CHUNK: usize = 1024;

/// Collider force field (see the [module documentation](self)).
pub struct ColliderForceField {
    topo: Topology,
    k_rep: f32,
    skin: f32,
    max_r: f32,
    pbc: Option<Periodic>,
    fixed: Vec<usize>,
    state: Mutex<State>,
}

impl std::fmt::Debug for ColliderForceField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ColliderForceField")
            .field("stats", &self.stats())
            .field("periodic", &self.pbc)
            .finish()
    }
}

impl ColliderForceField {
    /// Builds the model from the elements, bonds and coordinates of `mol`
    /// (and its cell, if any). O(N).
    pub fn new(mol: &Molecule, opts: &ColliderOptions) -> Result<Self> {
        let pbc = match &mol.cell {
            None => None,
            Some(c) if c.is_orthorhombic() => Some(Periodic { len: c.lengths() }),
            Some(_) => {
                return Err(Error::InvalidArgument(
                    "collider: only orthorhombic cells are supported".into(),
                ));
            }
        };
        let topo = topology::build(mol, opts, pbc.as_ref())?;
        let max_r = topo.radius.iter().copied().fold(0.0f32, f32::max);
        if let Some(p) = &pbc {
            let rc = 2.0 * max_r as f64 + opts.skin;
            let lmin = p.len[0].min(p.len[1]).min(p.len[2]);
            if 2.0 * rc >= lmin {
                return Err(Error::InvalidArgument(format!(
                    "collider: box ({lmin:.2} Å) must be longer than twice the list cutoff ({rc:.2} Å)"
                )));
            }
        }
        let n = topo.n;
        if let Some(&f) = opts.fixed.iter().find(|&&f| f >= n) {
            return Err(Error::InvalidArgument(format!(
                "collider: fixed atom {f} out of range"
            )));
        }
        let mut fixed = opts.fixed.clone();
        fixed.sort_unstable();
        fixed.dedup();
        Ok(ColliderForceField {
            topo,
            k_rep: opts.k_repulsion as f32,
            skin: opts.skin as f32,
            max_r,
            pbc,
            fixed,
            state: Mutex::new(State::default()),
        })
    }

    pub fn topology(&self) -> &Topology {
        &self.topo
    }

    /// Model and neighbor-list sizes.
    pub fn stats(&self) -> ColliderStats {
        let st = self.lock();
        ColliderStats {
            atoms: self.topo.n,
            springs: self.topo.spring_counts(),
            list_pairs: st.list.num_pairs(),
            list_builds: st.list.builds,
            grid: st.list.dims,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn check_len(&self, pos: &[f64]) {
        assert!(
            pos.len() >= 3 * self.topo.n,
            "collider: {} coordinates for {} atoms",
            pos.len(),
            self.topo.n
        );
    }

    /// Updates the sorted coordinates and rebuilds the list if needed.
    fn prepare(&self, st: &mut State, pos: &[f64], force: bool) {
        self.check_len(pos);
        let pos = &pos[..3 * self.topo.n];
        let b = self.pbc.unwrap_or_default();
        let State { list, x, y, z, .. } = st;
        let rebuild = force || !list.is_built() || {
            grid::gather(pos, &list.order, x, y, z);
            let h = 0.5 * self.skin;
            let m = if self.pbc.is_some() {
                grid::max_displacement2::<true>(list, x, y, z, &b)
            } else {
                grid::max_displacement2::<false>(list, x, y, z, &b)
            };
            m.is_nan() || m > h * h
        };
        if rebuild {
            if self.pbc.is_some() {
                grid::build::<true>(pos, &self.topo, self.skin, self.max_r, &b, list, x, y, z);
            } else {
                grid::build::<false>(pos, &self.topo, self.skin, self.max_r, &b, list, x, y, z);
            }
        }
    }

    /// Rebuilds the neighbor list for `pos` now.
    pub fn rebuild(&self, pos: &[f64]) {
        let mut st = self.lock();
        self.prepare(&mut st, pos, true);
    }

    fn soa<'a>(&self, list: &'a List, x: &'a [f32], y: &'a [f32], z: &'a [f32]) -> Soa<'a> {
        let b = self.pbc.unwrap_or_default();
        Soa {
            x,
            y,
            z,
            r: &list.r,
            nb_off: &list.nb_off,
            nb_j: &list.nb_j,
            sp_off: &list.sp_off,
            sp_j: &list.sp_j,
            sp_r0: &list.sp_r0,
            sp_k: &list.sp_k,
            k_rep: self.k_rep,
            len: b.len_f32(),
            inv: b.inv_f32(),
        }
    }

    /// (repulsion, spring) energies, and the gradient if `G`.
    fn eval<const G: bool>(&self, pos: &[f64], grad: &mut [f64]) -> (f64, f64) {
        let n = self.topo.n;
        let mut st = self.lock();
        self.prepare(&mut st, pos, false);
        let State { list, x, y, z, g } = &mut *st;
        let soa = self.soa(list, x, y, z);
        let periodic = self.pbc.is_some();
        let parts: Vec<(f64, f64)> = if G {
            g.resize(n, [0.0; 3]);
            g.par_chunks_mut(EVAL_CHUNK)
                .enumerate()
                .map(|(c, gc)| {
                    let (s, k) = (c * EVAL_CHUNK, gc.len());
                    if periodic {
                        kernel::eval_range::<true, true>(&soa, s, k, gc)
                    } else {
                        kernel::eval_range::<false, true>(&soa, s, k, gc)
                    }
                })
                .collect()
        } else {
            (0..n.div_ceil(EVAL_CHUNK))
                .into_par_iter()
                .map(|c| {
                    let s = c * EVAL_CHUNK;
                    let k = EVAL_CHUNK.min(n - s);
                    if periodic {
                        kernel::eval_range::<true, false>(&soa, s, k, &mut [])
                    } else {
                        kernel::eval_range::<false, false>(&soa, s, k, &mut [])
                    }
                })
                .collect()
        };
        if G {
            let rank = &list.rank;
            let g: &[[f32; 3]] = g;
            grad[..3 * n]
                .par_chunks_mut(3 * 1024)
                .enumerate()
                .for_each(|(c, out)| {
                    for (k, o) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                        let s = rank[c * 1024 + k] as usize;
                        o[0] = g[s][0] as f64;
                        o[1] = g[s][1] as f64;
                        o[2] = g[s][2] as f64;
                    }
                });
            for &f in &self.fixed {
                grad[3 * f..3 * f + 3].fill(0.0);
            }
        }
        let (mut er, mut es) = (0.0, 0.0);
        for (a, b) in parts {
            er += a;
            es += b;
        }
        (er, es)
    }

    /// Every pair of atoms closer than their contact distance.
    pub fn clashes(&self, pos: &[f64]) -> Vec<Clash> {
        let mut st = self.lock();
        self.prepare(&mut st, pos, false);
        let State { list, x, y, z, .. } = &*st;
        let soa = self.soa(list, x, y, z);
        let per: Vec<Vec<Clash>> = (0..self.topo.n.div_ceil(EVAL_CHUNK))
            .into_par_iter()
            .map(|c| {
                let mut out = Vec::new();
                let r = c * EVAL_CHUNK..((c + 1) * EVAL_CHUNK).min(self.topo.n);
                for i in r {
                    pairs_in_contact(&soa, i, self.pbc.is_some(), |j, dist, d0| {
                        let (a, b) = (list.order[i] as usize, list.order[j] as usize);
                        if a < b {
                            out.push(Clash {
                                i: a,
                                j: b,
                                distance: dist as f64,
                                contact: d0 as f64,
                            });
                        }
                    });
                }
                out
            })
            .collect();
        let mut out: Vec<Clash> = per.into_iter().flatten().collect();
        out.sort_by_key(|c| (c.i, c.j));
        out
    }

    /// Number of clashing pairs and the largest penetration depth (Å, 0
    /// without clashes).
    pub fn max_overlap(&self, pos: &[f64]) -> (usize, f64) {
        let mut st = self.lock();
        self.prepare(&mut st, pos, false);
        let State { list, x, y, z, .. } = &*st;
        let soa = self.soa(list, x, y, z);
        let periodic = self.pbc.is_some();
        let (count, max) = (0..self.topo.n.div_ceil(EVAL_CHUNK))
            .into_par_iter()
            .map(|c| {
                let (mut cnt, mut m) = (0usize, 0.0f32);
                for i in c * EVAL_CHUNK..((c + 1) * EVAL_CHUNK).min(self.topo.n) {
                    pairs_in_contact(&soa, i, periodic, |_, dist, d0| {
                        cnt += 1;
                        m = m.max(d0 - dist);
                    });
                }
                (cnt, m)
            })
            .reduce(|| (0, 0.0), |a, b| (a.0 + b.0, a.1.max(b.1)));
        (count / 2, max as f64)
    }
}

/// Calls `f(j, distance, contact)` for every list partner of sorted atom
/// `i` closer than the contact distance.
fn pairs_in_contact(s: &Soa<'_>, i: usize, periodic: bool, mut f: impl FnMut(usize, f32, f32)) {
    for p in s.nb_off[i] as usize..s.nb_off[i + 1] as usize {
        let j = s.nb_j[p] as usize;
        let (dx, dy, dz) = if periodic {
            (
                grid::min_image::<true>(s.x[i] - s.x[j], s.len[0], s.inv[0]),
                grid::min_image::<true>(s.y[i] - s.y[j], s.len[1], s.inv[1]),
                grid::min_image::<true>(s.z[i] - s.z[j], s.len[2], s.inv[2]),
            )
        } else {
            (s.x[i] - s.x[j], s.y[i] - s.y[j], s.z[i] - s.z[j])
        };
        let r2 = dx * dx + dy * dy + dz * dz;
        let d0 = s.r[i] + s.r[j];
        if r2 < d0 * d0 {
            f(j, r2.sqrt(), d0);
        }
    }
}

impl ForceField for ColliderForceField {
    fn num_points(&self) -> usize {
        self.topo.n
    }
    fn energy(&self, pos: &[f64]) -> f64 {
        let (a, b) = self.eval::<false>(pos, &mut []);
        a + b
    }
    fn energy_grad(&self, pos: &[f64], grad: &mut [f64]) -> f64 {
        let (a, b) = self.eval::<true>(pos, grad);
        a + b
    }
    fn energy_breakdown(&self, pos: &[f64]) -> Vec<(String, f64)> {
        let (rep, _) = self.eval::<false>(pos, &mut []);
        let t = &self.topo;
        let b = self.pbc.unwrap_or_default();
        let mut e = [0.0f64; 3];
        for i in 0..t.n {
            for p in t.springs_of(i) {
                let j = t.spring_j[p] as usize;
                let mut d = [0.0f64; 3];
                for k in 0..3 {
                    d[k] = pos[3 * i + k] - pos[3 * j + k];
                    if self.pbc.is_some() {
                        d[k] -= b.len[k] * (d[k] / b.len[k]).round();
                    }
                }
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let dr = r - t.spring_r0[p] as f64;
                e[t.spring_kind[p] as usize] += 0.25 * t.spring_k[p] as f64 * dr * dr;
            }
        }
        vec![
            ("Repulsion".to_string(), rep),
            ("Bond".to_string(), e[0]),
            ("Angle".to_string(), e[1]),
            ("Torsion".to_string(), e[2]),
        ]
    }
    fn fixed_points(&self) -> &[usize] {
        &self.fixed
    }
}

// ---------------------------------------------------------------------------
// relax
// ---------------------------------------------------------------------------

/// Options of [`relax`].
#[derive(Debug, Clone)]
pub struct RelaxOptions {
    pub fire: FireOptions,
    /// Stop once the largest penetration depth is below this (Å, default
    /// 0.05). `0` = run FIRE to force convergence.
    pub overlap_tol: f64,
    /// Check the overlap every this many FIRE steps (default 10).
    pub check_every: usize,
}

impl Default for RelaxOptions {
    fn default() -> Self {
        RelaxOptions {
            fire: FireOptions {
                max_iters: 5000,
                force_tol: 1e-2,
                ..FireOptions::default()
            },
            overlap_tol: 0.05,
            check_every: 10,
        }
    }
}

/// Why [`relax`] stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelaxStatus {
    /// Largest overlap below [`RelaxOptions::overlap_tol`].
    Resolved,
    /// FIRE force convergence.
    Converged,
    MaxIterations,
}

/// Outcome of [`relax`].
#[derive(Debug, Clone)]
pub struct RelaxReport {
    pub status: RelaxStatus,
    pub iterations: usize,
    pub energy_before: f64,
    pub energy: f64,
    pub clashes_before: usize,
    pub max_overlap_before: f64,
    pub clashes_after: usize,
    pub max_overlap_after: f64,
    /// Model setup (zero for [`relax_with`]).
    pub build_time: Duration,
    pub relax_time: Duration,
}

/// Removes the clashes of `mol` (coordinates updated in place).
pub fn relax(
    mol: &mut Molecule,
    opts: &ColliderOptions,
    ropts: &RelaxOptions,
) -> Result<RelaxReport> {
    let t = Instant::now();
    let ff = ColliderForceField::new(mol, opts)?;
    let build_time = t.elapsed();
    let mut pos = mol.flat_coords();
    let mut rep = relax_with(&ff, &mut pos, ropts);
    mol.set_flat_coords(&pos);
    rep.build_time = build_time;
    Ok(rep)
}

/// Runs FIRE on `ff` from `pos` (updated in place) until the largest
/// overlap is below the tolerance or FIRE stops.
pub fn relax_with(ff: &ColliderForceField, pos: &mut [f64], ropts: &RelaxOptions) -> RelaxReport {
    let t = Instant::now();
    let energy_before = ff.energy(pos);
    let (clashes_before, max_overlap_before) = ff.max_overlap(pos);
    let every = ropts.check_every.max(1);
    let tol = ropts.overlap_tol;
    let mut resolved = tol > 0.0 && max_overlap_before < tol;
    let mut iterations = 0;
    let mut status = RelaxStatus::Resolved;
    if !resolved {
        let mut obs = |info: &IterationInfo<'_>| {
            if tol > 0.0 && info.iteration.is_multiple_of(every) && ff.max_overlap(info.pos).1 < tol
            {
                resolved = true;
                return ControlFlow::Break(());
            }
            ControlFlow::Continue(())
        };
        let r = fire_impl(ff, pos, &ropts.fire, false, &mut obs);
        iterations = r.iterations;
        status = match r.status {
            MinimizeStatus::Cancelled => RelaxStatus::Resolved,
            MinimizeStatus::Converged => RelaxStatus::Converged,
            MinimizeStatus::MaxIterations => RelaxStatus::MaxIterations,
        };
    }
    let (clashes_after, max_overlap_after) = ff.max_overlap(pos);
    if status != RelaxStatus::Resolved && tol > 0.0 && max_overlap_after < tol {
        status = RelaxStatus::Resolved;
    }
    RelaxReport {
        status,
        iterations,
        energy_before,
        energy: ff.energy(pos),
        clashes_before,
        max_overlap_before,
        clashes_after,
        max_overlap_after,
        build_time: Duration::ZERO,
        relax_time: t.elapsed(),
    }
}
