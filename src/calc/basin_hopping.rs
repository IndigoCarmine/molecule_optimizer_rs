//! Basin hopping (Monte Carlo minimization): many independent Markov chains,
//! each repeating *move → minimize → Metropolis test* on the minimized
//! energies. Works for the conformers of one molecule and for complexes.
//!
//! # Moves
//!
//! * **torsion**: one to three rotatable bonds get a random angle;
//! * **ring**: the non-aromatic atoms of one ring system are displaced at
//!   random, their substituents move along;
//! * **molecule** (two or more fragments): one fragment is rotated and
//!   shifted.
//!
//! A step is rejected without a Metropolis test if its minimization fails, if
//! a stereocentre or a double bond changed its configuration or if a fragment
//! left the complex. Mirror-image conformers of achiral molecules have the
//! same energy; a chain keeps one of them, so that the result can contain one
//! or both.
//!
//! # CPU and GPU
//!
//! [`basin_hopping`] runs the chains in parallel on the CPU with any force
//! field. `basin_hopping_gpu` (feature `gpu`) runs whole chains on the GPU,
//! moves and tests included, for UFF, MMFF and GAFF. Both use the same moves
//! and random numbers, but the paths separate through the `f32` arithmetic of
//! the GPU, so that they agree statistically and in the minima, not step by
//! step. The minima returned are always finished and evaluated on the CPU in
//! `f64`.
//!
//! # Constraints
//!
//! Constraints, fixed atoms ([`BasinHoppingOptions::constraints`]) and custom
//! torsions in the force field work on both. Structures that differ by a
//! rotation or shift count as duplicates also when atoms are tied to a place.
//!
//! The temperature only steers the search. The minima are not a Boltzmann
//! ensemble.

use super::assembly::{extract_molecule, mat_vec, random_in_ball, random_rotation};
use super::conformer::{ConformerGenerator, RandomTorsionGenerator, rmsd, rmsd_atoms};
use super::{SharedBuilder, to_flat, to_points};
use crate::core::geometry::{
    V3, add, centroid, cross, dist, dot, normalize, rotate_about_axis, scale, sub,
};
use crate::core::{BondOrder, Molecule};
use crate::distgeom::{EmbedParams, EtkdgGenerator};
use crate::error::{Error, Result};
#[cfg(feature = "gpu")]
use crate::fast::{
    FastBuilder, FastForceField,
    aggregate::{AggregateOptions, AggregateResult},
    gpu::{Aggregate, GpuMinimizer, run_chains},
};
use crate::ff::{Constraint, ForceField, ForceFieldBuilder, Warning};
use crate::optim::{self, IterationInfo, MinimizeOptions, MinimizeStatus};
use crate::tasks::{Engine, JobContext, JobHandle};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::ops::ControlFlow;
use std::sync::Arc;

/// Gas constant, kcal/mol/K.
pub(crate) const GAS_CONSTANT: f64 = 1.987_204_259e-3;
/// Moves drawn until one has no overlapping atoms; the last is used as is.
pub(crate) const MAX_DRAWS: u32 = 8;
/// Atoms closer than this (Å) overlap.
pub(crate) const MIN_DISTANCE: f64 = 0.7;
/// Random numbers reserved per draw.
pub(crate) const DRAW_STRIDE: u32 = 65536;
/// Number of the random numbers of the Metropolis test.
pub(crate) const ACCEPT_DRAW: u32 = u32::MAX;
/// Energies (kcal/mol) closer than this count as one minimum in the list of
/// a chain, whose structures are only roughly minimized.
pub(crate) const SAME_ENERGY: f64 = 0.01;

/// Starting structures of the chains.
#[derive(Debug, Clone)]
pub enum HoppingStart {
    /// The input coordinates, for every chain.
    Input,
    /// ETKDG conformers. With several fragments every fragment gets its own
    /// conformers and the fragments are placed at random. The chains share
    /// `num_conformers` of them. Reproducible only with a `random_seed` in
    /// `params`.
    Etkdg {
        params: EmbedParams,
        num_conformers: usize,
    },
    /// The fragments of the input as rigid bodies, placed at random (for one
    /// fragment the same as `Input`).
    RandomPlacement,
}

/// Relative frequency and size of the moves. Moves a molecule has no use for
/// are left out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoveSet {
    /// Relative frequency of torsion moves.
    pub torsion: f64,
    /// Relative frequency of ring moves.
    pub ring: f64,
    /// Relative frequency of rigid moves of one fragment.
    pub molecule: f64,
    /// Largest number of bonds rotated in one torsion move.
    pub max_torsions: usize,
    /// Largest displacement of a ring atom along each axis (Å).
    pub ring_displacement: f64,
    /// Largest shift of a fragment along each axis (Å).
    pub shift: f64,
    /// Largest rotation of a fragment (radians).
    pub rotation: f64,
}

impl Default for MoveSet {
    fn default() -> Self {
        MoveSet {
            torsion: 1.0,
            ring: 0.5,
            molecule: 1.0,
            max_torsions: 3,
            ring_displacement: 1.5,
            shift: 2.5,
            rotation: std::f64::consts::PI,
        }
    }
}

/// Options of [`basin_hopping`].
#[derive(Debug, Clone)]
pub struct BasinHoppingOptions {
    /// Independent chains. The GPU needs hundreds of them to be busy.
    pub num_chains: usize,
    /// Moves per chain (after the minimization of the start). On the GPU this
    /// is the average: all chains keep running until together they made this
    /// many, and a few more.
    pub num_hops: usize,
    /// Temperature (K) of the Metropolis test.
    pub temperature: f64,
    pub seed: u64,
    pub start: HoppingStart,
    pub moves: MoveSet,
    /// Constraints and fixed atoms, part of the force field in all
    /// minimizations: the energies, those of the Metropolis test and of the
    /// minima included, contain the constraint terms. No move displaces a
    /// fixed atom, and fragments with a fixed atom or a position constraint
    /// start at their input coordinates whatever `start` says.
    pub constraints: Vec<Constraint>,
    /// Convergence of the minimizations within the chains: largest gradient
    /// component (kcal/mol/Å).
    pub hop_grad_tol: f64,
    /// Iteration limit of these minimizations; a step that hits it is rejected.
    pub hop_max_iters: usize,
    /// Lowest minima every chain hands over (with distinct energies).
    pub keep_per_chain: usize,
    /// Largest distance (Å) of the centroid of a fragment from that of the
    /// complex. `None`: twice the radius of a dense packing.
    pub max_radius: Option<f64>,
    /// Final minimization of the minima returned.
    pub minimize: MinimizeOptions,
    /// Keep minima within this window above the lowest (kcal/mol).
    pub energy_window: f64,
    /// Duplicates differ by less than this energy (kcal/mol) ...
    pub energy_tolerance: f64,
    /// ... and this RMSD (Å) of the heavy atoms. For complexes: RMS difference
    /// of the sorted interatomic distances, so that structures that only
    /// differ in the numbering of equal molecules, or are mirror images, are
    /// duplicates.
    pub rmsd_threshold: f64,
    /// Maximum number of minima to return.
    pub max_minima: usize,
}

impl Default for BasinHoppingOptions {
    fn default() -> Self {
        BasinHoppingOptions {
            num_chains: 256,
            num_hops: 100,
            temperature: 400.0,
            seed: 0xba51_4409,
            start: HoppingStart::Input,
            moves: MoveSet::default(),
            constraints: Vec::new(),
            hop_grad_tol: 0.05,
            hop_max_iters: 1000,
            keep_per_chain: 8,
            max_radius: None,
            minimize: MinimizeOptions {
                max_iters: 2000,
                ..Default::default()
            },
            energy_window: 10.0,
            energy_tolerance: 0.01,
            rmsd_threshold: 0.125,
            max_minima: 100,
        }
    }
}

/// A minimum found by [`basin_hopping`].
#[derive(Debug, Clone, PartialEq)]
pub struct BasinMinimum {
    pub coords: Vec<V3>,
    pub energy: f64,
    /// Chain it came from.
    pub chain: usize,
    pub status: MinimizeStatus,
}

/// Result of [`basin_hopping`].
#[derive(Debug, Clone, Default)]
pub struct BasinHoppingResult {
    /// Distinct minima, lowest first.
    pub minima: Vec<BasinMinimum>,
    /// Lowest energy of every chain (before the final minimization; infinite
    /// if a chain found nothing).
    pub chain_best: Vec<f64>,
    /// Moves made, all chains together.
    pub hops: usize,
    /// Moves accepted.
    pub accepted: usize,
    /// Moves rejected because the configuration changed or a fragment left.
    pub rejected_structure: usize,
    /// Moves rejected because the minimization failed.
    pub rejected_failed: usize,
    pub cancelled: bool,
    /// Atoms and terms the force field left out ([`crate::ff::warning`]).
    pub warnings: Vec<Warning>,
}

impl BasinHoppingResult {
    pub fn global_minimum(&self) -> Option<&BasinMinimum> {
        self.minima.first()
    }
}

/// Snapshot of a running search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BasinHoppingSnapshot {
    /// Moves made so far.
    pub hops: usize,
    pub total: usize,
    /// Lowest (roughly minimized) energy so far.
    pub best_energy: f64,
}

type Ctx = JobContext<BasinHoppingSnapshot>;

/// Counters of one chain.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Counts {
    pub hops: usize,
    pub accepted: usize,
    pub structure: usize,
    pub failed: usize,
}

/// What a chain hands over: its lowest minima and counters.
pub(crate) struct Chain {
    pub pool: Vec<(f64, Vec<V3>)>,
    pub counts: Counts,
}

// ---------------------------------------------------------------------------
// moves (the shader `hopping.wgsl` follows this code line by line)
// ---------------------------------------------------------------------------

/// Four random words for a counter (PCG4D, Jarzynski & Olano 2020).
pub(crate) fn random4(key: [u32; 4]) -> [u32; 4] {
    let mut v = key.map(|x| x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223));
    let mix = |v: &mut [u32; 4]| {
        v[0] = v[0].wrapping_add(v[1].wrapping_mul(v[3]));
        v[1] = v[1].wrapping_add(v[2].wrapping_mul(v[0]));
        v[2] = v[2].wrapping_add(v[0].wrapping_mul(v[1]));
        v[3] = v[3].wrapping_add(v[1].wrapping_mul(v[2]));
    };
    mix(&mut v);
    v = v.map(|x| x ^ (x >> 16));
    mix(&mut v);
    v
}

/// Random numbers of one step of one chain.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Draws {
    pub seed: u32,
    pub chain: u32,
    pub hop: u32,
}

impl Draws {
    /// Uniform in [0, 1), exact in `f32`.
    pub fn uniform(&self, k: u32) -> [f64; 4] {
        random4([self.seed, self.chain, self.hop, k])
            .map(|x| f64::from(x >> 8) / f64::from(1u32 << 24))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Torsion {
    pub axis: [usize; 2],
    /// Atoms that move (the smaller side).
    pub side: Vec<usize>,
}

/// Everything about a molecule the moves and tests need.
#[derive(Debug, Clone)]
pub(crate) struct Moves {
    pub set: MoveSet,
    /// Upper ends of the ranges of torsion and ring moves in [0, 1).
    pub split: [f64; 2],
    pub torsions: Vec<Torsion>,
    /// Per ring system: (atom, number of the displacement it follows).
    pub rings: Vec<Vec<(usize, u32)>>,
    /// Atoms of every fragment.
    pub fragments: Vec<Vec<usize>>,
    /// Fragments that rigid moves can displace; the others, behind them, have
    /// a fixed atom.
    pub num_movable: usize,
    /// There are fixed atoms or position constraints.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub anchored: bool,
    /// Four atoms: the sign of (b-a)·((c-a)×(d-a)) must not change.
    pub centres: Vec<[usize; 4]>,
    /// Four atoms: the side (cis/trans) must not change.
    pub double_bonds: Vec<[usize; 4]>,
    pub max_radius: f64,
}

impl Moves {
    pub fn new(mol: &Molecule, opts: &BasinHoppingOptions) -> Result<Moves> {
        let mut mol = mol.clone();
        let n = mol.num_atoms();
        let mut fixed = vec![false; n];
        for c in &opts.constraints {
            if let Some(a) = c.atoms().into_iter().find(|&a| a >= n) {
                return Err(Error::InvalidArgument(format!(
                    "basin hopping: constraint on atom {a} of {n}"
                )));
            }
            if let Constraint::Fixed { i } = *c {
                fixed[i] = true;
            }
        }
        let rests = |atoms: &[usize]| atoms.iter().any(|&a| fixed[a]);
        let ri = mol.rings().clone();
        let single_element_end = |a: usize, b: usize| {
            // methyl, ammonium, CF3, ...: a rotation changes nothing
            let mut o = mol.neighbors(a).filter(|&x| x != b);
            let e = o.next().map(|x| mol.atom(x).atomic_num);
            mol.degree(a) == 4
                && mol
                    .neighbors(a)
                    .filter(|&x| x != b)
                    .all(|x| mol.degree(x) == 1 && Some(mol.atom(x).atomic_num) == e)
        };
        let bonds = RandomTorsionGenerator::rotatable_bonds(&mut mol.clone());
        let torsions: Vec<Torsion> = bonds
            .into_iter()
            .filter(|&(a, b)| !single_element_end(a, b) && !single_element_end(b, a))
            .filter_map(|(a, b)| {
                let (sa, sb) = (mol.fragment_side(a, b)?, mol.fragment_side(b, a)?);
                let mut sides = if sa.len() < sb.len() {
                    [sa, sb]
                } else {
                    [sb, sa]
                };
                for s in &mut sides {
                    s.retain(|&x| x != a && x != b);
                }
                let side = sides.into_iter().find(|s| !rests(s))?;
                Some(Torsion { axis: [a, b], side })
            })
            .collect();

        // ring systems: rings that share atoms
        let mut system: Vec<usize> = (0..ri.num_rings()).collect();
        for a in 0..n {
            if let Some((&first, rest)) = ri.atom_ring_ids(a).split_first() {
                for &r in rest {
                    let (x, y) = (system[first], system[r]);
                    system.iter_mut().filter(|s| **s == y).for_each(|s| *s = x);
                }
            }
        }
        let mut rings = Vec::new();
        for s in 0..ri.num_rings() {
            let members: Vec<usize> = (0..ri.num_rings()).filter(|&r| system[r] == s).collect();
            // saturated atoms in rings of four or more make a system flexible
            let loose = |a: usize| {
                let at = mol.atom(a);
                !at.is_aromatic
                    && mol
                        .atom_bonds(a)
                        .iter()
                        .all(|&(_, b)| mol.bond(b).order == BondOrder::Single)
            };
            let flexible = members.iter().any(|&r| {
                let ring = &ri.atom_rings[r];
                ring.len() > 3 && ring.iter().filter(|&&a| loose(a)).count() > 1
            });
            if !flexible {
                continue;
            }
            let mut inside = vec![false; n];
            for &r in &members {
                ri.atom_rings[r].iter().for_each(|&a| inside[a] = true);
            }
            let mut list = Vec::new();
            for a in (0..n).filter(|&a| inside[a] && !mol.atom(a).is_aromatic && !fixed[a]) {
                let k = u32::try_from(a).unwrap();
                list.push((a, k));
                // the substituents, however large, follow their ring atom
                let mut seen = vec![false; n];
                let mut stack = vec![a];
                while let Some(x) = stack.pop() {
                    for y in mol.neighbors(x) {
                        if !inside[y] && !seen[y] {
                            seen[y] = true;
                            list.push((y, k));
                            stack.push(y);
                        }
                    }
                }
            }
            list.retain(|&(a, _)| !fixed[a]);
            if !list.is_empty() {
                rings.push(list);
            }
        }
        let mut fragments = mol.fragments();
        fragments.iter_mut().for_each(|f| f.sort_unstable());
        fragments.sort_by_key(|f| rests(f));
        let num_movable = fragments.partition_point(|f| !rests(f));

        let centres = (0..n)
            .filter_map(|i| {
                let nb: Vec<usize> = mol.neighbors(i).collect();
                let h = nb.iter().filter(|&&x| mol.atom(x).atomic_num == 1).count();
                match (nb.len(), mol.atom(i).atomic_num) {
                    (4, 6 | 7 | 14 | 15 | 16 | 32 | 33 | 34) if h < 2 => {
                        Some([nb[3], nb[0], nb[1], nb[2]])
                    }
                    (3, 15 | 16 | 33 | 34) if h < 2 => Some([i, nb[0], nb[1], nb[2]]),
                    _ => None,
                }
            })
            .collect();
        let doubles = |a: usize| {
            mol.atom_bonds(a)
                .iter()
                .filter(|&&(_, b)| mol.bond(b).order == BondOrder::Double)
                .count()
        };
        let double_bonds = (0..mol.num_bonds())
            .filter_map(|b| {
                let bd = mol.bond(b);
                let (x, y) = (bd.begin, bd.end);
                if bd.order != BondOrder::Double
                    || bd.is_aromatic
                    || (ri.is_bond_in_ring(b) && ri.min_bond_ring_size(b) < 8)
                    || doubles(x) != 1
                    || doubles(y) != 1
                {
                    return None;
                }
                let p = mol.neighbors(x).find(|&k| k != y)?;
                let q = mol.neighbors(y).find(|&k| k != x)?;
                Some([p, x, y, q])
            })
            .collect();

        let set = opts.moves;
        let w = [
            if torsions.is_empty() || set.max_torsions == 0 {
                0.0
            } else {
                set.torsion
            },
            if rings.is_empty() { 0.0 } else { set.ring },
            if fragments.len() < 2 || num_movable == 0 {
                0.0
            } else {
                set.molecule
            },
        ];
        let sum: f64 = w.iter().sum();
        if w.iter().any(|x| !x.is_finite() || *x < 0.0) || sum <= 0.0 {
            return Err(Error::InvalidArgument(
                "basin hopping: the molecule has nothing to move (no rotatable bond, flexible \
                 ring or second fragment), or its moves are switched off"
                    .into(),
            ));
        }
        Ok(Moves {
            split: [
                w[0] / sum,
                if w[2] > 0.0 { (w[0] + w[1]) / sum } else { 1.0 },
            ],
            set,
            torsions,
            rings,
            max_radius: opts
                .max_radius
                .unwrap_or_else(|| 2.0 * packing_radius(&fragments, &mol.coords)),
            fragments,
            num_movable,
            anchored: opts.constraints.iter().any(anchors),
            centres,
            double_bonds,
        })
    }

    /// A move of `cur` into `x`.
    pub fn propose(&self, cur: &[V3], d: &Draws, x: &mut [V3]) {
        for draw in 0..MAX_DRAWS {
            x.copy_from_slice(cur);
            let k = draw * DRAW_STRIDE;
            let r = d.uniform(k);
            let pick = |u: f64, n: usize| ((u * n as f64) as usize).min(n - 1);
            if r[0] < self.split[0] {
                for t in 0..=pick(r[1], self.set.max_torsions) {
                    let q = d.uniform(k + 1 + t as u32);
                    let t = &self.torsions[pick(q[0], self.torsions.len())];
                    let angle = (2.0 * q[1] - 1.0) * std::f64::consts::PI;
                    let (o, axis) = (x[t.axis[0]], sub(x[t.axis[1]], x[t.axis[0]]));
                    for &a in &t.side {
                        x[a] = rotate_about_axis(x[a], o, axis, angle);
                    }
                }
            } else if r[0] < self.split[1] {
                for &(a, f) in &self.rings[pick(r[1], self.rings.len())] {
                    let u = d.uniform(k + 1 + f);
                    let v = [u[0], u[1], u[2]].map(|u| 2.0 * u - 1.0);
                    x[a] = add(x[a], scale(v, self.set.ring_displacement));
                }
            } else {
                let f = &self.fragments[pick(r[1], self.num_movable)];
                let (q, s) = (d.uniform(k + 1), d.uniform(k + 2));
                let z = 2.0 * q[0] - 1.0;
                let (sn, cs) = (2.0 * std::f64::consts::PI * q[1]).sin_cos();
                let w = (1.0 - z * z).max(0.0).sqrt();
                let angle = q[2] * self.set.rotation;
                let c = average(x, f);
                let v = [s[0], s[1], s[2]].map(|u| 2.0 * u - 1.0);
                for &a in f {
                    let p = rotate_about_axis(x[a], c, [w * cs, w * sn, z], angle);
                    x[a] = add(p, scale(v, self.set.shift));
                }
            }
            let clash = (0..x.len()).any(|i| (0..i).any(|j| dist(x[i], x[j]) < MIN_DISTANCE));
            if !clash {
                break;
            }
        }
    }

    /// `true` if `x` has the configuration of `cur` and is still together.
    pub fn intact(&self, cur: &[V3], x: &[V3]) -> bool {
        let vol = |p: &[V3], q: &[usize; 4]| {
            let v = |k: usize| sub(p[q[k]], p[q[0]]);
            dot(v(1), cross(v(2), v(3)))
        };
        let side = |p: &[V3], q: &[usize; 4]| {
            let ax = normalize(sub(p[q[2]], p[q[1]]));
            let u = sub(p[q[0]], p[q[1]]);
            let w = sub(p[q[3]], p[q[2]]);
            dot(u, w) - dot(u, ax) * dot(w, ax)
        };
        let c = centroid(x);
        self.centres
            .iter()
            .all(|q| (vol(cur, q) > 0.0) == (vol(x, q) > 0.0))
            && self
                .double_bonds
                .iter()
                .all(|q| (side(cur, q) > 0.0) == (side(x, q) > 0.0))
            && (self.fragments.len() < 2
                || self
                    .fragments
                    .iter()
                    .all(|f| dist(average(x, f), c) <= self.max_radius))
    }
}

/// Whether a constraint ties its atom to a place.
fn anchors(c: &Constraint) -> bool {
    matches!(c, Constraint::Fixed { .. } | Constraint::Position { .. })
}

fn average(x: &[V3], atoms: &[usize]) -> V3 {
    let s = atoms.iter().fold([0.0; 3], |s, &a| add(s, x[a]));
    scale(s, 1.0 / atoms.len() as f64)
}

/// Radius of a sphere that holds all fragments, densely packed.
fn packing_radius(fragments: &[Vec<usize>], x: &[V3]) -> f64 {
    let v: f64 = fragments
        .iter()
        .map(|f| {
            let c = average(x, f);
            let r = f.iter().map(|&a| dist(x[a], c)).fold(0.0, f64::max);
            (r + 1.5).powi(3)
        })
        .sum();
    v.cbrt()
}

/// The Metropolis test.
pub(crate) fn accept(de: f64, u: f64, kt: f64) -> bool {
    de <= 0.0 || u < (-de / kt).exp()
}

/// Adds a minimum to the `keep` lowest ones of a chain.
fn record(pool: &mut Vec<(f64, Vec<V3>)>, keep: usize, e: f64, x: &[V3]) {
    if let Some(p) = pool.iter_mut().find(|p| (p.0 - e).abs() < SAME_ENERGY) {
        if e < p.0 {
            *p = (e, x.to_vec());
        }
    } else if pool.len() < keep {
        pool.push((e, x.to_vec()));
    } else if let Some(p) = pool.iter_mut().max_by(|a, b| a.0.total_cmp(&b.0)) {
        if e < p.0 {
            *p = (e, x.to_vec());
        }
    }
}

// ---------------------------------------------------------------------------
// common parts of the CPU and the GPU search
// ---------------------------------------------------------------------------

/// Checked input: tables of the moves and the starts of all chains.
pub(crate) fn prepare(mol: &Molecule, opts: &BasinHoppingOptions) -> Result<(Moves, Vec<Vec<V3>>)> {
    let bad = |m: &str| Err(Error::InvalidArgument(format!("basin hopping: {m}")));
    if mol.num_atoms() == 0 || mol.coords.len() != mol.num_atoms() {
        return bad("the molecule needs coordinates");
    }
    if opts.num_chains == 0 || opts.keep_per_chain == 0 || opts.max_minima == 0 {
        return bad("num_chains, keep_per_chain and max_minima must be positive");
    }
    if !(opts.temperature > 0.0 && opts.hop_grad_tol > 0.0) {
        return bad("temperature and hop_grad_tol must be positive");
    }
    if opts.moves.max_torsions >= DRAW_STRIDE as usize - 1
        || mol.num_atoms() >= DRAW_STRIDE as usize - 1
        || u32::try_from(opts.num_chains.max(opts.num_hops)).is_err()
    {
        return bad("too many atoms, chains or hops");
    }
    let moves = Moves::new(mol, opts)?;
    let frags = &moves.fragments;
    let mut tied = vec![false; mol.num_atoms()];
    for c in opts.constraints.iter().filter(|c| anchors(c)) {
        c.atoms().into_iter().for_each(|a| tied[a] = true);
    }
    let tied: Vec<bool> = frags.iter().map(|f| f.iter().any(|&a| tied[a])).collect();
    let input = |f: &[usize]| -> Vec<V3> { f.iter().map(|&a| mol.coords[a]).collect() };
    let pools: Vec<Vec<Vec<V3>>> = match &opts.start {
        HoppingStart::Etkdg {
            params,
            num_conformers,
        } => frags
            .iter()
            .zip(&tied)
            .map(|(f, &tied)| {
                if tied {
                    return Ok(vec![input(f)]);
                }
                let m = extract_molecule(mol, f);
                if f.len() < 2 {
                    return Ok(vec![m.coords.clone()]);
                }
                let g = EtkdgGenerator::new(params.clone());
                let c: Vec<_> = (0..(*num_conformers).clamp(1, opts.num_chains))
                    .into_par_iter()
                    .filter_map(|k| g.generate(&m, k, &mut optim::NoObserver).ok())
                    .collect();
                if c.is_empty() {
                    return Err(Error::Embedding(
                        "basin hopping: no starting conformer could be generated".into(),
                    ));
                }
                Ok(c)
            })
            .collect::<Result<_>>()?,
        _ => frags.iter().map(|f| vec![input(f)]).collect(),
    };
    let place = frags.len() > 1 && !matches!(opts.start, HoppingStart::Input);
    let radius = packing_radius(frags, &mol.coords);
    // fragments tied to a place are there first, the others around them
    let resting: Vec<V3> = (frags.iter().zip(&tied))
        .filter(|(_, tied)| **tied)
        .flat_map(|(f, _)| input(f))
        .collect();
    let middle = if resting.is_empty() {
        [0.0; 3]
    } else {
        centroid(&resting)
    };
    let starts = (0..opts.num_chains)
        .into_par_iter()
        .map(|c| {
            let mut x = mol.coords.clone();
            if !place {
                for (f, p) in frags.iter().zip(&pools) {
                    f.iter().zip(&p[c % p.len()]).for_each(|(&a, q)| x[a] = *q);
                }
                return x;
            }
            let mut rng = ChaCha8Rng::seed_from_u64(opts.seed);
            rng.set_stream(c as u64);
            let mut placed = resting.clone();
            for ((f, p), _) in frags.iter().zip(&pools).zip(&tied).filter(|(_, t)| !**t) {
                let conf = &p[rng.gen_range(0..p.len())];
                let cc = centroid(conf);
                let mut r = radius;
                let pts = loop {
                    let (rot, t) = (random_rotation(&mut rng), random_in_ball(&mut rng, r));
                    let pts: Vec<V3> = conf
                        .iter()
                        .map(|&q| add(add(mat_vec(&rot, sub(q, cc)), t), middle))
                        .collect();
                    if pts
                        .iter()
                        .all(|&a| placed.iter().all(|&b| dist(a, b) > 2.0))
                    {
                        break pts;
                    }
                    r *= 1.002;
                };
                f.iter().zip(&pts).for_each(|(&a, q)| x[a] = *q);
                placed.extend(pts);
            }
            x
        })
        .collect();
    Ok((moves, starts))
}

/// A minimum with the interatomic distances that identify a complex.
type Shape = (BasinMinimum, Vec<f64>);

/// All interatomic distances, sorted within every pair of elements: the same
/// for any numbering of equal molecules or atoms, and for the mirror image.
fn sorted_distances(mol: &Molecule, x: &[V3]) -> Vec<f64> {
    let z = |i: usize| mol.atom(i).atomic_num;
    let mut d: Vec<_> = (0..x.len())
        .flat_map(|i| (0..i).map(move |j| (i, j)))
        .map(|(i, j)| ((z(i).max(z(j)), z(i).min(z(j))), dist(x[i], x[j])))
        .collect();
    d.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    d.into_iter().map(|d| d.1).collect()
}

/// Merges the chains: removes duplicates, minimizes the rest to the end.
pub(crate) fn finish(
    mol: &Molecule,
    ff: &dyn ForceField,
    moves: &Moves,
    opts: &BasinHoppingOptions,
    chains: Vec<Chain>,
    cancelled: bool,
) -> BasinHoppingResult {
    let polish = |v: Vec<Vec<f64>>| {
        v.into_par_iter()
            .map(|mut x| {
                let o = &opts.minimize;
                let r = optim::minimize_with(ff, &mut x, o, false, &mut optim::NoObserver);
                (x, r.energy, r.status)
            })
            .collect()
    };
    let mut r = finish_with(mol, moves, opts, chains, cancelled, &polish);
    r.warnings = ff.warnings().to_vec();
    r
}

/// Minimizes structures to the end: coordinates, energies, status.
type Polish<'a> = dyn Fn(Vec<Vec<f64>>) -> Vec<(Vec<f64>, f64, MinimizeStatus)> + 'a;

/// [`finish`] with another final minimization.
fn finish_with(
    mol: &Molecule,
    moves: &Moves,
    opts: &BasinHoppingOptions,
    chains: Vec<Chain>,
    cancelled: bool,
    polish: &Polish<'_>,
) -> BasinHoppingResult {
    let mut out = BasinHoppingResult {
        cancelled,
        ..Default::default()
    };
    let mut found = Vec::new();
    for (chain, c) in chains.into_iter().enumerate() {
        out.hops += c.counts.hops;
        out.accepted += c.counts.accepted;
        out.rejected_structure += c.counts.structure;
        out.rejected_failed += c.counts.failed;
        out.chain_best
            .push(c.pool.iter().fold(f64::INFINITY, |m, p| m.min(p.0)));
        found.extend(c.pool.into_iter().map(|(energy, coords)| BasinMinimum {
            coords,
            energy,
            chain,
            status: MinimizeStatus::Converged,
        }));
    }
    let atoms = rmsd_atoms(mol, false);
    let complex = moves.fragments.len() > 1;
    let distance = |a: &Shape, b: &Shape| {
        if complex {
            let d2 = a.1.iter().zip(&b.1).map(|(x, y)| (x - y).powi(2));
            (d2.sum::<f64>() / a.1.len() as f64).sqrt()
        } else {
            rmsd(&a.0.coords, &b.0.coords, &atoms)
        }
    };
    let unique = |mut v: Vec<BasinMinimum>, tol: f64, window: f64, limit: usize| {
        v.sort_by(|a, b| a.energy.total_cmp(&b.energy).then(a.chain.cmp(&b.chain)));
        let low = v.first().map_or(0.0, |m| m.energy);
        v.retain(|m| m.energy - low <= window);
        // chains often hand over the very same structure
        v.dedup_by(|b, a| a.energy == b.energy && a.coords == b.coords);
        // only neighbors in energy are compared
        let near: Vec<bool> = (0..v.len())
            .map(|i| {
                let close = |j: usize| v[j].energy - v[j - 1].energy < tol;
                (i > 0 && close(i)) || (i + 1 < v.len() && close(i + 1))
            })
            .collect();
        let v: Vec<Shape> = v
            .into_par_iter()
            .zip(near)
            .map(|(m, near)| {
                let d = if complex && near {
                    sorted_distances(mol, &m.coords)
                } else {
                    Vec::new()
                };
                (m, d)
            })
            .collect();
        let mut out: Vec<Shape> = Vec::new();
        for m in v {
            let dup = out
                .iter()
                .rev()
                .take_while(|o| m.0.energy - o.0.energy < tol)
                .any(|o| distance(o, &m) < opts.rmsd_threshold);
            if !dup {
                out.push(m);
                if out.len() >= limit {
                    break;
                }
            }
        }
        out.into_iter().map(|m| m.0).collect::<Vec<_>>()
    };
    // the energies are still a little too high
    let rough = unique(
        found,
        opts.energy_tolerance + SAME_ENERGY,
        opts.energy_window + 0.5,
        opts.max_minima.saturating_mul(2),
    );
    let fine = polish(rough.iter().map(|m| to_flat(&m.coords)).collect());
    let fine = rough
        .into_iter()
        .zip(fine)
        .map(|(m, (x, energy, status))| BasinMinimum {
            coords: to_points(&x),
            energy,
            status,
            ..m
        })
        .collect();
    out.minima = unique(
        fine,
        opts.energy_tolerance,
        opts.energy_window,
        opts.max_minima,
    );
    out
}

// ---------------------------------------------------------------------------
// CPU search
// ---------------------------------------------------------------------------

/// Minimizes `x` until no gradient component exceeds the tolerance of the
/// chains. `None`: failed.
fn quench(ff: &dyn ForceField, x: &mut [V3], opts: &BasinHoppingOptions) -> Option<f64> {
    let mut pos = to_flat(x);
    let mut g = vec![0.0; pos.len()];
    let tol = opts.hop_grad_tol;
    let small = |g: &[f64]| g.iter().all(|v| v.abs() <= tol);
    let e = ff.energy_grad(&pos, &mut g);
    if !e.is_finite() {
        return None;
    }
    if small(&g) {
        return Some(e);
    }
    let mut done = false;
    let r = optim::minimize_with(
        ff,
        &mut pos,
        &MinimizeOptions {
            max_iters: opts.hop_max_iters,
            rdkit_grad_scaling: false,
            leave_saddles: false,
            ..opts.minimize
        },
        false,
        &mut |i: &IterationInfo<'_>| {
            done = small(i.grad);
            if done {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        },
    );
    let ok = (done || r.status == MinimizeStatus::Converged) && r.energy.is_finite();
    x.copy_from_slice(&to_points(&pos));
    ok.then_some(r.energy)
}

/// A chain between two minimizations.
struct Walk {
    chain: usize,
    /// Next move; 0 is the minimization of the start.
    hop: usize,
    cur: Vec<V3>,
    e_cur: f64,
    /// To be minimized between `propose` and `judge`.
    x: Vec<V3>,
    pool: Vec<(f64, Vec<V3>)>,
    counts: Counts,
}

impl Walk {
    fn new(chain: usize, start: &[V3]) -> Walk {
        Walk {
            chain,
            hop: 0,
            cur: start.to_vec(),
            e_cur: f64::INFINITY,
            x: start.to_vec(),
            pool: Vec::new(),
            counts: Counts::default(),
        }
    }

    fn draws(&self, opts: &BasinHoppingOptions) -> Draws {
        Draws {
            seed: seed32(opts.seed),
            chain: self.chain as u32,
            hop: self.hop as u32,
        }
    }

    /// Moves; `false` at the end of the chain.
    fn propose(&mut self, moves: &Moves, opts: &BasinHoppingOptions, job: Option<&Ctx>) -> bool {
        if self.hop > opts.num_hops || job.is_some_and(|c| c.is_cancelled()) {
            return false;
        }
        if self.hop > 0 {
            moves.propose(&self.cur, &self.draws(opts), &mut self.x);
        }
        true
    }

    /// Tests the minimized `x` with energy `e` (`None`: failed).
    fn judge(
        &mut self,
        e: Option<f64>,
        moves: &Moves,
        opts: &BasinHoppingOptions,
        job: Option<&Ctx>,
    ) {
        let moved = self.hop > 0;
        let intact = e.is_some() && moves.intact(&self.cur, &self.x);
        if moved {
            self.counts.hops += 1;
            self.counts.failed += usize::from(e.is_none());
            self.counts.structure += usize::from(e.is_some() && !intact);
        }
        if let (Some(e), true) = (e, intact) {
            record(&mut self.pool, opts.keep_per_chain, e, &self.x);
            let kt = GAS_CONSTANT * opts.temperature;
            let u = self.draws(opts).uniform(ACCEPT_DRAW)[0];
            if accept(e - self.e_cur, u, kt) {
                self.counts.accepted += usize::from(moved);
                self.e_cur = e;
                self.cur.copy_from_slice(&self.x);
            }
        }
        if let Some(ctx) = job {
            ctx.update(|s| {
                s.hops += usize::from(moved);
                if intact {
                    s.best_energy = s.best_energy.min(e.unwrap_or(f64::INFINITY));
                }
            });
            if moved {
                ctx.inc_progress();
            }
        }
        self.hop += 1;
    }

    fn finish(self) -> Chain {
        Chain {
            pool: self.pool,
            counts: self.counts,
        }
    }
}

/// A minimized start with its energy.
type Quenched = (Vec<V3>, Option<f64>);

/// The start, if all chains have the same: it is minimized only once.
fn common_start(starts: &[Vec<V3>]) -> Option<&Vec<V3>> {
    let first = starts.first()?;
    (starts.len() > 1 && starts.iter().all(|s| s == first)).then_some(first)
}

fn run_chain(
    ff: &dyn ForceField,
    moves: &Moves,
    opts: &BasinHoppingOptions,
    mut w: Walk,
    first: Option<&Quenched>,
    job: Option<&Ctx>,
) -> Chain {
    if let Some((x, e)) = first {
        w.x.copy_from_slice(x);
        w.judge(*e, moves, opts, job);
    }
    while w.propose(moves, opts, job) {
        let e = quench(ff, &mut w.x, opts);
        w.judge(e, moves, opts, job);
    }
    w.finish()
}

pub(crate) fn seed32(seed: u64) -> u32 {
    (seed ^ (seed >> 32)) as u32
}

fn search(
    mol: &Molecule,
    builder: &dyn ForceFieldBuilder,
    opts: &BasinHoppingOptions,
    job: Option<&Ctx>,
) -> Result<BasinHoppingResult> {
    let (moves, starts) = prepare(mol, opts)?;
    let ff = builder.build_dyn(mol, &opts.constraints)?;
    let first = common_start(&starts).map(|s| {
        let mut x = s.clone();
        let e = quench(&*ff, &mut x, opts);
        (x, e)
    });
    let first = first.as_ref();
    let chains: Vec<Chain> = starts
        .par_iter()
        .enumerate()
        .with_max_len(1)
        .map(|(c, x)| run_chain(&*ff, &moves, opts, Walk::new(c, x), first, job))
        .collect();
    let cancelled = job.is_some_and(|c| c.is_cancelled());
    Ok(finish(mol, &*ff, &moves, opts, chains, cancelled))
}

/// Basin hopping on the CPU, one chain per thread of the current rayon pool.
///
/// For complexes the force field must include the interactions between
/// fragments (the default). The result does not depend on
/// the number of threads. Molecules without a movable part are an error.
///
/// ```no_run
/// use molecule_optimizer_rs::calc::{BasinHoppingOptions, basin_hopping};
/// use molecule_optimizer_rs::fast::{FastBuilder, FastOptions};
/// use molecule_optimizer_rs::ff::mmff::MmffBuilder;
/// # fn f(mol: molecule_optimizer_rs::Molecule) -> molecule_optimizer_rs::Result<()> {
/// let builder = FastBuilder::new(MmffBuilder::default(), FastOptions::exact());
/// let r = basin_hopping(&mol, &builder, &BasinHoppingOptions::default())?;
/// println!("{:?}", r.global_minimum().map(|m| m.energy));
/// # Ok(()) }
/// ```
pub fn basin_hopping(
    mol: &Molecule,
    builder: &dyn ForceFieldBuilder,
    opts: &BasinHoppingOptions,
) -> Result<BasinHoppingResult> {
    search(mol, builder, opts, None)
}

/// Atoms from which the GPU works on one structure at a time.
#[cfg(feature = "gpu")]
const AGGREGATE: usize = 300;

/// Chains side by side in these lanes.
#[cfg(feature = "gpu")]
const LANES: usize = 8;

/// A few chains at a time, every minimization spread over the GPU.
#[cfg(feature = "gpu")]
fn search_aggregate(
    mol: &Molecule,
    ff: &FastForceField,
    moves: &Moves,
    starts: &[Vec<V3>],
    opts: &BasinHoppingOptions,
    gpu: &GpuMinimizer,
    job: Option<&Ctx>,
) -> Result<BasinHoppingResult> {
    let system = Aggregate::new(gpu, ff, LANES)?;
    let coarse = AggregateOptions {
        max_iters: opts.hop_max_iters,
        grad_tol: opts.hop_grad_tol,
        ..Default::default()
    };
    let energy = |r: &AggregateResult| (r.converged && r.energy.is_finite()).then_some(r.energy);
    let mut first: Option<Quenched> = None;
    let mut common = common_start(starts);
    system.run(&coarse, &mut |done| {
        if let Some(((), x, r)) = done {
            first = Some((to_points(&x), energy(&r)));
        }
        common.take().map(|x| ((), to_flat(x), coarse.max_step))
    });
    let mut waiting = starts.iter().enumerate();
    let mut chains: Vec<(usize, Chain)> = Vec::new();
    system.run(&coarse, &mut |done| {
        let mut walk = done.map(|(mut w, pos, r): (Walk, _, AggregateResult)| {
            w.x.copy_from_slice(&to_points(&pos));
            w.judge(energy(&r), moves, opts, job);
            w
        });
        loop {
            let mut w = match walk.take() {
                Some(w) => w,
                None => {
                    let (c, x) = waiting.next()?;
                    let mut w = Walk::new(c, x);
                    if let Some((x, e)) = &first {
                        w.x.copy_from_slice(x);
                        w.judge(*e, moves, opts, job);
                    }
                    w
                }
            };
            if w.propose(moves, opts, job) {
                let x = to_flat(&w.x);
                return Some((w, x, coarse.max_step));
            }
            chains.push((w.chain, w.finish()));
        }
    });
    chains.sort_by_key(|c| c.0);
    let chains = chains.into_iter().map(|c| c.1).collect();
    let cancelled = job.is_some_and(|c| c.is_cancelled());
    let fine = AggregateOptions {
        max_iters: opts.minimize.max_iters,
        ..Default::default()
    };
    let polish = |v: Vec<Vec<f64>>| {
        let mut tasks = v.into_iter().enumerate();
        let mut out = Vec::new();
        system.run(&fine, &mut |done| {
            out.extend(done);
            tasks.next().map(|(k, x)| (k, x, fine.max_step))
        });
        out.sort_by_key(|d| d.0);
        out.into_iter()
            .map(|(_, x, r)| {
                let status = if r.converged {
                    MinimizeStatus::Converged
                } else {
                    MinimizeStatus::MaxIterations
                };
                (x, r.energy, status)
            })
            .collect()
    };
    let mut r = finish_with(mol, moves, opts, chains, cancelled, &polish);
    r.warnings = ff.warnings().to_vec();
    Ok(r)
}

#[cfg(feature = "gpu")]
fn search_gpu<B: ForceFieldBuilder + 'static>(
    mol: &Molecule,
    builder: &FastBuilder<B>,
    opts: &BasinHoppingOptions,
    gpu: &GpuMinimizer,
    job: Option<&Ctx>,
) -> Result<BasinHoppingResult> {
    let (moves, starts) = prepare(mol, opts)?;
    let ff = builder.build_fast(mol, &opts.constraints)?;
    if mol.num_atoms() >= AGGREGATE {
        return search_aggregate(mol, &ff, &moves, &starts, opts, gpu, job);
    }
    let chains = run_chains(gpu, &ff, &moves, opts, &starts, 0, |first, hops, low| {
        let Some(ctx) = job else { return true };
        let total = opts.num_chains * opts.num_hops;
        let done = (first * opts.num_hops + hops).min(total);
        ctx.update(|s| {
            s.hops = done;
            s.best_energy = s.best_energy.min(low);
        });
        ctx.set_progress(done, total);
        !ctx.is_cancelled()
    })?;
    let cancelled = job.is_some_and(|c| c.is_cancelled());
    Ok(finish(mol, &ff, &moves, opts, chains, cancelled))
}

/// Basin hopping with whole chains on the GPU: UFF, MMFF and GAFF in the
/// exact mode of [`FastBuilder`]. See [`basin_hopping`] for the rest.
///
/// Below 300 atoms all chains run at once, one per workgroup: worthwhile with
/// hundreds of chains, the GPU is idle otherwise. Of larger systems
/// a few chains run at a time, with the method of
/// [`GpuMinimizer::minimize_aggregate`], and the final minimization follows
/// its convergence test instead of [`BasinHoppingOptions::minimize`]. The same
/// seed gives the same result on the same device.
///
/// ```no_run
/// use molecule_optimizer_rs::calc::{BasinHoppingOptions, basin_hopping_gpu};
/// use molecule_optimizer_rs::fast::{FastBuilder, FastOptions};
/// use molecule_optimizer_rs::fast::gpu::{GpuContext, GpuMinimizer};
/// use molecule_optimizer_rs::ff::mmff::MmffBuilder;
/// # fn f(mol: molecule_optimizer_rs::Molecule) -> molecule_optimizer_rs::Result<()> {
/// let builder = FastBuilder::new(MmffBuilder::default(), FastOptions::exact());
/// let gpu = GpuMinimizer::new(&GpuContext::new_blocking()?);
/// let opts = BasinHoppingOptions { num_chains: 1000, ..Default::default() };
/// let r = basin_hopping_gpu(&mol, &builder, &opts, &gpu)?;
/// println!("{:?}", r.global_minimum().map(|m| m.energy));
/// # Ok(()) }
/// ```
#[cfg(feature = "gpu")]
pub fn basin_hopping_gpu<B: ForceFieldBuilder + 'static>(
    mol: &Molecule,
    builder: &FastBuilder<B>,
    opts: &BasinHoppingOptions,
    gpu: &GpuMinimizer,
) -> Result<BasinHoppingResult> {
    search_gpu(mol, builder, opts, gpu, None)
}

fn first_snapshot(opts: &BasinHoppingOptions) -> BasinHoppingSnapshot {
    BasinHoppingSnapshot {
        hops: 0,
        total: opts.num_chains.saturating_mul(opts.num_hops),
        best_energy: f64::INFINITY,
    }
}

impl Engine {
    /// Asynchronous [`basin_hopping`]. `cancel()` ends the chains after
    /// their current step; the minima found until then are returned.
    pub fn basin_hopping(
        &self,
        mol: Arc<Molecule>,
        builder: SharedBuilder,
        opts: BasinHoppingOptions,
    ) -> JobHandle<BasinHoppingResult, BasinHoppingSnapshot> {
        let s = first_snapshot(&opts);
        self.spawn(s, s.total, move |ctx| {
            search(&mol, builder.as_ref(), &opts, Some(&ctx))
        })
    }

    /// Asynchronous [`basin_hopping_gpu`].
    #[cfg(feature = "gpu")]
    pub fn basin_hopping_gpu<B: ForceFieldBuilder + 'static>(
        &self,
        mol: Arc<Molecule>,
        builder: Arc<FastBuilder<B>>,
        opts: BasinHoppingOptions,
        gpu: Arc<GpuMinimizer>,
    ) -> JobHandle<BasinHoppingResult, BasinHoppingSnapshot> {
        let s = first_snapshot(&opts);
        self.spawn(s, s.total, move |ctx| {
            search_gpu(&mol, &builder, &opts, &gpu, Some(&ctx))
        })
    }
}
