//! Closed-shell AM1 SCF: Fock matrix, DIIS, energy and analytic gradient.
//!
//! Written from the published equations with OpenMOPAC (`hcore.F90`,
//! `fock1.F90` and others; Apache-2.0, Copyright 2021 Virginia Polytechnic
//! Institute and State University, see `LICENSE-MOPAC.txt`) as the reference
//! for conventions and details.

use super::integrals::{Multipoles, NPAIR, Overlaps, PairTerms, pair, pair_terms};
use super::num::{Dual, Real};
use super::params::{BOHR, EV_KCAL, Element, am1};
use crate::core::element;
use crate::error::{Error, Result};
use nalgebra::DMatrix;
use rayon::prelude::*;

/// SCF settings.
#[derive(Debug, Clone, PartialEq)]
pub struct ScfOptions {
    /// Largest element of the commutator `[F, P]` (eV) at convergence.
    pub tolerance: f64,
    /// Iteration limit of each attempt. When it is reached the calculation
    /// is repeated from the density of lowest energy, then from the atomic
    /// densities with a level shift.
    pub max_iters: usize,
}

impl Default for ScfOptions {
    fn default() -> Self {
        ScfOptions {
            tolerance: 1e-7,
            max_iters: 100,
        }
    }
}

/// Level shifts (eV) of the successive SCF attempts.
const LEVEL_SHIFTS: [f64; 3] = [0.0, 3.0, 12.0];
/// Errors (eV) at which DIIS takes over from optimal damping; the later ones
/// are for the repetitions after DIIS went up in energy or did not converge.
const DIIS_START: [f64; 3] = [0.1, 0.01, 0.001];
/// Differences of electronic energies (eV) below this are rounding errors.
const ENERGY_NOISE: f64 = 1e-6;
const DIIS_SIZE: usize = 8;
/// A solution is a saddle point if an eigenvalue (eV) of its orbital Hessian
/// is below this.
const UNSTABLE: f64 = -0.01;
/// Iteration limit for the lowest eigenvalue.
const STABILITY_ITERS: usize = 30;
/// The sign of the eigenvalue counts as clear once the residual is below this
/// fraction of it.
const STABILITY_RESIDUAL: f64 = 0.3;
/// Largest number of saddle points left in one calculation.
const MAX_ESCAPES: usize = 4;

/// Molecule-specific tables of the Hamiltonian.
pub(crate) struct Hamiltonian {
    pub elements: Vec<&'static Element>,
    /// First orbital of every atom.
    pub offset: Vec<usize>,
    pub norb: usize,
    pub nocc: usize,
    multipoles: Vec<Multipoles>,
    /// Overlap expressions by (kind of A, kind of B).
    overlaps: Vec<Overlaps>,
    kind: Vec<usize>,
    nkind: usize,
    /// Atom pairs (i < j).
    pairs: Vec<(usize, usize)>,
    /// `Σ (eheat - eisol)` in kcal/mol.
    atomic_heat: f64,
}

/// Converged SCF solution.
#[derive(Debug, Clone)]
pub(crate) struct Solution {
    pub density: DMatrix<f64>,
    pub orbital_energies: Vec<f64>,
    /// Orbitals (columns) in the order of `orbital_energies`.
    orbitals: DMatrix<f64>,
    /// eV
    pub electronic: f64,
    pub core: f64,
    pub iterations: usize,
}

impl Hamiltonian {
    pub fn new(atomic_numbers: &[u8], charge: i32) -> Result<Self> {
        let elements = atomic_numbers
            .iter()
            .map(|&z| {
                am1(z).ok_or_else(|| {
                    Error::MissingParameters(format!(
                        "AM1: element {} is not supported",
                        element::element(z).symbol
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut offset = Vec::with_capacity(elements.len());
        let mut norb = 0;
        for e in &elements {
            offset.push(norb);
            norb += e.norb;
        }
        let nel = elements.iter().map(|e| e.core as i64).sum::<i64>() - charge as i64;
        if nel < 0 || nel > 2 * norb as i64 {
            return Err(Error::InvalidArgument(format!(
                "AM1: charge {charge} is impossible for this molecule"
            )));
        }
        if nel % 2 != 0 {
            return Err(Error::InvalidArgument(format!(
                "AM1: odd number of electrons ({nel}) with charge {charge}; only closed shells are supported"
            )));
        }
        let mut kinds: Vec<&'static Element> = Vec::new();
        let kind = elements
            .iter()
            .map(|e| {
                kinds.iter().position(|k| k.z == e.z).unwrap_or_else(|| {
                    kinds.push(e);
                    kinds.len() - 1
                })
            })
            .collect();
        let n = elements.len();
        Ok(Hamiltonian {
            atomic_heat: elements.iter().map(|e| e.eheat - e.eisol * EV_KCAL).sum(),
            offset,
            norb,
            nocc: nel as usize / 2,
            multipoles: kinds.iter().map(|e| Multipoles::new(e)).collect(),
            overlaps: kinds
                .iter()
                .flat_map(|a| kinds.iter().map(move |b| Overlaps::new(a, b)))
                .collect(),
            nkind: kinds.len(),
            kind,
            pairs: (0..n)
                .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
                .collect(),
            elements,
        })
    }

    /// Heat of formation (kcal/mol) from the electronic and core energies.
    pub fn heat(&self, s: &Solution) -> f64 {
        (s.electronic + s.core) * EV_KCAL + self.atomic_heat
    }

    fn pair<T: Real>(&self, i: usize, j: usize, v: [T; 3]) -> PairTerms<T> {
        let (a, b) = (self.kind[i], self.kind[j]);
        pair_terms(
            self.elements[i],
            self.elements[j],
            &self.multipoles[a],
            &self.multipoles[b],
            &self.overlaps[a * self.nkind + b],
            v,
        )
    }

    /// Density of neutral atoms scaled to the number of electrons.
    fn atomic_density(&self) -> DMatrix<f64> {
        let mut p = DMatrix::zeros(self.norb, self.norb);
        let total: f64 = self.elements.iter().map(|e| e.core).sum();
        let scale = 2.0 * self.nocc as f64 / total;
        for (e, &o) in self.elements.iter().zip(&self.offset) {
            for k in 0..e.norb {
                p[(o + k, o + k)] = e.core / e.norb as f64 * scale;
            }
        }
        p
    }

    /// Adds the one-center two-electron terms to `f`.
    fn one_center(&self, p: &DMatrix<f64>, f: &mut DMatrix<f64>) {
        for (e, &o) in self.elements.iter().zip(&self.offset) {
            let pss = p[(o, o)];
            f[(o, o)] += 0.5 * pss * e.gss;
            if e.norb == 1 {
                continue;
            }
            let ppp: f64 = (1..4).map(|k| p[(o + k, o + k)]).sum();
            f[(o, o)] += ppp * (e.gsp - 0.5 * e.hsp);
            for k in 1..4 {
                let q = p[(o + k, o + k)];
                f[(o + k, o + k)] += pss * (e.gsp - 0.5 * e.hsp)
                    + 0.5 * q * e.gpp
                    + (ppp - q) * (1.25 * e.gp2 - 0.25 * e.gpp);
                let sp = p[(o, o + k)] * (1.5 * e.hsp - 0.5 * e.gsp);
                f[(o, o + k)] += sp;
                f[(o + k, o)] += sp;
                for l in 1..k {
                    let pp = p[(o + k, o + l)] * (0.75 * e.gpp - 1.25 * e.gp2);
                    f[(o + k, o + l)] += pp;
                    f[(o + l, o + k)] += pp;
                }
            }
        }
    }

    /// Adds the two-center Coulomb and exchange terms to `f`.
    fn two_center(&self, terms: &[PairTerms<f64>], p: &DMatrix<f64>, f: &mut DMatrix<f64>) {
        for (&(i, j), t) in self.pairs.iter().zip(terms) {
            let (oi, oj) = (self.offset[i], self.offset[j]);
            let (ni, nj) = (self.elements[i].norb, self.elements[j].norb);
            // Coulomb: packed atomic densities with off-diagonal pairs doubled
            let (qi, qj) = (packed(p, oi, ni), packed(p, oj, nj));
            for m in 0..ni {
                for n in 0..=m {
                    let row = &t.w[pair(m, n)];
                    let v: f64 = qj.iter().zip(row).map(|(q, w)| q * w).sum();
                    f[(oi + m, oi + n)] += v;
                    if m != n {
                        f[(oi + n, oi + m)] += v;
                    }
                }
            }
            for l in 0..nj {
                for s in 0..=l {
                    let k = pair(l, s);
                    let v: f64 = qi.iter().zip(&t.w).map(|(q, w)| q * w[k]).sum();
                    f[(oj + l, oj + s)] += v;
                    if l != s {
                        f[(oj + s, oj + l)] += v;
                    }
                }
            }
            // exchange
            for m in 0..ni {
                for l in 0..nj {
                    let mut v = 0.0;
                    for n in 0..ni {
                        let row = &t.w[pair(m, n)];
                        for s in 0..nj {
                            v += p[(oi + n, oj + s)] * row[pair(l, s)];
                        }
                    }
                    f[(oi + m, oj + l)] -= 0.5 * v;
                    f[(oj + l, oi + m)] -= 0.5 * v;
                }
            }
        }
    }

    fn core_hamiltonian(&self, terms: &[PairTerms<f64>]) -> (DMatrix<f64>, f64) {
        let mut h = DMatrix::zeros(self.norb, self.norb);
        let mut core = 0.0;
        for (e, &o) in self.elements.iter().zip(&self.offset) {
            h[(o, o)] = e.uss;
            for k in 1..e.norb {
                h[(o + k, o + k)] = e.upp;
            }
        }
        for (&(i, j), t) in self.pairs.iter().zip(terms) {
            let (oi, oj) = (self.offset[i], self.offset[j]);
            let (a, b) = (self.elements[i], self.elements[j]);
            core += t.core;
            for m in 0..a.norb {
                for n in 0..a.norb {
                    h[(oi + m, oi + n)] -= b.core * t.w[pair(m, n)][0];
                }
                for l in 0..b.norb {
                    h[(oi + m, oj + l)] = t.beta[m][l];
                    h[(oj + l, oi + m)] = t.beta[m][l];
                }
            }
            for l in 0..b.norb {
                for s in 0..b.norb {
                    h[(oj + l, oj + s)] -= a.core * t.w[0][pair(l, s)];
                }
            }
        }
        (h, core)
    }

    /// Solves the SCF equations at `pos` (flat, Å), starting from `guess`.
    pub fn solve(
        &self,
        pos: &[f64],
        guess: Option<&DMatrix<f64>>,
        opts: &ScfOptions,
    ) -> Result<Solution> {
        let terms: Vec<PairTerms<f64>> = self
            .pairs
            .par_iter()
            .with_min_len(32)
            .map(|&(i, j)| {
                self.pair(
                    i,
                    j,
                    std::array::from_fn(|k| pos[3 * j + k] - pos[3 * i + k]),
                )
            })
            .collect();
        let (h, core) = self.core_hamiltonian(&terms);
        if !core.is_finite() {
            return Err(Error::InvalidArgument(
                "AM1: coinciding atoms or invalid coordinates".into(),
            ));
        }
        let starts = guess
            .into_iter()
            .map(|g| (g.clone(), 0.0))
            .chain(LEVEL_SHIFTS.iter().map(|&s| (self.atomic_density(), s)));
        let mut run = Scf {
            hamiltonian: self,
            terms: &terms,
            h: &h,
            opts,
            iterations: 0,
            lowest: None,
        };
        let mut best = None;
        run.descend(starts, &mut best);
        // The solution can still be a saddle point, e.g. if the density has a
        // symmetry that the ground state lacks: go down from there.
        for _ in 0..MAX_ESCAPES {
            let Some(p) = best.as_ref().and_then(|s| run.below_saddle(s)) else {
                break;
            };
            if !run.descend(LEVEL_SHIFTS.iter().map(|&s| (p.clone(), s)), &mut best) {
                break;
            }
        }
        let iterations = run.iterations;
        if let Some(s) = best {
            return Ok(Solution {
                core,
                iterations,
                ..s
            });
        }
        Err(Error::ForceField(format!(
            "AM1: SCF not converged after {iterations} iterations"
        )))
    }

    fn density(&self, f: DMatrix<f64>) -> DMatrix<f64> {
        let (_, orbitals) = sorted_eigen(f);
        let c = orbitals.columns(0, self.nocc);
        let mut p = DMatrix::zeros(self.norb, self.norb);
        p.gemm(2.0, &c, &c.transpose(), 0.0);
        p
    }

    /// Adds the gradient of the total energy (kcal/mol/Å) to `grad`. The
    /// density is stationary and the basis orthogonal, so only the explicit
    /// dependence of the two-center terms on the coordinates contributes.
    pub fn gradient(&self, pos: &[f64], p: &DMatrix<f64>, grad: &mut [f64]) {
        let d: Vec<[f64; 3]> = self
            .pairs
            .par_iter()
            .with_min_len(16)
            .map(|&(i, j)| {
                let t = self.pair(
                    i,
                    j,
                    std::array::from_fn(|k| Dual::var(pos[3 * j + k] - pos[3 * i + k], k)),
                );
                self.pair_energy(i, j, &t, p).d
            })
            .collect();
        for (&(i, j), d) in self.pairs.iter().zip(&d) {
            for k in 0..3 {
                grad[3 * i + k] -= d[k] * EV_KCAL;
                grad[3 * j + k] += d[k] * EV_KCAL;
            }
        }
    }

    /// Two-center part of the energy (eV) for a fixed density.
    fn pair_energy<T: Real>(&self, i: usize, j: usize, t: &PairTerms<T>, p: &DMatrix<f64>) -> T {
        let (oi, oj) = (self.offset[i], self.offset[j]);
        let (a, b) = (self.elements[i], self.elements[j]);
        let (ni, nj) = (a.norb, b.norb);
        let mut e = t.core;
        for m in 0..ni {
            for l in 0..nj {
                e = e + t.beta[m][l] * (2.0 * p[(oi + m, oj + l)]);
            }
        }
        // Coulomb and core attraction, then exchange, as weights of `w`
        let (qi, qj) = (packed(p, oi, ni), packed(p, oj, nj));
        let mut c = [[0.0; NPAIR]; NPAIR];
        for (x, row) in c.iter_mut().enumerate() {
            for (y, v) in row.iter_mut().enumerate() {
                *v = qi[x] * qj[y];
            }
            row[0] -= b.core * qi[x];
        }
        for (v, q) in c[0].iter_mut().zip(&qj) {
            *v -= a.core * q;
        }
        for m in 0..ni {
            for n in 0..ni {
                for l in 0..nj {
                    for s in 0..nj {
                        c[pair(m, n)][pair(l, s)] -=
                            0.5 * p[(oi + m, oj + l)] * p[(oi + n, oj + s)];
                    }
                }
            }
        }
        for x in 0..ni * (ni + 1) / 2 {
            for y in 0..nj * (nj + 1) / 2 {
                e = e + t.w[x][y] * c[x][y];
            }
        }
        e
    }

    /// Net atomic charges `Z - Σ P_μμ` (e).
    pub fn charges(&self, p: &DMatrix<f64>) -> Vec<f64> {
        self.elements
            .iter()
            .zip(&self.offset)
            .map(|(e, &o)| e.core - (0..e.norb).map(|k| p[(o + k, o + k)]).sum::<f64>())
            .collect()
    }

    /// Dipole moment (e·Å) relative to `origin`: point charges and the
    /// atomic sp polarization.
    pub fn dipole(&self, pos: &[f64], p: &DMatrix<f64>, origin: [f64; 3]) -> [f64; 3] {
        let q = self.charges(p);
        let mut mu = [0.0; 3];
        for (i, (e, &o)) in self.elements.iter().zip(&self.offset).enumerate() {
            for k in 0..3 {
                mu[k] += q[i] * (pos[3 * i + k] - origin[k]);
                if e.norb == 4 {
                    mu[k] -= 2.0 * e.d1 * BOHR * p[(o, o + k + 1)];
                }
            }
        }
        mu
    }
}

/// Eigenvalues in ascending order and the eigenvectors.
fn sorted_eigen(f: DMatrix<f64>) -> (Vec<f64>, DMatrix<f64>) {
    let eig = f.symmetric_eigen();
    let mut order: Vec<usize> = (0..eig.eigenvalues.len()).collect();
    order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
    (
        order.iter().map(|&k| eig.eigenvalues[k]).collect(),
        eig.eigenvectors.select_columns(&order),
    )
}

/// Packed density block of an atom, off-diagonal elements counted twice.
fn packed(p: &DMatrix<f64>, o: usize, n: usize) -> [f64; NPAIR] {
    let mut q = [0.0; NPAIR];
    for m in 0..n {
        for l in 0..m {
            q[pair(m, l)] = 2.0 * p[(o + m, o + l)];
        }
        q[pair(m, m)] = p[(o + m, o + m)];
    }
    q
}

/// The SCF runs at one geometry.
struct Scf<'a> {
    hamiltonian: &'a Hamiltonian,
    terms: &'a [PairTerms<f64>],
    h: &'a DMatrix<f64>,
    opts: &'a ScfOptions,
    iterations: usize,
    /// The lowest electronic energy (eV) of all densities so far, with its
    /// density.
    lowest: Option<(f64, DMatrix<f64>)>,
}

impl Scf<'_> {
    /// SCF runs from the densities `starts` (with level shifts) until the
    /// solution is not above any density met on the way. Puts a solution
    /// lower than `best` there and tells whether there was one.
    fn descend(
        &mut self,
        starts: impl Iterator<Item = (DMatrix<f64>, f64)>,
        best: &mut Option<Solution>,
    ) -> bool {
        let mut improved = false;
        'starts: for (mut p, shift) in starts {
            for diis_start in DIIS_START {
                let solution = self.attempt(p, shift, diis_start);
                let Some((lowest, density)) = &self.lowest else {
                    continue 'starts;
                };
                if let Some(s) = solution
                    && best.as_ref().is_none_or(|b| s.electronic < b.electronic)
                {
                    *best = Some(s);
                    improved = true;
                }
                // A solution above a density met on the way is an excited
                // state or a saddle point: go down from that density.
                if best
                    .as_ref()
                    .is_some_and(|b| b.electronic <= lowest + ENERGY_NOISE)
                {
                    break 'starts;
                }
                p = density.clone();
            }
        }
        improved
    }

    /// Fock matrix and electronic energy (eV) of a density.
    fn fock(&self, p: &DMatrix<f64>) -> (DMatrix<f64>, f64) {
        let mut f = self.h.clone();
        self.hamiltonian.one_center(p, &mut f);
        self.hamiltonian.two_center(self.terms, p, &mut f);
        let electronic = 0.5
            * p.iter()
                .zip(self.h.iter().zip(f.iter()))
                .map(|(p, (h, f))| p * (h + f))
                .sum::<f64>();
        (f, electronic)
    }

    /// If `s` is a saddle point, a density of lower energy.
    fn below_saddle(&self, s: &Solution) -> Option<DMatrix<f64>> {
        let nocc = self.hamiltonian.nocc;
        let (occ, virt) = s.orbitals.columns_range_pair(..nocc, nocc..);
        let x = self.unstable_rotation(s)?;
        let step = virt * x;
        // both directions along the rotation, orthonormalized orbitals
        [0.1, -0.1, 0.3, -0.3, 0.9, -0.9]
            .iter()
            .map(|&t| {
                let c = (occ + &step * t).qr().q();
                let p = &c * c.transpose() * 2.0;
                (self.fock(&p).1, p)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .filter(|(e, _)| *e < s.electronic - ENERGY_NOISE)
            .map(|(_, p)| p)
    }

    /// Rotation between occupied and virtual orbitals (virtual × occupied)
    /// with negative curvature of the energy; `None` if there is none.
    ///
    /// Davidson's method for the lowest eigenvalue of the orbital Hessian of
    /// closed shells, `(ε_a - ε_i) x_ai + (C_v^T G[δP(x)] C_o)_ai` (R. Seeger,
    /// J. A. Pople, *J. Chem. Phys.* **66**, 3045 (1977)). It stops as soon as
    /// the sign is clear, usually after a few products.
    fn unstable_rotation(&self, s: &Solution) -> Option<DMatrix<f64>> {
        let (norb, nocc) = (self.hamiltonian.norb, self.hamiltonian.nocc);
        let nvirt = norb - nocc;
        if nocc == 0 || nvirt == 0 {
            return None;
        }
        let (occ, virt) = s.orbitals.columns_range_pair(..nocc, nocc..);
        let gap = DMatrix::from_fn(nvirt, nocc, |a, i| {
            s.orbital_energies[nocc + a] - s.orbital_energies[i]
        });
        let product = |x: &DMatrix<f64>| {
            let half = virt * x * occ.transpose() * 2.0;
            let dp = &half + half.transpose();
            let mut g = DMatrix::zeros(norb, norb);
            self.hamiltonian.one_center(&dp, &mut g);
            self.hamiltonian.two_center(self.terms, &dp, &mut g);
            virt.transpose() * g * occ + gap.component_mul(x)
        };
        // Mostly the lowest excitations. The irregular factors (golden ratio
        // sequence) are for contributions of every symmetry.
        let mut k = 0.0;
        let mut x = gap.map(|g| {
            k += 1.0;
            ((k * 0.618_033_988_749_895_f64).fract() + 0.5) / (g * g).max(1e-2)
        });
        let (mut xs, mut ys): (Vec<DMatrix<f64>>, Vec<DMatrix<f64>>) = Default::default();
        for _ in 0..STABILITY_ITERS.min(nocc * nvirt) {
            // twice, for the rounding errors
            for _ in 0..2 {
                for v in &xs {
                    let c = v.dot(&x);
                    x -= v * c;
                }
                let len = x.norm();
                if len < 1e-10 {
                    return None;
                }
                x /= len;
            }
            ys.push(product(&x));
            xs.push(x);
            let n = xs.len();
            let eig = DMatrix::from_fn(n, n, |i, j| 0.5 * (xs[i].dot(&ys[j]) + xs[j].dot(&ys[i])))
                .symmetric_eigen();
            let (low, value) = eig.eigenvalues.argmin();
            let combine = |vs: &[DMatrix<f64>]| {
                let mut out = DMatrix::zeros(nvirt, nocc);
                for (v, &c) in vs.iter().zip(eig.eigenvectors.column(low).iter()) {
                    out += v * c;
                }
                out
            };
            let vector = combine(&xs);
            let residual = combine(&ys) - &vector * value;
            if residual.norm() < STABILITY_RESIDUAL * value.abs() || n == nocc * nvirt {
                return (value < UNSTABLE).then_some(vector);
            }
            x = residual.zip_map(&gap, |r, g| {
                let d = g - value;
                r / if d.abs() < 0.1 { 0.1 } else { d }
            });
        }
        None
    }

    /// One SCF run from the density `p`: optimal damping while the error is
    /// above `diis_start` (eV), then DIIS.
    fn attempt(&mut self, mut p: DMatrix<f64>, shift: f64, diis_start: f64) -> Option<Solution> {
        let mut diis = Diis::default();
        let mut mix: Option<(DMatrix<f64>, DMatrix<f64>)> = None;
        for it in 0..self.opts.max_iters {
            self.iterations += 1;
            let (f, electronic) = self.fock(&p);
            let fp = &f * &p;
            let err = &fp - fp.transpose();
            let e = err.amax();
            if !e.is_finite() {
                return None;
            }
            // The first density need not be idempotent, so the commutator
            // only counts once the density comes from a diagonalization.
            if e < self.opts.tolerance && it > 0 {
                let (orbital_energies, orbitals) = sorted_eigen(f);
                return Some(Solution {
                    density: p,
                    orbital_energies,
                    orbitals,
                    electronic,
                    core: 0.0,
                    iterations: self.iterations,
                });
            }
            if self.lowest.as_ref().is_none_or(|l| electronic < l.0) {
                self.lowest = Some((electronic, p.clone()));
            }
            // Optimal damping (Cancès, Le Bris) mixes the densities so that the
            // energy goes down in every step.
            let mut fx = if diis.is_empty() && e > diis_start {
                let (pm, fm) = match mix.take() {
                    None => (p.clone(), f),
                    Some((mut pm, mut fm)) => {
                        // E(pm + x (p - pm)) is a parabola in x
                        let (dp, df) = (&p - &pm, f - &fm);
                        let (slope, curvature) = (fm.dot(&dp), df.dot(&dp));
                        let x = if -slope < curvature {
                            (-slope / curvature).max(0.0)
                        } else {
                            1.0
                        };
                        pm += dp * x;
                        fm += df * x;
                        (pm, fm)
                    }
                };
                let fx = fm.clone();
                mix = Some((pm, fm));
                fx
            } else {
                diis.extrapolate(f, err)
            };
            if shift > 0.0 && e > 1e-3 {
                // raises the virtual orbitals by `shift`
                fx -= &p * (0.5 * shift);
            }
            p = self.hamiltonian.density(fx);
        }
        None
    }
}

/// Pulay's direct inversion of the iterative subspace.
#[derive(Default)]
struct Diis {
    f: Vec<DMatrix<f64>>,
    e: Vec<DMatrix<f64>>,
}

impl Diis {
    fn is_empty(&self) -> bool {
        self.f.is_empty()
    }

    fn extrapolate(&mut self, f: DMatrix<f64>, e: DMatrix<f64>) -> DMatrix<f64> {
        if self.f.len() == DIIS_SIZE {
            self.f.remove(0);
            self.e.remove(0);
        }
        self.f.push(f);
        self.e.push(e);
        while self.f.len() > 1 {
            let n = self.f.len();
            let mut b = DMatrix::from_element(n + 1, n + 1, 1.0);
            b[(n, n)] = 0.0;
            for i in 0..n {
                for j in 0..=i {
                    let v = self.e[i].dot(&self.e[j]);
                    b[(i, j)] = v;
                    b[(j, i)] = v;
                }
            }
            // scaled so that the system stays well conditioned near convergence
            let s = b[(n - 1, n - 1)].max(f64::MIN_POSITIVE);
            b.view_mut((0, 0), (n, n)).scale_mut(1.0 / s);
            let mut rhs = nalgebra::DVector::zeros(n + 1);
            rhs[n] = 1.0;
            match b.lu().solve(&rhs) {
                Some(c) if c.iter().take(n).all(|x| x.is_finite() && x.abs() < 1e3) => {
                    let mut out = DMatrix::zeros(self.f[0].nrows(), self.f[0].ncols());
                    for (f, &c) in self.f.iter().zip(c.iter()) {
                        out.zip_apply(f, |o, x| *o += c * x);
                    }
                    return out;
                }
                _ => {
                    self.f.remove(0);
                    self.e.remove(0);
                }
            }
        }
        self.f[0].clone()
    }
}
