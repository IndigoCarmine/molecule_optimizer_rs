//! Eigenvector following (EF) for minima.
//!
//! Port of the minimization part of OpenMOPAC `src/optimization/ef.F90`
//! (`ef`, `formd`, `updhes`, `gethes`; Apache-2.0, Copyright 2021 Virginia
//! Polytechnic Institute and State University, see `LICENSE-MOPAC.txt`;
//! method: J. Baker, *J. Comput. Chem.* **7**, 385 (1986)).
//!
//! Each step is a Newton-Raphson step if the Hessian is positive definite
//! and the step is within the trust radius, else a rational function step,
//! else the step of trust-radius length. The Hessian starts as 200
//! kcal/mol/Å² times the unit matrix and is improved with the BFGS update.
//!
//! Changes from the original: Cartesian coordinates only; no transition
//! states, restarts or time limits; translations and rotations are not
//! projected out of the Hessian, because the energy may contain external
//! terms (position constraints); non-finite energies are rejected like
//! steps that raise the energy; energy steps are crossed (below).
//!
//! The initial Hessian is the one MOPAC uses with the keyword `XYZ`. Without
//! it MOPAC takes 1000, 500 and 200 for bond lengths, angles and dihedrals,
//! and for the x, y and z of Cartesian coordinates alike, so that the path
//! depends on the orientation of the molecule.
//!
//! An energy function can have discontinuities, e.g. the distance limits of
//! MOPAC's peptide correction. If the way down leads up such a step, MOPAC
//! rejects every trial until the trust radius is below its limit, and gives
//! up there with a large gradient. Here, the last trial is accepted if its
//! energy change cannot come from the gradient, and the optimization goes on
//! behind the step with a fresh Hessian and trust radius.
//!
//! Changes for reaching the gradient criterion:
//! - MOPAC leaves out modes with a curvature below 0.01 from Newton steps, as
//!   translations or rotations. Here, their gradient is zero anyway, and a
//!   soft mode with a gradient must not be ignored.
//! - Energy changes below 0.01 kcal/mol are accepted without comparison with
//!   the prediction, as in MOPAC, but a small rise is rejected if the
//!   gradients along the step confirm it, and the Hessian is updated with the
//!   trial. Otherwise, the steps can alternate between the two sides of a
//!   curved valley.
//! - If the energy is stationary but the gradient is not below the limit,
//!   the result is the best structure visited, and `Converged` only if its
//!   gradient norm is below 0.1 kcal/mol/Å.

use super::{IterationInfo, MinimizeOptions, MinimizeResult, MinimizeStatus, Observer};
use crate::ff::ForceField;
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use std::ops::ControlFlow;

const INITIAL_HESSIAN: f64 = 200.0;
/// Initial, largest and smallest trust radius (Å).
const DMAX: f64 = 0.2;
const DDMAX: f64 = 0.5;
const DDMIN: f64 = 1e-4;
/// Energy changes (kcal/mol) below which the quadratic model is not judged.
const DEMIN: f64 = 1e-2;
const GMIN: f64 = 5.0;
/// Gradient norm that is acceptable if the energy is stationary.
const GSTAT: f64 = 0.1;
/// An energy change more than this many times the predicted one, at the
/// smallest trust radius, is a discontinuity of the energy.
const JUMP: f64 = 10.0;

/// Step in the eigenvector basis for the shift `lambda`.
fn step_coeffs(eig: &DVector<f64>, fx: &DVector<f64>, lambda: f64) -> DVector<f64> {
    DVector::from_iterator(
        eig.len(),
        eig.iter()
            .zip(fx.iter())
            .map(|(&e, &f)| if f == 0.0 { 0.0 } else { f / (lambda - e) }),
    )
}

/// Bisection on `(-∞, hi)`: `below(λ)` tells whether λ lies below the root,
/// `hi` is not below it.
fn bisect(hi: f64, below: impl Fn(f64) -> bool) -> f64 {
    let mut width = 1.0;
    let mut lo = hi - width;
    while !below(lo) && width < 1e12 {
        width *= 2.0;
        lo = hi - width;
    }
    let mut hi = hi;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi || hi - lo < 1e-10 * (1.0 + mid.abs()) {
            break;
        }
        if below(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// `formd`: step (eigenvector basis).
fn form_step(eig: &DVector<f64>, fx: &DVector<f64>, dmax: f64, last: f64) -> DVector<f64> {
    let lowest = eig
        .iter()
        .zip(fx.iter())
        .filter(|(_, f)| **f != 0.0)
        .map(|(e, _)| *e)
        .fold(f64::INFINITY, f64::min);
    if lowest > 0.0 {
        let d = step_coeffs(eig, fx, 0.0);
        if d.norm() < dmax + 1e-6 {
            return d;
        }
    }
    let top = lowest.min(0.0);
    // rational function step: λ = Σ F_i² / (λ - b_i), the root below min(b_1, 0)
    let sum = |l: f64| -> f64 {
        eig.iter()
            .zip(fx.iter())
            .filter(|(_, f)| **f != 0.0)
            .map(|(e, f)| f * f / (l - e))
            .sum()
    };
    let lambda = bisect(top, |l| sum(l) > l);
    let mut d = step_coeffs(eig, fx, lambda);
    let len = d.norm();
    if last > 1e-9 && len > 2.0 * last {
        d *= 2.0 * last / len;
    }
    if d.norm() < dmax + 1e-6 {
        return d;
    }
    // step of the length dmax
    let lambda = bisect(lambda, |l| step_coeffs(eig, fx, l).norm() < dmax);
    step_coeffs(eig, fx, lambda)
}

/// BFGS update of the Hessian for the step `d` and gradient change `y`.
fn update_hessian(h: &mut DMatrix<f64>, d: &DVector<f64>, y: &DVector<f64>) {
    let hd = &*h * d;
    let (yd, dhd) = (y.dot(d), d.dot(&hd));
    if yd.abs() < 1e-20 || dhd.abs() < 1e-20 {
        return;
    }
    h.ger(1.0 / yd, y, y, 1.0);
    h.ger(-1.0 / dhd, &hd, &hd, 1.0);
}

pub(super) fn minimize_ef_impl(
    ff: &dyn ForceField,
    pos: &mut [f64],
    opts: &MinimizeOptions,
    endless: bool,
    observer: &mut dyn Observer,
) -> MinimizeResult {
    let n = pos.len();
    let finish = |status, energy, iterations| MinimizeResult {
        status,
        energy,
        iterations,
        grad_rms: 0.0,
    };
    // without convergence, the best structure visited: energy, gradient norm
    // and coordinates
    let mut best = (f64::INFINITY, f64::INFINITY, pos.to_vec());
    let give_up = |pos: &mut [f64], best: (f64, f64, Vec<f64>), stationary: bool, it| {
        let (energy, gnorm, p) = best;
        if *pos != p[..] {
            pos.copy_from_slice(&p);
            ff.on_accepted_step(pos);
        }
        let status = if stationary && gnorm < GSTAT {
            MinimizeStatus::Converged
        } else {
            MinimizeStatus::MaxIterations
        };
        finish(status, energy, it)
    };
    // energy where the last step up a discontinuity started
    let mut ledge = f64::INFINITY;
    let mut grad = DVector::zeros(n);
    let mut energy = ff.energy_grad(pos, grad.as_mut_slice());
    let initial = || DMatrix::from_diagonal_element(n, n, INITIAL_HESSIAN);
    let mut hess = initial();
    let mut dmax = DMAX;
    let mut last_step = 0.0;
    let mut accel = 1.0;
    let mut lowest = f64::INFINITY;
    let mut stalled = 0;
    let mut old_grad: Option<DVector<f64>> = None;
    let mut trial = vec![0.0; n];
    let mut new_grad = DVector::zeros(n);
    let mut it = 0;
    while energy.is_finite() && n > 0 {
        let gnorm = grad.norm();
        if !endless {
            if energy < best.0 {
                best = (energy, gnorm, pos.to_vec());
            }
            if gnorm < opts.force_tol {
                return finish(MinimizeStatus::Converged, energy, it);
            }
            if it >= opts.max_iters {
                return give_up(pos, best, false, it);
            }
            // energy essentially stationary
            if it > 5 {
                if lowest - energy < 1e-5 {
                    if stalled > 15 || (gnorm < GSTAT && stalled > 9) {
                        return give_up(pos, best, true, it);
                    }
                    stalled += 1;
                } else {
                    stalled = 0;
                    lowest = energy;
                }
            }
        }
        // longer steps while the gradient keeps its direction
        accel = match &old_grad {
            Some(o) if it > 5 && gnorm > 0.0 && grad.dot(o) / (gnorm * o.norm()) > 0.9 => {
                accel * 1.5
            }
            _ => 1.0,
        };

        let SymmetricEigen {
            mut eigenvalues,
            mut eigenvectors,
        } = hess.clone().symmetric_eigen();
        let mut fx = eigenvectors.tr_mul(&grad);
        let mut crossed = false;
        // step within the trust radius, shortened until it is acceptable
        let accepted = loop {
            if dmax < DDMIN || fx.amax() == 0.0 {
                break None;
            }
            let c = form_step(&eigenvalues, &fx, dmax, last_step);
            let len = c.norm();
            let d = &eigenvectors * &c * accel;
            for (t, (p, d)) in trial.iter_mut().zip(pos.iter().zip(d.iter())) {
                *t = p + d;
            }
            new_grad.fill(0.0);
            let e = ff.energy_grad(&trial, new_grad.as_mut_slice());
            let predicted: f64 = (0..n)
                .map(|i| c[i] * (fx[i] + 0.5 * c[i] * eigenvalues[i]))
                .sum();
            let actual = e - energy;
            let ratio = actual / predicted;
            let small = predicted.abs() <= DEMIN && actual.abs() <= DEMIN;
            // the slopes at both ends confirm a rise, and a shorter step is possible
            let uphill = small
                && actual > 0.0
                && d.dot(&grad) + d.dot(&new_grad) > 0.0
                && dmax.min(len) / 2.0 >= DDMIN;
            if uphill {
                // twice the assumed curvature or more: learn it from the trial
                update_hessian(&mut hess, &d, &(&new_grad - &grad));
                let eig = hess.clone().symmetric_eigen();
                eigenvalues = eig.eigenvalues;
                eigenvectors = eig.eigenvectors;
                fx = eigenvectors.tr_mul(&grad);
                dmax = dmax.min(len) / 2.0;
                accel = 1.0;
                continue;
            }
            if !e.is_finite() || (!small && !(0.0..=1000.0).contains(&ratio)) {
                dmax = dmax.min(len) / 2.0;
                accel = 1.0;
                // up only from below the last ledge, so that this ends
                crossed = dmax < DDMIN
                    && e.is_finite()
                    && actual.abs() > DEMIN.max(JUMP * predicted.abs())
                    && (actual < 0.0 || energy < ledge - DEMIN);
                if crossed {
                    break Some((d, e));
                }
                continue;
            }
            last_step = len;
            if gnorm > GMIN || !small {
                if ratio >= 3.0 {
                    dmax = dmax.min(len) / 2.0;
                }
                if ratio >= 0.5 && len > dmax - 1e-6 {
                    dmax *= 2f64.sqrt();
                }
                if (ratio - 1.0).abs() < 0.1 {
                    dmax *= 2f64.sqrt();
                }
                dmax = dmax.clamp(DDMIN, DDMAX);
            } else {
                dmax = dmax.max(0.1);
            }
            break Some((d, e));
        };
        it += 1;
        match accepted {
            Some((_, e)) if crossed => {
                if e > energy {
                    ledge = energy;
                }
                pos.copy_from_slice(&trial);
                energy = e;
                grad.copy_from(&new_grad);
                ff.on_accepted_step(pos);
                hess = initial();
                dmax = DMAX;
                last_step = 0.0;
                old_grad = None;
                lowest = f64::INFINITY;
                stalled = 0;
            }
            Some((d, e)) => {
                update_hessian(&mut hess, &d, &(&new_grad - &grad));
                pos.copy_from_slice(&trial);
                energy = e;
                old_grad = Some(std::mem::replace(&mut grad, new_grad.clone()));
                ff.on_accepted_step(pos);
            }
            None if endless => {
                // stationary: start again with a fresh Hessian
                std::thread::sleep(std::time::Duration::from_millis(1));
                hess = initial();
                dmax = DMAX;
                last_step = 0.0;
                old_grad = None;
            }
            None => return give_up(pos, best, false, it),
        }
        if let ControlFlow::Break(()) = observer.on_iteration(&IterationInfo {
            iteration: it,
            pos,
            energy,
            grad: grad.as_slice(),
        }) {
            return finish(MinimizeStatus::Cancelled, energy, it);
        }
    }
    finish(
        if n == 0 {
            MinimizeStatus::Converged
        } else {
            MinimizeStatus::MaxIterations
        },
        energy,
        it,
    )
}

#[cfg(test)]
mod tests {
    use super::super::{NoObserver, minimize};
    use super::*;
    use crate::Molecule;
    use crate::core::Atom;
    use crate::ff::{Contrib, ContribForceField, ForceFieldBuilder};
    use crate::mopac::Am1Builder;

    /// Energy and slope along x, with a step at `x = 1`; parabola in y and z.
    struct Step(fn(f64) -> (f64, f64));
    impl Contrib for Step {
        fn energy(&self, p: &[f64]) -> f64 {
            (self.0)(p[0]).0 + 200.0 * (p[1] * p[1] + p[2] * p[2])
        }
        fn grad(&self, p: &[f64], g: &mut [f64]) {
            g[0] += (self.0)(p[0]).1;
            g[1] += 400.0 * p[1];
            g[2] += 400.0 * p[2];
        }
    }

    fn run(f: fn(f64) -> (f64, f64), x: f64) -> (MinimizeResult, Vec<f64>) {
        let mut ff = ContribForceField::new(1, 3);
        ff.add_contrib(Box::new(Step(f)));
        let mut p = vec![x, 0.1, 0.0];
        let r = minimize(&ff, &mut p, &MinimizeOptions::mopac(), &mut NoObserver);
        assert!((r.energy - ff.energy(&p)).abs() < 1e-12);
        (r, p)
    }

    #[test]
    fn crosses_an_energy_step_on_the_way_down() {
        // minimum at 0.9, behind a step that is higher than the way down
        let (r, p) = run(
            |x| {
                let d = x - 0.9;
                (100.0 * d * d + if x < 1.0 { 6.0 } else { 0.0 }, 200.0 * d)
            },
            1.07,
        );
        assert_eq!(r.status, MinimizeStatus::Converged, "{r:?} {p:?}");
        assert!((p[0] - 0.9).abs() < 1e-3 && (r.energy - 6.0).abs() < 1e-3);
    }

    #[test]
    fn stops_at_an_energy_step_between_opposite_slopes() {
        // no stationary point: the lower side of the step is the best result
        let (r, p) = run(
            |x| {
                let (d, e) = if x < 1.0 {
                    (x - 1.2, 6.0)
                } else {
                    (x - 0.8, 0.0)
                };
                (e + 100.0 * d * d, 200.0 * d)
            },
            1.3,
        );
        assert_eq!(r.status, MinimizeStatus::MaxIterations);
        assert!(r.iterations < 200, "{r:?}");
        assert!(p[0] >= 1.0 && r.energy < 4.1, "{r:?} {p:?}");
    }

    #[test]
    fn soft_mode_with_a_gradient() {
        // slope 0.6 with a curvature of about 1e-4
        let (r, p) = run(
            |x| {
                let s = (1.0 + x * x).sqrt();
                (0.6 * s, 0.6 * x / s)
            },
            20.0,
        );
        assert_eq!(r.status, MinimizeStatus::Converged, "{r:?} {p:?}");
        assert!(p[0].abs() < 0.1, "{r:?} {p:?}");
    }

    /// Soft and curved valley `y = a x²`.
    struct Valley(f64);
    impl Contrib for Valley {
        fn energy(&self, p: &[f64]) -> f64 {
            let u = p[1] - self.0 * p[0] * p[0];
            50.0 * u * u + 0.25 * p[0] * p[0] + 100.0 * p[2] * p[2]
        }
        fn grad(&self, p: &[f64], g: &mut [f64]) {
            let u = p[1] - self.0 * p[0] * p[0];
            g[0] += 0.5 * p[0] - 200.0 * self.0 * p[0] * u;
            g[1] += 100.0 * u;
            g[2] += 200.0 * p[2];
        }
    }

    #[test]
    fn does_not_alternate_across_a_curved_valley() {
        for a in [0.2, 0.5, 1.0, 2.0] {
            for x in [0.5, 0.8, 1.0, 1.5] {
                for y in [0.0, 0.1, 0.5] {
                    let mut ff = ContribForceField::new(1, 3);
                    ff.add_contrib(Box::new(Valley(a)));
                    let mut p = [x, y, 0.0];
                    let r = minimize(&ff, &mut p, &MinimizeOptions::mopac(), &mut NoObserver);
                    let g = r.grad_rms * 3f64.sqrt();
                    assert!(
                        r.status == MinimizeStatus::Converged && g < 0.05,
                        "{a} {x} {y}: {r:?} {p:?}"
                    );
                }
            }
        }
    }

    /// Urea from a structure where the peptide correction jumps by 6 kcal/mol
    /// (C=O at 1.3 Å) in the way of the first steps. MOPAC: -44.52 kcal/mol.
    #[test]
    fn urea_with_peptide_correction() {
        let mut m = Molecule::new();
        for (z, p) in [
            (7, [-1.2169, 0.1448, -0.2272]),
            (6, [-0.0249, -0.3733, 0.3666]),
            (7, [1.2475, 0.1501, -0.0697]),
            (8, [-0.0944, -1.2558, 1.2393]),
            (1, [-1.6382, -0.3897, -1.0196]),
            (1, [-1.6357, 1.0259, 0.1317]),
            (1, [1.9082, -0.4375, -0.6306]),
            (1, [1.4545, 1.1355, 0.2095]),
        ] {
            m.add_atom(Atom::new(z), p);
        }
        let am1 = Am1Builder {
            peptide_correction: true,
            ..Default::default()
        };
        let ff = am1.build_dyn(&m, &[]).unwrap();
        // the path must not depend on the orientation
        for axes in [[0, 1, 2], [1, 2, 0], [2, 0, 1]] {
            let mut pos: Vec<f64> = m.coords.iter().flat_map(|p| axes.map(|a| p[a])).collect();
            let opts = MinimizeOptions::mopac();
            let r = minimize(ff.as_ref(), &mut pos, &opts, &mut NoObserver);
            assert_eq!(r.status, MinimizeStatus::Converged, "{r:?}");
            assert!((r.energy + 44.52).abs() < 0.01, "{r:?}");
        }
    }
}
