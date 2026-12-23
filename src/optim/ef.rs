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
//! steps that raise the energy.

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

/// Step in the eigenvector basis for the shift `lambda`.
fn step_coeffs(eig: &DVector<f64>, fx: &DVector<f64>, lambda: f64) -> DVector<f64> {
    DVector::from_iterator(
        eig.len(),
        eig.iter().zip(fx.iter()).map(|(&e, &f)| {
            if f == 0.0 || (lambda == 0.0 && e.abs() < 1e-2) {
                0.0
            } else {
                f / (lambda - e)
            }
        }),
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

/// `formd`: step (eigenvector basis) and the shift λ.
fn form_step(eig: &DVector<f64>, fx: &DVector<f64>, dmax: f64, last: f64) -> (DVector<f64>, f64) {
    let lowest = eig
        .iter()
        .zip(fx.iter())
        .filter(|(_, f)| **f != 0.0)
        .map(|(e, _)| *e)
        .fold(f64::INFINITY, f64::min);
    if lowest > 0.0 {
        let d = step_coeffs(eig, fx, 0.0);
        if d.norm() < dmax + 1e-6 {
            return (d, 0.0);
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
        return (d, lambda);
    }
    // step of the length dmax
    let lambda = bisect(lambda, |l| step_coeffs(eig, fx, l).norm() < dmax);
    (step_coeffs(eig, fx, lambda), lambda)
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
            if gnorm < opts.force_tol {
                return finish(MinimizeStatus::Converged, energy, it);
            }
            if it >= opts.max_iters {
                return finish(MinimizeStatus::MaxIterations, energy, it);
            }
            // energy essentially stationary
            if it > 5 {
                if lowest - energy < 1e-5 {
                    if stalled > 15 || (gnorm < 0.1 && stalled > 9) {
                        return finish(MinimizeStatus::Converged, energy, it);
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
            eigenvectors,
        } = hess.clone().symmetric_eigen();
        let mut fx = eigenvectors.tr_mul(&grad);
        for (e, f) in eigenvalues.iter_mut().zip(fx.iter_mut()) {
            if e.abs() < 1e-6 {
                *e = 0.0;
                *f = 0.0;
            }
        }
        // step within the trust radius, shortened until it is acceptable
        let accepted = loop {
            if dmax < DDMIN || fx.amax() == 0.0 {
                break None;
            }
            let (c, lambda) = form_step(&eigenvalues, &fx, dmax, last_step);
            let len = c.norm();
            let d = &eigenvectors * &c * accel;
            for (t, (p, d)) in trial.iter_mut().zip(pos.iter().zip(d.iter())) {
                *t = p + d;
            }
            new_grad.fill(0.0);
            let e = ff.energy_grad(&trial, new_grad.as_mut_slice());
            let predicted: f64 = (0..n)
                .filter(|&i| (lambda - eigenvalues[i]).abs() >= 1e-2)
                .map(|i| c[i] * (fx[i] + 0.5 * c[i] * eigenvalues[i]))
                .sum();
            let actual = e - energy;
            let ratio = actual / predicted;
            let small = predicted.abs() <= DEMIN && actual.abs() <= DEMIN;
            if !e.is_finite() || (!small && !(0.0..=1000.0).contains(&ratio)) {
                dmax = dmax.min(len) / 2.0;
                accel = 1.0;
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
            None => return finish(MinimizeStatus::MaxIterations, energy, it),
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
