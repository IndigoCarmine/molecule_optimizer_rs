//! Second-order check of a converged structure
//! ([`MinimizeOptions::leave_saddles`]): a minimizer that follows the
//! gradient can end at a saddle point, e.g. in a symmetric arrangement whose
//! gradient has no component out of the symmetry.

use super::{IterationInfo, MinimizeOptions, MinimizeResult, MinimizeStatus, Observer};
use crate::ff::ForceField;
use nalgebra::{DMatrix, SymmetricEigen};
use std::ops::ControlFlow;

/// Displacement (Å) of the central differences.
const DELTA: f64 = 2e-3;
/// Curvature (kcal/mol/Å²) below which a mode leads down. Closer to zero are
/// the overall rotations and the numerical error.
const CURVATURE: f64 = -0.1;
/// Lengths (Å) of the steps tried along such a mode.
const STEPS: [f64; 3] = [0.05, 0.1, 0.2];
/// Smallest gain (kcal/mol) that counts.
const GAIN: f64 = 1e-4;
/// Largest number of saddle points left in one minimization.
const MAX_SADDLES: usize = 20;

/// Outcome of [`below`].
enum Check {
    Minimum,
    Lower(Vec<f64>),
    Cancelled,
}

/// Hessian from central differences of the gradient, one coordinate after
/// the other (so that results do not depend on the threads). The rows of
/// fixed points are zero. `None` if `go_on` says so.
fn hessian(
    ff: &dyn ForceField,
    pos: &[f64],
    mut go_on: impl FnMut() -> bool,
) -> Option<DMatrix<f64>> {
    let (n, dim) = (pos.len(), ff.dimension());
    let mut h = DMatrix::zeros(n, n);
    let mut p = pos.to_vec();
    let (mut up, mut down) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        if i % dim == 0 && !go_on() {
            return None;
        }
        if ff.fixed_points().contains(&(i / dim)) {
            continue;
        }
        p[i] = pos[i] + DELTA;
        ff.gradient(&p, &mut up);
        p[i] = pos[i] - DELTA;
        ff.gradient(&p, &mut down);
        p[i] = pos[i];
        for j in 0..n {
            h[(j, i)] = (up[j] - down[j]) / (2.0 * DELTA);
        }
    }
    for &f in ff.fixed_points() {
        h.rows_mut(f * dim, dim).fill(0.0);
    }
    Some((&h + h.transpose()) * 0.5)
}

/// Looks for a lower point next to the stationary point `pos`, along the
/// modes of negative curvature.
fn below(ff: &dyn ForceField, pos: &[f64], energy: f64, go_on: impl FnMut() -> bool) -> Check {
    let Some(h) = hessian(ff, pos, go_on) else {
        return Check::Cancelled;
    };
    if !h.iter().all(|x| x.is_finite()) {
        return Check::Minimum;
    }
    let SymmetricEigen {
        eigenvalues,
        eigenvectors,
    } = h.symmetric_eigen();
    let mut modes: Vec<usize> = (0..pos.len())
        .filter(|&i| eigenvalues[i] < CURVATURE)
        .collect();
    modes.sort_by(|&a, &b| eigenvalues[a].total_cmp(&eigenvalues[b]));
    // the energy decides, not the curvature
    for m in modes {
        let mut best = (energy - GAIN, None);
        for s in STEPS.iter().flat_map(|&s| [s, -s]) {
            let p: Vec<f64> = pos
                .iter()
                .zip(eigenvectors.column(m).iter())
                .map(|(x, v)| x + s * v)
                .collect();
            let e = ff.energy(&p);
            if e < best.0 {
                best = (e, Some(p));
            }
        }
        if let (_, Some(p)) = best {
            return Check::Lower(p);
        }
    }
    Check::Minimum
}

/// Continues from the result `r` of a minimization that ended at `pos`: as
/// long as `pos` is a saddle point, goes down from there with `again`.
pub(super) fn leave(
    ff: &dyn ForceField,
    pos: &mut [f64],
    opts: &MinimizeOptions,
    mut r: MinimizeResult,
    observer: &mut dyn Observer,
    again: impl Fn(&mut [f64], &MinimizeOptions, &mut dyn Observer) -> MinimizeResult,
) -> MinimizeResult {
    for _ in 0..MAX_SADDLES {
        if r.status != MinimizeStatus::Converged {
            break;
        }
        let mut grad = vec![0.0; pos.len()];
        let energy = ff.energy_grad(pos, &mut grad);
        let done = r.iterations;
        let check = below(ff, pos, energy, || {
            observer
                .on_iteration(&IterationInfo {
                    iteration: done,
                    pos,
                    energy,
                    grad: &grad,
                })
                .is_continue()
        });
        match check {
            Check::Minimum => break,
            Check::Cancelled => r.status = MinimizeStatus::Cancelled,
            Check::Lower(p) => {
                pos.copy_from_slice(&p);
                ff.on_accepted_step(pos);
                let rest = MinimizeOptions {
                    max_iters: opts.max_iters.saturating_sub(done),
                    ..opts.clone()
                };
                let mut shifted = |i: &IterationInfo<'_>| -> ControlFlow<()> {
                    observer.on_iteration(&IterationInfo {
                        iteration: done + i.iteration,
                        ..*i
                    })
                };
                r = again(pos, &rest, &mut shifted);
                r.iterations += done;
            }
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::ff::{Contrib, ContribForceField};

    /// Double well `(x² - 1)² + y² + z²` with a saddle point at the origin.
    struct DoubleWell;
    impl Contrib for DoubleWell {
        fn energy(&self, p: &[f64]) -> f64 {
            (p[0] * p[0] - 1.0).powi(2) + p[1] * p[1] + p[2] * p[2]
        }
        fn grad(&self, p: &[f64], g: &mut [f64]) {
            g[0] += 4.0 * p[0] * (p[0] * p[0] - 1.0);
            g[1] += 2.0 * p[1];
            g[2] += 2.0 * p[2];
        }
    }

    fn run(opts: MinimizeOptions, observer: &mut dyn Observer) -> (MinimizeResult, Vec<f64>) {
        let mut ff = ContribForceField::new(1, 3);
        ff.add_contrib(Box::new(DoubleWell));
        let mut p = vec![0.0, 0.3, -0.2];
        let r = minimize(&ff, &mut p, &opts, observer);
        (r, p)
    }

    #[test]
    fn leaves_a_saddle_point_only_if_asked() {
        for base in [
            MinimizeOptions::mopac(),
            MinimizeOptions::default(),
            MinimizeOptions {
                algorithm: Algorithm::Lbfgs(5),
                ..Default::default()
            },
        ] {
            let (r, p) = run(base.clone(), &mut NoObserver);
            assert_eq!(r.status, MinimizeStatus::Converged);
            assert_eq!(p[0], 0.0);
            let mut last = 0;
            let mut obs = |i: &IterationInfo<'_>| {
                assert!(i.iteration >= last);
                last = i.iteration;
                std::ops::ControlFlow::Continue(())
            };
            let opts = MinimizeOptions {
                leave_saddles: true,
                ..base
            };
            let (r2, p) = run(opts, &mut obs);
            assert_eq!(r2.status, MinimizeStatus::Converged);
            assert!((p[0].abs() - 1.0).abs() < 1e-2, "{p:?}");
            assert!(r2.energy < 1e-3 && r2.iterations > r.iterations);
        }
    }

    #[test]
    fn iteration_limit_and_cancelling_hold_for_the_whole_run() {
        let opts = MinimizeOptions {
            leave_saddles: true,
            ..MinimizeOptions::mopac()
        };
        let (r, _) = run(
            MinimizeOptions {
                leave_saddles: false,
                ..opts.clone()
            },
            &mut NoObserver,
        );
        let limited = MinimizeOptions {
            max_iters: r.iterations + 1,
            ..opts.clone()
        };
        let (l, _) = run(limited, &mut NoObserver);
        assert_eq!(
            (l.status, l.iterations),
            (MinimizeStatus::MaxIterations, r.iterations + 1)
        );
        // the first call after convergence belongs to the check
        let mut calls = 0;
        let mut obs = |_: &IterationInfo<'_>| {
            calls += 1;
            if calls > r.iterations {
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        };
        let (c, p) = run(opts, &mut obs);
        assert_eq!(c.status, MinimizeStatus::Cancelled);
        assert_eq!(p[0], 0.0);
    }
}
