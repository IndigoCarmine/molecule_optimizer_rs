//! FIRE minimizer (fast inertial relaxation engine; Bitzek et al., PRL 97,
//! 170201 (2006), with the modifications of Guénolé et al., Comput. Mater.
//! Sci. 175, 109584 (2020)).
//!
//! Damped dynamics with unit masses: one gradient evaluation per step and
//! no line search, so the cost per step is that of one
//! [`ForceField::energy_grad`]. The velocity is mixed towards the force
//! direction while the power `F·v` stays positive and reset when it turns
//! negative. Every atom's displacement per step is capped at
//! [`FireOptions::max_step`]. Well suited to very large systems and to
//! removing overlaps; for tight convergence near a minimum L-BFGS is
//! usually faster.

use super::{IterationInfo, MinimizeResult, MinimizeStatus, Observer};
use crate::ff::ForceField;
use std::ops::ControlFlow;

/// Options of [`minimize_fire`].
#[derive(Debug, Clone, PartialEq)]
pub struct FireOptions {
    pub max_iters: usize,
    /// Converged when the largest per-atom force norm is below this
    /// (energy units / Å). `<= 0` disables the test.
    pub force_tol: f64,
    /// Initial, largest and smallest time step (unit masses).
    pub dt_start: f64,
    pub dt_max: f64,
    pub dt_min: f64,
    /// Largest displacement of one atom per step (Å).
    pub max_step: f64,
    /// Initial velocity-mixing parameter and its decay factor.
    pub alpha_start: f64,
    pub f_alpha: f64,
    /// Time-step growth / shrink factors.
    pub f_inc: f64,
    pub f_dec: f64,
    /// Steps with positive power before the time step may grow.
    pub n_min: usize,
}

impl Default for FireOptions {
    fn default() -> Self {
        FireOptions {
            max_iters: 1000,
            force_tol: 1e-2,
            dt_start: 0.01,
            dt_max: 0.05,
            dt_min: 1e-4,
            max_step: 0.2,
            alpha_start: 0.1,
            f_alpha: 0.99,
            f_inc: 1.1,
            f_dec: 0.5,
            n_min: 5,
        }
    }
}

/// Minimizes `ff` from `pos` (updated in place) with FIRE.
pub fn minimize_fire(
    ff: &dyn ForceField,
    pos: &mut [f64],
    opts: &FireOptions,
    observer: &mut dyn Observer,
) -> MinimizeResult {
    fire_impl(ff, pos, opts, false, observer)
}

fn zero_fixed(fixed: &[usize], d: usize, g: &mut [f64]) {
    for &f in fixed {
        if d * f + d <= g.len() {
            g[d * f..d * f + d].fill(0.0);
        }
    }
}

fn max_point_norm2(v: &[f64], d: usize) -> f64 {
    v.chunks_exact(d)
        .map(|p| p.iter().map(|x| x * x).sum::<f64>())
        .fold(0.0, f64::max)
}

fn rms(v: &[f64]) -> f64 {
    (v.iter().map(|x| x * x).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

/// FIRE; with `endless` the force test and `max_iters` are ignored and it
/// runs until the observer stops it.
pub(crate) fn fire_impl(
    ff: &dyn ForceField,
    pos: &mut [f64],
    o: &FireOptions,
    endless: bool,
    observer: &mut dyn Observer,
) -> MinimizeResult {
    let d = ff.dimension().max(1);
    let dim = d * ff.num_points();
    let pos = &mut pos[..dim];
    let fixed = ff.fixed_points().to_vec();
    let mut g = vec![0.0; dim];
    let mut v = vec![0.0; dim];
    let mut e = ff.energy_grad(pos, &mut g);
    zero_fixed(&fixed, d, &mut g);
    let tol2 = o.force_tol * o.force_tol;
    let converged = |g: &[f64]| !endless && o.force_tol > 0.0 && max_point_norm2(g, d) < tol2;
    let result = |status, energy, iterations, g: &[f64]| MinimizeResult {
        status,
        energy,
        iterations,
        grad_rms: rms(g),
    };
    if converged(&g) {
        return result(MinimizeStatus::Converged, e, 0, &g);
    }
    let (mut dt, mut alpha, mut npos) = (o.dt_start, o.alpha_start, 0usize);
    let mut it = 0usize;
    loop {
        if !endless && it >= o.max_iters {
            return result(MinimizeStatus::MaxIterations, e, it, &g);
        }
        it += 1;
        // power P = F·v with F = -g
        let p: f64 = -g.iter().zip(&v).map(|(a, b)| a * b).sum::<f64>();
        if p > 0.0 {
            npos += 1;
            if npos > o.n_min {
                dt = (dt * o.f_inc).min(o.dt_max);
                alpha *= o.f_alpha;
            }
        } else {
            npos = 0;
            dt = (dt * o.f_dec).max(o.dt_min);
            alpha = o.alpha_start;
            // step back half a step and stop
            for (x, vi) in pos.iter_mut().zip(&v) {
                *x -= 0.5 * dt * vi;
            }
            v.fill(0.0);
        }
        // semi-implicit Euler, then mix v towards F
        for (vi, gi) in v.iter_mut().zip(&g) {
            *vi -= dt * gi;
        }
        let vn = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let fn_ = g.iter().map(|x| x * x).sum::<f64>().sqrt();
        if fn_ > 0.0 {
            let c = alpha * vn / fn_;
            for (vi, gi) in v.iter_mut().zip(&g) {
                *vi = (1.0 - alpha) * *vi - c * gi;
            }
        }
        // capped displacement
        let m = max_point_norm2(&v, d).sqrt() * dt;
        let scale = if m > o.max_step { o.max_step / m } else { 1.0 };
        for (x, vi) in pos.iter_mut().zip(&v) {
            *x += scale * dt * vi;
        }
        zero_fixed(&fixed, d, &mut v);
        e = ff.energy_grad(pos, &mut g);
        zero_fixed(&fixed, d, &mut g);
        ff.on_accepted_step(pos);
        let info = IterationInfo {
            iteration: it,
            pos,
            energy: e,
            grad: &g,
        };
        if let ControlFlow::Break(()) = observer.on_iteration(&info) {
            return result(MinimizeStatus::Cancelled, e, it, &g);
        }
        if converged(&g) {
            return result(MinimizeStatus::Converged, e, it, &g);
        }
        if endless && max_point_norm2(&g, d) == 0.0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}
