//! Minimization of large molecular aggregates (droplets, crystallites,
//! complexes of thousands of atoms).
//!
//! In an aggregate stiff bonds (~1000 kcal/mol/Å²) and soft contacts between
//! molecules (~1) meet, and L-BFGS needs many thousand steps.
//! [`minimize_aggregate`] gives L-BFGS an approximate inverse Hessian to
//! start from: one diagonal block per molecule with its bonded terms
//! (Gauss-Newton form) in the field of its neighbors. The blocks are renewed
//! every few steps, because they turn with the molecules.
//! `gpu::GpuMinimizer::minimize_aggregate` (feature `gpu`) does the same on
//! the GPU.
//!
//! The energy is that of the force field, all pairs included; only the path
//! to the minimum changes. As with any other minimizer, another path can end
//! in another local minimum.

use super::FastForceField;
use super::source::{ANGLE, CUSTOM, DISTANCE, Form, Layout, NKIND, POSITION, Pairs, Source};
use crate::error::{Error, Result};
use crate::ff::ForceField;
use nalgebra::{DMatrix, Matrix3, Vector3};
use rayon::prelude::*;
use std::collections::VecDeque;

/// Largest block (atoms); larger molecules are cut into pieces.
const MAX_BLOCK: usize = 64;
use crate::ff::mmff::MDYNE_A_TO_KCAL_MOL;
use crate::ff::utils::{RAD2DEG, Torsion};
/// Pairs beyond this distance (Å) are left out of the blocks (not of the
/// energy).
pub(crate) const BLOCK_CUTOFF: f64 = 8.0;

/// Options of [`minimize_aggregate`].
#[derive(Debug, Clone, PartialEq)]
pub struct AggregateOptions {
    pub max_iters: usize,
    /// Converged when no gradient component exceeds this (kcal/mol/Å).
    pub grad_tol: f64,
    /// Longest displacement of an atom in one step (Å).
    pub max_step: f64,
    /// Steps between renewals of the blocks.
    pub refresh: usize,
    /// Added to the diagonal of the blocks (kcal/mol/Å²).
    pub damping: f64,
    /// Steps remembered by L-BFGS.
    pub memory: usize,
    /// Descents from the same start with different `max_step`, of which the
    /// lowest minimum is kept. A single fast descent of flexible molecules
    /// tends to end in slightly higher minima than the slow plain L-BFGS; two
    /// more than make up for that. `max_iters` applies to each.
    pub attempts: usize,
}

impl Default for AggregateOptions {
    fn default() -> Self {
        AggregateOptions {
            max_iters: 20_000,
            grad_tol: 0.01,
            max_step: 0.3,
            refresh: 20,
            damping: 1.0,
            memory: 10,
            attempts: 2,
        }
    }
}

/// Result of [`minimize_aggregate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AggregateResult {
    pub energy: f64,
    /// Largest gradient component at the end.
    pub grad_max: f64,
    /// Iterations of all attempts.
    pub iterations: usize,
    /// Energy and gradient evaluations of all attempts.
    pub evaluations: usize,
    pub converged: bool,
}

/// The blocks of a system and what is needed to compute them.
pub(crate) struct Blocks<'a> {
    pub src: Source<'a>,
    pub form: Form,
    pub layout: Layout,
    /// Atoms of every block.
    pub atoms: Vec<Vec<usize>>,
    /// Block of every atom and position in it.
    pub place: Vec<(usize, usize)>,
    pub pairs: Pairs<'a>,
}

/// dE/dr and d2E/dr2 of a pair.
fn pair_derivatives(form: Form, r: f64, flag: bool, p: &[f64; 3]) -> (f64, f64) {
    if form == Form::Mmff {
        let x = r / p[0];
        let (u, x6) = (1.0 / (x + 0.07), x.powi(6));
        let w = 1.0 / (x6 * x + 0.12);
        let dw = -7.0 * x6 * w * w;
        let a = p[1] * (1.07 * u).powi(7);
        let b = 1.12 * w - 2.0;
        let t = b * u + 1.12 * x6 * w * w;
        let dt = 1.12 * dw * u - b * u * u + 1.12 * (6.0 * x.powi(5) * w * w + 2.0 * x6 * w * dw);
        let c = 1.0 / (r + 0.05);
        let (e1, e2) = if flag {
            (-2.0 * p[2] * c.powi(3), 6.0 * p[2] * c.powi(4))
        } else {
            (-p[2] * c * c, 2.0 * p[2] * c.powi(3))
        };
        return (
            -7.0 * a * t / p[0] + e1,
            7.0 * a * (7.0 * u * t - dt) / (p[0] * p[0]) + e2,
        );
    }
    if form == Form::Uff && r > p[2] {
        return (0.0, 0.0);
    }
    let x6 = (p[0] / r).powi(6);
    let q = if form == Form::Gaff { p[2] / r } else { 0.0 };
    (
        (12.0 * p[1] * x6 * (1.0 - x6) - q) / r,
        (12.0 * p[1] * x6 * (13.0 * x6 - 7.0) + 2.0 * q) / (r * r),
    )
}

/// Gradients of the internal coordinate of a term with these atoms.
fn internal_gradients(a: &[Vector3<f64>], out_of_plane: bool) -> [Vector3<f64>; 4] {
    let zero = Vector3::zeros();
    match *a {
        [a, b] => {
            let u = (a - b).normalize();
            [u, -u, zero, zero]
        }
        [a, b, c] => {
            let (u, v) = (a - b, c - b);
            let (lu, lv) = (u.norm(), v.norm());
            let (u, v) = (u / lu, v / lv);
            let c = u.dot(&v);
            let s = u.cross(&v).norm().max(0.1);
            let g0 = (u * c - v) / (lu * s);
            let g2 = (v * c - u) / (lv * s);
            [g0, -g0 - g2, g2, zero]
        }
        [a, b, c, d] if out_of_plane => {
            // Wilson angle at the center b
            let (i, k, l) = (a - b, c - b, d - b);
            let (di, dk, dl) = (i.norm(), k.norm(), l.norm());
            let (i, k, l) = (i / di, k / dk, l / dl);
            let ct = i.dot(&k);
            let st2 = (1.0 - ct * ct).max(0.01);
            let sc = l.dot(&k.cross(&i)) / st2.sqrt();
            let cc = (1.0 - sc * sc).max(0.01).sqrt();
            let t1 = cc * st2.sqrt();
            let t2 = sc / (cc * st2);
            let g0 = (l.cross(&k) / t1 - (i - k * ct) * t2) / di;
            let g2 = (i.cross(&l) / t1 - (k - i * ct) * t2) / dk;
            let g3 = (k.cross(&i) / t1 - l * (sc / cc)) / dl;
            [g0, -g0 - g2 - g3, g2, g3]
        }
        [a, b, c, d] => {
            let (f, g, h) = (a - b, b - c, d - c);
            let (p, q) = (f.cross(&g), h.cross(&g));
            let lg = g.norm();
            let (p2, q2) = (p.norm_squared().max(0.05), q.norm_squared().max(0.05));
            let g0 = -p * (lg / p2);
            let g3 = q * (lg / q2);
            let m = p * (f.dot(&g) / (p2 * lg)) - q * (h.dot(&g) / (q2 * lg));
            [g0, m - g0, -m - g3, g3]
        }
        _ => [zero; 4],
    }
}

impl<'a> Blocks<'a> {
    pub fn new(ff: &'a FastForceField) -> Result<Blocks<'a>> {
        let src = Source::new(ff, "minimize_aggregate")?;
        let layout = Layout::new([&src]);
        let form = layout.form;
        let n = ff.num_points();
        // bonds are the first table of every force field
        let mut near: Vec<Vec<usize>> = vec![Vec::new(); n];
        let kinds = src.kinds(&layout);
        for (&a, &b) in kinds[0].0[0].iter().zip(kinds[0].0[1]) {
            near[a as usize].push(b as usize);
            near[b as usize].push(a as usize);
        }
        drop(kinds);
        // molecules in the order of the bonds, cut where they are too long
        let mut atoms: Vec<Vec<usize>> = Vec::new();
        let mut place = vec![(0, 0); n];
        let mut seen = vec![false; n];
        for s in 0..n {
            if seen[s] {
                continue;
            }
            seen[s] = true;
            let mut list = vec![s];
            let mut k = 0;
            while k < list.len() {
                for &b in &near[list[k]] {
                    if !std::mem::replace(&mut seen[b], true) {
                        list.push(b);
                    }
                }
                k += 1;
            }
            let size = list.len().div_ceil(list.len().div_ceil(MAX_BLOCK));
            for part in list.chunks(size) {
                for (k, &a) in part.iter().enumerate() {
                    place[a] = (atoms.len(), k);
                }
                atoms.push(part.to_vec());
            }
        }
        let pairs = Pairs::new(&src, form);
        Ok(Blocks {
            src,
            form,
            layout,
            atoms,
            place,
            pairs,
        })
    }

    /// Force constant of term `t` of table `kind` for its internal coordinate
    /// (a torsion or inversion: the largest it can have).
    fn curvature(&self, kind: usize, p: &[&[f64]], t: usize) -> f64 {
        let q = |i: usize| p[i][t];
        match (self.form, kind) {
            (Form::Mmff, 0 | 1) => MDYNE_A_TO_KCAL_MOL * q(1),
            // stretch-bend: indefinite and small
            (Form::Mmff, 2) => 0.0,
            (Form::Mmff, 3) => MDYNE_A_TO_KCAL_MOL * q(0),
            (Form::Mmff, _) => 0.5 * q(0).abs() + 2.0 * q(1).abs() + 4.5 * q(2).abs(),
            (_, 0) => q(1),
            (Form::Uff, 1) => q(0),
            (Form::Uff, 2) => q(0) * q(2) * q(2),
            (Form::Uff, _) => q(0) * (q(2).abs() + 4.0 * q(3).abs()),
            (Form::Gaff, 1) => 2.0 * q(0),
            (Form::Gaff, _) => q(0).abs() * q(2) * q(2),
        }
    }

    /// The same for the kinds behind those of the force field, with the atoms
    /// at `a`. A constraint has none within its range.
    fn extra_curvature(&self, kind: usize, p: &[&[f64]], t: usize, a: &[Vector3<f64>]) -> f64 {
        if kind >= CUSTOM {
            return p[0][t];
        }
        let q = |i: usize| p[i][t];
        if kind == POSITION {
            let o = self.src.anchor.unwrap_or_default();
            let d = a[0] - Vector3::new(o[0] + q(0), o[1] + q(1), o[2] + q(2));
            return if d.norm() > q(3) { q(4) } else { 0.0 };
        }
        let (min, max, k) = (q(0), q(1), q(2));
        let outside = |v: f64| v < min || v > max;
        let (out, k) = match kind {
            DISTANCE => (outside((a[0] - a[1]).norm()), k),
            ANGLE => (
                outside((a[0] - a[1]).angle(&(a[2] - a[1])) * RAD2DEG),
                2.0 * RAD2DEG * RAD2DEG * k,
            ),
            _ => {
                let [a, b, c, d] = [0, 1, 2, 3].map(|i| a[i].into());
                let v = Torsion::new(a, b, c, d).angle() * RAD2DEG;
                let inside = if min > max {
                    v > min || v < max
                } else {
                    v > min && v < max
                };
                (!inside, 2.0 * RAD2DEG * RAD2DEG * k)
            }
        };
        if out { k } else { 0.0 }
    }

    /// Whether the blocks have an entry for the atoms at two places of a term
    /// (if it is within a block): fixed atoms only have the damping there, and
    /// the places of a position constraint are directions.
    pub fn in_blocks(&self, kind: usize, place: [usize; 2], atoms: [u32; 2]) -> bool {
        !atoms.iter().any(|&a| self.src.is_fixed(a as usize))
            && (kind != POSITION || place[0] == place[1])
    }

    /// Inverse blocks at `x`.
    pub fn inverse(&self, x: &[f64], damping: f64) -> Vec<DMatrix<f64>> {
        let mut h: Vec<DMatrix<f64>> = self
            .atoms
            .iter()
            .map(|a| DMatrix::from_diagonal_element(3 * a.len(), 3 * a.len(), damping))
            .collect();
        for (kind, (idx, p)) in self.src.kinds(&self.layout).iter().enumerate() {
            let oop = self.form != Form::Gaff && kind == 3;
            for t in 0..idx[0].len() {
                let mut a = [Vector3::zeros(); 4];
                for (a, v) in a.iter_mut().zip(idx) {
                    *a = Vector3::from_column_slice(&x[3 * v[t] as usize..][..3]);
                }
                let a = &a[..idx.len()];
                let k = if kind < NKIND {
                    self.curvature(kind, p, t)
                } else {
                    self.extra_curvature(kind, p, t, a)
                };
                // (some out-of-plane constants of MMFF are negative)
                if k <= 0.0 {
                    continue;
                }
                let g = if kind == POSITION {
                    // the same in all directions
                    let e = Matrix3::identity();
                    [0, 1, 2, 0].map(|c| e.column(c).into_owned())
                } else {
                    internal_gradients(a, oop)
                };
                for (i, (gi, vi)) in g.iter().zip(idx).enumerate() {
                    for (j, (gj, vj)) in g.iter().zip(idx).enumerate() {
                        if !self.in_blocks(kind, [i, j], [vi[t], vj[t]]) {
                            continue;
                        }
                        let (a, b) = (self.place[vi[t] as usize], self.place[vj[t] as usize]);
                        if a.0 == b.0 {
                            add(&mut h[a.0], a.1, b.1, &(gi * gj.transpose() * k));
                        }
                    }
                }
            }
        }
        // pairs: always on the diagonal, off it within a block
        type Part = (Vec<Matrix3<f64>>, Vec<(usize, usize, usize, Matrix3<f64>)>);
        let parts: Vec<Part> = self
            .pairs
            .parts()
            .into_par_iter()
            .map(|list| {
                let mut diag = vec![Matrix3::zeros(); self.place.len()];
                let mut off = Vec::new();
                for t in list {
                    let (i, j, flag, p) = self.pairs.get(t);
                    let (i, j) = (i as usize, j as usize);
                    let d = Vector3::from_fn(|k, _| x[3 * i + k] - x[3 * j + k]);
                    let r2 = d.norm_squared();
                    if r2 > BLOCK_CUTOFF * BLOCK_CUTOFF {
                        continue;
                    }
                    let r = r2.sqrt().max(0.1);
                    let (f1, f2) = pair_derivatives(self.form, r, flag, &p);
                    // only what keeps the block positive definite
                    let (f1, f2) = (f1.max(0.0) / r, f2.max(0.0));
                    let m = d * d.transpose() * ((f2 - f1) / (r * r)) + Matrix3::identity() * f1;
                    let fixed = [i, j].map(|a| self.src.is_fixed(a));
                    if !fixed[0] {
                        diag[i] += m;
                    }
                    if !fixed[1] {
                        diag[j] += m;
                    }
                    let (a, b) = (self.place[i], self.place[j]);
                    if a.0 == b.0 && fixed == [false; 2] {
                        off.push((a.0, a.1, b.1, -m));
                    }
                }
                (diag, off)
            })
            .collect();
        for (diag, off) in parts {
            for (m, &(b, k)) in diag.iter().zip(&self.place) {
                add(&mut h[b], k, k, m);
            }
            for (b, i, j, m) in off {
                add(&mut h[b], i, j, &m);
                add(&mut h[b], j, i, &m);
            }
        }
        h.into_par_iter()
            .map(|h| {
                let n = h.nrows();
                match h.cholesky() {
                    Some(c) => c.inverse(),
                    // not finite: steepest descent
                    None => DMatrix::from_diagonal_element(n, n, 1e-3),
                }
            })
            .collect()
    }

    /// `out = H v` with the inverse blocks `h`.
    fn apply(&self, h: &[DMatrix<f64>], v: &[f64], out: &mut [f64]) {
        for (a, h) in self.atoms.iter().zip(h) {
            for (r, &i) in a.iter().enumerate() {
                for d in 0..3 {
                    // symmetric: a column is a row
                    let c = h.column(3 * r + d);
                    out[3 * i + d] = a
                        .iter()
                        .enumerate()
                        .map(|(k, &j)| (0..3).map(|q| c[3 * k + q] * v[3 * j + q]).sum::<f64>())
                        .sum();
                }
            }
        }
    }
}

/// Adds `m` to the 3x3 block of the atoms `i`, `j`.
fn add(h: &mut DMatrix<f64>, i: usize, j: usize, m: &Matrix3<f64>) {
    let mut v = h.fixed_view_mut::<3, 3>(3 * i, 3 * j);
    v += m;
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub(crate) fn check(ff: &FastForceField, pos: &[f64]) -> Result<()> {
    if pos.len() != 3 * ff.num_points() || pos.is_empty() {
        return Err(Error::InvalidArgument(
            "coordinates do not match the force field".into(),
        ));
    }
    Ok(())
}

pub(crate) fn largest(g: &[f64]) -> f64 {
    g.iter().fold(0.0, |m, x| f64::max(m, x.abs()))
}

/// Minimizes a large aggregate on the CPU (`pos`: flat coordinates, changed
/// in place) with preconditioned L-BFGS; see the [module docs](self).
///
/// For UFF, MMFF and GAFF force fields in exact mode, which must
/// include the interactions between molecules (the default). Constraints,
/// fixed atoms and [custom torsions](crate::ff::custom::CustomTorsion) are
/// supported, other custom terms are an error.
pub fn minimize_aggregate(
    ff: &FastForceField,
    pos: &mut [f64],
    opts: &AggregateOptions,
) -> Result<AggregateResult> {
    check(ff, pos)?;
    let blocks = Blocks::new(ff)?;
    let all: Vec<_> = attempts(opts)
        .map(|(_, max_step)| {
            let mut x = pos.to_vec();
            let o = AggregateOptions {
                max_step,
                ..opts.clone()
            };
            let r = descend(ff, &blocks, &mut x, &o);
            (x, r)
        })
        .collect();
    Ok(lowest(pos, all))
}

/// Number and longest step of every attempt.
pub(crate) fn attempts(opts: &AggregateOptions) -> impl Iterator<Item = (usize, f64)> + use<> {
    let step = opts.max_step;
    (0..opts.attempts.max(1)).map(move |k| (k, step * 0.7f64.powi(k as i32)))
}

/// Puts the lowest result into `pos`, a converged one if there is any.
pub(crate) fn lowest(
    pos: &mut [f64],
    all: impl IntoIterator<Item = (Vec<f64>, AggregateResult)>,
) -> AggregateResult {
    let mut best: Option<AggregateResult> = None;
    let mut sum = (0, 0);
    for (x, r) in all {
        sum = (sum.0 + r.iterations, sum.1 + r.evaluations);
        let better = best.is_none_or(|b| {
            !b.energy.is_finite() || (!r.converged, r.energy) < (!b.converged, b.energy)
        });
        if better {
            pos.copy_from_slice(&x);
            best = Some(r);
        }
    }
    let best = best.expect("at least one attempt");
    AggregateResult {
        iterations: sum.0,
        evaluations: sum.1,
        ..best
    }
}

pub(crate) fn descend(
    ff: &FastForceField,
    blocks: &Blocks,
    x: &mut [f64],
    opts: &AggregateOptions,
) -> AggregateResult {
    let n = x.len();
    let mut g = vec![0.0; n];
    let mut e = ff.energy_grad(x, &mut g);
    let mut evaluations = 1;
    let mut iterations = 0;
    let mut hist: VecDeque<(Vec<f64>, Vec<f64>, f64)> = VecDeque::new();
    let mut h = Vec::new();
    let mut age = usize::MAX;
    let mut p = vec![0.0; n];
    let mut failed = 0;
    while largest(&g) > opts.grad_tol && iterations < opts.max_iters && e.is_finite() {
        if age >= opts.refresh {
            h = blocks.inverse(x, opts.damping);
            age = 0;
        }
        // two-loop recursion around the blocks
        let mut q = g.clone();
        let mut alpha = Vec::with_capacity(hist.len());
        for (s, y, rho) in hist.iter().rev() {
            let a = rho * dot(s, &q);
            q.iter_mut().zip(y).for_each(|(q, y)| *q -= a * y);
            alpha.push(a);
        }
        blocks.apply(&h, &q, &mut p);
        for ((s, y, rho), a) in hist.iter().zip(alpha.iter().rev()) {
            let b = rho * dot(y, &p);
            p.iter_mut().zip(s).for_each(|(p, s)| *p += (a - b) * s);
        }
        let mut slope = -dot(&g, &p);
        if slope >= 0.0 {
            hist.clear();
            blocks.apply(&h, &g, &mut p);
            slope = -dot(&g, &p);
        }
        let top = p
            .as_chunks::<3>()
            .0
            .iter()
            .map(|v| dot(v, v))
            .fold(0.0, f64::max)
            .sqrt();
        let mut step = (opts.max_step / top).min(1.0);
        let mut done = false;
        for _ in 0..12 {
            let y: Vec<f64> = x.iter().zip(&p).map(|(x, p)| x - step * p).collect();
            let mut gn = vec![0.0; n];
            let en = ff.energy_grad(&y, &mut gn);
            evaluations += 1;
            if en <= e + 1e-4 * step * slope {
                let s: Vec<f64> = y.iter().zip(&*x).map(|(a, b)| a - b).collect();
                let d: Vec<f64> = gn.iter().zip(&g).map(|(a, b)| a - b).collect();
                let sy = dot(&s, &d);
                if sy > 1e-10 * dot(&d, &d) {
                    if hist.len() >= opts.memory.max(1) {
                        hist.pop_front();
                    }
                    hist.push_back((s, d, 1.0 / sy));
                }
                x.copy_from_slice(&y);
                (g, e) = (gn, en);
                done = true;
                break;
            }
            let q = -0.5 * slope * step / (en - e - slope * step);
            step *= if q > 0.0 { q.clamp(0.1, 0.5) } else { 0.1 };
        }
        if done {
            failed = 0;
            iterations += 1;
            age += 1;
        } else {
            // once more with new blocks and an empty memory, then give up
            failed += 1;
            if failed > 1 {
                break;
            }
            hist.clear();
            age = usize::MAX;
        }
    }
    let grad_max = largest(&g);
    AggregateResult {
        energy: e,
        grad_max,
        iterations,
        evaluations,
        converged: grad_max <= opts.grad_tol,
    }
}
