//! BFGS / L-BFGS with the RDKit (Numerical Recipes) backtracking line search.
//!
//! Port of RDKit `Code/Numerics/Optimizer/BFGSOpt.h` and the gradient
//! functor in `Code/ForceField/ForceField.cpp` (BSD-3-Clause,
//! Copyright (C) 2004-2008 Greg Landrum and Rational Discovery LLC).

use super::{Algorithm, IterationInfo, MinimizeOptions, MinimizeResult, MinimizeStatus, Observer};
use crate::fast::bonded::{Lane, V4};
use crate::ff::ForceField;
use std::ops::ControlFlow;

const FUNCTOL: f64 = 1e-4;
const MOVETOL: f64 = 1e-7;
const EPS: f64 = 3e-8;
const TOLX: f64 = 4.0 * EPS;
const MAXSTEP: f64 = 100.0;
const MAX_ITER_LINEAR_SEARCH: usize = 1000;

/// RDKit `ForceFieldsHelper::calcGradient`: computes the gradient, scales it
/// by 0.1 and halves further while any component exceeds 10. Returns the
/// scale factor applied.
fn calc_grad(ff: &dyn ForceField, pos: &[f64], grad: &mut [f64], scaling: bool) -> f64 {
    ff.gradient(pos, grad);
    if !scaling {
        return 1.0;
    }
    let mut scale = 0.1;
    let mut max_grad: f64 = -1e8;
    for g in grad.iter_mut() {
        *g *= scale;
        max_grad = max_grad.max(g.abs());
    }
    if max_grad > 10.0 {
        while max_grad * scale > 10.0 {
            scale *= 0.5;
        }
        for g in grad.iter_mut() {
            *g *= scale;
        }
    }
    scale
}

/// Returns the status, energy and accepted step size. `new_pt` receives the
/// new point. Status is 0 on success, 1 for a step too small, or -1 for a
/// bad direction. Failed searches return a step size of zero.
///
/// `point_step = Some((d, cap))` (from [`ForceField::max_point_step`], `d`
/// the dimension of a point) additionally scales `dir` so that no point
/// moves farther than `cap`. The RDKit search starts at `initial_lambda = 1.0`.
#[allow(clippy::too_many_arguments)]
fn linear_search(
    ff: &dyn ForceField,
    old_pt: &[f64],
    old_val: f64,
    grad: &[f64],
    dir: &mut [f64],
    new_pt: &mut [f64],
    max_step: f64,
    point_step: Option<(usize, f64)>,
    initial_lambda: f64,
) -> (i32, f64, f64) {
    let dim = old_pt.len();
    let mut new_val = old_val;
    let sum = dir.iter().map(|d| d * d).sum::<f64>().sqrt();
    if sum > max_step {
        for d in dir.iter_mut() {
            *d *= max_step / sum;
        }
    }
    if let Some((pd, cap)) = point_step {
        let longest = dir
            .chunks(pd)
            .map(|c| c.iter().map(|d| d * d).sum::<f64>())
            .fold(0.0, f64::max)
            .sqrt();
        if longest > cap {
            for d in dir.iter_mut() {
                *d *= cap / longest;
            }
        }
    }
    let slope: f64 = dir.iter().zip(grad).map(|(d, g)| d * g).sum();
    if slope >= 0.0 {
        new_pt.copy_from_slice(old_pt);
        return (-1, old_val, 0.0);
    }
    let mut test: f64 = 0.0;
    for i in 0..dim {
        let t = dir[i].abs() / old_pt[i].abs().max(1.0);
        if t > test {
            test = t;
        }
    }
    let lambda_min = MOVETOL / test;
    let mut lambda = initial_lambda.max(lambda_min.min(1.0));
    let mut lambda2 = 0.0;
    let mut val2 = 0.0;
    let mut it = 0;
    while it < MAX_ITER_LINEAR_SEARCH {
        if lambda < lambda_min {
            new_pt.copy_from_slice(old_pt);
            return (1, old_val, 0.0);
        }
        for i in 0..dim {
            new_pt[i] = old_pt[i] + lambda * dir[i];
        }
        new_val = ff.energy(new_pt);
        if new_val - old_val <= FUNCTOL * lambda * slope {
            return (0, new_val, lambda);
        }
        let tmp_lambda = if it == 0 {
            // Minimize the quadratic through f(0), f'(0) and f(lambda).
            -slope * lambda * lambda / (2.0 * (new_val - old_val - lambda * slope))
        } else {
            let rhs1 = new_val - old_val - lambda * slope;
            let rhs2 = val2 - old_val - lambda2 * slope;
            let a = (rhs1 / (lambda * lambda) - rhs2 / (lambda2 * lambda2)) / (lambda - lambda2);
            let b = (-lambda2 * rhs1 / (lambda * lambda) + lambda * rhs2 / (lambda2 * lambda2))
                / (lambda - lambda2);
            let mut t = if a == 0.0 {
                -slope / (2.0 * b)
            } else {
                let disc = b * b - 3.0 * a * slope;
                if disc < 0.0 {
                    0.5 * lambda
                } else if b <= 0.0 {
                    (-b + disc.sqrt()) / (3.0 * a)
                } else {
                    -slope / (b + disc.sqrt())
                }
            };
            if t > 0.5 * lambda {
                t = 0.5 * lambda;
            }
            t
        };
        lambda2 = lambda;
        val2 = new_val;
        // NaN-safe: fall back to halving
        lambda = if tmp_lambda.is_finite() {
            tmp_lambda.max(0.1 * lambda)
        } else {
            0.5 * lambda
        };
        it += 1;
    }
    new_pt.copy_from_slice(old_pt);
    let _ = new_val;
    (1, old_val, 0.0)
}

fn grad_converged(
    grad: &[f64],
    pos: &[f64],
    func_val: f64,
    grad_scale: f64,
    grad_tol: f64,
) -> bool {
    let term = (func_val.abs() * grad_scale).max(1.0);
    let mut test: f64 = 0.0;
    for i in 0..grad.len() {
        test = test.max(grad[i].abs() * pos[i].abs().max(1.0));
    }
    test / term < grad_tol
}

fn notify(
    observer: &mut dyn Observer,
    iteration: usize,
    pos: &[f64],
    energy: f64,
    grad: &[f64],
) -> bool {
    matches!(
        observer.on_iteration(&IterationInfo {
            iteration,
            pos,
            energy,
            grad
        }),
        ControlFlow::Break(())
    )
}

/// Endless mode ([`MinimizeOptions::is_endless`]): the line search could not
/// move (bad direction or no measurable step) and the minimizer restarts
/// from steepest descent. `stalled_before` = the previous iteration was such
/// a restart too; then the point is stationary to machine precision, and a
/// short sleep keeps the loop from spinning hot while it stays responsive
/// to the observer (cancellation, publishing). Returns `true` to stop.
fn endless_restart(
    observer: &mut dyn Observer,
    iteration: usize,
    pos: &[f64],
    energy: f64,
    grad: &[f64],
    stalled_before: bool,
) -> bool {
    if stalled_before {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    notify(observer, iteration, pos, energy, grad)
}

/// Packed upper triangle of the symmetric `dim × dim` inverse Hessian: row
/// `i` holds `H[i][i..dim]`, rows stored one after another (`dim·(dim+1)/2`
/// values, half the memory of the full matrix).
struct PackedSym {
    dim: usize,
    a: Vec<f64>,
    implicit_identity: bool,
}

impl PackedSym {
    fn identity(dim: usize) -> Self {
        PackedSym {
            dim,
            a: Vec::new(),
            implicit_identity: true,
        }
    }
    /// Offset of `H[i][i]`.
    #[inline(always)]
    fn row_start(&self, i: usize) -> usize {
        i * self.dim - i * i.saturating_sub(1) / 2
    }
    fn reset_identity(&mut self) {
        self.implicit_identity = true;
    }

    fn materialize(&mut self) {
        if self.implicit_identity {
            if self.a.is_empty() {
                self.a = vec![0.0; self.dim * (self.dim + 1) / 2];
            } else {
                self.a.fill(0.0);
            }
            for i in 0..self.dim {
                let o = self.row_start(i);
                self.a[o] = 1.0;
            }
            self.implicit_identity = false;
        }
    }
}

/// Pending rank-2 BFGS update, applied lazily by the next [`fused_pass`]:
/// `H[i][j] += xi[i]·w[j] − fac·hd[i]·xi[j]` with `w = (fac + fae·fac²)·xi
/// − fac·hd`. This is RDKit's `H += fac·xi·xiᵀ − fad·hd·hdᵀ + fae·u·uᵀ`
/// (`hd = H·dgrad`, `u = fac·xi − fad·hd`, `fad = 1/fae`) with the
/// `hd·hdᵀ` terms, which cancel exactly, removed.
struct Update<'a> {
    xi: &'a [f64],
    hd: &'a [f64],
    w: &'a [f64],
    fac: f64,
}

/// Four f64 lanes with multiply-add (fused where the CPU has FMA), for
/// [`fused_pass`].
trait Fma4: Copy {
    fn ld(s: &[f64; 4]) -> Self;
    fn st(self, s: &mut [f64; 4]);
    fn splat(x: f64) -> Self;
    /// `self·b + c`.
    fn fma(self, b: Self, c: Self) -> Self;
    fn hsum(self) -> f64;
}

/// Portable lanes (`a·b + c` without contraction).
impl Fma4 for [f64; 4] {
    #[inline(always)]
    fn ld(s: &[f64; 4]) -> Self {
        *s
    }
    #[inline(always)]
    fn st(self, s: &mut [f64; 4]) {
        *s = self;
    }
    #[inline(always)]
    fn splat(x: f64) -> Self {
        [x; 4]
    }
    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        std::array::from_fn(|l| self[l] * b[l] + c[l])
    }
    #[inline(always)]
    fn hsum(self) -> f64 {
        (self[0] + self[1]) + (self[2] + self[3])
    }
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use std::arch::x86_64::*;

    /// `true` if the CPU has AVX (cached by `std`).
    #[inline]
    pub fn has_avx() -> bool {
        std::arch::is_x86_feature_detected!("avx")
    }

    /// `true` if the CPU has AVX and FMA (cached by `std`).
    #[inline]
    pub fn has_fma() -> bool {
        has_avx() && std::arch::is_x86_feature_detected!("fma")
    }

    /// AVX register; `FMA` selects fused multiply-add. Only constructed
    /// inside `#[target_feature]` entry points guarded by [`has_avx`] /
    /// [`has_fma`] (SAFETY of all `unsafe` blocks below).
    #[derive(Clone, Copy)]
    pub struct F4<const FMA: bool>(__m256d);

    impl<const FMA: bool> super::Fma4 for F4<FMA> {
        #[inline(always)]
        fn ld(s: &[f64; 4]) -> Self {
            F4(unsafe { _mm256_loadu_pd(s.as_ptr()) })
        }
        #[inline(always)]
        fn st(self, s: &mut [f64; 4]) {
            unsafe { _mm256_storeu_pd(s.as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn splat(x: f64) -> Self {
            F4(unsafe { _mm256_set1_pd(x) })
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            F4(unsafe {
                if FMA {
                    _mm256_fmadd_pd(self.0, b.0, c.0)
                } else {
                    _mm256_add_pd(_mm256_mul_pd(self.0, b.0), c.0)
                }
            })
        }
        #[inline(always)]
        fn hsum(self) -> f64 {
            unsafe {
                let s = _mm_add_pd(
                    _mm256_castpd256_pd128(self.0),
                    _mm256_extractf128_pd::<1>(self.0),
                );
                _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)))
            }
        }
    }
}

/// One sweep over the packed inverse Hessian: applies the pending update
/// `upd` (if any) to every stored element and computes `oa = H·a` and
/// `ob = H·b` for the updated `H`. The matrix is read and written once per
/// BFGS iteration (RDKit traverses it twice: `H·dgrad`, then update and
/// `H·grad`).
///
/// Mathematically identical to RDKit `BFGSOpt.h`; the summation order
/// differs (lane-parallel partial sums, FMA where the CPU has it), so
/// results agree to rounding, not bit for bit.
fn fused_pass(
    h: &mut PackedSym,
    upd: Option<&Update<'_>>,
    a: &[f64],
    b: &[f64],
    oa: &mut [f64],
    ob: &mut [f64],
) {
    let dim = h.dim;
    assert!(a.len() == dim && b.len() == dim && oa.len() == dim && ob.len() == dim);
    if let Some(u) = upd {
        assert!(u.xi.len() == dim && u.hd.len() == dim && u.w.len() == dim);
    }
    // The first pass and a pass after a restart often only multiply by
    // identity. Keep the normal traversal for nonfinite input (0 × Inf, etc.).
    if h.implicit_identity && upd.is_none() && a.iter().chain(b).all(|x| x.is_finite()) {
        for (out, &x) in oa.iter_mut().zip(a) {
            *out = x + 0.0;
        }
        for (out, &x) in ob.iter_mut().zip(b) {
            *out = x + 0.0;
        }
        return;
    }
    h.materialize();
    oa.fill(0.0);
    ob.fill(0.0);
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx,fma")]
        unsafe fn fma(
            h: &mut PackedSym,
            upd: Option<&Update<'_>>,
            a: &[f64],
            b: &[f64],
            oa: &mut [f64],
            ob: &mut [f64],
        ) {
            fused_pass_lanes::<avx::F4<true>>(h, upd, a, b, oa, ob)
        }
        #[target_feature(enable = "avx")]
        unsafe fn no_fma(
            h: &mut PackedSym,
            upd: Option<&Update<'_>>,
            a: &[f64],
            b: &[f64],
            oa: &mut [f64],
            ob: &mut [f64],
        ) {
            fused_pass_lanes::<avx::F4<false>>(h, upd, a, b, oa, ob)
        }
        // SAFETY: the CPU supports the enabled features (checked here).
        if avx::has_fma() {
            return unsafe { fma(h, upd, a, b, oa, ob) };
        }
        if avx::has_avx() {
            return unsafe { no_fma(h, upd, a, b, oa, ob) };
        }
    }
    fused_pass_lanes::<[f64; 4]>(h, upd, a, b, oa, ob)
}

/// [`fused_pass`] two rows `i, i+1` at a time: each row adds its row terms
/// `H[i][j]·a[j]` to `oa[i]` (lane-parallel partial sums) and its column
/// terms `H[i][j]·a[i]` to `oa[j]`, `j > i` (likewise for `b`); pairing
/// the rows halves the loads and stores of `oa` / `ob`.
#[inline(always)]
fn fused_pass_lanes<V: Fma4>(
    h: &mut PackedSym,
    upd: Option<&Update<'_>>,
    a: &[f64],
    b: &[f64],
    oa: &mut [f64],
    ob: &mut [f64],
) {
    let dim = h.dim;
    let none = Update {
        xi: a,
        hd: a,
        w: a,
        fac: 0.0,
    };
    let mut rest = &mut h.a[..];
    let mut i = 0;
    while i + 1 < dim {
        let (r0, tail) = std::mem::take(&mut rest).split_at_mut(dim - i);
        let (r1, tail) = tail.split_at_mut(dim - i - 1);
        rest = tail;
        match upd {
            Some(u) => fused_rows::<V, true>(r0, r1, u, a, b, oa, ob, i),
            None => fused_rows::<V, false>(r0, r1, &none, a, b, oa, ob, i),
        }
        i += 2;
    }
    if i < dim {
        // last row of an odd dimension: only the diagonal element
        let e = &mut rest[0];
        if let Some(u) = upd {
            *e += u.xi[i] * u.w[i] - (u.fac * u.hd[i]) * u.xi[i];
        }
        oa[i] += *e * a[i];
        ob[i] += *e * b[i];
    }
}

/// Rows `i, i+1` of [`fused_pass_lanes`] (`r0` = stored `H[i][i..dim]`,
/// `r1` = `H[i+1][i+1..dim]`); the update is applied only if `UPD`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn fused_rows<V: Fma4, const UPD: bool>(
    r0: &mut [f64],
    r1: &mut [f64],
    u: &Update<'_>,
    a: &[f64],
    b: &[f64],
    oa: &mut [f64],
    ob: &mut [f64],
    i: usize,
) {
    let k = i + 1;
    // row factors of the update
    let (p0, q0) = (u.xi[i], u.fac * u.hd[i]);
    let (p1, q1) = (u.xi[k], u.fac * u.hd[k]);
    let elem = |e: &mut f64, (p, q): (f64, f64), j: usize| {
        if UPD {
            *e += p * u.w[j] - q * u.xi[j];
        }
    };
    let (ai, bi, ak, bk) = (a[i], b[i], a[k], b[k]);
    // the 2×2 diagonal block
    let ([h00, h01, r0 @ ..], [h11, r1 @ ..]) = (r0, r1) else {
        unreachable!("rows i, i+1 of a packed matrix")
    };
    elem(h00, (p0, q0), i);
    elem(h01, (p0, q0), k);
    elem(h11, (p1, q1), k);
    let (mut sa0, mut sb0) = (*h00 * ai + *h01 * ak, *h00 * bi + *h01 * bk);
    let (mut sa1, mut sb1) = (*h01 * ai + *h11 * ak, *h01 * bi + *h11 * bk);
    // columns j >= i+2, shared by both rows
    let j0 = i + 2;
    let (h0c, h0t) = r0.as_chunks_mut::<4>();
    let (h1c, h1t) = r1.as_chunks_mut::<4>();
    let n4 = h0c.len() * 4;
    {
        let (av0, bv0, av1, bv1) = (V::splat(ai), V::splat(bi), V::splat(ak), V::splat(bk));
        let (pv0, nq0) = (V::splat(p0), V::splat(-q0));
        let (pv1, nq1) = (V::splat(p1), V::splat(-q1));
        let zero = V::splat(0.0);
        let (mut va0, mut vb0, mut va1, mut vb1) = (zero, zero, zero, zero);
        let rows = h0c.iter_mut().zip(h1c.iter_mut());
        let outs = oa[j0..]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(ob[j0..].as_chunks_mut::<4>().0);
        let ins = a[j0..]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(b[j0..].as_chunks::<4>().0);
        let ucols = u.w[j0..]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(u.xi[j0..].as_chunks::<4>().0);
        for ((((h0, h1), (oac, obc)), (ac, bc)), (wc, xc)) in rows.zip(outs).zip(ins).zip(ucols) {
            let (mut e0, mut e1) = (V::ld(h0), V::ld(h1));
            if UPD {
                let (w, x) = (V::ld(wc), V::ld(xc));
                e0 = nq0.fma(x, pv0.fma(w, e0));
                e1 = nq1.fma(x, pv1.fma(w, e1));
                e0.st(h0);
                e1.st(h1);
            }
            let (av, bv) = (V::ld(ac), V::ld(bc));
            va0 = e0.fma(av, va0);
            vb0 = e0.fma(bv, vb0);
            va1 = e1.fma(av, va1);
            vb1 = e1.fma(bv, vb1);
            e1.fma(av1, e0.fma(av0, V::ld(oac))).st(oac);
            e1.fma(bv1, e0.fma(bv0, V::ld(obc))).st(obc);
        }
        sa0 += va0.hsum();
        sb0 += vb0.hsum();
        sa1 += va1.hsum();
        sb1 += vb1.hsum();
    }
    for (t, (e0, e1)) in h0t.iter_mut().zip(h1t.iter_mut()).enumerate() {
        let j = j0 + n4 + t;
        elem(e0, (p0, q0), j);
        elem(e1, (p1, q1), j);
        sa0 += *e0 * a[j];
        sb0 += *e0 * b[j];
        sa1 += *e1 * a[j];
        sb1 += *e1 * b[j];
        oa[j] += *e0 * ai + *e1 * ak;
        ob[j] += *e0 * bi + *e1 * bk;
    }
    oa[i] += sa0;
    ob[i] += sb0;
    oa[k] += sa1;
    ob[k] += sb1;
}

/// Vectors of the BFGS update (see [`packed_pass`]).
struct UpdateVecs<'a> {
    xi: &'a [f64],
    hdgrad: &'a [f64],
    dgrad: &'a [f64],
    pxi: &'a [f64],
    hdg: &'a [f64],
    dgs: &'a [f64],
}

/// RDKit update of one stored element `H[i][j]` (`j >= i`).
#[inline(always)]
fn update_elem(h: &mut f64, u: &UpdateVecs<'_>, i: usize, j: usize) {
    *h += u.pxi[i] * u.xi[j] - u.hdg[i] * u.hdgrad[j] + u.dgs[i] * u.dgrad[j];
}

/// `a + b` (`SUB = false`) or `a - b` (`SUB = true`).
#[inline(always)]
fn acc<const SUB: bool>(a: f64, b: f64) -> f64 {
    if SUB { a - b } else { a + b }
}

/// Row `i` of [`packed_pass`]: updates the stored row, finishes `out[i]`
/// with the row terms `j >= i` (all column terms `j < i` are already in it)
/// and adds this row's column term to every `out[t]`, `t > i`.
#[inline(always)]
fn packed_row<const SUB: bool>(
    h: &mut PackedSym,
    upd: Option<&UpdateVecs<'_>>,
    v: &[f64],
    out: &mut [f64],
    i: usize,
) {
    let dim = h.dim;
    let o = h.row_start(i);
    let row = &mut h.a[o..o + dim - i];
    if let Some(u) = upd {
        for (k, e) in row.iter_mut().enumerate() {
            update_elem(e, u, i, i + k);
        }
    }
    let mut s = out[i];
    for (e, &vj) in row.iter().zip(&v[i..]) {
        s = acc::<SUB>(s, e * vj);
    }
    out[i] = s;
    let vi = v[i];
    for (o, e) in out[i + 1..].iter_mut().zip(&row[1..]) {
        *o = acc::<SUB>(*o, e * vi);
    }
}

/// One sweep over the packed matrix: applies the BFGS update `upd` (if any)
/// to every stored element, and computes `out = H·v` (`SUB = false`) or
/// `out = -H·v` (`SUB = true`) for the updated `H`.
///
/// Arithmetic is identical to RDKit `BFGSOpt.h` operation by operation:
/// every `out[t]` starts from 0 and takes the products `H[t][j]·v[j]` for
/// `j = 0, 1, …` in order. The terms `j < t` come from the rows above (the
/// stored `H[j][t]`, added when row `j` is visited), the terms `j >= t`
/// from row `t` itself. The update writes RDKit's upper-triangle value.
fn packed_pass<const SUB: bool>(
    h: &mut PackedSym,
    upd: Option<&UpdateVecs<'_>>,
    v: &[f64],
    out: &mut [f64],
) {
    let dim = h.dim;
    assert!(v.len() == dim && out.len() == dim);
    if let Some(u) = upd {
        assert!(
            [u.xi, u.hdgrad, u.dgrad, u.pxi, u.hdg, u.dgs]
                .iter()
                .all(|x| x.len() == dim)
        );
    }
    // Multiplying by identity (see [`fused_pass`]); `0.0 ± x` keeps the
    // sign of zero of the full sum.
    if h.implicit_identity && upd.is_none() && v.iter().all(|x| x.is_finite()) {
        for (o, &x) in out.iter_mut().zip(v) {
            *o = acc::<SUB>(0.0, x);
        }
        return;
    }
    h.materialize();
    out.fill(0.0);
    #[cfg(target_arch = "x86_64")]
    if crate::fast::avx::available() {
        #[target_feature(enable = "avx")]
        unsafe fn avx<const SUB: bool>(
            h: &mut PackedSym,
            upd: Option<&UpdateVecs<'_>>,
            v: &[f64],
            out: &mut [f64],
        ) {
            packed_pass_lanes::<crate::fast::avx::A4, SUB>(h, upd, v, out)
        }
        // SAFETY: the CPU supports AVX (checked above).
        return unsafe { avx::<SUB>(h, upd, v, out) };
    }
    packed_pass_lanes::<V4, SUB>(h, upd, v, out)
}

/// [`packed_pass`] four rows at a time ([`packed_rows`]), with 4-wide lanes.
#[inline(always)]
fn packed_pass_lanes<V: Lane, const SUB: bool>(
    h: &mut PackedSym,
    upd: Option<&UpdateVecs<'_>>,
    v: &[f64],
    out: &mut [f64],
) {
    let dim = h.dim;
    let none = UpdateVecs {
        xi: v,
        hdgrad: v,
        dgrad: v,
        pxi: v,
        hdg: v,
        dgs: v,
    };
    let mut rest = &mut h.a[..];
    let mut r = 0;
    while r + 4 <= dim {
        let (r0, tail) = std::mem::take(&mut rest).split_at_mut(dim - r);
        let (r1, tail) = tail.split_at_mut(dim - r - 1);
        let (r2, tail) = tail.split_at_mut(dim - r - 2);
        let (r3, tail) = tail.split_at_mut(dim - r - 3);
        rest = tail;
        let rows = [r0, r1, r2, r3];
        match upd {
            Some(u) => packed_rows::<V, SUB, true>(rows, u, v, out, r),
            None => packed_rows::<V, SUB, false>(rows, &none, v, out, r),
        }
        r += 4;
    }
    for i in r..dim {
        packed_row::<SUB>(h, upd, v, out, i);
    }
}

/// Rows `r..r+4` of [`packed_pass_lanes`] (`rows[k]` = stored
/// `H[r+k][r+k..dim]`); the update is applied only if `UPD`. Each output
/// still receives its terms one by one in the order of [`packed_row`]: the
/// 4×4 diagonal block is done row by row, then for every group of four
/// columns `c ≥ r+4` the column terms of the four rows are added to
/// `out[c..c+4]` in row order, and the row terms of the four rows (one
/// running sum per lane, after a 4×4 transpose of the products) in column
/// order.
#[inline(always)]
fn packed_rows<V: Lane, const SUB: bool, const UPD: bool>(
    rows: [&mut [f64]; 4],
    u: &UpdateVecs<'_>,
    v: &[f64],
    out: &mut [f64],
    r: usize,
) {
    // macros, not closures: closures would not inherit the caller's target features
    macro_rules! ld {
        ($s:expr) => {{
            let s: &[f64; 4] = $s;
            V::from_fn(|l| s[l])
        }};
    }
    macro_rules! vacc {
        ($a:expr, $b:expr) => {
            if SUB { $a - $b } else { $a + $b }
        };
    }
    /// The elements of the rows `r..r+4`, and those behind.
    #[inline(always)]
    fn split(w: &[f64], r: usize) -> (&[f64; 4], &[f64]) {
        w[r..].split_first_chunk().expect("four rows left")
    }
    let (vr, v) = split(v, r);
    let ((xr, x), (hdr, hd), (dgr, dg)) = (split(u.xi, r), split(u.hdgrad, r), split(u.dgrad, r));
    let ((p, _), (q, _), (t, _)) = (split(u.pxi, r), split(u.hdg, r), split(u.dgs, r));
    let (or, out) = out[r..]
        .split_first_chunk_mut::<4>()
        .expect("four rows left");
    // `H[r+k][c]` after the update, `x`, `hd`, `dg` = elements `c` of the vectors
    macro_rules! elem {
        ($e:expr, $k:expr, $x:expr, $hd:expr, $dg:expr) => {{
            let e: &mut f64 = $e;
            if UPD {
                *e += p[$k] * $x - q[$k] * $hd + t[$k] * $dg;
            }
            *e
        }};
    }
    // diagonal block; `s` = running row sums
    let mut s = *or;
    macro_rules! diagonal {
        ($row:expr, $k:literal) => {{
            let (head, tail) = $row
                .split_first_chunk_mut::<{ 4 - $k }>()
                .expect("rows of a packed matrix");
            for l in 0..4 - $k {
                let j = $k + l;
                let e = elem!(&mut head[l], $k, xr[j], hdr[j], dgr[j]);
                s[$k] = acc::<SUB>(s[$k], e * vr[j]);
                if l > 0 {
                    s[j] = acc::<SUB>(s[j], e * vr[$k]);
                }
            }
            tail
        }};
    }
    let [t0, t1, t2, t3] = rows;
    let (t0, t1) = (diagonal!(t0, 0), diagonal!(t1, 1));
    let (t2, t3) = (diagonal!(t2, 2), diagonal!(t3, 3));
    // columns `c ≥ r+4`
    let ((h0, e0), (h1, e1)) = (t0.as_chunks_mut::<4>(), t1.as_chunks_mut::<4>());
    let ((h2, e2), (h3, e3)) = (t2.as_chunks_mut::<4>(), t3.as_chunks_mut::<4>());
    let ((oc, oe), (vc, ve)) = (out.as_chunks_mut::<4>(), v.as_chunks::<4>());
    let ((xc, xe), (hc, he), (dc, de)) =
        (x.as_chunks::<4>(), hd.as_chunks::<4>(), dg.as_chunks::<4>());
    let mut sums = ld!(&s);
    let hs = h0.iter_mut().zip(h1).zip(h2).zip(h3);
    for (((((h0, h1), h2), h3), (oc, vc)), ((xc, hc), dc)) in
        hs.zip(oc.iter_mut().zip(vc)).zip(xc.iter().zip(hc).zip(dc))
    {
        let mut a = [ld!(h0), ld!(h1), ld!(h2), ld!(h3)];
        if UPD {
            let (x, hd, dg) = (ld!(xc), ld!(hc), ld!(dc));
            for k in 0..4 {
                a[k] = a[k] + ((x * p[k] - hd * q[k]) + dg * t[k]);
            }
            a[0].write(h0);
            a[1].write(h1);
            a[2].write(h2);
            a[3].write(h3);
        }
        let mut o = ld!(oc);
        for k in 0..4 {
            o = vacc!(o, a[k] * vr[k]);
        }
        o.write(oc);
        let vv = ld!(vc);
        let [a0, a1, a2, a3] = a;
        for x in V::transpose4([a0 * vv, a1 * vv, a2 * vv, a3 * vv]) {
            sums = vacc!(sums, x);
        }
    }
    sums.write(&mut s);
    // the last `(dim - r) % 4` columns
    for (c, o) in oe.iter_mut().enumerate() {
        for (k, e) in [&mut *e0, &mut *e1, &mut *e2, &mut *e3]
            .into_iter()
            .enumerate()
        {
            let e = elem!(&mut e[c], k, xe[c], he[c], de[c]);
            *o = acc::<SUB>(*o, e * vr[k]);
            s[k] = acc::<SUB>(s[k], e * ve[c]);
        }
    }
    *or = s;
}

/// Scratch vectors of [`minimize_bfgs`] (one allocation).
struct BfgsWork {
    dim: usize,
    buf: Vec<f64>,
}

impl BfgsWork {
    fn new(dim: usize, n: usize) -> Self {
        BfgsWork {
            dim,
            buf: vec![0.0; n * dim],
        }
    }
    fn split<const N: usize>(&mut self) -> [&mut [f64]; N] {
        assert_eq!(self.buf.len(), N * self.dim);
        let mut it = self.buf.chunks_exact_mut(self.dim.max(1));
        std::array::from_fn(|_| it.next().unwrap_or(&mut []))
    }
}

/// How [`minimize_bfgs_impl`] traverses the inverse Hessian.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HessianPass {
    /// One sweep per iteration ([`fused_pass`]): fastest, agrees with RDKit
    /// to rounding.
    Fused,
    /// RDKit's products and sums in RDKit's order ([`packed_pass`], two
    /// sweeps per iteration): bit-identical to RDKit. For minimizations that
    /// stop far from convergence or decide between basins, where rounding
    /// differences grow to visible ones (the distance-geometry embedder).
    RdkitOrder,
}

/// The BFGS inverse Hessian update and the new direction `-H·grad` (into
/// `dir`), operation by operation as in RDKit `BFGSOpt.h`. `dgrad` is
/// overwritten like there; `hess_dgrad` and `scaled` are scratch.
fn rdkit_order_direction(
    h: &mut PackedSym,
    [grad, xi]: [&[f64]; 2],
    dgrad: &mut [f64],
    hess_dgrad: &mut [f64],
    scaled: [&mut [f64]; 3],
    dir: &mut [f64],
) {
    packed_pass::<false>(h, None, dgrad, hess_dgrad);
    let (mut fac, mut fae, mut sum_dgrad, mut sum_xi) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..h.dim {
        fac += dgrad[i] * xi[i];
        fae += dgrad[i] * hess_dgrad[i];
        sum_dgrad += dgrad[i] * dgrad[i];
        sum_xi += xi[i] * xi[i];
    }
    if fac > (EPS * sum_dgrad * sum_xi).sqrt() {
        let [pxi, hdg, dgs] = scaled;
        fac = 1.0 / fac;
        let fad = 1.0 / fae;
        for i in 0..h.dim {
            dgrad[i] = fac * xi[i] - fad * hess_dgrad[i];
            pxi[i] = fac * xi[i];
            hdg[i] = fad * hess_dgrad[i];
            dgs[i] = fae * dgrad[i];
        }
        let upd = UpdateVecs {
            xi,
            hdgrad: hess_dgrad,
            dgrad,
            pxi,
            hdg,
            dgs,
        };
        packed_pass::<true>(h, Some(&upd), grad, dir);
    } else {
        packed_pass::<true>(h, None, grad, dir);
    }
}

/// RDKit BFGS minimization.
///
/// Same algorithm as RDKit `BFGSOpt.h` (line search, inverse Hessian
/// update, convergence tests), with the symmetric inverse Hessian kept as a
/// packed upper triangle (half the memory, see [`PackedSym`]) and traversed
/// once per iteration: the update of iteration `k` is applied by the sweep
/// of iteration `k + 1` that also computes `H·dgrad` and `H·grad`
/// ([`fused_pass`]); the new direction `-H'·grad` is formed from `H·grad`
/// and the rank-2 update terms. Results agree with RDKit to rounding; the
/// distance-geometry embedder uses [`HessianPass::RdkitOrder`] instead, which
/// agrees bit for bit.
///
/// `(point dimension, cap)` for [`linear_search`] from the force field's hint.
fn point_step_limit(ff: &dyn ForceField) -> Option<(usize, f64)> {
    ff.max_point_step()
        .filter(|c| c.is_finite() && *c > 0.0)
        .map(|c| (ff.dimension().max(1), c))
}

/// With `opts.force_tol <= 0` it runs in endless mode (see
/// [`MinimizeOptions::force_tol`]): no convergence test, no iteration
/// limit, and a stalled line search resets the inverse Hessian to identity
/// instead of returning; only the observer can stop it.
pub fn minimize_bfgs(
    ff: &dyn ForceField,
    pos: &mut [f64],
    opts: &MinimizeOptions,
    observer: &mut dyn Observer,
) -> MinimizeResult {
    minimize_bfgs_impl(
        ff,
        pos,
        opts,
        opts.is_endless(),
        HessianPass::Fused,
        observer,
    )
}

/// [`minimize_bfgs`] with endless mode chosen explicitly (`false` keeps the
/// RDKit semantics for any `force_tol`, as the distance-geometry embedder needs).
pub(crate) fn minimize_bfgs_impl(
    ff: &dyn ForceField,
    pos: &mut [f64],
    opts: &MinimizeOptions,
    endless: bool,
    hessian_pass: HessianPass,
    observer: &mut dyn Observer,
) -> MinimizeResult {
    let dim = pos.len();
    let scaling = opts.rdkit_grad_scaling;
    let mut work = BfgsWork::new(dim, 9);
    let [
        grad,
        mut dgrad,
        mut hess_dgrad,
        mut xi,
        mut new_pos,
        hess_grad,
        mut up_xi,
        mut up_hd,
        mut up_w,
    ] = work.split::<9>();
    let mut inv_hessian = PackedSym::identity(dim);
    // `fac` of the update pending in `up_*`
    let mut pending: Option<f64> = None;

    let mut fp = ff.energy(pos);
    calc_grad(ff, pos, grad, scaling);
    let mut sum = 0.0;
    for i in 0..dim {
        xi[i] = -grad[i];
        sum += pos[i] * pos[i];
    }
    let max_step = MAXSTEP * sum.sqrt().max(dim as f64);
    let point_step = point_step_limit(ff);
    let mut func_val = fp;
    let max_iters = if endless { usize::MAX } else { opts.max_iters };
    let mut stalled = false;
    let adaptive = opts.algorithm == Algorithm::AdaptiveBfgs;
    let mut initial_lambda = 1.0;
    for iter in 1..=max_iters {
        let (status, fv, lambda) = linear_search(
            ff,
            pos,
            fp,
            grad,
            xi,
            new_pos,
            max_step,
            point_step,
            initial_lambda,
        );
        // Allow the next direction to take a larger step, up to the full step.
        initial_lambda = if adaptive && status == 0 {
            (1.5 * lambda).clamp(1e-3, 1.0)
        } else {
            1.0
        };
        func_val = fv;
        if status < 0 {
            if endless {
                // bad direction: restart from steepest descent
                inv_hessian.reset_identity();
                pending = None;
                for (x, g) in xi.iter_mut().zip(grad.iter()) {
                    *x = -g;
                }
                if endless_restart(observer, iter, pos, fp, grad, stalled) {
                    return MinimizeResult {
                        status: MinimizeStatus::Cancelled,
                        energy: fp,
                        iterations: iter,
                        grad_rms: 0.0,
                    };
                }
                stalled = true;
                continue;
            }
            // bad direction: reset to steepest descent once, otherwise stop
            return MinimizeResult {
                status: MinimizeStatus::Converged,
                energy: fp,
                iterations: iter,
                grad_rms: 0.0,
            };
        }
        fp = func_val;
        let mut test: f64 = 0.0;
        for i in 0..dim {
            xi[i] = new_pos[i] - pos[i];
            pos[i] = new_pos[i];
            let t = xi[i].abs() / pos[i].abs().max(1.0);
            if t > test {
                test = t;
            }
        }
        dgrad.copy_from_slice(grad);
        ff.on_accepted_step(pos);
        if test < TOLX {
            if endless {
                // no measurable step: restart from steepest descent
                initial_lambda = 1.0;
                calc_grad(ff, pos, grad, scaling);
                inv_hessian.reset_identity();
                pending = None;
                for (x, g) in xi.iter_mut().zip(grad.iter()) {
                    *x = -g;
                }
                if endless_restart(observer, iter, pos, fp, grad, stalled) {
                    return MinimizeResult {
                        status: MinimizeStatus::Cancelled,
                        energy: fp,
                        iterations: iter,
                        grad_rms: 0.0,
                    };
                }
                stalled = true;
                continue;
            }
            notify(observer, iter, pos, fp, grad);
            return MinimizeResult {
                status: MinimizeStatus::Converged,
                energy: fp,
                iterations: iter,
                grad_rms: 0.0,
            };
        }
        stalled = false;
        let grad_scale = calc_grad(ff, pos, grad, scaling);
        let converged = !endless && grad_converged(grad, pos, func_val, grad_scale, opts.force_tol);
        for (d, g) in dgrad.iter_mut().zip(grad.iter()) {
            *d = g - *d;
        }
        if notify(observer, iter, pos, fp, grad) {
            return MinimizeResult {
                status: MinimizeStatus::Cancelled,
                energy: fp,
                iterations: iter,
                grad_rms: 0.0,
            };
        }
        if converged {
            return MinimizeResult {
                status: MinimizeStatus::Converged,
                energy: fp,
                iterations: iter,
                grad_rms: 0.0,
            };
        }
        if iter == max_iters {
            break;
        }
        if hessian_pass == HessianPass::RdkitOrder {
            // `up_*` and `hess_grad` serve as scratch; nothing stays pending
            rdkit_order_direction(
                &mut inv_hessian,
                [&*grad, &*xi],
                dgrad,
                hess_dgrad,
                [&mut *up_xi, &mut *up_hd, &mut *up_w],
                new_pos,
            );
            std::mem::swap(&mut xi, &mut new_pos);
            continue;
        }
        // apply the previous update; `H·dgrad` and `H·grad` in the same sweep
        let upd = pending.map(|fac| Update {
            xi: up_xi,
            hd: up_hd,
            w: up_w,
            fac,
        });
        fused_pass(
            &mut inv_hessian,
            upd.as_ref(),
            dgrad,
            grad,
            hess_dgrad,
            hess_grad,
        );
        let (mut fac, mut fae, mut sum_dgrad, mut sum_xi) = (0.0, 0.0, 0.0, 0.0);
        for i in 0..dim {
            fac += dgrad[i] * xi[i];
            fae += dgrad[i] * hess_dgrad[i];
            sum_dgrad += dgrad[i] * dgrad[i];
            sum_xi += xi[i] * xi[i];
        }
        // New direction `-H'·grad` into `new_pos` (free until the next line
        // search) for the updated `H' = H + xi·wᵀ − fac·hd·xiᵀ` (see
        // [`Update`]): `H'·grad = H·grad + (w·grad)·xi − fac·(xi·grad)·hd`.
        if fac > (EPS * sum_dgrad * sum_xi).sqrt() {
            fac = 1.0 / fac;
            let fw = fac + fae * fac * fac;
            let (mut wg, mut xg) = (0.0, 0.0);
            for i in 0..dim {
                dgrad[i] = fw * xi[i] - fac * hess_dgrad[i];
                wg += dgrad[i] * grad[i];
                xg += xi[i] * grad[i];
            }
            let fx = fac * xg;
            for i in 0..dim {
                new_pos[i] = -(hess_grad[i] + wg * xi[i] - fx * hess_dgrad[i]);
            }
            std::mem::swap(&mut xi, &mut up_xi);
            std::mem::swap(&mut hess_dgrad, &mut up_hd);
            std::mem::swap(&mut dgrad, &mut up_w);
            pending = Some(fac);
        } else {
            for (d, hg) in new_pos.iter_mut().zip(hess_grad.iter()) {
                *d = -hg;
            }
            pending = None;
        }
        std::mem::swap(&mut xi, &mut new_pos);
    }
    MinimizeResult {
        status: MinimizeStatus::MaxIterations,
        energy: func_val,
        iterations: opts.max_iters,
        grad_rms: 0.0,
    }
}

/// Ring buffer of the last `m` L-BFGS correction pairs, preallocated.
struct LbfgsHistory {
    dim: usize,
    m: usize,
    s: Vec<f64>,
    y: Vec<f64>,
    rho: Vec<f64>,
    /// Slot of the oldest pair.
    head: usize,
    len: usize,
}

impl LbfgsHistory {
    fn new(dim: usize, m: usize) -> Self {
        LbfgsHistory {
            dim,
            m,
            s: vec![0.0; m * dim],
            y: vec![0.0; m * dim],
            rho: vec![0.0; m],
            head: 0,
            len: 0,
        }
    }
    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }
    /// Slot of the `k`-th oldest pair.
    fn slot(&self, k: usize) -> usize {
        (self.head + k) % self.m
    }
    /// Slot to write the next pair into (dropping the oldest when full).
    fn push_slot(&mut self) -> usize {
        if self.len == self.m {
            let s = self.head;
            self.head = (self.head + 1) % self.m;
            s
        } else {
            self.len += 1;
            self.slot(self.len - 1)
        }
    }
    fn s(&self, slot: usize) -> &[f64] {
        &self.s[slot * self.dim..(slot + 1) * self.dim]
    }
    fn y(&self, slot: usize) -> &[f64] {
        &self.y[slot * self.dim..(slot + 1) * self.dim]
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// L-BFGS (two-loop recursion) with the same line search and convergence
/// criteria as [`minimize_bfgs`]. With `opts.force_tol <= 0` it runs in
/// endless mode like [`minimize_bfgs`] (a stalled line search clears the
/// correction history instead of returning).
pub fn minimize_lbfgs(
    ff: &dyn ForceField,
    pos: &mut [f64],
    opts: &MinimizeOptions,
    m: usize,
    observer: &mut dyn Observer,
) -> MinimizeResult {
    minimize_lbfgs_impl(ff, pos, opts, m, opts.is_endless(), observer)
}

/// [`minimize_lbfgs`] with endless mode chosen explicitly.
pub(crate) fn minimize_lbfgs_impl(
    ff: &dyn ForceField,
    pos: &mut [f64],
    opts: &MinimizeOptions,
    m: usize,
    endless: bool,
    observer: &mut dyn Observer,
) -> MinimizeResult {
    let dim = pos.len();
    // A finite run can retain at most one correction per continuing iteration.
    let m = if endless {
        m.max(1)
    } else {
        m.max(1).min(opts.max_iters.saturating_sub(1))
    };
    let scaling = opts.rdkit_grad_scaling;
    let mut work = BfgsWork::new(dim, 5);
    let [grad, new_pos, xi, s, y] = work.split::<5>();
    let mut hist = LbfgsHistory::new(dim, m);
    let mut gamma = 1.0;

    let mut fp = ff.energy(pos);
    calc_grad(ff, pos, grad, scaling);
    for (x, g) in xi.iter_mut().zip(grad.iter()) {
        *x = -g;
    }
    let sum: f64 = pos.iter().map(|p| p * p).sum();
    let max_step = MAXSTEP * sum.sqrt().max(dim as f64);
    let point_step = point_step_limit(ff);
    let mut alpha = vec![0.0; m];
    let max_iters = if endless { usize::MAX } else { opts.max_iters };
    let mut stalled = false;
    for iter in 1..=max_iters {
        let (status, fv, _) =
            linear_search(ff, pos, fp, grad, xi, new_pos, max_step, point_step, 1.0);
        if status < 0 {
            if endless {
                // bad direction: restart from steepest descent
                hist.clear();
                for (x, g) in xi.iter_mut().zip(grad.iter()) {
                    *x = -g;
                }
                if endless_restart(observer, iter, pos, fp, grad, stalled) {
                    return MinimizeResult {
                        status: MinimizeStatus::Cancelled,
                        energy: fp,
                        iterations: iter,
                        grad_rms: 0.0,
                    };
                }
                stalled = true;
                continue;
            }
            if hist.len == 0 {
                return MinimizeResult {
                    status: MinimizeStatus::Converged,
                    energy: fp,
                    iterations: iter,
                    grad_rms: 0.0,
                };
            }
            // reset memory, retry steepest descent next iteration
            hist.clear();
            for (x, g) in xi.iter_mut().zip(grad.iter()) {
                *x = -g;
            }
            continue;
        }
        fp = fv;
        let mut test: f64 = 0.0;
        for i in 0..dim {
            s[i] = new_pos[i] - pos[i];
            pos[i] = new_pos[i];
            test = test.max(s[i].abs() / pos[i].abs().max(1.0));
        }
        ff.on_accepted_step(pos);
        if test < TOLX {
            if endless {
                // no measurable step: restart from steepest descent
                calc_grad(ff, pos, grad, scaling);
                hist.clear();
                for (x, g) in xi.iter_mut().zip(grad.iter()) {
                    *x = -g;
                }
                if endless_restart(observer, iter, pos, fp, grad, stalled) {
                    return MinimizeResult {
                        status: MinimizeStatus::Cancelled,
                        energy: fp,
                        iterations: iter,
                        grad_rms: 0.0,
                    };
                }
                stalled = true;
                continue;
            }
            notify(observer, iter, pos, fp, grad);
            return MinimizeResult {
                status: MinimizeStatus::Converged,
                energy: fp,
                iterations: iter,
                grad_rms: 0.0,
            };
        }
        stalled = false;
        y.copy_from_slice(grad); // old gradient
        let grad_scale = calc_grad(ff, pos, grad, scaling);
        let converged = !endless && grad_converged(grad, pos, fp, grad_scale, opts.force_tol);
        if notify(observer, iter, pos, fp, grad) {
            return MinimizeResult {
                status: MinimizeStatus::Cancelled,
                energy: fp,
                iterations: iter,
                grad_rms: 0.0,
            };
        }
        if converged {
            return MinimizeResult {
                status: MinimizeStatus::Converged,
                energy: fp,
                iterations: iter,
                grad_rms: 0.0,
            };
        }
        if iter == max_iters {
            break;
        }
        let (mut sy, mut yy) = (0.0, 0.0);
        for ((yi, &g), &si) in y.iter_mut().zip(grad.iter()).zip(s.iter()) {
            *yi = g - *yi;
            sy += si * *yi;
            yy += *yi * *yi;
        }
        if sy > 1e-12 {
            let slot = hist.push_slot();
            hist.s[slot * dim..(slot + 1) * dim].copy_from_slice(s);
            hist.y[slot * dim..(slot + 1) * dim].copy_from_slice(y);
            let rho = 1.0 / sy;
            hist.rho[slot] = rho;
            gamma = 1.0 / (rho * yy);
        }
        // two-loop recursion
        xi.copy_from_slice(grad);
        let k = hist.len;
        for idx in (0..k).rev() {
            let sl = hist.slot(idx);
            let a = hist.rho[sl] * dot(hist.s(sl), xi);
            alpha[idx] = a;
            for (x, yi) in xi.iter_mut().zip(hist.y(sl)) {
                *x -= a * yi;
            }
        }
        if k > 0 {
            xi.iter_mut().for_each(|x| *x *= gamma);
        }
        for idx in 0..k {
            let sl = hist.slot(idx);
            let b = hist.rho[sl] * dot(hist.y(sl), xi);
            for (x, si) in xi.iter_mut().zip(hist.s(sl)) {
                *x += (alpha[idx] - b) * si;
            }
        }
        xi.iter_mut().for_each(|x| *x = -*x);
    }
    MinimizeResult {
        status: MinimizeStatus::MaxIterations,
        energy: fp,
        iterations: opts.max_iters,
        grad_rms: 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::{
        PackedSym, Update, V4, fused_pass, linear_search, packed_pass_lanes, rdkit_order_direction,
    };
    use crate::ff::{Contrib, ContribForceField};

    #[test]
    fn inverse_hessian_materializes_on_update() {
        let mut h = PackedSym::identity(3);
        let a = [1.0, 2.0, 3.0];
        let b = [4.0, 5.0, 6.0];
        let (mut oa, mut ob) = ([0.0; 3], [0.0; 3]);
        fused_pass(&mut h, None, &a, &b, &mut oa, &mut ob);
        assert!(h.a.is_empty());
        assert_eq!((oa, ob), (a, b));

        let update = Update {
            xi: &[1.0, 0.0, 0.0],
            hd: &[0.0; 3],
            w: &[1.0, 0.0, 0.0],
            fac: 1.0,
        };
        fused_pass(&mut h, Some(&update), &a, &b, &mut oa, &mut ob);
        assert_eq!((oa, ob), ([2.0, 2.0, 3.0], [8.0, 5.0, 6.0]));

        h.reset_identity();
        fused_pass(&mut h, None, &a, &b, &mut oa, &mut ob);
        assert_eq!((oa, ob), (a, b));
        fused_pass(&mut h, Some(&update), &a, &b, &mut oa, &mut ob);
        assert_eq!((oa, ob), ([2.0, 2.0, 3.0], [8.0, 5.0, 6.0]));
    }

    /// The inverse Hessian update and new direction with the loops of RDKit
    /// `BFGSOpt.h` (full matrix, scalar path).
    fn rdkit_direction(h: &mut [f64], grad: &[f64], dgrad: &[f64], xi: &[f64]) -> Vec<f64> {
        let n = grad.len();
        let mut dgrad = dgrad.to_vec();
        let mut hd = vec![0.0; n];
        let (mut fac, mut fae, mut sum_dgrad, mut sum_xi) = (0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            for j in 0..n {
                hd[i] += h[i * n + j] * dgrad[j];
            }
            fac += dgrad[i] * xi[i];
            fae += dgrad[i] * hd[i];
            sum_dgrad += dgrad[i] * dgrad[i];
            sum_xi += xi[i] * xi[i];
        }
        if fac > (super::EPS * sum_dgrad * sum_xi).sqrt() {
            fac = 1.0 / fac;
            let fad = 1.0 / fae;
            for i in 0..n {
                dgrad[i] = fac * xi[i] - fad * hd[i];
            }
            for i in 0..n {
                let (pxi, hdgi, dgi) = (fac * xi[i], fad * hd[i], fae * dgrad[i]);
                for j in i..n {
                    h[i * n + j] += pxi * xi[j] - hdgi * hd[j] + dgi * dgrad[j];
                    h[j * n + i] = h[i * n + j];
                }
            }
        }
        (0..n)
            .map(|i| (0..n).fold(0.0, |s, j| s - h[i * n + j] * grad[j]))
            .collect()
    }

    #[test]
    fn rdkit_order_is_bit_identical() {
        let mut rng = crate::distgeom::rng::DoubleSource::new(7);
        for n in 1..=23 {
            let mut full = vec![0.0; n * n];
            for i in 0..n {
                full[i * n + i] = 1.0;
            }
            let mut h = PackedSym::identity(n);
            for step in 0..6 {
                let mut vector = || (0..n).map(|_| rng.next_f64() - 0.5).collect::<Vec<_>>();
                let (grad, mut dgrad, noise) = (vector(), vector(), vector());
                // mostly positive curvature, so that the update is applied;
                // the opposite sign (no update) at step 3
                let sign = if step == 3 { -1.0 } else { 1.0 };
                let xi: Vec<f64> = dgrad
                    .iter()
                    .zip(&noise)
                    .map(|(d, e)| sign * d + 0.1 * e)
                    .collect();
                let expected = rdkit_direction(&mut full, &grad, &dgrad, &xi);
                let [mut hd, mut a, mut b, mut c, mut dir] = [(); 5].map(|_| vec![0.0; n]);
                rdkit_order_direction(
                    &mut h,
                    [&grad, &xi],
                    &mut dgrad,
                    &mut hd,
                    [&mut a, &mut b, &mut c],
                    &mut dir,
                );
                assert_eq!(dir, expected, "dimension {n}, step {step}");
                // the kernel without AVX
                if !h.implicit_identity {
                    dir.fill(0.0);
                    packed_pass_lanes::<V4, true>(&mut h, None, &grad, &mut dir);
                    assert_eq!(dir, expected, "portable, dimension {n}, step {step}");
                }
            }
        }
    }

    struct Rosen;
    impl Contrib for Rosen {
        fn energy(&self, p: &[f64]) -> f64 {
            (1.0 - p[0]).powi(2) + 100.0 * (p[1] - p[0] * p[0]).powi(2) + p[2] * p[2]
        }
        fn grad(&self, p: &[f64], g: &mut [f64]) {
            g[0] += -2.0 * (1.0 - p[0]) - 400.0 * p[0] * (p[1] - p[0] * p[0]);
            g[1] += 200.0 * (p[1] - p[0] * p[0]);
            g[2] += 2.0 * p[2];
        }
    }

    #[test]
    fn line_search_interpolates_from_a_nonunit_step() {
        let mut ff = ContribForceField::new(1, 3);
        ff.add_contrib(Box::new(Rosen));
        let pos = [1.0, 1.0, 1.0];
        let mut dir = [0.0, 0.0, -4.0];
        let mut next = [0.0; 3];
        let (status, energy, lambda) = linear_search(
            &ff,
            &pos,
            1.0,
            &[0.0, 0.0, 2.0],
            &mut dir,
            &mut next,
            10.0,
            None,
            0.75,
        );
        assert_eq!((status, energy, lambda), (0, 0.0, 0.25));
        assert_eq!(next, [1.0, 1.0, 0.0]);
    }

    #[test]
    fn lbfgs_history_is_bounded_by_iteration_limit() {
        let mut ff = ContribForceField::new(1, 3);
        ff.add_contrib(Box::new(Rosen));
        let mut small = [-1.2, 1.0, 0.5];
        let mut large = small;
        let mut opts = MinimizeOptions {
            max_iters: 2,
            algorithm: Algorithm::Lbfgs(1),
            ..Default::default()
        };
        let a = minimize(&ff, &mut small, &opts, &mut NoObserver);
        opts.algorithm = Algorithm::Lbfgs(usize::MAX);
        let b = minimize(&ff, &mut large, &opts, &mut NoObserver);
        assert_eq!(a.iterations, 2);
        assert_eq!(a.status, b.status);
        assert_eq!(a.iterations, b.iterations);
        assert_eq!(a.energy, b.energy);
        assert_eq!(small, large);
    }

    #[test]
    fn rosenbrock() {
        for alg in [
            Algorithm::Bfgs,
            Algorithm::AdaptiveBfgs,
            Algorithm::Lbfgs(5),
        ] {
            let mut ff = ContribForceField::new(1, 3);
            ff.add_contrib(Box::new(Rosen));
            let mut p = vec![-1.2, 1.0, 0.5];
            let opts = MinimizeOptions {
                max_iters: 2000,
                force_tol: 1e-8,
                algorithm: alg,
                ..Default::default()
            };
            let r = minimize(&ff, &mut p, &opts, &mut NoObserver);
            assert!(
                (p[0] - 1.0).abs() < 1e-3 && (p[1] - 1.0).abs() < 1e-3,
                "{alg:?} {p:?} {r:?}"
            );
        }
    }
}
