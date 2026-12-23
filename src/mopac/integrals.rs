//! Two-center terms of the NDDO (sp basis) Hamiltonian.
//!
//! Written from the published equations: M. J. S. Dewar, W. Thiel, *Theor.
//! Chim. Acta* **46**, 89 (1977) (multipole model of the two-electron
//! integrals), R. S. Mulliken et al., *J. Chem. Phys.* **17**, 1248 (1949)
//! (Slater overlaps) and M. J. S. Dewar et al., *J. Am. Chem. Soc.* **107**,
//! 3902 (1985) (AM1 core repulsion), with
//! OpenMOPAC (`src/integrals`; Apache-2.0, Copyright 2021 Virginia
//! Polytechnic Institute and State University, see `LICENSE-MOPAC.txt`) as
//! the reference for conventions and details.

use super::num::Real;
use super::params::{BOHR, Element, HARTREE_EV};

/// Number of packed orbital pairs of an sp atom.
pub(crate) const NPAIR: usize = 10;

/// Packed index of the orbital pair `(i, j)` (lower triangle by rows).
#[inline(always)]
pub(crate) fn pair(i: usize, j: usize) -> usize {
    if i >= j {
        i * (i + 1) / 2 + j
    } else {
        j * (j + 1) / 2 + i
    }
}

/// Two-center integrals of an atom pair in the molecular frame (eV).
pub(crate) struct PairTerms<T> {
    /// Resonance integrals `beta[mu][lambda]`.
    pub beta: [[T; 4]; 4],
    /// `w[pair on A][pair on B]`.
    pub w: [[T; NPAIR]; NPAIR],
    /// Core-core repulsion.
    pub core: T,
}

// ---------------------------------------------------------------- overlap

/// Overlap of two Slater orbitals with parallel local axes as
/// `prefactor(R) · Σ c_ij A_i(α) B_j(β)`.
struct OverlapPoly {
    /// Normalization without the power of R/2.
    norm: f64,
    /// `n_a + n_b + 1`.
    power: i32,
    za: f64,
    zb: f64,
    /// `(i, j, c)` with nonzero `c`.
    terms: Vec<(usize, usize, f64)>,
}

/// Local-frame overlaps of an element pair: ss, sσ, σs, σσ, ππ.
pub(crate) struct Overlaps([Option<OverlapPoly>; 5]);

#[derive(Clone, Copy, PartialEq)]
enum Ang {
    S,
    Sigma,
    Pi,
}

type Poly = Vec<Vec<f64>>;

fn poly_mul(a: &Poly, b: &[(usize, usize, f64)]) -> Poly {
    let n = a.len() + 2;
    let mut r = vec![vec![0.0; n]; n];
    for (i, row) in a.iter().enumerate() {
        for (j, &c) in row.iter().enumerate() {
            if c != 0.0 {
                for &(k, l, d) in b {
                    r[i + k][j + l] += c * d;
                }
            }
        }
    }
    r
}

impl OverlapPoly {
    fn new((na, za): (usize, f64), (nb, zb): (usize, f64), a: Ang, b: Ang) -> Self {
        let norm = |n: usize, z: f64| {
            (2.0 * z).powf(n as f64 + 0.5) / (1..=2 * n).map(|k| k as f64).product::<f64>().sqrt()
        };
        // spheroidal coordinates: r_a = R/2 (ξ+η), r_b = R/2 (ξ-η),
        // dV = (R/2)³ (ξ²-η²) dξ dη dφ
        let plus = [(1, 0, 1.0), (0, 1, 1.0)];
        let minus = [(1, 0, 1.0), (0, 1, -1.0)];
        let mut p: Poly = vec![vec![1.0]];
        let mut angular = 0.5;
        match a {
            Ang::S => p = poly_mul(&p, &plus),
            Ang::Sigma => {
                p = poly_mul(&p, &[(0, 0, 1.0), (1, 1, 1.0)]);
                angular *= 3f64.sqrt();
            }
            Ang::Pi => {
                p = poly_mul(&p, &[(2, 0, 1.0), (0, 0, -1.0)]);
                p = poly_mul(&p, &[(0, 0, 1.0), (0, 2, -1.0)]);
                angular *= 1.5;
            }
        }
        match b {
            Ang::S => p = poly_mul(&p, &minus),
            Ang::Sigma => {
                p = poly_mul(&p, &[(1, 1, 1.0), (0, 0, -1.0)]);
                angular *= 3f64.sqrt();
            }
            Ang::Pi => {}
        }
        for _ in 1..na {
            p = poly_mul(&p, &plus);
        }
        for _ in 1..nb {
            p = poly_mul(&p, &minus);
        }
        let mut terms = Vec::new();
        for (i, row) in p.iter().enumerate() {
            terms.extend(
                row.iter()
                    .enumerate()
                    .filter(|(_, c)| **c != 0.0)
                    .map(|(j, &c)| (i, j, c)),
            );
        }
        OverlapPoly {
            norm: norm(na, za) * norm(nb, zb) * angular,
            power: (na + nb + 1) as i32,
            za,
            zb,
            terms,
        }
    }

    /// Overlap at the distance `r` (bohr).
    fn eval<T: Real>(&self, r: T) -> T {
        let h = r * 0.5;
        let a = aux_a(h * (self.za + self.zb));
        let b = aux_b(h * (self.za - self.zb));
        let mut s = T::cst(0.0);
        for &(i, j, c) in &self.terms {
            s = s + a[i] * b[j] * c;
        }
        for _ in 0..self.power {
            s = s * h;
        }
        s * self.norm
    }
}

const NAUX: usize = 13;

/// `A_n(α) = ∫_1^∞ xⁿ e^{-αx} dx`.
fn aux_a<T: Real>(alpha: T) -> [T; NAUX] {
    let inv = T::cst(1.0) / alpha;
    let e = (-alpha).exp() * inv;
    let mut a = [e; NAUX];
    for n in 1..NAUX {
        a[n] = e + a[n - 1] * inv * n as f64;
    }
    a
}

/// `B_n(β) = ∫_{-1}^1 xⁿ e^{-βx} dx`.
fn aux_b<T: Real>(beta: T) -> [T; NAUX] {
    let mut b = [T::cst(0.0); NAUX];
    if beta.val().abs() > NAUX as f64 {
        // upward recurrence, stable for |β| > n
        let inv = T::cst(1.0) / beta;
        let (ep, em) = (beta.exp() * inv, (-beta).exp() * inv);
        b[0] = ep - em;
        for n in 1..NAUX {
            b[n] = (if n % 2 == 0 { ep } else { -ep }) - em + b[n - 1] * inv * n as f64;
        }
    } else {
        // Σ_k (-β)^k / k! · 2/(n+k+1) for even n+k: all terms have one sign
        let mut t = T::cst(2.0);
        let mut k = 0usize;
        loop {
            for n in (k % 2..NAUX).step_by(2) {
                b[n] = b[n] + t * (1.0 / (n + k + 1) as f64);
            }
            k += 1;
            t = t * beta * (-1.0 / k as f64);
            if k as f64 > beta.val().abs() && t.val().abs() < 1e-17 && k > 3 {
                break;
            }
        }
    }
    b
}

impl Overlaps {
    pub fn new(a: &Element, b: &Element) -> Self {
        let mk = |x: Ang, y: Ang| {
            let ok = (x == Ang::S || a.norb == 4) && (y == Ang::S || b.norb == 4);
            let z = |e: &Element, g: Ang| (e.n, e.zeta[(g != Ang::S) as usize]);
            ok.then(|| OverlapPoly::new(z(a, x), z(b, y), x, y))
        };
        Overlaps([
            mk(Ang::S, Ang::S),
            mk(Ang::S, Ang::Sigma),
            mk(Ang::Sigma, Ang::S),
            mk(Ang::Sigma, Ang::Sigma),
            mk(Ang::Pi, Ang::Pi),
        ])
    }

    /// `[ss, sσ, σs, σσ, ππ]` at the distance `r` (bohr).
    pub fn eval<T: Real>(&self, r: T) -> [T; 5] {
        std::array::from_fn(|k| self.0[k].as_ref().map_or(T::cst(0.0), |p| p.eval(r)))
    }
}

// --------------------------------------------------- two-electron integrals

/// Point charges `(q, x, y, z)` of one multipole and its additive term.
struct Multipole {
    rho: f64,
    q: Vec<[f64; 4]>,
}

/// Charge distributions of an atom in the local frame.
pub(crate) struct Multipoles {
    q: Multipole,
    dip_z: Multipole,
    dip_x: Multipole,
    quad: [Multipole; 3],
    quad_xz: Multipole,
}

impl Multipoles {
    pub fn new(e: &Element) -> Self {
        let (d, g) = (e.d1, e.d2);
        let m = |k: usize, q: Vec<[f64; 4]>| Multipole { rho: e.rho[k], q };
        let axis = |i: usize, s: f64, q: f64| {
            let mut p = [q, 0.0, 0.0, 0.0];
            p[i + 1] = s;
            p
        };
        let linear = |i: usize| {
            m(
                2,
                vec![
                    axis(i, 2.0 * g, 0.25),
                    axis(i, -2.0 * g, 0.25),
                    axis(i, 0.0, -0.5),
                ],
            )
        };
        Multipoles {
            q: m(0, vec![[1.0, 0.0, 0.0, 0.0]]),
            dip_z: m(1, vec![axis(2, d, 0.5), axis(2, -d, -0.5)]),
            dip_x: m(1, vec![axis(0, d, 0.5), axis(0, -d, -0.5)]),
            quad: [linear(0), linear(1), linear(2)],
            quad_xz: m(
                2,
                vec![
                    [0.25, g, 0.0, g],
                    [-0.25, g, 0.0, -g],
                    [-0.25, -g, 0.0, g],
                    [0.25, -g, 0.0, -g],
                ],
            ),
        }
    }
}

impl Multipoles {
    /// The multipoles q, μz, Qxx, Qzz.
    fn axial(&self) -> [&Multipole; 4] {
        [&self.q, &self.dip_z, &self.quad[0], &self.quad[2]]
    }
}

/// Interaction of two multipoles with the additive terms of Dewar and Thiel;
/// `b` is displaced by `r` along z.
fn interact<T: Real>(a: &Multipole, b: &Multipole, r: T) -> T {
    let rho2 = (a.rho + b.rho).powi(2);
    let mut s = T::cst(0.0);
    for p in &a.q {
        for q in &b.q {
            let (dx, dy) = (q[1] - p[1], q[2] - p[2]);
            let dz = r + (q[3] - p[3]);
            s = s + T::cst(p[0] * q[0]) / (dz * dz + (dx * dx + dy * dy + rho2)).sqrt();
        }
    }
    s
}

const SS: usize = 0;
const SX: usize = 1;
const XX: usize = 2;
const SY: usize = 3;
const XY: usize = 4;
const YY: usize = 5;
const SZ: usize = 6;
const XZ: usize = 7;
const YZ: usize = 8;
const ZZ: usize = 9;

/// Integrals `(pair on A | pair on B)` in the local frame (z from A to B).
fn local_w<T: Real>(
    a: &Multipoles,
    b: &Multipoles,
    pa: bool,
    pb: bool,
    r: T,
) -> [[T; NPAIR]; NPAIR] {
    let zero = T::cst(0.0);
    let mut w = [[zero; NPAIR]; NPAIR];
    // distributions without angular momentum about z
    let mut t = [[zero; 4]; 4];
    for (i, x) in a
        .axial()
        .into_iter()
        .enumerate()
        .take(if pa { 4 } else { 1 })
    {
        for (j, y) in b
            .axial()
            .into_iter()
            .enumerate()
            .take(if pb { 4 } else { 1 })
        {
            t[i][j] = interact(x, y, r);
        }
    }
    // pairs as combinations of the multipoles above
    let combos: [(usize, &[usize]); 5] = [
        (SS, &[0]),
        (SZ, &[1]),
        (XX, &[0, 2]),
        (YY, &[0, 2]),
        (ZZ, &[0, 3]),
    ];
    for (p, mp) in combos.iter().take(if pa { 5 } else { 1 }) {
        for (q, mq) in combos.iter().take(if pb { 5 } else { 1 }) {
            let mut s = zero;
            for &i in *mp {
                for &j in *mq {
                    s = s + t[i][j];
                }
            }
            w[*p][*q] = s;
        }
    }
    if pa && pb {
        // quadrupoles along different transverse axes
        let xy = w[XX][YY] - t[2][2] + interact(&a.quad[0], &b.quad[1], r);
        w[XX][YY] = xy;
        w[YY][XX] = xy;
        w[XY][XY] = (w[XX][XX] - xy) * 0.5;
        let dd = interact(&a.dip_x, &b.dip_x, r);
        let dq = interact(&a.dip_x, &b.quad_xz, r);
        let qd = interact(&a.quad_xz, &b.dip_x, r);
        let qq = interact(&a.quad_xz, &b.quad_xz, r);
        for (s, p) in [(SX, XZ), (SY, YZ)] {
            w[s][s] = dd;
            w[s][p] = dq;
            w[p][s] = qd;
            w[p][p] = qq;
        }
    }
    w
}

// ------------------------------------------------------------- pair terms

/// Unit vectors of a local frame with z along `v` (length `r`):
/// `frame[axis][component]`.
fn frame<T: Real>(v: [T; 3], r: T) -> [[T; 3]; 3] {
    let z = v.map(|c| c / r);
    let k = (0..3)
        .min_by(|&i, &j| z[i].val().abs().total_cmp(&z[j].val().abs()))
        .unwrap_or(0);
    // x = e_k - (e_k·z) z, normalized
    let mut x: [T; 3] = std::array::from_fn(|i| -(z[k] * z[i]));
    x[k] = x[k] + 1.0;
    let n = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
    let x = x.map(|c| c / n);
    let y = [
        z[1] * x[2] - z[2] * x[1],
        z[2] * x[0] - z[0] * x[2],
        z[0] * x[1] - z[1] * x[0],
    ];
    [x, y, z]
}

/// Transformation of the packed pairs: `t[global][local]`.
fn pair_rotation<T: Real>(f: &[[T; 3]; 3]) -> [[T; NPAIR]; NPAIR] {
    let zero = T::cst(0.0);
    let mut t = [[zero; NPAIR]; NPAIR];
    t[SS][SS] = T::cst(1.0);
    for i in 0..3 {
        for a in 0..3 {
            t[pair(i + 1, 0)][pair(a + 1, 0)] = f[a][i];
        }
        for j in 0..=i {
            let g = pair(i + 1, j + 1);
            for a in 0..3 {
                t[g][pair(a + 1, a + 1)] = f[a][i] * f[a][j];
                for b in 0..a {
                    t[g][pair(a + 1, b + 1)] = f[a][i] * f[b][j] + f[b][i] * f[a][j];
                }
            }
        }
    }
    t
}

fn core_repulsion<T: Real>(a: &Element, b: &Element, r: T, ssss: T) -> T {
    let r = r * BOHR;
    let zz = a.core * b.core;
    let term = |e: &Element, other: &Element| {
        let x = (r * -e.alp).exp();
        // N-H and O-H
        if other.z == 1 && (e.z == 7 || e.z == 8) {
            r * x
        } else {
            x
        }
    };
    let mut g = T::cst(0.0);
    for [k, l, m] in a.gauss.iter().chain(&b.gauss) {
        let d = r + -*m;
        g = g + (d * d * -*l).exp() * *k;
    }
    (ssss * (term(a, b) + term(b, a) + 1.0) + g / r) * zz
}

/// All two-center terms of the atoms `a` at the origin and `b` at `v` (Å).
pub(crate) fn pair_terms<T: Real>(
    a: &Element,
    b: &Element,
    ma: &Multipoles,
    mb: &Multipoles,
    ov: &Overlaps,
    v: [T; 3],
) -> PairTerms<T> {
    let zero = T::cst(0.0);
    let v = v.map(|c| c * (1.0 / BOHR));
    let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let f = frame(v, r);
    let (pa, pb) = (a.norb == 4, b.norb == 4);

    let s = ov.eval(r);
    let mut beta = [[zero; 4]; 4];
    beta[0][0] = s[0] * (0.5 * (a.beta[0] + b.beta[0]));
    for i in 0..3 {
        if pb {
            beta[0][i + 1] = s[1] * f[2][i] * (0.5 * (a.beta[0] + b.beta[1]));
        }
        if pa {
            beta[i + 1][0] = s[2] * f[2][i] * (0.5 * (a.beta[1] + b.beta[0]));
        }
        if pa && pb {
            for j in 0..3 {
                let pp = s[3] * f[2][i] * f[2][j] + s[4] * (f[0][i] * f[0][j] + f[1][i] * f[1][j]);
                beta[i + 1][j + 1] = pp * (0.5 * (a.beta[1] + b.beta[1]));
            }
        }
    }

    let loc = local_w(ma, mb, pa, pb, r);
    let core = core_repulsion(a, b, r, loc[SS][SS] * HARTREE_EV);
    let rot = pair_rotation(&f);
    let (np, nq) = (a.norb * (a.norb + 1) / 2, b.norb * (b.norb + 1) / 2);
    // w = rot · loc · rotᵀ
    let mut half = [[zero; NPAIR]; NPAIR];
    for p in 0..np {
        for q in 0..nq {
            let mut x = zero;
            for k in 0..np {
                x = x + rot[p][k] * loc[k][q];
            }
            half[p][q] = x;
        }
    }
    let mut w = [[zero; NPAIR]; NPAIR];
    for p in 0..np {
        for q in 0..nq {
            let mut x = zero;
            for k in 0..nq {
                x = x + half[p][k] * rot[q][k];
            }
            w[p][q] = x * HARTREE_EV;
        }
    }
    PairTerms { beta, w, core }
}
