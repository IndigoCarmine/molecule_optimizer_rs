//! AM1 element parameters and the quantities derived from them.
//!
//! The parameters (`data/mopac/am1.tsv`) and the way the derived quantities
//! are obtained follow OpenMOPAC `parameters_for_AM1_C.F90` and
//! `calpar.F90` (Apache-2.0, Copyright 2021 Virginia Polytechnic Institute
//! and State University, see `LICENSE-MOPAC.txt`). Modified: rewritten in
//! Rust; only AM1 and the elements in the table, whose values were extracted
//! with `tools/extract_am1_params.py`.

use std::sync::OnceLock;

/// CODATA 2018 values used by OpenMOPAC.
pub const BOHR: f64 = 0.529177210903;
pub const HARTREE_EV: f64 = 27.211386245988;
pub const EV_KCAL: f64 = 23.060547830619;

/// Parameters of one element (energies in eV, lengths in bohr unless noted).
#[derive(Debug, Clone)]
pub(crate) struct Element {
    pub z: u8,
    /// Principal quantum number of the valence shell.
    pub n: usize,
    /// 1 (s) or 4 (s, px, py, pz).
    pub norb: usize,
    pub core: f64,
    pub uss: f64,
    pub upp: f64,
    pub beta: [f64; 2],
    pub zeta: [f64; 2],
    /// Core repulsion exponent (1/Å).
    pub alp: f64,
    pub gss: f64,
    pub gsp: f64,
    pub gpp: f64,
    pub gp2: f64,
    pub hsp: f64,
    /// Gaussian core-core terms (K in eV·Å, L in 1/Å², M in Å).
    pub gauss: Vec<[f64; 3]>,
    /// Dipole and quadrupole charge separations.
    pub d1: f64,
    pub d2: f64,
    /// Additive terms of the monopole, dipole and quadrupole.
    pub rho: [f64; 3],
    /// Heat of formation of the atom (kcal/mol) and its AM1 energy (eV).
    pub eheat: f64,
    pub eisol: f64,
}

/// Solves `f(a) = target` for an increasing `f` by Newton iterations from the
/// asymptotic guess of OpenMOPAC.
fn solve(guess: f64, target: f64, f: impl Fn(f64) -> f64) -> f64 {
    let (mut a, mut b) = (guess, guess + 0.04);
    for _ in 0..50 {
        let (fa, fb) = (f(a), f(b));
        if (fb - fa).abs() < 1e-16 {
            break;
        }
        let c = a + (b - a) * (target - fa) / (fb - fa);
        a = b;
        b = c;
        if (b - a).abs() < 1e-13 {
            break;
        }
    }
    b
}

fn parse(line: &str) -> Option<Element> {
    let f: Vec<f64> = line
        .split('\t')
        .map(|x| x.trim().parse().ok())
        .collect::<Option<_>>()?;
    let z = f[0] as u8;
    let (n, core) = match z {
        1 => (1, 1.0),
        3..=10 => (2, z as f64 - 2.0),
        11..=18 => (3, z as f64 - 10.0),
        31..=36 => (4, z as f64 - 28.0),
        49..=54 => (5, z as f64 - 46.0),
        _ => return None,
    };
    let norb = if z == 1 { 1 } else { 4 };
    let mut e = Element {
        z,
        n,
        norb,
        core,
        uss: f[1],
        upp: f[2],
        beta: [f[3], f[4]],
        zeta: [f[5], f[6]],
        alp: f[7],
        gss: f[8],
        gsp: f[9],
        gpp: f[10],
        gp2: f[11],
        hsp: f[12],
        eheat: f[13],
        gauss: f[14..26]
            .chunks(3)
            .filter(|g| g[0] != 0.0)
            .map(|g| [g[0], g[1], g[2]])
            .collect(),
        d1: 0.0,
        d2: 0.0,
        rho: [0.5 * HARTREE_EV / f[8]; 3],
        eisol: f[1],
    };
    if norb == 4 {
        let (zs, zp, q) = (e.zeta[0], e.zeta[1], n as f64);
        e.d1 = (2.0 * q + 1.0) * (4.0 * zs * zp).powf(q + 0.5)
            / (zs + zp).powf(2.0 * q + 2.0)
            / 3f64.sqrt();
        e.d2 = ((4.0 * q * q + 6.0 * q + 2.0) / 20.0).sqrt() / zp;
        let hsp = e.hsp.max(1e-7) / HARTREE_EV;
        let hpp = (0.5 * (e.gpp - e.gp2)).max(0.1) / HARTREE_EV;
        let (dd, qq) = (e.d1 * e.d1, e.d2 * e.d2);
        let ad = solve((hsp / dd).cbrt(), hsp, |a| {
            0.5 * a - 0.5 / (4.0 * dd + 1.0 / (a * a)).sqrt()
        });
        let aq = solve((hpp / (3.0 * qq * qq)).powf(0.2), hpp, |a| {
            0.25 * a - 0.5 / (4.0 * qq + 1.0 / (a * a)).sqrt()
                + 0.25 / (8.0 * qq + 1.0 / (a * a)).sqrt()
        });
        e.rho[1] = 0.5 / ad;
        e.rho[2] = 0.5 / aq;
        // energy of the ground-state configuration s² p^k
        let k = core - 2.0;
        let l = k.min(6.0 - k);
        let pairs = 0.5 * l * (l - 1.0) / 2.0;
        e.eisol = 2.0 * e.uss
            + k * e.upp
            + e.gss
            + 2.0 * k * e.gsp
            + (k * (k - 1.0) / 2.0 + pairs) * e.gp2
            - pairs * e.gpp
            - k * e.hsp;
    }
    Some(e)
}

/// AM1 parameters of element `z`, `None` if it is not supported.
pub(crate) fn am1(z: u8) -> Option<&'static Element> {
    static TABLE: OnceLock<Vec<Element>> = OnceLock::new();
    TABLE
        .get_or_init(|| {
            include_str!("../data/mopac/am1.tsv")
                .lines()
                .filter(|l| !l.starts_with('#'))
                .filter_map(parse)
                .collect()
        })
        .iter()
        .find(|e| e.z == z)
}
