//! AM1 against OpenMOPAC (`tools/gen_am1_reference.py`).
//!
//! The tolerance of the gradient is wide because OpenMOPAC's default
//! derivatives are approximate (up to 0.1 kcal/mol/Å per component here, even
//! 4e-3 for H2); the unit tests check the gradient against finite
//! differences of the energy to 2e-5.

use molecule_optimizer_rs::calc::{self, OptimizeOptions};
use molecule_optimizer_rs::io::molfile::read_sdf_lenient;
use molecule_optimizer_rs::mopac::{Am1Builder, single_point};
use molecule_optimizer_rs::optim::{MinimizeOptions, MinimizeStatus};
use molecule_optimizer_rs::{Atom, Molecule};
use rayon::prelude::*;
use serde_json::Value;

struct Case {
    name: String,
    mol: Molecule,
    am1: Am1Builder,
    v: Value,
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn cases() -> Vec<Case> {
    let all: Vec<Value> = serde_json::from_str(include_str!("data/mopac/am1.json")).unwrap();
    all.into_iter()
        .map(|v| {
            let mut mol = Molecule::new();
            for (z, p) in v["z"]
                .as_array()
                .unwrap()
                .iter()
                .zip(v["xyz"].as_array().unwrap())
            {
                let p = floats(p);
                mol.add_atom(Atom::new(z.as_u64().unwrap() as u8), [p[0], p[1], p[2]]);
            }
            let am1 = Am1Builder {
                charge: Some(v["charge"].as_i64().unwrap() as i32),
                ..Default::default()
            };
            Case {
                name: v["name"].as_str().unwrap().into(),
                mol,
                am1,
                v,
            }
        })
        .collect()
}

#[test]
fn single_points() {
    let mut bad = Vec::new();
    for c in cases() {
        let r = single_point(&c.mol, &c.am1).unwrap();
        let mm = single_point(
            &c.mol,
            &Am1Builder {
                peptide_correction: true,
                ..c.am1.clone()
            },
        )
        .unwrap();
        // MOPAC prints a window of the orbitals around the HOMO
        let (eig, nocc) = (
            floats(&c.v["eigenvalues"]),
            c.v["nocc"].as_u64().unwrap() as usize,
        );
        let first = r.num_occupied - nocc;
        let g: Vec<f64> = r.gradient.concat();
        let d = [
            (r.heat_of_formation - c.v["heat"].as_f64().unwrap()).abs(),
            (mm.heat_of_formation - c.v["heat_mm"].as_f64().unwrap()).abs(),
            max_diff(&r.charges, &floats(&c.v["charges"])),
            max_diff(&g, &floats(&c.v["gradient"])),
            max_diff(&r.orbital_energies[first..first + eig.len()], &eig),
            max_diff(&r.dipole, &floats(&c.v["dipole"])),
        ];
        println!(
            "{:20} it {:3} {}",
            c.name,
            r.scf_iterations,
            d.map(|x| format!("{x:.0e}")).join(" ")
        );
        if d.iter()
            .zip([1e-3, 1e-3, 1e-4, 0.2, 1e-3, 1e-3])
            .any(|(d, t)| d.is_nan() || *d >= t)
        {
            bad.push(c.name);
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

#[test]
fn optimizations() {
    let opts = OptimizeOptions {
        minimize: MinimizeOptions {
            force_tol: 0.01,
            ..MinimizeOptions::mopac()
        },
        ..Default::default()
    };
    let run = |c: &Case| {
        let e0 = c.v["opt_heat"].as_f64().unwrap();
        // the structure optimized by MOPAC
        let mut m = c.mol.clone();
        m.set_flat_coords(&floats(&c.v["opt_xyz"]));
        let r = single_point(&m, &c.am1).unwrap();
        let gnorm = r
            .gradient
            .concat()
            .iter()
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        let dq = max_diff(&r.charges, &floats(&c.v["opt_charges"]));
        let t = std::time::Instant::now();
        let ef = calc::optimize::optimize(&c.mol, &c.am1, &opts).unwrap();
        println!(
            "{:20} at MOPAC's minimum dE {:+.0e} dq {dq:.0e} |g| {gnorm:.3}; EF {:?} {:3} {:+.0e} {:.2} s",
            c.name,
            r.heat_of_formation - e0,
            ef.status,
            ef.iterations,
            ef.energy - e0,
            t.elapsed().as_secs_f64()
        );
        // the water dimer ends in another shallow minimum
        let max = if c.name == "water_dimer" { 0.2 } else { 2e-3 };
        let ok = (r.heat_of_formation - e0).abs() < 1e-3
            && dq < 1e-4
            && gnorm < 0.3
            && ef.status == MinimizeStatus::Converged
            && ef.energy - e0 < max;
        (!ok).then(|| c.name.clone())
    };
    let bad: Vec<String> = cases().par_iter().filter_map(run).collect();
    assert!(bad.is_empty(), "{bad:?}");
}

/// Distorted structures from `tools/mopac_fuzz`: five (`--seed 1`) for which
/// DIIS from the start ends in an excited state, 40 to 100 kcal/mol too high,
/// or does not converge, one (`--seed 501`) for which the SCF converges to a
/// saddle point, 23 kcal/mol too high, and one (`--seed 7001`) for which only
/// second-order steps converge, as for the last structure, toluene stretched
/// by a factor of 1.5. `HEAT` is OpenMOPAC's, with the peptide correction.
#[test]
fn scf_finds_the_ground_state() {
    let mols = read_sdf_lenient(include_str!("data/mopac/scf.sdf"));
    assert_eq!(mols.len(), 8);
    let am1 = Am1Builder {
        peptide_correction: true,
        ..Default::default()
    };
    for m in mols {
        let m = m.unwrap();
        let heat: f64 = m.props["HEAT"].trim().parse().unwrap();
        let r = single_point(&m, &am1).unwrap();
        assert!(
            (r.heat_of_formation - heat).abs() < 1e-3,
            "{}: {} instead of {heat}",
            m.name,
            r.heat_of_formation
        );
    }
}

/// Planar ammonia is a saddle point without a gradient out of the plane.
#[test]
fn leave_saddles_makes_planar_ammonia_pyramidal() {
    let mut mol = Molecule::new();
    mol.add_atom(Atom::new(7), [0.0; 3]);
    let (x, y) = (-0.5, 0.75f64.sqrt());
    for p in [[1.0, 0.0, 0.0], [x, y, 0.0], [x, -y, 0.0]] {
        mol.add_atom(Atom::new(1), p);
    }
    let optimize = |leave_saddles| {
        let opts = OptimizeOptions {
            minimize: MinimizeOptions {
                leave_saddles,
                ..MinimizeOptions::mopac()
            },
            ..Default::default()
        };
        let r = calc::optimize::optimize(&mol, &Am1Builder::default(), &opts).unwrap();
        assert_eq!(r.status, MinimizeStatus::Converged);
        r.energy
    };
    let (planar, minimum) = (optimize(false), optimize(true));
    // OpenMOPAC from a pyramidal start
    assert!((minimum - -7.29367).abs() < 1e-3, "{minimum}");
    assert!(planar > minimum + 1.0, "{planar} {minimum}");
}
