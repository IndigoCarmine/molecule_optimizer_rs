//! MACE through the TorchScript backend, against mace-torch's own calculator.
//!
//! Needs a model exported with `tools/mace/export_torchscript.py`, found at
//! `$MOLOPT_MACE_OFF_TS` or `models/MACE-OFF23_small.molopt.pt`; without one
//! the tests print a note and pass. Reference values:
//! `tests/data/mace/mace_off23_small.json` (`tools/mace/gen_mace_reference.py`).
#![cfg(feature = "mace")]

use molecule_optimizer_rs::calc::conformer::RandomTorsionGenerator;
use molecule_optimizer_rs::calc::{
    self, ConformerSearchOptions, OptimizeOptions, ScanCoordinate, ScanOptions,
};
use molecule_optimizer_rs::core::cell::UnitCell;
use molecule_optimizer_rs::ff::{ForceField, ForceFieldBuilder};
use molecule_optimizer_rs::io::read_molfile;
use molecule_optimizer_rs::ml::mace::{EV_TO_KCAL_PER_MOL, MaceBuilder, MaceModel, MaceOptions};
use molecule_optimizer_rs::optim::{Algorithm, MinimizeStatus};
use molecule_optimizer_rs::{Atom, Molecule};
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn model() -> Option<&'static MaceModel> {
    static M: OnceLock<Option<MaceModel>> = OnceLock::new();
    M.get_or_init(|| {
        let path = std::env::var_os("MOLOPT_MACE_OFF_TS")
            .map(PathBuf::from)
            .unwrap_or_else(|| root().join("models/MACE-OFF23_small.molopt.pt"));
        if !path.exists() {
            eprintln!("note: skipping MACE tests: no model at {}", path.display());
            return None;
        }
        Some(MaceModel::load_torchscript(&path, &MaceOptions::default()).expect("load MACE model"))
    })
    .as_ref()
}

macro_rules! model_or_skip {
    () => {
        match model() {
            Some(m) => m,
            None => return,
        }
    };
}

struct RefMol {
    name: String,
    /// Periodic records carry their cell (rows = lattice vectors).
    mol: Molecule,
    energy_ev: f64,
    forces: Vec<[f64; 3]>,
}

fn reference() -> Vec<RefMol> {
    let text =
        std::fs::read_to_string(root().join("tests/data/mace/mace_off23_small.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    v["molecules"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| {
            let mut mol = Molecule::new();
            let z = m["atomic_numbers"].as_array().unwrap();
            let pos = m["positions"].as_array().unwrap();
            for (z, p) in z.iter().zip(pos) {
                let p: Vec<f64> = p
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect();
                mol.add_atom(Atom::new(z.as_u64().unwrap() as u8), [p[0], p[1], p[2]]);
            }
            let forces = m["forces_ev_per_a"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| {
                    let f: Vec<f64> = f
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_f64().unwrap())
                        .collect();
                    [f[0], f[1], f[2]]
                })
                .collect();
            if let Some(c) = m.get("cell") {
                let v: Vec<[f64; 3]> = c
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|r| {
                        let r: Vec<f64> = r
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|x| x.as_f64().unwrap())
                            .collect();
                        [r[0], r[1], r[2]]
                    })
                    .collect();
                mol.cell = Some(UnitCell::from_vectors(v[0], v[1], v[2]).unwrap());
            }
            RefMol {
                name: m["name"].as_str().unwrap().to_string(),
                mol,
                energy_ev: m["energy_ev"].as_f64().unwrap(),
                forces,
            }
        })
        .collect()
}

fn butane() -> Molecule {
    read_molfile(&std::fs::read_to_string(root().join("examples/data/butane.mol")).unwrap())
        .unwrap()
}

#[test]
fn model_metadata() {
    let m = model_or_skip!();
    assert_eq!(m.r_max(), 4.5);
    assert_eq!(m.atomic_numbers(), &[1, 6, 7, 8, 9, 15, 16, 17, 35, 53]);
}

/// Energies and forces against mace-torch's `MACECalculator` (float64) on
/// every reference structure: isolated molecules, distorted geometries,
/// multi-molecule clusters (one past the 64-atom all-pairs limit of the
/// neighbor list) and periodic cells (orthorhombic, triclinic, narrower
/// than the cutoff).
#[test]
fn matches_mace_calculator() {
    let m = model_or_skip!();
    let refs = reference();
    assert!(
        refs.len() >= 55,
        "stale reference file: {} records",
        refs.len()
    );
    let category = |r: &RefMol| {
        if r.mol.cell.is_some() {
            "periodic"
        } else if r.name.ends_with("(distorted)") {
            "distorted"
        } else if r.name.ends_with("(dimer)") || r.name.ends_with("(cluster)") {
            "multi-molecule"
        } else {
            "molecule"
        }
    };
    // category -> (structures, max |dE| eV, max |dF| eV/Å)
    let mut worst: std::collections::BTreeMap<&str, (usize, f64, f64)> = Default::default();
    for r in &refs {
        let z: Vec<u8> = r.mol.atoms().iter().map(|a| a.atomic_num).collect();
        let idx = m.node_indices(&z).unwrap();
        let pos = r.mol.flat_coords();
        let p = m.predict(&idx, &pos, r.mol.cell.as_ref(), true).unwrap();
        let de = (p.energy_ev - r.energy_ev).abs();
        assert!(
            de < 1e-6,
            "{}: E {} vs {}",
            r.name,
            p.energy_ev,
            r.energy_ev
        );
        let mut df: f64 = 0.0;
        let f = p.forces_ev_per_a.unwrap();
        assert_eq!(f.len(), r.forces.len());
        for (a, (f, g)) in f.iter().zip(&r.forces).enumerate() {
            for k in 0..3 {
                let d = (f[k] - g[k]).abs();
                df = df.max(d);
                assert!(d < 1e-6, "{} atom {a}: F {f:?} vs {g:?}", r.name);
            }
        }
        // energy-only path gives the same energy
        let e0 = m
            .predict(&idx, &pos, r.mol.cell.as_ref(), false)
            .unwrap()
            .energy_ev;
        assert!(
            (e0 - p.energy_ev).abs() < 1e-9,
            "{}: energy-only path",
            r.name
        );
        let w = worst.entry(category(r)).or_default();
        *w = (w.0 + 1, w.1.max(de), w.2.max(df));
    }
    for (c, (n, de, df)) in &worst {
        eprintln!("{c:15} {n:3} structures: max |dE| = {de:.2e} eV, max |dF| = {df:.2e} eV/A");
    }
    for c in ["molecule", "distorted", "multi-molecule", "periodic"] {
        assert!(
            worst.contains_key(c),
            "no {c} structures in the reference file"
        );
    }
    // the periodic records must actually see their images
    let periodic: Vec<&RefMol> = refs.iter().filter(|r| r.mol.cell.is_some()).collect();
    for r in periodic {
        let z: Vec<u8> = r.mol.atoms().iter().map(|a| a.atomic_num).collect();
        let idx = m.node_indices(&z).unwrap();
        let open = m.predict(&idx, &r.mol.flat_coords(), None, false).unwrap();
        assert!(
            (open.energy_ev - r.energy_ev).abs() > 1e-3,
            "{}: cell has no effect",
            r.name
        );
    }
}

#[test]
fn force_field_units_and_breakdown() {
    let m = model_or_skip!();
    let r = &reference()[0];
    let res = calc::energy::energy(&r.mol, &MaceBuilder::new(m.clone())).unwrap();
    let z: Vec<u8> = r.mol.atoms().iter().map(|a| a.atomic_num).collect();
    let e0 = m.reference_energy(&m.node_indices(&z).unwrap());
    assert!((res.total - (r.energy_ev - e0) * EV_TO_KCAL_PER_MOL).abs() < 1e-6);
    // the reference energies are the model's isolated-atom energies
    let h = m
        .predict(&m.node_indices(&[1]).unwrap(), &[0.0; 3], None, false)
        .unwrap();
    assert!((h.energy_ev - m.atomic_energies()[0]).abs() < 1e-9);
    assert_eq!(res.breakdown.len(), 1);
    assert_eq!(res.breakdown[0].0, "MACE");
    for (g, f) in res.gradient.iter().zip(&r.forces) {
        for k in 0..3 {
            assert!((g[k] + f[k] * EV_TO_KCAL_PER_MOL).abs() < 1e-4);
        }
    }
}

#[test]
fn gradient_matches_finite_differences() {
    let m = model_or_skip!();
    let mol = butane();
    let ff = MaceBuilder::new(m.clone()).build_dyn(&mol, &[]).unwrap();
    let pos = mol.flat_coords();
    let mut grad = vec![0.0; pos.len()];
    ff.energy_grad(&pos, &mut grad);
    let h = 1e-5;
    for i in 0..pos.len() {
        let mut p = pos.clone();
        p[i] += h;
        let ep = ff.energy(&p);
        p[i] -= 2.0 * h;
        let em = ff.energy(&p);
        let fd = (ep - em) / (2.0 * h);
        assert!(
            (fd - grad[i]).abs() < 1e-4 * (1.0 + grad[i].abs()),
            "coord {i}: fd {fd} vs {}",
            grad[i]
        );
    }
}

#[test]
fn invariant_under_rotation_and_translation() {
    let m = model_or_skip!();
    let mol = butane();
    let ff = MaceBuilder::new(m.clone()).build_dyn(&mol, &[]).unwrap();
    let pos = mol.flat_coords();
    let e = ff.energy(&pos);
    let (s, c) = (0.7f64.sin(), 0.7f64.cos());
    let moved: Vec<f64> = pos
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|p| {
            [
                c * p[0] - s * p[1] + 3.0,
                s * p[0] + c * p[1] - 1.5,
                p[2] + 10.0,
            ]
        })
        .collect();
    assert!((ff.energy(&moved) - e).abs() < 1e-6);
}

#[test]
fn concurrent_evaluation_is_consistent() {
    let m = model_or_skip!();
    let mol = butane();
    let ff = MaceBuilder::new(m.clone()).build_dyn(&mol, &[]).unwrap();
    let pos = mol.flat_coords();
    let mut g0 = vec![0.0; pos.len()];
    let e0 = ff.energy_grad(&pos, &mut g0);
    let results: Vec<(f64, Vec<f64>)> = (0..32)
        .into_par_iter()
        .map(|_| {
            let mut g = vec![0.0; pos.len()];
            let e = ff.energy_grad(&pos, &mut g);
            (e, g)
        })
        .collect();
    for (e, g) in results {
        assert!((e - e0).abs() < 1e-9);
        for (a, b) in g.iter().zip(&g0) {
            assert!((a - b).abs() < 1e-9);
        }
    }
}

#[test]
fn optimize_butane() {
    let m = model_or_skip!();
    let mol = butane();
    let builder = MaceBuilder::new(m.clone());
    let e_start = calc::energy::energy(&mol, &builder).unwrap().total;
    let mut opts = OptimizeOptions::default();
    opts.minimize.max_iters = 1000;
    let res = calc::optimize::optimize(&mol, &builder, &opts).unwrap();
    assert_eq!(res.status, MinimizeStatus::Converged);
    assert!(res.energy < e_start);
}

/// Oxazole from an ETKDG structure (found by `tools/mace_fuzz`). Without a
/// per-atom step limit the first BFGS line search (RDKit step control only)
/// jumped into MACE-OFF's short-range hole and "converged" at about
/// -3e15 kcal/mol. mace-torch + ASE BFGS from the same start: -873.174085.
const OXAZOLE: &str = "c1cocn1
     RDKit          3D

  8  8  0  0  0  0  0  0  0  0999 V2000
   -0.6177    0.7135   -0.4328 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.8543   -0.3639    0.4079 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.3014   -0.9393    0.6517 O   0  0  0  0  0  0  0  0  0  0  0  0
    1.2853   -0.3255    0.0368 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.7289    0.7125   -0.6476 N   0  0  0  0  0  0  0  0  0  0  0  0
   -1.3493    1.4056   -0.8314 H   0  0  0  0  0  0  0  0  0  0  0  0
   -1.8389   -0.6265    0.7612 H   0  0  0  0  0  0  0  0  0  0  0  0
    2.3446   -0.5763    0.0541 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  2  0
  2  3  1  0
  3  4  1  0
  4  5  2  0
  5  1  1  0
  1  6  1  0
  2  7  1  0
  4  8  1  0
M  END
";

#[test]
fn step_limit_keeps_atoms_apart() {
    let m = model_or_skip!();
    let mol = read_molfile(OXAZOLE).unwrap();
    let mut opts = OptimizeOptions::default();
    opts.minimize.max_iters = 10000;
    opts.minimize.force_tol = 1e-7;
    for algorithm in [Algorithm::Bfgs, Algorithm::Lbfgs(10)] {
        opts.minimize.algorithm = algorithm;
        let res = calc::optimize::optimize(&mol, &MaceBuilder::new(m.clone()), &opts).unwrap();
        assert_eq!(res.status, MinimizeStatus::Converged, "{algorithm:?}");
        assert!(
            (res.energy - -873.174085).abs() < 1e-3,
            "{algorithm:?}: {}",
            res.energy
        );
    }
    // the limit is what prevents the collapse
    opts.minimize.algorithm = Algorithm::Bfgs;
    let builder = MaceBuilder::new(m.clone()).with_max_point_step(None);
    let res = calc::optimize::optimize(&mol, &builder, &opts).unwrap();
    assert!(res.energy < -1e6, "{}", res.energy);
}

/// Relaxed dihedral scan (the geometry is preset rigidly before each
/// minimization). A restraint far from its target would instead let the
/// first large BFGS step crush atoms together, where MACE-OFF (no
/// short-range repulsion term) has unphysical low-energy holes.
#[test]
fn relaxed_dihedral_scan() {
    let m = model_or_skip!();
    let mol = butane();
    let opts = ScanOptions {
        coordinates: vec![ScanCoordinate::Dihedral {
            i: 0,
            j: 1,
            k: 2,
            l: 3,
            values: vec![60.0, 180.0],
        }],
        ..Default::default()
    };
    let res = calc::scan::scan(&mol, &MaceBuilder::new(m.clone()), &opts).unwrap();
    for p in &res.points {
        let d = (p.achieved[0] - p.values[0] + 540.0).rem_euclid(360.0) - 180.0;
        assert!(
            d.abs() < 0.5,
            "achieved {:?} for {:?}",
            p.achieved,
            p.values
        );
    }
    let dg = res.points[0].energy - res.points[1].energy;
    eprintln!("MACE-OFF23 small butane gauche - anti = {dg:.3} kcal/mol");
    assert!(dg > 0.2 && dg < 1.5, "gauche - anti = {dg}");
}

#[test]
fn conformer_search_runs_in_parallel() {
    let m = model_or_skip!();
    let mol = butane();
    let mut opts = ConformerSearchOptions::new(Arc::new(RandomTorsionGenerator { seed: 7 }));
    opts.num_conformers = 8;
    let res = calc::conformer::conformer_search(&mol, &MaceBuilder::new(m.clone()), &opts).unwrap();
    assert_eq!(res.failed, 0);
    let best = res.global_minimum().unwrap();
    // anti butane is the MACE-OFF minimum as well
    let p = |i: usize| best.coords[i];
    let d = dihedral(p(0), p(1), p(2), p(3)).abs();
    assert!(d > 150.0, "lowest conformer dihedral {d}");
}

fn dihedral(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    let sub = |x: [f64; 3], y: [f64; 3]| [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
    let cross = |x: [f64; 3], y: [f64; 3]| {
        [
            x[1] * y[2] - x[2] * y[1],
            x[2] * y[0] - x[0] * y[2],
            x[0] * y[1] - x[1] * y[0],
        ]
    };
    let dot = |x: [f64; 3], y: [f64; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    let (b1, b2, b3) = (sub(b, a), sub(c, b), sub(d, c));
    let (n1, n2) = (cross(b1, b2), cross(b2, b3));
    let m1 = cross(n1, b2);
    let nb2 = dot(b2, b2).sqrt();
    dot(m1, n2).atan2(dot(n1, n2) * nb2).to_degrees()
}

#[test]
fn rejects_unknown_elements_and_hidden_hydrogens() {
    let m = model_or_skip!();
    let builder = MaceBuilder::new(m.clone());
    let mut na = Molecule::new();
    na.add_atom(Atom::new(11), [0.0; 3]);
    na.add_atom(Atom::new(17), [2.4, 0.0, 0.0]);
    assert!(builder.build_dyn(&na, &[]).is_err());
    let mut methane = Molecule::new();
    methane.add_atom(
        Atom {
            implicit_hs: 4,
            ..Atom::new(6)
        },
        [0.0; 3],
    );
    assert!(builder.build_dyn(&methane, &[]).is_err());
}
