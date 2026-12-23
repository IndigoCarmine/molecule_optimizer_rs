//! AM1-BCC against AmberTools (`tools/gen_bcc_reference.py`).

use molecule_optimizer_rs::mopac::{Am1Builder, am1_bcc_charges, bond_charge_corrections};
use molecule_optimizer_rs::{Molecule, io};
use rayon::prelude::*;

fn floats(s: &str) -> Vec<f64> {
    s.split_whitespace().map(|x| x.parse().unwrap()).collect()
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// am1bcc does not average the corrections over equivalent atoms, so atoms
/// with equal surroundings are compared by their mean.
fn averaged(m: &Molecule, q: &[f64]) -> Vec<f64> {
    let mut c: Vec<String> = m.atoms().iter().map(|a| a.symbol().to_string()).collect();
    for _ in 0..5 {
        c = (0..c.len())
            .map(|i| {
                let mut n: Vec<&str> = m.neighbors(i).map(|j| c[j].as_str()).collect();
                n.sort_unstable();
                format!("{:x}", hash(&(&c[i], n)))
            })
            .collect();
    }
    let mean = |i: usize| {
        let v: Vec<f64> = (0..q.len())
            .filter(|&j| c[j] == c[i])
            .map(|j| q[j])
            .collect();
        v.iter().sum::<f64>() / v.len() as f64
    };
    (0..q.len()).map(mean).collect()
}

fn hash(x: &impl std::hash::Hash) -> u64 {
    use std::hash::Hasher;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    x.hash(&mut h);
    h.finish()
}

/// Molecules whose corrections differ from am1bcc on purpose.
const DIFFERENT: [&str; 15] = [
    // am1bcc uses the nitro correction for N-oxides or none at all; the paper
    // has separate values for N+-O-
    "C[N+](C)(C)[O-]",
    "c1cc[n+]([O-])cc1",
    "CC=[N+](C)[O-]",
    // am1bcc takes the nitro group as two N-oxides if an O is the first atom
    "O=[N+]([O-])OC",
    // am1bcc has no value for a bond and leaves the correction out
    "CN=[N+]=[N-]",
    "c1c[n-]cn1",
    "c1ccc2nsnc2c1",
    "c1ccc2nonc2c1",
    "c1cn2ccccc2n1",
    "CC(=O)N[O-]",
    // other resonance form or bond orders guessed by antechamber
    "CS(=O)(=O)[N-]C",
    "C=C[O-]",
    "CC(C)=[OH+]",
    "c1ccn2cccc2c1",
    // Se: no parameters
    "c1cc[se]c1",
];

#[test]
fn corrections_of_functional_groups() {
    let mut bad = Vec::new();
    for m in io::read_file("tests/data/mopac/bcc.sdf").unwrap() {
        let r = averaged(&m, &floats(&m.props["BCC"]));
        let same = match bond_charge_corrections(&m) {
            Ok(q) => {
                assert!(q.iter().sum::<f64>().abs() < 1e-9);
                max_diff(&q, &r) < 3e-4
            }
            Err(e) => {
                println!("{}: {e}", m.name);
                false
            }
        };
        // a carbanion has no atom type
        let expected = !DIFFERENT.contains(&m.name.as_str()) && m.name != "CC(=O)[CH-]C(C)=O";
        if same != expected {
            bad.push(m.name.clone());
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

#[test]
fn corrections_of_benchmark_set() {
    let mols = io::read_file("benches/data/set/mmff_opt.sdf").unwrap();
    let refs = std::fs::read_to_string("tests/data/mopac/bcc_set.tsv").unwrap();
    assert_eq!(mols.len(), refs.lines().count());
    for (m, r) in mols.iter().zip(refs.lines()) {
        let d = max_diff(
            &bond_charge_corrections(m).unwrap(),
            &averaged(m, &floats(r)),
        );
        // see DIFFERENT: an O is the first atom
        assert_eq!(d < 3e-4, m.name != "nitrobenzene", "{}: {d}", m.name);
    }
}

#[test]
fn charges() {
    let bad: Vec<String> = io::read_file("tests/data/mopac/am1bcc.sdf")
        .unwrap()
        .par_iter()
        .filter_map(|m| {
            let q = am1_bcc_charges(m, &Am1Builder::default()).unwrap();
            let total: i32 = m.atoms().iter().map(|a| a.formal_charge as i32).sum();
            assert!((q.iter().sum::<f64>() - total as f64).abs() < 1e-6);
            let d = max_diff(&q, &averaged(m, &floats(&m.props["AM1BCC"])));
            println!("{:28} {d:.4}", m.name);
            // sqm prints its charges with three decimals; it finds another
            // conformer of dimethyl phosphate (at its geometry the charges
            // agree)
            let max = if m.name == "COP(=O)([O-])OC" {
                0.01
            } else {
                1.5e-3
            };
            (d > max).then(|| format!("{} {d:.4}", m.name))
        })
        .collect();
    assert!(bad.is_empty(), "{bad:?}");
}
