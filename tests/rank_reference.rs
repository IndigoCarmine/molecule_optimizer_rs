//! Atom ranks, Kekulé structures and 2D layouts of molecules with ring
//! stereo, double bonds of unknown configuration and bridged ring systems,
//! against RDKit 2026.09.3 (`tools/gen_rank_reference.py`).
use molecule_optimizer_rs::core::BondOrder;
use molecule_optimizer_rs::depict::{Compute2DCoordsParams, compute_2d_coords};
use molecule_optimizer_rs::io;
use molecule_optimizer_rs::perception::{canonical_atom_ranks, kekulized_copy_canonical};
use serde_json::Value;

fn indices(v: &Value) -> Vec<usize> {
    serde_json::from_value(v.clone()).unwrap()
}

#[test]
fn ranks_kekule_and_layout_match_rdkit() {
    let mols =
        io::read_sdf(&std::fs::read_to_string("tests/data/rings/ranks.sdf").unwrap()).unwrap();
    let recs: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string("tests/data/rings/ranks.json").unwrap())
            .unwrap();
    assert_eq!(mols.len(), recs.len());
    for (mol, rec) in mols.iter().zip(&recs) {
        let name = &mol.name;
        assert_eq!(canonical_atom_ranks(mol), indices(&rec["ranks"]), "{name}");
        let k = kekulized_copy_canonical(mol).unwrap();
        let double: Vec<usize> = (0..k.num_bonds())
            .filter(|&b| k.bond(b).order == BondOrder::Double)
            .collect();
        assert_eq!(double, indices(&rec["kekule_double"]), "{name}");
        // ties in the layout depend on the math library, see depict_reference.rs
        if cfg!(all(
            target_os = "linux",
            target_env = "gnu",
            target_arch = "x86_64"
        )) {
            let want: Vec<[f64; 2]> = serde_json::from_value(rec["depict"].clone()).unwrap();
            let got = compute_2d_coords(mol, &Compute2DCoordsParams::default()).unwrap();
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(&want) {
                let d = (g[0] - w[0]).abs().max((g[1] - w[1]).abs());
                assert!(d < 1e-6, "{name}: {g:?} {w:?}");
            }
        }
    }
}
