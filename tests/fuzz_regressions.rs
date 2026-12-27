//! Molecules found by `tools/rdkit_fuzz` (random molecules vs RDKit
//! 2026.09.3), kept as regression tests (`tests/data/fuzz/`).
//!
//! * MMFF aromaticity depends on the ring order; RDKit sorts the rings by
//!   size, then by atoms (rdkit/rdkit#9839), and the energy only matches
//!   with that order (a bridged naphthalene).
//! * A type-5 torsion whose fallback type has no parameters made the
//!   torsion lookup index past the equivalence levels; it is now left out with
//!   a warning.

use molecule_optimizer_rs::ff::mmff::MmffBuilder;
use molecule_optimizer_rs::ff::{ForceFieldBuilder, WarningKind};
use molecule_optimizer_rs::io::molfile::read_sdf_lenient;

#[test]
fn mmff_fuzz_regressions() {
    let text = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data/fuzz/mmff_regressions.sdf"),
    )
    .unwrap();
    let mols: Vec<_> = read_sdf_lenient(&text)
        .into_iter()
        .map(|r| r.unwrap())
        .collect();
    assert_eq!(mols.len(), 2);
    for m in &mols {
        let res = MmffBuilder::default().build_dyn(m, &[]);
        match m.props["EXPECT"].trim() {
            "energy" => {
                let want: f64 = m.props["E_MMFF94"].trim().parse().unwrap();
                let e = res
                    .unwrap_or_else(|e| panic!("{}: {e}", m.name))
                    .energy(&m.flat_coords());
                assert!(
                    (e - want).abs() / want.abs().max(1.0) < 1e-9,
                    "{}: E = {e}, RDKit {want}",
                    m.name
                );
            }
            // RDKit fails; the torsion is left out here
            "missing_torsion" => {
                let ff = res.unwrap_or_else(|e| panic!("{}: {e}", m.name));
                assert!(
                    ff.warnings().iter().any(|w| w.kind == WarningKind::Torsion),
                    "{}: {:?}",
                    m.name,
                    ff.warnings()
                );
            }
            other => panic!("unknown EXPECT {other}"),
        }
    }
}
