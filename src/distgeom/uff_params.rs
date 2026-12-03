//! UFF atom typing and bond rest lengths, as used by the distance-geometry
//! bounds-matrix builder for 1-2 distances.
//!
//! These are the UFF force field's own implementations
//! ([`crate::ff::uff::params`], [`crate::ff::uff::atom_typer`],
//! [`crate::ff::uff::bond_stretch`]), re-exported under the names this
//! module has always had.

use crate::core::Molecule;
use crate::ff::uff::atom_typer::atom_types_and_params;
use crate::ff::uff::params::params;

pub use crate::ff::uff::atom_typer::atom_label as uff_atom_label;
pub use crate::ff::uff::bond_stretch::calc_bond_rest_length;
pub use crate::ff::uff::params::{AtomicParams as UffAtomParams, LAMBDA};

/// Lookup by UFF label, e.g. `"C_R"`.
pub fn uff_params_by_label(label: &str) -> Option<UffAtomParams> {
    params(label).copied()
}

/// RDKit `UFF::Tools::getAtomLabel` for every atom.
pub fn uff_atom_labels(mol: &Molecule) -> Vec<String> {
    atom_types_and_params(mol).0
}

/// RDKit `UFF::getAtomTypes`: per-atom parameters (`None` if the label has
/// no parameters) and whether all atoms were parametrized.
pub fn uff_atom_params(mol: &Molecule) -> (Vec<Option<UffAtomParams>>, bool) {
    let (_, ps, all) = atom_types_and_params(mol);
    (ps.into_iter().map(|p| p.copied()).collect(), all)
}
