//! What a force field could not assign, in the same form for UFF, MMFF and
//! GAFF.
//!
//! Atoms and terms without parameters do not stop a calculation: they are
//! left out, and [`ForceField::warnings`](super::ForceField::warnings) and
//! the results of [`crate::calc`] say so. An atom without an atom type or
//! without van der Waals parameters has no nonbonded interactions at all, not
//! even with its charge, which would pull other atoms onto it.

use crate::core::{Molecule, element::element};
use std::collections::BTreeMap;
use std::fmt;

/// What is missing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WarningKind {
    /// The force field has no type for the atoms; they are in no term.
    AtomType,
    /// The atoms have a type without van der Waals parameters; they have no
    /// nonbonded interactions.
    VanDerWaals,
    /// No parameters for the bonds.
    Bond,
    /// No parameters for the angles.
    Angle,
    /// No parameters for the torsions.
    Torsion,
    /// A remark that concerns the whole molecule (`terms` is empty).
    Note,
}

/// One kind of missing parameters, with every place where it occurs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Warning {
    /// Name of the force field, e.g. `"MMFF94"`.
    pub force_field: String,
    pub kind: WarningKind,
    /// The element (for [`WarningKind::AtomType`]), atom type or types joined
    /// by `-` that have no parameters; the text of a [`WarningKind::Note`].
    pub what: String,
    /// Atom indices of every atom, bond, angle or torsion concerned.
    pub terms: Vec<Vec<usize>>,
}

impl fmt::Display for Warning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (missing, places, effect) = match self.kind {
            WarningKind::AtomType => ("atom type", "atoms", "left out of all terms"),
            WarningKind::VanDerWaals => (
                "van der Waals parameters",
                "atoms",
                "left out of all nonbonded terms",
            ),
            WarningKind::Bond => ("bond parameters", "bonds", "terms left out"),
            WarningKind::Angle => ("angle parameters", "angles", "terms left out"),
            WarningKind::Torsion => ("torsion parameters", "torsions", "terms left out"),
            WarningKind::Note => return write!(f, "{}: {}", self.force_field, self.what),
        };
        const MAX: usize = 5;
        let first: Vec<String> = self
            .terms
            .iter()
            .take(MAX)
            .map(|t| t.iter().map(usize::to_string).collect::<Vec<_>>().join("-"))
            .collect();
        write!(
            f,
            "{}: no {missing} for {} ({places} {}",
            self.force_field,
            self.what,
            first.join(", ")
        )?;
        if self.terms.len() > MAX {
            write!(f, " and {} more", self.terms.len() - MAX)?;
        }
        write!(f, "); {effect}")
    }
}

/// Collects warnings, grouped by kind and types.
pub(crate) struct Collector<'a> {
    force_field: &'a str,
    groups: BTreeMap<(WarningKind, String), Vec<Vec<usize>>>,
}

impl<'a> Collector<'a> {
    pub(crate) fn new(force_field: &'a str) -> Self {
        Collector {
            force_field,
            groups: BTreeMap::new(),
        }
    }

    fn add(&mut self, kind: WarningKind, what: String, term: Vec<usize>) {
        self.groups.entry((kind, what)).or_default().push(term);
    }

    /// An atom without a type.
    pub(crate) fn atom_type(&mut self, mol: &Molecule, i: usize) {
        let e = element(mol.atom(i).atomic_num).symbol.to_string();
        self.add(WarningKind::AtomType, e, vec![i]);
    }

    /// An atom whose type has no van der Waals parameters.
    pub(crate) fn van_der_waals(&mut self, i: usize, ty: &str) {
        self.add(WarningKind::VanDerWaals, ty.into(), vec![i]);
    }

    /// A bond, angle or torsion (by its number of atoms) without parameters.
    pub(crate) fn term(&mut self, atoms: &[usize], ty: impl Fn(usize) -> String) {
        let kind = match atoms.len() {
            2 => WarningKind::Bond,
            3 => WarningKind::Angle,
            _ => WarningKind::Torsion,
        };
        let names: Vec<String> = atoms.iter().map(|&i| ty(i)).collect();
        let back: Vec<String> = names.iter().rev().cloned().collect();
        self.add(kind, names.min(back).join("-"), atoms.to_vec());
    }

    pub(crate) fn note(&mut self, text: String) {
        self.groups.entry((WarningKind::Note, text)).or_default();
    }

    pub(crate) fn finish(self) -> Vec<Warning> {
        let force_field = self.force_field;
        self.groups
            .into_iter()
            .map(|((kind, what), terms)| Warning {
                force_field: force_field.into(),
                kind,
                what,
                terms,
            })
            .collect()
    }
}
