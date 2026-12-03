//! Ring perception.
//!
//! Rings are the *relevant cycles* of the molecular graph (the union of all
//! minimum cycle bases), in exactly the set, order and per-ring atom order of
//! RDKit's default ring perception (`MolOps::symmetrizeSSSR` as called by
//! `sanitizeMol`, i.e. RingDecomposerLib's relevant cycles); see
//! [`super::ring_decomposer`].

use super::ring_decomposer::{rdkit_atom_rings, rdkit_atom_rings_with};
use crate::core::Molecule;
pub use crate::core::rings::RingInfo;

impl RingInfo {
    pub fn compute(mol: &Molecule) -> RingInfo {
        Self::from_atom_rings(mol, rdkit_atom_rings(mol))
    }

    /// Like [`RingInfo::compute`], but dative bonds can be ring bonds (RDKit
    /// `symmetrizeSSSR(mol, includeDativeBonds = true)`).
    pub fn compute_including_dative(mol: &Molecule) -> RingInfo {
        Self::from_atom_rings(mol, rdkit_atom_rings_with(mol, true))
    }
}

impl Molecule {
    /// Ring info, computing it on demand if needed.
    pub fn rings(&mut self) -> &RingInfo {
        if self.ring_info.is_none() {
            self.ring_info = Some(RingInfo::compute(self));
        }
        self.ring_info.as_ref().unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{Atom, BondOrder};

    fn ring_mol(sizes: &[(usize, usize)], n: usize) -> Molecule {
        let mut m = Molecule::new();
        for _ in 0..n {
            m.add_atom(Atom::new(6), [0.0; 3]);
        }
        for &(a, b) in sizes {
            m.add_bond(a, b, BondOrder::Single);
        }
        m
    }

    #[test]
    fn naphthalene_rings() {
        // two fused 6-rings sharing bond 0-5
        let bonds = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 0),
            (5, 6),
            (6, 7),
            (7, 8),
            (8, 9),
            (9, 0),
        ];
        let m = ring_mol(&bonds, 10);
        let ri = RingInfo::compute(&m);
        assert_eq!(ri.num_rings(), 2);
        assert!(ri.atom_rings.iter().all(|r| r.len() == 6));
        assert_eq!(ri.num_atom_rings(0), 2);
    }

    #[test]
    fn cubane_rings() {
        let bonds = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];
        let m = ring_mol(&bonds, 8);
        let ri = RingInfo::compute(&m);
        assert_eq!(ri.num_rings(), 6);
    }
}
