//! Geometry tests and chiral tags from 3D coordinates
//! (`assignChiralTypesFrom3D`).

use super::*;

/// `isLinearArrangement`.
pub(super) fn is_linear_arrangement(v1: [f64; 3], v2: [f64; 3]) -> bool {
    let lsq = dot(v1, v1) * dot(v2, v2);
    if lsq < 1.0e-6 {
        return true;
    }
    let cos178 = -0.999388;
    dot(v1, v2) < cos178 * lsq.sqrt()
}

/// `RDGeom::computeDihedralAngle` (unsigned, in [0, π]).
pub(super) fn dihedral_angle(p1: [f64; 3], p2: [f64; 3], p3: [f64; 3], p4: [f64; 3]) -> f64 {
    let beg_end = sub(p3, p2);
    let crs1 = cross(sub(p1, p2), beg_end);
    let crs2 = cross(sub(p4, p3), beg_end);
    let lsq = dot(crs1, crs1) * dot(crs2, crs2);
    let d = dot(crs1, crs2) / lsq.sqrt();
    if d <= -1.0 {
        std::f64::consts::PI
    } else if d >= 1.0 {
        0.0
    } else {
        d.acos()
    }
}

/// `MolOps::assignChiralTypesFrom3D` (tetrahedral part,
/// `replaceExistingTags = true`).
pub(super) fn chiral_tags_from_3d(mol: &Molecule) -> Vec<ChiralTag> {
    let mut tags = vec![ChiralTag::Unspecified; mol.num_atoms()];
    for (atom, tag) in tags.iter_mut().enumerate() {
        let nz = nonzero_degree(mol, atom);
        let tnz = nz + hidden_hs(mol, atom);
        if nz < 3 || tnz > 6 || tnz > 4 {
            continue;
        }
        let anum = mol.atom(atom).atomic_num;
        if anum != 16 && anum != 34 && tnz != 4 {
            continue;
        }
        let p0 = mol.pos(atom);
        let nbrs: Vec<[f64; 3]> = mol
            .atom_bonds(atom)
            .iter()
            .filter(|&&(_, b)| bond_affects_atom_chirality(mol, b, atom))
            .map(|&(n, _)| sub(mol.pos(n), p0))
            .collect();
        let (v1, v2, v3) = (nbrs[0], nbrs[1], nbrs[2]);
        let mut vol = dot(v1, cross(v2, v3));
        if vol.abs() <= ZERO_VOLUME_TOL || vol.is_nan() {
            if nbrs.len() == 4 {
                vol = -dot(v1, cross(v2, nbrs[3]));
            } else {
                continue;
            }
        }
        *tag = chiral_tag_from_volume(vol);
    }
    tags
}
