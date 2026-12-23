//! MOPAC's molecular-mechanics correction for the barrier of peptide bonds.
//!
//! Port of OpenMOPAC `setup_nhco` and the corresponding energy term in
//! `compfg.F90` (Apache-2.0, Copyright 2021 Virginia Polytechnic Institute
//! and State University). The groups are searched once, in the structure the
//! terms are built from.

use crate::core::Molecule;
use crate::core::geometry::{cross, dist, dot};
use crate::ff::{Contrib, TermList};

/// Barrier parameter of AM1 (kcal/mol).
const AM1_HTYPE: f64 = 3.3191;

/// `k·sin²φ` of the torsion O-C-N-X.
struct PeptideTorsion([usize; 4]);

pub(super) fn terms(mol: &Molecule) -> Option<Box<dyn Contrib>> {
    let of = |z: u8| {
        mol.atoms()
            .iter()
            .enumerate()
            .filter(move |(_, a)| a.atomic_num == z)
            .map(|(i, _)| i)
    };
    let near = |i: usize, j: usize, r: f64| dist(mol.coords[i], mol.coords[j]) <= r;
    let mut out = Vec::new();
    let mut used = Vec::new();
    for c in of(6) {
        let hit = of(8).filter(|&o| near(o, c, 1.3)).find_map(|o| {
            of(7)
                .filter(|&n| near(n, c, 1.6) && !used.contains(&n))
                .find_map(|n| {
                    of(1).filter(|&h| near(n, h, 1.3)).find_map(|h| {
                        let x = (0..mol.num_atoms())
                            .find(|&x| x != n && x != h && x != c && near(x, n, 1.7))?;
                        Some([o, c, n, x, h])
                    })
                })
        });
        if let Some([o, c, n, x, h]) = hit {
            used.push(n);
            out.extend([PeptideTorsion([o, c, n, x]), PeptideTorsion([o, c, n, h])]);
        }
    }
    TermList::boxed(out)
}

impl Contrib for PeptideTorsion {
    fn energy(&self, pos: &[f64]) -> f64 {
        self.energy_grad(pos, &mut vec![0.0; pos.len()])
    }
    fn grad(&self, pos: &[f64], grad: &mut [f64]) {
        self.energy_grad(pos, grad);
    }
    fn energy_grad(&self, pos: &[f64], grad: &mut [f64]) -> f64 {
        let v = |a: usize, b: usize| -> [f64; 3] {
            std::array::from_fn(|k| pos[3 * self.0[b] + k] - pos[3 * self.0[a] + k])
        };
        let (b1, b2, b3) = (v(0, 1), v(1, 2), v(2, 3));
        let (m, n) = (cross(b1, b2), cross(b2, b3));
        let (mm, nn, l) = (dot(m, m), dot(n, n), dot(b2, b2).sqrt());
        if mm < 1e-12 || nn < 1e-12 {
            return 0.0;
        }
        let phi = (l * dot(b1, n)).atan2(dot(m, n));
        let de = AM1_HTYPE * (2.0 * phi).sin();
        let (s, t) = (dot(b1, b2) / (l * l), dot(b3, b2) / (l * l));
        for k in 0..3 {
            let g0 = -l / mm * m[k];
            let g3 = l / nn * n[k];
            let g1 = -g0 - s * g0 + t * g3;
            let g2 = -g3 + s * g0 - t * g3;
            for (a, g) in self.0.iter().zip([g0, g1, g2, g3]) {
                grad[3 * a + k] += de * g;
            }
        }
        AM1_HTYPE * phi.sin().powi(2)
    }
    fn label(&self) -> &'static str {
        "PeptideCorrection"
    }
}
