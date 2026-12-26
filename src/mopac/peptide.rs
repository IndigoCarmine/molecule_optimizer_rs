//! MOPAC's molecular-mechanics correction for the barrier of peptide bonds.
//!
//! Port of OpenMOPAC `setup_nhco` and the corresponding energy term in
//! `compfg.F90` (Apache-2.0, Copyright 2021 Virginia Polytechnic Institute
//! and State University, see `LICENSE-MOPAC.txt`). Modified: rewritten in
//! Rust as a force-field term. As in MOPAC, the groups are searched at every
//! evaluation: a bond that is stretched in the start structure can come into
//! range during an optimization. The energy has a step where a distance
//! crosses its limit, as MOPAC's.

use crate::core::Molecule;
use crate::core::geometry::{cross, dot};
use crate::ff::Contrib;

/// Barrier parameter of AM1 (kcal/mol).
const AM1_HTYPE: f64 = 3.3191;

/// `k·sin²φ` of the torsions O-C-N-X and O-C-N-H of all peptide groups.
pub(super) struct PeptideCorrection {
    num_atoms: usize,
    c: Vec<usize>,
    o: Vec<usize>,
    n: Vec<usize>,
    h: Vec<usize>,
}

/// The correction for `mol`; `None` without the elements of a peptide group.
pub(super) fn correction(mol: &Molecule) -> Option<Box<dyn Contrib>> {
    let of = |z: u8| -> Vec<usize> {
        (0..mol.num_atoms())
            .filter(|&i| mol.atoms()[i].atomic_num == z)
            .collect()
    };
    let p = PeptideCorrection {
        num_atoms: mol.num_atoms(),
        c: of(6),
        o: of(8),
        n: of(7),
        h: of(1),
    };
    let possible = [&p.c, &p.o, &p.n, &p.h].iter().all(|v| !v.is_empty());
    possible.then(|| Box::new(p) as Box<dyn Contrib>)
}

impl PeptideCorrection {
    /// The torsions in the structure `pos`.
    fn torsions(&self, pos: &[f64]) -> Vec<[usize; 4]> {
        let near = |i: usize, j: usize, r: f64| {
            let d: [f64; 3] = std::array::from_fn(|k| pos[3 * i + k] - pos[3 * j + k]);
            dot(d, d).sqrt() <= r
        };
        let mut out = Vec::new();
        let mut used = Vec::new();
        for &c in &self.c {
            let hit = self.o.iter().filter(|&&o| near(o, c, 1.3)).find_map(|&o| {
                self.n
                    .iter()
                    .filter(|&&n| near(n, c, 1.6) && !used.contains(&n))
                    .find_map(|&n| {
                        self.h.iter().filter(|&&h| near(n, h, 1.3)).find_map(|&h| {
                            let x = (0..self.num_atoms)
                                .find(|&x| x != n && x != h && x != c && near(x, n, 1.7))?;
                            Some([o, c, n, x, h])
                        })
                    })
            });
            if let Some([o, c, n, x, h]) = hit {
                used.push(n);
                out.extend([[o, c, n, x], [o, c, n, h]]);
            }
        }
        out
    }
}

impl Contrib for PeptideCorrection {
    fn energy(&self, pos: &[f64]) -> f64 {
        self.energy_grad(pos, &mut vec![0.0; pos.len()])
    }
    fn grad(&self, pos: &[f64], grad: &mut [f64]) {
        self.energy_grad(pos, grad);
    }
    fn energy_grad(&self, pos: &[f64], grad: &mut [f64]) -> f64 {
        self.torsions(pos)
            .into_iter()
            .map(|t| torsion(t, pos, grad))
            .sum()
    }
    fn label(&self) -> &'static str {
        "PeptideCorrection"
    }
}

/// Energy of one torsion; adds its gradient to `grad`.
fn torsion(atoms: [usize; 4], pos: &[f64], grad: &mut [f64]) -> f64 {
    let v = |a: usize, b: usize| -> [f64; 3] {
        std::array::from_fn(|k| pos[3 * atoms[b] + k] - pos[3 * atoms[a] + k])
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
        for (a, g) in atoms.iter().zip([g0, g1, g2, g3]) {
            grad[3 * a + k] += de * g;
        }
    }
    AM1_HTYPE * phi.sin().powi(2)
}
