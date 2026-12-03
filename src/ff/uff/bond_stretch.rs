//! UFF bond stretch term.
//!
//! Port of RDKit `Code/ForceField/UFF/BondStretch.{h,cpp}`.
//!
//! Copyright (C) 2004-2006 Rational Discovery LLC.
//! Distributed under the BSD 3-Clause license (see `LICENSE-RDKIT.txt`).

use super::params::{AtomicParams, G, LAMBDA};
use super::rd_distance;
use crate::ff::Contrib;

/// RDKit `Utils::calcBondRestLength`.
pub fn calc_bond_rest_length(bond_order: f64, end1: &AtomicParams, end2: &AtomicParams) -> f64 {
    let ri = end1.r1;
    let rj = end2.r1;
    let r_bo = -LAMBDA * (ri + rj) * bond_order.ln();
    let xi = end1.gmp_xi;
    let xj = end2.gmp_xi;
    let r_en = ri * rj * (xi.sqrt() - xj.sqrt()) * (xi.sqrt() - xj.sqrt()) / (xi * ri + xj * rj);
    ri + rj + r_bo - r_en
}

/// RDKit `Utils::calcBondForceConstant`.
pub fn calc_bond_force_constant(rest_length: f64, end1: &AtomicParams, end2: &AtomicParams) -> f64 {
    2.0 * G * end1.z1 * end2.z1 / (rest_length * rest_length * rest_length)
}

/// Harmonic bond stretch `0.5·k·(r - r0)²` (RDKit `BondStretchContrib`).
#[derive(Debug, Clone)]
pub struct BondStretchContrib {
    pub idx1: usize,
    pub idx2: usize,
    pub rest_len: f64,
    pub force_constant: f64,
}

impl BondStretchContrib {
    pub fn new(
        idx1: usize,
        idx2: usize,
        bond_order: f64,
        end1: &AtomicParams,
        end2: &AtomicParams,
    ) -> Self {
        let rest_len = calc_bond_rest_length(bond_order, end1, end2);
        let force_constant = calc_bond_force_constant(rest_len, end1, end2);
        BondStretchContrib {
            idx1,
            idx2,
            rest_len,
            force_constant,
        }
    }
}

impl Contrib for BondStretchContrib {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
    fn energy(&self, pos: &[f64]) -> f64 {
        let dist_term = rd_distance(pos, self.idx1, self.idx2) - self.rest_len;
        0.5 * self.force_constant * dist_term * dist_term
    }
    fn grad(&self, pos: &[f64], grad: &mut [f64]) {
        self.grad_at(pos, rd_distance(pos, self.idx1, self.idx2), grad);
    }
    fn energy_grad(&self, pos: &[f64], grad: &mut [f64]) -> f64 {
        let dist = rd_distance(pos, self.idx1, self.idx2);
        let dist_term = dist - self.rest_len;
        let e = 0.5 * self.force_constant * dist_term * dist_term;
        self.grad_at(pos, dist, grad);
        e
    }
    fn label(&self) -> &'static str {
        "BondStretch"
    }
}

impl BondStretchContrib {
    /// Gradient at bond length `dist`.
    #[inline(always)]
    fn grad_at(&self, pos: &[f64], dist: f64, grad: &mut [f64]) {
        let pre_factor = self.force_constant * (dist - self.rest_len);
        let (a, b) = (3 * self.idx1, 3 * self.idx2);
        for i in 0..3 {
            let d_grad = if dist > 0.0 {
                pre_factor * (pos[a + i] - pos[b + i]) / dist
            } else {
                self.force_constant * 0.01
            };
            grad[a + i] += d_grad;
            grad[b + i] -= d_grad;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ff::uff::params::params;

    #[test]
    fn rest_lengths_hand_checked() {
        // C_3 - C_3 single: no corrections at all
        let c3 = params("C_3").unwrap();
        assert!((calc_bond_rest_length(1.0, c3, c3) - 1.514).abs() < 1e-12);
        // C_R - C_R aromatic: 1.458 - 0.1332 * 1.458 * ln(1.5)
        let cr = params("C_R").unwrap();
        let expect = 1.458 - 0.1332 * 1.458 * 1.5f64.ln();
        assert!((calc_bond_rest_length(1.5, cr, cr) - expect).abs() < 1e-12);
        assert!((calc_bond_rest_length(1.5, cr, cr) - 1.379_256_405_400_789).abs() < 1e-12);
        // C_3 - H_: electronegativity correction only
        let h = params("H_").unwrap();
        let (ri, rj, xi, xj) = (0.757f64, 0.354f64, 5.343f64, 4.528f64);
        let ren = ri * rj * (xi.sqrt() - xj.sqrt()).powi(2) / (xi * ri + xj * rj);
        let r = calc_bond_rest_length(1.0, c3, h);
        assert!((r - (1.111 - ren)).abs() < 1e-12);
        assert!((r - 1.1094).abs() < 1e-3);
        // symmetric
        assert_eq!(r, calc_bond_rest_length(1.0, h, c3));
    }
}
