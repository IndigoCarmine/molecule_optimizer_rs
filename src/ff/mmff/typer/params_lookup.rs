//! MMFF parameter assignment for typed molecules: bond, angle, stretch-bend,
//! torsion, out-of-plane and van der Waals parameters, with RDKit's
//! empirical rules where the tables have no entry (`MMFFMolProperties::get*Params`).

use super::*;

impl MmffMolProperties {
    /// RDKit `getMMFFBondType`.
    pub(crate) fn bond_type(&self, a: usize, b: usize) -> u8 {
        let bi = self.tm.mol.bond_between(a, b).expect("bond");
        let bond = self.tm.mol.bond(bi);
        let p1 = self.prop(self.atom_types[bond.begin]);
        let p2 = self.prop(self.atom_types[bond.end]);
        u8::from(
            bond.order == BondOrder::Single
                && ((p1.sbmb != 0 && p2.sbmb != 0) || (p1.arom != 0 && p2.arom != 0)),
        )
    }

    /// RDKit `getMMFFAngleType`.
    pub(crate) fn angle_type(&self, i1: usize, i2: usize, i3: usize) -> u8 {
        let sum = self.bond_type(i1, i2) as u32 + self.bond_type(i2, i3) as u32;
        let mut angle_type = sum;
        let size = angle_in_ring_of_size_3_or_4(&self.tm.mol, i1, i2, i3);
        if size != 0 {
            angle_type = size;
            if sum != 0 {
                angle_type += sum + size - 2;
            }
        }
        angle_type as u8
    }

    /// RDKit `getMMFFTorsionType`.
    pub(crate) fn torsion_type(&self, i1: usize, i2: usize, i3: usize, i4: usize) -> (u8, u8) {
        let mol = &self.tm.mol;
        let bjk = mol.bond(mol.bond_between(i2, i3).expect("bond"));
        let bt_ij = self.bond_type(i1, i2);
        let bt_jk = self.bond_type(i2, i3);
        let bt_kl = self.bond_type(i3, i4);
        let mut tor_type = bt_jk;
        let mut second = 0u8;
        if bt_jk == 0 && bjk.order == BondOrder::Single && (bt_ij == 1 || bt_kl == 1) {
            tor_type = 2;
        }
        let size = torsion_in_ring_of_size_4_or_5(mol, i1, i2, i3, i4);
        if size == 4 && !(mol.bond_between(i1, i3).is_some() || mol.bond_between(i2, i4).is_some())
        {
            second = tor_type;
            tor_type = 4;
        } else if size == 5 && [i1, i2, i3, i4].iter().any(|&x| self.atom_types[x] == 1) {
            second = tor_type;
            tor_type = 5;
        }
        (tor_type, second)
    }

    /// RDKit `getMMFFBondStretchEmpiricalRuleParams`.
    fn bond_stretch_empirical(&self, a: usize, b: usize) -> MmffBond {
        let p = self.params;
        let bond = self
            .tm
            .mol
            .bond(self.tm.mol.bond_between(a, b).expect("bond"));
        let an1 = self.tm.anum(bond.begin);
        let an2 = self.tm.anum(bond.end);
        let bndk = p.bndk.get(an1, an2);
        let c1 = p
            .cov_rad_pau_ele
            .get(an1)
            .expect("covalent radius/Pauling electronegativity parameters for atom 1 not found");
        let c2 = p
            .cov_rad_pau_ele
            .get(an2)
            .expect("covalent radius/Pauling electronegativity parameters for atom 2 not found");
        let c = if an1 == 1 || an2 == 1 { 0.050 } else { 0.085 };
        let n = 1.4;
        let delta = 0.0;
        let r0 = c1.r0 + c2.r0 - c * (c1.chi - c2.chi).abs().powf(n) - delta;
        let kb = if let Some(bk) = bndk {
            let coeff = bk.r0 / r0;
            let coeff2 = coeff * coeff;
            let coeff6 = coeff2 * coeff2 * coeff2;
            bk.kb * coeff6
        } else {
            let hl = p
                .herschbach_laurie
                .get(periodic_table_row_hl(an1), periodic_table_row_hl(an2))
                .expect("Herschbach-Laurie parameters");
            10.0f64.powf(-(r0 - hl.a_ij) / hl.d_ij)
        };
        MmffBond { kb, r0 }
    }

    /// RDKit `getMMFFBondStretchParams`: `(bondType, params)`.
    pub fn bond_stretch_params(&self, a: usize, b: usize) -> Option<(u8, MmffBond)> {
        if !self.valid || self.tm.mol.bond_between(a, b).is_none() {
            return None;
        }
        let bt = self.bond_type(a, b);
        let p = match self
            .params
            .bond
            .get(bt, self.atom_types[a], self.atom_types[b])
        {
            Some(p) => p,
            None => self.bond_stretch_empirical(a, b),
        };
        Some((bt, p))
    }

    /// RDKit `getMMFFAngleBendEmpiricalRuleParams`.
    fn angle_bend_empirical(
        &self,
        old: Option<MmffAngle>,
        central: &MmffProp,
        b1: &MmffBond,
        b2: &MmffBond,
        idx: [usize; 3],
    ) -> MmffAngle {
        let an = [
            self.tm.anum(idx[0]),
            self.tm.anum(idx[1]),
            self.tm.anum(idx[2]),
        ];
        let ring_size = angle_in_ring_of_size_3_or_4(&self.tm.mol, idx[0], idx[1], idx[2]);
        let theta0 = match old {
            Some(o) => o.theta0,
            None => {
                let mut t = 120.0;
                match central.crd {
                    4 => t = 109.45,
                    2 => {
                        if an[1] == 8 {
                            t = 105.0;
                        } else if central.linh == 1 {
                            t = 180.0;
                        }
                    }
                    3 => {
                        if central.val == 3 && central.mltb == 0 {
                            t = if an[1] == 7 { 107.0 } else { 92.0 };
                        }
                    }
                    _ => {}
                }
                if ring_size == 3 {
                    t = 60.0;
                } else if ring_size == 4 {
                    t = 90.0;
                }
                t
            }
        };
        let mut z = [0.0f64; 3];
        let mut c = [0.0f64; 3];
        for i in 0..3 {
            let (zi, ci) = match an[i] {
                1 => (1.395, 0.0),
                6 => (2.494, 1.016),
                7 => (2.711, 1.113),
                8 => (3.045, 1.337),
                9 => (2.847, 0.0),
                14 => (2.350, 0.811),
                15 => (2.350, 1.068),
                16 => (2.980, 1.249),
                17 => (2.909, 1.078),
                35 => (3.017, 0.0),
                53 => (3.086, 0.0),
                _ => (0.0, 0.0),
            };
            z[i] = zi;
            c[i] = ci;
        }
        let r0_ij = b1.r0;
        let r0_jk = b2.r0;
        let d = (r0_ij - r0_jk) * (r0_ij - r0_jk) / ((r0_ij + r0_jk) * (r0_ij + r0_jk));
        let theta0_rad = crate::ff::mmff::DEG2RAD * theta0;
        let mut beta = 1.75;
        if ring_size == 4 {
            beta *= 0.85;
        } else if ring_size == 3 {
            beta *= 0.05;
        }
        let ka = beta * z[0] * c[1] * z[2]
            / ((r0_ij + r0_jk) * theta0_rad * theta0_rad * (2.0 * d).exp());
        MmffAngle { ka, theta0 }
    }

    /// RDKit `getMMFFAngleBendParams`: `(angleType, params)`.
    pub fn angle_bend_params(&self, i1: usize, i2: usize, i3: usize) -> Option<(u8, MmffAngle)> {
        let mol = &self.tm.mol;
        if !self.valid || mol.bond_between(i1, i2).is_none() || mol.bond_between(i2, i3).is_none() {
            return None;
        }
        let p = self.params;
        let idx = [i1, i2, i3];
        let angle_type = self.angle_type(i1, i2, i3);
        let at = [
            self.atom_types[i1],
            self.atom_types[i2],
            self.atom_types[i3],
        ];
        let mut params = p.angle.get(&p.def, angle_type, at[0], at[1], at[2]);
        let central = self.prop(at[1]);
        if params.is_none() || is_double_zero(params.unwrap().ka) {
            let b1 = self.bond_stretch_params(idx[0], idx[1]);
            let b2 = self.bond_stretch_params(idx[1], idx[2]);
            if let (Some((_, b1)), Some((_, b2))) = (b1, b2) {
                params = Some(self.angle_bend_empirical(params, central, &b1, &b2, idx));
            }
        }
        params.map(|x| (angle_type, x))
    }

    /// RDKit `getMMFFStretchBendParams`: `(stbnType, stbn, [bond1, bond2],
    /// angle)`.
    pub fn stretch_bend_params(
        &self,
        i1: usize,
        i2: usize,
        i3: usize,
    ) -> Option<(u8, MmffStbn, [MmffBond; 2], MmffAngle)> {
        if !self.valid {
            return None;
        }
        let p = self.params;
        let central = self.prop(self.atom_types[i2]);
        if central.linh != 0 {
            return None;
        }
        let idx = [i1, i2, i3];
        let at = [
            self.atom_types[i1],
            self.atom_types[i2],
            self.atom_types[i3],
        ];
        let (bt1, b1) = self.bond_stretch_params(idx[0], idx[1])?;
        let (bt2, b2) = self.bond_stretch_params(idx[1], idx[2])?;
        let (angle_type, angle) = self.angle_bend_params(i1, i2, i3)?;
        let stbn_type = stretch_bend_type(
            angle_type,
            if at[0] <= at[2] { bt1 } else { bt2 },
            if at[0] < at[2] { bt2 } else { bt1 },
        );
        let mut r = p.stbn.get(stbn_type, bt1, bt2, at[0], at[1], at[2]);
        if r.1.is_none() {
            r = p.dfsb.get(
                periodic_table_row(self.tm.anum(i1)),
                periodic_table_row(self.tm.anum(i2)),
                periodic_table_row(self.tm.anum(i3)),
            );
        }
        let s = r.1?;
        if is_double_zero(s.kba_ijk) && is_double_zero(s.kba_kji) {
            return None;
        }
        let s = if r.0 {
            MmffStbn {
                kba_ijk: s.kba_kji,
                kba_kji: s.kba_ijk,
            }
        } else {
            s
        };
        Some((stbn_type, s, [b1, b2], angle))
    }

    /// RDKit `getMMFFTorsionEmpiricalRuleParams`.
    fn torsion_empirical(&self, i2: usize, i3: usize) -> MmffTor {
        let jt = self.atom_types[i2];
        let kt = self.atom_types[i3];
        let jp = self.prop(jt);
        let kp = self.prop(kt);
        let mol = &self.tm.mol;
        let bond = mol.bond(mol.bond_between(i2, i3).expect("bond"));
        let mut u = [0.0f64; 2];
        let mut v = [0.0f64; 2];
        let mut w = [0.0f64; 2];
        let n_jk = ((jp.crd as i32 - 1) * (kp.crd as i32 - 1)) as f64;
        let an = [self.tm.anum(i2), self.tm.anum(i3)];
        for i in 0..2 {
            match an[i] {
                6 => {
                    u[i] = 2.0;
                    v[i] = 2.12;
                }
                7 => {
                    u[i] = 2.0;
                    v[i] = 1.5;
                }
                8 => {
                    u[i] = 2.0;
                    v[i] = 0.2;
                    w[i] = 2.0;
                }
                14 => {
                    u[i] = 1.25;
                    v[i] = 1.22;
                }
                15 => {
                    u[i] = 1.25;
                    v[i] = 2.40;
                }
                16 => {
                    u[i] = 1.25;
                    v[i] = 0.49;
                    w[i] = 8.0;
                }
                _ => {}
            }
        }
        let mut t = MmffTor::default();
        let row = periodic_table_row;
        if jp.linh != 0 || kp.linh != 0 {
            // rule (a)
        } else if is_mmff_aromatic(jt) && is_mmff_aromatic(kt) && bond.is_aromatic {
            // rule (b)
            let beta = if (jp.val == 3 && kp.val == 4) || (jp.val == 4 && kp.val == 3) {
                3.0
            } else {
                6.0
            };
            let pi_jk = if jp.pilp == 0 && kp.pilp == 0 {
                0.5
            } else {
                0.3
            };
            t.v2 = beta * pi_jk * (u[0] * u[1]).sqrt();
        } else if bond.order == BondOrder::Double {
            // rule (c)
            let beta = 6.0;
            let pi_jk = if jp.mltb == 2 && kp.mltb == 2 {
                1.0
            } else {
                0.4
            };
            t.v2 = beta * pi_jk * (u[0] * u[1]).sqrt();
        } else if jp.crd == 4 && kp.crd == 4 {
            // rule (d)
            t.v3 = (v[0] * v[1]).sqrt() / n_jk;
        } else if jp.crd == 4 && kp.crd != 4 {
            // rule (e)
            if (kp.crd == 3 && ((kp.val == 4 || kp.val == 34) || kp.mltb != 0))
                || (kp.crd == 2 && (kp.val == 3 || kp.mltb != 0))
            {
                // zero
            } else {
                t.v3 = (v[0] * v[1]).sqrt() / n_jk;
            }
        } else if kp.crd == 4 && jp.crd != 4 {
            // rule (f)
            if (jp.crd == 3 && ((jp.val == 4 || jp.val == 34) || jp.mltb != 0))
                || (jp.crd == 2 && (jp.val == 3 || jp.mltb != 0))
            {
                // zero
            } else {
                t.v3 = (v[0] * v[1]).sqrt() / n_jk;
            }
        } else if (bond.order == BondOrder::Single && jp.mltb != 0 && kp.mltb != 0)
            || (jp.mltb != 0 && kp.pilp != 0)
            || (jp.pilp != 0 && kp.mltb != 0)
        {
            // rule (g)
            if jp.pilp != 0 && kp.pilp != 0 {
                // case (1): zero
            } else if jp.pilp != 0 && kp.mltb != 0 {
                let beta = 6.0;
                let mut pi_jk = 0.0;
                if jp.mltb == 1 {
                    pi_jk = 0.5;
                } else if row(an[0]) == 2 && row(an[1]) == 2 {
                    pi_jk = 0.3;
                } else if row(an[0]) != 2 || row(an[1]) != 2 {
                    pi_jk = 0.15;
                }
                t.v2 = beta * pi_jk * (u[0] * u[1]).sqrt();
            } else if kp.pilp != 0 && jp.mltb != 0 {
                let beta = 6.0;
                let mut pi_jk = 0.0;
                if kp.mltb == 1 {
                    pi_jk = 0.5;
                } else if row(an[0]) == 2 && row(an[1]) == 2 {
                    pi_jk = 0.3;
                } else if row(an[0]) != 2 || row(an[1]) != 2 {
                    pi_jk = 0.15;
                }
                t.v2 = beta * pi_jk * (u[0] * u[1]).sqrt();
            } else if (jp.mltb == 1 || kp.mltb == 1) && (an[0] != 6 || an[1] != 6) {
                t.v2 = 6.0 * 0.4 * (u[0] * u[1]).sqrt();
            } else {
                t.v2 = 6.0 * 0.15 * (u[0] * u[1]).sqrt();
            }
        } else {
            // rule (h)
            if (an[0] == 8 || an[0] == 16) && (an[1] == 8 || an[1] == 16) {
                t.v2 = -(w[0] * w[1]).sqrt();
            } else {
                t.v3 = (v[0] * v[1]).sqrt() / n_jk;
            }
        }
        t
    }

    /// RDKit `getMMFFTorsionParams`: `(torsionType, params)`; `None` if the
    /// torsion has no (non-zero) parameters.
    pub fn torsion_params(
        &self,
        i1: usize,
        i2: usize,
        i3: usize,
        i4: usize,
    ) -> Option<(u8, MmffTor)> {
        let mol = &self.tm.mol;
        if !self.valid
            || mol.bond_between(i1, i2).is_none()
            || mol.bond_between(i2, i3).is_none()
            || mol.bond_between(i3, i4).is_none()
        {
            return None;
        }
        let p = self.params;
        let at = [
            self.atom_types[i1],
            self.atom_types[i2],
            self.atom_types[i3],
            self.atom_types[i4],
        ];
        let tt = self.torsion_type(i1, i2, i3, i4);
        let (used, params) = p.tor.get(&p.def, tt, at[0], at[1], at[2], at[3]);
        let mut tor_type = if used != 0 { used } else { tt.0 };
        let params = match params {
            Some(x) => x,
            None => {
                tor_type = tt.0;
                self.torsion_empirical(i2, i3)
            }
        };
        if is_double_zero(params.v1) && is_double_zero(params.v2) && is_double_zero(params.v3) {
            return None;
        }
        Some((tor_type, params))
    }

    /// RDKit `getMMFFOopBendParams`.
    pub fn oop_bend_params(&self, i1: usize, i2: usize, i3: usize, i4: usize) -> Option<MmffOop> {
        let mol = &self.tm.mol;
        if !self.valid
            || mol.bond_between(i1, i2).is_none()
            || mol.bond_between(i2, i3).is_none()
            || mol.bond_between(i2, i4).is_none()
        {
            return None;
        }
        let p = self.params;
        p.oop.get(
            &p.def,
            self.atom_types[i1],
            self.atom_types[i2],
            self.atom_types[i3],
            self.atom_types[i4],
        )
    }

    /// RDKit `getMMFFVdWParams`.
    pub fn vdw_params(&self, i: usize, j: usize) -> Option<MmffVdwRijstarEps> {
        if !self.valid {
            return None;
        }
        let tab = &self.params.vdw;
        let pi = tab.get(self.atom_types[i])?;
        let pj = tab.get(self.atom_types[j])?;
        let r_unscaled = crate::ff::mmff::terms::calc_unscaled_vdw_minimum(tab, pi, pj);
        let eps_unscaled = crate::ff::mmff::terms::calc_unscaled_vdw_well_depth(r_unscaled, pi, pj);
        let mut r = MmffVdwRijstarEps {
            r_ij_star_unscaled: r_unscaled,
            epsilon_unscaled: eps_unscaled,
            r_ij_star: r_unscaled,
            epsilon: eps_unscaled,
        };
        crate::ff::mmff::terms::scale_vdw_params(&mut r.r_ij_star, &mut r.epsilon, tab, pi, pj);
        Some(r)
    }
}

/// RDKit `getMMFFStretchBendType`.
pub(crate) fn stretch_bend_type(angle_type: u8, bt1: u8, bt2: u8) -> u8 {
    match angle_type {
        1 => {
            if bt1 != 0 || bt1 == bt2 {
                1
            } else {
                2
            }
        }
        2 => 3,
        4 => 4,
        3 => 5,
        5 => {
            if bt1 != 0 || bt1 == bt2 {
                6
            } else {
                7
            }
        }
        6 => 8,
        7 => {
            if bt1 != 0 || bt1 == bt2 {
                9
            } else {
                10
            }
        }
        8 => 11,
        _ => 0,
    }
}
