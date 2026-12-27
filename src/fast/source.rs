//! The terms of an exact-mode [`FastForceField`], UFF, MMFF or GAFF, as plain
//! tables: what the GPU shaders and the block preconditioner work on.

use super::FastForceField;
use crate::ff::gaff::{FourierTorsionContrib, HarmonicAngleContrib};

pub(crate) fn u(x: usize) -> u32 {
    u32::try_from(x).expect("GPU table exceeds u32")
}

/// Functional forms, one shader variant each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Form {
    Uff,
    Mmff,
    Gaff,
}

/// Terms of GAFF that have no table in the fast force field.
#[derive(Default)]
pub(crate) struct GaffTerms {
    pub(crate) angles: [Vec<u32>; 3],
    /// k, theta0
    pub(crate) angle_par: [Vec<f64>; 2],
    pub(crate) torsions: [Vec<u32>; 4],
    /// k, cos(phase), periodicity
    pub(crate) torsion_par: [Vec<f64>; 3],
}

/// Force field of one or more structures, ready to be packed.
pub(crate) struct Source<'a> {
    pub(crate) ff: &'a FastForceField,
    pub(crate) gaff: GaffTerms,
    /// `None`: only bonds and Lennard-Jones pairs, which UFF and GAFF share.
    pub(crate) form: Option<Form>,
}

impl<'a> Source<'a> {
    /// `None` if the force field has terms the shader does not know.
    pub(crate) fn new(ff: &'a FastForceField) -> Option<Source<'a>> {
        let opaque = ff.exact_opaque()?;
        let mut g = GaffTerms::default();
        let mut known = true;
        for c in &opaque {
            c.visit_terms(&mut |a| {
                if let Some(t) = a.and_then(|a| a.downcast_ref::<HarmonicAngleContrib>()) {
                    for (v, i) in g.angles.iter_mut().zip(t.idx) {
                        v.push(u(i));
                    }
                    g.angle_par[0].push(t.force_constant);
                    g.angle_par[1].push(t.theta0);
                } else if let Some(t) = a.and_then(|a| a.downcast_ref::<FourierTorsionContrib>()) {
                    for (v, i) in g.torsions.iter_mut().zip(t.idx) {
                        v.push(u(i));
                    }
                    g.torsion_par[0].push(t.force_constant);
                    g.torsion_par[1].push(t.cos_phase);
                    g.torsion_par[2].push(f64::from(t.periodicity));
                } else {
                    known = false;
                }
            });
        }
        let b = ff.bonded();
        let mmff = b.mmff_bonds.a.len() + b.mmff_angles.a.len() > 0
            || ff.exact_nonbonded().is_some_and(|nb| nb.is_mmff());
        let uff = b.uff_angles.a.len() + b.uff_torsions.a.len() + b.uff_inversions.a.len() > 0;
        let charged = !mmff
            && ff
                .exact_nonbonded()
                .is_some_and(|nb| nb.has_electrostatics());
        let form = match (mmff, uff, charged || !opaque.is_empty()) {
            (true, false, false) => Some(Form::Mmff),
            (false, true, false) => Some(Form::Uff),
            (false, false, true) => Some(Form::Gaff),
            (false, false, false) => None,
            _ => return None,
        };
        known.then_some(Source { ff, gaff: g, form })
    }

    /// Atoms and parameters of every term table, in the shader's order.
    pub(crate) fn kinds(&self, form: Form) -> Vec<Kind<'_>> {
        let b = self.ff.bonded();
        let bonds = (
            vec![&b.uff_bonds.a[..], &b.uff_bonds.b],
            vec![&b.uff_bonds.r0[..], &b.uff_bonds.k],
        );
        match form {
            Form::Mmff => {
                let (s, a, t, o, d) = (
                    &b.mmff_bonds,
                    &b.mmff_angles,
                    &b.mmff_stbn,
                    &b.mmff_oops,
                    &b.mmff_torsions,
                );
                vec![
                    (vec![&s.a, &s.b], vec![&s.r0, &s.kb]),
                    (vec![&a.a, &a.b, &a.c], vec![&a.theta0, &a.ka, &a.lin]),
                    (
                        vec![&t.a, &t.b, &t.c],
                        vec![&t.r1, &t.r2, &t.theta0, &t.k1, &t.k2],
                    ),
                    (vec![&o.a, &o.b, &o.c, &o.d], vec![&o.koop]),
                    (vec![&d.a, &d.b, &d.c, &d.d], vec![&d.v1, &d.v2, &d.v3]),
                ]
            }
            Form::Uff => {
                let (a, d, i) = (&b.uff_angles, &b.uff_torsions, &b.uff_inversions);
                vec![
                    bonds,
                    (
                        vec![&a.a, &a.b, &a.c],
                        vec![&a.fc, &a.c0, &a.c1, &a.c2, &a.theta0, &a.ord],
                    ),
                    (
                        vec![&d.a, &d.b, &d.c, &d.d],
                        vec![&d.half_fc, &d.cos_term, &d.ord],
                    ),
                    (
                        vec![&i.a, &i.b, &i.c, &i.d],
                        vec![&i.fc, &i.c0, &i.c1, &i.c2],
                    ),
                ]
            }
            Form::Gaff => {
                fn all<T>(v: &[Vec<T>]) -> Vec<&[T]> {
                    v.iter().map(|x| &x[..]).collect()
                }
                let g = &self.gaff;
                vec![
                    bonds,
                    (all(&g.angles), all(&g.angle_par)),
                    (all(&g.torsions), all(&g.torsion_par)),
                ]
            }
        }
    }
}

/// The nonbonded pairs with their parameters, read one by one (a list of all
/// takes 80 MB for 2000 atoms).
pub(crate) struct Pairs<'a> {
    nb: Option<&'a crate::fast::ExactNonbonded>,
    gaff: bool,
}

impl<'a> Pairs<'a> {
    pub(crate) fn new(src: &Source<'a>, form: Form) -> Pairs<'a> {
        Pairs {
            nb: src.ff.exact_nonbonded(),
            gaff: form == Form::Gaff,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.nb.map_or(0, |nb| nb.pair_count())
    }

    /// Pair `t` (see [`super::ExactNonbonded::pair_at`]; GAFF: `x_ij`, well
    /// depth, scaled charge product).
    pub(crate) fn get(&self, t: usize) -> Pair {
        let nb = self.nb.expect("a force field with pairs");
        let mut p = nb.pair_at(t);
        if self.gaff {
            p.3[2] = nb.charge_product(t);
        }
        p
    }

    /// Ranges of about equal size, one per thread.
    pub(crate) fn parts(&self) -> Vec<std::ops::Range<usize>> {
        let n = self.len();
        let size = n.div_ceil(rayon::current_num_threads()).max(1);
        (0..n).step_by(size).map(|s| s..n.min(s + size)).collect()
    }
}

/// Atoms, flag and parameters of a nonbonded pair.
pub(crate) type Pair = (u32, u32, bool, [f64; 3]);

/// Atoms and parameters of one term table.
pub(crate) type Kind<'a> = (Vec<&'a [u32]>, Vec<&'a [f64]>);
