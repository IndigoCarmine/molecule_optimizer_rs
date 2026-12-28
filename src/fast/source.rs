//! The terms of an exact-mode [`FastForceField`], UFF, MMFF or GAFF, as plain
//! tables: what the GPU shaders and the block preconditioner work on. Constraints, fixed
//! atoms and custom torsions are "extra": without them the shaders have no
//! code for them.

use super::FastForceField;
use super::compile::ConstraintTerm;
use crate::core::geometry::{V3, centroid, sub};
use crate::error::{Error, Result};
use crate::ff::ForceField;
use crate::ff::custom::{BondedKind, CustomBondedContrib, CustomContrib};
use crate::ff::gaff::{FourierTorsionContrib, HarmonicAngleContrib};

pub(crate) fn u(x: usize) -> u32 {
    u32::try_from(x).expect("GPU table exceeds u32")
}

/// Functional forms, one shader variant each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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

/// Kinds of force-field terms (MMFF; the others leave some empty).
pub(crate) const NKIND: usize = 5;
/// Kinds of the constraints, behind those of the force field.
pub(crate) const DISTANCE: usize = NKIND;
pub(crate) const ANGLE: usize = NKIND + 1;
// (NKIND + 2: dihedral)
/// Its atom is listed three times: the slots of the block preconditioner
/// then hold one direction each.
pub(crate) const POSITION: usize = NKIND + 3;
/// First kind of the custom torsions, one per expression.
pub(crate) const CUSTOM: usize = NKIND + 4;

/// Atoms (one list per place in the term) and parameters of a table.
#[derive(Debug, Clone, Default)]
pub(crate) struct Table {
    atoms: Vec<Vec<u32>>,
    par: Vec<Vec<f64>>,
}

impl Table {
    const EMPTY: &'static Table = &Table {
        atoms: Vec::new(),
        par: Vec::new(),
    };

    fn push(&mut self, atoms: &[usize], par: &[f64]) {
        self.atoms.resize_with(atoms.len(), Vec::new);
        self.par.resize_with(par.len(), Vec::new);
        self.atoms
            .iter_mut()
            .zip(atoms)
            .for_each(|(v, &a)| v.push(u(a)));
        self.par.iter_mut().zip(par).for_each(|(v, &p)| v.push(p));
    }

    fn kind(&self) -> Kind<'_> {
        if self.atoms.is_empty() {
            return (vec![&[]], Vec::new());
        }
        (all(&self.atoms), all(&self.par))
    }
}

/// Custom torsions with one expression. Parameters: curvature, then the
/// inputs of the function behind the angle.
#[derive(Debug, Clone)]
pub(crate) struct Custom {
    /// WGSL function `custom_NAME(phi, ...)`, see [`crate::ff::custom::Kernel::torsion_wgsl`].
    code: String,
    table: Table,
}

/// Which term tables a shader reads: the force field and, if there are
/// constraints, fixed atoms or custom torsions, the code of the latter.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct Layout {
    pub(crate) form: Form,
    pub(crate) extra: Option<Vec<String>>,
}

impl Layout {
    /// A layout for all of `sources`, which must not be of different forms.
    pub(crate) fn new<'s, 'a: 's>(sources: impl IntoIterator<Item = &'s Source<'a>>) -> Layout {
        let mut form = None;
        let mut extra: Option<Vec<String>> = None;
        for s in sources {
            form = form.or(s.form);
            if s.has_extra() {
                let codes = extra.get_or_insert_default();
                for c in &s.custom {
                    if !codes.contains(&c.code) {
                        codes.push(c.code.clone());
                    }
                }
            }
        }
        Layout {
            form: form.unwrap_or(Form::Uff),
            extra,
        }
    }

    /// Number of term kinds.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn nkind(&self) -> usize {
        self.extra.as_ref().map_or(NKIND, |c| CUSTOM + c.len())
    }
}

/// Force field of one or more structures, ready to be packed.
pub(crate) struct Source<'a> {
    pub(crate) ff: &'a FastForceField,
    pub(crate) gaff: GaffTerms,
    /// `None`: only bonds and Lennard-Jones pairs, which UFF and GAFF share.
    pub(crate) form: Option<Form>,
    /// Constraints from [`DISTANCE`] to [`POSITION`].
    constraints: [Table; 4],
    custom: Vec<Custom>,
    /// Empty if no atom is fixed.
    pub(crate) fixed: Vec<bool>,
    /// The parameters of position constraints are relative to this point.
    pub(crate) anchor: Option<V3>,
}

impl<'a> Source<'a> {
    /// An error if the force field has terms the tables have no place for;
    /// `who` needs them.
    pub(crate) fn new(ff: &'a FastForceField, who: &str) -> Result<Source<'a>> {
        let bad = |what: &str| {
            Error::InvalidArgument(format!(
                "{who} needs a UFF, MMFF or GAFF force field in exact mode, with constraints and \
                 custom torsions at most{what}"
            ))
        };
        let opaque = ff.exact_opaque().ok_or_else(|| bad(""))?;
        let mut g = GaffTerms::default();
        let mut custom: Vec<Custom> = Vec::new();
        let mut unknown = None;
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
                } else if let Some((t, code)) = a
                    .and_then(|a| a.downcast_ref::<CustomBondedContrib>())
                    .filter(|t| t.kind() == BondedKind::Torsion)
                    .and_then(|t| Some((t, t.kernel().torsion_wgsl()?)))
                {
                    let k = custom.iter().position(|c| c.code == code);
                    let k = k.unwrap_or_else(|| {
                        custom.push(Custom {
                            code,
                            table: Table::default(),
                        });
                        custom.len() - 1
                    });
                    for (i, atoms) in t.atoms().chunks(4).enumerate() {
                        let mut p = t.inputs(i);
                        p.insert(0, t.torsion_curvature(&p));
                        custom[k].table.push(atoms, &p);
                    }
                } else {
                    unknown = Some(c.label());
                }
            });
        }
        if let Some(label) = unknown {
            return Err(bad(&format!(" (it has the term \"{label}\")")));
        }
        let b = ff.bonded();
        let mmff = b.mmff_bonds.a.len() + b.mmff_angles.a.len() > 0
            || ff.exact_nonbonded().is_some_and(|nb| nb.is_mmff());
        let uff = b.uff_angles.a.len() + b.uff_torsions.a.len() + b.uff_inversions.a.len() > 0;
        let charged = !mmff
            && ff
                .exact_nonbonded()
                .is_some_and(|nb| nb.has_electrostatics());
        let gaff = !(g.angles[0].is_empty() && g.torsions[0].is_empty());
        let form = match (mmff, uff, charged || gaff) {
            (true, false, false) => Some(Form::Mmff),
            (false, true, false) => Some(Form::Uff),
            (false, false, true) => Some(Form::Gaff),
            (false, false, false) => None,
            _ => return Err(bad("")),
        };
        let mut fixed = Vec::new();
        if !ff.fixed_points().is_empty() {
            fixed.resize(ff.num_points(), false);
            ff.fixed_points().iter().for_each(|&i| fixed[i] = true);
        }
        let places: Vec<V3> = ff
            .constraints()
            .iter()
            .filter_map(|c| match c {
                ConstraintTerm::Position(c) => Some(c.pos0),
                _ => None,
            })
            .collect();
        let anchor = (!places.is_empty()).then(|| centroid(&places));
        let mut constraints: [Table; 4] = Default::default();
        for c in ff.constraints() {
            match c {
                ConstraintTerm::Distance(c) => {
                    constraints[0].push(&[c.i, c.j], &[c.min, c.max, c.k]);
                }
                ConstraintTerm::Angle(c) => {
                    constraints[1].push(&[c.i, c.j, c.k], &[c.min, c.max, c.force]);
                }
                ConstraintTerm::Torsion(c) => {
                    constraints[2].push(&c.idx, &[c.min, c.max, c.force]);
                }
                ConstraintTerm::Position(c) => {
                    let p = sub(c.pos0, anchor.unwrap_or_default());
                    constraints[3].push(&[c.i; 3], &[p[0], p[1], p[2], c.max_displ, c.k]);
                }
            }
        }
        Ok(Source {
            ff,
            gaff: g,
            form,
            constraints,
            custom,
            fixed,
            anchor,
        })
    }

    fn has_extra(&self) -> bool {
        !self.custom.is_empty() || !self.fixed.is_empty() || !self.ff.constraints().is_empty()
    }

    pub(crate) fn is_fixed(&self, i: usize) -> bool {
        self.fixed.get(i).copied().unwrap_or(false)
    }

    /// Origin for `f32` coordinates: `anchor`, or the centroid of `pos`.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn origin(&self, pos: &[f64]) -> V3 {
        self.anchor
            .unwrap_or_else(|| centroid(pos.as_chunks::<3>().0))
    }

    /// Atoms and parameters of every term table, in the shader's order.
    pub(crate) fn kinds(&self, layout: &Layout) -> Vec<Kind<'_>> {
        let mut v = self.form_kinds(layout.form);
        if let Some(codes) = &layout.extra {
            v.resize_with(NKIND, || Table::EMPTY.kind());
            v.extend(self.constraints.iter().map(Table::kind));
            v.extend(codes.iter().map(|code| {
                let c = self.custom.iter().find(|c| c.code == *code);
                c.map_or(Table::EMPTY.kind(), |c| c.table.kind())
            }));
        }
        v
    }

    fn form_kinds(&self, form: Form) -> Vec<Kind<'_>> {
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

fn all<T>(v: &[Vec<T>]) -> Vec<&[T]> {
    v.iter().map(|x| &x[..]).collect()
}

/// Gives the fixed atoms of `pos` the coordinates they have in `start`, which
/// the GPU has rounded.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) fn restore_fixed(ff: &FastForceField, pos: &mut [f64], start: &[f64]) {
    for &i in ff.fixed_points() {
        pos[3 * i..3 * i + 3].copy_from_slice(&start[3 * i..3 * i + 3]);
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

/// Extra terms for the tests of the shaders.
#[cfg(all(test, feature = "gpu"))]
pub(crate) mod test_terms {
    use crate::core::Molecule;
    use crate::ff::custom::{CustomTorsion, WithCustomTerms};
    use crate::ff::{Constraint, ForceFieldBuilder};

    /// Four bonded atoms in a row, several times.
    fn chains(m: &Molecule) -> Vec<[usize; 4]> {
        (m.bonds().iter())
            .filter_map(|b| {
                let i = m.neighbors(b.begin).find(|&x| x != b.end)?;
                let l = m.neighbors(b.end).find(|&x| x != b.begin && x != i)?;
                Some([i, b.begin, b.end, l])
            })
            .collect()
    }

    /// Constraints of every kind, violated and not, and fixed atoms.
    pub(crate) fn constraints(m: &Molecule) -> Vec<Constraint> {
        let mut out = Vec::new();
        for (n, [i, j, k, l]) in chains(m).into_iter().enumerate() {
            let x = m.coords[i];
            let (min, max) = [
                (-30.0, 40.0),
                (170.0, -170.0),
                (100.0, -20.0),
                (60.0, 60.0),
                (180.0, 180.0),
            ][n % 5];
            out.push(Constraint::Dihedral {
                i,
                j,
                k,
                l,
                min,
                max,
                force: 0.002,
            });
            out.push(Constraint::Distance {
                i,
                j: l,
                min: 2.0,
                max: 3.0,
                k: 40.0,
            });
            out.push(Constraint::Angle {
                i,
                j,
                k,
                min: 90.0,
                max: 112.0,
                force: 0.01,
            });
            out.push(match n % 3 {
                0 => Constraint::Fixed { i },
                1 => Constraint::Position {
                    i,
                    pos: Some([x[0] + 0.6, x[1] - 0.3, x[2] + 0.2]),
                    max_displ: 0.1,
                    k: 30.0,
                },
                _ => Constraint::Position {
                    i,
                    pos: None,
                    max_displ: 0.2,
                    k: 30.0,
                },
            });
        }
        out
    }

    /// Custom torsions with three expressions, two of which are the same.
    pub(crate) fn torsions<B: ForceFieldBuilder>(m: &Molecule, b: B) -> WithCustomTerms<B> {
        let mut t = [
            CustomTorsion::new("fourier", "k*(1 + cos(n*phi - d))", &["k", "n", "d"]),
            CustomTorsion::new("same", "a*(1 + cos(b*phi - c))", &["a", "b", "c"]),
            CustomTorsion::new(
                "harmonic",
                "scale*k*d^2; d = atan2(sin(phi - p), cos(phi - p))",
                &["k", "p"],
            ),
            CustomTorsion::new(
                "odd",
                "select(step(phi), 1, 0.5)*sin(phi)^2 + 0.1*acos(0.9*cos(phi)) + 0.2*exp(sin(phi))^w",
                &["w"],
            ),
        ];
        for (n, a) in chains(m).into_iter().enumerate() {
            let x = n as f64;
            match n % 4 {
                k @ (0 | 1) => {
                    t[k].add_term(a, &[1.0 + 0.3 * x % 2.0, (1 + n % 6) as f64, 0.7 * x])
                }
                2 => t[2].add_term(a, &[4.0, 0.9 * x - 2.0]),
                _ => t[3].add_term(a, &[1.5]),
            }
        }
        let mut b = WithCustomTerms::new(b).with_global("scale", 0.5);
        for t in t {
            b = b.with(t).unwrap();
        }
        b
    }
}
