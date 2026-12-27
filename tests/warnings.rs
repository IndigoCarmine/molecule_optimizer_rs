//! Missing parameters: UFF, MMFF and GAFF leave the terms out and say so in
//! the same form.

use molecule_optimizer_rs::calc::{self, OptimizeOptions};
use molecule_optimizer_rs::core::{Atom, BondOrder, Molecule};
use molecule_optimizer_rs::fast::{FastBuilder, FastOptions};
use molecule_optimizer_rs::ff::gaff::{GaffBuilder, GaffVariant};
use molecule_optimizer_rs::ff::mmff::{MmffBuilder, MmffMolProperties, MmffVariant};
use molecule_optimizer_rs::ff::uff::UffBuilder;
use molecule_optimizer_rs::ff::{
    ForceField, ForceFieldBuilder, ForceFieldKind, Warning, WarningKind, assign,
};
use molecule_optimizer_rs::perception;

/// Methanol, and at a distance an atom of element `z` if it is not 0.
fn methanol_and(z: u8) -> Molecule {
    let mut m = Molecule::new();
    let atoms = [
        (6, [-0.36, 0.0, 0.0]),
        (8, [1.05, 0.0, 0.1]),
        (1, [-0.75, 1.02, 0.0]),
        (1, [-0.75, -0.51, 0.89]),
        (1, [-0.75, -0.51, -0.89]),
        (1, [1.37, 0.4, -0.72]),
    ];
    for (z, x) in atoms {
        m.add_atom(Atom::new(z), x);
    }
    for (a, b) in [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5)] {
        m.add_bond(a, b, BondOrder::Single);
    }
    if z != 0 {
        m.add_atom(Atom::new(z), [3.2, 0.3, 0.4]);
    }
    perception::sanitize(&mut m).unwrap();
    m
}

fn texts(w: &[Warning]) -> Vec<String> {
    w.iter().map(|w| w.to_string()).collect()
}

/// `b` and its fast versions agree on `m`; returns the warnings and gradient.
fn check<B: ForceFieldBuilder + Clone + 'static>(b: &B, m: &Molecule) -> (Vec<Warning>, Vec<f64>) {
    let ff = b.build(m, &[]).unwrap();
    let x = m.flat_coords();
    let mut g = vec![0.0; x.len()];
    let e = ff.energy_grad(&x, &mut g);
    assert!(e.is_finite());
    let mut modes = vec![(FastOptions::exact(), 1e-12)];
    if !b.name().starts_with("GAFF") {
        modes.push((FastOptions::approximate(), 1e-3));
    }
    for (o, tol) in modes {
        let fast = FastBuilder::new(b.clone(), o);
        // the second time from the cache
        for _ in 0..2 {
            let f = fast.build_dyn(m, &[]).unwrap();
            assert_eq!(f.warnings(), ff.warnings());
            let mut h = vec![0.0; x.len()];
            let d = f.energy_grad(&x, &mut h) - e;
            assert!(d.abs() < tol * e.abs().max(1.0), "{}: {d}", b.name());
            for (a, b) in g.iter().zip(&h) {
                assert!((a - b).abs() < tol * a.abs().max(1.0), "{a} {b}");
            }
        }
    }
    let r = calc::optimize::optimize(m, b, &OptimizeOptions::default()).unwrap();
    assert_eq!(r.warnings, ff.warnings());
    assert_eq!(calc::energy::energy(m, b).unwrap().warnings, ff.warnings());
    (ff.warnings().to_vec(), g)
}

/// `z` has no type: one warning, and the rest as if the atom were not there.
fn check_untyped<B: ForceFieldBuilder + Clone + 'static>(b: &B, z: u8, text: &str) {
    let (none, g0) = check(b, &methanol_and(0));
    assert_eq!(texts(&none), [""; 0], "{}", b.name());
    let (w, g) = check(b, &methanol_and(z));
    assert_eq!(texts(&w), [text]);
    assert_eq!(w[0].kind, WarningKind::AtomType);
    assert_eq!(w[0].terms, [[6]]);
    assert_eq!(g[..18], g0[..]);
    assert_eq!(g[18..], [0.0; 3]);
}

#[test]
fn same_warning_from_every_force_field() {
    let mmff = MmffBuilder {
        ignore_interfrag_interactions: false,
        ..Default::default()
    };
    let uff = UffBuilder {
        ignore_interfrag_interactions: false,
        ..Default::default()
    };
    let gaff = GaffBuilder {
        charges: Some(vec![0.1, -0.6, 0.0, 0.0, 0.0, 0.4]),
        ..Default::default()
    };
    let end = "(atoms 6); left out of all terms";
    check_untyped(&mmff, 54, &format!("MMFF94: no atom type for Xe {end}"));
    check_untyped(&uff, 54, &format!("UFF: no atom type for Xe {end}"));
    let mut charged = gaff.clone();
    charged.charges.as_mut().unwrap().push(0.1);
    let (_, g0) = check(&gaff, &methanol_and(0));
    let (w, g) = check(&charged, &methanol_and(54));
    assert_eq!(texts(&w), [format!("GAFF: no atom type for Xe {end}")]);
    // not even its charge acts
    assert_eq!(g[..18], g0[..]);
    assert_eq!(g[18..], [0.0; 3]);
}

#[test]
fn gaff_warns_about_water() {
    let mut m = Molecule::new();
    for k in 0..2 {
        let d = 2.8 * k as f64;
        let o = m.add_atom(Atom::new(8), [d, 0.0, 0.0]);
        for y in [0.76, -0.76] {
            let h = m.add_atom(Atom::new(1), [d + 0.59, y, 0.0]);
            m.add_bond(o, h, BondOrder::Single);
        }
    }
    perception::sanitize(&mut m).unwrap();
    let b = GaffBuilder {
        charges: Some([-0.8, 0.4, 0.4].repeat(2)),
        ..GaffBuilder::new(GaffVariant::Gaff2)
    };
    let (w, _) = check(&b, &m);
    let t = texts(&w);
    assert_eq!(w[0].kind, WarningKind::VanDerWaals);
    assert_eq!(w[0].terms.len(), 4);
    assert!(
        t[0].ends_with(
            "no van der Waals parameters for hw (atoms 1, 2, 4, 5); left out of all nonbonded terms"
        ),
        "{t:?}"
    );
    assert_eq!(
        t[2],
        "GAFF2: water (2 molecules) has no van der Waals parameters in GAFF2; GAFF 1.81 includes those of TIP3P"
    );
    let r = calc::optimize::optimize(&m, &b, &OptimizeOptions::default()).unwrap();
    assert!(r.energy.abs() < 1.0, "{}", r.energy);
    // GAFF 1.81 has the parameters, and says where they come from
    let b = GaffBuilder {
        variant: GaffVariant::Gaff,
        strict: true,
        ..b
    };
    let (w, _) = check(&b, &m);
    assert_eq!(w.len(), 1);
    assert_eq!(w[0].kind, WarningKind::Note);
    let text = w[0].to_string();
    assert!(
        text.starts_with("GAFF: water (2 molecules) has the van der Waals parameters of TIP3P"),
        "{text}"
    );
    assert_eq!(b.assign(&m).unwrap().warnings, [w[0].what.clone()]);
}

#[test]
fn assignment_reports_the_same() {
    let m = methanol_and(54);
    for (kind, name) in [
        (ForceFieldKind::Mmff94, "MMFF94"),
        (ForceFieldKind::Uff, "UFF"),
        (ForceFieldKind::Gaff, "GAFF"),
    ] {
        let a = assign(&m, kind).unwrap();
        assert_eq!(a.missing, [6]);
        assert_eq!(
            texts(&a.warnings),
            [format!(
                "{name}: no atom type for Xe (atoms 6); left out of all terms"
            )]
        );
    }
    // the typed atoms keep their charges
    let q = |m| {
        let p = MmffMolProperties::new(m, MmffVariant::Mmff94).unwrap();
        p.partial_charges().to_vec()
    };
    let (q0, q1) = (q(&methanol_and(0)), q(&m));
    assert!(q0[1] < -0.5);
    assert_eq!(q1[..6], q0[..]);
    assert_eq!(q1[6], 0.0);
}
