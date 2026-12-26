use super::*;
use crate::core::Atom;
use crate::optim::MinimizeOptions;
use crate::{calc, ff::ForceField};

fn molecule(atoms: &[(u8, [f64; 3])]) -> Molecule {
    let mut m = Molecule::new();
    for &(z, p) in atoms {
        m.add_atom(Atom::new(z), p);
    }
    m
}

/// One molecule with elements of the shells n = 1, 2, 3 and 5, no symmetry.
fn mixed() -> Molecule {
    molecule(&[
        (6, [0.0, 0.1, 0.0]),
        (53, [2.1, 0.0, 0.2]),
        (16, [-0.9, 1.5, 0.1]),
        (1, [-2.1, 1.2, 0.6]),
        (7, [-0.6, -0.8, 1.1]),
        (1, [-0.1, -1.7, 1.0]),
        (1, [-1.6, -0.9, 1.0]),
        (1, [-0.3, -0.5, -0.9]),
    ])
}

#[test]
fn gradient_matches_finite_differences() {
    let m = mixed();
    let b = Am1Builder {
        scf: ScfOptions {
            tolerance: 1e-10,
            ..Default::default()
        },
        ..Default::default()
    };
    let g = single_point(&m, &b).unwrap().gradient.concat();
    let pos = m.flat_coords();
    let h = 1e-4;
    let at = |i: usize, s: f64| {
        let mut m = m.clone();
        let mut p = pos.clone();
        p[i] += s;
        m.set_flat_coords(&p);
        single_point(&m, &b).unwrap().heat_of_formation
    };
    for i in 0..pos.len() {
        let n = (8.0 * (at(i, h) - at(i, -h)) - at(i, 2.0 * h) + at(i, -2.0 * h)) / (12.0 * h);
        assert!((n - g[i]).abs() < 2e-5, "{i}: {n} {}", g[i]);
    }
}

#[test]
fn rotation_and_order_invariance() {
    let m = mixed();
    let e = single_point(&m, &Am1Builder::default()).unwrap();
    // rotated by 90 degrees (axes permuted) and with reversed atoms
    let atoms: Vec<(u8, [f64; 3])> = m
        .atoms()
        .iter()
        .zip(&m.coords)
        .rev()
        .map(|(a, p)| (a.atomic_num, [p[1], p[2], p[0]]))
        .collect();
    let r = single_point(&molecule(&atoms), &Am1Builder::default()).unwrap();
    assert!((e.heat_of_formation - r.heat_of_formation).abs() < 1e-7);
    for (a, b) in e.charges.iter().zip(r.charges.iter().rev()) {
        assert!((a - b).abs() < 1e-7);
    }
}

#[test]
fn peptide_term_gradient() {
    let m = molecule(&[
        (8, [0.1, 1.2, 0.0]),
        (6, [0.0, 0.0, 0.0]),
        (7, [1.2, -0.6, 0.2]),
        (1, [1.3, -1.5, 0.5]),
        (1, [2.0, -0.1, -0.2]),
        (1, [-0.9, -0.5, -0.3]),
    ]);
    let t = peptide::correction(&m).unwrap();
    let pos = m.flat_coords();
    let mut g = vec![0.0; pos.len()];
    assert!(t.energy_grad(&pos, &mut g) > 0.1);
    for i in 0..pos.len() {
        let e = |s: f64| {
            let mut p = pos.clone();
            p[i] += s;
            t.energy(&p)
        };
        assert!(((e(1e-5) - e(-1e-5)) / 2e-5 - g[i]).abs() < 1e-6);
    }
}

/// The amide group is recognized at the current coordinates, not only in the
/// structure the force field was built from (HC(=O)NHF, N-H of 1.4 Å there).
#[test]
fn peptide_group_found_after_build() {
    let atoms = |r: f64| {
        molecule(&[
            (8, [0.0, 1.22, 0.0]),
            (6, [0.0, 0.0, 0.0]),
            (7, [1.2, -0.66, 0.0]),
            (1, [1.2, -0.66 - r * 0.8, r * 0.6]),
            (9, [2.3, 0.1, -0.3]),
            (1, [-0.95, -0.55, 0.0]),
        ])
    };
    let am1 = Am1Builder {
        peptide_correction: true,
        ..Default::default()
    };
    let (start, end) = (atoms(1.4), atoms(1.0));
    let sp = |m: &Molecule, b: &Am1Builder| single_point(m, b).unwrap().heat_of_formation;
    let correction = |m: &Molecule| sp(m, &am1) - sp(m, &Am1Builder::default());
    assert!(correction(&end) > 0.1);
    for (built, at) in [(&start, &end), (&end, &start)] {
        let e = am1.build(built, &[]).unwrap().energy(&at.flat_coords());
        assert!((e - sp(at, &am1)).abs() < 1e-6, "{e} {}", sp(at, &am1));
    }
}

#[test]
fn builder_supports_constraints_and_fixed_atoms() {
    let m = molecule(&[(8, [0.0; 3]), (1, [0.96, 0.0, 0.0]), (1, [-0.3, 0.9, 0.0])]);
    let ff = Am1Builder::default().build(&m, &[]).unwrap();
    let pos = m.flat_coords();
    let mut g = vec![0.0; 9];
    let e = ff.energy_grad(&pos, &mut g);
    assert!(
        (e - single_point(&m, &Am1Builder::default())
            .unwrap()
            .heat_of_formation)
            .abs()
            < 1e-7
    );
    let c = Constraint::Distance {
        i: 0,
        j: 1,
        min: 1.1,
        max: 1.1,
        k: 1e5,
    };
    let opts = calc::OptimizeOptions {
        minimize: MinimizeOptions::mopac(),
        constraints: vec![c],
    };
    let r = calc::optimize::optimize(&m, &Am1Builder::default(), &opts).unwrap();
    assert!((crate::core::geometry::dist(r.coords[0], r.coords[1]) - 1.1).abs() < 1e-2);
}

#[test]
fn invalid_input() {
    let b = Am1Builder::default();
    assert!(matches!(
        single_point(&molecule(&[(26, [0.0; 3])]), &b),
        Err(Error::MissingParameters(_))
    ));
    // odd number of electrons
    let oh = molecule(&[(8, [0.0; 3]), (1, [0.96, 0.0, 0.0])]);
    assert!(single_point(&oh, &b).is_err());
    assert!(
        single_point(
            &oh,
            &Am1Builder {
                charge: Some(-1),
                ..b.clone()
            }
        )
        .is_ok()
    );
    assert!(single_point(&molecule(&[(1, [0.0; 3]), (1, [0.0; 3])]), &b).is_err());
    let mut implicit = molecule(&[(6, [0.0; 3])]);
    implicit.atom_mut(0).implicit_hs = 4;
    assert!(single_point(&implicit, &b).is_err());
}
