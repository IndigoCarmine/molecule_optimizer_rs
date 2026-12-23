//! Collider model: gradients, brute-force reference, exclusions, list
//! maintenance, determinism and clash removal with FIRE.

mod common;

use common::water::{R_OH, water_box};
use molecule_optimizer_rs::collider::{
    ColliderForceField, ColliderOptions, RelaxOptions, RelaxStatus, relax,
};
use molecule_optimizer_rs::core::{Atom, Molecule, UnitCell};
use molecule_optimizer_rs::ff::ForceField;
use molecule_optimizer_rs::optim::fire::{FireOptions, minimize_fire};
use molecule_optimizer_rs::optim::{
    Algorithm, MinimizeOptions, MinimizeStatus, NoObserver, minimize,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Unbonded atoms of random elements placed uniformly in a cube.
fn random_atoms(n: usize, side: f64, seed: u64, periodic: bool) -> Molecule {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut m = Molecule::new();
    for _ in 0..n {
        let z = [1u8, 6, 7, 8, 16][rng.gen_range(0..5)];
        let p = [0, 1, 2].map(|_| rng.gen_range(0.0..side));
        m.add_atom(Atom::new(z), p);
    }
    if periodic {
        m.cell = Some(UnitCell::cubic(side).unwrap());
    }
    m
}

/// O(N²) repulsion energy in f64.
fn brute_force(m: &Molecule, ff: &ColliderForceField, k: f64) -> f64 {
    let r = &ff.topology().radius;
    let n = m.num_atoms();
    let len = m.cell.map(|c| c.lengths());
    let mut e = 0.0;
    for i in 0..n {
        for j in i + 1..n {
            if ff.topology().excluded(i).contains(&(j as u32)) {
                continue;
            }
            let mut d = [0.0; 3];
            for a in 0..3 {
                d[a] = m.coords[i][a] - m.coords[j][a];
                if let Some(l) = len {
                    d[a] -= l[a] * (d[a] / l[a]).round();
                }
            }
            let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let d0 = (r[i] + r[j]) as f64;
            if dist < d0 {
                e += 0.5 * k * (d0 - dist).powi(2);
            }
        }
    }
    e
}

#[test]
fn matches_brute_force() {
    for periodic in [false, true] {
        let m = random_atoms(600, 18.0, 7, periodic);
        let o = ColliderOptions::default();
        let ff = ColliderForceField::new(&m, &o).unwrap();
        let pos = m.flat_coords();
        let e = ff.energy(&pos);
        let r = brute_force(&m, &ff, o.k_repulsion);
        assert!(r > 0.0);
        assert!((e - r).abs() <= 1e-4 * r, "periodic={periodic}: {e} vs {r}");
        let (n_clash, _) = ff.max_overlap(&pos);
        assert_eq!(n_clash, ff.clashes(&pos).len());
    }
}

fn check_gradient(m: &Molecule, o: &ColliderOptions) {
    let ff = ColliderForceField::new(m, o).unwrap();
    let pos = m.flat_coords();
    let mut g = vec![0.0; pos.len()];
    ff.energy_grad(&pos, &mut g);
    let h = 1e-3;
    let mut worst: f64 = 0.0;
    let scale = g.iter().fold(1.0f64, |a, b| a.max(b.abs()));
    for k in (0..pos.len()).step_by(7) {
        let mut p = pos.clone();
        p[k] += h;
        let ep = ff.energy(&p);
        p[k] -= 2.0 * h;
        let em = ff.energy(&p);
        let fd = (ep - em) / (2.0 * h);
        worst = worst.max((fd - g[k]).abs() / scale);
    }
    assert!(worst < 5e-3, "relative gradient error {worst}");
}

#[test]
fn gradient_matches_finite_differences() {
    // compressed water lattice: springs strained and many overlaps
    let mut m = water_box([4, 4, 4], 2.4, 3);
    let o = ColliderOptions {
        k_torsion: 20.0,
        ..ColliderOptions::default()
    };
    check_gradient(&m, &o);
    m.cell = None;
    check_gradient(&m, &o);
    check_gradient(&random_atoms(300, 12.0, 1, true), &o);
}

#[test]
fn exclusions_and_rest_lengths() {
    let m = water_box([3, 3, 3], 3.1, 1);
    let ff = ColliderForceField::new(&m, &ColliderOptions::default()).unwrap();
    let t = ff.topology();
    assert_eq!(t.spring_counts(), [54, 27, 0]);
    for w in 0..27 {
        let o = 3 * w;
        assert_eq!(t.excluded(o), &[o as u32 + 1, o as u32 + 2]);
    }
    // the input geometry is the spring rest state
    let pos = m.flat_coords();
    let b = ff.energy_breakdown(&pos);
    for (k, e) in &b[1..] {
        assert!(e.abs() < 1e-6, "{k}: {e}");
    }
    for c in ff.clashes(&pos) {
        assert_ne!(c.i / 3, c.j / 3, "intramolecular clash {c:?}");
    }
}

#[test]
fn clash_free_structure_has_zero_energy() {
    let m = water_box([3, 3, 3], 4.0, 2);
    let ff = ColliderForceField::new(&m, &ColliderOptions::default()).unwrap();
    let pos = m.flat_coords();
    assert!(ff.energy(&pos).abs() < 1e-6);
    assert_eq!(ff.max_overlap(&pos).0, 0);
}

#[test]
fn list_is_rebuilt_after_large_moves() {
    let m = random_atoms(400, 15.0, 4, false);
    let ff = ColliderForceField::new(&m, &ColliderOptions::default()).unwrap();
    let mut pos = m.flat_coords();
    ff.energy(&pos);
    assert_eq!(ff.stats().list_builds, 1);
    pos[0] += 0.1;
    ff.energy(&pos);
    assert_eq!(ff.stats().list_builds, 1);
    // move one atom by more than skin/2 and compare with a fresh model
    pos[3] += 0.3;
    pos[4] += 0.2;
    let e = ff.energy(&pos);
    assert_eq!(ff.stats().list_builds, 2);
    let mut m2 = m.clone();
    m2.set_flat_coords(&pos);
    let fresh = ColliderForceField::new(&m2, &ColliderOptions::default()).unwrap();
    assert_eq!(e, fresh.energy(&pos));
}

#[test]
fn result_does_not_depend_on_thread_count() {
    let m = water_box([8, 8, 8], 2.6, 5);
    let pos = m.flat_coords();
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let ff = ColliderForceField::new(&m, &ColliderOptions::default()).unwrap();
            let mut g = vec![0.0; pos.len()];
            let e = ff.energy_grad(&pos, &mut g);
            (e, g)
        })
    };
    let (e1, g1) = run(1);
    let (e4, g4) = run(4);
    assert_eq!(e1.to_bits(), e4.to_bits());
    assert!(g1.iter().zip(&g4).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn fixed_atoms_do_not_move() {
    let m = water_box([3, 3, 3], 2.4, 6);
    let o = ColliderOptions {
        fixed: vec![0, 5],
        ..ColliderOptions::default()
    };
    let ff = ColliderForceField::new(&m, &o).unwrap();
    let mut pos = m.flat_coords();
    let start = pos.clone();
    minimize_fire(&ff, &mut pos, &FireOptions::default(), &mut NoObserver);
    for f in [0, 5] {
        assert_eq!(&pos[3 * f..3 * f + 3], &start[3 * f..3 * f + 3]);
    }
}

fn bond_lengths(m: &Molecule) -> Vec<f64> {
    let cell = m.cell;
    m.bonds()
        .iter()
        .map(|b| {
            let (p, q) = (m.coords[b.begin], m.coords[b.end]);
            match cell {
                Some(c) => c.distance(p, q),
                None => {
                    ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
                }
            }
        })
        .collect()
}

#[test]
fn relax_removes_clashes() {
    // periodic: the box keeps the density, so the lattice spacing must stay
    // above the O-O contact distance (2.48 Å); isolated: the cluster can expand
    for (periodic, spacing) in [(true, 2.75), (false, 2.3)] {
        let mut m = water_box([6, 6, 6], spacing, 8);
        if !periodic {
            m.cell = None;
        }
        let o = ColliderOptions::default();
        let rep = relax(&mut m, &o, &RelaxOptions::default()).unwrap();
        assert!(rep.clashes_before > 0, "{rep:?}");
        assert_eq!(rep.status, RelaxStatus::Resolved, "{rep:?}");
        assert!(rep.max_overlap_after < 0.05, "{rep:?}");
        assert!(rep.energy < rep.energy_before);
        for l in bond_lengths(&m) {
            assert!((l - R_OH).abs() < 0.05, "bond {l}");
        }
    }
}

#[test]
fn fire_through_minimize() {
    let m = water_box([3, 3, 3], 2.5, 9);
    let ff = ColliderForceField::new(&m, &ColliderOptions::default()).unwrap();
    let mut pos = m.flat_coords();
    let opts = MinimizeOptions {
        max_iters: 5000,
        force_tol: 1e-3,
        algorithm: Algorithm::Fire,
        ..MinimizeOptions::default()
    };
    let r = minimize(&ff, &mut pos, &opts, &mut NoObserver);
    assert_eq!(r.status, MinimizeStatus::Converged, "{r:?}");
}

#[test]
fn triclinic_cells_are_rejected() {
    let mut m = random_atoms(10, 20.0, 1, false);
    m.cell = Some(UnitCell::from_parameters(20.0, 20.0, 20.0, 90.0, 90.0, 60.0).unwrap());
    assert!(ColliderForceField::new(&m, &ColliderOptions::default()).is_err());
}
