//! Minimization of large aggregates on the CPU and (feature `gpu`, if there
//! is one) on the GPU.

use molecule_optimizer_rs::Molecule;
use molecule_optimizer_rs::calc::assembly::combine_molecules;
use molecule_optimizer_rs::fast::aggregate::{AggregateOptions, minimize_aggregate};
use molecule_optimizer_rs::fast::{FastBuilder, FastForceField, FastOptions};
use molecule_optimizer_rs::ff::custom::{CustomExternal, CustomTorsion, WithCustomTerms};
use molecule_optimizer_rs::ff::gaff::{GaffBuilder, GaffVariant};
use molecule_optimizer_rs::ff::mmff::{MmffBuilder, MmffMolProperties, MmffVariant};
use molecule_optimizer_rs::ff::uff::UffBuilder;
use molecule_optimizer_rs::ff::{Constraint, ForceField};
use molecule_optimizer_rs::io;
use molecule_optimizer_rs::optim::{MinimizeOptions, NoObserver, minimize_with};

fn builder() -> FastBuilder<MmffBuilder> {
    let b = MmffBuilder {
        ignore_interfrag_interactions: false,
        ..Default::default()
    };
    FastBuilder::new(b, FastOptions::exact())
}

/// `n` paracetamol molecules on a grid, every other one turned over.
fn droplet(n: usize) -> Molecule {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/data/paracetamol.mol");
    let one = io::read_file(path).unwrap().remove(0);
    let mut all = combine_molecules(&[(one.clone(), n)]);
    let mut x = one.flat_coords().repeat(n);
    let side = (n as f64).cbrt().ceil() as usize;
    for (k, m) in x.chunks_mut(3 * one.num_atoms()).enumerate() {
        let s = if k % 2 == 0 { 1.0 } else { -1.0 };
        let at = [k % side, k / side % side, k / side / side].map(|c| 9.5 * c as f64);
        for a in m.chunks_mut(3) {
            (a[0], a[1], a[2]) = (a[0] + at[0], s * a[1] + at[1], s * a[2] + at[2]);
        }
    }
    all.set_flat_coords(&x);
    all
}

fn largest_gradient(ff: &FastForceField, x: &[f64]) -> f64 {
    let mut g = vec![0.0; x.len()];
    ff.energy_grad(x, &mut g);
    g.iter().fold(0.0, |m, v| f64::max(m, v.abs()))
}

#[test]
fn reaches_minima_mmff() {
    let mol = droplet(18);
    reaches_minima(&mol, &builder().build_fast(&mol, &[]).unwrap());
}

#[test]
fn reaches_minima_uff() {
    let mol = droplet(18);
    let b = UffBuilder {
        ignore_interfrag_interactions: false,
        ..Default::default()
    };
    let b = FastBuilder::new(b, FastOptions::exact());
    reaches_minima(&mol, &b.build_fast(&mol, &[]).unwrap());
}

#[test]
fn reaches_minima_gaff() {
    let mol = droplet(18);
    let q = MmffMolProperties::new(&mol, MmffVariant::Mmff94).unwrap();
    for v in [GaffVariant::Gaff, GaffVariant::Gaff2] {
        let b = GaffBuilder::new(v).with_charges(q.partial_charges().to_vec());
        let b = FastBuilder::new(b, FastOptions::exact());
        reaches_minima(&mol, &b.build_fast(&mol, &[]).unwrap());
    }
}

fn reaches_minima(mol: &Molecule, ff: &FastForceField) {
    let start = mol.flat_coords();
    let mut x = start.clone();
    let opts = MinimizeOptions {
        max_iters: 20_000,
        ..Default::default()
    };
    let usual = minimize_with(ff, &mut x, &opts, false, &mut NoObserver);
    let e0 = ff.energy(&start);
    let check = |x: &[f64], r: molecule_optimizer_rs::fast::aggregate::AggregateResult| {
        assert!(r.converged, "{r:?}");
        assert_eq!(r.energy, ff.energy(x));
        assert_eq!(r.grad_max, largest_gradient(ff, x));
        assert!(r.grad_max <= 0.01);
        // another minimum perhaps, but one as good
        let gain = (e0 - r.energy) / (e0 - usual.energy);
        assert!(gain > 0.85, "{gain} {r:?} {}", usual.energy);
        assert!(r.iterations < usual.iterations);
    };
    let mut x = start.clone();
    let r = minimize_aggregate(ff, &mut x, &AggregateOptions::default()).unwrap();
    check(&x, r);
    #[cfg(feature = "gpu")]
    {
        use molecule_optimizer_rs::fast::gpu::{GpuContext, GpuMinimizer};
        let Ok(ctx) = GpuContext::new_blocking() else {
            return;
        };
        let gpu = GpuMinimizer::new(&ctx);
        let run = |start: &[f64], opts: &AggregateOptions| {
            let mut x = start.to_vec();
            let r = gpu.minimize_aggregate(ff, &mut x, opts).unwrap();
            (x, r)
        };
        let (x, r) = run(&start, &AggregateOptions::default());
        check(&x, r);
        // the same again, and far away from the origin
        assert_eq!(run(&start, &AggregateOptions::default()).0, x);
        let far: Vec<f64> = start.iter().map(|v| v + 1000.0).collect();
        let (y, r) = run(&far, &AggregateOptions::default());
        check(&y, r);
        // limits
        let few = AggregateOptions {
            max_iters: 7,
            attempts: 1,
            ..Default::default()
        };
        let (_, r) = run(&start, &few);
        assert!(!r.converged && r.iterations == 7, "{r:?}");
        // molecules pushed into each other
        let mut bad = start.clone();
        let n = bad.len() / 18;
        for i in 0..n {
            bad[n + i] = bad[i] + 0.3;
        }
        let (_, r) = run(&bad, &AggregateOptions::default());
        assert!(r.energy.is_finite() && r.grad_max < 1.0, "{r:?}");
    }
}

/// Chains of whole-GPU minimizations.
#[cfg(feature = "gpu")]
#[test]
fn basin_hopping_of_a_large_aggregate() {
    use molecule_optimizer_rs::calc::{BasinHoppingOptions, basin_hopping_gpu};
    use molecule_optimizer_rs::fast::gpu::{GpuContext, GpuMinimizer};
    let Ok(ctx) = GpuContext::new_blocking() else {
        return;
    };
    let mol = droplet(18);
    let opts = BasinHoppingOptions {
        num_chains: 2,
        num_hops: 6,
        hop_max_iters: 5000,
        ..Default::default()
    };
    let gpu = GpuMinimizer::new(&ctx);
    let r = basin_hopping_gpu(&mol, &builder(), &opts, &gpu).unwrap();
    assert_eq!(r.hops, 12);
    assert_eq!(r.rejected_failed, 0);
    let ff = builder().build_fast(&mol, &[]).unwrap();
    assert!(!r.minima.is_empty());
    for m in &r.minima {
        let x: Vec<f64> = m.coords.iter().flatten().copied().collect();
        assert!((ff.energy(&x) - m.energy).abs() < 1e-6);
        assert!(largest_gradient(&ff, &x) <= 0.01);
    }
}

/// The first molecule of [`droplet`] fixed, the fifth one tied to a place,
/// the third and the fourth pulled together.
fn tied(mol: &Molecule) -> Vec<Constraint> {
    let n = mol.num_atoms() / 18;
    let mut c: Vec<_> = (0..n).map(|i| Constraint::Fixed { i }).collect();
    c.push(Constraint::Position {
        i: 4 * n,
        pos: None,
        max_displ: 0.1,
        k: 200.0,
    });
    c.push(Constraint::distance(2 * n, 3 * n, 4.0, 300.0));
    c
}

fn check_tied(mol: &Molecule, x: &[f64]) {
    let n = mol.num_atoms() / 18;
    let start = mol.flat_coords();
    assert_eq!(x[..3 * n], start[..3 * n]);
    let d = |a: &[f64], b: &[f64]| -> f64 {
        let s: f64 = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum();
        s.sqrt()
    };
    let r = 12 * n..12 * n + 3;
    let moved = d(&x[r.clone()], &start[r]);
    assert!(moved < 0.2, "{moved}");
    let d = d(&x[6 * n..6 * n + 3], &x[9 * n..9 * n + 3]);
    assert!((d - 4.0).abs() < 0.1, "{d}");
}

#[test]
fn constraints_and_custom_torsions() {
    let mol = droplet(18);
    // around every bond between heavy atoms
    let mut t = CustomTorsion::new("turn", "k*(1 + cos(3*phi - 1))", &["k"]);
    let heavy = |i: usize| mol.atom(i).atomic_num > 1;
    for b in mol.bonds() {
        let end = |a: usize, o: usize| mol.neighbors(a).find(|&x| x != o);
        if heavy(b.begin)
            && heavy(b.end)
            && let (Some(i), Some(l)) = (end(b.begin, b.end), end(b.end, b.begin))
        {
            t.add_term([i, b.begin, b.end, l], &[1.5]);
        }
    }
    let b = WithCustomTerms::new(MmffBuilder::default())
        .with(t)
        .unwrap();
    let ff = FastBuilder::new(b, FastOptions::exact())
        .build_fast(&mol, &tied(&mol))
        .unwrap();
    let opts = AggregateOptions::default();
    let check = |x: &[f64], r: molecule_optimizer_rs::fast::aggregate::AggregateResult| {
        assert!(r.converged, "{r:?}");
        assert!(r.iterations < 6000, "{r:?}");
        assert!(largest_gradient(&ff, x) <= 0.01);
        check_tied(&mol, x);
    };
    let mut x = mol.flat_coords();
    let r = minimize_aggregate(&ff, &mut x, &opts).unwrap();
    check(&x, r);
    #[cfg(feature = "gpu")]
    {
        use molecule_optimizer_rs::fast::gpu::{GpuContext, GpuMinimizer};
        let Ok(ctx) = GpuContext::new_blocking() else {
            return;
        };
        let gpu = GpuMinimizer::new(&ctx);
        let mut x = mol.flat_coords();
        let r = gpu.minimize_aggregate(&ff, &mut x, &opts).unwrap();
        check(&x, r);
    }
}

/// Also through the search for large systems.
#[cfg(feature = "gpu")]
#[test]
fn basin_hopping_with_constraints() {
    use molecule_optimizer_rs::calc::{BasinHoppingOptions, basin_hopping_gpu};
    use molecule_optimizer_rs::fast::gpu::{GpuContext, GpuMinimizer};
    let Ok(ctx) = GpuContext::new_blocking() else {
        return;
    };
    let mol = droplet(18);
    let opts = BasinHoppingOptions {
        num_chains: 2,
        num_hops: 3,
        hop_max_iters: 5000,
        constraints: tied(&mol),
        ..Default::default()
    };
    let gpu = GpuMinimizer::new(&ctx);
    let r = basin_hopping_gpu(&mol, &builder(), &opts, &gpu).unwrap();
    assert_eq!((r.hops, r.rejected_failed), (6, 0));
    assert!(!r.minima.is_empty());
    for m in &r.minima {
        let x: Vec<f64> = m.coords.iter().flatten().copied().collect();
        check_tied(&mol, &x);
    }
}

#[test]
fn bad_input() {
    let mol = droplet(2);
    let opts = AggregateOptions::default();
    let wall = CustomExternal::new("wall", "x^2", &[]).atoms(0..5, &[]);
    let wall = WithCustomTerms::new(MmffBuilder::default())
        .with(wall)
        .unwrap();
    let wall = FastBuilder::new(wall, FastOptions::exact());
    let wall = wall.build_fast(&mol, &[]).unwrap();
    let e = minimize_aggregate(&wall, &mut mol.flat_coords(), &opts).unwrap_err();
    assert!(e.to_string().contains("Custom:wall"), "{e}");
    let ff = builder().build_fast(&mol, &[]).unwrap();
    assert!(minimize_aggregate(&ff, &mut [0.0; 3], &opts).is_err());
}
