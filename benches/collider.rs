//! Collider model on periodic water boxes with overlaps (~5k and ~100k
//! atoms): setup, energy + gradient, neighbor-list rebuild, relaxation and
//! thread scaling.
//!
//! `cargo bench --bench collider` (set `COLLIDER_BENCH_QUICK=1` to skip the
//! 100k-atom system).

#[path = "../tests/common/water.rs"]
mod water;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use molecule_optimizer_rs::Molecule;
use molecule_optimizer_rs::collider::{
    ColliderForceField, ColliderOptions, RelaxOptions, relax_with,
};
use molecule_optimizer_rs::ff::ForceField;
use std::hint::black_box;
use std::time::Duration;

fn systems() -> Vec<(String, Molecule)> {
    let mut sides = vec![12usize]; // 5184 atoms
    if std::env::var_os("COLLIDER_BENCH_QUICK").is_none() {
        sides.push(32); // 98304 atoms
    }
    sides
        .into_iter()
        .map(|k| {
            let m = water::water_box([k, k, k], 2.6, 1);
            (format!("{}atoms", m.num_atoms()), m)
        })
        .collect()
}

fn bench(c: &mut Criterion) {
    let systems = systems();
    let opts = ColliderOptions::default();
    let mut g = c.benchmark_group("collider");
    g.sample_size(20)
        .measurement_time(Duration::from_secs(3))
        .warm_up_time(Duration::from_secs(1));
    for (name, m) in &systems {
        let pos = m.flat_coords();
        g.bench_function(BenchmarkId::new("setup", name), |b| {
            b.iter(|| black_box(ColliderForceField::new(black_box(m), &opts).unwrap()))
        });
        let ff = ColliderForceField::new(m, &opts).unwrap();
        let mut grad = vec![0.0; pos.len()];
        g.bench_function(BenchmarkId::new("energy_grad", name), |b| {
            b.iter(|| black_box(ff.energy_grad(black_box(&pos), &mut grad)))
        });
        g.bench_function(BenchmarkId::new("rebuild", name), |b| {
            b.iter(|| ff.rebuild(black_box(&pos)))
        });
        g.bench_function(BenchmarkId::new("relax", name), |b| {
            b.iter(|| {
                let mut p = pos.clone();
                black_box(relax_with(&ff, &mut p, &RelaxOptions::default()))
            })
        });
    }
    g.finish();

    let mut g = c.benchmark_group("collider_thread_scaling");
    g.sample_size(20)
        .measurement_time(Duration::from_secs(2))
        .warm_up_time(Duration::from_secs(1));
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut counts = vec![1usize, 2, 4, 8, 16];
    counts.retain(|&t| t < max_threads);
    counts.push(max_threads);
    let (name, m) = systems.last().unwrap();
    let pos = m.flat_coords();
    let ff = ColliderForceField::new(m, &opts).unwrap();
    for &t in &counts {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build()
            .unwrap();
        let mut grad = vec![0.0; pos.len()];
        g.bench_function(BenchmarkId::new(format!("{name}/energy_grad"), t), |b| {
            b.iter(|| pool.install(|| black_box(ff.energy_grad(black_box(&pos), &mut grad))))
        });
    }
    g.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
