//! Clash removal of a ~100k-atom system with the collider model.
//!
//! `cargo run --release --example collider_relax -- [waters_per_side] [spacing]`
//!
//! Builds a periodic box of randomly oriented waters on a lattice (default
//! 32³ waters = 98,304 atoms, spacing 2.75 Å so that many molecules
//! overlap), then times the model setup, one energy + gradient, a
//! neighbor-list rebuild and the FIRE relaxation.

#[path = "../tests/common/water.rs"]
mod water;

use molecule_optimizer_rs::collider::{
    ColliderForceField, ColliderOptions, RelaxOptions, relax_with,
};
use molecule_optimizer_rs::ff::ForceField;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let k: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(32);
    let spacing: f64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(2.75);
    let t = Instant::now();
    let m = water::water_box([k, k, k], spacing, 1);
    println!("generated {} atoms in {:.2?}", m.num_atoms(), t.elapsed());

    let t = Instant::now();
    let ff = ColliderForceField::new(&m, &ColliderOptions::default()).unwrap();
    println!("setup: {:.2?}", t.elapsed());
    let mut pos = m.flat_coords();
    let mut g = vec![0.0; pos.len()];

    let t = Instant::now();
    ff.rebuild(&pos);
    println!("first list build: {:.2?}  {:?}", t.elapsed(), ff.stats());
    let reps = 50;
    let t = Instant::now();
    for _ in 0..reps {
        ff.rebuild(&pos);
    }
    println!("list rebuild: {:.2?}", t.elapsed() / reps);
    let t = Instant::now();
    let mut e = ff.energy_grad(&pos, &mut g);
    for _ in 1..reps {
        e = ff.energy_grad(&pos, &mut g);
    }
    println!(
        "energy + gradient: {:.2?}  (E = {e:.3})",
        t.elapsed() / reps
    );
    let t = Instant::now();
    for _ in 0..reps {
        std::hint::black_box(ff.energy(&pos));
    }
    println!("energy only: {:.2?}", t.elapsed() / reps);

    let rep = relax_with(&ff, &mut pos, &RelaxOptions::default());
    println!(
        "relax: {:?} after {} FIRE steps in {:.2?} ({:.2?}/step), list builds {}",
        rep.status,
        rep.iterations,
        rep.relax_time,
        rep.relax_time / rep.iterations.max(1) as u32,
        ff.stats().list_builds
    );
    println!(
        "  clashes {} -> {}, max overlap {:.3} -> {:.3} Å, E {:.1} -> {:.1}",
        rep.clashes_before,
        rep.clashes_after,
        rep.max_overlap_before,
        rep.max_overlap_after,
        rep.energy_before,
        rep.energy
    );
}
