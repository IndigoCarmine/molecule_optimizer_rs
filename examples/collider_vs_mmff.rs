//! Collider model vs MMFF94 on a randomly packed (overlapping) periodic
//! box of drug-like molecules: speed, and how far the collider result is
//! from an MMFF94 minimum.
//!
//! `cargo run --release --example collider_vs_mmff -- [target_atoms] [atoms_per_A3]`

use molecule_optimizer_rs::calc::assembly::combine_molecules;
use molecule_optimizer_rs::collider::{
    ColliderForceField, ColliderOptions, RelaxOptions, relax_with,
};
use molecule_optimizer_rs::core::geometry::{angle, dist};
use molecule_optimizer_rs::core::{Molecule, UnitCell};
use molecule_optimizer_rs::fast::{FastBuilder, FastOptions};
use molecule_optimizer_rs::ff::mmff::MmffBuilder;
use molecule_optimizer_rs::ff::{ForceField, ForceFieldBuilder};
use molecule_optimizer_rs::io::molfile::read_sdf_lenient;
use molecule_optimizer_rs::optim::{Algorithm, MinimizeOptions, NoObserver, minimize};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::time::Instant;

type V3 = [f64; 3];

fn random_rotation(rng: &mut ChaCha8Rng) -> [[f64; 3]; 3] {
    let q = loop {
        let q = [0; 4].map(|_| rng.gen_range(-1.0f64..1.0));
        let l2: f64 = q.iter().map(|v| v * v).sum();
        if l2 > 1e-3 && l2 <= 1.0 {
            break q.map(|v| v / l2.sqrt());
        }
    };
    let [w, x, y, z] = q;
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

fn to_v3(p: &[f64]) -> Vec<V3> {
    p.as_chunks::<3>().0.to_vec()
}

fn rmsd(a: &[V3], b: &[V3], atoms: &[usize]) -> f64 {
    let s: f64 = atoms.iter().map(|&i| dist(a[i], b[i]).powi(2)).sum();
    (s / atoms.len() as f64).sqrt()
}

/// RMS / max deviation of bond lengths (Å) and bond angles (degrees).
fn geometry_dev(m: &Molecule, a: &[V3], b: &[V3]) -> (f64, f64, f64, f64) {
    let (mut sb, mut mb, mut nb) = (0.0f64, 0.0f64, 0usize);
    for bd in m.bonds() {
        let d = dist(a[bd.begin], a[bd.end]) - dist(b[bd.begin], b[bd.end]);
        sb += d * d;
        mb = mb.max(d.abs());
        nb += 1;
    }
    let (mut sa, mut ma, mut na) = (0.0f64, 0.0f64, 0usize);
    for c in 0..m.num_atoms() {
        let nbs: Vec<usize> = m.neighbors(c).collect();
        for x in 0..nbs.len() {
            for y in x + 1..nbs.len() {
                let (i, k) = (nbs[x], nbs[y]);
                let d = (angle(a[i], a[c], a[k]) - angle(b[i], b[c], b[k])).to_degrees();
                sa += d * d;
                ma = ma.max(d.abs());
                na += 1;
            }
        }
    }
    ((sb / nb as f64).sqrt(), mb, (sa / na as f64).sqrt(), ma)
}

fn time_eg(ff: &dyn ForceField, pos: &[f64]) -> std::time::Duration {
    let mut g = vec![0.0; pos.len()];
    ff.energy_grad(pos, &mut g);
    let t = Instant::now();
    for _ in 0..10 {
        ff.energy_grad(pos, &mut g);
    }
    t.elapsed() / 10
}

fn main() {
    let mut args = std::env::args().skip(1);
    let target: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(10_000);
    let density: f64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(0.08);

    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/mmff/MMFF94_dative.sdf"
    ))
    .unwrap();
    let mmff = MmffBuilder {
        ignore_interfrag_interactions: false,
        ..MmffBuilder::default()
    };
    let pool: Vec<Molecule> = read_sdf_lenient(&text)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|m| m.num_atoms() >= 15 && !m.has_hidden_hydrogens())
        .filter(|m| mmff.build(m, &[]).is_ok())
        .take(50)
        .collect();

    // random placement at the given density
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let mut parts = Vec::new();
    let mut natoms = 0;
    while natoms < target {
        let m = &pool[parts.len() % pool.len()];
        natoms += m.num_atoms();
        parts.push(m.clone());
    }
    let side = (natoms as f64 / density).cbrt();
    let mut owner = Vec::new();
    let list: Vec<(Molecule, usize)> = parts
        .into_iter()
        .enumerate()
        .map(|(k, mut m)| {
            let n = m.num_atoms() as f64;
            let c = [0, 1, 2].map(|d| m.coords.iter().map(|p| p[d]).sum::<f64>() / n);
            let r = random_rotation(&mut rng);
            let t = [0; 3].map(|_| rng.gen_range(0.0..side));
            for p in &mut m.coords {
                let v = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
                *p = [0, 1, 2].map(|i| t[i] + r[i][0] * v[0] + r[i][1] * v[1] + r[i][2] * v[2]);
            }
            owner.extend(std::iter::repeat_n(k, m.num_atoms()));
            (m, 1)
        })
        .collect();
    let mut sys = combine_molecules(&list);
    sys.cell = Some(UnitCell::cubic(side).unwrap());
    let heavy = sys.heavy_atoms();
    println!(
        "{} molecules ({} kinds), {} atoms, box {:.1} Å, {:.3} atoms/Å³",
        list.len(),
        pool.len(),
        sys.num_atoms(),
        side,
        density
    );
    let start = sys.flat_coords();

    // --- setup ----------------------------------------------------------
    let t = Instant::now();
    let col = ColliderForceField::new(&sys, &ColliderOptions::default()).unwrap();
    let t_col_setup = t.elapsed();
    let t = Instant::now();
    let mm = FastBuilder::new(mmff.clone(), FastOptions::approximate())
        .build_fast(&sys, &[])
        .unwrap();
    let t_mm_setup = t.elapsed();
    println!(
        "setup:          collider {t_col_setup:>10.2?}   MMFF94 (10 Å, RF) {t_mm_setup:>10.2?}"
    );
    println!(
        "energy+gradient: collider {:>10.2?}   MMFF94            {:>10.2?}",
        time_eg(&col, &start),
        time_eg(&mm, &start)
    );

    let lbfgs = MinimizeOptions {
        max_iters: 20_000,
        algorithm: Algorithm::Lbfgs(10),
        ..MinimizeOptions::default()
    };
    let nmol = list.len() as f64;

    // --- (a) collider only ------------------------------------------------
    let mut p_c = start.clone();
    let rep = relax_with(&col, &mut p_c, &RelaxOptions::default());
    println!(
        "\n(a) collider relax: {:.2?}, {} steps, clashes {} -> {}, max overlap {:.2} -> {:.3} Å",
        rep.relax_time,
        rep.iterations,
        rep.clashes_before,
        rep.clashes_after,
        rep.max_overlap_before,
        rep.max_overlap_after
    );

    // --- (b) MMFF only ----------------------------------------------------
    let mut p_m = start.clone();
    let t = Instant::now();
    let r_m = minimize(&mm, &mut p_m, &lbfgs, &mut NoObserver);
    let t_m = t.elapsed();
    println!(
        "(b) MMFF94 L-BFGS from the packed start: {t_m:.2?}, {} iterations, {:?}",
        r_m.iterations, r_m.status
    );

    // --- (c) collider, then MMFF -----------------------------------------
    let mut p_cm = p_c.clone();
    let t = Instant::now();
    let r_cm = minimize(&mm, &mut p_cm, &lbfgs, &mut NoObserver);
    let t_cm = t.elapsed();
    println!(
        "(c) MMFF94 L-BFGS from the collider result: {t_cm:.2?}, {} iterations, {:?}  (total with (a) {:.2?})",
        r_cm.iterations,
        r_cm.status,
        t_cm + rep.relax_time
    );

    // --- quality ----------------------------------------------------------
    println!("\nMMFF94 energy (kcal/mol per molecule):");
    for (name, p) in [
        ("packed start", &start),
        ("(a) collider", &p_c),
        ("(b) MMFF94", &p_m),
        ("(c) collider+MMFF94", &p_cm),
    ] {
        println!("  {name:<22} {:>14.2}", mm.energy(p) / nmol);
    }
    println!("\nMMFF94 energy terms at (a) and (c) (kcal/mol per molecule):");
    let ba = mm.energy_breakdown(&p_c);
    let bc = mm.energy_breakdown(&p_cm);
    for ((k, a), (_, c)) in ba.iter().zip(&bc) {
        println!("  {k:<16} {:>10.2} {:>10.2}", a / nmol, c / nmol);
    }

    let (a, c) = (to_v3(&p_c), to_v3(&p_cm));
    let all: Vec<usize> = (0..sys.num_atoms()).collect();
    let (rb, mb, ra, ma) = geometry_dev(&sys, &a, &c);
    println!("\nhow far the collider result (a) is from the nearby MMFF94 minimum (c):");
    println!(
        "  RMSD all atoms {:.3} Å, heavy atoms {:.3} Å",
        rmsd(&a, &c, &all),
        rmsd(&a, &c, &heavy)
    );
    println!("  bond lengths: RMS {rb:.4} Å, max {mb:.3} Å");
    println!("  bond angles:  RMS {ra:.2}°, max {ma:.1}°");
    let (rb, _, ra, _) = geometry_dev(&sys, &to_v3(&start), &c);
    println!("  (input geometry vs (c): bonds RMS {rb:.4} Å, angles RMS {ra:.2}°)");

    // closest intermolecular heavy-atom contacts
    let cell = sys.cell.unwrap();
    let contacts = |p: &[V3]| {
        let mut v: Vec<f64> = Vec::new();
        for &i in &heavy {
            let mut best = f64::INFINITY;
            for &j in &heavy {
                if owner[i] != owner[j] {
                    best = best.min(cell.distance(p[i], p[j]));
                }
            }
            v.push(best);
        }
        v.sort_by(|x, y| x.partial_cmp(y).unwrap());
        (v[0], v[v.len() / 100], v[v.len() / 2])
    };
    if heavy.len() <= 20_000 {
        println!(
            "\nnearest intermolecular heavy-atom distance (min / 1st percentile / median, Å):"
        );
        for (name, p) in [
            ("(a) collider", &a),
            ("(b) MMFF94", &to_v3(&p_m)),
            ("(c) collider+MMFF94", &c),
        ] {
            let (m0, m1, m50) = contacts(p);
            println!("  {name:<22} {m0:.2} / {m1:.2} / {m50:.2}");
        }
    }
    println!(
        "\ncollider clash check of the MMFF94 minima: (b) {:?}, (c) {:?}  (pairs, max overlap Å)",
        col.max_overlap(&p_m),
        col.max_overlap(&p_cm)
    );
}
