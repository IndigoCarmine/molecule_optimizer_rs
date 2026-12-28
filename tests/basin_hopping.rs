//! Basin hopping on the CPU and (feature `gpu`, if there is one) on the GPU.

use molecule_optimizer_rs::calc::assembly::combine_molecules;
use molecule_optimizer_rs::calc::{
    BasinHoppingOptions, BasinHoppingResult, HoppingStart, MoveSet, basin_hopping,
};
use molecule_optimizer_rs::core::geometry::{cross, dihedral, dist, dot, sub};
use molecule_optimizer_rs::core::{Atom, BondOrder, Molecule};
use molecule_optimizer_rs::fast::{FastBuilder, FastOptions};
use molecule_optimizer_rs::ff::mmff::MmffBuilder;
use molecule_optimizer_rs::ff::uff::UffBuilder;
use molecule_optimizer_rs::ff::{Constraint, ForceField};
use molecule_optimizer_rs::io;
use molecule_optimizer_rs::optim::MinimizeStatus;
use molecule_optimizer_rs::perception::legacy_stereo::cip_ranks;
use molecule_optimizer_rs::perception::stereo::assign_double_bond_stereo_from_3d;
use molecule_optimizer_rs::tasks::Engine;
use std::sync::Arc;

fn mmff() -> FastBuilder<MmffBuilder> {
    let b = MmffBuilder {
        ignore_interfrag_interactions: false,
        ..Default::default()
    };
    FastBuilder::new(b, FastOptions::exact())
}

/// CPU and, if possible, GPU result of a search with MMFF.
fn search(mol: &Molecule, opts: &BasinHoppingOptions) -> Vec<BasinHoppingResult> {
    #[allow(unused_mut)]
    let mut v = vec![basin_hopping(mol, &mmff(), opts).unwrap()];
    #[cfg(feature = "gpu")]
    {
        use molecule_optimizer_rs::fast::gpu::{GpuContext, GpuMinimizer};
        use std::sync::OnceLock;
        static GPU: OnceLock<Option<GpuMinimizer>> = OnceLock::new();
        let gpu = GPU.get_or_init(|| {
            let c = GpuContext::new_blocking();
            c.inspect_err(|e| eprintln!("no GPU, only the CPU is tested: {e}"))
                .ok()
                .map(|c| GpuMinimizer::new(&c))
        });
        if let Some(g) = gpu {
            let r = molecule_optimizer_rs::calc::basin_hopping_gpu(mol, &mmff(), opts, g);
            v.push(r.unwrap());
        }
    }
    v
}

fn bench_set(name: &str) -> Molecule {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/benches/data/set/initial.sdf");
    let all = io::read_sdf(&std::fs::read_to_string(path).unwrap()).unwrap();
    all.into_iter().find(|m| m.name == name).expect(name)
}

fn quick(num_chains: usize, num_hops: usize) -> BasinHoppingOptions {
    BasinHoppingOptions {
        num_chains,
        num_hops,
        ..Default::default()
    }
}

/// Minima are sorted, converged and have the energies they claim.
fn check(mol: &Molecule, r: &BasinHoppingResult) {
    let ff = mmff().build_fast(mol, &[]).unwrap();
    assert!(!r.minima.is_empty());
    assert!(r.minima.windows(2).all(|w| w[0].energy <= w[1].energy));
    for m in &r.minima {
        assert_eq!(m.status, MinimizeStatus::Converged);
        let x: Vec<f64> = m.coords.iter().flatten().copied().collect();
        assert!((ff.energy(&x) - m.energy).abs() < 1e-9);
    }
    assert!(r.accepted + r.rejected_structure + r.rejected_failed <= r.hops);
}

#[test]
fn butane_from_gauche_to_anti() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/data/butane.mol");
    let mut mol = io::read_file(path).unwrap().remove(0);
    let c: Vec<usize> = mol.heavy_atoms();
    // chain order: the ends have one heavy neighbor
    let heavy = |a: usize| {
        mol.neighbors(a)
            .filter(|x| c.contains(x))
            .collect::<Vec<_>>()
    };
    let a = *c.iter().find(|&&a| heavy(a).len() == 1).unwrap();
    let b = heavy(a)[0];
    let d = *heavy(b).iter().find(|&&x| x != a).unwrap();
    let e = *heavy(d).iter().find(|&&x| x != b).unwrap();
    let angle = |x: &[[f64; 3]]| dihedral(x[a], x[b], x[d], x[e]).to_degrees().abs();
    // turn the start to about 65 degrees
    let turn = (65.0
        - dihedral(mol.coords[a], mol.coords[b], mol.coords[d], mol.coords[e]).to_degrees())
    .to_radians();
    let (o, ax) = (mol.coords[b], sub(mol.coords[d], mol.coords[b]));
    for i in mol.fragment_side(d, b).unwrap() {
        mol.coords[i] =
            molecule_optimizer_rs::core::geometry::rotate_about_axis(mol.coords[i], o, ax, turn);
    }
    assert!((angle(&mol.coords) - 65.0).abs() < 1.0);
    for r in search(&mol, &quick(8, 10)) {
        check(&mol, &r);
        // anti, gauche and perhaps the mirror image
        assert!((2..=3).contains(&r.minima.len()));
        assert!(angle(&r.minima[0].coords) > 175.0);
        for m in &r.minima[1..] {
            assert!((angle(&m.coords) - 65.0).abs() < 5.0);
        }
    }
}

/// Cyclohexane from the boat: only the ring moves can lead to the chair.
#[test]
fn cyclohexane_from_boat_to_chair() {
    let mut mol = Molecule::new();
    let ring = [
        [1.45, 0.0, 0.6],
        [0.75, 1.25, 0.0],
        [-0.75, 1.25, 0.0],
        [-1.45, 0.0, 0.6],
        [-0.75, -1.25, 0.0],
        [0.75, -1.25, 0.0],
    ];
    for p in ring {
        let mut c = Atom::new(6);
        c.implicit_hs = 2;
        mol.add_atom(c, p);
    }
    for k in 0..6 {
        mol.add_bond(k, (k + 1) % 6, BondOrder::Single);
    }
    molecule_optimizer_rs::perception::sanitize(&mut mol).unwrap();
    molecule_optimizer_rs::perception::hydrogens::add_hydrogens(&mut mol);
    assert_eq!(mol.num_atoms(), 18);
    let torsions = |x: &[[f64; 3]]| -> Vec<f64> {
        (0..6)
            .map(|k| {
                let p = |i: usize| x[(k + i) % 6];
                dihedral(p(0), p(1), p(2), p(3)).to_degrees()
            })
            .collect()
    };
    for r in search(&mol, &quick(16, 20)) {
        check(&mol, &r);
        let t = torsions(&r.minima[0].coords);
        // alternating signs, all about 55 degrees
        assert!(
            (0..6).all(|k| t[k] * t[(k + 1) % 6] < 0.0 && (t[k].abs() - 55.0).abs() < 4.0),
            "{t:?}"
        );
        // the twist boat is about 6 kcal/mol higher
        let gap = r.minima.last().unwrap().energy - r.minima[0].energy;
        assert!((4.0..8.0).contains(&gap), "{gap}");
    }
}

fn water() -> Molecule {
    let mut m = Molecule::new();
    m.add_atom(Atom::new(8), [0.0, 0.0, 0.0]);
    m.add_atom(Atom::new(1), [0.96, 0.0, 0.0]);
    m.add_atom(Atom::new(1), [-0.24, 0.93, 0.0]);
    m.add_bond(0, 1, BondOrder::Single);
    m.add_bond(0, 2, BondOrder::Single);
    m
}

#[test]
fn water_clusters() {
    for (n, lowest) in [(2, -6.6088), (4, f64::NAN)] {
        let mol = combine_molecules(&[(water(), n)]);
        let opts = BasinHoppingOptions {
            start: HoppingStart::RandomPlacement,
            ..quick(100, 15)
        };
        let res = search(&mol, &opts);
        for r in &res {
            check(&mol, r);
            let best = &r.minima[0];
            assert!((best.energy - res[0].minima[0].energy).abs() < 1e-3);
            if n == 2 {
                assert!((best.energy - lowest).abs() < 1e-3, "{}", best.energy);
                let oh = (0..2).flat_map(|o| [1, 2].map(|h| (3 * o, 3 * (1 - o) + h)));
                let hb = oh.map(|(o, h)| dist(best.coords[o], best.coords[h]));
                assert!(hb.fold(9.0, f64::min) < 2.0, "a hydrogen bond");
            }
        }
    }
}

/// Handedness of every atom with four different neighbors.
fn centres(mol: &Molecule, ranks: &[u32], x: &[[f64; 3]]) -> Vec<(usize, bool)> {
    let mut v = Vec::new();
    for i in 0..mol.num_atoms() {
        let mut nb: Vec<usize> = mol.neighbors(i).collect();
        nb.sort_by_key(|&a| ranks[a]);
        if nb.len() == 4 && nb.windows(2).all(|w| ranks[w[0]] != ranks[w[1]]) {
            let p = |k: usize| sub(x[nb[k]], x[nb[3]]);
            v.push((i, dot(p(0), cross(p(1), p(2))) > 0.0));
        }
    }
    v
}

#[test]
fn configuration_is_kept() {
    let mut rejected = 0;
    let mut found = 0;
    for name in ["nicotine", "glucose", "stilbene_E", "atorvastatin"] {
        let mol = bench_set(name);
        let ranks = cip_ranks(&mol);
        let want = centres(&mol, &ranks, &mol.coords);
        let bonds = |x: &[[f64; 3]]| {
            let mut m = mol.clone();
            m.coords = x.to_vec();
            assign_double_bond_stereo_from_3d(&mut m);
            m.bonds().iter().map(|b| b.stereo).collect::<Vec<_>>()
        };
        found += want.len();
        let opts = BasinHoppingOptions {
            moves: MoveSet {
                ring_displacement: 2.5,
                ..Default::default()
            },
            ..quick(32, if name == "atorvastatin" { 3 } else { 10 })
        };
        for r in search(&mol, &opts) {
            check(&mol, &r);
            rejected += r.rejected_structure;
            for m in &r.minima {
                assert_eq!(centres(&mol, &ranks, &m.coords), want, "{name}");
                if name == "stilbene_E" {
                    assert_eq!(bonds(&m.coords), bonds(&mol.coords));
                }
            }
        }
    }
    assert!(found >= 4);
    // otherwise this tests nothing
    assert!(rejected > 0);
}

#[test]
fn cpu_result_does_not_depend_on_threads() {
    let mol = bench_set("ibuprofen");
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.unwrap()
            .install(|| basin_hopping(&mol, &mmff(), &quick(12, 5)).unwrap())
    };
    let (a, b) = (run(1), run(7));
    assert_eq!(a.minima, b.minima);
    assert_eq!(a.chain_best, b.chain_best);
    assert_eq!(a.hops, 60);
}

#[test]
fn bad_input() {
    let mol = bench_set("ibuprofen");
    let run = |m: &Molecule, o| basin_hopping(m, &UffBuilder::default(), &o);
    // nothing to move
    assert!(run(&bench_set("benzene"), quick(4, 4)).is_err());
    assert!(run(&mol, quick(0, 4)).is_err());
    let cold = BasinHoppingOptions {
        temperature: 0.0,
        ..quick(4, 4)
    };
    assert!(run(&mol, cold).is_err());
    // no hops: the minimized start
    let r = run(&mol, quick(2, 0)).unwrap();
    assert_eq!((r.minima.len(), r.hops), (1, 0));
}

/// A fixed ring and a restrained torsion: CPU and GPU find the same.
#[test]
fn constrained_conformers() {
    let mut mol = bench_set("ibuprofen");
    let shifted: Vec<f64> = mol.flat_coords().iter().map(|x| x + 40.1).collect();
    mol.set_flat_coords(&shifted);
    let ring = mol.rings().atom_rings[0].clone();
    let bond = (mol.bonds().iter())
        .find(|b| ring.contains(&b.begin) != ring.contains(&b.end))
        .map(|b| (b.begin, b.end))
        .unwrap();
    let (j, k) = if ring.contains(&bond.0) {
        bond
    } else {
        (bond.1, bond.0)
    };
    let i = ring
        .iter()
        .copied()
        .find(|&a| mol.neighbors(j).any(|b| b == a))
        .unwrap();
    let l = mol
        .neighbors(k)
        .find(|&a| a != j && mol.atom(a).atomic_num == 6)
        .unwrap();
    let mut constraints: Vec<_> = ring.iter().map(|&i| Constraint::Fixed { i }).collect();
    constraints.push(Constraint::dihedral(i, j, k, l, 20.0, 1.0));
    let opts = BasinHoppingOptions {
        constraints,
        ..quick(40, 15)
    };
    let all = search(&mol, &opts);
    for r in &all {
        assert!(!r.minima.is_empty() && r.accepted > 0);
        for m in &r.minima {
            assert!(ring.iter().all(|&a| m.coords[a] == mol.coords[a]));
            let x = &m.coords;
            let phi = dihedral(x[i], x[j], x[k], x[l]).to_degrees();
            assert!((phi - 20.0).abs() < 1.0, "{phi}");
        }
        let (a, b) = (r.minima[0].energy, all[0].minima[0].energy);
        assert!((a - b).abs() < 0.02, "{a} {b}");
    }
}

/// A molecule searches its place at another one that is fixed, or tied by a
/// position constraint, wherever that is.
#[test]
fn docks_to_a_fixed_molecule() {
    let (a, b) = (bench_set("ibuprofen"), water());
    let n = a.num_atoms();
    let mut mol = combine_molecules(&[(b, 1), (a, 1)]);
    let x: Vec<f64> = mol.flat_coords().iter().map(|x| x + 25.0).collect();
    mol.set_flat_coords(&x);
    let host = 3..3 + n;
    let fixed = host.clone().map(|i| Constraint::Fixed { i }).collect();
    let place = |i| Constraint::Position {
        i,
        pos: None,
        max_displ: 0.0,
        k: 50.0,
    };
    let heavy = |i: &usize| mol.atom(*i).atomic_num > 1;
    let tied = host.clone().filter(heavy).map(place).collect();
    for (rigid, constraints) in [(true, fixed), (false, tied)] {
        let opts = BasinHoppingOptions {
            start: HoppingStart::RandomPlacement,
            constraints,
            ..quick(40, 15)
        };
        let all = search(&mol, &opts);
        for r in &all {
            assert!(!r.minima.is_empty() && r.accepted > 0);
            for m in &r.minima {
                for i in host.clone().filter(heavy) {
                    let d = dist(m.coords[i], mol.coords[i]);
                    assert!(if rigid { d == 0.0 } else { d < 0.5 }, "{d}");
                }
            }
            let (a, b) = (r.minima[0].energy, all[0].minima[0].energy);
            assert!((a - b).abs() < 0.05, "{a} {b}");
        }
    }
    // nothing left to move
    let opts = BasinHoppingOptions {
        constraints: (0..3 + n).map(|i| Constraint::Fixed { i }).collect(),
        ..quick(2, 2)
    };
    assert!(basin_hopping(&mol, &mmff(), &opts).is_err());
    let opts = BasinHoppingOptions {
        constraints: vec![Constraint::Fixed { i: 3 + n }],
        ..quick(2, 2)
    };
    assert!(basin_hopping(&mol, &mmff(), &opts).is_err());
}

#[test]
fn job_reports_and_cancels() {
    let mol = Arc::new(bench_set("ibuprofen"));
    let engine = Engine::global();
    let job = engine.basin_hopping(mol.clone(), Arc::new(mmff()), quick(10, 5));
    let r = job.wait_blocking().unwrap();
    assert_eq!(r.hops, 50);
    assert!(!r.cancelled);
    let job = engine.basin_hopping(mol, Arc::new(mmff()), quick(1000, 100_000));
    while job.snapshot().data.hops == 0 {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    job.cancel();
    let r = job.wait_blocking().unwrap();
    assert!(r.cancelled && r.hops > 0 && !r.minima.is_empty());
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_job_cancels_and_rejects_unknown_terms() {
    use molecule_optimizer_rs::calc::basin_hopping_gpu;
    use molecule_optimizer_rs::fast::gpu::{GpuContext, GpuMinimizer};
    use molecule_optimizer_rs::ff::gaff::GaffBuilder;
    let Ok(ctx) = GpuContext::new_blocking() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let gpu = Arc::new(GpuMinimizer::new(&ctx));
    let mol = Arc::new(bench_set("ibuprofen"));
    let job = Engine::global().basin_hopping_gpu(
        mol.clone(),
        Arc::new(mmff()),
        quick(200, 1_000_000),
        gpu.clone(),
    );
    while job.snapshot().data.hops == 0 {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    job.cancel();
    let r = job.wait_blocking().unwrap();
    assert!(r.cancelled && r.hops > 0 && !r.minima.is_empty());
    // the other force fields, and the start alone
    let o = quick(20, 5);
    let uff = FastBuilder::new(UffBuilder::default(), FastOptions::exact());
    let gaff = FastBuilder::new(GaffBuilder::default(), FastOptions::exact());
    let u = basin_hopping_gpu(&mol, &uff, &o, &gpu).unwrap();
    let g = basin_hopping_gpu(&mol, &gaff, &o, &gpu).unwrap();
    for (r, c) in [
        (u, basin_hopping(&mol, &uff, &o).unwrap()),
        (g, basin_hopping(&mol, &gaff, &o).unwrap()),
    ] {
        assert!((r.minima[0].energy - c.minima[0].energy).abs() < 1.0);
    }
    let r = basin_hopping_gpu(&mol, &uff, &quick(2, 0), &gpu).unwrap();
    assert_eq!(r.minima.len(), 1);
    // approximate mode
    let approx = FastBuilder::new(MmffBuilder::default(), FastOptions::approximate());
    assert!(basin_hopping_gpu(&mol, &approx, &o, &gpu).is_err());
}
