//! Profiles each stage for an H-terminated graphene flake.
//! cargo run --release --example graphene_profile -- [rings_radius]
use molecule_optimizer_rs::calc::{self, OptimizeOptions};
use molecule_optimizer_rs::ff::mmff::MmffBuilder;
use molecule_optimizer_rs::ff::uff::UffBuilder;
use molecule_optimizer_rs::io;
use std::time::Instant;

fn flake(r: i32) -> String {
    // honeycomb lattice points within radius
    let a = 1.42f64;
    let mut c: Vec<[f64; 3]> = Vec::new();
    let (a1, a2) = (
        [1.5 * a, 3f64.sqrt() / 2.0 * a],
        [1.5 * a, -(3f64.sqrt()) / 2.0 * a],
    );
    let rad = (r as f64 + 0.5) * 3f64.sqrt() * a;
    for i in -3 * r..=3 * r {
        for j in -3 * r..=3 * r {
            let o = [
                i as f64 * a1[0] + j as f64 * a2[0],
                i as f64 * a1[1] + j as f64 * a2[1],
            ];
            for p in [[o[0], o[1]], [o[0] + a, o[1]]] {
                if (p[0] * p[0] + p[1] * p[1]).sqrt() <= rad {
                    c.push([p[0], p[1], 0.0]);
                }
            }
        }
    }
    // remove atoms with <2 C neighbours repeatedly
    loop {
        let nb: Vec<usize> = c
            .iter()
            .map(|p| {
                c.iter()
                    .filter(|q| {
                        let d = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt();
                        d > 0.1 && d < 1.6
                    })
                    .count()
            })
            .collect();
        let keep: Vec<[f64; 3]> = c
            .iter()
            .zip(&nb)
            .filter(|(_, n)| **n >= 2)
            .map(|(p, _)| *p)
            .collect();
        if keep.len() == c.len() {
            break;
        }
        c = keep;
    }
    let mut h = Vec::new();
    for p in &c {
        let ns: Vec<&[f64; 3]> = c
            .iter()
            .filter(|q| {
                let d = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt();
                d > 0.1 && d < 1.6
            })
            .collect();
        if ns.len() == 2 {
            let (mut dx, mut dy) = (
                2.0 * p[0] - ns[0][0] - ns[1][0],
                2.0 * p[1] - ns[0][1] - ns[1][1],
            );
            let l = (dx * dx + dy * dy).sqrt();
            dx /= l;
            dy /= l;
            h.push([p[0] + 1.09 * dx, p[1] + 1.09 * dy, 0.0]);
        }
    }
    let mut s = format!("{}\ngraphene\n", c.len() + h.len());
    for p in &c {
        s += &format!("C {} {} {}\n", p[0], p[1], p[2]);
    }
    for p in &h {
        s += &format!("H {} {} {}\n", p[0], p[1], p[2]);
    }
    s
}

fn main() {
    let r: i32 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let stage = std::env::args().nth(2).unwrap_or_else(|| "all".into());
    let xyz = flake(r);
    if stage == "dump" {
        print!("{xyz}");
        return;
    }
    let t = Instant::now();
    let mol = io::read_str(&xyz, io::Format::Xyz).unwrap().remove(0);
    println!(
        "atoms={} bonds={}  read_xyz {:?}",
        mol.num_atoms(),
        mol.num_bonds(),
        t.elapsed()
    );
    for (name, b) in [("uff", true), ("mmff", false)] {
        if stage != "all" && stage != name {
            continue;
        }
        let t = Instant::now();
        let e = if b {
            calc::energy::energy(&mol, &UffBuilder::default())
        } else {
            calc::energy::energy(&mol, &MmffBuilder::default())
        };
        println!(
            "{name} energy {:?} -> {:?}",
            t.elapsed(),
            e.map(|e| e.total)
        );
        let t = Instant::now();
        let o = OptimizeOptions::default();
        let res = if b {
            calc::optimize::optimize(&mol, &UffBuilder::default(), &o)
        } else {
            calc::optimize::optimize(&mol, &MmffBuilder::default(), &o)
        };
        println!(
            "{name} optimize {:?} -> {:?}",
            t.elapsed(),
            res.map(|r| (r.status, r.iterations, r.energy))
        );
    }
    if stage == "alg" {
        use molecule_optimizer_rs::optim::Algorithm;
        for alg in [
            Algorithm::Bfgs,
            Algorithm::Lbfgs(5),
            Algorithm::Lbfgs(10),
            Algorithm::Lbfgs(20),
        ] {
            let mut o = OptimizeOptions::default();
            o.minimize.algorithm = alg;
            o.minimize.max_iters = 2000;
            let t = Instant::now();
            let r = calc::optimize::optimize(&mol, &MmffBuilder::default(), &o).unwrap();
            println!(
                "{alg:?}: {:?} it={} E={:.4} {:?}",
                t.elapsed(),
                r.iterations,
                r.energy,
                r.status
            );
        }
    }
    if stage == "fast" {
        use molecule_optimizer_rs::fast::{FastBuilder, FastOptions};
        let mut o = OptimizeOptions::default();
        o.minimize.max_iters = 2000;
        for (name, fo) in [
            ("exact", FastOptions::exact()),
            ("approx", FastOptions::approximate()),
        ] {
            let b = FastBuilder::new(MmffBuilder::default(), fo);
            let t = Instant::now();
            let r = calc::optimize::optimize(&mol, &b, &o).unwrap();
            println!(
                "fast {name}: {:?} it={} E={:.4} {:?}",
                t.elapsed(),
                r.iterations,
                r.energy,
                r.status
            );
        }
    }
    if stage == "asm" || stage == "asmdirect" {
        use molecule_optimizer_rs::calc::assembly::*;
        let guest = io::read_file("tests/data/assembly/acetic_acid.sdf")
            .unwrap()
            .remove(0);
        let input = AssemblyInput::Molecules(vec![(mol.clone(), 1), (guest, 1)]);
        let n: usize = std::env::args()
            .nth(3)
            .and_then(|s| s.parse().ok())
            .unwrap_or(4);
        let mut opts = AssemblySearchOptions {
            num_trials: n,
            ..Default::default()
        };
        if stage == "asmdirect" {
            opts.mode = AssemblyMode::Direct;
        }
        let t = Instant::now();
        let r = assembly_search(&input, &MmffBuilder::default(), &opts).unwrap();
        println!(
            "assembly {:?} structures={}",
            t.elapsed(),
            r.structures.len()
        );
    }
    for l in std::fs::read_to_string("/proc/self/status")
        .unwrap()
        .lines()
    {
        if l.starts_with("VmHWM") {
            println!("{l}");
        }
    }
}
