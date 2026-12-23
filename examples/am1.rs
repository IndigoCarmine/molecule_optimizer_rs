//! AM1 heat of formation and charges of every molecule in a file:
//! `cargo run --release --example am1 -- examples/data/paracetamol.mol [opt] [peptide]`
//! (`opt`: optimize with MOPAC's EF first, `peptide`: MOPAC's correction for
//! peptide bonds)

use molecule_optimizer_rs::calc::{self, OptimizeOptions};
use molecule_optimizer_rs::mopac::{Am1Builder, single_point};
use molecule_optimizer_rs::{io, optim::MinimizeOptions};

fn main() -> molecule_optimizer_rs::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).map_or("examples/data/paracetamol.mol", |s| s);
    let flag = |f: &str| args.iter().skip(2).any(|a| a == f);
    let am1 = Am1Builder {
        peptide_correction: flag("peptide"),
        ..Default::default()
    };
    for (k, mut mol) in io::read_file(path)?.into_iter().enumerate() {
        let start = std::time::Instant::now();
        if flag("opt") {
            let r = calc::optimize::optimize(
                &mol,
                &am1,
                &OptimizeOptions {
                    minimize: MinimizeOptions::mopac(),
                    ..Default::default()
                },
            )?;
            println!(
                "optimization: {:?} after {} iterations",
                r.status, r.iterations
            );
            mol.coords = r.coords;
        }
        match single_point(&mol, &am1) {
            Ok(r) => {
                let mu = r.dipole.iter().map(|x| x * x).sum::<f64>().sqrt();
                println!(
                    "{k}: heat of formation {:.4} kcal/mol, dipole {mu:.3} D, {} SCF iterations, {:.3} s",
                    r.heat_of_formation,
                    r.scf_iterations,
                    start.elapsed().as_secs_f64()
                );
                for (a, q) in mol.atoms().iter().zip(&r.charges) {
                    println!("  {:2} {q:9.5}", a.symbol());
                }
            }
            Err(e) => println!("{k}: {e}"),
        }
    }
    Ok(())
}
