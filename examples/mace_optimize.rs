//! Geometry optimization with the MACE potential (cargo feature `mace`).
//!
//! ```text
//! cargo run --features mace --example mace_optimize -- models/MACE-OFF23_small.molopt.pt [file.mol]
//! (or `--features mace-download` to let the build download libtorch)
//! ```
//!
//! The model file is written by `tools/mace/export_torchscript.py`; see
//! `docs/mace-notes.md` for setting up libtorch.

use molecule_optimizer_rs::calc::{self, OptimizeOptions};
use molecule_optimizer_rs::ml::mace::{EV_TO_KCAL_PER_MOL, MaceBuilder, MaceModel, MaceOptions};

fn main() -> molecule_optimizer_rs::Result<()> {
    let mut args = std::env::args().skip(1);
    let model_path = args
        .next()
        .unwrap_or_else(|| "models/MACE-OFF23_small.molopt.pt".into());
    let mol_paths: Vec<String> = match args.next() {
        Some(p) => vec![p],
        None => vec![
            "examples/data/butane.mol".into(),
            "examples/data/paracetamol.mol".into(),
        ],
    };
    let model = MaceModel::load_torchscript(&model_path, &MaceOptions::default())?;
    println!(
        "model: r_max = {} Å, elements {:?}",
        model.r_max(),
        model.atomic_numbers()
    );
    let builder = MaceBuilder::new(model);
    for path in mol_paths {
        let mol = molecule_optimizer_rs::io::read_file(&path)?.remove(0);
        let e0 = calc::energy::energy(&mol, &builder)?.total;
        let mut opts = OptimizeOptions::default();
        opts.minimize.max_iters = 2000;
        let t = std::time::Instant::now();
        let res = calc::optimize::optimize(&mol, &builder, &opts)?;
        println!(
            "{path}: {} atoms, E {:.4} -> {:.4} kcal/mol ({:.6} eV), {:?} after {} iterations, grad rms {:.2e}, {:.2?}",
            mol.num_atoms(),
            e0,
            res.energy,
            res.energy / EV_TO_KCAL_PER_MOL,
            res.status,
            res.iterations,
            res.grad_rms,
            t.elapsed()
        );
    }
    Ok(())
}
