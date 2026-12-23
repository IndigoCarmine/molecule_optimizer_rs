//! Energies / minimizations with MACE for comparison with mace-torch
//! (driver: `tools/mace_fuzz`, the MACE counterpart of `rdkit_compare`).
//! `cargo run --release --features mace-download --example mace_compare -- model.molopt.pt jobs.sdf > results.tsv`
//!
//! Every SD record is one job, described by its properties:
//! `JOB_ID`, `FF` (`MACE`), `MODE` (`single` = energy only, `minimize` =
//! energy, then BFGS minimization from the record's coordinates),
//! `MAX_ITERS` and `FORCE_TOL`. Output (one TSV line per record, in input
//! order): `job_id ff mode status e_initial e_final converged iterations
//! message`, energies in kcal/mol (interaction energy, total minus the
//! model's isolated-atom energies). `status` is `ok`, `parse_error`,
//! `build_error` or `panic`.
//!
//! With a third argument `opt.sdf`, the minimized structure of every
//! `minimize` job is written there (in input order), its full-precision
//! coordinates in the `OPT_COORDS` field (x y z per atom, whitespace
//! separated), so the driver can check them with mace-torch.
use molecule_optimizer_rs::Molecule;
use molecule_optimizer_rs::ff::ForceFieldBuilder;
use molecule_optimizer_rs::io::molfile::{read_sdf_lenient, write_sdf_record};
use molecule_optimizer_rs::ml::mace::{MaceBuilder, MaceModel, MaceOptions};
use molecule_optimizer_rs::optim::{
    Algorithm, MinimizeOptions, MinimizeStatus, NoObserver, minimize,
};
use rayon::prelude::*;
use std::panic::{AssertUnwindSafe, catch_unwind};

fn prop<'a>(m: &'a Molecule, k: &str) -> &'a str {
    m.props.get(k).map(|s| s.trim()).unwrap_or("")
}

fn one_line(s: &str) -> String {
    s.replace(['\t', '\n', '\r'], " ")
}

/// TSV line and, for minimizations, the SD record of the minimized structure.
fn run(m: &Molecule, builder: &MaceBuilder) -> (String, Option<String>) {
    let (id, ff_kind, mode) = (prop(m, "JOB_ID"), prop(m, "FF"), prop(m, "MODE"));
    let head = format!("{id}\t{ff_kind}\t{mode}");
    if ff_kind != "MACE" {
        return (
            format!("{head}\tbuild_error\t\t\t\t\tunknown FF {ff_kind:?}"),
            None,
        );
    }
    let ff = match builder.build_dyn(m, &[]) {
        Ok(ff) => ff,
        Err(e) => {
            return (
                format!("{head}\tbuild_error\t\t\t\t\t{}", one_line(&e.to_string())),
                None,
            );
        }
    };
    let mut pos = m.flat_coords();
    let e0 = ff.energy(&pos);
    if mode != "minimize" {
        return (format!("{head}\tok\t{e0:.17e}\t{e0:.17e}\t\t0\t"), None);
    }
    let opts = MinimizeOptions {
        max_iters: prop(m, "MAX_ITERS").parse().unwrap_or(10000),
        force_tol: prop(m, "FORCE_TOL").parse().unwrap_or(1e-4),
        algorithm: Algorithm::Bfgs,
        ..Default::default()
    };
    let r = minimize(ff.as_ref(), &mut pos, &opts, &mut NoObserver);
    let e_min = ff.energy(&pos);
    let conv = r.status == MinimizeStatus::Converged;
    let mut opt = m.clone();
    opt.set_flat_coords(&pos);
    let coords = pos
        .iter()
        .map(|x| format!("{x:.17e}"))
        .collect::<Vec<_>>()
        .join(" ");
    let rec = write_sdf_record(&opt, None, &[("OPT_COORDS", coords)]);
    (
        format!(
            "{head}\tok\t{e0:.17e}\t{e_min:.17e}\t{}\t{}\t",
            conv as u8, r.iterations
        ),
        Some(rec),
    )
}

fn main() {
    let mut args = std::env::args().skip(1);
    let usage = "usage: mace_compare <model.molopt.pt> <jobs.sdf>";
    let model_path = args.next().expect(usage);
    let path = args.next().expect(usage);
    let opt_out = args.next();
    // one libtorch thread per job; parallelism comes from rayon
    let model = MaceModel::load_torchscript(
        &model_path,
        &MaceOptions {
            torch_threads: Some(1),
            ..Default::default()
        },
    )
    .expect("load model");
    let builder = MaceBuilder::new(model);
    let text = std::fs::read_to_string(&path).expect("read input");
    std::panic::set_hook(Box::new(|_| {}));
    let records = read_sdf_lenient(&text);
    let lines: Vec<(String, Option<String>)> = records
        .par_iter()
        .enumerate()
        .map(|(i, rec)| match rec {
            Err(e) => (
                format!(
                    "#{i}\t\t\tparse_error\t\t\t\t\t{}",
                    one_line(&e.to_string())
                ),
                None,
            ),
            Ok(m) => catch_unwind(AssertUnwindSafe(|| run(m, &builder))).unwrap_or_else(|p| {
                let msg = p
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default();
                let line = format!(
                    "{}\t{}\t{}\tpanic\t\t\t\t\t{}",
                    prop(m, "JOB_ID"),
                    prop(m, "FF"),
                    prop(m, "MODE"),
                    one_line(&msg)
                );
                (line, None)
            }),
        })
        .collect();
    let mut sdf = String::new();
    for (l, rec) in lines {
        println!("{l}");
        sdf.extend(rec);
    }
    if let Some(p) = opt_out {
        std::fs::write(p, sdf).expect("write minimized structures");
    }
}
