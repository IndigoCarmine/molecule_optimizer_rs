//! Energies / minimizations for RDKit comparison (driver: `tools/rdkit_fuzz`).
//! `cargo run --release --example rdkit_compare -- jobs.sdf > results.tsv`
//!
//! Every SD record is one job, described by its properties:
//! `JOB_ID`, `FF` (`MMFF` or `UFF`), `MODE` (`single` = energy only,
//! `minimize` = energy, then BFGS minimization from the record's
//! coordinates) and `MAX_ITERS`. Output (one TSV line per record, in input
//! order): `job_id ff mode status e_initial e_final converged iterations
//! message`. `status` is `ok`, `parse_error`, `build_error` or `panic`.
use molecule_optimizer_rs::Molecule;
use molecule_optimizer_rs::ff::ForceFieldBuilder;
use molecule_optimizer_rs::ff::mmff::MmffBuilder;
use molecule_optimizer_rs::ff::uff::UffBuilder;
use molecule_optimizer_rs::io::molfile::read_sdf_lenient;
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

fn run(m: &Molecule) -> String {
    let (id, ff_kind, mode) = (prop(m, "JOB_ID"), prop(m, "FF"), prop(m, "MODE"));
    let head = format!("{id}\t{ff_kind}\t{mode}");
    let builder: Box<dyn ForceFieldBuilder> = match ff_kind {
        "MMFF" => Box::new(MmffBuilder {
            ignore_interfrag_interactions: true, // RDKit's default
            ..Default::default()
        }),
        "UFF" => Box::new(UffBuilder {
            ignore_interfrag_interactions: true,
            ..Default::default()
        }),
        other => return format!("{head}\tbuild_error\t\t\t\t\tunknown FF {other:?}"),
    };
    let ff = match builder.build_dyn(m, &[]) {
        Ok(ff) => ff,
        Err(e) => return format!("{head}\tbuild_error\t\t\t\t\t{}", one_line(&e.to_string())),
    };
    let mut pos = m.flat_coords();
    let e0 = ff.energy(&pos);
    if mode != "minimize" {
        return format!("{head}\tok\t{e0:.17e}\t{e0:.17e}\t\t0\t");
    }
    let opts = MinimizeOptions {
        max_iters: prop(m, "MAX_ITERS").parse().unwrap_or(10000),
        algorithm: Algorithm::Bfgs,
        ..Default::default()
    };
    let r = minimize(ff.as_ref(), &mut pos, &opts, &mut NoObserver);
    // energy from the final positions, like RDKit's CalcEnergy(Positions())
    let e_min = ff.energy(&pos);
    let conv = r.status == MinimizeStatus::Converged;
    format!(
        "{head}\tok\t{e0:.17e}\t{e_min:.17e}\t{}\t{}\t",
        conv as u8, r.iterations
    )
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: rdkit_compare <jobs.sdf>");
    let text = std::fs::read_to_string(&path).expect("read input");
    // silence the default panic message; panics are reported in the TSV
    std::panic::set_hook(Box::new(|_| {}));
    let records = read_sdf_lenient(&text);
    let lines: Vec<String> = records
        .par_iter()
        .enumerate()
        .map(|(i, rec)| match rec {
            Err(e) => format!(
                "#{i}\t\t\tparse_error\t\t\t\t\t{}",
                one_line(&e.to_string())
            ),
            Ok(m) => catch_unwind(AssertUnwindSafe(|| run(m))).unwrap_or_else(|p| {
                let msg = p
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default();
                format!(
                    "{}\t{}\t{}\tpanic\t\t\t\t\t{}",
                    prop(m, "JOB_ID"),
                    prop(m, "FF"),
                    prop(m, "MODE"),
                    one_line(&msg)
                )
            }),
        })
        .collect();
    for l in lines {
        println!("{l}");
    }
}
