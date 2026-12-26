//! AM1 single points / optimizations for the comparison with OpenMOPAC
//! (driver: `tools/mopac_fuzz`).
//! `cargo run --release --example mopac_compare -- jobs.sdf > results.jsonl`
//!
//! Every SD record is one job, described by its properties: `JOB_ID`, `MODE`
//! (`single`, or `minimize` = single point, then the EF minimization from the
//! record's coordinates), `MAX_ITERS`, `FORCE_TOL` (gradient norm,
//! kcal/mol/Å), `PEPTIDE` (`1` = MOPAC's peptide correction) and
//! `LEAVE_SADDLES` (`1` = `MinimizeOptions::leave_saddles`). The total
//! charge is the sum of the formal charges. Output: one JSON object per
//! record, in input order; `status` is `ok`, `parse_error`, `error` (with
//! `message`) or `panic`.
use molecule_optimizer_rs::Molecule;
use molecule_optimizer_rs::error::Result;
use molecule_optimizer_rs::ff::ForceFieldBuilder;
use molecule_optimizer_rs::io::molfile::read_sdf_lenient;
use molecule_optimizer_rs::mopac::{Am1Builder, Am1Result, single_point};
use molecule_optimizer_rs::optim::{MinimizeOptions, MinimizeStatus, NoObserver, minimize};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

fn prop<'a>(m: &'a Molecule, k: &str) -> &'a str {
    m.props.get(k).map(|s| s.trim()).unwrap_or("")
}

fn properties(r: &Am1Result) -> Value {
    json!({
        "heat": r.heat_of_formation,
        "charges": r.charges,
        "gradient": r.gradient,
        "dipole": r.dipole,
        "homo": r.num_occupied.checked_sub(1).map(|i| r.orbital_energies[i]),
        "lumo": r.orbital_energies.get(r.num_occupied),
    })
}

fn run(m: &Molecule) -> Result<Value> {
    let am1 = Am1Builder {
        peptide_correction: prop(m, "PEPTIDE") == "1",
        ..Default::default()
    };
    let start = Instant::now();
    let mut out = json!({
        "status": "ok",
        "initial": properties(&single_point(m, &am1)?),
        "seconds_single": start.elapsed().as_secs_f64(),
    });
    if prop(m, "MODE") == "minimize" {
        let defaults = MinimizeOptions::mopac();
        let opts = MinimizeOptions {
            max_iters: prop(m, "MAX_ITERS").parse().unwrap_or(defaults.max_iters),
            force_tol: prop(m, "FORCE_TOL").parse().unwrap_or(defaults.force_tol),
            leave_saddles: prop(m, "LEAVE_SADDLES") == "1",
            ..defaults
        };
        let start = Instant::now();
        let ff = am1.build_dyn(m, &[])?;
        let mut pos = m.flat_coords();
        let r = minimize(ff.as_ref(), &mut pos, &opts, &mut NoObserver);
        out["seconds_opt"] = json!(start.elapsed().as_secs_f64());
        out["heat_min"] = json!(ff.energy(&pos));
        out["converged"] = json!(r.status == MinimizeStatus::Converged);
        out["iterations"] = json!(r.iterations);
        out["coords"] = json!(pos.as_chunks::<3>().0);
        let mut opt = m.clone();
        opt.set_flat_coords(&pos);
        out["final"] = properties(&single_point(&opt, &am1)?);
    }
    Ok(out)
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: mopac_compare <jobs.sdf>");
    let text = std::fs::read_to_string(&path).expect("read input");
    // silence the default panic message; panics are reported in the output
    std::panic::set_hook(Box::new(|_| {}));
    let lines: Vec<Value> = read_sdf_lenient(&text)
        .par_iter()
        .enumerate()
        .map(|(i, rec)| {
            let m = match rec {
                Ok(m) => m,
                Err(e) => {
                    return json!({"id": format!("#{i}"), "status": "parse_error", "message": e.to_string()});
                }
            };
            let mut v = match catch_unwind(AssertUnwindSafe(|| run(m))) {
                Ok(Ok(v)) => v,
                Ok(Err(e)) => json!({"status": "error", "message": e.to_string()}),
                Err(p) => {
                    let msg = p
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_default();
                    json!({"status": "panic", "message": msg})
                }
            };
            v["id"] = json!(prop(m, "JOB_ID"));
            v
        })
        .collect();
    for l in lines {
        println!("{l}");
    }
}
