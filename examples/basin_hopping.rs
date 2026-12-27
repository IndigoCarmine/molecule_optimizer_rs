//! Basin hopping with MMFF94, on the CPU and (feature `gpu`) on the GPU.
//! `cargo run --release --features gpu --example basin_hopping -- examples/data/paracetamol.mol 500 50`
use molecule_optimizer_rs::calc::{
    BasinHoppingOptions, BasinHoppingResult, HoppingStart, basin_hopping,
};
use molecule_optimizer_rs::distgeom::EmbedParams;
use molecule_optimizer_rs::fast::{FastBuilder, FastOptions};
use molecule_optimizer_rs::ff::mmff::MmffBuilder;
use molecule_optimizer_rs::{Result, io};
use std::time::Instant;

fn report(label: &str, t: Instant, r: &BasinHoppingResult) {
    let s = t.elapsed().as_secs_f64();
    let best = r.global_minimum().map_or(f64::NAN, |m| m.energy);
    let near = |e: &&f64| **e < best + 0.05;
    println!(
        "{label}: {:.3} s, {:.0} hops/s, lowest {best:.4} kcal/mol, reached by {} of {} chains, \
         {} minima, accepted {:.0} %, rejected for structure {:.0} %, failed {:.1} %",
        s,
        r.hops as f64 / s,
        r.chain_best.iter().filter(near).count(),
        r.chain_best.len(),
        r.minima.len(),
        100.0 * r.accepted as f64 / r.hops as f64,
        100.0 * r.rejected_structure as f64 / r.hops as f64,
        100.0 * r.rejected_failed as f64 / r.hops as f64,
    );
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .unwrap_or_else(|| "examples/data/paracetamol.mol".into());
    let mut number = |d: usize| args.next().and_then(|s| s.parse().ok()).unwrap_or(d);
    let (num_chains, num_hops) = (number(500), number(50));
    let mol = io::read_file(&path)?.remove(0);
    let builder = FastBuilder::new(
        MmffBuilder {
            // complexes: molecules must see each other
            ignore_interfrag_interactions: false,
            ..Default::default()
        },
        FastOptions::exact(),
    );
    let opts = BasinHoppingOptions {
        num_chains,
        num_hops,
        start: HoppingStart::Etkdg {
            params: EmbedParams {
                random_seed: 7,
                ..EmbedParams::etkdg_v3()
            },
            num_conformers: 32,
        },
        ..Default::default()
    };
    let t = Instant::now();
    report("CPU", t, &basin_hopping(&mol, &builder, &opts)?);
    #[cfg(feature = "gpu")]
    {
        use molecule_optimizer_rs::calc::basin_hopping_gpu;
        use molecule_optimizer_rs::fast::gpu::{GpuContext, GpuMinimizer};
        let gpu = GpuMinimizer::new(&GpuContext::new_blocking()?);
        // compiles the shaders
        let first = BasinHoppingOptions {
            num_chains: 1,
            num_hops: 1,
            ..opts.clone()
        };
        basin_hopping_gpu(&mol, &builder, &first, &gpu)?;
        let t = Instant::now();
        report("GPU", t, &basin_hopping_gpu(&mol, &builder, &opts, &gpu)?);
    }
    Ok(())
}
