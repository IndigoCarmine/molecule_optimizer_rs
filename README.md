# molecule_optimizer_rs

Pure-Rust molecular mechanics: single-point energies, geometry optimization, conformer search (ETKDG), coordinate scans and assembly search, run as async/parallel jobs that can be observed and cancelled while they run.

The force fields (UFF, MMFF94/MMFF94s), the BFGS minimizer and the distance-geometry embedder (ETKDG) are ports of the [RDKit](https://github.com/rdkit/rdkit) implementations and are tested against RDKit reference data.

## Features

- **Force fields**: UFF and MMFF94 / MMFF94s with analytic gradients, energy breakdown by term, distance / angle / dihedral / position constraints, and user-defined terms (`ff::custom`).
- **Fast exact path**: `FastBuilder` compiles a force field into SIMD-friendly tables (AVX selected at runtime), giving the same energies as the reference path at lower cost; an optional approximate nonbonded mode (cutoffs, reaction field / PME) is available for large systems, with an optional GPU backend (`gpu` feature, wgpu).
- **MACE** (optional `mace` feature): the MACE machine-learned potential evaluated with libtorch through `tch`, usable wherever a force field is accepted.
- **Minimization**: RDKit's BFGS (line search, gradient scaling and convergence criteria), L-BFGS for large systems.
- **Conformers**: ETKDG (v1/v2/v3) embedding, conformer search with pruning, relaxed coordinate scans.
- **Async jobs**: every calculation runs on a dedicated rayon pool through `tasks::Engine`; a `JobHandle` gives snapshots, progress, cancellation and a `Stream` of intermediate structures.
- **2D depiction**: `depict::compute_2d_coords`, a port of RDKit's `Compute2DCoords` (ring systems, E/Z double bonds, collision removal, canonical orientation, fixed-atom coordinate maps, random flip sampling).
- **I/O**: SDF / MOL, MOL2 and XYZ input (bond orders and charges are inferred for coordinate-only input), SDF / XYZ output, atom typing and charge assignment independent of the file format.

## RDKit parity

The test suite compares against data generated with RDKit (`tools/gen_*.py`): atom types, partial charges, energies and per-term energies, gradients, ETKDG embeddings, ring perception, SMARTS matching, minimized structures and 2D depictions. On the benchmark set (`benches/data/set`, 110 molecules), energies at the initial and at RDKit-optimized structures match RDKit to better than 1e-9 relative, and minimizations from the same start agree within 3e-7 kcal/mol and 1.2e-4 Å heavy-atom RMSD.

Random molecules: `tools/rdkit_fuzz` generates random SMILES, embeds them with RDKit (ETKDGv3) and minimizes each with RDKit and with this crate (`examples/rdkit_compare.rs`) in a loop, recording every molecule whose energies or convergence differ (`cd tools/rdkit_fuzz && uv run fuzz.py`, see the script's docstring for options and output files).

2D depictions are compared coordinate by coordinate (1e-6 Å). Where a layout step has a geometric tie, such as equal gaps around an atom, the choice comes down to the last bit of the platform math library's `sin`/`cos`/`acos`/`atan2`, as it does in RDKit itself, so a small fraction of molecules get a different but equally valid layout (with the current reference, RDKit 2026.09.3 generated on Linux: 12 of 1462 test depictions on Linux).

Ring order follows RDKit 2026.09.3, which sorts the rings by size and then by atom indices (rdkit/rdkit#9839); MMFF aromaticity and 2D depiction depend on that order. The ring and depiction references were regenerated with RDKit 2026.09.3; the other references were generated with 2026.09.1.

## MACE (optional)

With the `mace` cargo feature, `ml::mace` evaluates a [MACE](https://github.com/ACEsuit/mace) model on libtorch through the [`tch`](https://github.com/LaurentMazare/tch-rs) crate. `MaceBuilder` plugs into `calc::{energy, optimize, conformer, scan}` like UFF or MMFF (energies in kcal/mol; the force field reports the interaction energy, total minus the model's isolated-atom energies).

```rust
use molecule_optimizer_rs::ml::mace::{MaceBuilder, MaceModel, MaceOptions};

let model = MaceModel::load_torchscript("models/MACE-OFF23_small.molopt.pt", &MaceOptions::default())?;
let builder = MaceBuilder::new(model);                  // explicit hydrogens required
let res = calc::optimize::optimize(&mol, &builder, &OptimizeOptions::default())?;
```

- Model files are converted from mace-torch `.model` files with `tools/mace/export_torchscript.py` (a uv project in `tools/mace`). On MACE-OFF23 the results agree with mace-torch's own ASE calculator to 2e-12 eV.
- **No model weights ship with this crate.** Each model keeps its own license: MACE-OFF23/24 are under the Academic Software License (no commercial use), so the weights and files converted from them must not be redistributed with this crate.
- Building and running need only libtorch 2.15.0 (the standalone C++ distribution from pytorch.org; set `LIBTORCH` and put its `lib` directory on the DLL / library path), no Python. Python is used once per model, to convert it. `torch-sys` comes from `third_party/torch-sys` through `[patch.crates-io]`: a copy of 0.27.0 with the fix MSVC needs (see `third_party/torch-sys/PATCHED.md`).
- Quick start: the `mace-download` feature lets the torch-sys build script download libtorch (CPU) into `target/`, so `cargo run --release --features mace-download --example mace_optimize` needs no `LIBTORCH` or `PATH` setup.
- Random molecules: `tools/mace_fuzz` (the MACE counterpart of `tools/rdkit_fuzz`) minimizes random molecules with mace-torch + ASE and with this crate from the same start and compares single-point and minimized energies (`cd tools/mace_fuzz && uv run fuzz.py`).
- Setup, file format and caveats: `docs/mace-notes.md`.

## Usage

Add the crate (not on crates.io yet):

```toml
[dependencies]
molecule_optimizer_rs = { git = "https://github.com/IndigoCarmine/molecule_optimizer_rs", tag = "v0.4.0" }
```

### Single-point energy

```rust
use molecule_optimizer_rs::{calc, ff::mmff::MmffBuilder, io};

fn main() -> molecule_optimizer_rs::Result<()> {
    let mol = io::read_file("examples/data/paracetamol.mol")?.remove(0);
    let e = calc::energy::energy(&mol, &MmffBuilder::default())?;
    println!("E = {:.6} kcal/mol", e.total);
    for (term, v) in &e.breakdown {
        println!("  {term:<14} {v:>12.6}");
    }
    Ok(())
}
```

### Geometry optimization

Synchronous:

```rust
use molecule_optimizer_rs::calc::{self, OptimizeOptions};
use molecule_optimizer_rs::ff::uff::UffBuilder;

let r = calc::optimize::optimize(&mol, &UffBuilder::default(), &OptimizeOptions::default())?;
println!("{:?} after {} iterations, E = {:.6}", r.status, r.iterations, r.energy);
```

Many structures in parallel:

```rust
use molecule_optimizer_rs::tasks::Engine;
use std::sync::Arc;

let items = mols.into_iter().map(|m| (Arc::new(m), None)).collect();
let results = Engine::global().optimize_batch(items, Arc::new(UffBuilder::default()), OptimizeOptions::default()).await?;
```

### Streaming intermediate structures

`JobHandle::stream()` (any job) and `frames()` (optimizations) yield the latest state as the calculation runs; a slow consumer skips intermediate states instead of slowing the calculation down. The stream ends with the final state.

```rust
use futures::StreamExt;

let job = Engine::global().optimize(mol, Arc::new(UffBuilder::default()), OptimizeOptions::default());
let mut frames = job.frames();
while let Some(f) = frames.next().await {
    println!("iteration {} E = {:.6}", f.iteration, f.energy); // f.coords: current structure
}
let result = job.await?;
```

Frames are published every `EngineConfig::publish_interval` (default 50 ms). For every iteration, use the synchronous API with an `optim::Observer`.

### Endless minimization

With `force_tol <= 0` an optimization never reports convergence and keeps iterating (ignoring `max_iters`) until it is cancelled — useful for live, interactive relaxation:

```rust
let mut opts = OptimizeOptions::default();
opts.minimize.force_tol = 0.0;
let job = Engine::global().optimize(mol, Arc::new(UffBuilder::default()), opts);
// ... consume job.frames(), then
job.cancel();
let r = job.await?; // r.status == MinimizeStatus::Cancelled
```

Endless mode applies to `optimize` / `optimize_batch` / `optim::minimize`; scans, conformer and assembly searches always terminate.

### Fast path

```rust
use molecule_optimizer_rs::fast::{FastBuilder, FastOptions};
use molecule_optimizer_rs::ff::mmff::MmffBuilder;

let builder = Arc::new(FastBuilder::new(MmffBuilder::default(), FastOptions::exact()));
// use it anywhere a force-field builder is accepted
```

### 2D depiction

```rust
use molecule_optimizer_rs::{depict::{self, Compute2DCoordsParams}, io};

let mut mol = io::read_file("examples/data/paracetamol.mol")?.remove(0);
// same defaults as rdDepictor.Compute2DCoords(mol); z = 0
depict::set_2d_coords(&mut mol, &Compute2DCoordsParams::default())?;
io::write_file("paracetamol_2d.mol", &[&mol])?;
```

Ring-system templates (`useRingTemplates`) and non-tetrahedral stereo layouts are not ported.

### More examples

```sh
cargo run --release --example energy -- examples/data/paracetamol.mol
cargo run --release --example optimize -- input.sdf optimized.sdf
cargo run --release --example stream_optimize -- examples/data/paracetamol.mol endless
cargo run --release --example conformer_search -- examples/data/paracetamol.mol 100
cargo run --release --example scan
cargo run --release --example custom_terms
cargo run --release --example assembly_search
```

## Performance

`cargo bench --bench set` (110 drug-like molecules, 7–76 atoms, minimized from ETKDG structures to convergence, single thread per molecule):

| Force field | Reference path | Fast exact path |
|---|---|---|
| MMFF94 | ~300 ms | ~175 ms |
| UFF | ~220 ms | ~115 ms |

Other benchmarks: `cargo bench --bench fast` (energy + gradient of up to ~2000-residue peptides, batch optimization of 1000 structures), `cargo bench --bench approx`, `cargo bench --bench gpu --features gpu`.

On x86-64, SIMD kernels select AVX at runtime; `RUSTFLAGS="-C target-cpu=native"` can help further. Results of the minimizer can differ at rounding level between CPUs with and without FMA.

## Testing

```sh
cargo test --release
```

The MACE tests need the `mace` feature, libtorch and an exported model (they are skipped without a model); see `docs/mace-notes.md`.

## License

BSD 3-Clause (see `LICENSE`). Large parts are ports of RDKit, also BSD 3-Clause; see `LICENSE-RDKIT.txt`. The optional `mace` feature depends on `tch` / `torch-sys` (MIT OR Apache-2.0; the patched copy in `third_party/torch-sys` keeps those licenses) and on libtorch, which is not distributed with this crate. MACE model weights are not part of this crate.
