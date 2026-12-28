# molecule_optimizer_rs

Pure-Rust molecular mechanics: single-point energies, geometry optimization, conformer search (ETKDG), coordinate scans, assembly search and basin hopping, run as async/parallel jobs that can be observed and cancelled while they run.

## Relationship to RDKit and OpenMOPAC

Much of this crate is a Rust port of code from two open-source projects. It is an independent project, not affiliated with or endorsed by either of them.

| | [RDKit](https://github.com/rdkit/rdkit) | [OpenMOPAC](https://github.com/openmopac/mopac) |
|---|---|---|
| **Ported from it** | UFF, MMFF94 / MMFF94s, BFGS minimizer, ETKDG, 2D depiction, ring and aromaticity perception, SMARTS matching | AM1 energy, gradient and parameters, peptide-bond correction, EF optimizer |
| **Reference version** | 2026.09.3 (some test data: 2026.09.1) | 23.2 |
| **Goal** | The same results as RDKit | The same AM1 energies as MOPAC; optimizations can end in a different minimum |
| **Deliberate differences** | L-BFGS instead of BFGS above 1000 atoms (by default); 3D input keeps the handedness of every tetrahedral center; an error where RDKit reads past its MMFF parameter table | SCF convergence is this crate's own; EF has added safeguards |
| **Not included** | Non-tetrahedral stereo; the rest of RDKit | Every other method (PM6, PM7, ...) |
| **License of the original** | BSD 3-Clause (`LICENSE-RDKIT.txt`) | Apache 2.0 (`LICENSE-MOPAC.txt`) |

- **Neither program is needed** to build, use or test the crate: nothing is linked or called, and the reference data for the tests is in the repository. They are needed only to regenerate that data (`tools/gen_*.py`) or to run the random comparisons (`tools/rdkit_fuzz`, `tools/mopac_fuzz`).
- **From neither**: GAFF, AM1-BCC charges, MACE, L-BFGS, basin hopping, the fast path and the async jobs.
- **Details**: [RDKit parity](#rdkit-parity), [AM1 (MOPAC)](#am1-mopac), [License](#license).

## Features

- **Force fields**: UFF, MMFF94 / MMFF94s and GAFF (1.81, 2.11, 2.2.30) with analytic gradients, energy breakdown by term, distance / angle / dihedral / position constraints, and user-defined terms (`ff::custom`).
- **Semi-empirical QM** (`mopac`): AM1 heat of formation, analytic gradient, atomic charges, dipole and orbital energies for closed-shell molecules, usable everywhere a force field is.
- **AM1-BCC charges** (`mopac::am1_bcc_charges`) for GAFF.
- **Fast exact path**: all calculations with UFF, MMFF and GAFF use SIMD tables (AVX selected at runtime), with the same energies as the plain terms at lower cost; an optional approximate nonbonded mode (`FastBuilder`: cutoffs, reaction field / PME) is available for large systems.
- **GPU** (optional `gpu` feature: Vulkan, Metal, DX12): whole minimizations of many small molecules, and the nonbonded terms of the approximate mode; see [GPU](#gpu-optional).
- **MACE** (optional `mace` feature): the MACE machine-learned potential evaluated with libtorch through `tch`, usable wherever a force field is accepted.
- **Minimization**: RDKit's BFGS (line search, gradient scaling and convergence criteria), L-BFGS for large systems, MOPAC's eigenvector following (EF) for expensive energy functions.
- **Conformers**: ETKDG (v1/v2/v3) embedding, conformer search with pruning, relaxed coordinate scans.
- **Basin hopping**: Monte Carlo minimization for conformers and complexes, on the CPU or entirely on the GPU (see [Basin hopping](#basin-hopping)).
- **Async jobs**: every calculation runs on a dedicated rayon pool through `tasks::Engine`; a `JobHandle` gives snapshots, progress, cancellation and a `Stream` of intermediate structures.
- **2D depiction**: `depict::compute_2d_coords`, a port of RDKit's `Compute2DCoords` (ring systems, E/Z double bonds, collision removal, canonical orientation, fixed-atom coordinate maps, random flip sampling).
- **I/O**: SDF / MOL, MOL2 and XYZ input (bond orders and charges are inferred for coordinate-only input), SDF / XYZ output, atom typing and charge assignment independent of the file format.

## RDKit parity

The test suite compares against data generated with RDKit (`tools/gen_*.py`): atom types, partial charges, energies and per-term energies, gradients, ETKDG embeddings, ring perception, SMARTS matching, minimized structures and 2D depictions. On the benchmark set (`benches/data/set`, 110 molecules), energies at the initial and at RDKit-optimized structures match RDKit to better than 1e-9 relative, and minimizations from the same start agree within 3e-7 kcal/mol and 1.2e-4 Å heavy-atom RMSD.

One default differs: in a file with several molecules (or ions), these interact with each other, while RDKit leaves out the van der Waals and electrostatic terms between them unless told otherwise. For RDKit's default, with MMFF or UFF:

```rust
let mmff = MmffBuilder { ignore_interfrag_interactions: true, ..Default::default() };   // RDKit: ignoreInterfragInteractions=True
```

Random molecules: `tools/rdkit_fuzz` generates random SMILES, embeds them with RDKit (ETKDGv3) and minimizes each with RDKit and with this crate (`examples/rdkit_compare.rs`) in a loop, recording every molecule whose energies or convergence differ (`cd tools/rdkit_fuzz && uv run fuzz.py`, see the script's docstring for options and output files).

2D depictions are compared coordinate by coordinate (1e-6 Å). Where a layout step has a geometric tie, such as equal gaps around an atom, the choice comes down to the last bit of the platform math library's `sin`/`cos`/`acos`/`atan2`, as it does in RDKit itself, so a small fraction of molecules get a different but equally valid layout on another platform; on x86-64 Linux all 1462 test depictions match the reference (RDKit 2026.09.3 on Linux).

Ring order follows RDKit 2026.09.3, which sorts the rings by size and then by atom indices (rdkit/rdkit#9839); MMFF aromaticity and 2D depiction depend on that order. The rings of a fused system are taken in that order too (`findFusedRingSystems`), which decides the layout of bridged systems and the canonical Kekulé structure. The distance bounds and the embedding checks also follow 2026.09.3, which changed the 1-4 distances (rdkit/rdkit#9720, #9730, #9734), the hydrogen-bond lower bounds of atom 0 (#9870), the center-in-volume test (#9801) and the gradient of the 6-fold ETKDG torsion term (#9699). On x86-64 Linux, ETKDGv3 embeddings of random molecules equal RDKit's bit for bit (except with non-tetrahedral stereo centers, which are not ported). The ring, depiction, bounds, embedding and conformer-search references were generated with RDKit 2026.09.3; the other references with 2026.09.1.

## Missing parameters

If a force field has no type or no parameters for a part of the molecule, the calculation goes on without these terms and says so, in the same form for UFF, MMFF and GAFF:

```rust
let r = calc::optimize::optimize(&mol, &builder, &opts)?;
for w in &r.warnings { println!("{w}"); }
// MMFF94: no atom type for Xe (atoms 6); left out of all terms
```

- Every result of `calc` has `warnings`; `ForceField::warnings()` and `assign()` give the same list. Each `Warning` has the force field, the kind, the types and all atoms concerned. The library prints nothing itself.
- Check the list before you use an energy: it lacks the terms named there. Atoms that are in no term do not move and do not repel others.
- An atom without a type or without van der Waals parameters has no charge interactions either, since a bare charge pulls other atoms onto it.
- RDKit builds no MMFF force field for such molecules, and leaves the terms out silently for UFF.

## GAFF

`ff::gaff` implements the general Amber force field from the original paper (J. Wang, R. M. Wolf, J. W. Caldwell, P. A. Kollman, D. A. Case, *J. Comput. Chem.* **25**, 1157 (2004)) and the public-domain parameter files in `src/data/gaff/`; it is not a port of another implementation and has no reference data from one.

```rust
use molecule_optimizer_rs::ff::{ForceField, ForceFieldBuilder, gaff::{GaffBuilder, GaffVariant}};

let mol = molecule_optimizer_rs::io::read_file("ligand.mol2")?.remove(0); // all hydrogens present
let builder = GaffBuilder::new(GaffVariant::Gaff2).with_charges(charges);  // partial charges in e
let report = builder.assign(&mol)?;   // atom types, estimated / missing parameters, warnings
let ff = builder.build(&mol, &[])?;
```

- Atom types follow Table 1 and Fig. 1 of the paper; the types added later (`cz`, `ns`, `n7`, `c5`, ...) follow the descriptions in the parameter files and are used when the selected file has them.
- Partial charges are supplied by the caller (the paper uses RESP or AM1-BCC charges; `mopac::am1_bcc_charges` computes the latter). Without charges there is no electrostatic term and `assign` reports a warning.
- Bond and angle parameters missing from the table are estimated with the empirical rules of the paper (eqs. 3-6); torsions fall back to the entry of the equivalent paired types or of the basic types. `GaffAssignment` lists every such term.
- Water needs GAFF 1.81, which includes the van der Waals parameters of TIP3P; the GAFF2 files have none for it. Systems with water give a warning in both cases: with GAFF 1.81 it names the TIP3P charges that belong to these parameters (-0.834 for O, 0.417 for H).
- The van der Waals parameters of hydroxyl hydrogens (`ho`) are zero in GAFF 1.81, so that a minimization can pull the hydrogen onto a negative atom, down to energies below -1e7 kcal/mol. The parameters of GAFF2 are used for them instead; minimized energies of molecules with such hydrogens change by 0.03 kcal/mol (median). For the published energy function set `original_ho: true`.
- `strict: true` turns missing parameters into an error (see below).
- 1-4 interactions are scaled by 1/2 (van der Waals) and 1/1.2 (electrostatics); there is no cutoff. `FastBuilder` works in exact mode; the approximate non-bonded mode and soft-core potentials do not support GAFF yet. `GpuMinimizer` does (see [GPU](#gpu-optional)).

## AM1 (MOPAC)

`mopac` contains the AM1 method and the EF geometry optimizer of [OpenMOPAC](https://github.com/openmopac/mopac) in pure Rust.

```rust
use molecule_optimizer_rs::{calc, mopac::{Am1Builder, single_point}, optim::MinimizeOptions};

let am1 = Am1Builder::default();      // charge = sum of the formal charges
let opts = calc::OptimizeOptions { minimize: MinimizeOptions::mopac(), ..Default::default() };
mol.coords = calc::optimize::optimize(&mol, &am1, &opts)?.coords;
let r = single_point(&mol, &am1)?;    // r.heat_of_formation, r.charges, r.dipole, ...
```

- Elements: H, C, N, O, F, Si, P, S, Cl, Br, I; closed shells only; all hydrogens must be explicit atoms.
- `r.charges` are MOPAC's "net atomic charges", not AM1-BCC charges. Do not pass them to `GaffBuilder`; use `am1_bcc_charges` (below).
- Use `MinimizeOptions::mopac()` for optimizations. The default options (RDKit's BFGS) take a first step proportional to the gradient, which can pull small molecules such as I2 apart.
- An optimization can end at a saddle point, as with other gradient-following optimizers. `leave_saddles: true` in the `MinimizeOptions` checks the result with a numerical Hessian and continues downhill if needed: of 300 random molecules (up to 14 heavy atoms), 10 ended lower, by up to 2.9 kcal/mol, and none higher; the optimizations took about 55 % longer. It works with every `Algorithm` and is off by default.
- MOPAC adds a small torsion term to peptide bonds unless `NOMM` is given; here it is off unless `peptide_correction` is set.
- Checked against OpenMOPAC 23.2: `tests/mopac_reference.rs`. On the benchmark set (109 molecules, up to 76 atoms) the charges agree within 4e-4 e.
- Random molecules: `tools/mopac_fuzz` (the MOPAC counterpart of `tools/rdkit_fuzz`) compares single points and EF optimizations with an OpenMOPAC executable (`cd tools/mopac_fuzz && uv run fuzz.py --mopac <path>`).

### AM1-BCC charges for GAFF

```rust
use molecule_optimizer_rs::{ff::gaff::{GaffBuilder, GaffVariant}, mopac::am1_bcc_charges};

let charges = am1_bcc_charges(&mol, &Default::default())?;   // optimizes a copy with AM1
let gaff = GaffBuilder::new(GaffVariant::Gaff2).with_charges(charges);
```

- Same procedure as `antechamber -c bcc`: AM1 optimization, charges averaged over topologically equivalent atoms, bond charge corrections. The result depends on the starting conformer.
- Checked against AmberTools (`tests/bcc_reference.rs`): the corrections agree for all but one of the 109 benchmark molecules and for 186 of 202 small molecules with different functional groups; the test lists the others with the reasons (N-oxides, bonds for which antechamber silently applies no correction, ...). The final charges agree within 1e-3 e for 21 of 22 molecules; the other one, dimethyl phosphate, ends in a different conformer (0.008 e).
- Bonds and atoms without parameters are errors.
- `bond_charge_corrections` gives the corrections alone.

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

## GPU (optional)

With the `gpu` feature these calculations run on the GPU through wgpu (no CUDA needed). Everything else, including AM1, ETKDG and the default minimizers, runs on the CPU.

- **Many small molecules**: `fast::gpu::GpuMinimizer` minimizes a batch of structures (conformers, libraries) with UFF, MMFF or GAFF, all pairs included. Energies, gradients and the BFGS steps stay on the GPU.
- **Basin hopping**: `calc::basin_hopping_gpu` runs whole Monte Carlo chains, see [below](#basin-hopping).
- **One large aggregate** (droplets, clusters, complexes of hundreds to thousands of atoms): `GpuMinimizer::minimize_aggregate`, all pairs without a cutoff, see [below](#large-aggregates).
- **Large periodic or approximate systems**: `FastOptions::approximate().gpu(ctx)` evaluates the nonbonded terms on the GPU while the CPU does the bonded ones.

```rust
use molecule_optimizer_rs::fast::{FastBuilder, FastOptions, gpu::{GpuContext, GpuMinimizer}};
use molecule_optimizer_rs::ff::mmff::MmffBuilder;

let ff = FastBuilder::new(MmffBuilder::default(), FastOptions::exact()).build_fast(&mol, &[])?;
let gpu = GpuMinimizer::new(&GpuContext::new_blocking()?);
let starts: Vec<_> = conformers.iter().map(|c| (&ff, c.as_slice())).collect();   // flat coordinates
let results = gpu.minimize(&starts, &Default::default())?;   // energies in f64, from the CPU
```

Minimization of random starts of the benchmark molecules, RTX 5070 Ti against `FastBuilder` + BFGS on 24 CPU threads:

| Structures | Average atoms | MMFF: CPU | MMFF: GPU | | UFF: CPU | UFF: GPU | |
|---|---|---|---|---|---|---|---|
| 4,700 | 16 | 137 ms | 21 ms | 6.4x | 100 ms | 22 ms | 4.6x |
| 6,000 | 39 | 1240 ms | 203 ms | 6.1x | 903 ms | 219 ms | 4.1x |
| 1,440 | 67 | 1180 ms | 375 ms | 3.1x | 899 ms | 382 ms | 2.4x |

GAFF2 with charges:

| Structures | Average atoms | CPU | GPU | |
|---|---|---|---|---|
| 3,160 | 16 | 89 ms | 13 ms | 6.7x |
| 4,000 | 39 | 845 ms | 190 ms | 4.5x |
| 960 | 67 | 828 ms | 260 ms | 3.2x |

The GPU works in `f32` and takes another path than the CPU minimizers: some structures end in another minimum, higher or lower (4 to 8 % in tests on the benchmark molecules, more for large flexible ones). For RDKit's result, use the CPU.

### Constraints and extra torsions on the GPU

All three calculations accept distance, angle, dihedral and position constraints, fixed atoms, and `CustomTorsion` terms with any expression. Fixed atoms keep their input coordinates exactly.

```rust
use molecule_optimizer_rs::ff::{Constraint, custom::{CustomTorsion, WithCustomTerms}};

let extra = CustomTorsion::new("extra", "k*(1 + cos(n*phi - d))", &["k", "n", "d"])
    .term(0, 1, 2, 3, &[2.0, 3.0, 0.0]);
let builder = FastBuilder::new(WithCustomTerms::new(MmffBuilder::default()).with(extra)?, FastOptions::exact());
let ff = builder.build_fast(&mol, &[Constraint::Fixed { i: 0 }, Constraint::dihedral(4, 5, 6, 7, 60.0, 1.0)])?;
```

- Every new expression compiles a shader on first use; terms that differ only in their parameters share one. Global parameters are read when a calculation starts.
- Basin hopping takes constraints from `BasinHoppingOptions::constraints`.
- Very stiff constraints exceed the precision of `f32`; such structures are finished on the CPU.
- The other custom terms (bond, angle, external, nonbonded) are an error on the GPU.

### Large aggregates

In an aggregate stiff bonds and soft contacts between molecules meet, and plain L-BFGS needs thousands of steps. `minimize_aggregate` starts L-BFGS from an approximate inverse Hessian with one block per molecule. It exists for the CPU (`fast::aggregate::minimize_aggregate`, no feature needed) and the GPU:

```rust
use molecule_optimizer_rs::fast::aggregate::AggregateOptions;

let ff = FastBuilder::new(MmffBuilder::default(), FastOptions::exact()).build_fast(&droplet, &[])?;
let mut pos = droplet.flat_coords();
let r = gpu.minimize_aggregate(&ff, &mut pos, &AggregateOptions::default())?;
```

The energy is the exact one (all pairs). Between the exact evaluations, one in 20 steps, the GPU keeps the forces between distant molecules fixed; a descent ends only where the gradient over all pairs is small. Convergence (no gradient component above 0.01 kcal/mol/Å) and the final energy are checked on the CPU in `f64`. Mean times for one minimization of a random droplet with MMFF (RTX 5070 Ti, 24 CPU threads):

| System | Atoms | `minimize_with` (L-BFGS, CPU) | Aggregate, CPU | Aggregate, GPU |
|---|---|---|---|---|
| 667 water | 2001 | 2.6 s | 2.2 s | 0.10 s |
| 167 benzene | 2004 | 10.5 s | 2.2 s | 0.09 s |
| 61 ibuprofen | 2013 | 24 s | 2.6 s | 0.15 s |

A droplet has very many minima, and each method ends in another one. A single fast descent ended slightly higher than plain L-BFGS for ibuprofen, so by default two descents are made and the lower minimum is kept (on the GPU side by side; `attempts: 1` takes about 0.7 of the time there and half on the CPU). Mean energies (kcal/mol, with standard errors) over many random starts:

| System | `minimize_with` | GPU, one descent | GPU, best of two (default) |
|---|---|---|---|
| 667 water | -7813.3 ± 3.3 | -7813.4 ± 2.1 | -7821.5 ± 2.1 |
| 167 benzene | 1628.7 ± 1.2 | 1624.5 ± 0.7 | 1622.7 ± 0.6 |
| 61 ibuprofen | 638.8 ± 2.6 | 646.3 ± 2.8 | 637.3 ± 2.3 |

The other force fields take about as long on the GPU: 0.08 to 0.13 s with UFF (0.24 s for water, whose UFF has no charges and many soft contacts), 0.08 to 0.15 s with GAFF and GAFF2 with charges. Water needs GAFF 1.81 (see [GAFF](#gaff)).

UFF, MMFF and GAFF are supported, on CPU and GPU also with constraints, fixed atoms and [custom torsions](#constraints-and-extra-torsions-on-the-gpu). The CPU takes over above 30,000 atoms and for systems with more than 65,000 different kinds of atom pairs, such as a large molecule in which every atom has its own charge.

## Basin hopping

`calc::basin_hopping` searches low minima with many independent chains. Each step moves the current minimum (rotates bonds, distorts a flexible ring, or moves one molecule of a complex), minimizes, and accepts the result with the Metropolis criterion. Steps that change a stereocentre or a double bond are rejected.

```rust
use molecule_optimizer_rs::calc::{BasinHoppingOptions, basin_hopping, basin_hopping_gpu};

let builder = FastBuilder::new(MmffBuilder::default(), FastOptions::exact());
let opts = BasinHoppingOptions { num_chains: 1000, num_hops: 50, ..Default::default() };
let r = basin_hopping_gpu(&mol, &builder, &opts, &gpu)?;   // or basin_hopping(&mol, &builder, &opts)?
println!("{:?}", r.global_minimum().map(|m| m.energy));
```

- The CPU version takes any force field, AM1 included; the GPU version UFF, MMFF and GAFF.
- On the GPU a chain does everything (minimization, tests, next move) without the CPU, so no chain waits for another. The minima are finished on the CPU in `f64`.
- `constraints` in the options (also on the CPU) belong to the energy in all steps. No move displaces a fixed atom. Molecules with a fixed atom or a position constraint start at their input coordinates, and random placement puts the others around them.
- The temperature steers the search; the minima are not a Boltzmann ensemble.

Steps per second with MMFF94, RTX 5070 Ti (1000 chains) against 24 CPU threads (240 chains):

| System | Atoms | CPU | GPU | |
|---|---|---|---|---|
| 8 water | 24 | 14,900 | 62,900 | 4.2x |
| 3 acetic acid | 24 | 9,600 | 51,400 | 5.4x |
| cyclodecane | 30 | 4,800 | 41,000 | 8.5x |
| ibuprofen | 33 | 6,000 | 40,100 | 6.7x |
| pentadecane | 47 | 2,800 | 12,800 | 4.5x |
| 4 benzene | 48 | 2,000 | 7,700 | 3.9x |
| imatinib | 68 | 800 | 3,300 | 4.2x |

From 300 atoms on `basin_hopping_gpu` runs eight chains at a time with the method of `minimize_aggregate`, and few chains are fine: 24 chains with one move each take 0.6 s for 667 water molecules (CPU: 14 s).

Below that the GPU needs a few hundred chains: with 24 chains it is slower than the CPU (ibuprofen). For molecules with few conformers, such as ibuprofen, a plain `conformer_search` finds the lowest one faster than basin hopping on the CPU, and about as fast as on the GPU. Basin hopping pays off for flexible molecules and for complexes: in 3 s it found minima of imatinib (0.1 kcal/mol), pentadecane (0.9) and ritonavir (2 to 6) below those of `conformer_search`.

## Usage

Add the crate (not on crates.io yet):

```toml
[dependencies]
molecule_optimizer_rs = { git = "https://github.com/IndigoCarmine/molecule_optimizer_rs", tag = "v0.5.0" }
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

### Exact and approximate mode

UFF, MMFF and GAFF use the exact mode in every calculation on the CPU: SIMD tables of all pairs, no approximation. It needs no setting. `FastBuilder` adds what is not the default:

```rust
use molecule_optimizer_rs::fast::{FastBuilder, FastOptions};
use molecule_optimizer_rs::ff::mmff::MmffBuilder;

// large or periodic systems: cutoff, reaction field or PME (UFF and MMFF)
let approx = FastBuilder::new(MmffBuilder::default(), FastOptions::approximate().cutoff(12.0));
// many calculations of the same molecules: exact, keeps atom types and parameters
let cached = FastBuilder::new(MmffBuilder::default(), FastOptions::exact());
// both are accepted wherever a force-field builder is
```

`build` returns the same energy function as a list of terms that are evaluated one by one, for inspecting or extending it.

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
cargo run --release --features gpu --example basin_hopping -- examples/data/paracetamol.mol 500 50
```

## Performance

`cargo bench --bench set` (110 drug-like molecules, 7–76 atoms, minimized from ETKDG structures to convergence, single thread per molecule):

| Force field | Reference path | Fast exact path |
|---|---|---|
| MMFF94 | ~300 ms | ~175 ms |
| UFF | ~220 ms | ~115 ms |

Other benchmarks: `cargo bench --bench fast` (energy + gradient of up to ~2000-residue peptides, batch optimization of 1000 structures), `cargo bench --bench approx`, `cargo bench --bench gpu --features gpu`.

On x86-64, SIMD kernels select AVX at runtime; `RUSTFLAGS="-C target-cpu=native"` can help further. The BFGS minimizer sums in RDKit's order and without fused multiply-add, so its results do not depend on whether the CPU has AVX or FMA.

## Testing

```sh
cargo test --release
```

The MACE tests need the `mace` feature, libtorch and an exported model (they are skipped without a model); see `docs/mace-notes.md`.

## License

BSD 3-Clause (see `LICENSE`). Large parts are ports of RDKit, also BSD 3-Clause; see `LICENSE-RDKIT.txt`. The AM1 parameters (`src/data/mopac/am1.tsv`), parts of `src/mopac/` and `src/optim/ef.rs` are derived from OpenMOPAC, Copyright 2021 Virginia Polytechnic Institute and State University, Apache License 2.0; see `LICENSE-MOPAC.txt`. The bond charge corrections (`src/data/mopac/bcc.tsv`) and the typing rules in `src/mopac/bcc.rs` come from openff-recharge, Copyright (c) 2020 Simon Boothroyd, MIT; see `LICENSE-OPENFF-RECHARGE.txt`. The optional `mace` feature depends on `tch` / `torch-sys` (MIT OR Apache-2.0; the patched copy in `third_party/torch-sys` keeps those licenses) and on libtorch, which is not distributed with this crate. MACE model weights are not part of this crate.
