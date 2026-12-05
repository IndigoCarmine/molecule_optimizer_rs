//! Conformational search for molecular assemblies (dimers, clusters,
//! host–guest complexes, aggregates) by λ-continuation of soft-core
//! intermolecular interactions.
//!
//! Each trial
//!
//! 1. takes one conformer per molecule (the input geometry or an ETKDG
//!    conformer, minimized with the inner force field) and places the
//!    molecules with random orientations and random centroids inside a
//!    sphere, rejecting placements where atoms of different molecules come
//!    closer than [`PlacementOptions::min_distance`] (deterministic per trial
//!    seed);
//! 2. ([`AssemblyMode::LambdaContinuation`]) minimizes a
//!    [`SoftCoreBuilder`] force field along a schedule of increasing
//!    (λ_vdw, λ_ele): the intermolecular interactions start weak and soft,
//!    so molecules can slide past each other and rearrange, and become full
//!    strength at λ = 1. A flat-bottom wall on the fragment centroids
//!    (radius schedule) keeps the assembly together while the interactions
//!    are weak;
//! 3. minimizes the result without restraints with the plain inner builder
//!    (`ignore_interfrag_interactions = false`), so final energies are
//!    directly comparable with RDKit's.
//!
//! [`AssemblyMode::Direct`] skips step 2 (plain minimization from the same
//! placements) and serves as the baseline.
//!
//! Unique structures are found by energy and RMSD after Kabsch alignment,
//! trying all permutations of identical molecules (same molecular graph with
//! the same atom order) and of equivalent terminal atoms (e.g. the hydrogens
//! of a methyl group or of water). The binding energy is
//! `E(complex) − Σ_copies E(isolated optimized monomer)`, where the monomer
//! energy is the lowest minimized energy of that monomer's conformer pool.

mod matcher;
mod molecules;
mod system;
mod trial;

use super::conformer::ConformerGenerator;
use super::search::{self, Ranked};
use super::{Frame, to_flat, to_points};
use crate::core::Molecule;
use crate::core::geometry::{V3, centroid, dist2, kabsch};
use crate::distgeom::{EmbedParams, EtkdgGenerator};
use crate::error::{Error, Result};
use crate::ff::softcore::{Confinement, SoftCoreBuilder, SoftCoreInner, SoftCoreParams};
use crate::optim::{self, MinimizeOptions, MinimizeResult, MinimizeStatus};
use crate::perception::rings::RingInfo;
use crate::tasks::{CtxObserver, Engine, JobContext, JobHandle};
use matcher::*;
pub use molecules::combine_molecules;
use molecules::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::collections::BTreeMap;
use system::*;
use trial::*;

/// What to assemble.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum AssemblyInput {
    /// Molecules with copy counts. The complex lists the atoms molecule by
    /// molecule, copy by copy, in input order.
    Molecules(Vec<(Molecule, usize)>),
    /// One multi-fragment molecule; each connected component is one
    /// molecule. The atom order of the input is kept.
    Complex(Molecule),
}

/// Source of the per-molecule conformers.
#[derive(Debug, Clone)]
pub enum MonomerConformers {
    /// The input geometry of each molecule (minimized).
    Input,
    /// `num_conformers` ETKDG conformers per distinct molecule (conformer `i`
    /// = conformer `i` of RDKit `EmbedMultipleConfs` with `params`),
    /// minimized; each trial picks one at random per copy.
    Etkdg {
        params: EmbedParams,
        num_conformers: usize,
    },
}

/// Search strategy of each trial.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AssemblyMode {
    /// Soft-core λ-continuation followed by an unrestrained minimization.
    #[default]
    LambdaContinuation,
    /// Unrestrained full-strength minimization from the random placement.
    Direct,
}

/// Random rigid-body placement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlacementOptions {
    /// Radius (Å) of the sphere the molecular centroids are drawn from.
    /// `None` = `(Σ_i (r_i + d_min/2)³)^(1/3)` with `r_i` the largest
    /// centroid–atom distance of molecule `i` (a dense packing volume).
    pub radius: Option<f64>,
    /// Minimum distance (Å) between atoms of different molecules.
    pub min_distance: f64,
    /// Attempts per molecule before the radius is enlarged by 10 %.
    pub max_attempts: usize,
}

impl Default for PlacementOptions {
    fn default() -> Self {
        PlacementOptions {
            radius: None,
            min_distance: 2.0,
            max_attempts: 200,
        }
    }
}

/// Flat-bottom wall on the fragment centroids during the λ stages; the
/// radius is interpolated linearly from `radius_start` (first λ step) to
/// `radius_end` (last λ step).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConfinementSchedule {
    /// `None` = placement radius + 1 Å.
    pub radius_start: Option<f64>,
    /// `None` = same as the start radius.
    pub radius_end: Option<f64>,
    /// kcal/mol/Å².
    pub force_constant: f64,
}

impl Default for ConfinementSchedule {
    fn default() -> Self {
        ConfinementSchedule {
            radius_start: None,
            radius_end: None,
            force_constant: 10.0,
        }
    }
}

/// Geometric λ schedule from `start` to 1 in `steps` steps, the same value
/// for λ_vdw and λ_ele.
pub fn geometric_schedule(start: f64, steps: usize) -> Vec<(f64, f64)> {
    let steps = steps.max(1);
    if steps == 1 {
        return vec![(1.0, 1.0)];
    }
    let start = start.clamp(1e-12, 1.0);
    (0..steps)
        .map(|k| {
            let l = if k + 1 == steps {
                1.0
            } else {
                start * (1.0 / start).powf(k as f64 / (steps - 1) as f64)
            };
            (l, l)
        })
        .collect()
}

/// Options for [`assembly_search`].
#[derive(Debug, Clone)]
pub struct AssemblySearchOptions {
    /// Number of random placements (trials).
    pub num_trials: usize,
    /// Master seed; trial `t` uses a seed derived from `(seed, t)`.
    pub seed: u64,
    pub monomer_conformers: MonomerConformers,
    pub placement: PlacementOptions,
    pub mode: AssemblyMode,
    /// (λ_vdw, λ_ele) per continuation step (default
    /// [`geometric_schedule`]`(0.02, 12)`).
    pub lambda_schedule: Vec<(f64, f64)>,
    /// Soft-core α, p, n (`include_all_pairs` is always enabled during the
    /// search).
    pub softcore: SoftCoreParams,
    /// Minimizer options of every λ step.
    pub step_minimize: MinimizeOptions,
    /// Wall during the λ steps (`None` = no wall).
    pub confinement: Option<ConfinementSchedule>,
    /// Minimizer options of the final unrestrained minimization (and of the
    /// monomer minimizations).
    pub final_minimize: MinimizeOptions,
    /// Duplicates differ by less than this energy (kcal/mol) ...
    pub energy_tolerance: f64,
    /// ... and this RMSD (Å, after alignment and permutation).
    pub rmsd_threshold: f64,
    /// Include hydrogens in the RMSD (default `true`).
    pub rmsd_with_hydrogens: bool,
    /// Keep structures within this window above the minimum (kcal/mol).
    pub energy_window: f64,
    pub max_structures: Option<usize>,
    /// Two molecules are in contact if any atom pair is closer than this (Å)
    /// (for [`AssemblyStructure::connected`]).
    pub contact_distance: f64,
}

impl Default for AssemblySearchOptions {
    fn default() -> Self {
        AssemblySearchOptions {
            num_trials: 32,
            seed: 0x5eed_a55e_b1e5,
            monomer_conformers: MonomerConformers::Input,
            placement: PlacementOptions::default(),
            mode: AssemblyMode::LambdaContinuation,
            lambda_schedule: geometric_schedule(0.02, 12),
            softcore: SoftCoreParams::default(),
            step_minimize: MinimizeOptions {
                max_iters: 500,
                ..Default::default()
            },
            confinement: Some(ConfinementSchedule::default()),
            final_minimize: MinimizeOptions {
                max_iters: 5000,
                ..Default::default()
            },
            energy_tolerance: 0.01,
            rmsd_threshold: 0.25,
            rmsd_with_hydrogens: true,
            energy_window: f64::INFINITY,
            max_structures: None,
            contact_distance: 4.5,
        }
    }
}

/// One optimized assembly.
#[derive(Debug, Clone, PartialEq)]
pub struct AssemblyStructure {
    /// Trial (placement) it came from.
    pub trial: usize,
    /// Coordinates in the atom order of [`AssemblySearchResult::complex`].
    pub coords: Vec<V3>,
    /// Energy with the plain inner force field (intermolecular terms on).
    pub energy: f64,
    /// `energy − Σ_copies E(isolated optimized monomer)`.
    pub binding_energy: f64,
    /// All molecules are linked by contacts (see
    /// [`AssemblySearchOptions::contact_distance`]).
    pub connected: bool,
    /// Status of the final minimization.
    pub status: MinimizeStatus,
    /// Total minimizer iterations (λ steps + final).
    pub iterations: usize,
    /// Soft-core energy after each λ step (empty for [`AssemblyMode::Direct`]).
    pub lambda_energies: Vec<f64>,
}

/// Stage of an in-flight trial.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrialStage {
    Placing,
    /// Minimizing at λ step `step` of the schedule.
    Lambda {
        step: usize,
    },
    /// Final unrestrained minimization.
    Final,
}

/// Current state of an in-flight trial.
#[derive(Debug, Clone, PartialEq)]
pub struct TrialProgress {
    pub stage: TrialStage,
    pub lambda_vdw: f64,
    pub lambda_ele: f64,
    /// Current coordinates and energy (soft-core energy incl. wall during
    /// the λ stages, plain force-field energy in the final stage).
    pub frame: Frame,
}

/// Snapshot of a running assembly search.
#[derive(Debug, Clone, Default)]
pub struct AssemblySearchSnapshot {
    /// `true` while monomer conformers are being prepared.
    pub preparing: bool,
    pub in_flight: BTreeMap<usize, TrialProgress>,
    /// Unique assemblies found so far, sorted by energy.
    pub found: Vec<AssemblyStructure>,
    pub completed: usize,
    pub failed: usize,
    pub total: usize,
}

impl AssemblySearchSnapshot {
    pub fn best(&self) -> Option<&AssemblyStructure> {
        self.found.first()
    }
}

/// One molecule of the assembly.
#[derive(Debug, Clone)]
pub struct AssemblyCopy {
    /// Index into [`AssemblySearchResult::monomers`].
    pub monomer: usize,
    /// Complex atom index of each monomer atom.
    pub atoms: Vec<usize>,
}

/// Result of an assembly search.
#[derive(Debug, Clone)]
pub struct AssemblySearchResult {
    /// The complex (all molecules; coordinates = the lowest structure, or
    /// the input arrangement if none was found).
    pub complex: Molecule,
    /// Distinct molecules.
    pub monomers: Vec<Molecule>,
    /// Lowest minimized energy of each distinct molecule.
    pub monomer_energies: Vec<f64>,
    pub copies: Vec<AssemblyCopy>,
    /// `Σ_copies monomer_energies[copy.monomer]`.
    pub reference_energy: f64,
    /// Unique structures sorted by energy (lowest first).
    pub structures: Vec<AssemblyStructure>,
    /// Every completed trial, sorted by trial index.
    pub all: Vec<AssemblyStructure>,
    pub failed: usize,
    pub cancelled: bool,
}

impl AssemblySearchResult {
    pub fn global_minimum(&self) -> Option<&AssemblyStructure> {
        self.structures.first()
    }
}

impl AssemblySearchResult {
    /// RMSD (Å) between two structures of this result, minimized over
    /// permutations of identical molecules and of equivalent terminal atoms.
    pub fn rmsd(&self, a: &[V3], b: &[V3], with_hydrogens: bool) -> f64 {
        let mons: Vec<Monomer> = self
            .monomers
            .iter()
            .map(|m| Monomer {
                mol: m.clone(),
                confs: vec![],
                energies: vec![],
            })
            .collect();
        let copies: Vec<CopyInfo> = self
            .copies
            .iter()
            .map(|c| CopyInfo {
                monomer: c.monomer,
                atoms: c.atoms.clone(),
                own_conf: None,
            })
            .collect();
        Matcher::new(&mons, &copies, with_hydrogens).rmsd(a, b)
    }
}

fn search<B: SoftCoreInner>(
    input: &AssemblyInput,
    builder: &B,
    opts: &AssemblySearchOptions,
    job: Option<&Ctx>,
) -> Result<AssemblySearchResult> {
    let sys = prepare(input, builder, opts)?;
    if let Some(ctx) = job {
        ctx.update(|s| s.preparing = false);
    }
    let results: Vec<Result<AssemblyStructure>> = (0..opts.num_trials)
        .into_par_iter()
        .map(|t| {
            let r = run_trial(&sys, builder, opts, t, job);
            if let Some(ctx) = job {
                ctx.update(|s| {
                    s.in_flight.remove(&t);
                    match &r {
                        Ok(st) => {
                            s.completed += 1;
                            search::insert_found(&mut s.found, st.clone(), |a, b| {
                                is_duplicate(&sys.matcher, a, b, opts)
                            });
                        }
                        Err(Error::Cancelled) => {}
                        Err(_) => s.failed += 1,
                    }
                });
                ctx.inc_progress();
            }
            r
        })
        .collect();
    let mut all = Vec::new();
    let mut failed = 0;
    let mut cancelled = false;
    for r in results {
        match r {
            Ok(s) => all.push(s),
            Err(Error::Cancelled) => cancelled = true,
            Err(_) => failed += 1,
        }
    }
    if all.is_empty() && !cancelled && opts.num_trials > 0 {
        return Err(Error::ForceField(
            "assembly search: every trial failed".into(),
        ));
    }
    let structures = search::deduplicate(
        all.clone(),
        opts.energy_window,
        opts.max_structures,
        |a, b| is_duplicate(&sys.matcher, a, b, opts),
    );
    let mut complex = sys.complex.clone();
    if let Some(b) = structures.first() {
        complex.coords = b.coords.clone();
    }
    Ok(AssemblySearchResult {
        complex,
        monomers: sys.monomers.iter().map(|m| m.mol.clone()).collect(),
        monomer_energies: sys.monomer_energies.clone(),
        copies: sys
            .copies
            .iter()
            .map(|c| AssemblyCopy {
                monomer: c.monomer,
                atoms: c.atoms.clone(),
            })
            .collect(),
        reference_energy: sys.reference_energy,
        structures,
        all,
        failed,
        cancelled,
    })
}

/// Synchronous assembly search (trials in parallel on the current rayon
/// pool). `builder` is the inner force field (MMFF or UFF); its
/// `ignore_interfrag_interactions` flag is ignored. Results do not depend
/// on the number of threads.
pub fn assembly_search<B: SoftCoreInner>(
    input: &AssemblyInput,
    builder: &B,
    opts: &AssemblySearchOptions,
) -> Result<AssemblySearchResult> {
    search(input, builder, opts, None)
}

impl Engine {
    /// Asynchronous assembly search. The snapshot shows every in-flight
    /// trial (stage, current λ, coordinates, energy) and the unique
    /// assemblies found so far; `cancel()` returns the completed trials.
    pub fn assembly_search<B: SoftCoreInner>(
        &self,
        input: AssemblyInput,
        builder: B,
        opts: AssemblySearchOptions,
    ) -> JobHandle<AssemblySearchResult, AssemblySearchSnapshot> {
        let n = opts.num_trials;
        self.spawn(
            AssemblySearchSnapshot {
                total: n,
                preparing: true,
                ..Default::default()
            },
            n,
            move |ctx| search(&input, &builder, &opts, Some(&ctx)),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_is_geometric() {
        let s = geometric_schedule(0.02, 12);
        assert_eq!(s.len(), 12);
        assert!((s[0].0 - 0.02).abs() < 1e-15);
        assert_eq!(s[11], (1.0, 1.0));
        for w in s.windows(2) {
            assert!(w[1].0 > w[0].0);
        }
    }

    #[test]
    fn permutation_counts() {
        assert_eq!(permutations(3).len(), 6);
        assert_eq!(permutations(1), vec![vec![0]]);
    }
}
