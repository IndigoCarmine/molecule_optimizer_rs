//! MACE machine-learned interatomic potential (cargo feature `mace`).
//!
//! The model runs on libtorch through the `tch` crate. A model is loaded
//! once into a [`MaceModel`] (cheap to clone, shared between threads) and
//! plugged into every calculation through [`MaceBuilder`]:
//!
//! ```no_run
//! use molecule_optimizer_rs::ml::mace::{MaceBuilder, MaceModel, MaceOptions};
//! # fn main() -> molecule_optimizer_rs::Result<()> {
//! let model = MaceModel::load_torchscript("models/MACE-OFF23_small.molopt.pt", &MaceOptions::default())?;
//! let builder = MaceBuilder::new(model);
//! // calc::energy / optimize / conformer / scan take `&builder` like any force field
//! # Ok(()) }
//! ```
//!
//! * Model files: [`MaceModel::load_torchscript`] reads the TorchScript
//!   written by `tools/mace/export_torchscript.py` (see that script for the
//!   interface). Model weights are not part of this crate and keep their own
//!   license (MACE-OFF: Academic Software License, no commercial use).
//! * Units: the model works in eV and Å; [`MaceBuilder`] force fields return
//!   kcal/mol and kcal/mol/Å like every force field of this crate
//!   ([`EV_TO_KCAL_PER_MOL`]).
//! * Energy zero: [`MacePrediction::energy_ev`] is the model's total energy;
//!   [`MaceBuilder`] force fields report the *interaction* energy, the total
//!   minus the isolated-atom reference energies `Σ E0(Z_i)` of the model (a
//!   constant per composition, so all differences are unchanged). The
//!   optimizer's convergence test (RDKit's) scales the gradient tolerance by
//!   `|E|`, and the total energy (~10⁵ kcal/mol for small organics) would
//!   loosen it ~100-fold.
//! * Short range: MACE-OFF has no repulsive core term and predicts
//!   unphysically low energies when atoms are pushed far too close. Strong
//!   restraints applied far from their target can drive the first optimizer
//!   step there; use relaxed scans ([`crate::calc::scan`], which presets the
//!   geometry) rather than large restraint forces on distant targets.
//! * Molecules need explicit hydrogens; atoms with implicit or hidden
//!   hydrogens are rejected. With `Molecule::cell` set, the model sees the
//!   periodic images (use a periodic model then).
//! * Thread safety: one force field may be evaluated from several threads at
//!   once (conformer search). libtorch also runs its own intra-op threads;
//!   set [`MaceOptions::torch_threads`] to `Some(1)` when many molecules run
//!   in parallel on the rayon pool.

mod contrib;
mod torchscript;

pub use contrib::MaceContrib;

use crate::core::Molecule;
use crate::core::cell::UnitCell;
use crate::error::{Error, Result};
use crate::ff::{Constraint, ContribForceField, ForceFieldBuilder};
use crate::ml::neighbor::neighbor_list;
use std::path::Path;
use std::sync::Arc;
use tch::{Device, Kind, Tensor};

/// 1 eV in kcal/mol (CODATA 2018 e·N_A / 4184 J/kcal).
pub const EV_TO_KCAL_PER_MOL: f64 = 23.060547830619026;

/// Where the model runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MaceDevice {
    #[default]
    Cpu,
    /// CUDA device index (needs a CUDA build of libtorch).
    Cuda(usize),
}

impl MaceDevice {
    fn to_tch(self) -> Device {
        match self {
            MaceDevice::Cpu => Device::Cpu,
            MaceDevice::Cuda(i) => Device::Cuda(i),
        }
    }
}

/// Options for loading a model.
#[derive(Debug, Clone, Default)]
pub struct MaceOptions {
    pub device: MaceDevice,
    /// Sets libtorch's intra-op thread count (process wide) when given.
    pub torch_threads: Option<i32>,
}

/// Energy (eV) and optionally forces (eV/Å) of one structure.
#[derive(Debug, Clone, PartialEq)]
pub struct MacePrediction {
    pub energy_ev: f64,
    /// `-dE/dr` per atom, present when requested.
    pub forces_ev_per_a: Option<Vec<[f64; 3]>>,
}

enum Backend {
    TorchScript(torchscript::TsModel),
}

struct Inner {
    backend: Backend,
    r_max: f64,
    /// Elements known to the model, in the order of its one-hot encoding.
    atomic_numbers: Vec<u8>,
    /// Isolated-atom reference energy (eV) of each element.
    atomic_energies: Vec<f64>,
    kind: Kind,
    device: Device,
}

/// A loaded MACE model. Cloning shares the loaded module.
#[derive(Clone)]
pub struct MaceModel {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for MaceModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MaceModel")
            .field("r_max", &self.inner.r_max)
            .field("atomic_numbers", &self.inner.atomic_numbers)
            .field("kind", &self.inner.kind)
            .field("device", &self.inner.device)
            .finish()
    }
}

pub(crate) fn torch_err(context: &str) -> impl Fn(tch::TchError) -> Error + '_ {
    move |e| Error::ForceField(format!("{context}: {e}"))
}

impl MaceModel {
    /// Loads a model exported by `tools/mace/export_torchscript.py`.
    pub fn load_torchscript(path: impl AsRef<Path>, opts: &MaceOptions) -> Result<Self> {
        if let Some(n) = opts.torch_threads {
            tch::set_num_threads(n);
        }
        let device = opts.device.to_tch();
        let (ts, meta) = torchscript::TsModel::load(path.as_ref(), device)?;
        Ok(MaceModel {
            inner: Arc::new(Inner {
                backend: Backend::TorchScript(ts),
                r_max: meta.r_max,
                atomic_numbers: meta.atomic_numbers,
                atomic_energies: meta.atomic_energies,
                kind: meta.kind,
                device,
            }),
        })
    }

    /// Cutoff radius (Å).
    pub fn r_max(&self) -> f64 {
        self.inner.r_max
    }

    /// Elements the model knows.
    pub fn atomic_numbers(&self) -> &[u8] {
        &self.inner.atomic_numbers
    }

    /// Isolated-atom reference energies E0 (eV), parallel to
    /// [`MaceModel::atomic_numbers`].
    pub fn atomic_energies(&self) -> &[f64] {
        &self.inner.atomic_energies
    }

    /// `Σ E0` (eV) of the atoms given by `node_index`.
    pub fn reference_energy(&self, node_index: &[i64]) -> f64 {
        node_index
            .iter()
            .map(|&k| self.inner.atomic_energies[k as usize])
            .sum()
    }

    /// Index of each atom in [`MaceModel::atomic_numbers`]; error for an
    /// element the model does not know.
    pub fn node_indices(&self, atomic_numbers: &[u8]) -> Result<Vec<i64>> {
        atomic_numbers
            .iter()
            .enumerate()
            .map(|(i, &z)| {
                self.inner.atomic_numbers.iter().position(|&k| k == z).map(|k| k as i64).ok_or_else(|| {
                    Error::MissingParameters(format!(
                        "MACE model has no parameters for element Z={z} (atom {i}); known: {:?}",
                        self.inner.atomic_numbers
                    ))
                })
            })
            .collect()
    }

    /// Evaluates one structure. `pos` is flat (`[x0,y0,z0,...]`, Å);
    /// `node_index` comes from [`MaceModel::node_indices`].
    pub fn predict(
        &self,
        node_index: &[i64],
        pos: &[f64],
        cell: Option<&UnitCell>,
        forces: bool,
    ) -> Result<MacePrediction> {
        let n = node_index.len();
        if pos.len() != 3 * n {
            return Err(Error::InvalidArgument(format!(
                "{} coordinates for {n} atoms",
                pos.len()
            )));
        }
        let nl = neighbor_list(pos, self.inner.r_max, cell);
        let (kind, device) = (self.inner.kind, self.inner.device);
        let ne = nl.len() as i64;
        let positions = Tensor::from_slice(pos)
            .view([n as i64, 3])
            .to_kind(kind)
            .to_device(device);
        let node = Tensor::from_slice(node_index).to_device(device);
        let mut edges: Vec<i64> = Vec::with_capacity(2 * nl.len());
        edges.extend(nl.senders.iter().map(|&s| s as i64));
        edges.extend(nl.receivers.iter().map(|&r| r as i64));
        let edge_index = Tensor::from_slice(&edges).view([2, ne]).to_device(device);
        let shifts_flat: Vec<f64> = nl.shifts.iter().flatten().copied().collect();
        let shifts = Tensor::from_slice(&shifts_flat)
            .view([ne, 3])
            .to_kind(kind)
            .to_device(device);
        let cell_flat: Vec<f64> = match cell {
            Some(c) => c.vectors().iter().flatten().copied().collect(),
            None => vec![0.0; 9],
        };
        let cell_t = Tensor::from_slice(&cell_flat)
            .view([3, 3])
            .to_kind(kind)
            .to_device(device);
        let run = || match &self.inner.backend {
            Backend::TorchScript(ts) => {
                ts.run(&positions, &node, &edge_index, &shifts, &cell_t, forces)
            }
        };
        let (e, f) = if forces { run()? } else { tch::no_grad(run)? };
        let energy_ev = f64::try_from(e.to_kind(Kind::Double).to_device(Device::Cpu))
            .map_err(torch_err("MACE energy"))?;
        let forces_ev_per_a = if forces {
            let flat =
                Vec::<f64>::try_from(f.to_kind(Kind::Double).to_device(Device::Cpu).reshape([-1]))
                    .map_err(torch_err("MACE forces"))?;
            Some(flat.as_chunks::<3>().0.to_vec())
        } else {
            None
        };
        Ok(MacePrediction {
            energy_ev,
            forces_ev_per_a,
        })
    }
}

/// [`ForceFieldBuilder`] for a MACE model: one opaque term labelled
/// `"MACE"` (interaction energy, total minus `Σ E0`, in kcal/mol) plus the
/// requested constraints.
#[derive(Debug, Clone)]
pub struct MaceBuilder {
    model: MaceModel,
    max_point_step: Option<f64>,
}

/// Default [`MaceBuilder::with_max_point_step`]: 0.2 Å, ASE's `maxstep`.
pub const DEFAULT_MAX_POINT_STEP: f64 = 0.2;

impl MaceBuilder {
    pub fn new(model: MaceModel) -> Self {
        MaceBuilder {
            model,
            max_point_step: Some(DEFAULT_MAX_POINT_STEP),
        }
    }

    /// Largest distance (Å) an atom may move in one BFGS / L-BFGS step
    /// ([`crate::ff::ForceField::max_point_step`]); default
    /// [`DEFAULT_MAX_POINT_STEP`]. MACE has no short-range repulsion, so
    /// without a limit one long step can put atoms on top of each other,
    /// where the model reports an enormous negative energy. `None` removes
    /// the limit (RDKit's step control only).
    pub fn with_max_point_step(mut self, step: Option<f64>) -> Self {
        self.max_point_step = step;
        self
    }

    pub fn model(&self) -> &MaceModel {
        &self.model
    }
}

impl ForceFieldBuilder for MaceBuilder {
    fn name(&self) -> &str {
        "MACE"
    }

    fn build(&self, mol: &Molecule, constraints: &[Constraint]) -> Result<ContribForceField> {
        if mol.coords.len() != mol.num_atoms() {
            return Err(Error::InvalidArgument("molecule has no coordinates".into()));
        }
        if let Some((i, a)) = mol
            .atoms()
            .iter()
            .enumerate()
            .find(|(_, a)| a.total_hidden_hs() > 0)
        {
            return Err(Error::ForceField(format!(
                "MACE needs explicit hydrogens: atom {i} ({}) carries {} hydrogen(s) not stored as atoms",
                a.symbol(),
                a.total_hidden_hs()
            )));
        }
        let z: Vec<u8> = mol.atoms().iter().map(|a| a.atomic_num).collect();
        let node_index = self.model.node_indices(&z)?;
        let mut ff = ContribForceField::new(mol.num_atoms(), 3);
        ff.add_contrib(Box::new(
            MaceContrib::new(self.model.clone(), node_index, mol.cell)
                .with_max_point_step(self.max_point_step),
        ));
        ff.add_constraints(&mol.coords, constraints);
        Ok(ff)
    }
}
