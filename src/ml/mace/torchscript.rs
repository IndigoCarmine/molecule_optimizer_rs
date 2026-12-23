//! TorchScript backend: a module written by `tools/mace/export_torchscript.py`.
//!
//! Interface (version 1):
//!
//! ```text
//! forward(positions f[N,3], node_index i64[N], edge_index i64[2,E],
//!         shifts f[E,3], cell f[3,3], compute_force bool)
//!     -> (energy f[] eV, forces f[N,3] eV/Å)
//! r_max() -> float, atomic_numbers() -> i64[K], atomic_energies() -> f[K] eV,
//! float_bits() -> int, interface_version() -> int
//! ```

use super::torch_err;
use crate::error::{Error, Result};
use std::path::Path;
use tch::{CModule, Device, IValue, Kind, Tensor};

const INTERFACE_VERSION: i64 = 1;

pub(super) struct TsModel {
    module: CModule,
}

pub(super) struct Meta {
    pub r_max: f64,
    pub atomic_numbers: Vec<u8>,
    pub atomic_energies: Vec<f64>,
    pub kind: Kind,
}

fn call(module: &CModule, name: &str) -> Result<IValue> {
    let no_args: [IValue; 0] = [];
    module
        .method_is(name, &no_args)
        .map_err(torch_err(&format!("MACE model method {name}()")))
}

fn bad(what: &str, v: &IValue) -> Error {
    Error::ForceField(format!("MACE model: unexpected {what}: {v:?}"))
}

impl TsModel {
    pub fn load(path: &Path, device: Device) -> Result<(Self, Meta)> {
        let mut module = CModule::load_on_device(path, device).map_err(torch_err(&format!(
            "loading MACE TorchScript {}",
            path.display()
        )))?;
        module.set_eval();
        match call(&module, "interface_version")? {
            IValue::Int(INTERFACE_VERSION) => {}
            v => {
                return Err(Error::ForceField(format!(
                    "{}: unsupported MACE interface version {v:?} (expected {INTERFACE_VERSION}); \
                     re-export with tools/mace/export_torchscript.py",
                    path.display()
                )));
            }
        }
        let r_max = match call(&module, "r_max")? {
            IValue::Double(r) if r > 0.0 => r,
            v => return Err(bad("r_max", &v)),
        };
        let atomic_numbers = match call(&module, "atomic_numbers")? {
            IValue::Tensor(t) => Vec::<i64>::try_from(&t.to_device(Device::Cpu))
                .map_err(torch_err("MACE atomic_numbers"))?
                .into_iter()
                .map(|z| {
                    u8::try_from(z).map_err(|_| Error::ForceField(format!("MACE model: bad Z {z}")))
                })
                .collect::<Result<Vec<_>>>()?,
            v => return Err(bad("atomic_numbers", &v)),
        };
        let atomic_energies = match call(&module, "atomic_energies")? {
            IValue::Tensor(t) => {
                Vec::<f64>::try_from(&t.to_kind(Kind::Double).to_device(Device::Cpu))
                    .map_err(torch_err("MACE atomic_energies"))?
            }
            v => return Err(bad("atomic_energies", &v)),
        };
        if atomic_energies.len() != atomic_numbers.len() {
            return Err(Error::ForceField(format!(
                "MACE model: {} atomic energies for {} elements",
                atomic_energies.len(),
                atomic_numbers.len()
            )));
        }
        let kind = match call(&module, "float_bits")? {
            IValue::Int(64) => Kind::Double,
            IValue::Int(32) => Kind::Float,
            v => return Err(bad("float_bits", &v)),
        };
        Ok((
            TsModel { module },
            Meta {
                r_max,
                atomic_numbers,
                atomic_energies,
                kind,
            },
        ))
    }

    pub fn run(
        &self,
        positions: &Tensor,
        node_index: &Tensor,
        edge_index: &Tensor,
        shifts: &Tensor,
        cell: &Tensor,
        compute_force: bool,
    ) -> Result<(Tensor, Tensor)> {
        let args = [
            IValue::Tensor(positions.shallow_clone()),
            IValue::Tensor(node_index.shallow_clone()),
            IValue::Tensor(edge_index.shallow_clone()),
            IValue::Tensor(shifts.shallow_clone()),
            IValue::Tensor(cell.shallow_clone()),
            IValue::Bool(compute_force),
        ];
        match self
            .module
            .forward_is(&args)
            .map_err(torch_err("MACE forward"))?
        {
            IValue::Tuple(mut v) if v.len() == 2 => match (v.remove(0), v.remove(0)) {
                (IValue::Tensor(e), IValue::Tensor(f)) => Ok((e, f)),
                (a, b) => Err(Error::ForceField(format!(
                    "MACE forward returned ({a:?}, {b:?})"
                ))),
            },
            v => Err(bad("forward output", &v)),
        }
    }
}
