//! High-level calculations: energy, optimization, conformer search and
//! coordinate scans. Every calculation has a synchronous function and an
//! asynchronous method on [`crate::tasks::Engine`] that returns a
//! [`crate::tasks::JobHandle`] whose snapshot holds the current coordinates.

pub mod assembly;
pub mod build;
pub mod conformer;
pub mod energy;
pub mod optimize;
pub mod scan;
mod search;

use crate::ff::ForceFieldBuilder;
use std::sync::Arc;

/// Shareable force-field builder.
pub type SharedBuilder = Arc<dyn ForceFieldBuilder>;

/// Coordinates with their energy, as reported in snapshots.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Frame {
    pub coords: Vec<[f64; 3]>,
    pub energy: f64,
    pub iteration: usize,
}

/// A structure to process: a molecule with optional replacement coordinates.
pub type StructureItem = (Arc<crate::core::Molecule>, Option<Vec<[f64; 3]>>);

pub(crate) fn to_points(flat: &[f64]) -> Vec<[f64; 3]> {
    flat.as_chunks::<3>().0.to_vec()
}

impl Frame {
    /// The current state of a minimization of `n_atoms` atoms; the
    /// coordinates may have more than three dimensions per atom (distance
    /// geometry), only the first three are kept.
    pub(crate) fn from_iteration(info: &crate::optim::IterationInfo<'_>, n_atoms: usize) -> Frame {
        let dim = info.pos.len() / n_atoms.max(1);
        let coords = if dim == 3 {
            to_points(info.pos)
        } else {
            (0..n_atoms)
                .map(|i| {
                    [
                        info.pos[dim * i],
                        info.pos[dim * i + 1],
                        info.pos[dim * i + 2],
                    ]
                })
                .collect()
        };
        Frame {
            coords,
            energy: info.energy,
            iteration: info.iteration,
        }
    }
}

pub(crate) fn to_flat(pts: &[[f64; 3]]) -> Vec<f64> {
    pts.iter().flat_map(|p| p.iter().copied()).collect()
}

pub use assembly::{
    AssemblyInput, AssemblyMode, AssemblySearchOptions, AssemblySearchResult,
    AssemblySearchSnapshot, AssemblyStructure, MonomerConformers,
};
pub use build::build_3d;
pub use conformer::{
    Conformer, ConformerSearchOptions, ConformerSearchResult, ConformerSearchSnapshot,
};
pub use energy::EnergyResult;
pub use optimize::{OptimizeOptions, OptimizeResult, OptimizeSnapshot};
pub use scan::{ScanCoordinate, ScanMode, ScanOptions, ScanPoint, ScanResult, ScanSnapshot};
