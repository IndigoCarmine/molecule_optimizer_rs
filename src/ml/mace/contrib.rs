//! The MACE energy as one opaque [`Contrib`] (kcal/mol, Å).

use super::{EV_TO_KCAL_PER_MOL, MaceModel};
use crate::core::cell::UnitCell;
use crate::ff::Contrib;

/// Whole-system MACE energy term: interaction energy (model total minus
/// the isolated-atom reference energies), kcal/mol.
///
/// Evaluation errors from libtorch (which the build step's checks should
/// rule out) panic with the libtorch message; jobs run through
/// [`crate::tasks`] report a panic as `Error::Job`.
#[derive(Debug, Clone)]
pub struct MaceContrib {
    model: MaceModel,
    node_index: Vec<i64>,
    cell: Option<UnitCell>,
    /// `Σ E0` of the atoms (eV), subtracted from the model's total energy.
    reference_ev: f64,
    max_point_step: Option<f64>,
}

impl MaceContrib {
    pub fn new(model: MaceModel, node_index: Vec<i64>, cell: Option<UnitCell>) -> Self {
        let reference_ev = model.reference_energy(&node_index);
        MaceContrib {
            model,
            node_index,
            cell,
            reference_ev,
            max_point_step: None,
        }
    }

    /// See [`super::MaceBuilder::with_max_point_step`].
    pub fn with_max_point_step(mut self, step: Option<f64>) -> Self {
        self.max_point_step = step;
        self
    }

    fn eval(&self, pos: &[f64], forces: bool) -> super::MacePrediction {
        let n = 3 * self.node_index.len();
        self.model
            .predict(&self.node_index, &pos[..n], self.cell.as_ref(), forces)
            .unwrap_or_else(|e| panic!("MACE evaluation failed: {e}"))
    }
}

impl Contrib for MaceContrib {
    /// Forward pass only (no autograd graph).
    fn energy(&self, pos: &[f64]) -> f64 {
        (self.eval(pos, false).energy_ev - self.reference_ev) * EV_TO_KCAL_PER_MOL
    }

    fn grad(&self, pos: &[f64], grad: &mut [f64]) {
        self.energy_grad(pos, grad);
    }

    fn energy_grad(&self, pos: &[f64], grad: &mut [f64]) -> f64 {
        let p = self.eval(pos, true);
        let f = p.forces_ev_per_a.expect("forces requested");
        for (i, fi) in f.iter().enumerate() {
            for k in 0..3 {
                grad[3 * i + k] -= fi[k] * EV_TO_KCAL_PER_MOL;
            }
        }
        (p.energy_ev - self.reference_ev) * EV_TO_KCAL_PER_MOL
    }

    fn label(&self) -> &'static str {
        "MACE"
    }

    fn max_point_step(&self) -> Option<f64> {
        self.max_point_step
    }
}
