//! Semi-empirical quantum chemistry in the style of MOPAC.
//!
//! * AM1 (M. J. S. Dewar, E. G. Zoebisch, E. F. Healy, J. J. P. Stewart,
//!   *J. Am. Chem. Soc.* **107**, 3902 (1985)) for closed-shell molecules of
//!   H, C, N, O, F, Si, P, S, Cl, Br and I: heat of formation, analytic
//!   gradient, atomic charges, dipole moment and orbital energies
//! * [`Am1Builder`] is a [`ForceFieldBuilder`], so geometry optimizations
//!   (with constraints), scans and [`crate::tasks::Engine`] jobs work as with
//!   the force fields; the energy is the heat of formation in kcal/mol
//! * MOPAC's eigenvector-following minimizer is
//!   [`Algorithm::Ef`](crate::optim::Algorithm::Ef);
//!   [`MinimizeOptions::mopac`](crate::optim::MinimizeOptions::mopac) selects
//!   it with MOPAC's convergence criterion
//! * [`am1_bcc_charges`] gives AM1-BCC charges, the charges GAFF is used with
//!
//! The AM1 parameters, the constants and the minimizer are taken from
//! [OpenMOPAC](https://github.com/openmopac/mopac) (Apache-2.0, Copyright
//! 2021 Virginia Polytechnic Institute and State University, see
//! `LICENSE-MOPAC.txt`); the integrals and the SCF are written from the
//! published equations with the OpenMOPAC sources as a reference. Modified:
//! only the sp part, translated to Rust.
//!
//! ```
//! use molecule_optimizer_rs::mopac::{Am1Builder, single_point};
//! use molecule_optimizer_rs::{calc, optim::MinimizeOptions, io};
//!
//! # fn main() -> molecule_optimizer_rs::Result<()> {
//! let mut mol = io::read_file("examples/data/butane.mol")?.remove(0);
//! let am1 = Am1Builder::default();
//! let opts = calc::OptimizeOptions { minimize: MinimizeOptions::mopac(), ..Default::default() };
//! mol.coords = calc::optimize::optimize(&mol, &am1, &opts)?.coords;
//! let r = single_point(&mol, &am1)?;
//! assert_eq!(r.charges.len(), mol.num_atoms());
//! # Ok(())
//! # }
//! ```

mod bcc;
mod integrals;
mod num;
mod params;
mod peptide;
mod scf;
#[cfg(test)]
mod tests;

pub use bcc::{am1_bcc_charges, bond_charge_corrections};
pub use params::{BOHR, EV_KCAL, HARTREE_EV};
pub use scf::ScfOptions;

use crate::core::Molecule;
use crate::error::{Error, Result};
use crate::ff::{Constraint, Contrib, ContribForceField, ForceFieldBuilder};
use nalgebra::DMatrix;
use scf::{Hamiltonian, Solution};
use std::sync::Mutex;

/// e·Å to Debye.
const DEBYE: f64 = 4.803204712570263;

/// AM1 calculation setup; implements [`ForceFieldBuilder`].
///
/// If the SCF does not converge at some geometry, the energy and gradient
/// seen by a minimizer are NaN (the minimizers shorten the step);
/// [`single_point`] returns an error instead.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Am1Builder {
    /// Total charge; `None`: sum of the formal charges.
    pub charge: Option<i32>,
    pub scf: ScfOptions,
    /// Adds MOPAC's molecular-mechanics term for the torsion of peptide
    /// bonds (`3.3191·sin²φ` kcal/mol). MOPAC applies it unless `NOMM` is
    /// given; AmberTools' sqm does not by default. Off by default. As in
    /// MOPAC, the amide groups are found from the interatomic distances at
    /// every evaluation, so the energy has a step where a distance crosses
    /// its limit (e.g. C=O of 1.3 Å). A minimization from a distorted
    /// structure can get stuck there, also in MOPAC.
    pub peptide_correction: bool,
}

/// Properties from [`single_point`].
#[derive(Debug, Clone, PartialEq)]
pub struct Am1Result {
    /// Heat of formation (kcal/mol).
    pub heat_of_formation: f64,
    /// Electronic energy and core-core repulsion (eV).
    pub electronic_energy: f64,
    pub core_repulsion: f64,
    /// dE/dx per atom (kcal/mol/Å).
    pub gradient: Vec<[f64; 3]>,
    /// Net atomic charges (e) in the orthogonal NDDO basis: MOPAC's "NET
    /// ATOMIC CHARGES", which are also the charges AM1-BCC starts from.
    pub charges: Vec<f64>,
    /// Dipole moment (Debye); for ions relative to the center of mass.
    pub dipole: [f64; 3],
    /// Orbital energies (eV) in ascending order; the first `num_occupied`
    /// are doubly occupied.
    pub orbital_energies: Vec<f64>,
    pub num_occupied: usize,
    pub scf_iterations: usize,
}

impl Am1Builder {
    fn hamiltonian(&self, mol: &Molecule) -> Result<Hamiltonian> {
        if mol.coords.len() != mol.num_atoms() {
            return Err(Error::InvalidArgument("molecule has no coordinates".into()));
        }
        if mol.has_hidden_hydrogens() {
            return Err(Error::InvalidArgument(
                "AM1 needs all hydrogens as explicit atoms".into(),
            ));
        }
        let z: Vec<u8> = mol.atoms().iter().map(|a| a.atomic_num).collect();
        let charge = self
            .charge
            .unwrap_or_else(|| mol.atoms().iter().map(|a| a.formal_charge as i32).sum());
        Hamiltonian::new(&z, charge)
    }
}

impl ForceFieldBuilder for Am1Builder {
    fn name(&self) -> &str {
        "AM1"
    }

    fn build(&self, mol: &Molecule, constraints: &[Constraint]) -> Result<ContribForceField> {
        let mut ff = ContribForceField::new(mol.num_atoms(), 3);
        ff.add_contrib(Box::new(Am1Contrib {
            h: self.hamiltonian(mol)?,
            opts: self.scf.clone(),
            last: Mutex::new(None),
        }));
        if self.peptide_correction {
            ff.add_contribs(peptide::correction(mol));
        }
        ff.add_constraints(&mol.coords, constraints);
        Ok(ff)
    }
}

/// AM1 heat of formation, gradient, charges and orbital energies of `mol` at
/// its current coordinates.
pub fn single_point(mol: &Molecule, builder: &Am1Builder) -> Result<Am1Result> {
    let h = builder.hamiltonian(mol)?;
    let pos = mol.flat_coords();
    let s = h.solve(&pos, None, &builder.scf)?;
    let mut g = vec![0.0; pos.len()];
    h.gradient(&pos, &s.density, &mut g);
    let mut heat = h.heat(&s);
    if builder.peptide_correction
        && let Some(t) = peptide::correction(mol)
    {
        heat += t.energy_grad(&pos, &mut g);
    }
    let mass: f64 = mol.atoms().iter().map(|a| a.mass()).sum();
    let com = std::array::from_fn(|k| {
        mol.atoms()
            .iter()
            .zip(&mol.coords)
            .map(|(a, x)| a.mass() * x[k])
            .sum::<f64>()
            / mass
    });
    Ok(Am1Result {
        heat_of_formation: heat,
        electronic_energy: s.electronic,
        core_repulsion: s.core,
        gradient: g.as_chunks::<3>().0.to_vec(),
        charges: h.charges(&s.density),
        dipole: h.dipole(&pos, &s.density, com).map(|x| x * DEBYE),
        orbital_energies: s.orbital_energies,
        num_occupied: h.nocc,
        scf_iterations: s.iterations,
    })
}

/// AM1 energy as a force-field term. Keeps the last density as the starting
/// point of the next SCF.
struct Am1Contrib {
    h: Hamiltonian,
    opts: ScfOptions,
    last: Mutex<Option<State>>,
}

#[derive(Clone)]
struct State {
    pos: Vec<f64>,
    heat: f64,
    density: DMatrix<f64>,
}

impl Am1Contrib {
    /// Solution at `pos`; the lock is never held during the calculation.
    fn state(&self, pos: &[f64]) -> Option<State> {
        let last = self.last.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(s) = &last
            && s.pos == pos
        {
            return last;
        }
        let s: Solution = self
            .h
            .solve(pos, last.as_ref().map(|s| &s.density), &self.opts)
            .ok()?;
        let s = State {
            pos: pos.to_vec(),
            heat: self.h.heat(&s),
            density: s.density,
        };
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Some(s.clone());
        Some(s)
    }
}

impl Contrib for Am1Contrib {
    fn energy(&self, pos: &[f64]) -> f64 {
        self.state(pos).map_or(f64::NAN, |s| s.heat)
    }
    fn grad(&self, pos: &[f64], grad: &mut [f64]) {
        self.energy_grad(pos, grad);
    }
    fn energy_grad(&self, pos: &[f64], grad: &mut [f64]) -> f64 {
        match self.state(pos) {
            Some(s) => {
                self.h.gradient(pos, &s.density, grad);
                s.heat
            }
            None => {
                grad.fill(f64::NAN);
                f64::NAN
            }
        }
    }
    fn label(&self) -> &'static str {
        "AM1"
    }
}
