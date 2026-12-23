//! AM1-BCC: bond charge corrections on top of AM1 charges.
//!
//! A. Jakalian, B. L. Bush, D. B. Jack, C. I. Bayly, *J. Comput. Chem.* **21**,
//! 132 (2000); A. Jakalian, D. B. Jack, C. I. Bayly, *J. Comput. Chem.* **23**,
//! 1623 (2002). The values, the definitions of the atom types and the
//! aromaticity model follow openff-recharge (MIT, Copyright (c) 2020 Simon
//! Boothroyd, see `LICENSE-OPENFF-RECHARGE.txt`). Where the two programs
//! differ and antechamber's choice has complete parameters, the behavior of
//! antechamber is followed, because GAFF is mostly used with it.

use super::{Am1Builder, single_point};
use crate::calc::{self, OptimizeOptions};
use crate::core::{BondOrder, Molecule};
use crate::error::{Error, Result};
use crate::optim::{MinimizeOptions, MinimizeStatus};
use crate::perception::{kekulized_copy, rings::RingInfo};
use std::collections::HashMap;
use std::sync::LazyLock;

/// (atom type, bond type, atom type) -> correction of the first atom
static TABLE: LazyLock<HashMap<(u8, u8, u8), f64>> = LazyLock::new(|| {
    let mut t = HashMap::new();
    for l in include_str!("../data/mopac/bcc.tsv")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let f: Vec<&str> = l.split('\t').collect();
        let n = |k: usize| f[k].parse::<u8>().expect("bcc.tsv");
        t.insert((n(0), n(1), n(2)), f[3].parse().expect("bcc.tsv"));
    }
    t
});

const SINGLE: u8 = 1;
const DOUBLE: u8 = 2;
const TRIPLE: u8 = 3;
const DATIVE: u8 = 6;
const AROMATIC: u8 = 7;
const DELOCALIZED: u8 = 9;

/// AM1-BCC charges for GAFF: optimizes a copy of the molecule with AM1,
/// averages the charges over topologically equivalent atoms and adds the bond
/// charge corrections.
///
/// The conformer matters: the optimization starts from the given coordinates.
/// The charges sum up to the charge of the molecule, unrounded.
///
/// ```
/// use molecule_optimizer_rs::{io, mopac, ff::gaff::GaffBuilder};
///
/// # fn main() -> molecule_optimizer_rs::Result<()> {
/// let mol = io::read_file("examples/data/butane.mol")?.remove(0);
/// let charges = mopac::am1_bcc_charges(&mol, &Default::default())?;
/// let gaff = GaffBuilder::default().with_charges(charges);
/// # Ok(())
/// # }
/// ```
pub fn am1_bcc_charges(mol: &Molecule, builder: &Am1Builder) -> Result<Vec<f64>> {
    // fails early if a correction is missing
    let bcc = bond_charge_corrections(mol)?;
    let opts = OptimizeOptions {
        minimize: MinimizeOptions::mopac(),
        ..Default::default()
    };
    let r = calc::optimize::optimize(mol, builder, &opts)?;
    if r.status != MinimizeStatus::Converged {
        return Err(Error::InvalidArgument(format!(
            "AM1 optimization did not converge: {:?}",
            r.status
        )));
    }
    let mut m = mol.clone();
    m.coords = r.coords;
    let mut q = single_point(&m, builder)?.charges;
    average_equivalent(mol, &mut q);
    Ok(q.iter().zip(&bcc).map(|(q, b)| q + b).collect())
}

/// The bond charge corrections of every atom in e (their sum is zero), for
/// AM1 charges computed elsewhere.
///
/// Needs explicit hydrogens and bond orders. Fails if the method has no
/// parameters for an atom or a bond.
pub fn bond_charge_corrections(mol: &Molecule) -> Result<Vec<f64>> {
    let t = Typing::new(mol)?;
    let mut q = vec![0.0; mol.num_atoms()];
    for (b, bond) in t.mol.bonds().iter().enumerate() {
        let v = t.correction(b)?;
        q[bond.begin] += v;
        q[bond.end] -= v;
    }
    // resonance forms of equivalent atoms (carboxylate, amidinium, ...)
    average_equivalent(mol, &mut q);
    Ok(q)
}

/// Replaces the values of topologically equivalent atoms (bond orders and
/// formal charges ignored) by their mean.
fn average_equivalent(mol: &Molecule, q: &mut [f64]) {
    let class = equivalence_classes(mol);
    let mut sum = vec![(0.0, 0.0); q.len()];
    for (c, x) in class.iter().zip(q.iter()) {
        sum[*c].0 += x;
        sum[*c].1 += 1.0;
    }
    for (c, x) in class.iter().zip(q.iter_mut()) {
        *x = sum[*c].0 / sum[*c].1;
    }
}

/// Color refinement starting from the elements.
fn equivalence_classes(mol: &Molecule) -> Vec<usize> {
    let mut class: Vec<usize> = mol.atoms().iter().map(|a| a.atomic_num as usize).collect();
    let mut num = 0;
    loop {
        let keys: Vec<(usize, Vec<usize>)> = (0..class.len())
            .map(|i| {
                let mut n: Vec<usize> = mol.neighbors(i).map(|j| class[j]).collect();
                n.sort_unstable();
                (class[i], n)
            })
            .collect();
        let mut sorted: Vec<_> = keys.iter().collect();
        sorted.sort_unstable();
        sorted.dedup();
        class = keys
            .iter()
            .map(|k| sorted.binary_search(&k).expect("own key"))
            .collect();
        if sorted.len() == num {
            return class;
        }
        num = sorted.len();
    }
}

struct Typing {
    /// kekulized
    mol: Molecule,
    rings: RingInfo,
    aromatic: Vec<bool>,
    aromatic_bond: Vec<bool>,
    /// atoms of aromatic five-membered rings
    ar5: Vec<bool>,
    types: Vec<u8>,
}

impl Typing {
    fn new(mol: &Molecule) -> Result<Typing> {
        if mol.has_hidden_hydrogens() {
            return Err(Error::InvalidArgument(
                "AM1-BCC needs all hydrogens as explicit atoms".into(),
            ));
        }
        let mol = kekulized_copy(mol)?;
        let n = mol.num_atoms();
        let mut t = Typing {
            rings: RingInfo::compute(&mol),
            aromatic: vec![false; n],
            aromatic_bond: vec![false; mol.num_bonds()],
            ar5: vec![false; n],
            types: Vec::new(),
            mol,
        };
        t.perceive_aromaticity();
        t.types = (0..n).map(|i| t.atom_type(i)).collect::<Result<_>>()?;
        Ok(t)
    }

    fn x(&self, i: usize) -> usize {
        self.mol.degree(i)
    }

    fn charge(&self, i: usize) -> i8 {
        self.mol.atom(i).formal_charge
    }

    fn z(&self, i: usize) -> u8 {
        self.mol.atom(i).atomic_num
    }

    /// Neighbor bound by a double bond that is not aromatic, with one of the
    /// given elements.
    fn double_to(&self, i: usize, z: &[u8]) -> Option<usize> {
        self.mol.atom_bonds(i).iter().find_map(|&(j, b)| {
            (self.mol.bond(b).order == BondOrder::Double
                && !self.aromatic_bond[b]
                && z.contains(&self.z(j)))
            .then_some(j)
        })
    }

    /// The aromaticity model of the 2002 paper.
    fn perceive_aromaticity(&mut self) {
        // sp2 atoms that contribute one electron
        let one = |t: &Typing, i: usize| {
            matches!(
                (t.z(i), t.x(i), t.charge(i)),
                (6, 3, _) | (7 | 15, 2, _) | (7 | 15, 3, 1) | (8 | 16, 2, 1)
            )
        };
        // atoms that contribute a lone pair
        let pair = |t: &Typing, i: usize| {
            matches!(
                (t.z(i), t.x(i), t.charge(i)),
                (6 | 7, 2, -1) | (8 | 16, 2, 0) | (7 | 15, 3, 0)
            )
        };
        let rings: Vec<(Vec<usize>, Vec<usize>)> = self
            .rings
            .atom_rings
            .iter()
            .cloned()
            .zip(self.rings.bond_rings.iter().cloned())
            .collect();
        let double = |t: &Typing, b: usize| t.mol.bond(b).order == BondOrder::Double;
        // atoms of aromatic rings of six and seven atoms
        let mut ar6 = vec![false; self.mol.num_atoms()];
        let mut done = vec![false; rings.len()];
        loop {
            let mut changed = false;
            for (r, (atoms, bonds)) in rings.iter().enumerate() {
                if done[r] || atoms.len() != 6 || !atoms.iter().all(|&i| one(self, i)) {
                    continue;
                }
                // atoms without a double bond in this ring have to belong to
                // another aromatic ring of six atoms
                let mut covered = [false; 6];
                for k in 0..6 {
                    if double(self, bonds[k]) {
                        covered[k] = true;
                        covered[(k + 1) % 6] = true;
                    }
                }
                if covered.iter().any(|c| *c) && (0..6).all(|k| covered[k] || ar6[atoms[k]]) {
                    done[r] = true;
                    changed = true;
                    atoms.iter().for_each(|&i| ar6[i] = true);
                    self.set_aromatic(atoms, bonds);
                }
            }
            if !changed {
                break;
            }
        }
        for (atoms, bonds) in rings.iter().filter(|(a, _)| a.len() == 7) {
            // tropylium
            let cation = |&i: &usize| self.z(i) == 6 && self.charge(i) == 1;
            if atoms.iter().any(cation)
                && atoms.iter().all(|&i| one(self, i))
                && bonds.iter().filter(|&&b| double(self, b)).count() == 3
            {
                atoms.iter().for_each(|&i| ar6[i] = true);
                self.set_aromatic(atoms, bonds);
            }
        }
        for (atoms, bonds) in rings.iter().filter(|(a, _)| a.len() == 5) {
            let aromatic = (0..5).any(|s| {
                let (a, b) = (|k: usize| atoms[(s + k) % 5], |k: usize| bonds[(s + k) % 5]);
                let pi = |k: usize| double(self, b(k)) || ar6[a(k)] && ar6[a(k + 1)];
                pair(self, a(0)) && (1..5).all(|k| one(self, a(k))) && pi(1) && pi(3)
            });
            if aromatic {
                atoms.iter().for_each(|&i| self.ar5[i] = true);
                // a ring fused to an aromatic ring of six atoms (indole) keeps
                // its single and double bonds, as in antechamber
                if !atoms.iter().any(|&i| ar6[i]) {
                    self.set_aromatic(atoms, bonds);
                }
            }
        }
    }

    fn set_aromatic(&mut self, atoms: &[usize], bonds: &[usize]) {
        atoms.iter().for_each(|&i| self.aromatic[i] = true);
        bonds.iter().for_each(|&b| self.aromatic_bond[b] = true);
    }

    fn atom_type(&self, i: usize) -> Result<u8> {
        let (x, charge) = (self.x(i), self.charge(i));
        let t = match (self.z(i), x) {
            (6, 4) => 11,
            (6, 1 | 2) => 15,
            (6, 3) if self.aromatic[i] => {
                let lone_pair = |&(j, b): &(usize, usize)| {
                    self.aromatic_bond[b] && matches!(self.z(j), 7 | 8) && self.x(j) == 2
                };
                if self.mol.atom_bonds(i).iter().any(lone_pair) {
                    17
                } else {
                    16
                }
            }
            (6, 3) if self.double_to(i, &[6]).is_some() => 12,
            (6, 3) if self.double_to(i, &[7, 15]).is_some() => 13,
            (6, 3) if self.double_to(i, &[8, 16]).is_some() => 14,
            (7, 3) if self.ar5[i] || charge == 1 || self.is_nitro(i) || self.is_amidinium_n(i) => {
                23
            }
            (7, 2 | 3) if (x == 3 || charge == -1) && !self.ar5[i] => {
                let acyl = |j: usize| {
                    self.z(j) == 6
                        && self.x(j) == 3
                        && !self.aromatic[j]
                        && self.double_to(j, &[8, 16]).is_some()
                };
                if self.mol.neighbors(i).any(acyl) {
                    22
                } else {
                    21
                }
            }
            (7, 4) => 21,
            (7, 1) => 25,
            (7, 2) if charge == 1 && !self.aromatic[i] => 25,
            (7, 2) => 24,
            (8, 1 | 2) => 31,
            (14, 4) => 61,
            (15, 3 | 4) if self.double_to(i, &[6, 7, 8, 15, 16]).is_some() || x == 4 => 42,
            (15, 2 | 3) => 41,
            (16, 4) => 53,
            (16, 3) => 52,
            (16, 1 | 2) => 51,
            (9, 1) => 71,
            (17, 1) => 72,
            (35, 1) => 73,
            (53, 1) => 74,
            (1, 1) => 91,
            _ => {
                return Err(self.missing(format!(
                    "atom {i} ({}, {x} neighbors)",
                    self.mol.atom(i).symbol()
                )));
            }
        };
        Ok(t)
    }

    fn missing(&self, what: String) -> Error {
        Error::MissingParameters(format!("AM1-BCC has no parameters for {what}"))
    }

    /// N bound to two terminal O
    fn is_nitro(&self, i: usize) -> bool {
        self.z(i) == 7 && self.x(i) == 3 && self.terminal_chalcogens(i) == 2
    }

    /// N bound to C=N+ (amidinium, guanidinium)
    fn is_amidinium_n(&self, i: usize) -> bool {
        self.mol.neighbors(i).any(|c| {
            self.z(c) == 6
                && self.x(c) == 3
                && self
                    .double_to(c, &[7])
                    .is_some_and(|n| self.charge(n) == 1 && self.x(n) == 3)
        })
    }

    fn terminal_chalcogens(&self, i: usize) -> usize {
        self.mol
            .neighbors(i)
            .filter(|&j| matches!(self.z(j), 8 | 16) && self.x(j) == 1)
            .count()
    }

    /// Bond of a terminal O or S (`o`) to `i`.
    fn terminal_bond(&self, i: usize, o: usize, order: BondOrder) -> u8 {
        let anion =
            |j: usize| matches!(self.z(j), 8 | 16) && self.x(j) == 1 && self.charge(j) == -1;
        match self.z(i) {
            7 if self.is_nitro(i) => DELOCALIZED,
            7 if self.charge(o) == -1 => DATIVE,
            6 if self.mol.neighbors(i).any(anion) => DELOCALIZED,
            // charge-separated forms like S+-O- count as double bonds
            15 | 16 => {
                let anions = self.mol.neighbors(i).filter(|&j| anion(j)).count() as i32;
                if anions > self.charge(i) as i32 {
                    DELOCALIZED
                } else {
                    DOUBLE
                }
            }
            _ if order == BondOrder::Double => DOUBLE,
            _ => SINGLE,
        }
    }

    fn correction(&self, b: usize) -> Result<f64> {
        let bond = self.mol.bond(b);
        let (i, j) = (bond.begin, bond.end);
        let terminal = |k: usize| matches!(self.z(k), 8 | 16) && self.x(k) == 1;
        let kind = if self.aromatic_bond[b] {
            AROMATIC
        } else if terminal(j) {
            self.terminal_bond(i, j, bond.order)
        } else if terminal(i) {
            self.terminal_bond(j, i, bond.order)
        } else {
            match bond.order {
                BondOrder::Single => SINGLE,
                BondOrder::Double => DOUBLE,
                BondOrder::Triple => TRIPLE,
                _ => return Err(self.missing(format!("the order of the bond {i}-{j}"))),
            }
        };
        let (mut a, mut c) = (self.types[i], self.types[j]);
        if kind == DOUBLE && a == 14 && c == 31 {
            c = self.carbonyl_o(i);
        } else if kind == DOUBLE && c == 14 && a == 31 {
            a = self.carbonyl_o(j);
        }
        let get = |a, k, c| {
            TABLE
                .get(&(a, k, c))
                .copied()
                .or_else(|| TABLE.get(&(c, k, a)).map(|v| -v))
        };
        get(a, kind, c)
            // both aromatic bond types have the same corrections
            .or_else(|| {
                if kind == AROMATIC {
                    get(a, AROMATIC + 1, c)
                } else {
                    None
                }
            })
            .or_else(|| (a == c).then_some(0.0))
            .ok_or_else(|| self.missing(format!("the bond {i}-{j} ({a:02}{kind:02}{c:02})")))
    }

    /// Type of the O in C=O: lactone or lactam, ester or acid, other.
    fn carbonyl_o(&self, c: usize) -> u8 {
        let bonds = self.mol.atom_bonds(c);
        if bonds
            .iter()
            .any(|&(j, b)| self.rings.is_bond_in_ring(b) && matches!(self.z(j), 7 | 8))
        {
            33
        } else if bonds.iter().any(|&(j, _)| self.z(j) == 8 && self.x(j) == 2) {
            32
        } else {
            31
        }
    }
}
