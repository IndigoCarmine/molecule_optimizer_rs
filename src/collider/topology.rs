//! O(N) setup of the collider model: contact radii, distance springs and
//! exclusions, read from the elements, the bonds and the input coordinates
//! only (no atom typing, no ring perception).

use super::{BondRest, ColliderOptions, Periodic};
use crate::core::{Molecule, element};
use crate::error::{Error, Result};
use rayon::prelude::*;

/// Spring kinds (1-2, 1-3 and 1-4 topological neighbors).
pub const KIND_12: u8 = 0;
pub const KIND_13: u8 = 1;
pub const KIND_14: u8 = 2;

/// Per-atom data in the original atom order. All lists are CSR and
/// symmetric (a spring i–j is stored at i and at j).
#[derive(Debug, Clone)]
pub struct Topology {
    pub n: usize,
    /// Contact radius `radius_scale · r_vdw` (Å); two atoms clash when they
    /// are closer than the sum of their contact radii.
    pub radius: Vec<f32>,
    pub spring_off: Vec<u32>,
    pub spring_j: Vec<u32>,
    pub spring_r0: Vec<f32>,
    pub spring_k: Vec<f32>,
    pub spring_kind: Vec<u8>,
    /// Sorted partners that never repel (springs and, optionally, 1-4).
    pub excl_off: Vec<u32>,
    pub excl_j: Vec<u32>,
}

impl Topology {
    pub fn springs_of(&self, i: usize) -> std::ops::Range<usize> {
        self.spring_off[i] as usize..self.spring_off[i + 1] as usize
    }
    pub fn excluded(&self, i: usize) -> &[u32] {
        &self.excl_j[self.excl_off[i] as usize..self.excl_off[i + 1] as usize]
    }
    /// Number of springs of each kind (each counted once).
    pub fn spring_counts(&self) -> [usize; 3] {
        let mut c = [0usize; 3];
        for &k in &self.spring_kind {
            c[k as usize] += 1;
        }
        c.map(|v| v / 2)
    }
}

fn dist(p: [f64; 3], q: [f64; 3], pbc: Option<&Periodic>) -> f64 {
    let mut d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
    if let Some(b) = pbc {
        for k in 0..3 {
            d[k] -= b.len[k] * (d[k] / b.len[k]).round();
        }
    }
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// Topological neighbors of `i` up to depth 3: `(j, depth, middle)` with
/// the smallest depth for each `j`; `middle` is the central atom of a 1-3
/// path (unused otherwise).
fn neighborhood(mol: &Molecule, i: usize, depth: usize, out: &mut Vec<(usize, u8, usize)>) {
    out.clear();
    let push = |out: &mut Vec<(usize, u8, usize)>, j: usize, d: u8, mid: usize| {
        if j == i {
            return;
        }
        if let Some(e) = out.iter_mut().find(|e| e.0 == j) {
            // same depth through another middle atom: keep the smallest
            // index so that both ends of a spring agree on its rest length
            if e.1 == d && mid < e.2 {
                e.2 = mid;
            }
            return;
        }
        out.push((j, d, mid));
    };
    for j in mol.neighbors(i) {
        push(out, j, 1, usize::MAX);
    }
    if depth < 2 {
        return;
    }
    let n1 = out.len();
    for a in 0..n1 {
        let j = out[a].0;
        for k in mol.neighbors(j) {
            push(out, k, 2, j);
        }
    }
    if depth < 3 {
        return;
    }
    let n2 = out.len();
    for a in n1..n2 {
        let j = out[a].0;
        for k in mol.neighbors(j) {
            push(out, k, 3, usize::MAX);
        }
    }
}

fn is_polar_h(mol: &Molecule, i: usize) -> bool {
    mol.atom(i).atomic_num == 1
        && mol
            .neighbors(i)
            .any(|j| matches!(mol.atom(j).atomic_num, 7 | 8 | 16))
}

pub fn build(mol: &Molecule, o: &ColliderOptions, pbc: Option<&Periodic>) -> Result<Topology> {
    let n = mol.num_atoms();
    if mol.coords.len() != n {
        return Err(Error::InvalidArgument("molecule has no coordinates".into()));
    }
    let bad = |v: f64| v.is_nan() || v <= 0.0;
    if bad(o.radius_scale) || bad(o.skin) {
        return Err(Error::InvalidArgument(
            "radius_scale and skin must be positive".into(),
        ));
    }
    let radius: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let r = match o.polar_h_radius {
                Some(rh) if is_polar_h(mol, i) => rh,
                _ => element(mol.atom(i).atomic_num).r_vdw,
            };
            (o.radius_scale * r) as f32
        })
        .collect();

    let ks = [o.k_bond, o.k_angle, o.k_torsion];
    let spring_depth = if o.k_torsion > 0.0 { 3 } else { 2 };
    let excl_depth = if o.exclude_14 { 3 } else { 2 }.max(spring_depth);
    let cov = |a: usize| element(mol.atom(a).atomic_num).r_cov;
    let rest12 = |a: usize, b: usize| match o.bond_rest {
        BondRest::Input => dist(mol.coords[a], mol.coords[b], pbc),
        BondRest::Covalent => cov(a) + cov(b),
    };

    type Spring = (u32, f32, f32, u8);
    let per_atom: Vec<(Vec<Spring>, Vec<u32>)> = (0..n)
        .into_par_iter()
        .map_init(Vec::new, |nb, i| {
            neighborhood(mol, i, excl_depth, nb);
            let mut springs = Vec::new();
            let mut excl = Vec::with_capacity(nb.len());
            for &(j, d, mid) in nb.iter() {
                excl.push(j as u32);
                if d as usize > spring_depth || ks[d as usize - 1] <= 0.0 {
                    continue;
                }
                let r0 = match d {
                    1 => rest12(i, j),
                    2 if o.bond_rest == BondRest::Covalent => {
                        // keep the input angle with the new bond lengths
                        let (a, b) = (rest12(i, mid), rest12(mid, j));
                        let ia = dist(mol.coords[i], mol.coords[mid], pbc);
                        let jb = dist(mol.coords[j], mol.coords[mid], pbc);
                        let ij = dist(mol.coords[i], mol.coords[j], pbc);
                        let c = if ia > 0.0 && jb > 0.0 {
                            ((ia * ia + jb * jb - ij * ij) / (2.0 * ia * jb)).clamp(-1.0, 1.0)
                        } else {
                            0.0
                        };
                        (a * a + b * b - 2.0 * a * b * c).max(0.0).sqrt()
                    }
                    _ => dist(mol.coords[i], mol.coords[j], pbc),
                };
                springs.push((j as u32, r0 as f32, ks[d as usize - 1] as f32, d - 1));
            }
            excl.sort_unstable();
            (springs, excl)
        })
        .collect();

    let mut spring_off = Vec::with_capacity(n + 1);
    let mut excl_off = Vec::with_capacity(n + 1);
    spring_off.push(0u32);
    excl_off.push(0u32);
    let (mut ns, mut ne) = (0usize, 0usize);
    for (s, e) in &per_atom {
        ns += s.len();
        ne += e.len();
        if ns > u32::MAX as usize || ne > u32::MAX as usize {
            return Err(Error::InvalidArgument("system too large".into()));
        }
        spring_off.push(ns as u32);
        excl_off.push(ne as u32);
    }
    let mut spring_j = Vec::with_capacity(ns);
    let mut spring_r0 = Vec::with_capacity(ns);
    let mut spring_k = Vec::with_capacity(ns);
    let mut spring_kind = Vec::with_capacity(ns);
    let mut excl_j = Vec::with_capacity(ne);
    for (s, e) in per_atom {
        for (j, r0, k, kind) in s {
            spring_j.push(j);
            spring_r0.push(r0);
            spring_k.push(k);
            spring_kind.push(kind);
        }
        excl_j.extend_from_slice(&e);
    }
    Ok(Topology {
        n,
        radius,
        spring_off,
        spring_j,
        spring_r0,
        spring_k,
        spring_kind,
        excl_off,
        excl_j,
    })
}
