//! Radius graph (neighbor list) for message-passing potentials.
//!
//! Returns every *directed* edge `sender -> receiver` with
//! `|r_receiver - r_sender + shift| < cutoff`, where `shift` is a lattice
//! vector (zero without a cell). Both directions of a pair are listed and a
//! self edge is listed only through a nonzero lattice shift. This is the
//! graph convention of MACE (`edge_index[0]` = sender, `edge_index[1]` =
//! receiver, `vector = pos[receiver] - pos[sender] + shift`).
//!
//! Edges are sorted by `(sender, receiver, shift)`, so the result does not
//! depend on the binning.

use crate::core::cell::UnitCell;

type V3 = [f64; 3];

/// Directed edges within the cutoff.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NeighborList {
    /// Sender (source) atom of each edge.
    pub senders: Vec<usize>,
    /// Receiver (target) atom of each edge.
    pub receivers: Vec<usize>,
    /// Cartesian lattice shift of each edge (Å); zero without a cell.
    pub shifts: Vec<V3>,
    /// Integer lattice shift of each edge (`shift = n · cell`).
    pub unit_shifts: Vec<[i32; 3]>,
}

impl NeighborList {
    /// Number of directed edges.
    pub fn len(&self) -> usize {
        self.senders.len()
    }

    pub fn is_empty(&self) -> bool {
        self.senders.is_empty()
    }

    fn push(&mut self, i: usize, j: usize, shift: V3, n: [i32; 3]) {
        self.senders.push(i);
        self.receivers.push(j);
        self.shifts.push(shift);
        self.unit_shifts.push(n);
    }

    fn sort(&mut self) {
        let mut idx: Vec<usize> = (0..self.len()).collect();
        idx.sort_by_key(|&e| (self.senders[e], self.receivers[e], self.unit_shifts[e]));
        let take = |v: &Vec<usize>| idx.iter().map(|&e| v[e]).collect::<Vec<_>>();
        let senders = take(&self.senders);
        let receivers = take(&self.receivers);
        self.shifts = idx.iter().map(|&e| self.shifts[e]).collect();
        self.unit_shifts = idx.iter().map(|&e| self.unit_shifts[e]).collect();
        self.senders = senders;
        self.receivers = receivers;
    }
}

/// Below this many atoms the non-periodic list is built from all pairs.
const ALL_PAIRS_MAX: usize = 64;

/// Builds the neighbor list of the flat coordinates `pos` (`[x0,y0,z0,...]`,
/// Å). With `cell`, positions need not be wrapped into the cell.
pub fn neighbor_list(pos: &[f64], cutoff: f64, cell: Option<&UnitCell>) -> NeighborList {
    assert!(
        pos.len().is_multiple_of(3),
        "pos must hold 3 coordinates per atom"
    );
    assert!(
        cutoff > 0.0 && cutoff.is_finite(),
        "cutoff must be positive"
    );
    let n = pos.len() / 3;
    let p = |i: usize| [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]];
    let mut nl = NeighborList::default();
    match cell {
        None if n <= ALL_PAIRS_MAX => {
            let rc2 = cutoff * cutoff;
            for i in 0..n {
                for j in 0..n {
                    if i != j && dist2(p(i), p(j)) < rc2 {
                        nl.push(i, j, [0.0; 3], [0; 3]);
                    }
                }
            }
        }
        None => cell_list(n, &p, cutoff, &mut nl),
        Some(cell) => periodic(n, &p, cutoff, cell, &mut nl),
    }
    nl.sort();
    nl
}

fn dist2(a: V3, b: V3) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

/// Non-periodic binning into cubes of edge `cutoff`.
fn cell_list(n: usize, p: &dyn Fn(usize) -> V3, cutoff: f64, nl: &mut NeighborList) {
    let rc2 = cutoff * cutoff;
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for i in 0..n {
        let r = p(i);
        for k in 0..3 {
            lo[k] = lo[k].min(r[k]);
            hi[k] = hi[k].max(r[k]);
        }
    }
    let dims: [usize; 3] =
        std::array::from_fn(|k| (((hi[k] - lo[k]) / cutoff).floor() as usize + 1).max(1));
    let bin_of = |r: V3| -> [usize; 3] {
        std::array::from_fn(|k| (((r[k] - lo[k]) / cutoff).floor() as usize).min(dims[k] - 1))
    };
    let flat = |b: [usize; 3]| (b[0] * dims[1] + b[1]) * dims[2] + b[2];
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); dims[0] * dims[1] * dims[2]];
    for i in 0..n {
        bins[flat(bin_of(p(i)))].push(i);
    }
    for i in 0..n {
        let b = bin_of(p(i));
        for dx in -1i64..=1 {
            for dy in -1i64..=1 {
                for dz in -1i64..=1 {
                    let nb = [b[0] as i64 + dx, b[1] as i64 + dy, b[2] as i64 + dz];
                    if (0..3).any(|k| nb[k] < 0 || nb[k] >= dims[k] as i64) {
                        continue;
                    }
                    for &j in &bins[flat([nb[0] as usize, nb[1] as usize, nb[2] as usize])] {
                        if i != j && dist2(p(i), p(j)) < rc2 {
                            nl.push(i, j, [0.0; 3], [0; 3]);
                        }
                    }
                }
            }
        }
    }
}

/// Periodic list over all lattice images that can lie within the cutoff.
///
/// Positions are wrapped (`r = w + o·cell`, `w` inside the cell); pairs are
/// searched between wrapped positions over images `m` with
/// `|m_k| <= ceil(cutoff / width_k)`, and the shift reported for the raw
/// positions is `(m + o_sender - o_receiver)·cell`.
fn periodic(
    n: usize,
    p: &dyn Fn(usize) -> V3,
    cutoff: f64,
    cell: &UnitCell,
    nl: &mut NeighborList,
) {
    let rc2 = cutoff * cutoff;
    let v = cell.vectors();
    let widths = cell.perpendicular_widths();
    let m_max: [i32; 3] = std::array::from_fn(|k| (cutoff / widths[k]).ceil() as i32);
    let lattice = |m: [i32; 3]| -> V3 {
        std::array::from_fn(|c| {
            m[0] as f64 * v[0][c] + m[1] as f64 * v[1][c] + m[2] as f64 * v[2][c]
        })
    };
    let mut wrapped = Vec::with_capacity(n);
    let mut offsets = Vec::with_capacity(n);
    for i in 0..n {
        let s = cell.to_fractional(p(i));
        let o: [i32; 3] = std::array::from_fn(|k| s[k].floor() as i32);
        let w = cell.to_cartesian(std::array::from_fn(|k| s[k] - o[k] as f64));
        wrapped.push(w);
        offsets.push(o);
    }
    for mx in -m_max[0]..=m_max[0] {
        for my in -m_max[1]..=m_max[1] {
            for mz in -m_max[2]..=m_max[2] {
                let m = [mx, my, mz];
                let t = lattice(m);
                for i in 0..n {
                    let wi = wrapped[i];
                    for j in 0..n {
                        if i == j && m == [0, 0, 0] {
                            continue;
                        }
                        let wj = wrapped[j];
                        let r = [wj[0] + t[0], wj[1] + t[1], wj[2] + t[2]];
                        if dist2(wi, r) < rc2 {
                            // p(j) - p(i) + shift == r - wi  <=>  shift = (m - o_j + o_i)·cell
                            let u: [i32; 3] =
                                std::array::from_fn(|k| m[k] - offsets[j][k] + offsets[i][k]);
                            nl.push(i, j, lattice(u), u);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn random_pos(n: usize, box_len: f64, seed: u64) -> Vec<f64> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..3 * n)
            .map(|_| rng.gen_range(0.0..1.0) * box_len - 0.3 * box_len)
            .collect()
    }

    fn brute(pos: &[f64], rc: f64, cell: Option<&UnitCell>, m: i32) -> NeighborList {
        let n = pos.len() / 3;
        let mut nl = NeighborList::default();
        let v = cell.map(|c| c.vectors());
        let range = if cell.is_some() { -m..=m } else { 0..=0 };
        for i in 0..n {
            for j in 0..n {
                for a in range.clone() {
                    for b in range.clone() {
                        for c in range.clone() {
                            if i == j && (a, b, c) == (0, 0, 0) {
                                continue;
                            }
                            let s: V3 = match v {
                                Some(v) => std::array::from_fn(|k| {
                                    a as f64 * v[0][k] + b as f64 * v[1][k] + c as f64 * v[2][k]
                                }),
                                None => [0.0; 3],
                            };
                            let d: V3 =
                                std::array::from_fn(|k| pos[3 * j + k] - pos[3 * i + k] + s[k]);
                            if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < rc * rc {
                                nl.push(i, j, s, [a, b, c]);
                            }
                        }
                    }
                }
            }
        }
        nl.sort();
        nl
    }

    fn assert_same(a: &NeighborList, b: &NeighborList) {
        assert_eq!(a.senders, b.senders);
        assert_eq!(a.receivers, b.receivers);
        assert_eq!(a.unit_shifts, b.unit_shifts);
        for (s, t) in a.shifts.iter().zip(&b.shifts) {
            for k in 0..3 {
                assert!((s[k] - t[k]).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn all_pairs_matches_brute_force() {
        let pos = random_pos(40, 8.0, 1);
        assert_same(&neighbor_list(&pos, 3.0, None), &brute(&pos, 3.0, None, 0));
    }

    #[test]
    fn cell_list_matches_brute_force() {
        let pos = random_pos(300, 20.0, 2);
        let nl = neighbor_list(&pos, 4.5, None);
        assert!(nl.len() > 300);
        assert_same(&nl, &brute(&pos, 4.5, None, 0));
    }

    #[test]
    fn edges_are_symmetric() {
        let pos = random_pos(120, 12.0, 3);
        let nl = neighbor_list(&pos, 5.0, None);
        let set: std::collections::HashSet<(usize, usize)> = nl
            .senders
            .iter()
            .copied()
            .zip(nl.receivers.iter().copied())
            .collect();
        for (&i, &j) in nl.senders.iter().zip(&nl.receivers) {
            assert!(set.contains(&(j, i)));
        }
    }

    #[test]
    fn periodic_orthorhombic_matches_brute_force() {
        let cell = UnitCell::orthorhombic(7.0, 8.0, 9.0).unwrap();
        // unwrapped positions (some outside the cell)
        let pos = random_pos(30, 10.0, 4);
        let nl = neighbor_list(&pos, 4.0, Some(&cell));
        assert_same(&nl, &brute(&pos, 4.0, Some(&cell), 3));
    }

    #[test]
    fn periodic_triclinic_small_cell_matches_brute_force() {
        // cutoff larger than the cell: self images appear
        let cell = UnitCell::from_parameters(4.0, 4.5, 5.0, 80.0, 95.0, 110.0).unwrap();
        let pos = random_pos(6, 5.0, 5);
        let nl = neighbor_list(&pos, 5.5, Some(&cell));
        assert!(nl.senders.iter().zip(&nl.receivers).any(|(i, j)| i == j));
        assert_same(&nl, &brute(&pos, 5.5, Some(&cell), 5));
    }
}
