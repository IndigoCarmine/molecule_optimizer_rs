//! Broad phase: uniform cell grid, counting sort and a buffered (Verlet)
//! neighbor list.
//!
//! Atoms are binned into cells of edge `max contact distance + skin` and
//! sorted by cell (a stable counting sort, O(N)), so that atoms close in
//! space are close in memory. Every atom then gets the list of all
//! non-excluded atoms in the 27 surrounding cells that are closer than
//! their contact distance plus the skin. The list is "full" (each pair is
//! stored at both atoms): the kernel gathers the force on each atom from
//! its own list, so atoms can be processed in parallel without write
//! conflicts and with a result independent of the thread count.

use super::Periodic;
use super::topology::Topology;
use rayon::prelude::*;

/// Atoms per parallel task when building the list.
const BUILD_CHUNK: usize = 2048;

/// `1.5 · 2²³`: adding and subtracting it rounds an `f32` with
/// `|t| < 2²²` to the nearest integer without a library call.
const MAGIC: f32 = 12_582_912.0;

/// Minimum-image component (`P` = periodic).
#[inline(always)]
pub fn min_image<const P: bool>(d: f32, len: f32, inv: f32) -> f32 {
    if P {
        let t = d * inv;
        d - len * ((t + MAGIC) - MAGIC)
    } else {
        d
    }
}

/// Neighbor list and spatial order (all indices are sorted positions
/// unless stated otherwise).
#[derive(Debug, Default)]
pub struct List {
    /// Sorted position → original atom index.
    pub order: Vec<u32>,
    /// Original atom index → sorted position.
    pub rank: Vec<u32>,
    /// Contact radius per sorted atom.
    pub r: Vec<f32>,
    pub nb_off: Vec<u32>,
    pub nb_j: Vec<u32>,
    pub sp_off: Vec<u32>,
    pub sp_j: Vec<u32>,
    pub sp_r0: Vec<f32>,
    pub sp_k: Vec<f32>,
    /// Sorted coordinates at the last build (for the displacement test).
    pub ref_x: Vec<f32>,
    pub ref_y: Vec<f32>,
    pub ref_z: Vec<f32>,
    /// Number of builds so far.
    pub builds: usize,
    /// Grid dimensions of the last build.
    pub dims: [usize; 3],
}

impl List {
    pub fn is_built(&self) -> bool {
        self.builds > 0
    }
    pub fn num_pairs(&self) -> usize {
        self.nb_j.len() / 2
    }
}

/// Sorted f32 coordinates `x, y, z` of `pos` (original order, flat f64)
/// in the order of `order`.
pub fn gather(pos: &[f64], order: &[u32], x: &mut Vec<f32>, y: &mut Vec<f32>, z: &mut Vec<f32>) {
    let n = order.len();
    x.resize(n, 0.0);
    y.resize(n, 0.0);
    z.resize(n, 0.0);
    const C: usize = 4096;
    x.par_chunks_mut(C)
        .zip(y.par_chunks_mut(C))
        .zip(z.par_chunks_mut(C))
        .zip(order.par_chunks(C))
        .for_each(|(((x, y), z), o)| {
            for (k, &a) in o.iter().enumerate() {
                let a = 3 * a as usize;
                x[k] = pos[a] as f32;
                y[k] = pos[a + 1] as f32;
                z[k] = pos[a + 2] as f32;
            }
        });
}

/// Largest squared displacement between the current and the reference
/// sorted coordinates.
pub fn max_displacement2<const P: bool>(
    list: &List,
    x: &[f32],
    y: &[f32],
    z: &[f32],
    pbc: &Periodic,
) -> f32 {
    let (l, inv) = (pbc.len_f32(), pbc.inv_f32());
    const C: usize = 4096;
    (0..x.len().div_ceil(C))
        .into_par_iter()
        .map(|c| {
            let r = c * C..((c + 1) * C).min(x.len());
            let mut m = 0.0f32;
            for i in r {
                let dx = min_image::<P>(x[i] - list.ref_x[i], l[0], inv[0]);
                let dy = min_image::<P>(y[i] - list.ref_y[i], l[1], inv[1]);
                let dz = min_image::<P>(z[i] - list.ref_z[i], l[2], inv[2]);
                m = m.max(dx * dx + dy * dy + dz * dz);
            }
            m
        })
        .reduce(|| 0.0, f32::max)
}

/// Rebuilds the spatial order and the neighbor list for the coordinates
/// `pos` (original order, flat f64), and fills `x, y, z` with the sorted
/// f32 coordinates.
#[allow(clippy::too_many_arguments)]
pub fn build<const P: bool>(
    pos: &[f64],
    topo: &Topology,
    skin: f32,
    max_r: f32,
    pbc: &Periodic,
    list: &mut List,
    x: &mut Vec<f32>,
    y: &mut Vec<f32>,
    z: &mut Vec<f32>,
) {
    let n = topo.n;
    let cs = (2.0 * max_r as f64 + skin as f64).max(0.5);

    // --- cell of every atom -------------------------------------------
    let (dims, lo, width) = if P {
        let dims = pbc.len.map(|l| ((l / cs).floor() as usize).max(1));
        let width = [0, 1, 2].map(|k| pbc.len[k] / dims[k] as f64);
        (dims, [0.0; 3], width)
    } else {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in pos.as_chunks::<3>().0 {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let mut cs = cs;
        let mut dims = [0, 1, 2].map(|k| ((hi[k] - lo[k]) / cs).floor() as usize + 1);
        // sparse systems: keep the number of cells O(N)
        let cap = 4 * n + 64;
        let total = dims[0] as f64 * dims[1] as f64 * dims[2] as f64;
        if total > cap as f64 {
            cs *= (total / cap as f64).cbrt() * 1.01;
            dims = [0, 1, 2].map(|k| ((hi[k] - lo[k]) / cs).floor() as usize + 1);
        }
        (dims, lo, [cs; 3])
    };
    let cell_coord = |p: &[f64]| -> [u32; 3] {
        [0, 1, 2].map(|k| {
            let v = if P {
                let l = pbc.len[k];
                p[k] - l * (p[k] / l).floor()
            } else {
                p[k] - lo[k]
            };
            ((v / width[k]).max(0.0) as usize).min(dims[k] - 1) as u32
        })
    };
    let flat = |c: [u32; 3]| (c[0] as usize * dims[1] + c[1] as usize) * dims[2] + c[2] as usize;
    let coords: Vec<[u32; 3]> = pos.par_chunks_exact(3).map(cell_coord).collect();
    let ncells = dims[0] * dims[1] * dims[2];

    // --- stable counting sort ------------------------------------------
    let mut start = vec![0u32; ncells + 1];
    for c in &coords {
        start[flat(*c) + 1] += 1;
    }
    for k in 0..ncells {
        start[k + 1] += start[k];
    }
    list.order.resize(n, 0);
    {
        let mut fill = start.clone();
        for (a, c) in coords.iter().enumerate() {
            let f = flat(*c);
            list.order[fill[f] as usize] = a as u32;
            fill[f] += 1;
        }
    }
    list.rank.resize(n, 0);
    for (s, &a) in list.order.iter().enumerate() {
        list.rank[a as usize] = s as u32;
    }
    let order = &list.order;
    let rank = &list.rank;
    list.r.clear();
    list.r
        .extend(order.iter().map(|&a| topo.radius[a as usize]));
    gather(pos, order, x, y, z);
    let (x, y, z): (&[f32], &[f32], &[f32]) = (x, y, z);
    let r = &list.r;
    let (l, inv) = (pbc.len_f32(), pbc.inv_f32());

    // --- neighbor search ------------------------------------------------
    let chunks: Vec<(Vec<u32>, Vec<u32>)> = (0..n.div_ceil(BUILD_CHUNK))
        .into_par_iter()
        .map(|c| {
            let range = c * BUILD_CHUNK..((c + 1) * BUILD_CHUNK).min(n);
            let mut counts = Vec::with_capacity(range.len());
            let mut js = Vec::new();
            let mut cells: Vec<usize> = Vec::with_capacity(27);
            for i in range {
                let before = js.len();
                let oi = order[i] as usize;
                let cc = coords[oi];
                cells.clear();
                for dx in -1i64..=1 {
                    for dy in -1i64..=1 {
                        for dz in -1i64..=1 {
                            let mut q = [0u32; 3];
                            let mut ok = true;
                            for (k, d) in [dx, dy, dz].into_iter().enumerate() {
                                let v = cc[k] as i64 + d;
                                let m = dims[k] as i64;
                                q[k] = if P {
                                    v.rem_euclid(m) as u32
                                } else if v < 0 || v >= m {
                                    ok = false;
                                    0
                                } else {
                                    v as u32
                                };
                            }
                            if ok {
                                cells.push(flat(q));
                            }
                        }
                    }
                }
                if P {
                    // fewer than 3 cells along an axis: the same cell can
                    // appear several times
                    cells.sort_unstable();
                    cells.dedup();
                }
                let excl = topo.excluded(oi);
                let (xi, yi, zi, ri) = (x[i], y[i], z[i], r[i]);
                for &cell in &cells {
                    for j in start[cell] as usize..start[cell + 1] as usize {
                        if j == i {
                            continue;
                        }
                        let ddx = min_image::<P>(xi - x[j], l[0], inv[0]);
                        let ddy = min_image::<P>(yi - y[j], l[1], inv[1]);
                        let ddz = min_image::<P>(zi - z[j], l[2], inv[2]);
                        let rc = ri + r[j] + skin;
                        if ddx * ddx + ddy * ddy + ddz * ddz >= rc * rc {
                            continue;
                        }
                        if excl.binary_search(&order[j]).is_ok() {
                            continue;
                        }
                        js.push(j as u32);
                    }
                }
                counts.push((js.len() - before) as u32);
            }
            (counts, js)
        })
        .collect();
    list.nb_off.clear();
    list.nb_off.reserve(n + 1);
    list.nb_off.push(0);
    let mut acc = 0u32;
    for (counts, _) in &chunks {
        for &c in counts {
            acc += c;
            list.nb_off.push(acc);
        }
    }
    list.nb_j.clear();
    list.nb_j.reserve(acc as usize);
    for (_, js) in &chunks {
        list.nb_j.extend_from_slice(js);
    }

    // --- springs in sorted order ----------------------------------------
    list.sp_off.clear();
    list.sp_off.reserve(n + 1);
    list.sp_off.push(0);
    let mut acc = 0u32;
    for &a in order {
        acc += topo.spring_off[a as usize + 1] - topo.spring_off[a as usize];
        list.sp_off.push(acc);
    }
    let ns = acc as usize;
    list.sp_j.resize(ns, 0);
    list.sp_r0.resize(ns, 0.0);
    list.sp_k.resize(ns, 0.0);
    for (s, &a) in order.iter().enumerate() {
        let dst = list.sp_off[s] as usize;
        for (k, p) in topo.springs_of(a as usize).enumerate() {
            list.sp_j[dst + k] = rank[topo.spring_j[p] as usize];
            list.sp_r0[dst + k] = topo.spring_r0[p];
            list.sp_k[dst + k] = topo.spring_k[p];
        }
    }

    list.ref_x.clear();
    list.ref_x.extend_from_slice(x);
    list.ref_y.clear();
    list.ref_y.extend_from_slice(y);
    list.ref_z.clear();
    list.ref_z.extend_from_slice(z);
    list.dims = dims;
    list.builds += 1;
}
