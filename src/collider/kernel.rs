//! Narrow phase: soft-sphere repulsion on the neighbor list plus the
//! distance springs, evaluated per atom (each atom gathers the force on
//! itself; no scatter, no write conflicts).

use super::grid::min_image;

/// Sorted per-atom data used by the kernel.
pub struct Soa<'a> {
    pub x: &'a [f32],
    pub y: &'a [f32],
    pub z: &'a [f32],
    pub r: &'a [f32],
    pub nb_off: &'a [u32],
    pub nb_j: &'a [u32],
    pub sp_off: &'a [u32],
    pub sp_j: &'a [u32],
    pub sp_r0: &'a [f32],
    pub sp_k: &'a [f32],
    pub k_rep: f32,
    pub len: [f32; 3],
    pub inv: [f32; 3],
}

/// Distance below which two atoms count as coincident; the force then
/// points along ±x (by index) so that the result stays finite and
/// deterministic.
const R_MIN: f32 = 1e-4;

/// Energies of atoms `start..start + g.len()` (repulsion, springs), each
/// pair counted once from each end with half its energy, and, when `G`,
/// their gradients into `g`.
#[inline]
pub fn eval_range<const P: bool, const G: bool>(
    s: &Soa<'_>,
    start: usize,
    count: usize,
    g: &mut [[f32; 3]],
) -> (f64, f64) {
    let (mut e_rep, mut e_sp) = (0.0f64, 0.0f64);
    let (l, inv) = (s.len, s.inv);
    for a in 0..count {
        let i = start + a;
        let (xi, yi, zi, ri) = (s.x[i], s.y[i], s.z[i], s.r[i]);
        let (mut gx, mut gy, mut gz) = (0.0f32, 0.0f32, 0.0f32);
        let mut er = 0.0f32;
        for p in s.nb_off[i] as usize..s.nb_off[i + 1] as usize {
            let j = s.nb_j[p] as usize;
            let dx = min_image::<P>(xi - s.x[j], l[0], inv[0]);
            let dy = min_image::<P>(yi - s.y[j], l[1], inv[1]);
            let dz = min_image::<P>(zi - s.z[j], l[2], inv[2]);
            let r2 = dx * dx + dy * dy + dz * dz;
            let d0 = ri + s.r[j];
            if r2 >= d0 * d0 {
                continue;
            }
            let r = r2.sqrt();
            let ov = d0 - r;
            er += ov * ov;
            if G {
                // dE/dx_i = -k · ov · (x_i - x_j) / r
                if r > R_MIN {
                    let f = -s.k_rep * ov / r;
                    gx += f * dx;
                    gy += f * dy;
                    gz += f * dz;
                } else {
                    gx += if i < j { -s.k_rep * ov } else { s.k_rep * ov };
                }
            }
        }
        let mut es = 0.0f32;
        for p in s.sp_off[i] as usize..s.sp_off[i + 1] as usize {
            let j = s.sp_j[p] as usize;
            let dx = min_image::<P>(xi - s.x[j], l[0], inv[0]);
            let dy = min_image::<P>(yi - s.y[j], l[1], inv[1]);
            let dz = min_image::<P>(zi - s.z[j], l[2], inv[2]);
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            let k = s.sp_k[p];
            let dr = r - s.sp_r0[p];
            es += k * dr * dr;
            if G {
                if r > R_MIN {
                    let f = k * dr / r;
                    gx += f * dx;
                    gy += f * dy;
                    gz += f * dz;
                } else {
                    gx += if i < j { k * dr } else { -k * dr };
                }
            }
        }
        // E_pair = ½ k x², counted from both ends: ¼ k x² per end
        e_rep += 0.25 * (s.k_rep * er) as f64;
        e_sp += 0.25 * es as f64;
        if G {
            g[a] = [gx, gy, gz];
        }
    }
    (e_rep, e_sp)
}
