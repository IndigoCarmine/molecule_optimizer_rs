//! Molecule helpers: combining and extracting molecules, random
//! placements and permutations.

use super::*;

/// Appends `src` to `dst`, returning the new indices of `src`'s atoms.
pub(super) fn append_molecule(dst: &mut Molecule, src: &Molecule, coords: &[V3]) -> Vec<usize> {
    let off = dst.num_atoms();
    for (i, a) in src.atoms().iter().enumerate() {
        dst.add_atom(a.clone(), coords[i]);
    }
    for b in src.bonds() {
        let nb = dst.add_bond(b.begin + off, b.end + off, b.order);
        let d = dst.bond_mut(nb);
        d.is_aromatic = b.is_aromatic;
        d.is_conjugated = b.is_conjugated;
        d.stereo = b.stereo;
        d.stereo_atoms = b.stereo_atoms.map(|(x, y)| (x + off, y + off));
    }
    (off..off + src.num_atoms()).collect()
}

/// Concatenates molecules (each `count` times, with its own coordinates)
/// into one multi-fragment molecule, in the same atom order as
/// [`AssemblyInput::Molecules`] uses for the complex.
pub fn combine_molecules(list: &[(Molecule, usize)]) -> Molecule {
    let mut cx = Molecule::new();
    for (m, count) in list {
        for _ in 0..*count {
            append_molecule(&mut cx, m, &m.coords);
        }
    }
    cx.name = "assembly".into();
    cx.ring_info = Some(RingInfo::compute(&cx));
    cx
}

/// The sub-molecule made of `atoms` (in that order).
pub(super) fn extract_molecule(mol: &Molecule, atoms: &[usize]) -> Molecule {
    let mut map = vec![usize::MAX; mol.num_atoms()];
    let mut m = Molecule::new();
    for (k, &a) in atoms.iter().enumerate() {
        map[a] = k;
        m.add_atom(mol.atom(a).clone(), mol.coords[a]);
    }
    for b in mol.bonds() {
        if map[b.begin] != usize::MAX && map[b.end] != usize::MAX {
            let nb = m.add_bond(map[b.begin], map[b.end], b.order);
            let d = m.bond_mut(nb);
            d.is_aromatic = b.is_aromatic;
            d.is_conjugated = b.is_conjugated;
            d.stereo = b.stereo;
            d.stereo_atoms = b.stereo_atoms.and_then(|(x, y)| {
                (map[x] != usize::MAX && map[y] != usize::MAX).then_some((map[x], map[y]))
            });
        }
    }
    m.name = mol.name.clone();
    m.ring_info = Some(RingInfo::compute(&m));
    m
}

/// Same molecular graph with the same atom order.
pub(super) fn same_graph(a: &Molecule, b: &Molecule) -> bool {
    a.num_atoms() == b.num_atoms()
        && a.num_bonds() == b.num_bonds()
        && a.atoms().iter().zip(b.atoms()).all(|(x, y)| {
            x.atomic_num == y.atomic_num
                && x.formal_charge == y.formal_charge
                && x.isotope == y.isotope
                && x.implicit_hs == y.implicit_hs
                && x.is_aromatic == y.is_aromatic
        })
        && a.bonds()
            .iter()
            .zip(b.bonds())
            .all(|(x, y)| x.begin == y.begin && x.end == y.end && x.order == y.order)
}

pub(super) fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub(super) fn random_rotation(rng: &mut ChaCha8Rng) -> [[f64; 3]; 3] {
    let q = loop {
        let mut q = [0.0f64; 4];
        for v in &mut q {
            *v = rng.gen_range(-1.0..1.0);
        }
        let l2: f64 = q.iter().map(|v| v * v).sum();
        if l2 > 1e-3 && l2 <= 1.0 {
            let l = l2.sqrt();
            break q.map(|v| v / l);
        }
    };
    let [w, x, y, z] = q;
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

pub(super) fn random_in_ball(rng: &mut ChaCha8Rng, r: f64) -> V3 {
    loop {
        let p = [
            rng.gen_range(-1.0..1.0),
            rng.gen_range(-1.0..1.0),
            rng.gen_range(-1.0..1.0),
        ];
        if p[0] * p[0] + p[1] * p[1] + p[2] * p[2] <= 1.0 {
            return p.map(|v| v * r);
        }
    }
}

pub(super) fn mat_vec(m: &[[f64; 3]; 3], v: V3) -> V3 {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

pub(super) fn permutations(n: usize) -> Vec<Vec<usize>> {
    pub(super) fn rec(cur: &mut Vec<usize>, used: &mut [bool], out: &mut Vec<Vec<usize>>) {
        if cur.len() == used.len() {
            out.push(cur.clone());
            return;
        }
        for i in 0..used.len() {
            if !used[i] {
                used[i] = true;
                cur.push(i);
                rec(cur, used, out);
                cur.pop();
                used[i] = false;
            }
        }
    }
    let mut out = Vec::new();
    rec(&mut Vec::new(), &mut vec![false; n], &mut out);
    out
}
