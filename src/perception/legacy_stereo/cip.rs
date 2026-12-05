//! CIP ranking (`buildCIPInvariants`, `iterateCIPRanks`).

use super::*;

/// `buildCIPInvariants`.
pub(super) fn build_cip_invariants(mol: &Molecule) -> Vec<i64> {
    const N_MASS_BITS: i64 = 10;
    const MAX_MASS: i64 = 1 << N_MASS_BITS;
    mol.atoms()
        .iter()
        .map(|a| {
            let num = (a.atomic_num as i64) % 128;
            let mut mass: i64 = 0;
            if a.isotope != 0 {
                let common = MOST_COMMON_ISOTOPE
                    .get(a.atomic_num as usize)
                    .copied()
                    .unwrap_or(0) as i64;
                mass = a.isotope as i64 - common;
                if mass >= 0 {
                    mass += 1;
                }
            }
            mass += MAX_MASS / 2;
            if mass < 0 {
                mass = 0;
            } else {
                mass %= MAX_MASS;
            }
            let mut inv = num;
            inv = (inv << N_MASS_BITS) | mass;
            // no atom-map numbers: (-1 + 1) % 1024 == 0
            inv <<= 10;
            inv
        })
        .collect()
}

/// `findSegmentsToResort` + `recomputeRanks`: walks the sorted entries,
/// assigns ranks and returns the tied regions and the number of ranks.
pub(super) fn find_segments(
    order: &[usize],
    cip: &[Vec<i64>],
    ranks: &mut [u32],
) -> (Vec<(usize, usize)>, usize) {
    let mut res: Vec<(usize, usize)> = Vec::new();
    let mut num_independent = order.len();
    let mut current = 0usize;
    let mut running: u32 = 0;
    ranks[order[0]] = 0;
    let mut in_equal = false;
    for i in 1..order.len() {
        if cip[order[current]] == cip[order[i]] {
            ranks[order[i]] = running;
            num_independent -= 1;
            if !in_equal {
                in_equal = true;
                res.push((i - 1, 0));
            }
        } else {
            running += 1;
            ranks[order[i]] = running;
            current = i;
            if in_equal {
                res.last_mut().unwrap().1 = i;
                in_equal = false;
            }
        }
    }
    if in_equal {
        res.last_mut().unwrap().1 = order.len() - 1;
    }
    (res, num_independent)
}

/// `iterateCIPRanks`.
pub(super) fn iterate_cip_ranks(
    mol: &Molecule,
    invars: &[i64],
    seed_with_invars: bool,
) -> Vec<u32> {
    let n = mol.num_atoms();
    let mut ranks = vec![0u32; n];
    if n == 0 {
        return ranks;
    }
    let mut cip: Vec<Vec<i64>> = invars.iter().map(|&v| vec![v as i32 as i64]).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| cip[a].cmp(&cip[b]));
    let (mut needs_sorting, mut num_ranks) = find_segments(&order, &cip, &mut ranks);

    for i in 0..n {
        if seed_with_invars {
            cip[i][0] = invars[i] as i32 as i64;
        } else {
            cip[i][0] = mol.atom(i).atomic_num as i64;
            cip[i].push(ranks[i] as i64);
        }
    }
    let cip_rank_index = if seed_with_invars { 1 } else { 2 };

    // computeBondFeatures: (count, neighbor) per bond of each atom.
    let features: Vec<Vec<(u32, usize)>> = (0..n)
        .map(|a| {
            mol.atom_bonds(a)
                .iter()
                .map(|&(nbr, b)| {
                    let bond = mol.bond(b);
                    let p_special = bond.order == BondOrder::Double
                        && mol.atom(nbr).atomic_num == 15
                        && matches!(mol.degree(nbr), 3 | 4);
                    (
                        if p_special {
                            1
                        } else {
                            twice_bond_type(bond.order)
                        },
                        nbr,
                    )
                })
                .collect()
        })
        .collect();

    let max_its = n / 2 + 1;
    let mut num_its = 0;
    let mut last_num_ranks: i64 = -1;
    let mut nb: Vec<(u32, usize)> = Vec::new();
    while !needs_sorting.is_empty()
        && num_its < max_its
        && (last_num_ranks < 0 || (last_num_ranks as usize) < num_ranks)
    {
        for index in 0..n {
            nb.clear();
            nb.extend_from_slice(&features[index]);
            // neighbors in decreasing rank order; ties are irrelevant since
            // equal ranks produce identical runs of values
            nb.sort_by(|x, y| ranks[y.1].cmp(&ranks[x.1]));
            let entry = &mut cip[index];
            for &(count, idx) in &nb {
                for _ in 0..count {
                    entry.push(ranks[idx] as i64 + 1);
                }
            }
            for _ in 0..hidden_hs(mol, index) {
                entry.push(0);
            }
        }
        last_num_ranks = num_ranks as i64;
        for &(first, last) in &needs_sorting {
            order[first..=last].sort_by(|&a, &b| cip[a].cmp(&cip[b]));
        }
        let (ns, nr) = find_segments(&order, &cip, &mut ranks);
        needs_sorting = ns;
        num_ranks = nr;
        if last_num_ranks as usize != num_ranks {
            for i in 0..n {
                cip[i].truncate(cip_rank_index + 1);
                cip[i].resize(cip_rank_index + 1, 0);
                cip[i][cip_rank_index] = ranks[i] as i64;
            }
        }
        num_its += 1;
    }
    ranks
}

/// RDKit legacy CIP ranks (`Chirality::assignAtomCIPRanks`).
pub fn cip_ranks(mol: &Molecule) -> Vec<u32> {
    let invars = build_cip_invariants(mol);
    iterate_cip_ranks(mol, &invars, false)
}
