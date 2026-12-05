//! Monomers and copies of the prepared system, and the RMSD matcher that
//! minimizes over permutations of identical molecules and equivalent atoms.

use super::*;

#[derive(Debug, Clone)]
pub(super) struct Monomer {
    pub(super) mol: Molecule,
    /// Minimized conformers.
    pub(super) confs: Vec<Vec<V3>>,
    /// Energy of each conformer.
    pub(super) energies: Vec<f64>,
}

#[derive(Debug, Clone)]
pub(super) struct CopyInfo {
    pub(super) monomer: usize,
    pub(super) atoms: Vec<usize>,
    /// Fixed conformer index (input geometry of this copy), else random.
    pub(super) own_conf: Option<usize>,
}

/// Graph automorphisms of `m` (each maps atom `k` to atom `p[k]`),
/// preserving element, charge, hydrogen count, aromaticity and bond types;
/// at most `cap` are returned (the identity is always first).
pub(super) fn automorphisms(m: &Molecule, cap: usize) -> Vec<Vec<usize>> {
    use std::hash::{Hash, Hasher};
    let n = m.num_atoms();
    let bt = |b: usize| {
        let bd = m.bond(b);
        if bd.is_aromatic { 4u8 } else { bd.order as u8 }
    };
    let h = |x: &dyn Fn(&mut std::collections::hash_map::DefaultHasher)| {
        let mut s = std::collections::hash_map::DefaultHasher::new();
        x(&mut s);
        s.finish()
    };
    let mut cls: Vec<u64> = (0..n)
        .map(|i| {
            let a = m.atom(i);
            h(&|s| {
                (
                    a.atomic_num,
                    a.formal_charge,
                    a.isotope,
                    a.implicit_hs,
                    a.is_aromatic,
                    m.degree(i),
                )
                    .hash(s)
            })
        })
        .collect();
    let count = |c: &[u64]| c.iter().collect::<std::collections::BTreeSet<_>>().len();
    let mut nc = count(&cls);
    for _ in 0..n {
        let next: Vec<u64> = (0..n)
            .map(|i| {
                let mut nb: Vec<(u64, u8)> = m
                    .atom_bonds(i)
                    .iter()
                    .map(|&(j, b)| (cls[j], bt(b)))
                    .collect();
                nb.sort_unstable();
                h(&|s| (cls[i], &nb).hash(s))
            })
            .collect();
        let c = count(&next);
        cls = next;
        if c == nc {
            break;
        }
        nc = c;
    }
    // BFS order: every atom after a fragment's first has an earlier neighbor
    let mut order = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    for s in 0..n {
        if seen[s] {
            continue;
        }
        seen[s] = true;
        let mut k = order.len();
        order.push(s);
        while k < order.len() {
            let u = order[k];
            k += 1;
            for v in m.neighbors(u) {
                if !seen[v] {
                    seen[v] = true;
                    order.push(v);
                }
            }
        }
    }
    let mut pos_of = vec![0usize; n];
    for (k, &a) in order.iter().enumerate() {
        pos_of[a] = k;
    }
    struct St<'a> {
        m: &'a Molecule,
        order: &'a [usize],
        pos_of: &'a [usize],
        cls: &'a [u64],
        map: Vec<usize>,
        used: Vec<bool>,
        out: Vec<Vec<usize>>,
        cap: usize,
    }
    pub(super) fn rec(st: &mut St, k: usize, bt: &dyn Fn(usize) -> u8) {
        if st.out.len() >= st.cap {
            return;
        }
        if k == st.order.len() {
            st.out.push(st.map.clone());
            return;
        }
        let i = st.order[k];
        // identity first so that it is always found
        let mut cands: Vec<usize> = (0..st.order.len())
            .filter(|&j| !st.used[j] && st.cls[j] == st.cls[i])
            .collect();
        if let Some(p) = cands.iter().position(|&j| j == i) {
            cands.swap(0, p);
        }
        for j in cands {
            let mut ok = true;
            let mut mapped_i = 0;
            for &(u, b) in st.m.atom_bonds(i) {
                if st.pos_of[u] < k {
                    mapped_i += 1;
                    match st.m.bond_between(st.map[u], j) {
                        Some(b2) if bt(b2) == bt(b) => {}
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if !ok {
                continue;
            }
            let mapped_j = st.m.neighbors(j).filter(|&v| st.used[v]).count();
            if mapped_j != mapped_i {
                continue;
            }
            st.map[i] = j;
            st.used[j] = true;
            rec(st, k + 1, bt);
            st.used[j] = false;
            if st.out.len() >= st.cap {
                return;
            }
        }
    }
    let mut st = St {
        m,
        order: &order,
        pos_of: &pos_of,
        cls: &cls,
        map: vec![usize::MAX; n],
        used: vec![false; n],
        out: vec![],
        cap: cap.max(1),
    };
    rec(&mut st, 0, &bt);
    if st.out.is_empty() {
        st.out.push((0..n).collect());
    }
    st.out
}

/// Permutation-aware RMSD between two complexes: minimized over
/// permutations of identical molecules and over the graph automorphisms of
/// each molecule (e.g. ring rotations of benzene, methyl or water
/// hydrogens).
pub(super) struct Matcher {
    pub(super) copies: Vec<CopyInfo>,
    /// Monomer-local atoms used in the RMSD, per monomer.
    pub(super) used: Vec<Vec<usize>>,
    /// Automorphisms per monomer.
    pub(super) autos: Vec<Vec<Vec<usize>>>,
}

/// Automorphisms enumerated per molecule.
pub(super) const MAX_AUTOMORPHISMS: usize = 1000;
/// Combinations (copy permutations × automorphisms) up to which all are
/// tried; above, alignments anchored on one molecule are used.
pub(super) const MAX_EXHAUSTIVE: usize = 2000;

pub(super) fn transform(rot: &[[f64; 3]; 3], t: V3, p: V3) -> V3 {
    let x = mat_vec(rot, p);
    [x[0] + t[0], x[1] + t[1], x[2] + t[2]]
}

impl Matcher {
    pub(super) fn new(monomers: &[Monomer], copies: &[CopyInfo], with_h: bool) -> Self {
        let used = monomers
            .iter()
            .map(|m| {
                (0..m.mol.num_atoms())
                    .filter(|&k| with_h || m.mol.atom(k).atomic_num != 1)
                    .collect()
            })
            .collect();
        let autos = monomers
            .iter()
            .map(|m| automorphisms(&m.mol, MAX_AUTOMORPHISMS))
            .collect();
        Matcher {
            copies: copies.to_vec(),
            used,
            autos,
        }
    }

    /// Atom pairs (A index, B index) for copy assignment `assign` (B copy of
    /// each A copy) and automorphism choice `auto` (per A copy).
    pub(super) fn pairs(&self, assign: &[usize], auto: &[usize]) -> (Vec<usize>, Vec<usize>) {
        let (mut ai, mut bi) = (Vec::new(), Vec::new());
        for (c, cp) in self.copies.iter().enumerate() {
            let p = &self.autos[cp.monomer][auto[c]];
            let cb = &self.copies[assign[c]].atoms;
            for &k in &self.used[cp.monomer] {
                ai.push(cp.atoms[k]);
                bi.push(cb[p[k]]);
            }
        }
        (ai, bi)
    }

    pub(super) fn eval(
        &self,
        a: &[V3],
        b: &[V3],
        assign: &[usize],
        auto: &[usize],
    ) -> (f64, [[f64; 3]; 3], V3) {
        let (ai, bi) = self.pairs(assign, auto);
        let pa: Vec<V3> = ai.iter().map(|&i| a[i]).collect();
        let pb: Vec<V3> = bi.iter().map(|&i| b[i]).collect();
        kabsch(&pa, &pb)
    }

    /// Σ squared distances of copy `c` of A to copy `cb` of B (transformed
    /// by `rot`, `t`) under automorphism `p`.
    pub(super) fn copy_cost(
        &self,
        a: &[V3],
        b: &[V3],
        (c, cb): (usize, usize),
        p: &[usize],
        rot: &[[f64; 3]; 3],
        t: V3,
    ) -> f64 {
        let ca = &self.copies[c];
        let atoms_b = &self.copies[cb].atoms;
        self.used[ca.monomer]
            .iter()
            .map(|&k| dist2(a[ca.atoms[k]], transform(rot, t, b[atoms_b[p[k]]])))
            .sum()
    }

    pub(super) fn best_auto(
        &self,
        a: &[V3],
        b: &[V3],
        c: usize,
        cb: usize,
        rot: &[[f64; 3]; 3],
        t: V3,
    ) -> (f64, usize) {
        let mon = self.copies[c].monomer;
        let mut best = (f64::INFINITY, 0);
        for (q, p) in self.autos[mon].iter().enumerate() {
            let x = self.copy_cost(a, b, (c, cb), p, rot, t);
            if x < best.0 - 1e-12 {
                best = (x, q);
            }
        }
        best
    }

    pub(super) fn rmsd(&self, a: &[V3], b: &[V3]) -> f64 {
        let nc = self.copies.len();
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (k, c) in self.copies.iter().enumerate() {
            groups.entry(c.monomer).or_default().push(k);
        }
        let mut total: usize = 1;
        for g in groups.values() {
            total = total.saturating_mul((1..=g.len()).product::<usize>());
        }
        for c in &self.copies {
            total = total.saturating_mul(self.autos[c.monomer].len());
        }
        if total <= MAX_EXHAUSTIVE {
            // all copy permutations × automorphisms
            let mut assigns = vec![(0..nc).collect::<Vec<_>>()];
            for g in groups.values().filter(|g| g.len() > 1) {
                let ps = permutations(g.len());
                let mut next = Vec::with_capacity(assigns.len() * ps.len());
                for base in &assigns {
                    for p in &ps {
                        let mut q = base.clone();
                        for (i, &pi) in p.iter().enumerate() {
                            q[g[i]] = base[g[pi]];
                        }
                        next.push(q);
                    }
                }
                assigns = next;
            }
            let radix: Vec<usize> = self
                .copies
                .iter()
                .map(|c| self.autos[c.monomer].len())
                .collect();
            let ncombo: usize = radix.iter().product();
            let mut best = f64::INFINITY;
            let mut auto = vec![0; nc];
            for asg in &assigns {
                for mut code in 0..ncombo {
                    for c in 0..nc {
                        auto[c] = code % radix[c];
                        code /= radix[c];
                    }
                    best = best.min(self.eval(a, b, asg, &auto).0);
                }
            }
            return best;
        }
        // anchored: align A copy 0 onto every same-type B copy under every
        // automorphism, assign the other copies optimally in that frame,
        // then refine with a global alignment
        let m0 = self.copies[0].monomer;
        let mut best = f64::INFINITY;
        for &b0 in &groups[&m0] {
            for q0 in 0..self.autos[m0].len() {
                let p0 = &self.autos[m0][q0];
                let ca = &self.copies[0];
                let cb = &self.copies[b0];
                let pa: Vec<V3> = self.used[m0].iter().map(|&k| a[ca.atoms[k]]).collect();
                let pb: Vec<V3> = self.used[m0].iter().map(|&k| b[cb.atoms[p0[k]]]).collect();
                let (_, rot, t) = kabsch(&pa, &pb);
                let mut assign = vec![usize::MAX; nc];
                let mut auto = vec![0; nc];
                assign[0] = b0;
                auto[0] = q0;
                for g in groups.values() {
                    let ra: Vec<usize> = g.iter().copied().filter(|&c| c != 0).collect();
                    let rb: Vec<usize> = g.iter().copied().filter(|&c| c != b0).collect();
                    if ra.is_empty() {
                        continue;
                    }
                    let cost: Vec<Vec<(f64, usize)>> = ra
                        .iter()
                        .map(|&c| {
                            rb.iter()
                                .map(|&x| self.best_auto(a, b, c, x, &rot, t))
                                .collect()
                        })
                        .collect();
                    if ra.len() <= 6 {
                        let mut bp = (f64::INFINITY, Vec::new());
                        for p in permutations(ra.len()) {
                            let s: f64 = p.iter().enumerate().map(|(i, &j)| cost[i][j].0).sum();
                            if s < bp.0 {
                                bp = (s, p);
                            }
                        }
                        for (i, &j) in bp.1.iter().enumerate() {
                            assign[ra[i]] = rb[j];
                            auto[ra[i]] = cost[i][j].1;
                        }
                    } else {
                        let mut taken = vec![false; rb.len()];
                        for i in 0..ra.len() {
                            let j = (0..rb.len())
                                .filter(|&j| !taken[j])
                                .min_by(|&x, &y| cost[i][x].0.total_cmp(&cost[i][y].0))
                                .unwrap();
                            taken[j] = true;
                            assign[ra[i]] = rb[j];
                            auto[ra[i]] = cost[i][j].1;
                        }
                    }
                }
                let (mut r, mut rot, mut t) = self.eval(a, b, &assign, &auto);
                for _ in 0..3 {
                    let mut changed = false;
                    for c in 0..nc {
                        let q = self.best_auto(a, b, c, assign[c], &rot, t).1;
                        if q != auto[c] {
                            auto[c] = q;
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                    let e = self.eval(a, b, &assign, &auto);
                    (r, rot, t) = (r.min(e.0), e.1, e.2);
                }
                best = best.min(r);
            }
        }
        best
    }
}
