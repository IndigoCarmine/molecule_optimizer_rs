//! The prepared system: monomer conformer pools, reference energies and
//! trial placements.

use super::*;

pub(super) struct System {
    pub(super) complex: Molecule,
    pub(super) monomers: Vec<Monomer>,
    pub(super) copies: Vec<CopyInfo>,
    pub(super) monomer_energies: Vec<f64>,
    pub(super) reference_energy: f64,
    pub(super) placement_radius: f64,
    pub(super) matcher: Matcher,
}

pub(super) fn minimize_monomer<B: SoftCoreInner>(
    builder: &B,
    mol: &Molecule,
    coords: &[V3],
    opts: &MinimizeOptions,
) -> Result<(Vec<V3>, f64)> {
    let mut m = mol.clone();
    m.coords = coords.to_vec();
    let ff = builder.with_interfrag(true).build_dyn(&m, &[])?;
    let mut pos = to_flat(coords);
    let r = optim::minimize_with(&ff, &mut pos, opts, false, &mut optim::NoObserver);
    Ok((to_points(&pos), r.energy))
}

pub(super) fn prepare<B: SoftCoreInner>(
    input: &AssemblyInput,
    builder: &B,
    opts: &AssemblySearchOptions,
) -> Result<System> {
    // distinct molecules + copies (complex atom indices) + input geometry per copy
    let mut monomers: Vec<Molecule> = Vec::new();
    let mut copies: Vec<(usize, Vec<usize>, Vec<V3>)> = Vec::new();
    let complex = match input {
        AssemblyInput::Molecules(list) => {
            let mut cx = Molecule::new();
            for (m, count) in list {
                if m.num_atoms() == 0 {
                    return Err(Error::InvalidArgument("assembly: empty molecule".into()));
                }
                if m.fragments().len() != 1 {
                    return Err(Error::InvalidArgument(
                        "assembly: each input molecule must be connected".into(),
                    ));
                }
                let idx = match monomers.iter().position(|x| same_graph(x, m)) {
                    Some(i) => i,
                    None => {
                        monomers.push(m.clone());
                        monomers.len() - 1
                    }
                };
                for _ in 0..*count {
                    let atoms = append_molecule(&mut cx, m, &m.coords);
                    copies.push((idx, atoms, m.coords.clone()));
                }
            }
            cx.name = "assembly".into();
            cx.ring_info = Some(RingInfo::compute(&cx));
            cx
        }
        AssemblyInput::Complex(m) => {
            let mut frags = m.fragments();
            for f in &mut frags {
                f.sort_unstable();
            }
            frags.sort_by_key(|f| f[0]);
            for f in frags {
                let sub = extract_molecule(m, &f);
                let idx = match monomers.iter().position(|x| same_graph(x, &sub)) {
                    Some(i) => i,
                    None => {
                        monomers.push(sub.clone());
                        monomers.len() - 1
                    }
                };
                copies.push((idx, f, sub.coords.clone()));
            }
            let mut cx = m.clone();
            if cx.ring_info.is_none() {
                cx.ring_info = Some(RingInfo::compute(&cx));
            }
            cx
        }
    };
    if copies.len() < 2 {
        return Err(Error::InvalidArgument(
            "assembly: at least two molecules are needed".into(),
        ));
    }
    if complex.coords.len() != complex.num_atoms() {
        return Err(Error::InvalidArgument(
            "assembly: molecule has no coordinates".into(),
        ));
    }

    // starting geometries per monomer (and the fixed conformer of each copy)
    let mut starts: Vec<Vec<Vec<V3>>> = vec![Vec::new(); monomers.len()];
    let mut own: Vec<Option<usize>> = vec![None; copies.len()];
    match &opts.monomer_conformers {
        MonomerConformers::Input => {
            for (k, (mi, _, c)) in copies.iter().enumerate() {
                let pos = match starts[*mi].iter().position(|x| x == c) {
                    Some(p) => p,
                    None => {
                        starts[*mi].push(c.clone());
                        starts[*mi].len() - 1
                    }
                };
                own[k] = Some(pos);
            }
        }
        MonomerConformers::Etkdg {
            params,
            num_conformers,
        } => {
            for (mi, m) in monomers.iter().enumerate() {
                let generator = EtkdgGenerator::new(params.clone());
                let confs: Vec<Option<Vec<V3>>> = (0..*num_conformers)
                    .into_par_iter()
                    .map(|id| generator.generate(m, id, &mut optim::NoObserver).ok())
                    .collect();
                starts[mi] = confs.into_iter().flatten().collect();
                if starts[mi].is_empty() {
                    return Err(Error::Embedding(format!(
                        "assembly: no conformer could be embedded for molecule {mi}"
                    )));
                }
            }
        }
    }
    let mut mons = Vec::with_capacity(monomers.len());
    for (mi, m) in monomers.into_iter().enumerate() {
        let res: Vec<Result<(Vec<V3>, f64)>> = starts[mi]
            .par_iter()
            .map(|c| minimize_monomer(builder, &m, c, &opts.final_minimize))
            .collect();
        let mut confs = Vec::new();
        let mut energies = Vec::new();
        for r in res {
            let (c, e) = r?;
            confs.push(c);
            energies.push(e);
        }
        mons.push(Monomer {
            mol: m,
            confs,
            energies,
        });
    }
    let monomer_energies: Vec<f64> = mons
        .iter()
        .map(|m| m.energies.iter().copied().fold(f64::INFINITY, f64::min))
        .collect();
    let copies: Vec<CopyInfo> = copies
        .into_iter()
        .zip(own)
        .map(|((monomer, atoms, _), own_conf)| CopyInfo {
            monomer,
            atoms,
            own_conf,
        })
        .collect();
    let reference_energy: f64 = copies.iter().map(|c| monomer_energies[c.monomer]).sum();
    let placement_radius = match opts.placement.radius {
        Some(r) => r,
        None => {
            let half = 0.5 * opts.placement.min_distance;
            let v: f64 = copies
                .iter()
                .map(|c| {
                    let conf = &mons[c.monomer].confs[c.own_conf.unwrap_or(0)];
                    let cc = centroid(conf);
                    let r = conf
                        .iter()
                        .map(|&p| dist2(p, cc).sqrt())
                        .fold(0.0, f64::max);
                    (r + half).powi(3)
                })
                .sum();
            v.cbrt()
        }
    };
    let matcher = Matcher::new(&mons, &copies, opts.rmsd_with_hydrogens);
    Ok(System {
        complex,
        monomers: mons,
        copies,
        monomer_energies,
        reference_energy,
        placement_radius,
        matcher,
    })
}

impl System {
    pub(super) fn place(&self, opts: &AssemblySearchOptions, rng: &mut ChaCha8Rng) -> Vec<V3> {
        let mut coords = self.complex.coords.clone();
        let mut placed: Vec<V3> = Vec::new();
        let dmin2 = opts.placement.min_distance * opts.placement.min_distance;
        for c in &self.copies {
            let mon = &self.monomers[c.monomer];
            let k = c
                .own_conf
                .unwrap_or_else(|| rng.gen_range(0..mon.confs.len()));
            let conf = &mon.confs[k];
            let cc = centroid(conf);
            let local: Vec<V3> = conf
                .iter()
                .map(|&p| [p[0] - cc[0], p[1] - cc[1], p[2] - cc[2]])
                .collect();
            let mut radius = self.placement_radius;
            let mut attempts = 0;
            let pts = loop {
                let rot = random_rotation(rng);
                let center = random_in_ball(rng, radius);
                let pts: Vec<V3> = local
                    .iter()
                    .map(|&p| {
                        let x = mat_vec(&rot, p);
                        [x[0] + center[0], x[1] + center[1], x[2] + center[2]]
                    })
                    .collect();
                if pts
                    .iter()
                    .all(|&p| placed.iter().all(|&q| dist2(p, q) >= dmin2))
                {
                    break pts;
                }
                attempts += 1;
                if attempts >= opts.placement.max_attempts.max(1) {
                    attempts = 0;
                    radius *= 1.1;
                }
            };
            for (k, &a) in c.atoms.iter().enumerate() {
                coords[a] = pts[k];
            }
            placed.extend(pts);
        }
        coords
    }

    pub(super) fn connected(&self, coords: &[V3], contact: f64) -> bool {
        let n = self.copies.len();
        let c2 = contact * contact;
        let touch = |a: usize, b: usize| {
            self.copies[a].atoms.iter().any(|&i| {
                self.copies[b]
                    .atoms
                    .iter()
                    .any(|&j| dist2(coords[i], coords[j]) < c2)
            })
        };
        let mut seen = vec![false; n];
        let mut stack = vec![0];
        seen[0] = true;
        while let Some(u) = stack.pop() {
            for v in 0..n {
                if !seen[v] && touch(u, v) {
                    seen[v] = true;
                    stack.push(v);
                }
            }
        }
        seen.into_iter().all(|s| s)
    }
}
