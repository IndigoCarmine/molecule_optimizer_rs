//! [`GpuMinimizer`]: whole minimizations of many small molecules on the GPU.
//!
//! One workgroup minimizes one structure with BFGS and keeps everything
//! (bonded and nonbonded terms, line search, inverse Hessian) on the GPU, so that
//! the CPU only uploads the start and reads the result. The terms are those
//! of the *exact* mode of [`crate::fast::FastBuilder`] (all pairs, no
//! approximate cutoff) in `f32`.
//!
//! Per evaluation every term writes the gradients of its atoms to its own
//! slots; the atoms then sum their slots and their row of the pair list
//! (each pair is evaluated from both sides). There are no atomics, and
//! results are reproducible on one device.

use super::GpuContext;
use super::util::{self, Bind, Const};
use crate::error::{Error, Result};
use crate::fast::FastForceField;
use crate::ff::ForceField;
use crate::ff::gaff::{CoulombContrib, FourierTorsionContrib, HarmonicAngleContrib};
use crate::optim::{MinimizeOptions, MinimizeStatus, NoObserver, minimize_with};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

/// Force fields and optimizer, without entry point.
const CORE: &str = include_str!("shaders/minimize.wgsl");
const MAIN: &str = include_str!("shaders/minimize_main.wgsl");
/// Invocations per workgroup (structure) for small and large molecules, and
/// the number of atoms from which a molecule counts as large.
const WG: [u32; 2] = [64, 128];
pub(super) const LARGE: usize = 30;
/// Vectors per structure (x, g, trial x, trial g, direction, H g, twice s
/// and H y).
pub(super) const NVEC: usize = 10;
/// Most term kinds of a force field (MMFF; the others leave some empty).
const NKIND: usize = 5;
/// Evaluations per submission (keeps each one far below driver time limits).
const EVALS: u32 = 40;
/// Buffer size at which a batch is split.
pub(super) const MAX_BYTES: u64 = 512 << 20;

pub(super) const NEW: u32 = 0;
const RUNNING: u32 = 1;
const CONVERGED: u32 = 2;
const MAX_ITERS: u32 = 3;
const STALLED: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ParamsGpu {
    nactive: u32,
    evals: u32,
    max_iters: u32,
    gtol: f32,
    max_step: f32,
    result: u32,
    base: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SysGpu {
    pub(super) hdr: u32,
    pub(super) v0: u32,
    pub(super) f0: u32,
    pub(super) h0: u32,
    pub(super) x0: u32,
    pub(super) id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CtlGpu {
    status: u32,
    iter: u32,
    updates: u32,
    tries: u32,
    e: f32,
    dg: f32,
    step: f32,
    gmax: f32,
    ss: f32,
    rho: f32,
    scale: f32,
    pad: f32,
}

/// Options of [`GpuMinimizer::minimize`].
#[derive(Debug, Clone, PartialEq)]
pub struct GpuMinimizeOptions {
    /// Maximum number of iterations.
    pub max_iters: usize,
    /// Converged when no gradient component exceeds this (kcal/mol/Å).
    /// The error of the `f32` gradient is about 0.0005; structures that make
    /// no more progress on the GPU are finished on the CPU.
    pub grad_tol: f64,
    /// Longest displacement of an atom in one step (Å).
    pub max_step: f64,
}

impl Default for GpuMinimizeOptions {
    fn default() -> Self {
        GpuMinimizeOptions {
            max_iters: 2000,
            grad_tol: 0.003,
            max_step: 0.3,
        }
    }
}

/// Result of one structure of [`GpuMinimizer::minimize`].
#[derive(Debug, Clone)]
pub struct GpuMinimized {
    /// Final coordinates (flat).
    pub coords: Vec<f64>,
    /// Energy at `coords`, evaluated on the CPU in `f64`.
    pub energy: f64,
    /// Largest gradient component at `coords`, evaluated on the CPU in `f64`.
    pub grad_max: f64,
    pub iterations: usize,
    /// `false`: stopped by the iteration limit.
    pub converged: bool,
}

/// Integer and float tables of all force fields of a batch.
#[derive(Default)]
pub(super) struct Tables {
    pub(super) idx: Vec<u32>,
    pub(super) par: Vec<f32>,
}

/// A packed force field: header position and force slots per structure.
pub(super) struct Packed {
    pub(super) hdr: u32,
    pub(super) nslots: usize,
}

pub(super) fn u(x: usize) -> u32 {
    u32::try_from(x).expect("GPU table exceeds u32")
}

/// Functional forms, one shader variant each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Form {
    Uff,
    Mmff,
    Gaff,
}

/// Terms of GAFF that have no table in the fast force field.
#[derive(Default)]
struct GaffTerms {
    angles: [Vec<u32>; 3],
    /// k, theta0
    angle_par: [Vec<f64>; 2],
    torsions: [Vec<u32>; 4],
    /// k, cos(phase), periodicity
    torsion_par: [Vec<f64>; 3],
    /// Charge products.
    coulomb: HashMap<(u32, u32), f64>,
}

/// Force field of one or more structures, ready to be packed.
pub(super) struct Source<'a> {
    ff: &'a FastForceField,
    gaff: GaffTerms,
    /// `None`: only bonds and Lennard-Jones pairs, which UFF and GAFF share.
    pub(super) form: Option<Form>,
}

impl<'a> Source<'a> {
    /// `None` if the force field has terms the shader does not know.
    pub(super) fn new(ff: &'a FastForceField) -> Option<Source<'a>> {
        let opaque = ff.exact_opaque()?;
        let mut g = GaffTerms::default();
        let mut known = true;
        for c in &opaque {
            c.visit_terms(&mut |a| {
                if let Some(t) = a.and_then(|a| a.downcast_ref::<HarmonicAngleContrib>()) {
                    for (v, i) in g.angles.iter_mut().zip(t.idx) {
                        v.push(u(i));
                    }
                    g.angle_par[0].push(t.force_constant);
                    g.angle_par[1].push(t.theta0);
                } else if let Some(t) = a.and_then(|a| a.downcast_ref::<FourierTorsionContrib>()) {
                    for (v, i) in g.torsions.iter_mut().zip(t.idx) {
                        v.push(u(i));
                    }
                    g.torsion_par[0].push(t.force_constant);
                    g.torsion_par[1].push(t.cos_phase);
                    g.torsion_par[2].push(f64::from(t.periodicity));
                } else if let Some(t) = a.and_then(|a| a.downcast_ref::<CoulombContrib>()) {
                    let (i, j) = (u(t.idx1.min(t.idx2)), u(t.idx1.max(t.idx2)));
                    *g.coulomb.entry((i, j)).or_default() += t.qq;
                } else {
                    known = false;
                }
            });
        }
        let b = ff.bonded();
        let mmff = b.mmff_bonds.a.len() + b.mmff_angles.a.len() > 0
            || ff.exact_nonbonded().is_some_and(|nb| nb.is_mmff());
        let uff = b.uff_angles.a.len() + b.uff_torsions.a.len() + b.uff_inversions.a.len() > 0;
        let form = match (mmff, uff, !opaque.is_empty()) {
            (true, false, false) => Some(Form::Mmff),
            (false, true, false) => Some(Form::Uff),
            (false, false, true) => Some(Form::Gaff),
            (false, false, false) => None,
            _ => return None,
        };
        known.then_some(Source { ff, gaff: g, form })
    }

    /// Atoms and parameters of every term table, in the shader's order.
    fn kinds(&self, form: Form) -> Vec<Kind<'_>> {
        let b = self.ff.bonded();
        let bonds = (
            vec![&b.uff_bonds.a[..], &b.uff_bonds.b],
            vec![&b.uff_bonds.r0[..], &b.uff_bonds.k],
        );
        match form {
            Form::Mmff => {
                let (s, a, t, o, d) = (
                    &b.mmff_bonds,
                    &b.mmff_angles,
                    &b.mmff_stbn,
                    &b.mmff_oops,
                    &b.mmff_torsions,
                );
                vec![
                    (vec![&s.a, &s.b], vec![&s.r0, &s.kb]),
                    (vec![&a.a, &a.b, &a.c], vec![&a.theta0, &a.ka, &a.lin]),
                    (
                        vec![&t.a, &t.b, &t.c],
                        vec![&t.r1, &t.r2, &t.theta0, &t.k1, &t.k2],
                    ),
                    (vec![&o.a, &o.b, &o.c, &o.d], vec![&o.koop]),
                    (vec![&d.a, &d.b, &d.c, &d.d], vec![&d.v1, &d.v2, &d.v3]),
                ]
            }
            Form::Uff => {
                let (a, d, i) = (&b.uff_angles, &b.uff_torsions, &b.uff_inversions);
                vec![
                    bonds,
                    (
                        vec![&a.a, &a.b, &a.c],
                        vec![&a.fc, &a.c0, &a.c1, &a.c2, &a.theta0, &a.ord],
                    ),
                    (
                        vec![&d.a, &d.b, &d.c, &d.d],
                        vec![&d.half_fc, &d.cos_term, &d.ord],
                    ),
                    (
                        vec![&i.a, &i.b, &i.c, &i.d],
                        vec![&i.fc, &i.c0, &i.c1, &i.c2],
                    ),
                ]
            }
            Form::Gaff => {
                fn all<T>(v: &[Vec<T>]) -> Vec<&[T]> {
                    v.iter().map(|x| &x[..]).collect()
                }
                let g = &self.gaff;
                vec![
                    bonds,
                    (all(&g.angles), all(&g.angle_par)),
                    (all(&g.torsions), all(&g.torsion_par)),
                ]
            }
        }
    }

    /// Calls `f(i, j, flag, parameters)` for every nonbonded pair.
    fn pairs(&self, form: Form, mut f: impl FnMut(u32, u32, bool, [f64; 3])) {
        let nb = self.ff.exact_nonbonded();
        if form != Form::Gaff {
            if let Some(nb) = nb {
                nb.for_each_pair(f);
            }
            return;
        }
        // one entry per pair with both of its parts
        let mut charges: BTreeMap<_, _> = self.gaff.coulomb.iter().map(|(k, v)| (*k, *v)).collect();
        if let Some(nb) = nb {
            nb.for_each_pair(|i, j, _, [x, d, _]| {
                let qq = charges.remove(&(i.min(j), i.max(j))).unwrap_or(0.0);
                f(i, j, false, [x, d, qq]);
            });
        }
        for ((i, j), qq) in charges {
            f(i, j, false, [1.0, 0.0, qq]);
        }
    }
}

/// Atoms and parameters of one term table.
type Kind<'a> = (Vec<&'a [u32]>, Vec<&'a [f64]>);

impl Tables {
    pub(super) fn pack(&mut self, src: &Source, form: Form) -> Packed {
        let n = src.ff.num_points();
        let hdr = self.idx.len();
        self.idx.resize(hdr + 4 + 6 * NKIND, 0);
        self.idx[hdr] = u(n);
        let mut incident: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut nslots = 0;
        for (k, (atoms, params)) in src.kinds(form).iter().enumerate() {
            let cnt = atoms[0].len();
            let h = hdr + 4 + 6 * k;
            let rec = [
                cnt,
                self.idx.len(),
                self.par.len(),
                nslots,
                atoms.len(),
                params.len(),
            ];
            for (o, v) in self.idx[h..h + 6].iter_mut().zip(rec) {
                *o = u(v);
            }
            for t in 0..cnt {
                for a in atoms {
                    self.idx.push(a[t]);
                    incident[a[t] as usize].push(u(nslots));
                    nslots += 1;
                }
                self.par.extend(params.iter().map(|p| p[t] as f32));
            }
        }
        self.idx[hdr + 1] = u(self.idx.len());
        self.push_rows(&incident);
        // pair list, each pair in the rows of both atoms
        let mut rows: Vec<Vec<(u32, [f32; 3])>> = vec![Vec::new(); n];
        src.pairs(form, |i, j, flag, p| {
            let p = p.map(|x| x as f32);
            let f = u32::from(flag) << 31;
            rows[i as usize].push((j | f, p));
            rows[j as usize].push((i | f, p));
        });
        self.idx[hdr + 2] = u(self.idx.len());
        self.idx[hdr + 3] = u(self.par.len());
        let js: Vec<Vec<u32>> = rows
            .iter()
            .map(|r| r.iter().map(|x| x.0).collect())
            .collect();
        self.push_rows(&js);
        self.par.extend(rows.iter().flatten().flat_map(|x| x.1));
        Packed {
            hdr: u(hdr),
            nslots,
        }
    }

    /// Row starts (absolute, `n + 1` of them) followed by the entries.
    fn push_rows(&mut self, rows: &[Vec<u32>]) {
        let mut at = self.idx.len() + rows.len() + 1;
        self.idx.push(u(at));
        for r in rows {
            at += r.len();
            self.idx.push(u(at));
        }
        self.idx.extend(rows.iter().flatten());
    }
}

/// Pipelines for small and large molecules per [`Form`].
pub(super) type Pipes = [Option<[wgpu::ComputePipeline; 2]>; 3];

/// Minimizes many structures at once on the GPU.
///
/// Made for conformers and libraries of drug-like molecules (hundreds of
/// structures or more per call); a single molecule is faster on the CPU.
/// UFF, MMFF94(s) and GAFF without constraints are supported.
///
/// The path differs from the CPU minimizers, so a structure can end in
/// another local minimum, and the convergence test is on the plain gradient.
/// The last few structures of a call (one per CPU thread) and those that
/// `f32` cannot converge are finished on the CPU with the default
/// [`MinimizeOptions`].
/// Where RDKit's result is needed, continue on the CPU from the result.
///
/// ```no_run
/// use molecule_optimizer_rs::fast::{FastBuilder, FastOptions};
/// use molecule_optimizer_rs::fast::gpu::{GpuContext, GpuMinimizer};
/// use molecule_optimizer_rs::ff::mmff::MmffBuilder;
/// # fn f(mol: molecule_optimizer_rs::Molecule, conformers: Vec<Vec<f64>>) -> molecule_optimizer_rs::Result<()> {
/// let ff = FastBuilder::new(MmffBuilder::default(), FastOptions::exact()).build_fast(&mol, &[])?;
/// let gpu = GpuMinimizer::new(&GpuContext::new_blocking()?);
/// let starts: Vec<_> = conformers.iter().map(|c| (&ff, c.as_slice())).collect();
/// for r in gpu.minimize(&starts, &Default::default())? {
///     println!("{} kcal/mol, converged: {}", r.energy, r.converged);
/// }
/// # Ok(()) }
/// ```
pub struct GpuMinimizer {
    pub(super) ctx: GpuContext,
    pub(super) layout: wgpu::BindGroupLayout,
    /// Pipelines (small, large molecules) of every [`Form`], compiled on
    /// first use.
    pipes: Mutex<Pipes>,
    /// The same for basin hopping.
    pub(super) hop_pipes: Mutex<Pipes>,
}

impl std::fmt::Debug for GpuMinimizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuMinimizer")
            .field("ctx", &self.ctx)
            .finish()
    }
}

impl GpuMinimizer {
    pub fn new(ctx: &GpuContext) -> GpuMinimizer {
        let mut kinds = vec![Bind::Uniform];
        kinds.extend([Bind::Read; 3]);
        kinds.extend([Bind::ReadWrite; 5]);
        GpuMinimizer {
            layout: util::seq_layout(ctx, "minimize", &kinds),
            ctx: ctx.clone(),
            pipes: Mutex::default(),
            hop_pipes: Mutex::default(),
        }
    }

    fn pipelines(&self, form: Form) -> [wgpu::ComputePipeline; 2] {
        let mut p = self.pipes.lock().unwrap_or_else(|e| e.into_inner());
        p[form as usize]
            .get_or_insert_with(|| self.compile(form, &[], MAIN))
            .clone()
    }

    /// Pipelines for small and large molecules with the entry point `main`.
    pub(super) fn compile(
        &self,
        form: Form,
        consts: &[(&str, Const)],
        main: &str,
    ) -> [wgpu::ComputePipeline; 2] {
        WG.map(|wg| {
            let mut c = vec![
                ("WG", Const::U(wg)),
                ("NKIND", Const::U(NKIND as u32)),
                ("MMFF", Const::B(form == Form::Mmff)),
                ("GAFF", Const::B(form == Form::Gaff)),
                ("NEW", Const::U(NEW)),
                ("RUNNING", Const::U(RUNNING)),
                ("CONVERGED", Const::U(CONVERGED)),
                ("MAX_ITERS", Const::U(MAX_ITERS)),
                ("STALLED", Const::U(STALLED)),
            ];
            c.extend(consts);
            let m = util::module(&self.ctx, "minimize", &[&util::header(&c), CORE, main]);
            util::pipeline(&self.ctx, "minimize", &m, "main", &self.layout)
        })
    }

    /// `f32` energies and gradients from the shader (tests).
    #[cfg(test)]
    fn evaluate(&self, systems: &[(&FastForceField, &[f64])]) -> Vec<(f64, Vec<f64>)> {
        // an infinite tolerance stops after the first evaluation
        let opts = GpuMinimizeOptions {
            grad_tol: f64::INFINITY,
            ..Default::default()
        };
        let mut raw = Vec::new();
        self.minimize_raw(systems, &opts, 1, |ctl, _, v| {
            raw.push((
                f64::from(ctl.e),
                v.iter()
                    .flat_map(|a| [a[0], a[1], a[2]])
                    .map(f64::from)
                    .collect(),
            ))
        })
        .unwrap();
        raw
    }

    /// Minimizes every structure `(force field, flat coordinates)`; results
    /// are in input order. Structures of one molecule should share the force
    /// field (same reference), which then is uploaded once; its pair list is
    /// used for all of them (UFF leaves out pairs that are more than ten
    /// van der Waals distances apart in the structure it was built for).
    pub fn minimize(
        &self,
        systems: &[(&FastForceField, &[f64])],
        opts: &GpuMinimizeOptions,
    ) -> Result<Vec<GpuMinimized>> {
        let mut raw = Vec::with_capacity(systems.len());
        self.minimize_raw(systems, opts, 0, |ctl, c, v| {
            let coords: Vec<f64> = v
                .iter()
                .flat_map(|a| (0..3).map(|d| f64::from(a[d]) + c[d]))
                .collect();
            raw.push((*ctl, coords));
        })?;
        Ok(raw
            .into_par_iter()
            .zip(systems)
            .map(|((ctl, coords), (ff, _))| {
                let mut coords = coords;
                let mut iterations = ctl.iter as usize;
                let mut converged = ctl.status == CONVERGED;
                if matches!(ctl.status, NEW | RUNNING | STALLED) {
                    let r = minimize_with(
                        *ff,
                        &mut coords,
                        &MinimizeOptions {
                            max_iters: opts.max_iters.saturating_sub(iterations),
                            ..Default::default()
                        },
                        false,
                        &mut NoObserver,
                    );
                    iterations += r.iterations;
                    converged = r.status == MinimizeStatus::Converged;
                }
                let mut g = vec![0.0; coords.len()];
                let energy = ff.energy_grad(&coords, &mut g);
                GpuMinimized {
                    energy,
                    grad_max: g.iter().fold(0.0, |m, x| f64::max(m, x.abs())),
                    coords,
                    iterations,
                    converged,
                }
            })
            .collect())
    }

    /// Runs the minimizations and hands `(state, centroid, vector)` of every
    /// structure to `sink`; `vector`: 0 = final coordinates relative to the
    /// centroid, 1 = their gradient.
    fn minimize_raw(
        &self,
        systems: &[(&FastForceField, &[f64])],
        opts: &GpuMinimizeOptions,
        vector: usize,
        mut sink: impl FnMut(&CtlGpu, &[f64; 3], &[[f32; 4]]),
    ) -> Result<()> {
        if systems.is_empty() {
            return Ok(());
        }
        let mut sources: Vec<Source> = Vec::new();
        let mut known: HashMap<*const FastForceField, usize> = HashMap::new();
        let mut which = Vec::with_capacity(systems.len());
        let mut form = None;
        for &(ff, pos) in systems {
            if pos.len() != 3 * ff.num_points() || ff.num_points() == 0 {
                return Err(Error::InvalidArgument(
                    "coordinates do not match the force field".into(),
                ));
            }
            let t = match known.get(&std::ptr::from_ref(ff)) {
                Some(&t) => t,
                None => {
                    let src = Source::new(ff)
                        .filter(|s| s.form.is_none() || form.is_none() || s.form == form)
                        .ok_or_else(|| {
                            Error::InvalidArgument(
                                "GpuMinimizer needs UFF, MMFF or GAFF force fields (one kind                                  per call) in exact mode, without constraints or custom terms"
                                    .into(),
                            )
                        })?;
                    form = form.or(src.form);
                    sources.push(src);
                    known.insert(ff, sources.len() - 1);
                    sources.len() - 1
                }
            };
            which.push(t);
        }
        let form = form.unwrap_or(Form::Uff);
        let mut tables = Tables::default();
        let packed: Vec<Packed> = sources.iter().map(|s| tables.pack(s, form)).collect();
        let ctx = &self.ctx;
        let lim = ctx
            .limits()
            .max_storage_buffer_binding_size
            .min(ctx.limits().max_buffer_size)
            .min(MAX_BYTES);
        if 4 * tables.idx.len().max(tables.par.len()) as u64 > lim {
            return Err(Error::InvalidArgument(
                "force-field tables exceed the GPU buffer size".into(),
            ));
        }
        let tab: [wgpu::Buffer; 2] = [
            upload(ctx, "minimize idx", &tables.idx),
            upload(ctx, "minimize par", &tables.par),
        ];
        let mut at = 0;
        while at < systems.len() {
            // as many structures as fit into the buffers
            let mut len = Lengths::default();
            let mut recs: Vec<SysGpu> = Vec::new();
            for (k, (ff, _)) in systems[at..].iter().enumerate() {
                let (p, n) = (&packed[which[at + k]], ff.num_points());
                let next = Lengths {
                    vecs: len.vecs + NVEC * n,
                    slots: len.slots + p.nslots,
                    hess: len.hess + 3 * n * n,
                    xyz: len.xyz + n,
                };
                if 16 * next.vecs.max(next.slots).max(next.hess) as u64 > lim {
                    break;
                }
                recs.push(SysGpu {
                    hdr: p.hdr,
                    v0: u(len.vecs),
                    f0: u(len.slots),
                    h0: u(len.hess),
                    x0: u(len.xyz),
                    id: u(k),
                });
                len = next;
            }
            if recs.is_empty() {
                return Err(Error::InvalidArgument(
                    "molecule too large for the GPU buffers".into(),
                ));
            }
            let end = at + recs.len();
            self.run(
                &systems[at..end],
                recs,
                &len,
                &tab,
                form,
                opts,
                vector,
                &mut sink,
            );
            at = end;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        systems: &[(&FastForceField, &[f64])],
        mut active: Vec<SysGpu>,
        len: &Lengths,
        tab: &[wgpu::Buffer; 2],
        form: Form,
        opts: &GpuMinimizeOptions,
        vector: usize,
        sink: &mut impl FnMut(&CtlGpu, &[f64; 3], &[[f32; 4]]),
    ) {
        let ctx = &self.ctx;
        let ns = systems.len();
        // coordinates relative to the centroid keep the most digits
        let centers: Vec<[f64; 3]> = systems
            .iter()
            .map(|(_, p)| {
                let mut c = [0.0; 3];
                for a in p.as_chunks::<3>().0 {
                    (0..3).for_each(|d| c[d] += a[d]);
                }
                c.map(|x| x / (p.len() / 3) as f64)
            })
            .collect();
        let mut x: Vec<[f32; 4]> = Vec::with_capacity(len.xyz);
        for ((_, p), c) in systems.iter().zip(&centers) {
            x.extend(p.as_chunks::<3>().0.iter().map(|a| {
                [
                    (a[0] - c[0]) as f32,
                    (a[1] - c[1]) as f32,
                    (a[2] - c[2]) as f32,
                    0.0,
                ]
            }));
        }
        let mut ctls = vec![<CtlGpu as bytemuck::Zeroable>::zeroed(); ns];
        let xyz = upload(ctx, "minimize xyz", &x);
        let ctl = upload(ctx, "minimize ctl", &ctls);
        let vecs = util::storage(ctx, "minimize vecs", 16 * len.vecs);
        let slots = util::storage(ctx, "minimize slots", 16 * len.slots);
        let hess = util::storage(ctx, "minimize hess", 16 * len.hess);
        let sys = util::storage(ctx, "minimize sys", size_of_val(&active[..]));
        let half = || {
            let params = util::uniform(ctx, "minimize params", size_of::<ParamsGpu>());
            let bg = util::seq_bind_group(
                ctx,
                "minimize",
                &self.layout,
                &[
                    &params, &sys, &tab[0], &tab[1], &vecs, &slots, &hess, &xyz, &ctl,
                ],
            );
            (params, bg)
        };
        let halves = [half(), half()];
        let pipes = self.pipelines(form);
        let ctl_bytes = size_of_val(&ctls[..]);
        let back = util::readback(ctx, "minimize ctl readback", ctl_bytes);
        // The last structures would leave the GPU idle; the CPU finishes them
        // (see `minimize`). Large molecules last.
        let few = rayon::current_num_threads();
        let large = |s: &SysGpu| systems[s.id as usize].0.num_points() >= LARGE;
        active.sort_by_key(large);
        let mut first = true;
        while active.len() > few || first {
            first = false;
            let q = ctx.queue();
            q.write_buffer(&sys, 0, bytemuck::cast_slice(&active));
            let nsmall = active.partition_point(|s| !large(s));
            let ranges = [0..nsmall, nsmall..active.len()];
            for ((params, _), r) in halves.iter().zip(&ranges) {
                let p = ParamsGpu {
                    nactive: u(r.len()),
                    evals: EVALS,
                    max_iters: opts.max_iters.min(u32::MAX as usize) as u32,
                    gtol: opts.grad_tol as f32,
                    max_step: opts.max_step as f32,
                    result: vector as u32,
                    base: u(r.start),
                    pad: 0,
                };
                q.write_buffer(params, 0, bytemuck::bytes_of(&p));
            }
            let mut enc = ctx.device().create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for ((pipe, (_, bg)), r) in pipes.iter().zip(&halves).zip(&ranges) {
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, bg, &[]);
                    util::dispatch(&mut pass, r.len());
                }
            }
            enc.copy_buffer_to_buffer(&ctl, 0, &back, 0, ctl_bytes as u64);
            q.submit([enc.finish()]);
            util::map_blocking(ctx, &back, ctl_bytes);
            util::read_mapped(&back, 0, &mut ctls);
            back.unmap();
            active.retain(|s| ctls[s.id as usize].status <= RUNNING);
        }
        let bytes = size_of_val(&x[..]);
        let back = util::readback(ctx, "minimize xyz readback", bytes);
        let mut enc = ctx.device().create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&xyz, 0, &back, 0, bytes as u64);
        ctx.queue().submit([enc.finish()]);
        util::map_blocking(ctx, &back, bytes);
        util::read_mapped(&back, 0, &mut x);
        back.unmap();
        let mut o = 0;
        for (s, (ff, _)) in systems.iter().enumerate() {
            let n = ff.num_points();
            sink(&ctls[s], &centers[s], &x[o..o + n]);
            o += n;
        }
    }
}

/// Elements used in the per-structure buffers of a batch.
#[derive(Default)]
struct Lengths {
    vecs: usize,
    slots: usize,
    hess: usize,
    xyz: usize,
}

pub(super) fn upload<T: bytemuck::Pod>(ctx: &GpuContext, label: &str, data: &[T]) -> wgpu::Buffer {
    let b = util::storage(ctx, label, size_of_val(data));
    if !data.is_empty() {
        ctx.queue().write_buffer(&b, 0, bytemuck::cast_slice(data));
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Molecule;
    use crate::fast::{FastBuilder, FastOptions};
    use crate::ff::ForceFieldBuilder;
    use crate::ff::gaff::{GaffBuilder, GaffVariant};
    use crate::ff::mmff::{DielectricModel, MmffBuilder};
    use crate::ff::uff::UffBuilder;

    /// Arbitrary charges.
    fn charges(m: &Molecule) -> Vec<f64> {
        (0..m.num_atoms())
            .map(|i| [0.31, -0.22, 0.08, -0.17][i % 4])
            .collect()
    }

    /// Every term of the shader against the CPU: energy and gradient at the
    /// unminimized structures of the benchmark set.
    fn check<B: ForceFieldBuilder + 'static>(gpu: &GpuMinimizer, builder: impl Fn(&Molecule) -> B) {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/benches/data/set/initial.sdf");
        let mols = crate::io::read_sdf(&std::fs::read_to_string(path).unwrap()).unwrap();
        let ffs: Vec<_> = mols
            .iter()
            .filter_map(|m| {
                let fb = FastBuilder::new(builder(m), FastOptions::exact());
                Some((fb.build_fast(m, &[]).ok()?, m.flat_coords()))
            })
            .collect();
        assert!(ffs.len() > 100);
        let sys: Vec<_> = ffs.iter().map(|(f, p)| (f, p.as_slice())).collect();
        let got = gpu.evaluate(&sys);
        for ((ff, p), (e, g)) in sys.iter().zip(got) {
            let mut r = vec![0.0; p.len()];
            let er = ff.energy_grad(p, &mut r);
            // The start of 18-crown-6 has an angle of 179.99 degrees where
            // MMFF wants 110: the force diverges there.
            if r.iter().any(|x| x.abs() > 1000.0) {
                continue;
            }
            assert!((e - er).abs() < 5e-6 * er.abs().max(100.0), "{e} {er}");
            for (a, b) in g.iter().zip(&r) {
                assert!((a - b).abs() < 3e-3, "{a} {b}");
            }
        }
    }

    #[test]
    fn terms_match_cpu() {
        let Ok(ctx) = GpuContext::new_blocking() else {
            eprintln!("note: skipping GPU test: no adapter");
            return;
        };
        let gpu = GpuMinimizer::new(&ctx);
        check(&gpu, |_| MmffBuilder::default());
        check(&gpu, |_| MmffBuilder {
            dielectric_model: DielectricModel::Distance,
            ..Default::default()
        });
        check(&gpu, |_| UffBuilder::default());
        for v in [GaffVariant::Gaff, GaffVariant::Gaff2] {
            check(&gpu, |_| GaffBuilder::new(v));
            check(&gpu, |m| GaffBuilder::new(v).with_charges(charges(m)));
        }
    }
}
