//! Minimization of one large aggregate on the GPU: the algorithm of
//! [`crate::fast::aggregate`] with all of its parts in compute passes.
//!
//! All pairs are evaluated, without a cutoff. The parameters of a pair are
//! looked up by a 16-bit number in an `n x n` matrix, which is much faster to
//! read than pair lists. Positions are 32-bit fixed-point numbers, so that
//! distances keep their digits far from the origin, and energies are summed
//! as integers. The CPU finishes the structure in `f64`.

use super::GpuContext;
use super::minimize::{Form, GpuMinimizer, NEW, NKIND, TERMS, Tables, u, upload};
use super::util::{self, Bind, Const};
use crate::error::Result;
use crate::fast::FastForceField;
use crate::fast::aggregate::{self, AggregateOptions, AggregateResult, BLOCK_CUTOFF, Blocks};
use crate::ff::ForceField;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU16, Ordering};

const SHADER: &str = include_str!("shaders/aggregate.wgsl");
/// L-BFGS memory.
const M: usize = 10;
/// Vectors per system.
const NVEC: usize = 4 + 3 * M;
/// Dot products per step without new blocks, and atoms per partial sum.
const NDOT: usize = 5 * M + 1;
const SLICE: usize = 32;
/// Invocations per atom in the loops over all pairs.
const SPLIT: usize = 64;
/// Evaluations per submission; two submissions are under way at a time.
const EVALS: usize = 48;
const RUNNING: u32 = 1;
const CONVERGED: u32 = 2;
/// Atoms up to which energies and coordinates fit their integers.
const MAX_ATOMS: usize = 30_000;
/// The GPU takes over when no gradient component exceeds this.
const TAME: f64 = 3000.0;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ParamsGpu {
    n: u32,
    nblocks: u32,
    nslots: u32,
    hdr: u32,
    inc: u32,
    ids: u32,
    blocks: u32,
    place: u32,
    entries: u32,
    kinds: u32,
    stride: u32,
    max_iters: u32,
    unit: f32,
    gtol: f32,
    max_step: f32,
    damping: f32,
    cutoff2: f32,
    pad: [u32; 3],
}

/// Start of the shader's `Ctl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Head {
    status: u32,
    cur: u32,
    accepted: u32,
    iter: u32,
    evals: u32,
    tries: u32,
    count: u32,
    head: u32,
    e_hi: i32,
    e_lo: i32,
    step: f32,
    slope: f32,
    gmax: f32,
    pad: [u32; 3],
}

const NAMES: [&str; 12] = [
    "bonded",
    "atoms",
    "control",
    "internals",
    "assemble",
    "diagonal",
    "invert",
    "apply",
    "dots",
    "solve",
    "direction",
    "trial",
];
/// Passes that only a step with new blocks has.
const RENEW: std::ops::Range<usize> = 3..7;

/// Pipelines of every pass for a common step and one that renews the blocks.
#[derive(Clone)]
pub(super) struct Stages {
    layout: wgpu::BindGroupLayout,
    pipes: [Vec<wgpu::ComputePipeline>; 2],
}

fn stages(ctx: &GpuContext, form: Form) -> Stages {
    let mut kinds = [Bind::ReadWrite; 9];
    kinds[0] = Bind::Uniform;
    kinds[1] = Bind::Read;
    kinds[2] = Bind::Read;
    let layout = util::seq_layout(ctx, "aggregate", &kinds);
    let pipes = [false, true].map(|all| {
        let h = util::header(&[
            ("M", Const::U(M as u32)),
            ("MM", Const::U((M * M) as u32)),
            ("SLICE", Const::U(SLICE as u32)),
            ("SPLIT", Const::U(SPLIT as u32)),
            ("NKIND", Const::U(NKIND as u32)),
            ("ALL", Const::B(all)),
            ("MMFF", Const::B(form == Form::Mmff)),
            ("GAFF", Const::B(form == Form::Gaff)),
            ("NEW", Const::U(NEW)),
            ("RUNNING", Const::U(RUNNING)),
            ("CONVERGED", Const::U(CONVERGED)),
            ("MAX_ITERS", Const::U(3)),
            ("STALLED", Const::U(4)),
        ]);
        let m = util::module(ctx, "aggregate", &[&h, SHADER, TERMS]);
        NAMES
            .iter()
            .map(|e| util::pipeline(ctx, e, &m, e, &layout))
            .collect()
    });
    Stages { layout, pipes }
}

/// Everything the shader reads.
struct System {
    tables: Tables,
    params: ParamsGpu,
    /// Parameters of every pair number.
    kinds: Vec<[f32; 4]>,
    nterms: usize,
    nentries: usize,
    blk: usize,
}

type Key = ([u32; 3], bool);

/// Numbers of the distinct parameter sets (from 1) in an `n x n` matrix, two
/// per word, and the sets. `None` if there are too many.
fn pair_numbers(blocks: &Blocks, n: usize, stride: usize) -> Option<(Vec<u32>, Vec<Key>)> {
    let key = |p: &crate::fast::source::Pair| (p.3.map(|x| (x as f32).to_bits()), p.2);
    let size = blocks.pairs.len().div_ceil(rayon::current_num_threads());
    let parts: Vec<_> = blocks.pairs.par_chunks(size.max(1)).collect();
    let sets: Vec<HashMap<Key, u16>> = parts
        .par_iter()
        .map(|c| {
            let mut m = HashMap::new();
            let mut last = None;
            for p in *c {
                let k = key(p);
                if last != Some(k) {
                    m.insert(k, 0);
                    last = Some(k);
                }
                if m.len() > usize::from(u16::MAX) {
                    break;
                }
            }
            m
        })
        .collect();
    let mut keys: Vec<Key> = sets.iter().flat_map(|m| m.keys().copied()).collect();
    keys.sort_unstable();
    keys.dedup();
    if keys.len() >= usize::from(u16::MAX) {
        return None;
    }
    let numbers: HashMap<Key, u16> = keys.iter().copied().zip(1..).collect();
    let ids: Vec<AtomicU16> = (0..n * stride)
        .into_par_iter()
        .map(|_| AtomicU16::new(0))
        .collect();
    parts.par_iter().for_each(|c| {
        let mut last = (([0; 3], false), 0);
        for p in *c {
            let k = key(p);
            if last.1 == 0 || last.0 != k {
                last = (k, numbers[&k]);
            }
            let (i, j) = (p.0 as usize, p.1 as usize);
            ids[i * stride + j].store(last.1, Ordering::Relaxed);
            ids[j * stride + i].store(last.1, Ordering::Relaxed);
        }
    });
    let words = ids
        .par_chunks(2)
        .map(|c| {
            let [a, b] = [0, 1].map(|k| u32::from(c[k].load(Ordering::Relaxed)));
            a | b << 16
        })
        .collect();
    Some((words, keys))
}

fn system(blocks: &Blocks) -> Option<System> {
    let n = blocks.place.len();
    let stride = n.next_multiple_of(2);
    let mut t = Tables::default();
    let (packed, _) = t.pack_terms(&blocks.src, blocks.form);
    let hdr = packed.hdr as usize;
    let inc = t.idx[hdr + 1];
    let place = u(t.idx.len());
    for &(b, k) in &blocks.place {
        t.idx.extend([u(b), u(k)]);
    }
    let head = t.idx.len();
    let mut blk = 0;
    t.idx.resize(head + 3 * blocks.atoms.len(), 0);
    for (b, a) in blocks.atoms.iter().enumerate() {
        let rec = [u(t.idx.len()), u(a.len()), u(blk)];
        t.idx[head + 3 * b..][..3].copy_from_slice(&rec);
        t.idx.extend(a.iter().map(|&a| u(a)));
        blk += 9 * a.len() * a.len();
    }
    // pairs of slots that contribute to a 3x3 entry of a block
    let start: Vec<usize> = blocks
        .atoms
        .iter()
        .scan(0, |s, a| {
            let v = *s;
            *s += a.len() * a.len();
            Some(v)
        })
        .collect();
    let nentries: usize = blocks.atoms.iter().map(|a| a.len() * a.len()).sum();
    let mut lists: Vec<Vec<u32>> = vec![Vec::new(); nentries];
    let mut slot = 0;
    let mut nterms = 0;
    for (kind, (atoms, _)) in blocks.src.kinds(blocks.form).iter().enumerate() {
        let na = atoms.len();
        let cnt = atoms[0].len();
        nterms += cnt;
        // stretch-bends do not enter the blocks
        if blocks.form == Form::Mmff && kind == 2 {
            slot += na * cnt;
            continue;
        }
        for t in 0..cnt {
            for (p, a) in atoms.iter().enumerate() {
                for (q, b) in atoms.iter().enumerate() {
                    let (a, b) = (blocks.place[a[t] as usize], blocks.place[b[t] as usize]);
                    if a.0 == b.0 {
                        let e = start[a.0] + a.1 * blocks.atoms[a.0].len() + b.1;
                        lists[e].extend([u(slot + p), u(slot + q)]);
                    }
                }
            }
            slot += na;
        }
    }
    let mut firsts = Vec::with_capacity(nentries);
    for l in &lists {
        let f = u(t.idx.len());
        t.idx.extend(l);
        firsts.push([f, u(t.idx.len())]);
    }
    let entries = t.idx.len();
    for (b, a) in blocks.atoms.iter().enumerate() {
        let at = t.idx[head + 3 * b + 2];
        for (i, &ai) in a.iter().enumerate() {
            for (j, &aj) in a.iter().enumerate() {
                let [f, l] = firsts[start[b] + i * a.len() + j];
                let to = at + u(9 * i * a.len() + 3 * j);
                t.idx.extend([u(ai), u(aj), to, u(3 * a.len()), f, l]);
            }
        }
    }
    let ids = t.idx.len();
    let (words, keys) = pair_numbers(blocks, n, stride)?;
    t.idx.extend(words);
    let mut kinds = vec![[0.0; 4]];
    for (p, flag) in keys {
        let [a, b, c] = p.map(f32::from_bits);
        kinds.push([a, b, c, f32::from(u8::from(flag))]);
    }
    let params = ParamsGpu {
        n: u(n),
        nblocks: u(blocks.atoms.len()),
        nslots: u(packed.nslots),
        hdr: packed.hdr,
        inc,
        ids: u(ids),
        blocks: u(head),
        place,
        entries: u(entries),
        kinds: u(n * NVEC),
        stride: u(stride),
        // set by `Device::descend`
        max_iters: 0,
        unit: 0.0,
        gtol: 0.0,
        max_step: 0.0,
        damping: 0.0,
        cutoff2: (BLOCK_CUTOFF * BLOCK_CUTOFF) as f32,
        pad: [0; 3],
    };
    Some(System {
        tables: t,
        params,
        kinds,
        nterms,
        nentries,
        blk,
    })
}

/// An aggregate with its tables on the GPU, for any number of minimizations.
pub(crate) struct Aggregate<'a> {
    ff: &'a FastForceField,
    blocks: Blocks<'a>,
    /// `None`: the system does not suit the GPU.
    device: Option<Mutex<Device>>,
}

/// Buffers of a system.
struct Device {
    ctx: GpuContext,
    stages: Stages,
    params: ParamsGpu,
    nterms: usize,
    nentries: usize,
    uniform: wgpu::Buffer,
    pos: wgpu::Buffer,
    vecs: wgpu::Buffer,
    ctl: wgpu::Buffer,
    group: wgpu::BindGroup,
    back: [wgpu::Buffer; 2],
    out: wgpu::Buffer,
}

impl<'a> Aggregate<'a> {
    pub fn new(gpu: &GpuMinimizer, ff: &'a FastForceField) -> Result<Aggregate<'a>> {
        let blocks = Blocks::new(ff)?;
        let device = if blocks.place.len() <= MAX_ATOMS {
            system(&blocks).and_then(|s| Device::new(gpu, &blocks, s))
        } else {
            None
        };
        Ok(Aggregate {
            ff,
            blocks,
            device: device.map(Mutex::new),
        })
    }

    pub fn minimize(&self, pos: &mut [f64], opts: &AggregateOptions) -> AggregateResult {
        aggregate::best_of(pos, opts, |x, o| self.descend(x, o))
    }

    fn descend(&self, pos: &mut [f64], opts: &AggregateOptions) -> AggregateResult {
        let mut before = (0, 0);
        if let Some(device) = &self.device {
            let mut g = vec![0.0; pos.len()];
            let e = self.ff.energy_grad(pos, &mut g);
            before.1 += 1;
            // clashes would exceed the range of the integers
            if e.is_finite() && aggregate::largest(&g) > TAME {
                let tame = AggregateOptions {
                    grad_tol: TAME.max(opts.grad_tol),
                    ..opts.clone()
                };
                let r = aggregate::descend(self.ff, &self.blocks, pos, &tame);
                before = (r.iterations, before.1 + r.evaluations);
            }
            if e.is_finite() && before.0 < opts.max_iters {
                let left = AggregateOptions {
                    max_iters: opts.max_iters - before.0,
                    ..opts.clone()
                };
                let d = device.lock().unwrap_or_else(|e| e.into_inner());
                let h = d.descend(pos, &left, None);
                before.0 += h.iter as usize;
                before.1 += h.evals as usize;
            }
        }
        let rest = AggregateOptions {
            max_iters: opts.max_iters.saturating_sub(before.0),
            ..opts.clone()
        };
        let r = aggregate::descend(self.ff, &self.blocks, pos, &rest);
        AggregateResult {
            iterations: r.iterations + before.0,
            evaluations: r.evaluations + before.1,
            ..r
        }
    }
}

impl GpuMinimizer {
    /// Minimizes one large aggregate (hundreds to thousands of atoms; `pos`:
    /// flat coordinates, changed in place) with preconditioned L-BFGS on the
    /// GPU.
    ///
    /// Same energy (all pairs), convergence test and result as
    /// [`aggregate::minimize_aggregate`], which finishes the structure in
    /// `f64` and also takes over what the GPU cannot do: more than 30,000
    /// atoms, more than 65,000 different kinds of atom pairs (a large
    /// molecule in which every atom has its own charge) or too little GPU
    /// memory. [`AggregateOptions::memory`] is always 10 on the GPU.
    ///
    /// ```no_run
    /// use molecule_optimizer_rs::fast::aggregate::AggregateOptions;
    /// use molecule_optimizer_rs::fast::gpu::{GpuContext, GpuMinimizer};
    /// use molecule_optimizer_rs::fast::{FastBuilder, FastOptions};
    /// use molecule_optimizer_rs::ff::mmff::MmffBuilder;
    /// # fn f(droplet: molecule_optimizer_rs::Molecule) -> molecule_optimizer_rs::Result<()> {
    /// let mmff = MmffBuilder { ignore_interfrag_interactions: false, ..Default::default() };
    /// let ff = FastBuilder::new(mmff, FastOptions::exact()).build_fast(&droplet, &[])?;
    /// let gpu = GpuMinimizer::new(&GpuContext::new_blocking()?);
    /// let mut pos = droplet.flat_coords();
    /// let r = gpu.minimize_aggregate(&ff, &mut pos, &AggregateOptions::default())?;
    /// println!("{} {}", r.energy, r.converged);
    /// # Ok(()) }
    /// ```
    pub fn minimize_aggregate(
        &self,
        ff: &FastForceField,
        pos: &mut [f64],
        opts: &AggregateOptions,
    ) -> Result<AggregateResult> {
        aggregate::check(ff, pos)?;
        Ok(Aggregate::new(self, ff)?.minimize(pos, opts))
    }
}

impl Device {
    /// `None` if the system does not fit.
    fn new(gpu: &GpuMinimizer, blocks: &Blocks, sys: System) -> Option<Device> {
        let ctx = &gpu.ctx;
        let n = blocks.place.len();
        let limit = ctx
            .limits()
            .max_buffer_size
            .min(ctx.limits().max_storage_buffer_binding_size);
        let nvecs = 16 * (n * NVEC + sys.kinds.len());
        let most = [4 * sys.tables.idx.len(), 4 * sys.blk, nvecs];
        if most.iter().any(|&b| b as u64 > limit) {
            return None;
        }
        let stages = {
            let mut p = gpu.agg_pipes.lock().unwrap_or_else(|e| e.into_inner());
            p[blocks.form as usize]
                .get_or_insert_with(|| stages(ctx, blocks.form))
                .clone()
        };
        let uniform = util::uniform(ctx, "aggregate params", size_of::<ParamsGpu>());
        let idx = upload(ctx, "aggregate idx", &sys.tables.idx);
        let par = upload(ctx, "aggregate par", &sys.tables.par);
        let pos = util::storage(ctx, "aggregate pos", 32 * n);
        let vecs = util::storage(ctx, "aggregate vecs", nvecs);
        let kinds = bytemuck::cast_slice(&sys.kinds);
        ctx.queue()
            .write_buffer(&vecs, 16 * (n * NVEC) as u64, kinds);
        let slots = util::storage(ctx, "aggregate slots", 32 * sys.params.nslots as usize);
        let blk = util::storage(ctx, "aggregate blocks", 4 * sys.blk);
        // partial sums of `dots`, or one per atom
        let nred = (n.div_ceil(SLICE) * (NDOT + M * M)).max(n);
        let red = util::storage(ctx, "aggregate sums", 16 * nred);
        let head = size_of::<Head>();
        let ctl = util::storage(ctx, "aggregate ctl", head + 4 * (2 * M + 2 * M * M));
        let group = util::seq_bind_group(
            ctx,
            "aggregate",
            &stages.layout,
            &[&uniform, &idx, &par, &pos, &vecs, &slots, &blk, &red, &ctl],
        );
        Some(Device {
            ctx: ctx.clone(),
            stages,
            params: sys.params,
            nterms: sys.nterms,
            nentries: sys.nentries,
            uniform,
            pos,
            vecs,
            ctl,
            group,
            back: [0, 1].map(|_| util::readback(ctx, "aggregate readback", head)),
            out: util::readback(ctx, "aggregate result", 32 * n),
        })
    }

    /// Workgroups of pass `k`; `all`: with new blocks.
    fn groups(&self, k: usize, all: bool) -> [u32; 2] {
        let n = self.params.n as usize;
        let ndots = NDOT + if all { M * M } else { 0 };
        match NAMES[k] {
            "bonded" | "internals" => grid(self.nterms.div_ceil(64)),
            "assemble" => grid(self.nentries.div_ceil(64)),
            "atoms" | "diagonal" => [u(n.div_ceil(64 / SPLIT)), 1],
            "invert" => [self.params.nblocks, 1],
            "dots" => [u(ndots.div_ceil(64)), u(n.div_ceil(SLICE))],
            "control" | "solve" => [1, 1],
            _ => [u(n.div_ceil(64)), 1],
        }
    }

    /// Records and submits `evals` evaluations, `first` = number of the first.
    fn submit(&self, to: &wgpu::Buffer, first: usize, evals: usize, refresh: usize) {
        let mut enc = self
            .ctx
            .device()
            .create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &self.group, &[]);
            for i in first..first + evals {
                let all = i % refresh.max(1) == 0;
                for (k, p) in self.stages.pipes[usize::from(all)].iter().enumerate() {
                    if !all && RENEW.contains(&k) {
                        continue;
                    }
                    let [x, y] = self.groups(k, all);
                    if x * y > 0 {
                        pass.set_pipeline(p);
                        pass.dispatch_workgroups(x, y, 1);
                    }
                }
            }
        }
        enc.copy_buffer_to_buffer(&self.ctl, 0, to, 0, size_of::<Head>() as u64);
        self.ctx.queue().submit([enc.finish()]);
    }

    /// Minimizes as far as `f32` gets. `probe`: only evaluates and returns
    /// the gradient there.
    fn descend(
        &self,
        pos: &mut [f64],
        opts: &AggregateOptions,
        probe: Option<&mut Vec<f32>>,
    ) -> Head {
        let ctx = &self.ctx;
        let n = pos.len() / 3;
        let mut center = [0.0; 3];
        for a in pos.as_chunks::<3>().0 {
            (0..3).for_each(|d| center[d] += a[d] / n as f64);
        }
        // fixed point: differences between any two atoms fit, with 8 Å of
        // room around the system
        let reach = pos
            .iter()
            .enumerate()
            .fold(0.0f64, |m, (i, x)| m.max((x - center[i % 3]).abs()));
        let unit = ((2.0 * reach + 16.0).log2().ceil() - 31.0).exp2();
        let mut x: Vec<[i32; 4]> = pos
            .as_chunks::<3>()
            .0
            .iter()
            .map(|a| {
                let f = |d: usize| ((a[d] - center[d]) / unit).round() as i32;
                [f(0), f(1), f(2), 0]
            })
            .collect();
        x.extend_from_within(..);
        let params = ParamsGpu {
            unit: unit as f32,
            max_iters: opts.max_iters.min(u32::MAX as usize) as u32,
            gtol: if probe.is_some() {
                f32::INFINITY
            } else {
                (0.8 * opts.grad_tol) as f32
            },
            max_step: opts.max_step as f32,
            damping: opts.damping as f32,
            ..self.params
        };
        let q = ctx.queue();
        q.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params));
        q.write_buffer(&self.pos, 0, bytemuck::cast_slice(&x));
        q.write_buffer(&self.ctl, 0, &vec![0; self.ctl.size() as usize]);
        let evals = if probe.is_some() { 1 } else { EVALS };
        self.submit(&self.back[0], 0, evals, opts.refresh);
        let mut done = evals;
        let mut k = 0;
        let h = loop {
            self.submit(&self.back[1 - k], done, evals, opts.refresh);
            done += evals;
            util::map_blocking(ctx, &self.back[k], size_of::<Head>());
            let mut h = [<Head as bytemuck::Zeroable>::zeroed()];
            util::read_mapped(&self.back[k], 0, &mut h);
            self.back[k].unmap();
            if h[0].status > RUNNING {
                break h[0];
            }
            k = 1 - k;
        };
        // current structure (and the gradient there)
        let size = 16 * n as u64;
        let at = size * u64::from(h.cur);
        let mut enc = ctx.device().create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.pos, at, &self.out, 0, size);
        enc.copy_buffer_to_buffer(&self.vecs, at, &self.out, size, size);
        ctx.queue().submit([enc.finish()]);
        util::map_blocking(ctx, &self.out, 32 * n);
        let x = &mut x[..n];
        util::read_mapped(&self.out, 0, x);
        if let Some(g) = probe {
            g.resize(4 * n, 0.0);
            util::read_mapped(&self.out, 16 * n, g);
        }
        self.out.unmap();
        for (a, x) in pos.as_chunks_mut::<3>().0.iter_mut().zip(x) {
            for d in 0..3 {
                a[d] = f64::from(x[d]) * unit + center[d];
            }
        }
        h
    }
}

/// Workgroups as a grid within the limits of a dispatch.
fn grid(groups: usize) -> [u32; 2] {
    let x = groups.min(util::MAX_GROUPS_X as usize);
    [u(x), if x == 0 { 0 } else { u(groups.div_ceil(x)) }]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fast::{FastBuilder, FastOptions};
    use crate::ff::ForceFieldBuilder;
    use crate::ff::gaff::{GaffBuilder, GaffVariant};
    use crate::ff::mmff::{DielectricModel, MmffBuilder};
    use crate::ff::uff::UffBuilder;
    use crate::{Molecule, calc::assembly::combine_molecules};

    /// Benchmark molecules side by side, far from the origin.
    fn aggregate() -> Molecule {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/benches/data/set/initial.sdf");
        let mols = crate::io::read_sdf(&std::fs::read_to_string(path).unwrap()).unwrap();
        // (18-crown-6 starts with a straight angle that ought to be bent)
        let parts: Vec<(Molecule, usize)> = mols
            .into_iter()
            .filter(|m| {
                let ff = FastBuilder::new(MmffBuilder::default(), FastOptions::exact());
                ff.build_fast(m, &[]).is_ok_and(|ff| {
                    let mut g = vec![0.0; 3 * m.num_atoms()];
                    ff.energy_grad(&m.flat_coords(), &mut g);
                    aggregate::largest(&g) < 1000.0
                })
            })
            .step_by(9)
            .take(27)
            .map(|m| (m, 1))
            .collect();
        let mut all = combine_molecules(&parts);
        let mut x = all.flat_coords();
        let mut o = 0;
        for (k, (m, _)) in parts.iter().enumerate() {
            let n = 3 * m.num_atoms();
            let shift = [k % 3, k / 3 % 3, k / 9].map(|c| 14.0 * c as f64 + 50.0);
            for (i, v) in x[o..o + n].iter_mut().enumerate() {
                *v += shift[i % 3];
            }
            o += n;
        }
        all.set_flat_coords(&x);
        all
    }

    fn check<B: ForceFieldBuilder + 'static>(gpu: &GpuMinimizer, mol: &Molecule, builder: B) {
        let ff = FastBuilder::new(builder, FastOptions::exact())
            .build_fast(mol, &[])
            .unwrap();
        let opts = AggregateOptions::default();
        let mut x = mol.flat_coords();
        let mut g = Vec::new();
        let a = Aggregate::new(gpu, &ff).unwrap();
        let device = a.device.as_ref().unwrap().lock().unwrap();
        let h = device.descend(&mut x, &opts, Some(&mut g));
        drop(device);
        let mut r = vec![0.0; x.len()];
        let e = ff.energy_grad(&x, &mut r);
        let eg = (f64::from(h.e_hi) * 65536.0 + f64::from(h.e_lo)) / 1048576.0;
        assert!((e - eg).abs() < 2e-3 + 2e-6 * e.abs(), "{e} {eg}");
        for (a, b) in g.as_chunks::<4>().0.iter().zip(r.as_chunks::<3>().0) {
            for d in 0..3 {
                assert!((f64::from(a[d]) - b[d]).abs() < 2e-3, "{a:?} {b:?}");
            }
        }
        // both ways to a minimum
        let mut y = x.clone();
        let c = aggregate::minimize_aggregate(&ff, &mut x, &opts).unwrap();
        let g = gpu.minimize_aggregate(&ff, &mut y, &opts).unwrap();
        assert!(c.converged && g.converged, "{c:?} {g:?}");
        assert_eq!(g.energy, ff.energy(&y));
        assert!(g.energy < e - 0.8 * (e - c.energy), "{e} {c:?} {g:?}");
    }

    #[test]
    fn matches_cpu() {
        let Ok(ctx) = GpuContext::new_blocking() else {
            eprintln!("note: skipping GPU test: no adapter");
            return;
        };
        let gpu = GpuMinimizer::new(&ctx);
        let mol = aggregate();
        let mmff = |dielectric_model| MmffBuilder {
            ignore_interfrag_interactions: false,
            dielectric_model,
            ..Default::default()
        };
        check(&gpu, &mol, mmff(DielectricModel::Constant));
        check(&gpu, &mol, mmff(DielectricModel::Distance));
        check(
            &gpu,
            &mol,
            UffBuilder {
                ignore_interfrag_interactions: false,
                ..Default::default()
            },
        );
        let charges = (0..mol.num_atoms())
            .map(|i| [0.31, -0.22, 0.08, -0.17][i % 4])
            .collect();
        check(
            &gpu,
            &mol,
            GaffBuilder::new(GaffVariant::Gaff2).with_charges(charges),
        );
    }
}
