//! Minimization of one large aggregate on the GPU: the algorithm of
//! [`crate::fast::aggregate`] with all of its parts in compute passes.
//!
//! There is no cutoff. All pairs are evaluated whenever the blocks are
//! renewed; in the steps between, pairs of distant molecules keep the forces
//! they had then (their energy is linear), and lists hold the other pairs. A
//! descent only ends at a structure whose gradient over all pairs is small,
//! so the minima are those of the full energy. The parameters of a pair are
//! looked up by a 16-bit number in an `n x n` matrix. Positions are 32-bit fixed-point numbers, so that
//! distances keep their digits far from the origin, and energies are summed
//! as integers. The CPU finishes the structure in `f64`.

use super::GpuContext;
use super::minimize::{
    Form, GpuMinimizer, Layout, NEW, Tables, layout_consts, restore_fixed, terms, u, upload,
};
use super::util::{self, Bind, Const};
use crate::error::Result;
use crate::fast::FastForceField;
use crate::fast::aggregate::{self, AggregateOptions, AggregateResult, BLOCK_CUTOFF, Blocks};
use crate::ff::ForceField;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU32, Ordering};

const SHADER: &str = include_str!("shaders/aggregate.wgsl");
/// L-BFGS memory.
const M: usize = 7;
/// Vectors per system.
const NVEC: usize = 5 + 3 * M;
/// Bytes of the shader's `Ctl`.
const CTL: usize = size_of::<Head>() + 4 * (2 * M + 2 * M * M);
/// Dot products per step without new blocks, and atoms per partial sum.
const NDOT: usize = 5 * M + 1;
const SLICE: usize = 32;
/// Invocations per atom in the loops over all pairs.
const SPLIT: usize = 64;
/// Evaluations per submission; two submissions are under way at a time.
const EVALS: usize = 40;
const RUNNING: u32 = 1;
const CONVERGED: u32 = 2;
const STALLED: u32 = 4;
const WAITING: u32 = 5;
/// Most descents side by side for one call of `minimize_aggregate`.
const MAX_LANES: usize = 4;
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
    gtol: f32,
    damping: f32,
    cutoff2: f32,
    nblk: u32,
    nred: u32,
    lists: u32,
    lanes: u32,
    near: f32,
    nkinds: u32,
    list: u32,
    pad: [u32; 2],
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
    unit: f32,
    fresh: u32,
    max_step: f32,
    stalls: u32,
    near: f32,
    ref_hi: i32,
    ref_lo: i32,
    rises: u32,
    pad: [u32; 3],
}

/// Molecules with a smaller gap (Å) between their boxes are near: their pairs
/// are evaluated in every step, all others when the blocks are renewed.
const NEAR: f32 = 6.0;
/// Invocations per atom in the loop over near pairs.
const NEAR_SPLIT: usize = 16;
/// Most near pairs of an atom.
const LIST: usize = 2047;

const NAMES: [&str; 16] = [
    "bonded",
    "atoms",
    "control",
    "bonded_cur",
    "boxes",
    "exact",
    "refit",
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
const RENEW: std::ops::Range<usize> = 3..11;

/// Pipelines of every pass for a common step and one that renews the blocks.
#[derive(Clone)]
pub(super) struct Stages {
    layout: wgpu::BindGroupLayout,
    pipes: [Vec<wgpu::ComputePipeline>; 2],
}

fn stages(ctx: &GpuContext, terms_of: &Layout) -> Stages {
    let mut kinds = [Bind::ReadWrite; 9];
    kinds[0] = Bind::Uniform;
    kinds[1] = Bind::Read;
    kinds[2] = Bind::Read;
    let layout = util::seq_layout(ctx, "aggregate", &kinds);
    let terms = terms(terms_of);
    let pipes = [false, true].map(|all| {
        let mut consts = vec![
            ("M", Const::U(M as u32)),
            ("MM", Const::U((M * M) as u32)),
            ("SLICE", Const::U(SLICE as u32)),
            ("SPLIT", Const::U(SPLIT as u32)),
            ("NEAR_SPLIT", Const::U(NEAR_SPLIT as u32)),
            ("ALL", Const::B(all)),
            ("NEW", Const::U(NEW)),
            ("RUNNING", Const::U(RUNNING)),
            ("CONVERGED", Const::U(CONVERGED)),
            ("MAX_ITERS", Const::U(3)),
            ("WAITING", Const::U(WAITING)),
            ("STALLED", Const::U(STALLED)),
        ];
        consts.extend(layout_consts(terms_of));
        let h = util::header(&consts);
        let m = util::module(ctx, "aggregate", &[&h, SHADER, &terms]);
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

/// Remembers the last values by a cheap hash: most pairs of an aggregate
/// repeat a few hundred parameter sets.
struct Memo(Vec<(Key, u16)>);

impl Memo {
    fn new() -> Memo {
        Memo(vec![(([u32::MAX; 3], true), 0); 1024])
    }

    fn get(&mut self, k: Key, find: impl FnOnce() -> u16) -> u16 {
        let h = (k.0[0] ^ k.0[1].rotate_left(11) ^ k.0[2].rotate_left(22))
            .wrapping_mul(0x9e37_79b9)
            >> 22;
        let e = &mut self.0[h as usize];
        if e.0 != k {
            *e = (k, find());
        }
        e.1
    }
}

/// Numbers of the distinct parameter sets (from 1) in an `n x n` matrix, two
/// per word (appended to `idx`), and the sets. `None` if there are too many.
fn pair_numbers(blocks: &Blocks, n: usize, stride: usize, idx: &mut Vec<u32>) -> Option<Vec<Key>> {
    let pair = |t: usize| {
        let (i, j, flag, p) = blocks.pairs.get(t);
        (
            i as usize,
            j as usize,
            (p.map(|x| (x as f32).to_bits()), flag),
        )
    };
    let parts = blocks.pairs.parts();
    let sets: Vec<HashSet<Key>> = parts
        .par_iter()
        .map(|c| {
            let mut m = HashSet::new();
            let mut memo = Memo::new();
            for k in c.clone().map(|t| pair(t).2) {
                memo.get(k, || {
                    m.insert(k);
                    0
                });
                if m.len() > usize::from(u16::MAX) {
                    break;
                }
            }
            m
        })
        .collect();
    let mut keys: Vec<Key> = sets.into_iter().flatten().collect();
    keys.sort_unstable();
    keys.dedup();
    if keys.len() >= usize::from(u16::MAX) {
        return None;
    }
    let numbers: HashMap<Key, u16> = keys.iter().copied().zip(1..).collect();
    let start = idx.len();
    idx.resize(start + n * stride / 2, 0);
    // two pairs can share a word
    let words = as_atomic(&mut idx[start..]);
    parts.par_iter().for_each(|c| {
        let mut memo = Memo::new();
        for (i, j, k) in c.clone().map(pair) {
            let v = u32::from(memo.get(k, || numbers[&k]));
            for at in [i * stride + j, j * stride + i] {
                words[at / 2].fetch_or(v << (16 * (at % 2)), Ordering::Relaxed);
            }
        }
    });
    Some(keys)
}

/// The same memory for several writers.
fn as_atomic(v: &mut [u32]) -> &[AtomicU32] {
    // Safety: same size and alignment (checked), and the exclusive borrow
    // lasts as long as the result.
    const { assert!(align_of::<AtomicU32>() == align_of::<u32>()) };
    unsafe { std::slice::from_raw_parts(v.as_mut_ptr().cast(), v.len()) }
}

fn system(blocks: &Blocks) -> Option<System> {
    let n = blocks.place.len();
    let stride = n.next_multiple_of(2);
    let mut t = Tables::default();
    let (packed, _) = t.pack_terms(&blocks.src, &blocks.layout);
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
    // counting first, then filling
    let kinds = blocks.src.kinds(&blocks.layout);
    let nterms = kinds.iter().map(|k| k.0[0].len()).sum();
    let visit = |f: &mut dyn FnMut(usize, usize, usize)| {
        let mut slot = 0;
        for (kind, (atoms, _)) in kinds.iter().enumerate() {
            let na = atoms.len();
            // stretch-bends do not enter the blocks
            if blocks.form == Form::Mmff && kind == 2 {
                slot += na * atoms[0].len();
                continue;
            }
            for t in 0..atoms[0].len() {
                for (p, a) in atoms.iter().enumerate() {
                    let i = a[t];
                    let a = blocks.place[i as usize];
                    let row = start[a.0] + a.1 * blocks.atoms[a.0].len();
                    for (q, b) in atoms.iter().enumerate() {
                        let j = b[t];
                        let b = blocks.place[j as usize];
                        if a.0 == b.0 && blocks.in_blocks(kind, [p, q], [i, j]) {
                            f(row + b.1, slot + p, slot + q);
                        }
                    }
                }
                slot += na;
            }
        }
    };
    let mut first = vec![0; nentries + 1];
    visit(&mut |e, _, _| first[e + 1] += 2);
    let mut at = t.idx.len();
    for f in &mut first {
        at += *f;
        *f = at;
    }
    t.idx.resize(at, 0);
    let mut end = first.clone();
    visit(&mut |e, p, q| {
        t.idx[end[e]] = u(p);
        t.idx[end[e] + 1] = u(q);
        end[e] += 2;
    });
    let entries = t.idx.len();
    for (b, a) in blocks.atoms.iter().enumerate() {
        let at = t.idx[head + 3 * b + 2];
        for (i, &ai) in a.iter().enumerate() {
            for (j, &aj) in a.iter().enumerate() {
                let e = start[b] + i * a.len() + j;
                let (f, l) = (u(first[e]), u(first[e + 1]));
                let to = at + u(9 * i * a.len() + 3 * j);
                t.idx.extend([u(ai), u(aj), to, u(3 * a.len()), f, l]);
            }
        }
    }
    let ids = t.idx.len();
    let keys = pair_numbers(blocks, n, stride, &mut t.idx)?;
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
        kinds: 0,
        stride: u(stride),
        // set by `Device::descend`
        max_iters: 0,
        gtol: 0.0,
        damping: 0.0,
        cutoff2: (BLOCK_CUTOFF * BLOCK_CUTOFF) as f32,
        nblk: u(blk),
        nred: 0,
        lists: 0,
        lanes: 0,
        near: NEAR,
        nkinds: u(kinds.len()),
        list: u(n.min(LIST)),
        pad: [0; 2],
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
    device: Option<Device>,
}

/// Buffers of a system.
struct Device {
    ctx: GpuContext,
    stages: Stages,
    params: ParamsGpu,
    /// Origin of the positions; `None`: their centroid.
    anchor: Option<[f64; 3]>,
    nterms: usize,
    nentries: usize,
    /// Descents side by side.
    lanes: usize,
    uniform: wgpu::Buffer,
    pos: wgpu::Buffer,
    vecs: wgpu::Buffer,
    ctl: wgpu::Buffer,
    /// The inverse blocks, read back by a test.
    #[cfg_attr(not(test), allow(dead_code))]
    blk: wgpu::Buffer,
    group: wgpu::BindGroup,
    back: [wgpu::Buffer; 2],
}

/// A minimization to do: label, coordinates and longest step.
pub(crate) type Task<T> = (T, Vec<f64>, f64);
/// A minimization done.
pub(crate) type Done<T> = (T, Vec<f64>, AggregateResult);

impl<'a> Aggregate<'a> {
    /// `lanes`: minimizations that run side by side, which use the GPU better.
    pub fn new(gpu: &GpuMinimizer, ff: &'a FastForceField, lanes: usize) -> Result<Aggregate<'a>> {
        let blocks = Blocks::new(ff)?;
        let device = if blocks.place.len() <= MAX_ATOMS {
            system(&blocks).and_then(|s| Device::new(gpu, &blocks, s, lanes))
        } else {
            None
        };
        Ok(Aggregate { ff, blocks, device })
    }

    /// Minimizes what `next` returns until it returns `None` for every lane.
    /// `next` gets the result of the lane that asks (`None`: a first task).
    pub fn run<T>(
        &self,
        opts: &AggregateOptions,
        next: &mut dyn FnMut(Option<Done<T>>) -> Option<Task<T>>,
    ) {
        let finish = |(label, mut x, max_step): Task<T>, before: (usize, usize)| {
            let rest = AggregateOptions {
                max_iters: opts.max_iters.saturating_sub(before.0),
                max_step,
                ..opts.clone()
            };
            let r = aggregate::descend(self.ff, &self.blocks, &mut x, &rest);
            let r = AggregateResult {
                iterations: r.iterations + before.0,
                evaluations: r.evaluations + before.1,
                ..r
            };
            (label, x, r)
        };
        let Some(device) = &self.device else {
            let mut task = next(None);
            while let Some(t) = task {
                task = next(Some(finish(t, (0, 0))));
            }
            return;
        };
        // label, longest step, iterations and evaluations before the GPU,
        // and the start if atoms are fixed
        type Lane<T> = Option<(T, f64, (usize, usize), Vec<f64>)>;
        let mut lanes: Vec<Lane<T>> = (0..device.lanes).map(|_| None).collect();
        device.run(opts, false, &mut |lane, done| {
            let mut result = done.map(|(h, mut x, _)| {
                let (label, max_step, before, start) = lanes[lane].take().expect("lane in use");
                restore_fixed(self.ff, &mut x, &start);
                let made = (h.iter as usize, before.1 + h.evals as usize);
                finish((label, x, max_step), made)
            });
            loop {
                let (label, mut x, max_step) = next(result.take())?;
                let mut before = (0, 1);
                let mut g = vec![0.0; x.len()];
                let e = self.ff.energy_grad(&x, &mut g);
                // clashes would exceed the range of the integers
                if e.is_finite() && aggregate::largest(&g) > TAME {
                    let tame = AggregateOptions {
                        grad_tol: TAME.max(opts.grad_tol),
                        max_step,
                        ..opts.clone()
                    };
                    let r = aggregate::descend(self.ff, &self.blocks, &mut x, &tame);
                    before = (r.iterations, 1 + r.evaluations);
                }
                if !e.is_finite() || before.0 >= opts.max_iters {
                    result = Some(finish((label, x, max_step), before));
                    continue;
                }
                let start = if self.ff.fixed_points().is_empty() {
                    Vec::new()
                } else {
                    x.clone()
                };
                lanes[lane] = Some((label, max_step, before, start));
                return Some((x, max_step, before.0));
            }
        });
    }

    /// Minimizes `pos`; see [`AggregateOptions::attempts`].
    pub fn minimize(&self, pos: &mut [f64], opts: &AggregateOptions) -> AggregateResult {
        let start = pos.to_vec();
        let mut steps = aggregate::attempts(opts);
        let mut all = Vec::new();
        self.run(opts, &mut |done| {
            all.extend(done);
            steps.next().map(|(k, s)| (k, start.clone(), s))
        });
        // the order in which they end does not matter
        all.sort_by_key(|d| d.0);
        aggregate::lowest(pos, all.into_iter().map(|d| (d.1, d.2)))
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
    /// memory. [`AggregateOptions::memory`] is always 7 on the GPU.
    /// The attempts run side by side. Constraints, fixed atoms and
    /// [custom torsions](crate::ff::custom::CustomTorsion) are supported.
    ///
    /// ```no_run
    /// use molecule_optimizer_rs::fast::aggregate::AggregateOptions;
    /// use molecule_optimizer_rs::fast::gpu::{GpuContext, GpuMinimizer};
    /// use molecule_optimizer_rs::fast::{FastBuilder, FastOptions};
    /// use molecule_optimizer_rs::ff::mmff::MmffBuilder;
    /// # fn f(droplet: molecule_optimizer_rs::Molecule) -> molecule_optimizer_rs::Result<()> {
    /// let ff = FastBuilder::new(MmffBuilder::default(), FastOptions::exact()).build_fast(&droplet, &[])?;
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
        Ok(Aggregate::new(self, ff, opts.attempts.clamp(1, MAX_LANES))?.minimize(pos, opts))
    }
}

impl Device {
    /// `None` if the system does not fit.
    fn new(gpu: &GpuMinimizer, blocks: &Blocks, mut sys: System, lanes: usize) -> Option<Device> {
        let ctx = &gpu.ctx;
        let n = blocks.place.len();
        let limit = ctx
            .limits()
            .max_buffer_size
            .min(ctx.limits().max_storage_buffer_binding_size);
        if 4 * sys.tables.idx.len() as u64 > limit {
            return None;
        }
        // as many lanes as fit
        let fits = |lanes: usize| {
            let vecs =
                16 * (lanes * (n * NVEC + 2 * sys.params.nblocks as usize) + sys.kinds.len());
            (4 * lanes * (sys.blk + n * (sys.params.list as usize + 1))).max(vecs) as u64 <= limit
        };
        let lanes = (1..=lanes).rev().find(|&l| fits(l))?;
        // partial sums of `dots`, or one per atom
        let nred = (n.div_ceil(SLICE) * (NDOT + M * M)).max(n);
        sys.params.nred = u(nred);
        sys.params.lists = u(lanes * sys.blk);
        sys.params.lanes = u(lanes);
        sys.params.kinds = u(lanes * n * NVEC);
        let layout = &blocks.layout;
        let stages = gpu.agg_pipes.get(layout, || stages(ctx, layout));
        let uniform = util::uniform(ctx, "aggregate params", size_of::<ParamsGpu>());
        let idx = upload(ctx, "aggregate idx", &sys.tables.idx);
        let par = upload(ctx, "aggregate par", &sys.tables.par);
        let pos = util::storage(ctx, "aggregate pos", 48 * n * lanes);
        let vecs = util::storage(
            ctx,
            "aggregate vecs",
            16 * (lanes * (n * NVEC + 2 * sys.params.nblocks as usize) + sys.kinds.len()),
        );
        let kinds = bytemuck::cast_slice(&sys.kinds);
        ctx.queue()
            .write_buffer(&vecs, 16 * u64::from(sys.params.kinds), kinds);
        let slots = util::storage(
            ctx,
            "aggregate slots",
            32 * lanes * sys.params.nslots as usize,
        );
        let blk = util::storage(
            ctx,
            "aggregate blocks",
            4 * lanes * (sys.blk + n * (sys.params.list as usize + 1)),
        );
        let red = util::storage(ctx, "aggregate sums", 16 * lanes * nred);
        let ctl = util::storage(ctx, "aggregate ctl", lanes * CTL);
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
            anchor: blocks.src.anchor,
            nterms: sys.nterms,
            nentries: sys.nentries,
            lanes,
            uniform,
            pos,
            vecs,
            ctl,
            blk,
            group,
            back: [0, 1].map(|_| util::readback(ctx, "aggregate readback", lanes * (CTL + 48 * n))),
        })
    }

    /// Workgroups of pass `k`; `all`: with new blocks.
    fn groups(&self, k: usize, all: bool) -> [u32; 2] {
        let n = self.params.n as usize;
        let ndots = NDOT + if all { M * M } else { 0 };
        match NAMES[k] {
            "bonded" | "bonded_cur" | "internals" => grid(self.nterms.div_ceil(64)),
            "assemble" => grid(self.nentries.div_ceil(64)),
            "atoms" => [u(n.div_ceil(64 / NEAR_SPLIT)), 1],
            "diagonal" => [u(n.div_ceil(64 / SPLIT)), 1],
            "boxes" => [self.params.nblocks.div_ceil(64), 1],
            "exact" => [u(n), 1],
            "apply" => [u(n.div_ceil(8)), 1],
            "invert" => [self.params.nblocks, 1],
            "dots" => [u(ndots.div_ceil(64)), u(n.div_ceil(SLICE))],
            "control" | "refit" | "solve" => [1, 1],
            _ => [u(n.div_ceil(64)), 1],
        }
    }

    /// Records and submits `evals` evaluations of every lane and copies the
    /// state to `to`: control records, positions and (`probe`) gradients.
    fn submit(&self, to: &wgpu::Buffer, evals: usize, refresh: usize, probe: bool) {
        let mut enc = self
            .ctx
            .device()
            .create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &self.group, &[]);
            for i in 0..evals {
                let all = i % refresh.max(1) == 0;
                for (k, p) in self.stages.pipes[usize::from(all)].iter().enumerate() {
                    if !all && RENEW.contains(&k) {
                        continue;
                    }
                    let [x, y] = self.groups(k, all);
                    if x * y > 0 {
                        pass.set_pipeline(p);
                        pass.dispatch_workgroups(x, y, self.lanes as u32);
                    }
                }
            }
        }
        let (n, ctl) = (self.params.n as usize, (self.lanes * CTL) as u64);
        let size = (32 * n * self.lanes) as u64;
        enc.copy_buffer_to_buffer(&self.ctl, 0, to, 0, ctl);
        enc.copy_buffer_to_buffer(&self.pos, 0, to, ctl, size);
        if probe {
            // the two gradients of the first lane
            let g = (32 * n).min(16 * n * self.lanes) as u64;
            enc.copy_buffer_to_buffer(&self.vecs, 0, to, ctl + size, g);
        }
        self.ctx.queue().submit([enc.finish()]);
    }

    /// Starts a task of [`LaneFn`] in a lane; returns origin and unit of its positions.
    fn start(
        &self,
        lane: usize,
        (pos, max_step, iter): &(Vec<f64>, f64, usize),
    ) -> ([f64; 3], f64) {
        let n = pos.len() / 3;
        let center = self.anchor.unwrap_or_else(|| {
            let mut c = [0.0; 3];
            for a in pos.as_chunks::<3>().0 {
                (0..3).for_each(|d| c[d] += a[d] / n as f64);
            }
            c
        });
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
        let q = self.ctx.queue();
        q.write_buffer(&self.pos, (32 * n * lane) as u64, bytemuck::cast_slice(&x));
        self.reset(
            lane,
            Head {
                status: NEW,
                unit: unit as f32,
                max_step: *max_step as f32,
                iter: u(*iter),
                near: self.params.near,
                ..bytemuck::Zeroable::zeroed()
            },
        );
        (center, unit)
    }

    fn reset(&self, lane: usize, head: Head) {
        let mut c = vec![0u8; CTL];
        c[..size_of::<Head>()].copy_from_slice(bytemuck::bytes_of(&head));
        self.ctx
            .queue()
            .write_buffer(&self.ctl, (lane * CTL) as u64, &c);
    }

    /// Minimizes as far as `f32` gets what `next(lane, result of the lane)`
    /// returns (coordinates, longest step, iterations made before); a lane goes on with its next task
    /// while the others work. The path of a task does not depend on the
    /// others. `probe`: only evaluates (one lane) and returns the gradient.
    fn run(&self, opts: &AggregateOptions, probe: bool, next: &mut LaneFn<'_>) {
        let n = self.params.n as usize;
        let params = ParamsGpu {
            max_iters: opts.max_iters.min(u32::MAX as usize) as u32,
            gtol: if probe {
                f32::INFINITY
            } else {
                (0.8 * opts.grad_tol) as f32
            },
            damping: opts.damping as f32,
            ..self.params
        };
        let q = self.ctx.queue();
        q.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params));
        // origin, unit and first submission of the task of every lane
        let mut lanes = Vec::new();
        for lane in 0..self.lanes {
            let task = next(lane, None);
            if task.is_none() {
                let idle = Head {
                    status: STALLED,
                    ..bytemuck::Zeroable::zeroed()
                };
                self.reset(lane, idle);
            }
            lanes.push(task.map(|t| (self.start(lane, &t), 0)));
        }
        let evals = if probe { 1 } else { EVALS };
        let send = |k: usize| self.submit(&self.back[k % 2], evals, opts.refresh, probe);
        if lanes.iter().all(Option::is_none) {
            return;
        }
        send(0);
        send(1);
        let bytes = self.lanes * (CTL + 48 * n);
        let mut x = vec![[0i32; 4]; n];
        for k in 0.. {
            let back = &self.back[k % 2];
            util::map_blocking(&self.ctx, back, bytes);
            let mut ready = Vec::new();
            for (lane, state) in lanes.iter().enumerate() {
                let Some(((center, unit), first)) = *state else {
                    continue;
                };
                let mut h = [<Head as bytemuck::Zeroable>::zeroed()];
                util::read_mapped(back, lane * CTL, &mut h);
                // (submission k may still show the task before)
                if k < first || h[0].status <= RUNNING || h[0].status == WAITING {
                    continue;
                }
                let cur = h[0].cur as usize;
                util::read_mapped(back, self.lanes * CTL + 16 * n * (2 * lane + cur), &mut x);
                let pos = x
                    .iter()
                    .flat_map(|a| [0, 1, 2].map(|d| f64::from(a[d]) * unit + center[d]))
                    .collect();
                let mut g = Vec::new();
                if probe {
                    g.resize(4 * n, 0.0f32);
                    util::read_mapped(back, self.lanes * (CTL + 32 * n) + 16 * n * cur, &mut g);
                }
                ready.push((lane, h[0], pos, g));
            }
            back.unmap();
            for (lane, h, pos, g) in ready {
                // the next submission is number k + 2
                lanes[lane] = next(lane, Some((h, pos, g))).map(|t| (self.start(lane, &t), k + 2));
            }
            if lanes.iter().all(Option::is_none) {
                return;
            }
            send(k);
        }
    }
}

/// See [`Device::run`]: state, coordinates and gradient of a finished task.
type LaneFn<'f> =
    dyn FnMut(usize, Option<(Head, Vec<f64>, Vec<f32>)>) -> Option<(Vec<f64>, f64, usize)> + 'f;

/// Workgroups as a grid within the limits of a dispatch.
fn grid(groups: usize) -> [u32; 2] {
    let x = groups.min(util::MAX_GROUPS_X as usize);
    [u(x), if x == 0 { 0 } else { u(groups.div_ceil(x)) }]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fast::source::test_terms::{constraints, torsions};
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
        check_with(gpu, mol, builder, &[]);
    }

    fn check_with<B: ForceFieldBuilder + 'static>(
        gpu: &GpuMinimizer,
        mol: &Molecule,
        builder: B,
        constraints: &[crate::ff::Constraint],
    ) {
        let ff = FastBuilder::new(builder, FastOptions::exact())
            .build_fast(mol, constraints)
            .unwrap();
        let opts = AggregateOptions::default();
        let mut x = mol.flat_coords();
        let mut g = Vec::new();
        let a = Aggregate::new(gpu, &ff, 2).unwrap();
        let mut start = Some(x.clone());
        let mut state = None;
        a.device
            .as_ref()
            .unwrap()
            .run(&opts, true, &mut |lane, done| {
                if let Some((h, pos, grad)) = done {
                    (x, g) = (pos, grad);
                    state = Some(h);
                }
                start.take_if(|_| lane == 0).map(|x| (x, 0.3, 0))
            });
        let h = state.unwrap();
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
        let start = x.clone();
        let mut y = x.clone();
        let c = aggregate::minimize_aggregate(&ff, &mut x, &opts).unwrap();
        let g = gpu.minimize_aggregate(&ff, &mut y, &opts).unwrap();
        assert!(c.converged && g.converged, "{c:?} {g:?}");
        assert_eq!(g.energy, ff.energy(&y));
        assert!(g.energy < e - 0.8 * (e - c.energy), "{e} {c:?} {g:?}");
        for &i in ff.fixed_points() {
            assert_eq!(y[3 * i..3 * i + 3], start[3 * i..3 * i + 3]);
        }
    }

    /// The inverse blocks of the shader against those of the CPU.
    #[test]
    fn blocks_match_cpu() {
        let Ok(ctx) = GpuContext::new_blocking() else {
            eprintln!("note: skipping GPU test: no adapter");
            return;
        };
        let gpu = GpuMinimizer::new(&ctx);
        let mol = aggregate();
        let mmff = MmffBuilder {
            ignore_interfrag_interactions: false,
            ..Default::default()
        };
        blocks(&gpu, &mol, mmff);
        let uff = UffBuilder {
            ignore_interfrag_interactions: false,
            ..Default::default()
        };
        blocks(&gpu, &mol, uff);
        let q = (0..mol.num_atoms())
            .map(|i| [0.31, -0.22, 0.08, -0.17][i % 4])
            .collect();
        blocks(&gpu, &mol, GaffBuilder::default().with_charges(q));
        let c = constraints(&mol);
        blocks_with(&gpu, &mol, torsions(&mol, MmffBuilder::default()), &c);
        blocks_with(&gpu, &mol, torsions(&mol, UffBuilder::default()), &c);
    }

    fn blocks(gpu: &GpuMinimizer, mol: &Molecule, b: impl ForceFieldBuilder + 'static) {
        blocks_with(gpu, mol, b, &[]);
    }

    fn blocks_with(
        gpu: &GpuMinimizer,
        mol: &Molecule,
        b: impl ForceFieldBuilder + 'static,
        constraints: &[crate::ff::Constraint],
    ) {
        let ctx = &gpu.ctx;
        let ff = FastBuilder::new(b, FastOptions::exact())
            .build_fast(mol, constraints)
            .unwrap();
        let a = Aggregate::new(gpu, &ff, 1).unwrap();
        let x = mol.flat_coords();
        let opts = AggregateOptions {
            max_iters: 1,
            ..Default::default()
        };
        let d = a.device.as_ref().unwrap();
        let mut start = Some(x.clone());
        d.run(&opts, false, &mut |_, _| start.take().map(|x| (x, 0.3, 0)));
        let len: usize = a.blocks.atoms.iter().map(|b| 9 * b.len() * b.len()).sum();
        let back = util::readback(ctx, "blocks", 4 * len);
        let mut enc = ctx.device().create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&d.blk, 0, &back, 0, 4 * len as u64);
        ctx.queue().submit([enc.finish()]);
        util::map_blocking(ctx, &back, 4 * len);
        let mut got = vec![0f32; len];
        util::read_mapped(&back, 0, &mut got);
        let mut at = 0;
        for h in a.blocks.inverse(&x, opts.damping) {
            let top = h.amax();
            for (g, h) in got[at..at + h.len()].iter().zip(h.iter()) {
                assert!((f64::from(*g) - h).abs() < 5e-4 * top, "{g} {h} {top}");
            }
            at += h.len();
        }
    }

    #[test]
    fn extra_terms_match_cpu() {
        let Ok(ctx) = GpuContext::new_blocking() else {
            eprintln!("note: skipping GPU test: no adapter");
            return;
        };
        let gpu = GpuMinimizer::new(&ctx);
        let mol = aggregate();
        let c = constraints(&mol);
        check_with(&gpu, &mol, torsions(&mol, MmffBuilder::default()), &c);
        check_with(&gpu, &mol, torsions(&mol, UffBuilder::default()), &c);
        check_with(&gpu, &mol, torsions(&mol, GaffBuilder::default()), &c);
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
