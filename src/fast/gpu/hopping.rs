//! Basin hopping with whole chains on the GPU (`calc::basin_hopping`).
//!
//! A chain is one workgroup. When a minimization ends, the same invocation
//! tests the result, makes the next move and goes on, so that no chain waits
//! for another one or for the CPU. The CPU uploads tables and starts once,
//! reads the small control records to count the moves, and at the end reads
//! the minima. Two submissions are in flight all the time: the GPU works on
//! one while the CPU looks at the records of the other.
//!
//! The chains go on until all together made the moves asked for, so that the
//! GPU is full to the end; chains with short minimizations make more moves
//! than others. Every submission is a fixed number of evaluations per chain:
//! where it stops does not depend on timing.

use super::minimize::{
    GpuMinimizer, LARGE, Layout, MAX_BYTES, NEW, NVEC, Source, SysGpu, Tables, restore_fixed, u,
    upload,
};
use super::util::{self, Const};
use crate::calc::basin_hopping::{
    BasinHoppingOptions, Chain, Counts, DRAW_STRIDE, GAS_CONSTANT, MAX_DRAWS, MIN_DISTANCE, Moves,
    SAME_ENERGY, seed32,
};
use crate::calc::{to_flat, to_points};
use crate::core::geometry::{V3, add, centroid, sub};
use crate::error::{Error, Result};
use crate::fast::FastForceField;
use crate::ff::ForceField;

const WGSL: &str = include_str!("shaders/hopping.wgsl");
/// Evaluations per submission.
const EVALS: u32 = 50;
/// Energy of an empty place.
const NONE: f32 = 1e30;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ParamsGpu {
    nactive: u32,
    evals: u32,
    max_iters: u32,
    gtol: f32,
    max_step: f32,
    keep: u32,
    tab: u32,
    seed: u32,
    max_torsions: u32,
    probe: u32,
    kt: f32,
    split: [f32; 2],
    ring: f32,
    shift: f32,
    rotation: f32,
    radius: f32,
    first: u32,
    anchored: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CtlGpu {
    status: u32,
    /// Belongs to the optimizer.
    opt: [u32; 10],
    ecur: f32,
    hop: u32,
    accepted: u32,
    structure: u32,
    failed: u32,
}

impl CtlGpu {
    /// Completed moves; the one under way does not count.
    fn made(&self) -> usize {
        self.hop.saturating_sub(1) as usize
    }
}

/// Appends the tables of the moves to `idx` and returns their position.
fn push_moves(idx: &mut Vec<u32>, m: &Moves) -> usize {
    let tab = idx.len();
    idx.resize(tab + 11, 0);
    idx[tab + 10] = u(m.num_movable);
    let set = |idx: &mut Vec<u32>, k: usize, count: usize, recs: Vec<u32>| {
        idx[tab + 2 * k] = u(count);
        idx[tab + 2 * k + 1] = u(idx.len());
        idx.extend(recs);
    };
    let mut recs = Vec::new();
    for t in &m.torsions {
        recs.extend([u(t.axis[0]), u(t.axis[1]), u(idx.len()), u(t.side.len())]);
        idx.extend(t.side.iter().map(|&a| u(a)));
    }
    set(idx, 0, m.torsions.len(), recs);
    let mut recs = Vec::new();
    for r in &m.rings {
        recs.extend([u(idx.len()), u(r.len())]);
        idx.extend(r.iter().flat_map(|&(a, f)| [u(a), f]));
    }
    set(idx, 1, m.rings.len(), recs);
    let mut recs = Vec::new();
    for f in &m.fragments {
        recs.extend([u(idx.len()), u(f.len())]);
        idx.extend(f.iter().map(|&a| u(a)));
    }
    set(idx, 2, m.fragments.len(), recs);
    for (k, q) in [(3, &m.centres), (4, &m.double_bonds)] {
        let recs = q.iter().flatten().map(|&a| u(a)).collect();
        set(idx, k, q.len(), recs);
    }
    tab
}

/// Runs one chain per start. `watch(first chain of the batch, hops made in
/// the batch, lowest current energy)` is called after every submission and
/// returns `false` to stop. `probe`: see the shader; the structures come
/// back as minima.
pub(crate) fn run_chains(
    gpu: &GpuMinimizer,
    ff: &FastForceField,
    moves: &Moves,
    opts: &BasinHoppingOptions,
    starts: &[Vec<V3>],
    probe: u32,
    mut watch: impl FnMut(usize, usize, f64) -> bool,
) -> Result<Vec<Chain>> {
    let src = Source::new(ff, "basin hopping on the GPU")?;
    let layout = Layout::new([&src]);
    let mut tables = Tables::default();
    let packed = tables.pack(&src, &layout);
    let tab = push_moves(&mut tables.idx, moves);
    let ctx = &gpu.ctx;
    let lim = (ctx.limits().max_storage_buffer_binding_size)
        .min(ctx.limits().max_buffer_size)
        .min(MAX_BYTES);
    let n = ff.num_points();
    let per_xyz = n * (1 + opts.keep_per_chain);
    let largest = 16 * (3 * n * n).max(NVEC * n).max(packed.nslots).max(per_xyz) as u64;
    let batch = (lim / largest) as usize;
    if batch == 0 || 4 * tables.idx.len().max(tables.par.len()) as u64 > lim {
        return Err(Error::InvalidArgument(
            "molecule too large for the GPU buffers".into(),
        ));
    }
    let tabs = [
        upload(ctx, "hopping idx", &tables.idx),
        upload(ctx, "hopping par", &tables.par),
    ];
    let pipe = {
        let p = gpu.hop_pipes.get(&layout, || {
            let consts = [
                ("MAX_DRAWS", Const::U(MAX_DRAWS)),
                ("DRAW_STRIDE", Const::U(DRAW_STRIDE)),
                ("MIN_DISTANCE", Const::F(MIN_DISTANCE)),
                ("SAME_ENERGY", Const::F(SAME_ENERGY)),
            ];
            gpu.compile(&layout, &consts, WGSL)
        });
        p[usize::from(n >= LARGE)].clone()
    };

    // anchored chains keep one origin; the others are shifted all the time
    let origin = moves.anchored.then(|| src.origin(&to_flat(&starts[0])));
    let mut chains = Vec::with_capacity(starts.len());
    let mut go = true;
    // equal batches rather than a small last one
    let batch = starts
        .len()
        .div_ceil(starts.len().div_ceil(batch).max(1))
        .max(1);
    for (b, starts) in starts.chunks(batch).enumerate() {
        if !go {
            break;
        }
        let first = b * batch;
        let nc = starts.len();
        let mut xyz = vec![[0.0, 0.0, 0.0, NONE]; nc * per_xyz];
        for (x, s) in xyz.chunks_mut(per_xyz).zip(starts) {
            let c = origin.unwrap_or_else(|| centroid(s));
            for (x, p) in x.iter_mut().zip(s) {
                let d = sub(*p, c);
                *x = [d[0] as f32, d[1] as f32, d[2] as f32, NONE];
            }
        }
        let mut ctls = vec![
            CtlGpu {
                status: NEW,
                ecur: NONE,
                ..bytemuck::Zeroable::zeroed()
            };
            nc
        ];
        let recs: Vec<SysGpu> = (0..nc)
            .map(|k| SysGpu {
                hdr: packed.hdr,
                v0: u(k * NVEC * n),
                f0: u(k * packed.nslots),
                h0: u(k * 3 * n * n),
                x0: u(k * per_xyz),
                id: u(k),
            })
            .collect();
        let params = util::uniform(ctx, "hopping params", size_of::<ParamsGpu>());
        let sys = upload(ctx, "hopping sys", &recs);
        let ctl = upload(ctx, "hopping ctl", &ctls);
        let pos = upload(ctx, "hopping xyz", &xyz);
        let vecs = util::storage(ctx, "hopping vecs", 16 * nc * NVEC * n);
        let slots = util::storage(ctx, "hopping slots", 16 * nc * packed.nslots);
        let hess = util::storage(ctx, "hopping hess", 16 * nc * 3 * n * n);
        let bind = util::seq_bind_group(
            ctx,
            "hopping",
            &gpu.layout,
            &[
                &params, &sys, &tabs[0], &tabs[1], &vecs, &slots, &hess, &pos, &ctl,
            ],
        );
        let ctl_bytes = size_of_val(&ctls[..]);
        let back = [0, 1].map(|_| util::readback(ctx, "hopping ctl readback", ctl_bytes));
        let p = ParamsGpu {
            nactive: u(nc),
            evals: EVALS,
            max_iters: u(opts.hop_max_iters.min(u32::MAX as usize)),
            gtol: opts.hop_grad_tol as f32,
            max_step: 0.3,
            keep: u(opts.keep_per_chain),
            tab: u(tab),
            seed: seed32(opts.seed),
            max_torsions: u(moves.set.max_torsions),
            probe,
            kt: (GAS_CONSTANT * opts.temperature) as f32,
            split: moves.split.map(|x| x as f32),
            ring: moves.set.ring_displacement as f32,
            shift: moves.set.shift as f32,
            rotation: moves.set.rotation as f32,
            radius: moves.max_radius as f32,
            first: u(first),
            anchored: u32::from(moves.anchored),
            pad: 0,
        };
        ctx.queue().write_buffer(&params, 0, bytemuck::bytes_of(&p));
        let submit = |back: &wgpu::Buffer| {
            let mut enc = ctx.device().create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bind, &[]);
                util::dispatch(&mut pass, nc);
            }
            enc.copy_buffer_to_buffer(&ctl, 0, back, 0, ctl_bytes as u64);
            let id = ctx.queue().submit([enc.finish()]);
            back.map_async(wgpu::MapMode::Read, 0..ctl_bytes as u64, |r| {
                r.expect("GPU readback mapping failed");
            });
            id
        };
        let wait = |id: wgpu::SubmissionIndex| {
            ctx.device()
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(id),
                    timeout: None,
                })
                .expect("GPU poll failed");
        };
        let mut ids = [Some(submit(&back[0])), None];
        if probe == 0 {
            ids[1] = Some(submit(&back[1]));
        }
        let mut k = 0;
        let mut stopping = probe != 0;
        while let Some(id) = ids[k].take() {
            wait(id);
            util::read_mapped(&back[k], 0, &mut ctls);
            back[k].unmap();
            let hops: usize = ctls.iter().map(CtlGpu::made).sum();
            // every chain minimized at least its start
            let enough = hops >= nc * opts.num_hops && ctls.iter().all(|c| c.hop > 0);
            let low = ctls.iter().fold(NONE, |m, c| m.min(c.ecur));
            go &= watch(first, hops, f64::from(low));
            if go && !enough && !stopping {
                ids[k] = Some(submit(&back[k]));
            } else {
                stopping = true;
            }
            k = 1 - k;
        }
        let bytes = size_of_val(&xyz[..]);
        let out = util::readback(ctx, "hopping xyz readback", bytes);
        let mut enc = ctx.device().create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&pos, 0, &out, 0, bytes as u64);
        ctx.queue().submit([enc.finish()]);
        util::map_blocking(ctx, &out, bytes);
        util::read_mapped(&out, 0, &mut xyz);
        out.unmap();
        for ((x, c), start) in xyz.chunks(per_xyz).zip(&ctls).zip(starts) {
            let from = if probe == 0 { n } else { 0 };
            let pool = x[from..]
                .chunks(n)
                .filter(|p| p[0][3] < NONE || probe != 0)
                .map(|p| {
                    let o = origin.unwrap_or_default();
                    let v = p.iter().map(|a| add([a[0], a[1], a[2]].map(f64::from), o));
                    let mut v = to_flat(&v.collect::<Vec<V3>>());
                    restore_fixed(ff, &mut v, &to_flat(start));
                    (f64::from(p[0][3]), to_points(&v))
                })
                .collect();
            chains.push(Chain {
                pool,
                counts: Counts {
                    hops: c.made(),
                    accepted: c.accepted as usize,
                    structure: c.structure as usize,
                    failed: c.failed as usize,
                },
            });
        }
    }
    Ok(chains)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calc::basin_hopping::{ACCEPT_DRAW, Draws, HoppingStart, accept, prepare};
    use crate::core::geometry::dist;
    use crate::fast::gpu::GpuContext;
    use crate::fast::{FastBuilder, FastOptions};
    use crate::ff::Constraint;
    use crate::ff::mmff::MmffBuilder;

    fn molecules() -> Vec<crate::Molecule> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/benches/data/set/initial.sdf");
        let all = crate::io::read_sdf(&std::fs::read_to_string(path).unwrap()).unwrap();
        // every tenth molecule, and pairs of molecules
        let mut v: Vec<_> = all.iter().step_by(10).cloned().collect();
        for p in all.chunks(2).step_by(15) {
            let list: Vec<_> = p.iter().map(|m| (m.clone(), 1)).collect();
            v.push(crate::calc::assembly::combine_molecules(&list));
        }
        v
    }

    fn setup(
        m: &crate::Molecule,
        fixed: bool,
    ) -> Option<(FastForceField, Moves, Vec<Vec<V3>>, BasinHoppingOptions)> {
        let opts = BasinHoppingOptions {
            num_chains: 40,
            num_hops: 6,
            start: HoppingStart::RandomPlacement,
            constraints: (0..m.num_atoms())
                .step_by(9)
                .filter(|_| fixed)
                .map(|i| Constraint::Fixed { i })
                .collect(),
            ..Default::default()
        };
        let b = MmffBuilder {
            ignore_interfrag_interactions: false,
            ..Default::default()
        };
        let ff = FastBuilder::new(b, FastOptions::exact())
            .build_fast(m, &opts.constraints)
            .ok()?;
        let (moves, starts) = prepare(m, &opts).ok()?;
        Some((ff, moves, starts, opts))
    }

    /// The shader makes the moves of the CPU.
    #[test]
    fn moves_match_cpu() {
        let Ok(ctx) = GpuContext::new_blocking() else {
            eprintln!("no GPU: skipped");
            return;
        };
        let gpu = GpuMinimizer::new(&ctx);
        let mut kinds = [0; 3];
        let fixed = |m: &crate::Molecule| setup(m, true);
        let free = |m: &crate::Molecule| setup(m, false);
        let all = molecules();
        for (m, s) in (all.iter().map(|m| (m, free(m)))).chain(all.iter().map(|m| (m, fixed(m)))) {
            let Some((ff, moves, starts, opts)) = s else {
                continue;
            };
            let hop = 7;
            let got = run_chains(&gpu, &ff, &moves, &opts, &starts, hop, |_, _, _| true).unwrap();
            for (c, (s, g)) in starts.iter().zip(got).enumerate() {
                let d = Draws {
                    seed: seed32(opts.seed),
                    chain: c as u32,
                    hop,
                };
                let r = d.uniform(0)[0];
                kinds[usize::from(r >= moves.split[0]) + usize::from(r >= moves.split[1])] += 1;
                let o = if moves.anchored {
                    centroid(&starts[0])
                } else {
                    centroid(s)
                };
                let shift = if moves.anchored { o } else { [0.0; 3] };
                let s: Vec<V3> = s.iter().map(|p| sub(*p, o)).collect();
                let mut x = s.clone();
                moves.propose(&s, &d, &mut x);
                assert!(x != s);
                for (a, b) in x.iter().zip(&g.pool[0].1) {
                    // WGSL allows an error of 2^-11 in sin and cos
                    assert!(dist(add(*a, shift), *b) < 5e-3, "{} {a:?} {b:?}", m.name);
                }
            }
        }
        assert!(kinds.iter().all(|&k| k > 50), "{kinds:?}");
    }

    /// The shader accepts what the CPU accepts.
    #[test]
    fn metropolis_matches_cpu() {
        let Ok(ctx) = GpuContext::new_blocking() else {
            eprintln!("no GPU: skipped");
            return;
        };
        let gpu = GpuMinimizer::new(&ctx);
        let (ff, moves, starts, opts) = molecules().iter().find_map(|m| setup(m, false)).unwrap();
        let starts: Vec<_> = starts.iter().cycle().take(500).cloned().collect();
        let got = run_chains(&gpu, &ff, &moves, &opts, &starts, u32::MAX, |_, _, _| true).unwrap();
        let mut sum = 0;
        for (c, g) in got.iter().enumerate() {
            let d = Draws {
                seed: seed32(opts.seed),
                chain: c as u32,
                hop: 1,
            };
            let kt = GAS_CONSTANT * opts.temperature;
            let ok = accept(0.01 * c as f64, d.uniform(ACCEPT_DRAW)[0], kt);
            assert_eq!(g.counts.accepted, usize::from(ok), "chain {c}");
            sum += g.counts.accepted;
        }
        // integral of exp(-0.01 c / kT)
        assert!((55..105).contains(&sum), "{sum}");
    }

    /// The same search twice gives the same bits.
    #[test]
    fn reproducible() {
        let Ok(ctx) = GpuContext::new_blocking() else {
            eprintln!("no GPU: skipped");
            return;
        };
        let gpu = GpuMinimizer::new(&ctx);
        for m in molecules() {
            let Some((ff, moves, starts, opts)) = setup(&m, false) else {
                continue;
            };
            let run = || {
                let r = run_chains(&gpu, &ff, &moves, &opts, &starts, 0, |_, _, _| true);
                r.unwrap()
            };
            let (a, b) = (run(), run());
            let bad = a.iter().zip(&b).filter(|(a, b)| a.pool != b.pool).count();
            assert_eq!(bad, 0, "{} atoms {}", m.name, m.num_atoms());
        }
    }
}
