//! One trial (placement, λ-continuation, final minimization) and the
//! duplicate test used for the list of unique structures.

use super::*;

pub(super) type Ctx = JobContext<AssemblySearchSnapshot>;

pub(super) fn minimize_observed(
    ff: &dyn crate::ff::ForceField,
    pos: &mut [f64],
    mopts: &MinimizeOptions,
    job: Option<&Ctx>,
    trial: usize,
    stage: TrialStage,
    lambda: (f64, f64),
) -> MinimizeResult {
    match job {
        Some(ctx) => {
            ctx.update_silent(|s| {
                s.in_flight.insert(
                    trial,
                    TrialProgress {
                        stage,
                        lambda_vdw: lambda.0,
                        lambda_ele: lambda.1,
                        frame: Frame {
                            coords: to_points(pos),
                            energy: f64::NAN,
                            iteration: 0,
                        },
                    },
                );
            });
            let n_atoms = pos.len() / 3;
            let mut obs = CtxObserver::new(ctx, |ctx, info| {
                let frame = Frame::from_iteration(info, n_atoms);
                ctx.update(|s| {
                    s.in_flight.insert(
                        trial,
                        TrialProgress {
                            stage,
                            lambda_vdw: lambda.0,
                            lambda_ele: lambda.1,
                            frame,
                        },
                    );
                });
            });
            optim::minimize_with(ff, pos, mopts, false, &mut obs)
        }
        None => optim::minimize_with(ff, pos, mopts, false, &mut optim::NoObserver),
    }
}

pub(super) fn run_trial<B: SoftCoreInner>(
    sys: &System,
    builder: &B,
    opts: &AssemblySearchOptions,
    trial: usize,
    job: Option<&Ctx>,
) -> Result<AssemblyStructure> {
    if let Some(ctx) = job {
        if ctx.is_cancelled() {
            return Err(Error::Cancelled);
        }
        ctx.update_silent(|s| {
            s.in_flight.insert(
                trial,
                TrialProgress {
                    stage: TrialStage::Placing,
                    lambda_vdw: 0.0,
                    lambda_ele: 0.0,
                    frame: Frame::default(),
                },
            );
        });
    }
    let mut rng = ChaCha8Rng::seed_from_u64(splitmix64(opts.seed ^ splitmix64(trial as u64)));
    let start = sys.place(opts, &mut rng);
    let mut mol = sys.complex.clone();
    mol.coords = start;
    let mut pos = to_flat(&mol.coords);
    let mut iterations = 0;
    let mut lambda_energies = Vec::new();
    if opts.mode == AssemblyMode::LambdaContinuation && !opts.lambda_schedule.is_empty() {
        let sched = &opts.lambda_schedule;
        let (r0, r1, k) = match opts.confinement {
            Some(c) => {
                let r0 = c.radius_start.unwrap_or(sys.placement_radius + 1.0);
                (r0, c.radius_end.unwrap_or(r0), Some(c.force_constant))
            }
            None => (f64::INFINITY, f64::INFINITY, None),
        };
        let sc = SoftCoreBuilder::new(builder.clone())
            .with_params(SoftCoreParams {
                include_all_pairs: true,
                ..opts.softcore
            })
            .with_confinement(k.map(|k| Confinement {
                radius: r0,
                force_constant: k,
            }));
        let (ff, handle) = sc.build_with_handle(&mol, &[])?;
        for (step, &(lv, le)) in sched.iter().enumerate() {
            handle.set_lambda(lv, le);
            if k.is_some() {
                let f = if sched.len() > 1 {
                    step as f64 / (sched.len() - 1) as f64
                } else {
                    1.0
                };
                handle.set_confinement_radius(r0 + (r1 - r0) * f);
            }
            let r = minimize_observed(
                &ff,
                &mut pos,
                &opts.step_minimize,
                job,
                trial,
                TrialStage::Lambda { step },
                (lv, le),
            );
            if r.status == MinimizeStatus::Cancelled {
                return Err(Error::Cancelled);
            }
            iterations += r.iterations;
            lambda_energies.push(r.energy);
        }
    }
    mol.coords = to_points(&pos);
    let ff = builder.with_interfrag(true).build_dyn(&mol, &[])?;
    let r = minimize_observed(
        ff.as_ref(),
        &mut pos,
        &opts.final_minimize,
        job,
        trial,
        TrialStage::Final,
        (1.0, 1.0),
    );
    if r.status == MinimizeStatus::Cancelled {
        return Err(Error::Cancelled);
    }
    iterations += r.iterations;
    let coords = to_points(&pos);
    let connected = sys.connected(&coords, opts.contact_distance);
    Ok(AssemblyStructure {
        trial,
        coords,
        energy: r.energy,
        binding_energy: r.energy - sys.reference_energy,
        connected,
        status: r.status,
        iterations,
        lambda_energies,
    })
}

pub(super) fn is_duplicate(
    m: &Matcher,
    a: &AssemblyStructure,
    b: &AssemblyStructure,
    opts: &AssemblySearchOptions,
) -> bool {
    (a.energy - b.energy).abs() < opts.energy_tolerance
        && m.rmsd(&a.coords, &b.coords) < opts.rmsd_threshold
}

impl Ranked for AssemblyStructure {
    fn energy(&self) -> f64 {
        self.energy
    }
    fn rank_id(&self) -> usize {
        self.trial
    }
}
