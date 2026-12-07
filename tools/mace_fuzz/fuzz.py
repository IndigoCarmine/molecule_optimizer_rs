"""Random-molecule fuzzer: mace-torch vs molecule_optimizer_rs MACE energies.

The MACE counterpart of tools/rdkit_fuzz/fuzz.py (same molecule generator,
same checks, same output files).

Loop: generate random neutral SMILES (elements the model knows) -> RDKit 3D
structure (ETKDGv3, explicit H) -> minimize with mace-torch (MACECalculator +
ase.optimize.BFGS) and with this crate (`examples/mace_compare.rs`, RDKit
BFGS; same start, same max iterations) -> compare. Molecules whose results
differ are appended to

  <out>/mismatches.tsv   one line per molecule, with all values
  <out>/mismatches.sdf   the initial 3D structure (reproduce from exactly it)

and running totals are kept in <out>/stats.json.

Energies are interaction energies (total minus the model's isolated-atom
energies E0) in kcal/mol, as this crate's MaceBuilder reports them.

Checks per molecule:
  e_initial       energy at the initial structure, relative diff > --e-tol
  e_at_ref_opt    energy at mace-torch's minimized structure, relative > --e-tol
  e_min           final energy of the minimizations, |diff| > --emin-tol,
                  and our minimized structure is not a mace-torch minimum
                  (see below)
  converged       one side converged, the other hit max iterations
  rust_*          our side failed (build_error / panic / parse_error)

The two sides use different minimizers (ASE BFGS with `--fmax`, RDKit BFGS
with `--force-tol`), so they can end in different local minima. When the
final energies differ, our minimized structure is checked with mace-torch:
  e_at_ours_opt   mace-torch energy at our minimized structure differs from
                  ours (relative > --e-tol)
  e_min           ASE BFGS restarted from our structure changes the energy
                  by more than --emin-tol: our structure is not a minimum
                  (stopped short, or collapsed atoms where the energy keeps
                  falling)
Otherwise our structure is a genuine mace-torch minimum, only a different
one: counted as `other_minimum` in stats.json and logged to
<out>/other_minima.tsv, not as a mismatch.

When mace-torch's own minimization collapses (atoms closer than
--collapse-ratio times the sum of covalent radii; MACE-OFF has no
short-range repulsion, and absurd ETKDG starts can slide there), only the
single-point checks apply: counted as `ref_collapsed`, logged to
<out>/ref_collapsed.tsv.

Usage (from this directory):
  uv run fuzz.py                       # loop forever
  uv run fuzz.py --batches 10 --batch-size 32 --seed 1
"""

import argparse
import glob
import importlib.util
import json
import multiprocessing
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

# One BLAS / OpenMP thread per process (the workers run in parallel; ASE's
# BFGS diagonalizes its Hessian with numpy). Set before numpy is imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from rdkit import Chem, RDLogger, rdBase  # noqa: E402

RDLogger.DisableLog("rdApp.*")

REPO = Path(__file__).resolve().parents[2]
BIN = REPO / "target" / "release" / "examples" / "mace_compare"
EV_TO_KCAL_PER_MOL = 23.060547830619026  # = molecule_optimizer_rs::ml::mace::EV_TO_KCAL_PER_MOL

# molecule generator and helpers shared with the RDKit fuzzer
_spec = importlib.util.spec_from_file_location("rdkit_fuzz", REPO / "tools" / "rdkit_fuzz" / "fuzz.py")
rf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rf)
random_smiles, embed, roundtrip, rel, fmt, job_record = (
    rf.random_smiles, rf.embed, rf.roundtrip, rf.rel, rf.fmt, rf.job_record)


# --- mace-torch side ------------------------------------------------------

_CALC = None
_E0 = None
_ELEMENTS = None


def init_worker(model_path, device):
    global _CALC, _E0, _ELEMENTS
    import warnings

    warnings.filterwarnings("ignore")
    import torch

    torch.set_num_threads(1)
    from mace.calculators import MACECalculator

    _CALC = MACECalculator(model_paths=model_path, device=device, default_dtype="float64")
    model = _CALC.models[0]
    zs = [int(z) for z in model.atomic_numbers]
    e0s = model.atomic_energies_fn.atomic_energies.detach().cpu().numpy().reshape(-1)
    _E0 = dict(zip(zs, map(float, e0s)))
    _ELEMENTS = set(zs)


def mace_energy(atoms):
    """Interaction energy in kcal/mol."""
    return (atoms.get_potential_energy() - sum(_E0[int(z)] for z in atoms.numbers)) * EV_TO_KCAL_PER_MOL


def to_atoms(mol):
    from ase import Atoms

    atoms = Atoms(numbers=[a.GetAtomicNum() for a in mol.GetAtoms()],
                  positions=mol.GetConformer().GetPositions())
    atoms.calc = _CALC
    return atoms


def mace_run(mol, max_iters, fmax):
    from ase.optimize import BFGS

    atoms = to_atoms(mol)
    e0 = mace_energy(atoms)
    opt = BFGS(atoms, logfile=None)
    converged = bool(opt.run(fmax=fmax, steps=max_iters))
    e_min = mace_energy(atoms)
    work = Chem.Mol(mol)
    conf = work.GetConformer()
    for i, p in enumerate(atoms.get_positions()):
        conf.SetAtomPosition(i, tuple(map(float, p)))
    opt_mol = roundtrip(work)
    e_opt = mace_energy(to_atoms(opt_mol))  # at the molblock coordinates our side reads
    ratio, _ = min_contact_ratio(atoms.numbers, atoms.get_positions())
    return {"e0": e0, "e_min": e_min, "converged": converged, "iterations": opt.nsteps,
            "opt": opt_mol, "e_opt": e_opt, "contact_ratio": ratio}


def min_contact_ratio(numbers, coords):
    """Smallest distance / (sum of covalent radii) over all atom pairs (and the pair)."""
    import numpy as np

    pt = Chem.GetPeriodicTable()
    rc = np.array([pt.GetRcovalent(int(z)) for z in numbers])
    x = np.asarray(coords, float)
    r = np.linalg.norm(x[:, None] - x[None], axis=-1) / (rc[:, None] + rc[None])
    np.fill_diagonal(r, np.inf)
    i, j = np.unravel_index(r.argmin(), r.shape)
    sym = [pt.GetElementSymbol(int(z)) for z in numbers]
    return float(r[i, j]), f"{sym[i]}{i}-{sym[j]}{j}"


def recheck(task):
    """Worker: mace-torch energy at our minimized structure and after ASE BFGS from it."""
    from ase import Atoms
    from ase.optimize import BFGS

    numbers, coords, max_iters, fmax = task
    atoms = Atoms(numbers=numbers, positions=coords)
    atoms.calc = _CALC
    e_at = mace_energy(atoms)
    opt = BFGS(atoms, logfile=None)
    opt.run(fmax=fmax, steps=max_iters)
    return {"e_at_ours_opt": e_at, "e_reopt": mace_energy(atoms), "reopt_steps": opt.nsteps}


def prepare(task):
    """Worker: SMILES -> 3D structure -> mace-torch results. Returns (smi, mol, result, counters)."""
    smi, seed, max_iters, fmax = task
    counts = Counter()
    m = Chem.MolFromSmiles(smi)
    if any(a.GetFormalCharge() for a in m.GetAtoms()):
        counts["skipped_charged"] += 1  # MACE-OFF is trained on neutral molecules
        return smi, None, None, counts
    if any(a.GetAtomicNum() not in _ELEMENTS for a in m.GetAtoms()):
        counts["skipped_element"] += 1
        return smi, None, None, counts
    mh = Chem.AddHs(m)
    if not embed(mh, seed):
        counts["embed_failed"] += 1
        return smi, None, None, counts
    mh = roundtrip(mh)
    if mh is None:
        counts["roundtrip_failed"] += 1
        return smi, None, None, counts
    try:
        r = mace_run(mh, max_iters, fmax)
    except Exception as e:
        print(f"mace-torch error for {smi}: {e!r}", file=sys.stderr, flush=True)
        counts["mace_torch_error"] += 1
        return smi, None, None, counts
    return smi, mh, r, counts


# --- driver ---------------------------------------------------------------

def libtorch_env():
    env = dict(os.environ)
    libs = sorted(glob.glob(str(REPO / "target/release/build/torch-sys-*/out/libtorch/libtorch/lib")))
    if libs:
        env["LD_LIBRARY_PATH"] = libs[-1] + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    return env


def run_rust(model_pt, sdf_path, opt_path):
    out = subprocess.run([str(BIN), str(model_pt), str(sdf_path), str(opt_path)],
                         capture_output=True, text=True, env=libtorch_env())
    if out.returncode != 0:
        sys.exit(f"mace_compare failed ({out.returncode}):\n{out.stderr}")
    results = parse_rust(out.stdout)
    for m in Chem.SDMolSupplier(str(opt_path), removeHs=False, sanitize=False):
        if m is None or not m.HasProp("JOB_ID") or m.GetProp("JOB_ID") not in results:
            continue
        xyz = [float(v) for v in m.GetProp("OPT_COORDS").split()]
        results[m.GetProp("JOB_ID")]["opt"] = (
            [a.GetAtomicNum() for a in m.GetAtoms()], [xyz[i:i + 3] for i in range(0, len(xyz), 3)])
    return results


def parse_rust(stdout):
    results = {}
    for line in stdout.splitlines():
        f = line.split("\t")
        f += [""] * (9 - len(f))
        results[f[0]] = {
            "status": f[3],
            "e0": float(f[4]) if f[4] else None,
            "e_final": float(f[5]) if f[5] else None,
            "converged": f[6] == "1",
            "iterations": int(f[7]) if f[7] else None,
            "message": f[8],
        }
    return results


def compare(ref, ours_init, ours_opt, args):
    kinds = []
    for r in (ours_init, ours_opt):
        if r is None or r["status"] != "ok":
            kinds.append("rust_" + (r["status"] if r else "missing"))
    if kinds:
        return sorted(set(kinds))
    if rel(ours_init["e0"], ref["e0"]) > args.e_tol:
        kinds.append("e_initial")
    if rel(ours_opt["e0"], ref["e_opt"]) > args.e_tol:
        kinds.append("e_at_ref_opt")
    if abs(ours_init["e_final"] - ref["e_min"]) > args.emin_tol:
        kinds.append("e_min")
    if ours_init["converged"] != ref["converged"]:
        kinds.append("converged")
    return kinds


TSV_HEADER = (
    "time\tsmiles\tff\tkinds\tn_atoms\tref_e_initial\tours_e_initial\tref_e_at_opt\tours_e_at_opt"
    "\tref_e_min\tours_e_min\tref_converged\tours_converged\tref_iterations\tours_iterations\tmessage\n"
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(REPO / "models" / "MACE-OFF23_small.model"), help="mace-torch .model")
    ap.add_argument("--model-pt", default=None, help="exported model (default: <model stem>.molopt.pt)")
    ap.add_argument("--batches", type=int, default=0, help="number of batches; 0 = loop forever")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-heavy", type=int, default=20, help="max heavy atoms per molecule")
    ap.add_argument("--max-iters", type=int, default=10000, help="minimizer iteration limit (both sides)")
    ap.add_argument("--fmax", type=float, default=1e-4, help="mace-torch side: ASE BFGS fmax (eV/Å)")
    ap.add_argument("--force-tol", type=float, default=1e-7, help="our side: RDKit BFGS force_tol")
    ap.add_argument("--e-tol", type=float, default=1e-8, help="relative tolerance for single-point energies")
    ap.add_argument("--emin-tol", type=float, default=1e-4, help="kcal/mol tolerance for minimized energies")
    ap.add_argument("--collapse-ratio", type=float, default=0.5,
                    help="mace-torch's minimized structure counts as collapsed when some atom pair is closer "
                         "than this times the sum of covalent radii (then only single points are compared)")
    ap.add_argument("--seed", type=int, default=None, help="random seed (default: time)")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"), help="output directory")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="worker processes for the mace-torch side (default: half the CPUs)")
    ap.add_argument("--device", default="cpu", help="mace-torch device")
    ap.add_argument("--no-build", action="store_true", help="do not run cargo build first")
    args = ap.parse_args()
    model_pt = Path(args.model_pt or Path(args.model).with_suffix(".molopt.pt"))
    if not model_pt.exists():
        sys.exit(f"{model_pt} not found; export it with tools/mace/export_torchscript.py")

    if not args.no_build:
        subprocess.run(
            [shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo"), "build", "--release",
             "--features", "mace-download", "--example", "mace_compare"], cwd=REPO, check=True
        )
    seed = args.seed if args.seed is not None else int(time.time())
    rng = random.Random(seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tsv_path, sdf_path, stats_path = out / "mismatches.tsv", out / "mismatches.sdf", out / "stats.json"
    if not tsv_path.exists():
        tsv_path.write_text(TSV_HEADER)
    jobs_path = out / ".jobs.sdf"

    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    stats.setdefault("runs", []).append({
        "seed": seed, "rdkit": rdBase.rdkitVersion, "model": str(args.model), "fmax": args.fmax,
        "force_tol": args.force_tol, "start": time.strftime("%F %T")})
    totals = Counter(stats.get("totals", {}))
    print(f"RDKit {rdBase.rdkitVersion}, model {args.model}, seed {seed}, results -> {out}", flush=True)

    seen = set()
    batch = 0
    ctx = multiprocessing.get_context("spawn")
    pool = ctx.Pool(args.jobs, init_worker, (args.model, args.device))
    # rechecks get their own workers so they do not queue behind slow references
    recheck_pool = ctx.Pool(max(1, args.jobs // 4), init_worker, (args.model, args.device))
    # Candidates are kept in flight continuously and a batch is formed from
    # whichever have finished, so one slow reference minimization does not
    # leave the other workers idle (it simply lands in a later batch).
    in_flight = []

    def refill():
        while len(in_flight) < 2 * args.jobs:
            smi = random_smiles(rng, args.max_heavy)
            totals["generated"] += 1
            if smi is not None and smi not in seen:
                seen.add(smi)
                in_flight.append(pool.apply_async(prepare, ((smi, rng.getrandbits(31), args.max_iters, args.fmax),)))

    while args.batches == 0 or batch < args.batches:
        batch += 1
        mols = []  # (smiles, mol with H and 3D coords, mace-torch result)
        finished = 0
        while finished < args.batch_size:
            refill()
            ready = [a for a in in_flight if a.ready()]
            if not ready:
                time.sleep(0.2)
                continue
            for a in ready:
                in_flight.remove(a)
                smi, mh, r, counts = a.get()
                totals.update(counts)
                finished += 1
                if r is not None:
                    mols.append((smi, mh, r))

        w = Chem.SDWriter(str(jobs_path))
        for n, (smi, mh, r) in enumerate(mols):
            for rec in (job_record(mh, f"{n}:MACE:init", "MACE", "minimize", args.max_iters),
                        job_record(r["opt"], f"{n}:MACE:atopt", "MACE", "single", args.max_iters)):
                rec.SetProp("FORCE_TOL", repr(args.force_tol))
                w.write(rec)
        w.close()
        ours = run_rust(model_pt, jobs_path, out / ".opt.sdf")

        # different final energies: is our structure a mace-torch minimum?
        todo = []
        for n, (smi, mh, r) in enumerate(mols):
            oi, oo = ours.get(f"{n}:MACE:init"), ours.get(f"{n}:MACE:atopt")
            if "e_min" in compare(r, oi, oo, args) and "opt" in oi and r["contact_ratio"] >= args.collapse_ratio:
                todo.append(n)
        rechecks = dict(zip(todo, recheck_pool.map(
            recheck, [(*ours[f"{n}:MACE:init"]["opt"], args.max_iters, args.fmax) for n in todo])))
        other_lines, other_mols = [], []

        bad_lines, bad_mols = [], []
        for n, (smi, mh, r) in enumerate(mols):
            totals["compared_MACE"] += 1
            oi, oo = ours.get(f"{n}:MACE:init"), ours.get(f"{n}:MACE:atopt")
            kinds = compare(r, oi, oo, args)
            if r["contact_ratio"] < args.collapse_ratio and not any(k.startswith("rust_") for k in kinds):
                # mace-torch itself ended with atoms on top of each other (MACE-OFF
                # has no short-range repulsion; seen from absurd ETKDG starts):
                # nothing meaningful to compare the minimization with
                kinds = [k for k in kinds if k not in ("e_min", "converged")]
                if not kinds:
                    totals["MACE:ref_collapsed"] += 1
                    with open(out / "ref_collapsed.tsv", "a") as f:
                        f.write("\t".join(fmt(v) for v in (
                            time.strftime("%F %T"), smi, mh.GetNumAtoms(), r["e0"], r["e_min"],
                            r["contact_ratio"], oi["e_final"])) + "\n")
                    continue
            rc = rechecks.get(n)
            if rc is not None:
                kinds.remove("e_min")
                if rel(oi["e_final"], rc["e_at_ours_opt"]) > args.e_tol:
                    kinds.append("e_at_ours_opt")
                # our structure must be a mace-torch stationary point: restarting
                # ASE from it may not move the energy either way (a collapsed
                # structure keeps changing by orders of magnitude)
                if abs(oi["e_final"] - rc["e_reopt"]) > args.emin_tol:
                    kinds.append("e_min")
                if not kinds:
                    totals["MACE:other_minimum"] += 1
                    nums, xyz = oi["opt"]
                    ratio, pair = min_contact_ratio(nums, xyz)
                    other_lines.append("\t".join(fmt(v) for v in (
                        time.strftime("%F %T"), smi, mh.GetNumAtoms(), r["e_min"], oi["e_final"],
                        oi["e_final"] - r["e_min"], rc["e_reopt"], rc["reopt_steps"], ratio, pair)) + "\n")
                    m = Chem.Mol(mh)
                    conf = m.GetConformer()
                    for i, p in enumerate(xyz):
                        conf.SetAtomPosition(i, tuple(p))
                    m.SetProp("_Name", smi)
                    m.SetProp("OURS_E_MIN", fmt(oi["e_final"]))
                    m.SetProp("REF_E_MIN", fmt(r["e_min"]))
                    other_mols.append(m)
            if not kinds:
                continue
            totals["mismatch_MACE"] += 1
            for k in kinds:
                totals[f"MACE:{k}"] += 1
            oi, oo = oi or {}, oo or {}
            bad_lines.append("\t".join(fmt(v) for v in (
                time.strftime("%F %T"), smi, "MACE", ",".join(kinds), mh.GetNumAtoms(),
                r["e0"], oi.get("e0"), r["e_opt"], oo.get("e0"),
                r["e_min"], oi.get("e_final"), int(r["converged"]),
                int(oi["converged"]) if "converged" in oi else None, r["iterations"], oi.get("iterations"),
                oi.get("message") or oo.get("message"),
            )) + "\n")
            m = Chem.Mol(mh)
            m.SetProp("_Name", smi)
            for k, v in (("SMILES", smi), ("FF", "MACE"), ("KINDS", ",".join(kinds)),
                         ("REF_E_INITIAL", fmt(r["e0"])), ("REF_E_MIN", fmt(r["e_min"])),
                         ("OURS_E_INITIAL", fmt(oi.get("e0"))), ("OURS_E_MIN", fmt(oi.get("e_final")))):
                m.SetProp(k, v)
            bad_mols.append(m)
        if other_lines:
            op = out / "other_minima.tsv"
            new = not op.exists()
            with open(op, "a") as f:
                if new:
                    f.write("time\tsmiles\tn_atoms\tref_e_min\tours_e_min\tours_minus_ref"
                            "\tref_reopt_from_ours\treopt_steps\tours_min_contact_ratio\tpair\n")
                f.writelines(other_lines)
            with open(out / "other_minima_ours.sdf", "a") as f:  # our minimized structures
                w = Chem.SDWriter(f)
                for m in other_mols:
                    w.write(m)
                w.close()
        if bad_lines:
            with open(tsv_path, "a") as f:
                f.writelines(bad_lines)
            with open(sdf_path, "a") as f:
                w = Chem.SDWriter(f)
                for m in bad_mols:
                    w.write(m)
                w.close()
        totals["batches"] += 1
        stats["totals"] = dict(sorted(totals.items()))
        stats_path.write_text(json.dumps(stats, indent=1) + "\n")
        print(f"batch {batch}: {len(mols)} molecules, {len(bad_lines)} new mismatches, "
              f"{len(other_lines)} other minima | total mismatches "
              f"MACE {totals['mismatch_MACE']}/{totals['compared_MACE']}, "
              f"other minima {totals['MACE:other_minimum']}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
