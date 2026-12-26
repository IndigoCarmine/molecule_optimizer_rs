"""Random-molecule fuzzer: OpenMOPAC vs molecule_optimizer_rs AM1.

The MOPAC counterpart of tools/rdkit_fuzz/fuzz.py (same molecule generator).

Loop: generate random SMILES -> RDKit 3D structure (ETKDGv3, explicit H) ->
AM1 single point and EF optimization with OpenMOPAC and with this crate
(`examples/mopac_compare.rs`; same start, same gradient-norm criterion) ->
compare. Output files:

  <out>/results.tsv      one line per molecule, all values and differences
  <out>/mismatches.tsv   the lines of the molecules with a failed check
  <out>/mismatches.sdf   their initial 3D structures
  <out>/stats.json       settings and running totals

Checks per molecule; "at opt" is this crate's single point at MOPAC's
optimized structure, so it does not depend on the path of the optimizer:
  heat, charges, gradient, dipole, orbitals (HOMO, LUMO)
                  at the initial structure, largest |diff| > tolerance
  heat_opt, charges_opt
                  the same at opt
  heat_min        final heats of formation differ and our structure is not a
                  MOPAC minimum (see below)
  converged       our optimization did not converge, MOPAC's did
  rust_*          our side failed (error / panic / parse_error)

Different final heats can also be different local minima. Then MOPAC computes
the heat at our optimized structure (check `heat_ours`: must be ours) and
optimizes from there: if the heat stays the same, our structure is a minimum
for MOPAC too, and the molecule is counted as `other_minimum`, not as a
mismatch.

MOPAC's gradient is approximate (derivatives of the two-electron integrals by
finite differences), hence the wide --g-tol.

Needs an OpenMOPAC executable (e.g. conda-forge `mopac`): --mopac, the
environment variable MOPAC, or `mopac` in PATH.

Usage (from this directory):
  uv run fuzz.py                        # loop forever
  uv run fuzz.py --molecules 100 --seed 1
"""

import argparse
import importlib.util
import json
import math
import multiprocessing
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger, rdBase

RDLogger.DisableLog("rdApp.*")

REPO = Path(__file__).resolve().parents[2]
BIN = REPO / "target" / "release" / "examples" / "mopac_compare"

# molecule generator and helpers shared with the RDKit fuzzer
_spec = importlib.util.spec_from_file_location("rdkit_fuzz", REPO / "tools" / "rdkit_fuzz" / "fuzz.py")
rf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rf)


# --- MOPAC side -----------------------------------------------------------

class MopacError(Exception):
    pass


def aux(text, key):
    m = re.search(rf"^ {key}(?::[^=\[]*)?(?:\[\d+\])?=(.*(?:\n(?! [A-Z_]+[:\[=]).*)*)", text, re.M)
    if m is None:
        raise MopacError(f"no {key} in the AUX file")
    return [float(x.replace("D", "E")) for x in re.findall(r"[-+]?\d*\.?\d+(?:[DE][-+]\d+)?", m[1])]


def mopac(cfg, keywords, charge, symbols, xyz):
    """Runs MOPAC; returns the properties of the final structure."""
    kw = f"AM1 CHARGE={charge} RELSCF=0.001 GEO-OK {keywords}" + ("" if cfg["peptide"] else " NOMM")
    with tempfile.TemporaryDirectory() as d:
        with open(f"{d}/m.mop", "w") as f:
            f.write(f"{kw} AUX(PRECISION=9,XP)\n\n\n")
            for a, p in zip(symbols, xyz):
                f.write(f"{a} {p[0]:.10f} 1 {p[1]:.10f} 1 {p[2]:.10f} 1\n")
        t = time.perf_counter()
        try:
            subprocess.run([cfg["exe"], "m.mop"], cwd=d, capture_output=True, timeout=cfg["timeout"],
                           env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        except subprocess.TimeoutExpired:
            raise MopacError("timeout") from None
        seconds = time.perf_counter() - t
        out, text = (Path(d, n).read_text(errors="replace") if Path(d, n).exists() else "" for n in ("m.out", "m.aux"))
    if "HEAT_OF_FORMATION" not in text:
        raise MopacError("no result: " + " ".join(out[-300:].split()))
    if "SCF CALCULATIONS FAILED" in out or "FAILED TO ACHIEVE SCF" in out:
        raise MopacError("SCF not converged")
    eig, nocc = aux(text, "EIGENVALUES"), aux(text, "MOLECULAR_ORBITAL_OCCUPANCIES").count(2.0)
    r = {"heat": aux(text, "HEAT_OF_FORMATION")[0], "charges": aux(text, "ATOM_CHARGES"),
         "dipole": aux(text, "DIP_VEC"), "homo": eig[nocc - 1], "lumo": eig[nocc] if nocc < len(eig) else None,
         "seconds": seconds}
    if "1SCF" in keywords:
        r["gradient"] = np.reshape(aux(text, "GRADIENTS"), (-1, 3)).tolist()
    else:
        r["coords"] = np.reshape(aux(text, "ATOM_X_OPT"), (-1, 3)).tolist()
        r["gnorm"] = aux(text, "GRADIENT_NORM")[0]
    return r


def symbols(mol):
    return [a.GetSymbol() for a in mol.GetAtoms()]


def with_coords(mol, xyz):
    m = Chem.Mol(mol)
    conf = m.GetConformer()
    for i, p in enumerate(xyz):
        conf.SetAtomPosition(i, tuple(map(float, p)))
    return m


def prepare(task):
    """Worker: SMILES -> 3D structure -> MOPAC results. Returns (smi, mol, result, counters, message)."""
    smi, seed, cfg = task
    mh = Chem.AddHs(Chem.MolFromSmiles(smi))
    if not rf.embed(mh, seed):
        return smi, None, None, Counter(embed_failed=1), ""
    mh = rf.roundtrip(mh)
    if mh is None:
        return smi, None, None, Counter(roundtrip_failed=1), ""
    q, sym = Chem.GetFormalCharge(mh), symbols(mh)
    try:
        sp = mopac(cfg, "1SCF GRADIENTS", q, sym, mh.GetConformer().GetPositions())
        opt = mopac(cfg, cfg["opt"], q, sym, mh.GetConformer().GetPositions())
        # a molblock has 4 decimals: MOPAC's values at exactly the coordinates our side reads
        opt_mol = rf.roundtrip(with_coords(mh, opt["coords"]))
        at = mopac(cfg, "1SCF GRADIENTS", q, sym, opt_mol.GetConformer().GetPositions())
    except MopacError as e:
        return smi, None, None, Counter(mopac_failed=1), str(e)
    return smi, mh, {"initial": sp, "opt": opt, "opt_mol": opt_mol, "at_opt": at}, Counter(), ""


def recheck(task):
    """Worker: MOPAC at our optimized structure, and MOPAC's optimization from it."""
    charge, sym, xyz, cfg = task
    try:
        return {"at": mopac(cfg, "1SCF GRADIENTS", charge, sym, xyz)["heat"],
                "reopt": mopac(cfg, cfg["opt"], charge, sym, xyz)["heat"]}
    except MopacError as e:
        return {"error": str(e)}


# --- comparison -----------------------------------------------------------

def max_diff(a, b):
    return float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max())


def differences(ref, ours):
    d = {"heat": abs(ours["heat"] - ref["heat"])}
    for k in ("charges", "gradient", "dipole"):
        d[k] = max_diff(ours[k], ref[k])
    d["orbitals"] = max(abs(ours[k] - ref[k]) for k in ("homo", "lumo")
                        if ref[k] is not None and ours[k] is not None)
    return d


def rmsd(a, b):
    """All-atom RMSD after superposition (no reflection)."""
    a, b = (np.asarray(x, float) - np.mean(x, axis=0) for x in (a, b))
    u, s, vt = np.linalg.svd(a.T @ b)
    s[-1] *= np.sign(np.linalg.det(u @ vt)) or 1.0
    return math.sqrt(max(0.0, ((a**2).sum() + (b**2).sum() - 2 * s.sum()) / len(a)))


def run_rust(jobs_path):
    out = subprocess.run([str(BIN), str(jobs_path)], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"mopac_compare failed ({out.returncode}):\n{out.stderr}")
    return {r["id"]: r for r in map(json.loads, out.stdout.splitlines())}


def job(mol, job_id, mode, args):
    m = rf.job_record(mol, job_id, "AM1", mode, args.max_iters)
    m.SetProp("FORCE_TOL", repr(args.gnorm))
    m.SetProp("PEPTIDE", str(int(not args.nomm)))
    m.SetProp("LEAVE_SADDLES", str(int(args.leave_saddles)))
    return m


COLUMNS = [
    "smiles", "charge", "n_atoms", "kinds", "outcome", "mopac_heat", "ours_heat", "d_heat", "d_charges", "d_gradient",
    "d_dipole", "d_orbitals", "d_heat_opt", "d_charges_opt", "mopac_heat_min", "ours_heat_min", "ours_minus_mopac_min",
    "rmsd_min", "mopac_at_ours", "mopac_reopt", "mopac_gnorm", "ours_converged", "ours_iterations",
    "mopac_s_single", "ours_s_single", "mopac_s_opt", "ours_s_opt", "message",
]


def evaluate(smi, mh, r, oi, oo, args):
    """Row of results.tsv, without the recheck of different final heats."""
    ini, opt = r["initial"], r["opt"]
    row = dict.fromkeys(COLUMNS)
    row |= {"smiles": smi, "charge": Chem.GetFormalCharge(mh), "n_atoms": mh.GetNumAtoms(),
            "mopac_heat": ini["heat"], "mopac_heat_min": opt["heat"], "mopac_gnorm": opt["gnorm"],
            "mopac_s_single": ini["seconds"], "mopac_s_opt": opt["seconds"]}
    failed = [x for x in (oi, oo) if x["status"] != "ok"]
    if failed:
        row |= {"kinds": sorted({"rust_" + x["status"] for x in failed}), "outcome": "failed",
                "message": " ".join(failed[0]["message"].split())}
        return row
    d, dopt = differences(ini, oi["initial"]), differences(r["at_opt"], oo["initial"])
    tol = {"heat": args.e_tol, "charges": args.q_tol, "gradient": args.g_tol, "dipole": args.d_tol,
           "orbitals": args.o_tol}
    kinds = [k for k in tol if not d[k] <= tol[k]]
    kinds += [k + "_opt" for k in ("heat", "charges") if not dopt[k] <= tol[k]]
    if not oi["converged"] and opt["gnorm"] <= args.gnorm:
        kinds.append("converged")
    diff = oi["heat_min"] - opt["heat"]
    row |= {f"d_{k}": v for k, v in d.items()}
    row |= {"kinds": kinds, "outcome": "same_minimum" if abs(diff) <= args.emin_tol else "recheck",
            "ours_heat": oi["initial"]["heat"], "d_heat_opt": dopt["heat"], "d_charges_opt": dopt["charges"],
            "ours_heat_min": oi["heat_min"], "ours_minus_mopac_min": diff,
            "rmsd_min": rmsd(oi["coords"], opt["coords"]), "ours_converged": oi["converged"],
            "ours_iterations": oi["iterations"], "ours_s_single": oi["seconds_single"],
            "ours_s_opt": oi["seconds_opt"]}
    return row


def apply_recheck(row, rc, args):
    if "error" in rc:
        row["kinds"].append("heat_min")
        row |= {"outcome": "different", "message": "recheck: " + rc["error"]}
        return
    row |= {"mopac_at_ours": rc["at"], "mopac_reopt": rc["reopt"]}
    if not abs(rc["at"] - row["ours_heat_min"]) <= args.e_tol:
        row["kinds"].append("heat_ours")
    if abs(rc["reopt"] - row["ours_heat_min"]) <= args.emin_tol:
        row["outcome"] = "other_minimum"
    else:
        row["outcome"] = "different"
        row["kinds"].append("heat_min")


def line(row):
    def f(v):
        if isinstance(v, bool):
            return str(int(v))
        if isinstance(v, list):
            return ",".join(v)
        return "" if v is None else f"{v:.6f}" if isinstance(v, float) else str(v)
    return "\t".join(f(row[c]) for c in COLUMNS) + "\n"


def summary(rows):
    print(f"\n{len(rows)} molecules, outcomes {dict(Counter(r['outcome'] for r in rows))}, "
          f"{sum(bool(r['kinds']) for r in rows)} with failed checks "
          f"{dict(Counter(k for r in rows for k in r['kinds']))}")
    print(f"{'':22}{'median':>12}{'95 %':>12}{'max':>12}")
    for c in COLUMNS:
        if not c.startswith(("d_", "mopac_s_", "ours_s_")):
            continue
        v = sorted(r[c] for r in rows if r[c] is not None)
        if v:
            print(f"{c:22}{statistics.median(v):12.6f}{v[min(len(v) - 1, int(0.95 * len(v)))]:12.6f}{v[-1]:12.6f}")


# --- driver ---------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mopac", default=os.environ.get("MOPAC") or shutil.which("mopac"), help="MOPAC executable")
    ap.add_argument("--molecules", type=int, default=0, help="stop after this many compared molecules; 0 = loop forever")
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--max-heavy", type=int, default=20, help="max heavy atoms per molecule")
    ap.add_argument("--max-iters", type=int, default=2000, help="optimizer cycle limit (both sides)")
    ap.add_argument("--gnorm", type=float, default=0.05, help="gradient norm criterion (both sides), kcal/mol/Å")
    ap.add_argument("--leave-saddles", action="store_true",
                    help="our side continues from saddle points (MinimizeOptions::leave_saddles)")
    ap.add_argument("--nomm", action="store_true", help="without MOPAC's peptide correction (both sides)")
    ap.add_argument("--e-tol", type=float, default=1e-3, help="single-point heats of formation, kcal/mol")
    ap.add_argument("--q-tol", type=float, default=1e-3, help="atomic charges, e")
    ap.add_argument("--g-tol", type=float, default=0.5, help="gradient components, kcal/mol/Å")
    ap.add_argument("--d-tol", type=float, default=1e-2, help="dipole components, Debye")
    ap.add_argument("--o-tol", type=float, default=1e-3, help="HOMO and LUMO energies, eV")
    ap.add_argument("--emin-tol", type=float, default=1e-2, help="final heats of the optimizations, kcal/mol")
    ap.add_argument("--timeout", type=float, default=300, help="limit for one MOPAC run, seconds")
    ap.add_argument("--seed", type=int, default=None, help="random seed (default: time)")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"), help="output directory")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="parallel MOPAC runs (default: half the CPUs)")
    ap.add_argument("--no-build", action="store_true", help="do not run cargo build first")
    args = ap.parse_args()
    if not args.mopac:
        sys.exit("MOPAC not found: use --mopac or the environment variable MOPAC")
    if not args.no_build:
        subprocess.run([shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo"), "build", "--release",
                        "--example", "mopac_compare"], cwd=REPO, check=True)
    cfg = {"exe": args.mopac, "timeout": args.timeout, "peptide": not args.nomm,
           "opt": f"EF GNORM={args.gnorm} CYCLES={args.max_iters}"}
    version = subprocess.run([args.mopac, "--version"], capture_output=True, text=True).stdout.strip()
    seed = args.seed if args.seed is not None else int(time.time())
    rng = random.Random(seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("results.tsv", "mismatches.tsv"):
        if not (out / name).exists():
            (out / name).write_text("\t".join(COLUMNS) + "\n")
    stats_path = out / "stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    stats.setdefault("runs", []).append({"start": time.strftime("%F %T"), "rdkit": rdBase.rdkitVersion,
                                         "mopac": version, **vars(args), "seed": seed})
    totals = Counter(stats.get("totals", {}))
    print(f"{version}, RDKit {rdBase.rdkitVersion}, seed {seed}, results -> {out}", flush=True)

    seen, rows = set(), []

    def candidates():
        while True:
            smi = rf.random_smiles(rng, args.max_heavy)
            totals["generated"] += 1
            if smi is not None and smi not in seen:
                seen.add(smi)
                yield smi, rng.getrandbits(31), cfg

    source = candidates()
    with multiprocessing.get_context("spawn").Pool(args.jobs) as pool:
        while not args.molecules or len(rows) < args.molecules:
            n = args.batch_size if not args.molecules else min(args.batch_size, args.molecules - len(rows))
            mols = []
            for smi, mh, r, counts, msg in pool.imap(prepare, [next(source) for _ in range(n)]):
                totals.update(counts)
                if r is not None:
                    mols.append((smi, mh, r))
                elif msg:
                    print(f"MOPAC failed for {smi}: {msg}", file=sys.stderr, flush=True)
            if not mols:
                continue
            with Chem.SDWriter(str(out / ".jobs.sdf")) as w:
                for i, (_, mh, r) in enumerate(mols):
                    w.write(job(mh, f"{i}:init", "minimize", args))
                    w.write(job(r["opt_mol"], f"{i}:atopt", "single", args))
            ours = run_rust(out / ".jobs.sdf")
            missing = {"status": "missing", "message": ""}
            batch = [evaluate(smi, mh, r, ours.get(f"{i}:init", missing), ours.get(f"{i}:atopt", missing), args)
                     for i, (smi, mh, r) in enumerate(mols)]
            todo = [i for i, row in enumerate(batch) if row["outcome"] == "recheck"]
            tasks = [(batch[i]["charge"], symbols(mols[i][1]), ours[f"{i}:init"]["coords"], cfg) for i in todo]
            for i, rc in zip(todo, pool.imap(recheck, tasks)):
                apply_recheck(batch[i], rc, args)

            bad = [i for i, row in enumerate(batch) if row["kinds"]]
            with open(out / "results.tsv", "a") as f:
                f.writelines(map(line, batch))
            with open(out / "mismatches.tsv", "a") as f:
                f.writelines(line(batch[i]) for i in bad)
            with open(out / "mismatches.sdf", "a") as f, Chem.SDWriter(f) as w:
                for i in bad:
                    m = Chem.Mol(mols[i][1])
                    m.SetProp("_Name", mols[i][0])
                    m.SetProp("KINDS", ",".join(batch[i]["kinds"]))
                    w.write(m)
            rows += batch
            totals["compared"] += len(batch)
            totals["mismatch"] += len(bad)
            totals.update(row["outcome"] for row in batch)
            totals.update("check:" + k for row in batch for k in row["kinds"])
            stats["totals"] = dict(sorted(totals.items()))
            stats_path.write_text(json.dumps(stats, indent=1) + "\n")
            print(f"{len(rows)} molecules, {len(bad)} new mismatches | total mismatches "
                  f"{totals['mismatch']}/{totals['compared']}, other minima {totals['other_minimum']}", flush=True)
    summary(rows)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
