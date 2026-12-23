"""Random-molecule fuzzer: RDKit vs molecule_optimizer_rs energies.

Loop: generate random SMILES -> RDKit 3D structure (ETKDGv3, explicit H) ->
minimize with RDKit (MMFF94 / UFF, BFGS) and with this crate
(`examples/rdkit_compare.rs`, same start, same max iterations) -> compare.
Molecules whose results differ are appended to

  <out>/mismatches.tsv   one line per (molecule, force field), with all values
  <out>/mismatches.sdf   the initial 3D structure (reproduce from exactly it)

and running totals are kept in <out>/stats.json.

Checks per molecule and force field (tolerances as in tests/bench_set.rs):
  e_initial       energy at the initial structure, relative diff > --e-tol
  e_at_rdkit_opt  energy at RDKit's minimized structure, relative > --e-tol
                  (force field differs; e_initial alone can miss it)
  e_min           final energy of the minimizations, |diff| > --emin-tol
  converged       one side converged, the other hit max iterations
  rust_*          our side failed (build_error / panic / parse_error)
Molecules RDKit cannot type for a force field are skipped for that one.

Usage (from this directory):
  uv run fuzz.py                       # loop forever, both force fields
  uv run fuzz.py --batches 10 --ff mmff --batch-size 32 --seed 1
"""

import argparse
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

from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import AllChem
from rdkit.Chem.rdEnumerateStereoisomers import StereoEnumerationOptions, StereoisomerEnumerator

RDLogger.DisableLog("rdApp.*")

REPO = Path(__file__).resolve().parents[2]
BIN = REPO / "target" / "release" / "examples" / "rdkit_compare"

# --- random molecule generator --------------------------------------------

ATOMS = [("C", 50), ("N", 12), ("O", 12), ("S", 4), ("F", 4), ("Cl", 3), ("Br", 1.5), ("I", 0.5), ("P", 1)]
FRAGMENTS = [
    # rings
    "c1ccccc1", "c1ccncc1", "c1ccoc1", "c1ccsc1", "c1cc[nH]c1", "c1c[nH]cn1", "c1cnccn1",
    "c1ncncn1", "c1ccc2ccccc2c1", "c1ccc2[nH]ccc2c1", "c1cscn1", "c1cocn1", "O=c1cc[nH]c(=O)[nH]1",
    "C1CC1", "C1CCC1", "C1CCCC1", "C1CCCCC1", "C1CCNCC1", "C1CCOC1", "C1COCCN1", "C1CCSC1",
    "C1=CCCCC1", "O=C1CCCN1", "O=C1CCCC1", "C1CC2CCC1C2",
    # functional groups
    "C(=O)O", "C(=O)N", "C(=O)C", "C(=O)OC", "C#N", "[N+](=O)[O-]", "S(=O)(=O)N", "S(=O)(=O)C",
    "C(F)(F)F", "OC", "C=C", "C#C", "C(=O)[O-]", "[NH3+]", "[N+](C)(C)C", "P(=O)(O)O",
    "N=C(N)N", "C=NO", "N=[N+]=[N-]", "OO", "NN", "SC", "S(C)=O", "C=O", "NC(=O)N",
]
_FRAG_MOLS = None


def frag_mols():
    global _FRAG_MOLS
    if _FRAG_MOLS is None:
        _FRAG_MOLS = [Chem.MolFromSmiles(s) for s in FRAGMENTS]
        assert all(m is not None for m in _FRAG_MOLS)
    return _FRAG_MOLS


BOND = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}


def open_sites(mol, order=1):
    """Atoms that can take a new bond of `order` (enough H; no aromatic multiple bonds)."""
    return [
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetTotalNumHs() >= order and not (order > 1 and a.GetIsAromatic())
    ]


def add_bond(rw, i, j, order):
    rw.AddBond(i, j, BOND[order])
    for k in (i, j):
        a = rw.GetAtomWithIdx(k)
        if a.GetNumExplicitHs() > 0:
            a.SetNumExplicitHs(max(0, a.GetNumExplicitHs() - order))


def finish(rw):
    """Sanitized canonical molecule after an edit, or None if the edit is invalid."""
    try:
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        return Chem.MolFromSmiles(Chem.MolToSmiles(m))
    except Exception:
        return None


def step(mol, rng):
    """One random edit; returns the new molecule or None."""
    action = rng.choices(["atom", "fragment", "ring"], weights=[5, 3, 1])[0]
    if action == "atom":
        order = rng.choices([1, 2, 3], weights=[10, 3, 1])[0]
        sites = open_sites(mol, order)
        if not sites:
            return None
        sym = rng.choices([a for a, _ in ATOMS], weights=[w for _, w in ATOMS])[0]
        rw = Chem.RWMol(mol)
        new = rw.AddAtom(Chem.Atom(sym))
        add_bond(rw, rng.choice(sites), new, order)
        return finish(rw)
    if action == "fragment":
        frag = rng.choice(frag_mols())
        sites_a, sites_b = open_sites(mol), open_sites(frag)
        if not sites_a or not sites_b:
            return None
        n = mol.GetNumAtoms()
        rw = Chem.RWMol(Chem.CombineMols(mol, frag))
        add_bond(rw, rng.choice(sites_a), n + rng.choice(sites_b), 1)
        return finish(rw)
    # ring closure: two non-aromatic atoms with H, giving a 3- to 8-membered ring
    sites = [i for i in open_sites(mol) if not mol.GetAtomWithIdx(i).GetIsAromatic()]
    if len(sites) < 2:
        return None
    dm = Chem.GetDistanceMatrix(mol)
    pairs = [(i, j) for i in sites for j in sites if i < j and 2 <= dm[i][j] <= 7]
    if not pairs:
        return None
    i, j = rng.choice(pairs)
    rw = Chem.RWMol(mol)
    add_bond(rw, i, j, 1)
    return finish(rw)


def random_smiles(rng, max_heavy):
    target = rng.randint(3, max_heavy)
    mol = Chem.MolFromSmiles(rng.choice(FRAGMENTS + [a for a, _ in ATOMS[:4]] * 3))
    for _ in range(200):
        if mol.GetNumAtoms() >= target:
            break
        new = step(mol, rng)
        if new is not None and new.GetNumAtoms() <= max_heavy:
            mol = new
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return None
    if rng.random() < 0.5:  # random stereo for the unassigned centers
        opts = StereoEnumerationOptions()
        opts.onlyUnassigned = True
        opts.maxIsomers = 16
        opts.randomSeed = rng.getrandbits(31)
        isomers = list(StereoisomerEnumerator(mol, options=opts))
        if isomers:
            mol = rng.choice(isomers)
    return Chem.MolToSmiles(mol)


# --- RDKit side -----------------------------------------------------------

def embed(mol, seed):
    for rand in (False, True):
        p = AllChem.ETKDGv3()
        p.randomSeed = seed
        p.useRandomCoords = rand
        if hasattr(p, "timeout"):
            p.timeout = 10
        if AllChem.EmbedMolecule(mol, p) == 0:
            return True
    return False


def roundtrip(mol):
    """Through a molblock, so all energies use exactly the coordinates in the SD file."""
    return Chem.MolFromMolBlock(Chem.MolToMolBlock(mol), removeHs=False)


def rdkit_ff(kind, mol):
    if kind == "MMFF":
        props = AllChem.MMFFGetMoleculeProperties(mol)
        return None if props is None else AllChem.MMFFGetMoleculeForceField(mol, props)
    if not AllChem.UFFHasAllMoleculeParams(mol):
        return None
    return AllChem.UFFGetMoleculeForceField(mol)


def rdkit_run(kind, mol, max_iters):
    work = Chem.Mol(mol)
    ff = rdkit_ff(kind, work)
    if ff is None:
        return None
    e0 = ff.CalcEnergy(ff.Positions())
    res = ff.Minimize(maxIts=max_iters)
    pos = list(ff.Positions())
    e_min = ff.CalcEnergy(pos)
    conf = work.GetConformer()
    for i in range(work.GetNumAtoms()):
        conf.SetAtomPosition(i, (pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]))
    opt = roundtrip(work)
    opt_copy = Chem.Mol(opt) if opt is not None else None  # must outlive the force field built on it
    ff_opt = rdkit_ff(kind, opt_copy) if opt_copy is not None else None
    if ff_opt is None:  # the optimized structure no longer types after the molblock round trip
        return "opt_retype_failed"
    e_opt = ff_opt.CalcEnergy()
    return {"e0": e0, "e_min": e_min, "converged": res == 0, "opt": opt, "e_opt": e_opt}


def prepare(task):
    """Worker: SMILES -> 3D structure -> RDKit results. Returns (smi, mol, {ff: result}, counters)."""
    smi, seed, kinds_ff, max_iters = task
    counts = Counter()
    mh = Chem.AddHs(Chem.MolFromSmiles(smi))
    if not embed(mh, seed):
        counts["embed_failed"] += 1
        return smi, None, {}, counts
    mh = roundtrip(mh)
    if mh is None:
        counts["roundtrip_failed"] += 1
        return smi, None, {}, counts
    rd = {}
    for kind in kinds_ff:
        try:
            r = rdkit_run(kind, mh, max_iters)
        except Exception as e:
            print(f"RDKit error ({kind}) for {smi}: {e!r}", file=sys.stderr, flush=True)
            r = "error"
        if r is None:
            counts[f"rdkit_no_params_{kind}"] += 1
        elif isinstance(r, str):
            counts[f"rdkit_{r}_{kind}"] += 1
        else:
            rd[kind] = r
    return smi, mh, rd, counts


# --- driver ---------------------------------------------------------------

def job_record(mol, job_id, kind, mode, max_iters):
    m = Chem.Mol(mol)
    m.SetProp("_Name", job_id)
    for k, v in (("JOB_ID", job_id), ("FF", kind), ("MODE", mode), ("MAX_ITERS", str(max_iters))):
        m.SetProp(k, v)
    return m


def run_rust(sdf_path):
    out = subprocess.run([str(BIN), str(sdf_path)], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"rdkit_compare failed ({out.returncode}):\n{out.stderr}")
    results = {}
    for line in out.stdout.splitlines():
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


def rel(a, b):
    return abs(a - b) / max(abs(b), 1.0)


def compare(rd, ours_init, ours_opt, args):
    kinds = []
    for r in (ours_init, ours_opt):
        if r is None or r["status"] != "ok":
            kinds.append("rust_" + (r["status"] if r else "missing"))
    if kinds:
        return sorted(set(kinds))
    if rel(ours_init["e0"], rd["e0"]) > args.e_tol:
        kinds.append("e_initial")
    if rel(ours_opt["e0"], rd["e_opt"]) > args.e_tol:
        kinds.append("e_at_rdkit_opt")
    if abs(ours_init["e_final"] - rd["e_min"]) > args.emin_tol:
        kinds.append("e_min")
    if ours_init["converged"] != rd["converged"]:
        kinds.append("converged")
    return kinds


TSV_HEADER = (
    "time\tsmiles\tff\tkinds\tn_atoms\trdkit_e_initial\tours_e_initial\trdkit_e_at_opt\tours_e_at_opt"
    "\trdkit_e_min\tours_e_min\trdkit_converged\tours_converged\tours_iterations\tmessage\n"
)


def fmt(v):
    return "" if v is None else (f"{v:.10f}" if isinstance(v, float) else str(v))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ff", default="mmff,uff", help="comma list of mmff, uff (default both)")
    ap.add_argument("--batches", type=int, default=0, help="number of batches; 0 = loop forever")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-heavy", type=int, default=30, help="max heavy atoms per molecule")
    ap.add_argument("--max-iters", type=int, default=10000, help="minimizer iteration limit (both sides)")
    ap.add_argument("--e-tol", type=float, default=1e-8, help="relative tolerance for single-point energies")
    ap.add_argument("--emin-tol", type=float, default=1e-4, help="kcal/mol tolerance for minimized energies")
    ap.add_argument("--seed", type=int, default=None, help="random seed (default: time)")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"), help="output directory")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="worker processes for the RDKit side (default: half the CPUs)")
    ap.add_argument("--no-build", action="store_true", help="do not run cargo build first")
    args = ap.parse_args()
    kinds_ff = [k.strip().upper() for k in args.ff.split(",") if k.strip()]
    assert all(k in ("MMFF", "UFF") for k in kinds_ff), args.ff

    if not args.no_build:
        subprocess.run(
            [shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo"), "build", "--release", "--example", "rdkit_compare"], cwd=REPO, check=True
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
    stats.setdefault("runs", []).append({"seed": seed, "rdkit": rdBase.rdkitVersion, "start": time.strftime("%F %T")})
    totals = Counter(stats.get("totals", {}))
    print(f"RDKit {rdBase.rdkitVersion}, seed {seed}, results -> {out}", flush=True)

    seen = set()
    batch = 0
    pool = multiprocessing.Pool(args.jobs)
    while args.batches == 0 or batch < args.batches:
        batch += 1
        candidates = []
        while len(candidates) < args.batch_size:
            smi = random_smiles(rng, args.max_heavy)
            totals["generated"] += 1
            if smi is not None and smi not in seen:
                seen.add(smi)
                candidates.append((smi, rng.getrandbits(31), kinds_ff, args.max_iters))
        mols = []  # (smiles, mol with H and 3D coords, {ff: rdkit result})
        for smi, mh, rd, counts in pool.imap(prepare, candidates):
            totals.update(counts)
            if rd:
                mols.append((smi, mh, rd))

        w = Chem.SDWriter(str(jobs_path))
        for n, (smi, mh, rd) in enumerate(mols):
            for kind, r in rd.items():
                w.write(job_record(mh, f"{n}:{kind}:init", kind, "minimize", args.max_iters))
                w.write(job_record(r["opt"], f"{n}:{kind}:atopt", kind, "single", args.max_iters))
        w.close()
        ours = run_rust(jobs_path)

        bad_lines, bad_mols = [], []
        for n, (smi, mh, rd) in enumerate(mols):
            for kind, r in rd.items():
                totals[f"compared_{kind}"] += 1
                oi, oo = ours.get(f"{n}:{kind}:init"), ours.get(f"{n}:{kind}:atopt")
                kinds = compare(r, oi, oo, args)
                if not kinds:
                    continue
                totals[f"mismatch_{kind}"] += 1
                for k in kinds:
                    totals[f"{kind}:{k}"] += 1
                oi, oo = oi or {}, oo or {}
                bad_lines.append("\t".join(fmt(v) for v in (
                    time.strftime("%F %T"), smi, kind, ",".join(kinds), mh.GetNumAtoms(),
                    r["e0"], oi.get("e0"), r["e_opt"], oo.get("e0"),
                    r["e_min"], oi.get("e_final"), int(r["converged"]),
                    int(oi["converged"]) if "converged" in oi else None, oi.get("iterations"),
                    oi.get("message") or oo.get("message"),
                )) + "\n")
                m = Chem.Mol(mh)
                m.SetProp("_Name", smi)
                for k, v in (("SMILES", smi), ("FF", kind), ("KINDS", ",".join(kinds)),
                             ("RDKIT_E_INITIAL", fmt(r["e0"])), ("RDKIT_E_MIN", fmt(r["e_min"])),
                             ("OURS_E_INITIAL", fmt(oi.get("e0"))), ("OURS_E_MIN", fmt(oi.get("e_final")))):
                    m.SetProp(k, v)
                bad_mols.append(m)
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
        summary = ", ".join(f"{k} {totals[f'mismatch_{k}']}/{totals[f'compared_{k}']}" for k in kinds_ff)
        print(f"batch {batch}: {len(mols)} molecules, {len(bad_lines)} new mismatches | total mismatches {summary}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
