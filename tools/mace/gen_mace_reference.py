"""Reference MACE energies and forces from mace-torch's own ASE calculator.

    uv run --project tools/mace python tools/mace/gen_mace_reference.py \
        models/MACE-OFF23_small.model tests/data/mace/mace_off23_small.json

Molecules: examples/data/{butane,paracetamol}.mol and the neutral molecules
of benches/data/set/initial.sdf made of elements the model knows (all with
explicit hydrogens). The output holds only coordinates and computed numbers
(energies in eV, forces in eV/Å), never model weights.

Loading a .model file unpickles Python objects: only use trusted files.

This script is part of molecule_optimizer_rs (BSD-3-Clause).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers as ASE_Z

ROOT = Path(__file__).resolve().parents[2]


def parse_molblocks(text: str):
    """Minimal V2000 reader: (name, [Z], [[x,y,z]], charged?) per record."""
    out = []
    for block in text.split("$$$$"):
        lines = block.strip("\n").splitlines()
        if len(lines) < 4:
            continue
        name = lines[0].strip()
        counts = lines[3]
        na, nb = int(counts[0:3]), int(counts[3:6])
        z, pos = [], []
        for line in lines[4 : 4 + na]:
            pos.append([float(line[0:10]), float(line[10:20]), float(line[20:30])])
            z.append(ASE_Z[line[31:34].strip()])
        charged = any(l.startswith("M  CHG") for l in lines[4 + na + nb :])
        charged |= any(line[36:39].strip() not in ("", "0") for line in lines[4 : 4 + na])
        out.append((name, z, pos, charged))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--max-set", type=int, default=40, help="molecules taken from the bench set")
    args = ap.parse_args()

    from mace.calculators import MACECalculator

    calc = MACECalculator(model_paths=args.model, device="cpu", default_dtype="float64")
    known = set(int(a) for a in calc.models[0].atomic_numbers.tolist())
    r_max = float(calc.models[0].r_max)

    mols = []
    for f in ["examples/data/butane.mol", "examples/data/paracetamol.mol"]:
        mols += parse_molblocks((ROOT / f).read_text())
    set_mols = [m for m in parse_molblocks((ROOT / "benches/data/set/initial.sdf").read_text())]
    set_mols = [m for m in set_mols if not m[3] and set(m[1]) <= known][: args.max_set]
    mols += set_mols

    records = []
    for name, z, pos, _ in mols:
        atoms = Atoms(numbers=z, positions=np.array(pos))
        atoms.calc = calc
        e = float(atoms.get_potential_energy())
        f = atoms.get_forces()
        records.append(
            {
                "name": name,
                "atomic_numbers": z,
                "positions": pos,
                "energy_ev": e,
                "forces_ev_per_a": f.tolist(),
            }
        )
        print(f"{name:30s} {len(z):4d} atoms  E = {e:.8f} eV")

    out = {
        "model": Path(args.model).name,
        "r_max": r_max,
        "dtype": "float64",
        "generator": "mace.calculators.MACECalculator",
        "molecules": records,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {len(records)} molecules to {args.out}")


if __name__ == "__main__":
    main()
