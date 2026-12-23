"""Reference MACE energies and forces from mace-torch's own ASE calculator.

    uv run --project tools/mace python tools/mace/gen_mace_reference.py \
        models/MACE-OFF23_small.model tests/data/mace/mace_off23_small.json

Structures (all with explicit hydrogens):

* examples/data/{butane,paracetamol}.mol and the neutral molecules of
  benches/data/set/initial.sdf made of elements the model knows;
* "distorted": some of them with random displacements (large forces);
* "dimer" and "cluster": several molecules together (non-bonded contacts;
  the cluster has more than 64 atoms, which takes the cell-list path of the
  Rust neighbor list);
* "periodic": molecules in orthorhombic and triclinic cells, one cell
  narrower than the cutoff (several image shells, self-image edges). These
  records carry "cell" (rows = lattice vectors, Å).

The output holds only coordinates and computed numbers (energies in eV,
forces in eV/Å), never model weights.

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


def triclinic(a, b, c, alpha, beta, gamma):
    """Lattice vectors (rows) from cell parameters (Å, degrees)."""
    al, be, ga = np.radians([alpha, beta, gamma])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    return np.array(
        [
            [a, 0.0, 0.0],
            [b * np.cos(ga), b * np.sin(ga), 0.0],
            [cx, cy, np.sqrt(c * c - cx * cx - cy * cy)],
        ]
    )


def extra_structures(base):
    """Distorted, multi-molecule and periodic structures built from `base`
    ((name, Z, positions, charged) records). Deterministic (fixed seed)."""
    rng = np.random.default_rng(20261204)
    out = []
    for name, z, pos, _ in base:
        p = np.array(pos) + rng.normal(scale=0.1, size=(len(z), 3))
        out.append((f"{name} (distorted)", z, p, None))

    (n_but, z_but, p_but, _), (n_par, z_par, p_par, _) = base[0], base[1]
    p_but, p_par = np.array(p_but), np.array(p_par)

    def place_after(p_fixed, p_move, gap):
        """Translates p_move along +x so its closest atom is `gap` Å from p_fixed."""
        p = p_move - p_move.mean(0) + p_fixed.mean(0)
        lo, hi = 0.0, 50.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            d = np.linalg.norm((p + [mid, 0, 0])[:, None] - p_fixed[None], axis=-1).min()
            lo, hi = (mid, hi) if d < gap else (lo, mid)
        return p + [hi, 0, 0]

    out.append(
        (f"{n_par} + {n_but} (dimer)", z_par + z_but,
         np.vstack([p_par, place_after(p_par, p_but, 2.6)]), None)
    )
    # 3 paracetamol + 3 butane (102 atoms) on a 3x2 grid
    rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    zs, ps = [], []
    for k, (zk, pk) in enumerate([(z_par, p_par), (z_but, p_but)] * 3):
        q = (pk - pk.mean(0)) @ (rot if k % 2 else np.eye(3))
        q += [9.0 * (k % 3), 8.0 * (k // 3), 1.0 * k]
        zs += zk
        ps.append(q)
    out.append(("paracetamol x3 + butane x3 (cluster)", zs, np.vstack(ps), None))

    # periodic: orthorhombic box with 2.5 Å between images
    lo_, hi_ = p_but.min(0), p_but.max(0)
    out.append(
        (f"{n_but} (orthorhombic cell)", z_but, p_but - lo_ + 1.0,
         np.diag(hi_ - lo_ + 2.5))
    )
    # triclinic cell, molecule partly outside the cell
    ext = p_par.max(0) - p_par.min(0)
    out.append(
        (f"{n_par} (triclinic cell)", z_par, p_par - p_par.mean(0) + [1.0, 0.5, -0.5],
         triclinic(ext[0] + 2.0, ext[1] + 2.5, ext[2] + 3.0, 80.0, 95.0, 105.0))
    )
    # methane in a cell narrower than the cutoff (images up to 2 cells away)
    ch4_z = [6, 1, 1, 1, 1]
    ch4 = 0.629 * np.array([[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
    out.append(("methane (3.6 A triclinic cell)", ch4_z, ch4 + 0.3,
                triclinic(3.6, 3.8, 4.0, 85.0, 100.0, 95.0)))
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

    structures = [(name, z, np.array(pos), None) for name, z, pos, _ in mols]
    structures += extra_structures(mols[:8])

    records = []
    for name, z, pos, cell in structures:
        if cell is None:
            atoms = Atoms(numbers=z, positions=pos)
        else:
            atoms = Atoms(numbers=z, positions=pos, cell=cell, pbc=True)
        atoms.calc = calc
        e = float(atoms.get_potential_energy())
        f = atoms.get_forces()
        records.append(
            {
                "name": name,
                "atomic_numbers": [int(x) for x in z],
                "positions": np.asarray(pos).tolist(),
                **({} if cell is None else {"cell": np.asarray(cell).tolist()}),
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
