#!/usr/bin/env python3
"""Generates tests/data/mopac/am1.json with OpenMOPAC (and RDKit for the
input structures).

usage: gen_am1_reference.py [mopac executable] > tests/data/mopac/am1.json

Per molecule: input structure (distorted, so that the gradient is large),
1SCF heat of formation without (NOMM) and with the peptide correction,
charges, gradient, orbital energies and dipole, and the heat of formation
and charges after an EF optimization with GNORM=0.01.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

SMILES = {
    "hydrogen": "[H][H]", "water": "O", "ammonia": "N", "methane": "C", "ethylene": "C=C", "acetonitrile": "CC#N",
    "methanol": "CO", "benzene": "c1ccccc1", "nma": "CC(=O)NC", "acetamide": "CC(N)=O", "acetate": "CC(=O)[O-]",
    "methylammonium": "C[NH3+]", "glycine_zwitterion": "[NH3+]CC(=O)[O-]", "imidazole": "c1c[nH]cn1",
    "thiophene": "c1ccsc1", "dmso": "CS(C)=O", "sulfonamide": "CS(=O)(=O)N", "trimethylphosphine": "CP(C)C",
    "dimethylphosphate": "COP(=O)([O-])OC", "tetramethylsilane": "C[Si](C)(C)C", "fluorobenzene": "Fc1ccccc1",
    "chloroform": "ClC(Cl)Cl", "bromoethane": "CCBr", "iodobenzene": "Ic1ccccc1", "iodine": "II", "bromochloride": "BrCl",
    "nitrobenzene": "O=[N+]([O-])c1ccccc1", "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "water_dimer": "O.O",
}


def aux(text, key):
    m = re.search(rf"^ {key}(?::[^=\[]*)?(?:\[\d+\])?=(.*(?:\n(?! [A-Z_]+[:\[=]).*)*)", text, re.M)
    vals = [float(x.replace("D", "E")) for x in re.findall(r"[-+]?\d*\.?\d+(?:[DE][-+]\d+)?", m[1])]
    return vals


def run(exe, keywords, atoms, xyz):
    with tempfile.TemporaryDirectory() as d:
        with open(f"{d}/m.mop", "w") as f:
            f.write(f"{keywords} AUX(PRECISION=9,XP)\n\n\n")
            for a, p in zip(atoms, xyz):
                f.write(f"{a} {p[0]:.6f} 1 {p[1]:.6f} 1 {p[2]:.6f} 1\n")
        subprocess.run([exe, "m.mop"], cwd=d, check=True, capture_output=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
        if not os.path.exists(f"{d}/m.aux"):
            sys.exit(f"{keywords}: no AUX file\n" + open(f"{d}/m.out").read()[-1500:])
        return open(f"{d}/m.aux").read()


exe = sys.argv[1] if len(sys.argv) > 1 else "mopac"
rng = np.random.default_rng(1)
out = []
for name, smi in SMILES.items():
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    AllChem.EmbedMolecule(m, randomSeed=7)
    q = Chem.GetFormalCharge(m)
    atoms = [a.GetSymbol() for a in m.GetAtoms()]
    xyz = np.round(m.GetConformer().GetPositions() + rng.uniform(-0.05, 0.05, (len(atoms), 3)), 6)
    if name == "water_dimer":
        for i in Chem.GetMolFrags(m)[1]:
            xyz[i] = np.round(xyz[i] + [0.0, 0.0, 2.9], 6)
    base = f"AM1 CHARGE={q} RELSCF=0.001"
    sp = run(exe, base + " 1SCF GRADIENTS NOMM", atoms, xyz)
    mm = run(exe, base + " 1SCF", atoms, xyz)
    opt = run(exe, base + " EF GNORM=0.01 LET NOMM", atoms, xyz)
    out.append({
        "name": name, "charge": q, "z": [a.GetAtomicNum() for a in m.GetAtoms()], "xyz": xyz.tolist(),
        "heat": aux(sp, "HEAT_OF_FORMATION")[0], "heat_mm": aux(mm, "HEAT_OF_FORMATION")[0],
        "charges": aux(sp, "ATOM_CHARGES"), "gradient": aux(sp, "GRADIENTS"),
        "eigenvalues": aux(sp, "EIGENVALUES"), "nocc": aux(sp, "MOLECULAR_ORBITAL_OCCUPANCIES").count(2.0), "dipole": aux(sp, "DIP_VEC"),
        "opt_heat": aux(opt, "HEAT_OF_FORMATION")[0], "opt_charges": aux(opt, "ATOM_CHARGES"),
        "opt_xyz": aux(opt, "ATOM_X_OPT"),
    })
print("[\n" + ",\n".join(json.dumps(m) for m in out) + "\n]")
