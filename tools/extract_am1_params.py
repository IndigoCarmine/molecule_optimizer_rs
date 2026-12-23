#!/usr/bin/env python3
"""Extracts the AM1 parameters used by src/mopac from an OpenMOPAC checkout.

usage: extract_am1_params.py <openmopac>/src > src/data/mopac/am1.tsv

OpenMOPAC: Copyright 2021 Virginia Polytechnic Institute and State University,
Apache License 2.0 (see LICENSE-MOPAC.txt).
"""
import re
import sys

ELEMENTS = [1, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53]
NAMES = ["uss", "upp", "betas", "betap", "zs", "zp", "alp", "gss", "gsp", "gpp", "gp2", "hsp"]
KEYS = {n: n + "am1" for n in NAMES} | {"betas": "betasa", "betap": "betapa"}

src = sys.argv[1]
text = open(f"{src}/models/parameters_for_AM1_C.F90").read()
common = open(f"{src}/models/parameters_C.F90").read()
num = lambda s: s.lower().replace("d", "e")
one = {(k.lower(), int(z)): float(num(v)) for k, z, v in re.findall(r"data\s+(\w+)\(\s*(\d+)\)/\s*([-\d.dD+]+)/", text)}
gau = {(int(k), int(z), int(i)): float(num(v)) for k, z, i, v in re.findall(r"data\s+guesa(\d)\(\s*(\d+),(\d)\)/\s*([-\d.dD+]+)/", text)}
heat = {int(z): float(num(v)) for z, v in re.findall(r"data eheat\((\d+)\)\s*/\s*([-\d.dD+]+)\s*/", common)}

print("# AM1 parameters extracted from OpenMOPAC (tools/extract_am1_params.py).")
print("# Copyright 2021 Virginia Polytechnic Institute and State University, Apache License 2.0")
print("# (see LICENSE-MOPAC.txt). Energies in eV, exponents in 1/bohr, alp in 1/A, eheat in kcal/mol.")
print("# z", *NAMES, "eheat", *[f"{c}{i}" for i in range(1, 5) for c in ("K", "L", "M")], sep="\t")
for z in ELEMENTS:
    row = [one.get((KEYS[n], z), 0.0) for n in NAMES] + [heat[z]]
    row += [gau.get((k, z, i), 0.0) for i in range(1, 5) for k in (1, 2, 3)]
    print(z, *map(repr, row), sep="\t")
