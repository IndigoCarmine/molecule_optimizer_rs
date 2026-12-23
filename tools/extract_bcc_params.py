#!/usr/bin/env python3
"""Writes src/data/mopac/bcc.tsv from openff-recharge (MIT).

usage: extract_bcc_params.py <openff-recharge>/scripts/convert-am1-bcc/am1bcc.csv > src/data/mopac/bcc.tsv
"""
import csv
import sys

# 110112 and 120114 are kept as in the paper's table (and in antechamber);
# openff-recharge replaces them by 0.0024 and -0.0172 when it uses the table.

print("# AM1-BCC bond charge corrections (Jakalian, Jack, Bayly, J. Comput. Chem. 23, 1623 (2002)).")
print("# From openff-recharge, Copyright (c) 2020 Simon Boothroyd, MIT license (LICENSE-OPENFF-RECHARGE.txt).")
print("# Columns: atom type, bond type, atom type, correction of the first atom in e (the second gets the negative).")
for r in csv.DictReader(open(sys.argv[1])):
    c = r["Code"]
    print(c[:2], c[2:4], c[4:6], round(float(r["BCC"]), 4), sep="\t")
