#!/usr/bin/env python3
"""References for the AM1-BCC tests, made with RDKit and AmberTools (antechamber, am1bcc, sqm).

usage: gen_bcc_reference.py <repository>     (AMBERHOME set, its bin in PATH)

Writes to tests/data/mopac:
  bcc.sdf      many functional groups, property BCC: bond charge corrections (am1bcc on zero charges)
  bcc_set.tsv  the same corrections for benches/data/set/mmff_opt.sdf, one molecule per line
  am1bcc.sdf   property AM1BCC: charges of `antechamber -c bcc`
"""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from rdkit import Chem
from rdkit.Chem import AllChem

SMILES = """
CC(=O)O CC(=O)[O-] CC(=O)OC O=C1CCCO1 O=C1CCCN1 O=C1NCCN1 CC(=O)N(C)C CC=O CC(C)=O NC(N)=O NC(N)=[NH2+]
CC(N)=[NH2+] CC(N)=N CN=C(N)N CC(=S)N CC(=S)[S-] CC(=O)[S-] CC(=O)Cl O=C=O CN=C=O CN=C=S CC#N CC#C C=C=C
[C-]#[N+]C CN=[N+]=[N-] C[N+](=O)[O-] c1ccccc1[N+](=O)[O-] C[N+](C)(C)[O-] c1cc[n+]([O-])cc1 CON=O
CC=[N+](C)[O-] CC=NO CC=NC CN(C)N=O CN=NC c1ccccc1N=Nc1ccccc1 CNN CNO CON CS CSC CSSC C[S-] CS(C)=O
C[S+](C)[O-] CS(C)(=O)=O CS(=O)(=O)[O-] CS(=O)(=O)O CS(=O)(=O)N CS(=O)(=O)[N-]C COS(=O)(=O)[O-] CS(=O)O
CS(=O)[O-] CS(=O)(=O)Cl CS(=O)(=O)F C[S+](C)C COP(=O)([O-])OC COP(=O)(OC)OC CP(=O)(O)O CP(=O)([O-])O
CP(=O)([O-])[O-] CP(C)C CP(C)(C)=O COP(=S)(OC)OC COP(=O)(N)OC C[P+](C)(C)C COP(OC)OC c1ccccc1 c1ccncc1
c1ccncc1C c1cnc[nH]1 Cn1ccnc1 c1cc[nH]c1 c1ccoc1 c1ccsc1 c1cocn1 c1cscn1 c1conc1 c1csnc1 c1cn[nH]c1 c1nnn[nH]1
c1nc[nH]n1 c1nn[n-]n1 c1c[n-]cn1 c1c[nH]c[nH+]1 c1ccc2[nH]ccc2c1 c1ccc2occc2c1 c1ccc2sccc2c1 c1ccc2[nH]cnc2c1
c1ccc2ncccc2c1 c1ccc2ccccc2c1 c1ccc2cc3ccccc3cc2c1 c1ccc2c(c1)ccc1ccccc12 c1ccc2c(c1)[nH]c1ccccc12
c1ccc2c(c1)Cc1ccccc12 c1ncc2[nH]cnc2n1 Nc1ncnc2[nH]cnc12 O=c1cc[nH]c(=O)[nH]1 Cn1cnc2c1c(=O)n(C)c(=O)n2C
O=c1cccc[nH]1 O=c1ccocc1 O=c1ccc2ccccc2o1 c1cc[nH+]cc1 C[n+]1ccccc1 c1ccc[o+]c1 c1ccc[cH+]cc1 c1ccc2cccc-2cc1
O=C1C=CC(=O)C=C1 C1=CCC=C1 C1=CC=CC=CC=C1 C=CC=C C=CC=O CC=CO CC(=O)[CH-]C(C)=O [O-]c1ccccc1 C[O-] C=C[O-]
c1ccccc1[S-] Oc1ccccc1 Nc1ccccc1 COc1ccccc1 CC(=O)Oc1ccccc1 CNC(=O)c1ccccc1 CC(=O)Nc1ccccc1 O=C(O)c1ccccc1
NS(=O)(=O)c1ccccc1 c1ccc(-c2ccccc2)cc1 c1ccc(-c2ccccn2)nc1 c1ccc(-c2ccco2)cc1 Fc1ccccc1 Clc1ccccc1 Brc1ccccc1
Ic1ccccc1 Fc1ccccn1 Clc1ccccn1 CF CCl CBr CI C(F)(F)F C=CF C=CCl C#CCl C[Si](C)(C)C C[SiH3] C[Si](C)(C)Cl
CO[Si](C)(C)C C[NH3+] CC(=O)CC(=O)[O-] NCC(=O)O [NH3+]CC(=O)[O-] O N OO CC(=O)NC(C)C(=O)NC O=C1NC(=O)c2ccccc21
O=C1OC(=O)CC1 O=C1c2ccccc2C(=O)c2ccccc21 CN1C(=O)C=CC1=O CC(=O)ON1C(=O)CCC1=O COC(=O)N CC(=O)OC(C)=O
NC(=O)[O-] CNC(=S)NC SC#N O=[N+]([O-])OC CC(=O)NO CC(=O)N[O-] c1ccc2nsnc2c1 c1ccc2nonc2c1 c1ccc2c(c1)OCO2
C1COCCN1 C1CCNCC1 C1CC1 C1CO1 c1nnc(N)s1 Cc1noc(C)n1 c1ncncn1 c1cnccn1 c1ccnnc1 c1cn2ccccc2n1 c1ccn2cccc2c1
c1ccc2[nH]nnc2c1 CN(C)c1ccncc1 CN(C)C=O CN(C)C=[N+](C)C CC(=O)N1CCCC1 C=C(C)C(=O)OC CC(=N)C N=C=N CN=C=NC
N#Cc1ccccc1 CC(C)=[OH+] FC(F)=C C=C=O CN(C)S(C)(=O)=O CS(=N)(C)=O CS(=O)N CSC(C)=O CSC(=S)SC c1cc[se]c1
""".split()
FULL = """
O C CO CC(=O)O CC(=O)[O-] C[NH3+] CC(N)=O CNC(C)=O CC#N CS(C)=O CS(N)(=O)=O c1ccccc1 c1ccncc1 c1cnc[nH]1 c1ccsc1
Fc1ccccc1 Clc1ccccc1 Brc1ccccc1 O=[N+]([O-])c1ccccc1 NC(N)=[NH2+] c1ccc2[nH]ccc2c1 COP(=O)([O-])OC
""".split()


def molecule(smiles):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(m, randomSeed=7) != 0:
        return None
    if AllChem.MMFFHasAllMoleculeParams(m):
        AllChem.MMFFOptimizeMolecule(m)
    Chem.Kekulize(m, True)
    m.SetProp("_Name", smiles)
    return m


def charges(path):
    return " ".join(l.split()[-2] for l in open(path) if l.startswith("ATOM"))


def antechamber(m, d, *args):
    Chem.MolToMolFile(m, f"{d}/in.mol")
    cmd = ["antechamber", "-i", "in.mol", "-fi", "mdl", "-o", "t.ac", "-fo", "ac", "-nc", str(Chem.GetFormalCharge(m)), "-dr", "n", *args]
    subprocess.run(cmd, cwd=d, check=True, capture_output=True)


def corrections(m):
    with tempfile.TemporaryDirectory() as d:
        antechamber(m, d, "-at", "bcc")
        subprocess.run(["am1bcc", "-i", "t.ac", "-o", "o.ac", "-f", "ac", "-j", "5"], cwd=d, check=True, capture_output=True)
        return charges(f"{d}/o.ac")


def full(m):
    with tempfile.TemporaryDirectory() as d:
        antechamber(m, d, "-c", "bcc")
        return charges(f"{d}/t.ac")


def write(path, mols, prop, values):
    w = Chem.SDWriter(path)
    for m, v in zip(mols, values):
        m.SetProp(prop, v)
        w.write(m)
    w.close()


root = sys.argv[1]
out = f"{root}/tests/data/mopac"
with ThreadPoolExecutor(os.cpu_count() - 1) as pool:
    mols = [m for m in map(molecule, SMILES) if m]
    write(f"{out}/bcc.sdf", mols, "BCC", pool.map(corrections, mols))
    mols = list(Chem.SDMolSupplier(f"{root}/benches/data/set/mmff_opt.sdf", removeHs=False))
    open(f"{out}/bcc_set.tsv", "w").write("\n".join(pool.map(corrections, mols)) + "\n")
    mols = [molecule(s) for s in FULL]
    write(f"{out}/am1bcc.sdf", mols, "AM1BCC", pool.map(full, mols))
