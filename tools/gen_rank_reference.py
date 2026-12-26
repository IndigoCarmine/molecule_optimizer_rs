#!/usr/bin/env python
"""Generate RDKit references for tests/rank_reference.rs.

Usage:
    python tools/gen_rank_reference.py

Writes into ``tests/data/rings/``:

* ``ranks.sdf``   molecules with explicit hydrogens and ETKDG coordinates
* ``ranks.json``  per record: ``ranks`` (CanonicalRankAtomsInFragment over all
  atoms and bonds), ``kekule_double`` (double bonds after Kekulize) and
  ``depict`` (Compute2DCoords, as ``[x, y]``)

The molecules have what the other references lack: ring-stereo centers
(``_ringStereoAtoms``), double bonds of unknown configuration
(``STEREOANY``), and bridged ring systems whose 2D layout depends on the order
of the rings in a fused system (RDKit 2026.09.3, findFusedRingSystems).

Requires RDKit 2026.09.3.
"""
import json
import os

from rdkit import Chem, rdBase
from rdkit.Chem import rdDepictor, rdDistGeom

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "data", "rings")

SMILES = [
    # ring stereo
    "C#C[C@]12CC[C@H](CC1)C2", "S[C@H]1CC[C@H](c2nccs2)CC1", "C[C@]1(NC=O)CC[C@H](c2ccco2)CC1",
    "O=CC[C@]1(Cl)[C@H]2CC[C@]1(CC=O)CC2", "OOCCc1ccc([C@H]2C[C@H](c3ccco3)C2)[nH]1",
    "C[C@H]1CC[C@@H](C)CC1", "C1CC(C23CCC(CC2)C3)CCN1",
    # double bonds of unknown configuration
    "NC(N)=NNC=O", "N=C1C=CCCC1", "C=C(C=N)OC=O", "C=CC(=P)[S@@](=O)N=O", "O=S(=O)(N=Cc1ccco1)NC1=NN1",
    "ON=CC1=C(O)CCCC1", "C=CC(N=C(N)N=N)=C(S)NN",
    # ring order in fused systems
    "C#CON(CC1(O)CC2SC1C1CC(N=[N+]=[N-])C21C(F)(F)F)C(=O)[O-]", "c1c[nH]c(C2C34CC5C3C5C24c2ccco2)c1",
    "C=C1N2C3C4(c5csc(O)c5)OC12C34N[SH](=O)=O", "C1=C2C3C4C12C34c1ccc(-c2ccccn2)s1",
    "CC(=O)C1=C2CC2C2(N)C3(C(N)=O)C4C3(C)C142", "C1=CC2=C3C4=C1C=CC5=C4C6=C(C=C5)C=CC(=C36)C=C2",
]


def main():
    print("RDKit", rdBase.rdkitVersion)
    rdDepictor.SetPreferCoordGen(False)
    blocks, recs = [], []
    for smi in SMILES:
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        assert rdDistGeom.EmbedMolecule(m, randomSeed=7) == 0, smi
        m.SetProp("_Name", smi)
        block = Chem.MolToMolBlock(m)
        m = Chem.MolFromMolBlock(block, removeHs=False)
        n, nb = m.GetNumAtoms(), m.GetNumBonds()
        k = Chem.RWMol(m)
        Chem.Kekulize(k, clearAromaticFlags=True)
        rec = {
            "ring_stereo": sum(a.HasProp("_ringStereoAtoms") for a in m.GetAtoms()),
            "stereo_any": sum(b.GetStereo() == Chem.BondStereo.STEREOANY for b in m.GetBonds()),
            "ranks": list(Chem.CanonicalRankAtomsInFragment(m, list(range(n)), list(range(nb)))),
            "kekule_double": [b.GetIdx() for b in k.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE],
        }
        rdDepictor.Compute2DCoords(m)
        rec["depict"] = [list(p)[:2] for p in m.GetConformer().GetPositions().tolist()]
        blocks.append(block + "$$$$\n")
        recs.append(rec)
    with open(os.path.join(OUT, "ranks.sdf"), "w", newline="\n") as fh:
        fh.write("".join(blocks))
    with open(os.path.join(OUT, "ranks.json"), "w", newline="\n") as fh:
        fh.write("[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in recs) + "\n]\n")
    print(len(recs), "molecules; ring stereo in", sum(r["ring_stereo"] > 0 for r in recs), "| STEREOANY in", sum(r["stereo_any"] > 0 for r in recs))


if __name__ == "__main__":
    main()
