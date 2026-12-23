"""Export a MACE model to the TorchScript format read by molecule_optimizer_rs.

    uv run --project tools/mace python tools/mace/export_torchscript.py \
        models/MACE-OFF23_small.model models/MACE-OFF23_small.molopt.pt [--dtype float64]

The input is a model saved by mace-torch (`torch.save` of the whole module).
Loading it unpickles Python objects, so only export model files from a
source you trust.

The output wraps the model in `MolOptMace`, whose TorchScript interface is
the contract with the Rust side (`src/ml/mace/torchscript.rs`):

    forward(positions:   f[N,3]   Å
            node_index:  i64[N]   index of each atom in atomic_numbers()
            edge_index:  i64[2,E] row 0 = sender, row 1 = receiver
            shifts:      f[E,3]   Å, vector = pos[receiver] - pos[sender] + shift
            cell:        f[3,3]   Å (zeros without a cell)
            compute_force: bool)
        -> (energy: f[] eV, forces: f[N,3] eV/Å; zeros if not computed)
    r_max() -> float                      cutoff in Å
    atomic_numbers() -> i64[K]            elements the model knows
    atomic_energies() -> f[K]             isolated-atom reference energies E0 (eV)
    float_bits() -> int                   32 or 64 (dtype of f)
    interface_version() -> int            1

The model weights keep their own license (MACE-OFF: Academic Software
License, no commercial use); the exported file must not be redistributed
with this crate.

This script is part of molecule_optimizer_rs (BSD-3-Clause).
"""

from __future__ import annotations

import argparse
from typing import Tuple

import torch
from e3nn.util import jit

INTERFACE_VERSION = 1


class MolOptMace(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, float_bits: int):
        super().__init__()
        self.model = model
        z = model.atomic_numbers.detach().to(torch.int64).clone()
        self.register_buffer("z_table", z)
        e0 = model.atomic_energies_fn.atomic_energies.detach().clone()
        if e0.dim() == 2:  # multi-head models: [heads, K]; use head 0
            e0 = e0[0]
        self.register_buffer("e0_table", e0.reshape(-1))
        self.r_max_value = float(model.r_max)
        self.float_bits_value = int(float_bits)
        self.num_elements = int(z.numel())

    @torch.jit.export
    def r_max(self) -> float:
        return self.r_max_value

    @torch.jit.export
    def atomic_numbers(self) -> torch.Tensor:
        return self.z_table

    @torch.jit.export
    def atomic_energies(self) -> torch.Tensor:
        return self.e0_table

    @torch.jit.export
    def float_bits(self) -> int:
        return self.float_bits_value

    @torch.jit.export
    def interface_version(self) -> int:
        return 1

    def forward(
        self,
        positions: torch.Tensor,
        node_index: torch.Tensor,
        edge_index: torch.Tensor,
        shifts: torch.Tensor,
        cell: torch.Tensor,
        compute_force: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = positions.shape[0]
        node_attrs = torch.nn.functional.one_hot(node_index, self.num_elements).to(positions.dtype)
        batch = torch.zeros(n, dtype=torch.int64, device=positions.device)
        ptr = torch.tensor([0, n], dtype=torch.int64, device=positions.device)
        data = {
            "positions": positions,
            "node_attrs": node_attrs,
            "edge_index": edge_index,
            "shifts": shifts,
            "unit_shifts": torch.zeros_like(shifts),
            "cell": cell,
            "batch": batch,
            "ptr": ptr,
        }
        out = self.model(data, training=False, compute_force=compute_force)
        energy = out["energy"]
        assert energy is not None
        forces = out["forces"]
        if forces is None:
            forces = torch.zeros_like(positions)
        return energy.reshape(()), forces.detach()


def load_mace(path: str, dtype: str) -> torch.nn.Module:
    model = torch.load(path, map_location="cpu", weights_only=False)
    model = model.double() if dtype == "float64" else model.float()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def self_check(scripted: torch.jit.ScriptModule, model: torch.nn.Module, dtype: torch.dtype) -> None:
    """Methane: compare the wrapper with the original module."""
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [0.63, 0.63, 0.63], [-0.63, -0.63, 0.63], [-0.63, 0.63, -0.63], [0.63, -0.63, -0.63]],
        dtype=dtype,
    )
    z = [6, 1, 1, 1, 1]
    table = model.atomic_numbers.tolist()
    node_index = torch.tensor([table.index(a) for a in z], dtype=torch.int64)
    snd, rcv = [], []
    for i in range(5):
        for j in range(5):
            if i != j and float((pos[j] - pos[i]).norm()) < float(model.r_max):
                snd.append(i)
                rcv.append(j)
    edge_index = torch.tensor([snd, rcv], dtype=torch.int64)
    shifts = torch.zeros(len(snd), 3, dtype=dtype)
    cell = torch.zeros(3, 3, dtype=dtype)
    e1, f1 = scripted(pos.clone(), node_index, edge_index, shifts, cell, True)
    e0, _ = scripted(pos.clone(), node_index, edge_index, shifts, cell, False)
    data = {
        "positions": pos.clone(),
        "node_attrs": torch.nn.functional.one_hot(node_index, len(table)).to(dtype),
        "edge_index": edge_index,
        "shifts": shifts,
        "unit_shifts": shifts.clone(),
        "cell": cell,
        "batch": torch.zeros(5, dtype=torch.int64),
        "ptr": torch.tensor([0, 5]),
    }
    ref = model(data, compute_force=True)
    assert torch.allclose(e1, ref["energy"].reshape(())), (e1, ref["energy"])
    assert torch.allclose(e0, e1)
    assert torch.allclose(f1, ref["forces"]), (f1, ref["forces"])
    print(f"self-check ok: methane E = {float(e1.detach()):.8f} eV")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="mace-torch model file (.model)")
    ap.add_argument("out", help="output TorchScript file (.pt)")
    ap.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    args = ap.parse_args()

    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    torch.set_default_dtype(dtype)
    model = load_mace(args.model, args.dtype)
    compiled = jit.compile(model)
    wrapper = MolOptMace(compiled, 64 if args.dtype == "float64" else 32)
    scripted = torch.jit.script(wrapper)
    self_check(scripted, model, dtype)
    scripted.save(args.out)
    print(
        f"wrote {args.out}: r_max = {scripted.r_max()} A, elements = {scripted.atomic_numbers().tolist()}, "
        f"{args.dtype}"
    )


if __name__ == "__main__":
    main()
