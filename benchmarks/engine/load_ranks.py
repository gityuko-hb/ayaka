"""How many bytes the ranks of a topology read, and how many of them more than one rank reads.

Writes a small pack and a small checkpoint of two MoE layers with four experts each, and loads them
as every rank of a topology would. No model, GPU or download is needed, and nothing is timed: the
result is the arithmetic of who reads what, for the paths that exist::

    slabs       every rank reads its experts out of the pack by itself
    alone       every rank reads its tensors out of the checkpoint by itself
    shared      the ranks read the checkpoint together, as the collective loader does

    uv run python -m benchmarks.engine.load_ranks --output benchmarks/results/ranks.json

``unique`` counts bytes that some rank needs, ``read`` the bytes that all ranks read for their
payload, ``to verify`` the ones read only for a checksum and ``delivered`` what the ranks hold.
"""

from __future__ import annotations

import argparse
import json
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import torch
from benchmarks._machine import machine, write

from ayaka.distributed.groups import EmulatedFabric, ParallelTopology
from ayaka.memory.expert_format import ExpertWeightFormat, compute_expert_slab_layout
from ayaka.model_loader.collective import (
    ParallelLoadContext,
    collective_load_aypk_expert_slabs,
    collective_load_safetensors,
    infer_shard_spec,
)
from ayaka.utils.dtypes import DType
from ayaka.weights.aypk import AYPK_LAYOUT_EXPERT_SLAB, EXPERT_SLAB_SUFFIX, write_aypk

if TYPE_CHECKING:
    from collections.abc import Callable

_LAYERS: Final = 2
_EXPERTS: Final = 4
_WIDTH: Final = 128
_TOPOLOGIES: Final = (
    ParallelTopology(tp_size=2, pp_size=2, ep_size=2),
    ParallelTopology(tp_size=2, pp_size=2, dp_size=2, ep_size=2),
    ParallelTopology(tp_size=2, dp_size=4, ep_size=4),
)


def _write_pack(path: Path) -> dict[str, torch.Tensor]:
    layout = compute_expert_slab_layout(_WIDTH, _WIDTH, ExpertWeightFormat.FP32, DType.FP32)
    shape = (_EXPERTS, layout.slab_bytes)
    slabs = {
        f"layers.{layer}.mlp{EXPERT_SLAB_SUFFIX}": torch.randint(0, 256, shape, dtype=torch.uint8)
        for layer in range(_LAYERS)
    }
    write_aypk(
        path,
        [
            (name, DType.UINT8, shape, AYPK_LAYOUT_EXPERT_SLAB, memoryview(slab.numpy()).cast("B"))
            for name, slab in slabs.items()
        ],
        source_sha256=bytes(32),
        fsync=False,
    )
    return slabs


def _write_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(_LAYERS):
        prefix = f"layers.{layer}"
        tensors[f"{prefix}.input_layernorm.weight"] = torch.randn(_WIDTH)
        tensors[f"{prefix}.mlp.gate.weight"] = torch.randn(_EXPERTS, _WIDTH)
        tensors[f"{prefix}.mlp.experts.down_proj"] = torch.randn(_EXPERTS, _WIDTH, _WIDTH)
    header: dict[str, Any] = {}
    at = 0
    for name, tensor in tensors.items():
        end = at + tensor.nbytes
        header[name] = {"dtype": "F32", "shape": list(tensor.shape), "data_offsets": [at, end]}
        at = end
    text = json.dumps(header).encode()
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(text)) + text)
        for tensor in tensors.values():
            handle.write(tensor.numpy().tobytes())
    return tensors


def _row(path: str, topology: ParallelTopology, unique: int, ranks: list[Any]) -> dict[str, Any]:
    per_rank = [
        {
            "rank": rank,
            "read": stats.bytes_read,
            "to_verify": getattr(stats, "bytes_read_to_verify", None),
            "delivered": sum(tensor.nbytes for tensor in loaded.values()),
        }
        for rank, (loaded, stats) in enumerate(ranks)
    ]
    read = [row["read"] for row in per_rank]
    checked = [row["to_verify"] for row in per_rank if row["to_verify"] is not None]
    return {
        "path": path,
        "topology": {axis: getattr(topology, f"{axis}_size") for axis in ("pp", "tp", "dp", "ep")},
        "unique": unique,
        "read": sum(read),
        "read_per_unique": sum(read) / unique,
        "to_verify": sum(checked) if checked else None,
        "delivered": sum(row["delivered"] for row in per_rank),
        "busiest_rank_over_mean": max(read) * len(read) / sum(read),
        "ranks": per_rank,
    }


def _slabs(pack: Path, slabs: dict[str, torch.Tensor], topology: ParallelTopology) -> Any:
    ranks = [
        collective_load_aypk_expert_slabs(
            pack,
            ParallelLoadContext(topology, topology.coords_of(rank), num_layers=_LAYERS),
            direct_io="off",
        )
        for rank in range(topology.world_size)
    ]
    for rank, (loaded, _) in enumerate(ranks):
        first = topology.coords_of(rank).ep_rank * (_EXPERTS // topology.ep_size)
        for name, slab in loaded.items():
            if not torch.equal(slab, slabs[name][first : first + slab.shape[0]]):
                raise RuntimeError(f"rank {rank} holds other bytes of {name} than the pack")
    return _row("slabs", topology, sum(slab.nbytes for slab in slabs.values()), ranks)


def _checkpoint(
    path: str, directory: Path, tensors: dict[str, torch.Tensor], topology: ParallelTopology
) -> Any:
    """Load with the groups of ``topology``, or with none when ``path`` is ``alone``."""
    size = topology.world_size
    coords = [topology.coords_of(rank) for rank in range(size)]
    tp_fabrics = {(c.pp_rank, c.dp_rank): EmulatedFabric(topology.tp_size) for c in coords}
    dp_fabrics = {(c.pp_rank, c.tp_rank): EmulatedFabric(topology.dp_size) for c in coords}
    shared = path == "shared"
    specs = {name: infer_shard_spec(name, num_experts=_EXPERTS) for name in tensors}

    def load(rank: int) -> Any:
        own = coords[rank]
        groups = (
            {
                "tp_group": tp_fabrics[own.pp_rank, own.dp_rank].group(own.tp_rank),
                "dp_group": dp_fabrics[own.pp_rank, own.tp_rank].group(own.dp_rank),
            }
            if shared
            else {}
        )
        context = ParallelLoadContext(topology, own, num_layers=_LAYERS, **groups)
        return collective_load_safetensors(directory, specs, context, direct_io="off")

    with ThreadPoolExecutor(size) as pool:
        ranks = list(pool.map(load, range(size)))
    return _row(path, topology, sum(tensor.nbytes for tensor in tensors.values()), ranks)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--output", help="also write the JSON here")
    args = parser.parse_args(argv)
    torch.manual_seed(0)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as folder:
        directory = Path(folder)
        slabs = _write_pack(directory / "experts.ayaka")
        tensors = _write_checkpoint(directory / "model.safetensors")
        for topology in _TOPOLOGIES:
            rows.append(_slabs(directory / "experts.ayaka", slabs, topology))
            rows += [_checkpoint(p, directory, tensors, topology) for p in ("alone", "shared")]
    write({"machine": machine(), "rows": rows}, args.output)
    columns: tuple[tuple[str, Callable[[dict[str, Any]], object]], ...] = (
        ("path", lambda row: row["path"]),
        ("PP x TP x DP, EP", lambda row: "{pp} x {tp} x {dp}, {ep}".format(**row["topology"])),
        ("unique", lambda row: row["unique"]),
        ("read", lambda row: row["read"]),
        ("read/unique", lambda row: f"{row['read_per_unique']:.2f}"),
        ("to verify", lambda row: "-" if row["to_verify"] is None else row["to_verify"]),
        ("delivered", lambda row: row["delivered"]),
    )
    print("  ".join(f"{name:>17}" for name, _ in columns))
    for row in rows:
        print("  ".join(f"{value(row)!s:>17}" for _, value in columns))


if __name__ == "__main__":
    main()
