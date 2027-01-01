"""The read-command kernel of FlashCore: one library against another.

One launch turns the selected blocks of a layer into read commands and lists the candidates for the
second selection. The libraries take turns, a burst of launches each, as in
``benchmarks/ops/cuda_kernels.py``.

    uv run python benchmarks/kvcache/flashcore_read_commands.py \\
        --library before=<old .so> --library after=<new .so>
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ops"))

import torch
from _machine import machine, write
from cuda_kernels import _Blocker, _burst, _Library

from ayaka.ops.backends.cuda import kernels

CANDIDATES = 512


def _launch(batch: int, blocks: int, selected: int, resident: float) -> Any:
    table = -(torch.arange(blocks, device="cuda", dtype=torch.int32) + 1).repeat(batch, 1)
    in_vram = torch.rand((batch, blocks), device="cuda") < resident
    hbm = torch.where(in_vram, table, torch.zeros_like(table))
    picks = torch.stack(
        [torch.randperm(blocks, device="cuda")[:selected].sort().values for _ in range(batch)]
    ).int()
    counts = torch.full((batch,), selected, dtype=torch.int32, device="cuda")
    offsets = torch.randperm(blocks + 1, device="cuda") * 16384
    command = torch.zeros(8192, dtype=torch.uint8).pin_memory()  # the daemon reads it on the host
    address = command.data_ptr() + -command.data_ptr() % 64
    out = [torch.empty((batch, CANDIDATES), dtype=torch.int32, device="cuda") for _ in range(3)]
    ring = torch.empty((batch, CANDIDATES), dtype=torch.uint8, device="cuda")
    found = torch.empty((batch,), dtype=torch.int32, device="cuda")

    def launch(_x: object, _out: object) -> None:
        _ = command  # keeps the host memory
        kernels.flashcore_emit_read_cmd(
            picks,
            counts,
            table,
            hbm,
            offsets,
            address,
            *out,
            ring,
            found,
            is_resident=residents,
            bank_slot_base=0,
            bank_slot_cap=512,
            superpage_bytes=16384,
        )

    residents = in_vram.to(torch.uint8)
    return launch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", action="append", required=True, help="label=path, repeatable")
    parser.add_argument("--tokens", default="32768,131072,262144,1048576,4194304")
    parser.add_argument("--selected", default="64,256")
    parser.add_argument("--resident", default="0.0005,0.5", help="share of the blocks in VRAM")
    parser.add_argument("--batches", default="1,4")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--burst", type=int, default=8)
    parser.add_argument("--out", help="write the numbers of every round to this JSON file")
    args = parser.parse_args()

    libraries = [_Library(*item.split("=", 1)) for item in args.library]
    blocker = _Blocker()
    empty = torch.empty(0)
    for lib in libraries:  # the first launch loads the library, too slow for a burst
        lib.use()
        _launch(1, 64, 8, 0.5)(empty, empty)
    rows: list[dict[str, object]] = []
    print(
        "| Batch | Tokens | Selected | In VRAM | "
        + " | ".join(lib.label for lib in libraries)
        + " |"
    )
    print("|---:|---:|---:|---:|" + "---:|" * len(libraries))
    for batch in map(int, args.batches.split(",")):
        for tokens in map(int, args.tokens.split(",")):
            for selected in map(int, args.selected.split(",")):
                for resident in map(float, args.resident.split(",")):
                    launch = _launch(batch, tokens // 16, selected, resident)
                    times: dict[str, list[float]] = {lib.label: [] for lib in libraries}
                    for turn in range(args.rounds + 1):
                        for lib in random.sample(libraries, len(libraries)):
                            lib.use()
                            took = _burst([launch], empty, empty, args.burst, blocker)
                            if turn:  # the first round warms up
                                times[lib.label].append(took)
                    cells: list[str] = []
                    for lib in libraries:
                        low, middle, high = statistics.quantiles(times[lib.label], n=4)
                        cells.append(f"{middle:.1f} [{low:.1f}-{high:.1f}]")
                    print(
                        f"| {batch} | {tokens} | {selected} | {resident} | "
                        + " | ".join(cells)
                        + " |"
                    )
                    rows.append(
                        {"batch": batch, "tokens": tokens, "selected": selected}
                        | {"resident": resident, "us": times}
                    )
    if args.out:
        write({"machine": machine(), "rows": rows}, args.out)


if __name__ == "__main__":
    main()
