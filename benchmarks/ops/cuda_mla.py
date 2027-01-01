"""Latent attention (MLA) of one layer: the backends against each other.

``attend_mla`` of each backend over the same paged latent cache, in the shapes of a released model:
512 latent channels, 64 rotated ones, ``--heads`` query heads (16 in DeepSeek-V2-Lite, 128 in
DeepSeek-V2 and V3). With ``--rows 0`` every request decodes one row; otherwise a request has that
many rows at its end, as a prefill chunk has them. A backend plans its own step metadata, outside of
the timing. The PyTorch code waits for the GPU during a prefill, so a time is wall time per call,
over ``--calls`` calls and the wait for the last one. ``difference`` is the largest difference from
the first backend's output, relative to its largest value.

    uv run python benchmarks/ops/cuda_mla.py --backends cuda,torch,flashinfer
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from _machine import machine, write

from ayaka.core.types import ForwardMode
from ayaka.ops.backend import OpsBackend, load_backend
from ayaka.ops.kvcache import FP8_E4M3_CODEC, RAW_CODEC, LatentKVBuffers
from ayaka.utils.dtypes import DType

if TYPE_CHECKING:
    from collections.abc import Callable

BLOCK, LATENT, ROTARY = 16, 512, 64
COLD_BYTES = 256 * 2**20


def _wall(launches: list[Callable[[], object]], calls: int) -> float:
    torch.cuda.synchronize()
    start = time.perf_counter()
    for turn in range(calls):
        launches[turn % len(launches)]()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e6 / calls


def _case(
    backends: dict[str, OpsBackend], heads: int, requests: int, rows: int, tokens: int, args: Any
) -> dict[str, Any]:
    fp8 = args.codec == "fp8"
    blocks = tokens // BLOCK
    stored = torch.float8_e4m3fn if fp8 else torch.bfloat16
    size = requests * tokens * (LATENT + ROTARY) * (1 if fp8 else 2)
    # A model reads the cache of every layer once per step: not from L2.
    caches = [
        LatentKVBuffers(
            *(
                torch.randn(requests * blocks + 1, BLOCK, width, device="cuda").to(stored)
                for width in (LATENT, ROTARY)
            ),
            codec=FP8_E4M3_CODEC if fp8 else RAW_CODEC,
        )
        for _ in range(min(16, COLD_BYTES // size + 1))
    ]
    table = torch.arange(1, requests * blocks + 1, dtype=torch.int32).view(requests, blocks)
    lengths = torch.full((requests,), tokens, dtype=torch.int32)
    counts = torch.full((requests,), max(rows, 1), dtype=torch.int32)
    total = requests * max(rows, 1)
    queries = [
        torch.randn(total, heads, width, dtype=torch.bfloat16, device="cuda")
        for width in (LATENT, ROTARY)
    ]
    launches: dict[str, list[Callable[[], object]]] = {}
    outputs: dict[str, torch.Tensor] = {}
    for name, ops in backends.items():
        meta = ops.attention.plan(
            ForwardMode.PREFILL if rows else ForwardMode.DECODE,
            counts.cuda(),
            lengths.cuda(),
            table.cuda(),
            BLOCK,
        )
        outputs[name] = torch.empty_like(queries[0])
        launches[name] = [
            partial(
                ops.mla.attend_mla, *queries, cache, meta, outputs[name], scale=(128 + 64) ** -0.5
            )
            for cache in caches
        ]
        launches[name][0]()
    first = next(iter(outputs.values())).float().clone()
    difference = {
        name: float((out.float() - first).abs().max() / first.abs().max())
        for name, out in outputs.items()
    }
    times: dict[str, list[float]] = {name: [] for name in backends}
    for turn in range(args.rounds + 1):
        for name in random.sample(list(backends), len(backends)):
            took = _wall(launches[name], args.calls)
            if turn:  # the first round warms up
                times[name].append(took)
    return {"us": times, "difference": difference}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backends", default="cuda,torch")
    parser.add_argument("--heads", default="16,128")
    parser.add_argument("--requests", default="1,8")
    parser.add_argument("--rows", default="0,512", help="rows per request; 0 is a decode step")
    parser.add_argument("--tokens", default="1024,8192,65536")
    parser.add_argument("--codec", choices=("raw", "fp8"), default="raw")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--calls", type=int, default=4)
    parser.add_argument("--out", help="write the numbers of every round to this JSON file")
    args = parser.parse_args()

    names = args.backends.split(",")
    backends = {
        name: load_backend(
            [name] if name == "torch" else [name, "torch"],
            device="cuda",
            dtype=DType.BF16,
            head_dim=128,
        )
        for name in names
    }
    results: list[dict[str, Any]] = []
    print(
        "| Heads | Requests | Rows | Tokens | " + " | ".join(f"{n}, us | difference" for n in names)
    )
    print("|---:|---:|---:|---:|" + "---:|---:|" * len(names))
    for heads in map(int, args.heads.split(",")):
        for rows in map(int, args.rows.split(",")):
            for requests in map(int, args.requests.split(",")):
                for tokens in map(int, args.tokens.split(",")):
                    if requests * tokens > 2**18 or rows * requests * heads * tokens > 2**31:
                        continue
                    row = _case(backends, heads, requests, rows, tokens, args)
                    cells: list[str] = []
                    for name in names:
                        low, middle, high = statistics.quantiles(row["us"][name], n=4)
                        cells.append(
                            f"{middle:.0f} [{low:.0f}-{high:.0f}] | {row['difference'][name]:.1e}"
                        )
                    print(
                        f"| {heads} | {requests} | {rows or 1} | {tokens} | "
                        + " | ".join(cells)
                        + " |",
                        flush=True,
                    )
                    results.append(
                        {"heads": heads, "requests": requests, "rows": rows or 1, "tokens": tokens}
                        | row
                    )
                    torch.cuda.empty_cache()
    if args.out:
        write({"machine": machine(), "codec": args.codec, "rows": results}, args.out)


if __name__ == "__main__":
    main()
