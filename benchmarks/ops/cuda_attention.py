"""Native attention: one library against another on paged keys and values.

One query per request over ``--lengths`` cached tokens, or with ``--rows`` the last rows of every
request, as a prefill chunk or a verification has them. ``--sdpa`` adds what a long prefill uses:
gather the keys and values, then PyTorch's own attention. The libraries take turns, a burst of
launches each, behind a long product that lets the launches queue up, as in ``cuda_kernels.py``. The
launches of a burst go around copies of the cache, up to 512 MB together: a model reads the cache of
every layer once per step, so the keys and values come from memory and not from L2.

    uv run python benchmarks/ops/cuda_attention.py \\
        --library before=<old .so> --library after=<new .so>
    uv run python benchmarks/ops/cuda_attention.py --rows 5,64,512 --batches 1 --sdpa \\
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from _machine import machine, write
from cuda_kernels import _Blocker, _burst, _Library

from ayaka.core.types import KVLayoutKind
from ayaka.ops.backends.cuda import kernels
from ayaka.ops.backends.cuda._prefill import prefill_sdpa

BLOCK = 16
COLD_BYTES = 512 * 2**20
#: Query heads, key/value heads and head width.
MODELS = {
    "qwen3-8b": (32, 8, 128),
    "qwen3-0.6b": (16, 8, 128),
    "qwen2.5-7b": (28, 4, 128),
    "llama-7b": (32, 32, 128),
    "tinyllama": (32, 4, 64),
}


def _splits(batch: int) -> int:
    """What Ayaka used with libraries that do not choose the number of blocks themselves."""
    return 4 if batch <= 8 else 1


class _Sdpa:
    """Takes the place of a library in the turns, but does not use one."""

    label = "sdpa"
    #: Each call queues a dozen kernels, and the queue has to be full before the first one runs.
    burst = 4

    def use(self) -> None:
        pass


def _case(
    model: str, batch: int, length: int, rows: int, libraries: list[Any], blocker: Any, args: Any
) -> Any:
    heads, kv_heads, dim = MODELS[model]
    per_request = -(-length // BLOCK)
    blocks = batch * per_request + 1
    fp8 = args.codec == "fp8"
    size = blocks * BLOCK * kv_heads * dim * 2 * (1 if fp8 else 2)
    copies = min(args.burst, max(1, -(-COLD_BYTES // size)))
    shape = (blocks, BLOCK, kv_heads, dim)

    def cache() -> torch.Tensor:
        values = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        return values.float().to(torch.float8_e4m3fn) if fp8 else values

    caches = [(cache(), cache()) for _ in range(copies)]
    order = 1 + torch.randperm(blocks - 1, device="cuda").to(torch.int32)
    table = order.view(batch, per_request).contiguous()
    lengths = torch.full((batch,), length, dtype=torch.int32, device="cuda")
    splits = 1 if rows else args.splits or _splits(batch)
    partial: dict[str, Any] = {}
    request_of_row = torch.arange(batch, device="cuda").repeat_interleave(max(rows, 1)).int()
    positions = torch.arange(length - max(rows, 1), length, device="cuda").repeat(batch).int()
    if splits > 1:
        room = (batch, heads, splits)
        partial = {
            "partial_o": torch.empty((*room, dim), device="cuda"),
            "partial_m": torch.empty(room, device="cuda"),
            "partial_l": torch.empty(room, device="cuda"),
        }

    def launch(pair: tuple[torch.Tensor, torch.Tensor]) -> Any:
        def run(q: torch.Tensor, out: torch.Tensor) -> None:
            if turn_of.label == "sdpa":
                counts, lens = (rows,) * batch, (length,) * batch
                prefill_sdpa(q, *pair, table, counts, lens, out, scale=dim**-0.5)
                return
            if rows:
                kernels.paged_ragged_attention(
                    q,
                    *pair,
                    table,
                    lengths,
                    request_of_row,
                    positions,
                    out,
                    block_size=BLOCK,
                    layout=KVLayoutKind.NHD,
                    is_fp8=fp8,
                    scale=dim**-0.5,
                )
                return
            inputs = (q, *pair, table, lengths, out)
            options: dict[str, Any] = {
                "block_size": BLOCK,
                "layout": KVLayoutKind.NHD,
                "is_fp8": fp8,
                "scale": dim**-0.5,
            }
            if args.splits or not kernels.paged_decode_segments(*inputs, **options):
                kernels.paged_decode_splitkv(*inputs, **options, num_splits=splits, **partial)

        return run

    launches = [launch(pair) for pair in caches]
    q = torch.randn(batch * max(rows, 1), heads, dim, dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(q)
    results: dict[str, torch.Tensor] = {}
    turn_of = libraries[0]
    # Long steps repeat less often: 100 million pairs of a query and a key take a while.
    burst = max(2, min(args.burst, int(1e8 / (max(rows, 1) * batch * length))))
    times: dict[str, list[float]] = {library.label: [] for library in libraries}
    shuffle = random.Random(0)  # noqa: S311 - an order, not a secret
    for turn in range(-args.warmup, args.rounds):
        # At its power limit a GPU is slower after a heavy burst, so the order changes.
        for library in shuffle.sample(libraries, len(libraries)):
            turn_of = library
            library.use()
            if turn == -args.warmup:
                launches[0](q, out)
                results[library.label] = out.float().clone()
            took = _burst(launches, q, out, min(burst, getattr(library, "burst", burst)), blocker)
            if turn >= 0:
                times[library.label].append(took)
    row: dict[str, Any] = {"model": model, "batch": batch, "length": length, "rows": rows}
    row["splits"] = splits
    row["variants"] = {}
    first = results[libraries[0].label]
    for label, values in times.items():
        low, median, high = statistics.quantiles(values, n=4)
        row["variants"][label] = {
            "us": round(median, 2),
            "q1": round(low, 2),
            "q3": round(high, 2),
            "difference": float((results[label] - first).abs().max() / first.abs().max()),
        }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Decode attention, library against library.")
    parser.add_argument("--library", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--batches", default="1,8,32")
    parser.add_argument("--lengths", default="128,1024,4096,16384")
    parser.add_argument("--rows", default="0", help="rows per request; 0 is a decode step")
    parser.add_argument("--sdpa", action="store_true", help="with --rows and raw keys")
    parser.add_argument("--codec", choices=("raw", "fp8"), default="raw")
    parser.add_argument("--splits", type=int, default=0, help="default: what Ayaka uses")
    parser.add_argument(
        "--max-tokens", type=int, default=65536, help="skip a larger batch x length"
    )
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--burst", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--out")
    args = parser.parse_args()
    libraries: list[Any] = [_Library(*entry.split("=", 1)) for entry in args.library]
    counts = [int(part) for part in args.rows.split(",")]
    if args.sdpa:
        if 0 in counts or args.codec != "raw":
            parser.error("--sdpa needs --rows and raw keys")
        libraries.append(_Sdpa())
    torch.manual_seed(0)
    blocker, results = _Blocker(), []
    with torch.inference_mode():
        for model in args.models.split(","):
            for batch in (int(part) for part in args.batches.split(",")):
                for length in (int(part) for part in args.lengths.split(",")):
                    if batch * length > args.max_tokens:
                        continue
                    for rows in counts:
                        if rows > length:
                            continue
                        row = _case(model, batch, length, rows, libraries, blocker, args)
                        results.append(row)
                        base, parts = None, [f"{model:11} B={batch:<3} len={length:<6}"]
                        if rows:
                            parts[0] += f" rows={rows:<5}"
                        for label, v in row["variants"].items():
                            base = base or v["us"]
                            spread = f"[{v['q1']:.2f}-{v['q3']:.2f}]"
                            speed = f"{base / v['us']:5.2f}x"
                            parts.append(f"{label} {v['us']:8.2f} us {spread} {speed}")
                        print(" | ".join(parts), file=sys.stderr, flush=True)
                        torch.cuda.empty_cache()
    write(
        {
            "benchmark": "ops/cuda_attention",
            "machine": machine(),
            "libraries": args.library,
            "codec": args.codec,
            "results": results,
        },
        args.out,
    )


if __name__ == "__main__":
    main()
