"""Decode attention for requests that begin with the same cache blocks: read once or per request.

One layer, one row per request. ``--common`` tokens of every request are in the same cache blocks,
as the prefix cache leaves them, and ``--own`` more are its own. Both ways run on the same step in
turn. The thresholds below which the backend does not form a group are switched off here; the
column ``used`` tells whether it would form one. Every launch starts with an L2 that holds
something else, because a model reads the other layers in between.

    uv run python benchmarks/ops/cuda_shared_prefix.py
    uv run python benchmarks/ops/cuda_shared_prefix.py --codec fp8 --heads 28,4,128
"""

from __future__ import annotations

import argparse
import itertools
import statistics
import sys
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from _machine import machine, write

from ayaka.core.types import ForwardMode, KVLayoutKind
from ayaka.ops.backends.cuda import _shared_prefix, attention
from ayaka.ops.kvcache import FP8_E4M3_CODEC, RAW_CODEC, KVBuffers

if TYPE_CHECKING:
    from collections.abc import Callable

BLOCK = 16


def _times(launches: list[Callable[[], None]], rounds: int) -> list[list[float]]:
    """Microseconds of GPU time of each launch, in turn."""
    other = torch.empty(128 * 2**20, dtype=torch.uint8, device="cuda")
    times: list[list[float]] = [[] for _ in launches]
    for turn in range(rounds + 1):
        for index, launch in enumerate(launches):
            other.fill_(1)
            torch.cuda.synchronize()
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            launch()
            stop.record()
            stop.synchronize()
            if turn:  # the first round allocates
                times[index].append(start.elapsed_time(stop) * 1000)
    return times


def _case(requests: int, common: int, own: int, args: Any) -> dict[str, Any]:
    heads, kv_heads, dim = args.heads
    shared, rest = common // BLOCK, -(-own // BLOCK)
    blocks = shared + requests * rest + 1
    fp8 = args.codec == "fp8"
    stored = torch.float8_e4m3fn if fp8 else torch.bfloat16
    shape = (blocks, BLOCK, kv_heads, dim)
    keys, values = (torch.randn(shape, device="cuda").to(stored) for _ in range(2))
    buffers = KVBuffers(keys, values, KVLayoutKind.NHD, FP8_E4M3_CODEC if fp8 else RAW_CODEC)
    beginning = torch.arange(1, shared + 1, dtype=torch.int32).expand(requests, shared)
    table = torch.arange(shared + 1, blocks, dtype=torch.int32).view(requests, rest)
    table = torch.cat([beginning, table], dim=1)
    lengths = torch.full((requests,), common + own, dtype=torch.int32)
    ones = torch.ones_like(lengths)
    q = torch.randn(requests, heads, dim, dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(q)
    used = _shared_prefix.shared_places(table.numpy(), lengths.numpy(), BLOCK) is not None
    limits = _shared_prefix._MIN_SAVED, _shared_prefix._MIN_RATIO, _shared_prefix.MIN_REQUESTS
    launches: list[Callable[[], None]] = []
    _shared_prefix._MIN_SAVED = _shared_prefix._MIN_RATIO = 0  # type: ignore[misc]
    _shared_prefix.MIN_REQUESTS = attention.MIN_REQUESTS = 2  # type: ignore[misc]
    for share in (False, True):
        meta = attention.plan(
            ForwardMode.DECODE,
            ones.cuda(),
            lengths.cuda(),
            table.cuda(),
            BLOCK,
            host_inputs=(ones, lengths, table),
            share_prefixes=share,
        )
        launches.append(partial(attention.attend, q, buffers, meta, out, scale=dim**-0.5))
    _shared_prefix._MIN_SAVED, _shared_prefix._MIN_RATIO, least = limits  # type: ignore[misc]
    _shared_prefix.MIN_REQUESTS = attention.MIN_REQUESTS = least  # type: ignore[misc]
    separate, together = _times(launches, args.rounds)
    return {
        "requests": requests,
        "common": common,
        "own": own,
        "used": used,
        "separate_us": separate,
        "together_us": together,
    }


def _shown(times: list[float]) -> str:
    low, middle, high = statistics.quantiles(times, n=4)
    return f"{middle:.0f} [{low:.0f}-{high:.0f}]"


def main() -> None:
    def numbers(text: str) -> tuple[int, ...]:
        return tuple(int(part) for part in text.split(","))

    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("--heads", type=numbers, default=(32, 8, 128), help="query, kv, width")
    parser.add_argument("--codec", choices=("raw", "fp8"), default="raw")
    parser.add_argument("--requests", type=numbers, default=(4, 8, 16))
    parser.add_argument("--common", type=numbers, default=(1024, 4096, 16384, 65536))
    parser.add_argument("--own", type=numbers, default=(1, 1024))
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not attention.shares_prefixes():
        raise SystemExit("the native library cannot read common tokens once")

    print("| Requests | Common | Own | Each on its own, us | Together, us | | Used |")
    print("|---:|---:|---:|---:|---:|---:|---|")
    results: list[dict[str, Any]] = []
    for common, own, requests in itertools.product(args.common, args.own, args.requests):
        result = _case(requests, common, own, args)
        results.append(result)
        separate, together = result["separate_us"], result["together_us"]
        gain = statistics.median(separate) / statistics.median(together)
        print(
            f"| {requests} | {common} | {own} | {_shown(separate)} | {_shown(together)} "
            f"| {gain:.2f}x | {'yes' if result['used'] else 'no'} |",
            flush=True,
        )
    if args.json:
        write({"machine": machine(), "results": results}, str(args.json))


if __name__ == "__main__":
    main()
