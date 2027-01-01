"""Gated DeltaNet prefill: one library against another, and FlashInfer where it is installed.

Times the causal convolution and the delta rule of one layer over the rows of a prefill step, as
``GatedDeltaNetAttention`` calls them on the torch backend. A library without the prefill kernels
runs the PyTorch code. That code waits for the GPU several times a call, so a time here is wall
time per call, over ``--calls`` calls and the wait for the last one, and includes Python. The
variants take turns for ``--rounds`` rounds. ``difference`` is the largest difference of the output
and of the last state from the first variant's, relative to its largest value.

    uv run python benchmarks/ops/cuda_gdn.py \\
        --library before=<old .so> --library after=<new .so>
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import statistics
import sys
import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from _machine import machine, write
from cuda_kernels import _Library

from ayaka.ops.backends.torch import linear_attention as torch_ops

if TYPE_CHECKING:
    from collections.abc import Callable

KEY_HEADS, VALUE_HEADS, DIM, TAPS = 16, 32, 128, 4  # Qwen3-Next and Qwen3.5


class _Step:
    """Random inputs of one layer for ``requests`` requests of ``rows`` rows each."""

    def __init__(self, rows: int, requests: int) -> None:
        total = rows * requests
        channels = (2 * KEY_HEADS + VALUE_HEADS) * DIM
        dtype = torch.bfloat16
        self.mixed = torch.randn(total, channels, dtype=dtype, device="cuda")
        self.weight = torch.randn(channels, TAPS, dtype=dtype, device="cuda") * 0.5
        self.conv_state = torch.randn(requests + 1, channels, TAPS, dtype=dtype, device="cuda")
        self.g = -torch.rand(total, VALUE_HEADS, device="cuda") * 0.05
        self.beta = torch.rand(total, VALUE_HEADS, device="cuda")
        self.start = torch.randn(requests + 1, VALUE_HEADS, DIM, DIM, device="cuda") * 0.1
        self.slots = torch.arange(1, requests + 1, dtype=torch.int32, device="cuda")
        self.offsets = torch.arange(requests + 1, dtype=torch.int32, device="cuda") * rows
        self.total = total

    def conv(self, ops: Any) -> torch.Tensor:
        out = torch.empty_like(self.mixed)
        ops.causal_conv1d(
            self.mixed,
            self.weight,
            self.conv_state,
            self.slots,
            self.offsets,
            is_prefill=True,
            out=out,
        )
        return out

    def rule(self, ops: Any, state: torch.Tensor) -> torch.Tensor:
        keys = KEY_HEADS * DIM
        q, k, v = (
            part.reshape(self.total, -1, DIM).contiguous()
            for part in self.mixed.split([keys, keys, VALUE_HEADS * DIM], dim=1)
        )
        out = torch.empty_like(v)
        ops.gated_delta_rule(
            q,
            k,
            v,
            self.g,
            self.beta,
            state,
            self.slots,
            self.offsets,
            is_prefill=True,
            scale=None,
            use_qk_l2norm=True,
            out=out,
        )
        return out


def _wall(call: Callable[[], object], calls: int) -> float:
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(calls):
        call()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e6 / calls


def _apart(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).abs().max() / b.double().abs().max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--rows", default="64,512,2048,8192")
    parser.add_argument("--requests", default="1,4")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--calls", type=int, default=3)
    parser.add_argument("--out", help="write the numbers of every round to this JSON file")
    args = parser.parse_args()

    variants: list[tuple[str, _Library | None, Any]] = [
        (lib.label, lib, torch_ops)
        for lib in (_Library(*item.split("=", 1)) for item in args.library)
    ]
    if importlib.util.find_spec("flashinfer"):
        from ayaka.ops.backends.flashinfer import linear_attention as flashinfer_ops

        variants.append(("flashinfer", variants[0][1], flashinfer_ops))
    labels = [label for label, _, _ in variants]
    results: list[dict[str, object]] = []
    print(
        "| Kernel | Requests | Rows each | " + " | ".join(f"{x}, us | difference" for x in labels)
    )
    print("|---|---:|---:|" + "---:|---:|" * len(labels))
    for part in ("convolution", "delta rule"):
        for requests in map(int, args.requests.split(",")):
            for rows in map(int, args.rows.split(",")):
                step = _Step(rows, requests)
                times: dict[str, list[float]] = {label: [] for label in labels}
                outputs: dict[str, tuple[torch.Tensor, ...]] = {}
                state = torch.empty_like(step.start)
                for turn in range(args.rounds + 1):
                    for label, lib, ops in random.sample(variants, len(variants)):
                        if lib is not None:
                            lib.use()
                        if turn:  # the first round warms up and keeps the results
                            call = (
                                partial(step.conv, ops)
                                if part == "convolution"
                                else partial(step.rule, ops, state)
                            )
                            times[label].append(_wall(call, args.calls))
                        elif part == "convolution":
                            before = step.conv_state.clone()
                            outputs[label] = (step.conv(ops), step.conv_state.clone())
                            step.conv_state.copy_(before)
                        else:
                            state.copy_(step.start)
                            outputs[label] = (step.rule(ops, state), state.clone())
                cells: list[str] = []
                for label in labels:
                    low, middle, high = statistics.quantiles(times[label], n=4)
                    apart = max(
                        _apart(a, b)
                        for a, b in zip(outputs[label], outputs[labels[0]], strict=True)
                    )
                    cells.append(f"{middle:.0f} [{low:.0f}-{high:.0f}] | {apart:.1e}")
                print(f"| {part} | {requests} | {rows} | " + " | ".join(cells) + " |", flush=True)
                results.append({"kernel": part, "requests": requests, "rows": rows, "us": times})
    if args.out:
        write({"machine": machine(), "rows": results}, args.out)


if __name__ == "__main__":
    main()
