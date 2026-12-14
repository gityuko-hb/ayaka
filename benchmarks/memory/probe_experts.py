"""Measure one CPU expert, sustained uploads and the cost of a routing barrier.

Run from the repository root with uv run python -m benchmarks.memory.probe_experts.
The default requires CUDA. Use --cpu-only to exercise the compute reference alone.
The separate probe_host_pinning.py CLI keeps its whole-MiB allocation and copy probe.
"""

from __future__ import annotations

import argparse
from typing import Any

import torch
from benchmarks._machine import machine, write
from benchmarks.memory._timing import positive, summary, timings_us
from torch.nn import functional

from ayaka.core.errors import CapabilityError
from ayaka.utils.host_info import cgroup_memory, host_available_bytes
from ayaka.utils.torch_memory import empty_host_tensor

_MIB = 1 << 20


def _pin_budget(requested: int) -> int:
    """Limit the sweep to a quarter of available RAM and container headroom."""
    available = host_available_bytes()
    if available is None:
        return 0
    cg = cgroup_memory()
    if cg.limit_bytes is not None:
        if cg.current_bytes is None:
            return 0
        available = min(available, max(0, cg.limit_bytes - cg.current_bytes))
    return min(requested, available // 4)


def _pin_sweep(requested: int) -> dict[str, Any]:
    limit = _pin_budget(requested)
    held: list[torch.Tensor] = []
    total = 0
    error = None
    while total < limit:
        size = min(64 * _MIB, limit - total)
        try:
            buf, _ = empty_host_tensor(size, torch.uint8, pinned=True)
        except CapabilityError as exc:
            error = str(exc)
            break
        held.append(buf.zero_())
        total += size
    return {
        "requested_bytes": requested,
        "budget_bytes": limit,
        "pinned_bytes": total,
        "stop": "allocation failed" if error else "budget reached" if limit else "no headroom",
        "error": error,
    }


def _upload(size: int, repeats: int, steps: int) -> dict[str, Any]:
    device = torch.empty(size, dtype=torch.uint8, device="cuda")
    pageable, _ = empty_host_tensor(size, torch.uint8, pinned=False)
    pageable.fill_(37)
    cases = {"pageable": lambda: device.copy_(pageable, non_blocking=True)}
    result: dict[str, Any] = {"bytes": size}
    try:
        pinned, _ = empty_host_tensor(size, torch.uint8, pinned=True)
    except CapabilityError as exc:
        result["pin_error"] = str(exc)
    else:
        pinned.fill_(37)
        cases["pinned"] = lambda: device.copy_(pinned, non_blocking=True)
    samples = timings_us(cases, repeats=repeats, steps=steps, cuda=True)
    for name, times in samples.items():
        result[name + "_GB_s"] = summary([size / (us * 1000) for us in times])
    return result


def _barrier(count: int, repeats: int, steps: int) -> dict[str, Any]:
    ids = torch.zeros(count, device="cuda", dtype=torch.int32)
    sink = torch.empty_like(ids)
    host, pinned = empty_host_tensor(count, torch.int32, pinned=True, allow_pageable=True)
    before, after = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ids.fill_(0)
        sink.copy_(ids)
        with torch.cuda.graph(before, stream=stream):
            ids.fill_(7)
        with torch.cuda.graph(after, stream=stream):
            sink.copy_(ids)
    torch.cuda.current_stream().wait_stream(stream)

    def control() -> None:
        before.replay()
        after.replay()

    def barrier() -> None:
        before.replay()
        host.copy_(ids, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        after.replay()

    times = timings_us(
        {"control": control, "read": barrier}, repeats=repeats, steps=steps, cuda=True
    )
    if not torch.equal(host, sink.cpu()) or not bool((host == 7).all()):
        raise RuntimeError("router read disagrees with the second graph")
    delta = [r - c for r, c in zip(times["read"], times["control"], strict=True)]
    return {
        "ids": count,
        "pinned": pinned,
        "control_us": summary(times["control"]),
        "with_read_us": summary(times["read"]),
        "incremental_us": summary(delta),
    }


def _cpu(hidden: int, inner: int, repeats: int, steps: int) -> dict[str, Any]:
    # FP32 is a portable reference. Its effective rate is specific to this warm working set.
    x = torch.ones(hidden, dtype=torch.float32, device="cpu")
    gate_up = x.new_empty((2 * inner, hidden)).normal_()
    down = x.new_empty((hidden, inner)).normal_()

    def expert() -> torch.Tensor:
        gate, up = functional.linear(x, gate_up).chunk(2)
        return functional.linear(functional.silu(gate) * up, down)

    times = timings_us({"expert": expert}, repeats=repeats, steps=steps, cuda=False)["expert"]
    size = gate_up.nbytes + down.nbytes
    return {
        "dtype": str(x.dtype),
        "threads": torch.get_num_threads(),
        "weight_bytes": size,
        "us": summary(times),
        "effective_GB_s": summary([size / (us * 1000) for us in times]),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--hidden", type=positive, default=2048)
    parser.add_argument("--inner", type=positive, default=1024)
    parser.add_argument("--ids", type=positive, default=8)
    parser.add_argument(
        "--sizes-bytes",
        type=positive,
        nargs="+",
        default=[200_000, 1_000_000, 4_000_000, 12_582_912, 36_000_000],
    )
    parser.add_argument("--pin-limit-mib", type=positive, default=1024)
    parser.add_argument("--repeats", type=positive, default=7)
    parser.add_argument("--steps", type=positive, default=32)
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    if not args.cpu_only and not torch.cuda.is_available():
        parser.error("CUDA required for transfers and graph replay, use --cpu-only for CPU timing")
    result = {
        "machine": machine(),
        "config": vars(args),
        "cpu": _cpu(args.hidden, args.inner, args.repeats, args.steps),
    }
    if not args.cpu_only:
        result["uploads"] = [_upload(n, args.repeats, args.steps) for n in args.sizes_bytes]
        result["router"] = _barrier(args.ids, args.repeats, args.steps)
        result["pin_sweep"] = _pin_sweep(args.pin_limit_mib * _MIB)
    write(result, args.out)


if __name__ == "__main__":
    main()
