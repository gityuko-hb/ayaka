"""Wall-clock timings for host/device benchmarks, including synchronization."""

from __future__ import annotations

import argparse
import statistics
import time
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def summary(samples: list[float]) -> dict[str, object]:
    return {
        "median": statistics.median(samples),
        "min": min(samples),
        "max": max(samples),
        "runs": samples,
    }


def timings_us(
    cases: dict[str, Callable[[], object]], *, repeats: int, steps: int, cuda: bool
) -> dict[str, list[float]]:
    """Alternate order each round. Synchronize once per group of steps."""
    samples: dict[str, list[float]] = {name: [] for name in cases}
    for run in cases.values():
        for _ in range(3):
            run()
    if cuda:
        torch.cuda.synchronize()
    for index in range(repeats):
        for name in cases if index % 2 == 0 else reversed(cases):
            run = cases[name]
            start = time.perf_counter_ns()
            for _ in range(steps):
                run()
            if cuda:
                torch.cuda.synchronize()
            samples[name].append((time.perf_counter_ns() - start) / (1_000 * steps))
    return samples
