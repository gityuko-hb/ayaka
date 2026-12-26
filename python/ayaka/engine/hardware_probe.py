"""Measure what copying and computing a weight costs on this machine, before a plan relies on it.

:class:`~ayaka.scheduler.roofline.HardwareProfile` describes a machine by its rates. The numbers of
a data sheet are far from those of a virtual machine with a narrow slot and a few cores, so
:func:`measure_hardware` takes them from short runs on the memory and the matrices a model really
uses: the largest layer that is staged. It allocates nothing that lasts.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Final, cast

import torch
from torch.nn import functional

from ayaka.scheduler.roofline import HardwareProfile
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["measure_hardware"]

#: Rows of the product that shows the CPU's arithmetic instead of its memory.
_MANY_ROWS: Final = 16


def _fastest(run: Callable[[], object], repeats: int) -> float:
    """The shortest of ``repeats`` runs after a first one that warms caches and code up."""
    run()
    times: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        run()
        times.append(time.perf_counter() - started)
    return max(min(times), 1e-9)


def measure_hardware(
    matrix: torch.Tensor,
    staged: torch.Tensor,
    device: torch.device | str,
    *,
    repeats: int = 3,
) -> HardwareProfile:
    """Rates of the host and of the link to ``device``.

    Args:
        matrix: A weight matrix in host RAM, of the size and dtype the CPU would multiply with.
        staged: Page-locked host memory, copied to the device to time the link.
        device: The compute device.
        repeats: Timed runs of each measurement.

    Returns:
        The rate of the link, of a host copy, of a product that reads ``matrix`` once per row
        (its memory rate) and of one with many rows (its arithmetic rate).
    """
    require_int(repeats, "repeats", minimum=1)
    target = torch.device(device)
    landing = torch.empty_like(staged, device=target)

    def upload() -> None:
        landing.copy_(staged, non_blocking=True)
        if target.type == "cuda":
            cast("Any", torch.cuda).synchronize(target)

    copy = torch.empty(min(staged.nbytes, 64 * 2**20), dtype=torch.uint8)
    source = staged.reshape(-1).view(torch.uint8)[: copy.nbytes]
    one = torch.ones((1, matrix.shape[1]), dtype=matrix.dtype)
    many = one.expand(_MANY_ROWS, -1).contiguous()
    single = _fastest(lambda: functional.linear(one, matrix), repeats)
    several = _fastest(lambda: functional.linear(many, matrix), repeats)
    per_row = max((several - single) / (_MANY_ROWS - 1), several / _MANY_ROWS / 4)
    return HardwareProfile(
        pcie_bytes_per_second=staged.nbytes / _fastest(upload, repeats),
        host_bytes_per_second=matrix.nbytes / single,
        shared_bytes_per_second=copy.nbytes / _fastest(lambda: copy.copy_(source), repeats),
        cpu_flops_per_second=2 * matrix.numel() / per_row,
    )
