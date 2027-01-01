"""Scratch memory that native products keep between launches.

The blocks of a split tile count themselves in and leave their counter at zero, so the counters are
cleared once, when the memory is allocated, and never again. Two launches may only share it if one
runs after the other: every stream has its own.
"""

from __future__ import annotations

import torch

__all__ = ["clear_split_workspaces", "counter_workspace", "scratch_workspace", "split_workspace"]

#: Per device index, stream handle and use. The counters come first and the sums after them, so two
#: uses with a different number of counters cannot share the memory.
_split_workspaces: dict[tuple[int, int, str], torch.Tensor] = {}
#: Dedicated zeroed int32 counter buffers per (device index, stream handle).
#: Every entry holds ONLY self-resetting atomic counters (never overwritten with partial sums),
#: so a pre-allocated buffer can be reused inside CUDA Graph capture with zero cudaMemsetAsync.
_counter_workspaces: dict[tuple[int, int], torch.Tensor] = {}
#: Float buffers per (device index, stream handle) for sums that one launch leaves for itself.
_scratch_workspaces: dict[tuple[int, int], torch.Tensor] = {}
#: Replaced buffers kept alive so previously captured CUDA Graphs never hit use-after-free.
_retired_workspaces: list[torch.Tensor] = []


def clear_split_workspaces() -> None:
    """Release the scratch memory. Work that is still queued on its stream keeps it valid."""
    _split_workspaces.clear()
    _counter_workspaces.clear()
    _scratch_workspaces.clear()
    _retired_workspaces.clear()


def counter_workspace(device: torch.device, stream: int, count: int) -> torch.Tensor:
    """At least ``count`` zeroed ``int32`` counters for ``stream``.

    If a large-enough counter buffer already exists for ``(device, stream)`` before CUDA Graph
    capture begins, it is reused directly with zero ``cudaMemsetAsync`` inside the graph (every
    kernel resets its counters to 0 before returning). If no pre-allocated buffer fits during
    capture, a capture-local zeroed tensor is returned and not cached.
    """
    key = (device.index, stream)
    found = _counter_workspaces.get(key)
    if found is not None and found.numel() >= count:
        return found
    if torch.cuda.is_current_stream_capturing():
        return torch.zeros((count,), dtype=torch.int32, device=device)
    if found is not None:
        _retired_workspaces.append(found)
    alloc = max(count, 256)
    fresh = torch.zeros((alloc,), dtype=torch.int32, device=device)
    _counter_workspaces[key] = fresh
    return fresh


def scratch_workspace(device: torch.device, stream: int, count: int) -> torch.Tensor:
    """At least ``count`` ``float32`` values for ``stream``; what is in them is left over.

    Kept like :func:`counter_workspace`, so a graph uses the memory of the eager steps before it.
    """
    key = (device.index, stream)
    found = _scratch_workspaces.get(key)
    if found is not None and found.numel() >= count:
        return found
    fresh = torch.empty((count,), dtype=torch.float32, device=device)
    if torch.cuda.is_current_stream_capturing():
        return fresh
    if found is not None:
        _retired_workspaces.append(found)
    _scratch_workspaces[key] = fresh
    return fresh


def split_workspace(
    device: torch.device, stream: int, size: int, counter_bytes: int, use: str = "product"
) -> torch.Tensor:
    """``size`` bytes for the current stream, whose first ``counter_bytes`` are zero.

    ``counter_bytes`` is always the same for one ``use``.

    A CUDA graph that is being captured gets memory of its own, and clears it in every replay: what
    is allocated and cleared during a capture has not happened yet when the capture ends, so it
    cannot be kept for eager steps.
    """
    if torch.cuda.is_current_stream_capturing():
        return _cleared(device, size, counter_bytes)
    key = (device.index, stream, use)
    found = _split_workspaces.get(key)
    if found is None or found.numel() < size:
        found = _split_workspaces[key] = _cleared(device, size, counter_bytes)
    return found


def _cleared(device: torch.device, size: int, counter_bytes: int) -> torch.Tensor:
    memory = torch.empty(size, dtype=torch.uint8, device=device)
    memory[:counter_bytes].zero_()
    return memory
