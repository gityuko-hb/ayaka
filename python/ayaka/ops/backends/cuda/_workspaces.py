"""Scratch memory that native products keep between launches.

The blocks of a split tile count themselves in and leave their counter at zero, so the counters are
cleared once, when the memory is allocated, and never again. Two launches may only share it if one
runs after the other: every stream has its own.
"""

from __future__ import annotations

import torch

__all__ = ["clear_split_workspaces", "split_workspace"]

#: Per device index and stream handle.
_split_workspaces: dict[tuple[int, int], torch.Tensor] = {}


def clear_split_workspaces() -> None:
    """Release the scratch memory. Work that is still queued on its stream keeps it valid."""
    _split_workspaces.clear()


def split_workspace(
    device: torch.device, stream: int, size: int, counter_bytes: int
) -> torch.Tensor:
    """``size`` bytes for the current stream, whose first ``counter_bytes`` are zero.

    A CUDA graph that is being captured gets memory of its own, and clears it in every replay: what
    is allocated and cleared during a capture has not happened yet when the capture ends, so it
    cannot be kept for eager steps.
    """
    if torch.cuda.is_current_stream_capturing():
        return _cleared(device, size, counter_bytes)
    key = (device.index, stream)
    found = _split_workspaces.get(key)
    if found is None or found.numel() < size:
        found = _split_workspaces[key] = _cleared(device, size, counter_bytes)
    return found


def _cleared(device: torch.device, size: int, counter_bytes: int) -> torch.Tensor:
    memory = torch.empty(size, dtype=torch.uint8, device=device)
    memory[:counter_bytes].zero_()
    return memory
