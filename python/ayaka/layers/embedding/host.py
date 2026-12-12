"""Eager conditional embedding lookups over immutable host or file-backed rows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self

import torch

from ayaka.utils.torch_memory import empty_host_tensor
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["HostLookupTable"]


class HostLookupTable:
    """Gather precomputed n-gram or Engram IDs without moving the table to the GPU.

    The caller owns ID construction. Keep the underlying CPU tensor or file immutable
    while the table is in use. Each lookup owns its output and transfer buffer, so
    overlapping batches cannot overwrite each other's rows. CUDA IDs require a host
    read and must be supplied outside graph capture.
    """

    def __init__(self, weight: torch.Tensor) -> None:
        if weight.device.type != "cpu" or weight.ndim != 2 or not weight.is_contiguous():
            raise ValueError("expected a contiguous CPU matrix [rows, width]")
        if weight.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("expected FP32, FP16 or BF16 embedding rows")
        if min(weight.shape) == 0:
            raise ValueError("lookup table dimensions must be positive")
        self._weight = weight.detach()
        self.rows, self.width = weight.shape

    @classmethod
    def from_file(cls, path: Path, *, rows: int, width: int, dtype: torch.dtype) -> Self:
        """Map an exact-size, headerless, row-major file in native byte order, privately."""
        count = require_int(rows, "rows", minimum=1) * require_int(width, "width", minimum=1)
        expected = count * dtype.itemsize
        actual = path.stat().st_size
        if actual != expected:
            raise ValueError(f"expected {expected} bytes for the table, found {actual}")
        storage = torch.from_file(str(path), shared=False, size=count, dtype=dtype, device="cpu")
        return cls(storage.view(rows, width))

    @property
    def nbytes(self) -> int:
        """Logical table size. Mapped pages need not all be resident."""
        return self._weight.nbytes

    def lookup(
        self, ids: torch.Tensor, *, device: torch.device | str | None = None
    ) -> torch.Tensor:
        """Return [*ids.shape, width] on the requested device, defaulting to ids.device.

        CPU index_select checks bounds before any upload and preserves duplicates. The
        transfer is exactly one row per ID. The pinned allocator tracks the async copy.
        """
        if ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("lookup IDs must be int32 or int64")
        target = ids.device if device is None else torch.device(device)
        if ids.device.type not in ("cpu", "cuda") or target.type not in ("cpu", "cuda"):
            raise ValueError("lookup supports CPU and CUDA only")
        if (ids.is_cuda or target.type == "cuda") and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("host lookup cannot run inside a captured CUDA graph")
        flat = ids.reshape(-1).cpu()
        if target.type == "cuda" and flat.numel():
            host, pinned = empty_host_tensor(
                (flat.numel(), self.width), self._weight.dtype, pinned=True, allow_pageable=True
            )
            torch.index_select(self._weight, 0, flat, out=host)
            selected = host.to(target, non_blocking=pinned)
        else:
            selected = torch.index_select(self._weight, 0, flat).to(target)
        return selected.view(*ids.shape, self.width)
