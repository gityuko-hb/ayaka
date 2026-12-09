"""The Triton backend: fast quantized linear kernels (Block-FP8, W8A16, W4A16) on NVIDIA GPUs.

Nothing at module top level imports ``torch`` or ``triton``: :func:`load` imports them lazily
when :func:`ayaka.ops.backend.load_backend` selects this backend.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.import_utils import require_module

if TYPE_CHECKING:
    from ayaka.ops.backend import BackendFamilies

__all__ = ["load"]


def load() -> BackendFamilies:
    """Import ``torch`` and ``triton`` and return the linear family implementation."""
    require_module(
        "torch",
        capability="ops.triton",
        remedy="install PyTorch with `uv sync --extra cu130`",
    )
    require_module(
        "triton",
        capability="ops.triton",
        remedy="install it on Linux or WSL2 with `uv sync --extra cu130 --extra triton`",
    )
    from ayaka.ops.backends.triton import linear

    return {"linear": linear}
