"""Native CUDA C++ kernel backend for Ayaka (Windows and Linux NVIDIA GPUs).

Loads the optional ``ayaka_cuda_kernels`` C ABI shared library lazily when a
CUDA op is invoked; importing this package never loads torch or CUDA.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from ayaka.core.errors import CapabilityError
from ayaka.utils.import_utils import require_module

if TYPE_CHECKING:
    from ayaka.ops.backend import BackendFamilies

__all__ = ["CUDA_HEAD_DIMS", "load"]

#: Supported attention head widths for the native CUDA backend.
CUDA_HEAD_DIMS: Final = frozenset({64, 128, 192, 256})


def load() -> BackendFamilies:
    """Validate CUDA native kernel library availability and return op families."""
    require_module(
        "torch",
        capability="ops.cuda",
        remedy="install PyTorch with `uv sync --extra cu130`",
    )
    from ayaka.ops.backends.cuda import (
        activation,
        attention,
        kernels,
        kvcache,
        mla,
        norm,
        relative_attention,
    )
    from ayaka.ops.backends.cuda.linear import CudaLinearOps

    if not kernels.is_available():
        raise CapabilityError(
            "ops.cuda",
            detail="native CUDA kernel library ayaka_cuda_kernels is not built",
            remedy="run `uv run python csrc/build_kernels.py` with NVCC + CMake installed",
        )
    return {
        "activation": activation,
        "attention": attention,
        "kvcache": kvcache,
        "linear": CudaLinearOps(),
        "mla": mla,
        "norm": norm,
        "relative_attention": relative_attention,
        "sampling": kernels.load_sampling(),
    }
