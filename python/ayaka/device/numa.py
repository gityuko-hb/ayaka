"""Wave P3: NUMA physical-core discovery, CPU thread pinning, and SIMD ISA probing.

Importing this module does not import torch.
"""

from __future__ import annotations

import ctypes
import os
from typing import Final

from ayaka.utils.native_lib import load_native_kernels

__all__ = [
    "SIMD_AVX2",
    "SIMD_AVX512",
    "SIMD_SCALAR",
    "cpu_simd_level",
    "cpu_simd_name",
    "physical_core_count",
    "pin_current_thread",
]

SIMD_SCALAR: Final[int] = 0
SIMD_AVX2: Final[int] = 1
SIMD_AVX512: Final[int] = 2

_SIMD_NAMES: Final[dict[int, str]] = {
    SIMD_SCALAR: "scalar",
    SIMD_AVX2: "avx2_fma",
    SIMD_AVX512: "avx512f",
}


def _bind_numa() -> ctypes.CDLL | None:
    lib = load_native_kernels()
    if lib is None:
        return None
    i32 = ctypes.c_int32
    if hasattr(lib, "ayaka_numa_physical_cores"):
        lib.ayaka_numa_physical_cores.argtypes = []
        lib.ayaka_numa_physical_cores.restype = i32
    if hasattr(lib, "ayaka_pin_current_thread"):
        lib.ayaka_pin_current_thread.argtypes = [i32]
        lib.ayaka_pin_current_thread.restype = i32
    if hasattr(lib, "ayaka_cpu_simd_level"):
        lib.ayaka_cpu_simd_level.argtypes = []
        lib.ayaka_cpu_simd_level.restype = i32
    return lib


def physical_core_count() -> int:
    """Return the number of physical CPU cores (excluding SMT/Hyper-Threading siblings)."""
    lib = _bind_numa()
    if lib is not None and hasattr(lib, "ayaka_numa_physical_cores"):
        cores = int(lib.ayaka_numa_physical_cores())
        if cores > 0:
            return cores
    logical = os.cpu_count() or 1
    return max(1, logical // 2) if logical > 1 else 1


def pin_current_thread(logical_core: int) -> bool:
    """Pin the calling OS thread to ``logical_core`` to avoid cache/NUMA migration."""
    if logical_core < 0:
        return False
    lib = _bind_numa()
    if lib is not None and hasattr(lib, "ayaka_pin_current_thread"):
        return int(lib.ayaka_pin_current_thread(ctypes.c_int32(logical_core))) == 0
    return False


def cpu_simd_level() -> int:
    """Return the runtime-detected CPU SIMD tier (0=scalar, 1=AVX2+FMA, 2=AVX-512F)."""
    lib = _bind_numa()
    if lib is not None and hasattr(lib, "ayaka_cpu_simd_level"):
        return int(lib.ayaka_cpu_simd_level())
    return SIMD_SCALAR


def cpu_simd_name() -> str:
    """Return a human-readable name for the active CPU SIMD tier."""
    return _SIMD_NAMES.get(cpu_simd_level(), "scalar")
