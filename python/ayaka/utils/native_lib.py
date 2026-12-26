"""Shared L0 loader for the compiled ``ayaka_cuda_kernels`` native shared library.

Placed in ``ayaka.utils`` (L0) so ``ayaka.ops`` (L2), ``ayaka.memory`` (L2), and
``ayaka.kvcache`` (L4) can all bind C ABI functions without violating package layering.
Importing this module does not import torch.
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
from pathlib import Path
from typing import Final

__all__ = ["load_native_kernels", "native_kernels_path"]

_LOG = logging.getLogger("ayaka.native_lib")

_LIB_NAMES: Final[tuple[str, ...]] = (
    "ayaka_cuda_kernels.dll",
    "libayaka_cuda_kernels.so",
    "libayaka_cuda_kernels.dylib",
)

_LOCK = threading.Lock()
_cached_lib: ctypes.CDLL | None = None
_cached_path: Path | None = None
_loaded: bool = False
_warned_missing: bool = False


def _candidate_dirs() -> tuple[Path, ...]:
    pkg_root = Path(__file__).resolve().parents[1]
    dirs = [pkg_root / "ops" / "backends" / "cuda" / "_lib"]
    env_dir = os.environ.get("AYAKA_NATIVE_LIB_DIR")
    if env_dir:
        dirs.insert(0, Path(env_dir))
    return tuple(dirs)


def native_kernels_path() -> Path | None:
    """Return the path to the staged ``ayaka_cuda_kernels`` library if present."""
    env_lib = os.environ.get("AYAKA_CUDA_KERNELS_LIB")
    if env_lib:
        explicit = Path(env_lib)
        if explicit.is_file():
            return explicit
    for directory in _candidate_dirs():
        for name in _LIB_NAMES:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def load_native_kernels(*, reload: bool = False) -> ctypes.CDLL | None:
    """Load and cache the ``ayaka_cuda_kernels`` shared library, or ``None`` if absent."""
    global _cached_lib, _cached_path, _loaded, _warned_missing
    with _LOCK:
        if _loaded and not reload:
            return _cached_lib
        path = native_kernels_path()
        if path is None:
            _cached_lib = None
            _cached_path = None
            _loaded = True
            if not _warned_missing:
                _warned_missing = True
                _LOG.warning(
                    "native CUDA kernel library not found in %s (set AYAKA_CUDA_KERNELS_LIB or "
                    "run `uv run python csrc/build_kernels.py` to build and stage it); "
                    "falling back to PyTorch/Python implementations",
                    ", ".join(str(d) for d in _candidate_dirs()),
                )
            return None
        try:
            lib = ctypes.CDLL(str(path))
        except OSError as exc:
            _LOG.warning("failed to load native CUDA kernel library %s: %s", path, exc)
            _cached_lib = None
            _cached_path = None
            _loaded = True
            return None
        _cached_lib = lib
        _cached_path = path
        _loaded = True
        return lib
