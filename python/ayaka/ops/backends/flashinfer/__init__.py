"""The flashinfer backend: paged attention, MLA, and linear-attention kernels on NVIDIA GPUs."""

from __future__ import annotations

import contextlib
import os
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Final

from ayaka.utils.import_utils import require_module

if TYPE_CHECKING:
    from ayaka.ops.backend import BackendFamilies

__all__ = ["HEAD_DIMS", "configure_flashinfer_cache", "flashinfer_cache_directory", "load"]

#: Head widths flashinfer has attention kernels for.
HEAD_DIMS: Final = frozenset({64, 128, 256})
_WORKSPACE_ENV: Final = "FLASHINFER_WORKSPACE_BASE"
_AYAKA_CACHE_ENV: Final = "AYAKA_CACHE_DIR"


def flashinfer_cache_directory() -> Path:
    """Directory where FlashInfer persists compiled JIT shared libraries across restarts.

    Respects ``FLASHINFER_WORKSPACE_BASE`` first, then ``AYAKA_CACHE_DIR``, and finally
    ``~/.cache/flashinfer`` (FlashInfer's default workspace layout ``<base>/.cache/flashinfer``).
    """
    workspace_base = os.environ.get(_WORKSPACE_ENV)
    if workspace_base:
        return Path(workspace_base).expanduser() / ".cache" / "flashinfer"
    ayaka_cache = os.environ.get(_AYAKA_CACHE_ENV)
    if ayaka_cache:
        return Path(ayaka_cache).expanduser() / ".cache" / "flashinfer"
    return Path.home() / ".cache" / "flashinfer"


def configure_flashinfer_cache() -> Path:
    """Ensure FlashInfer persists JIT kernels into a stable cache directory before import."""
    if not os.environ.get(_WORKSPACE_ENV):
        ayaka_cache = os.environ.get(_AYAKA_CACHE_ENV)
        if ayaka_cache:
            os.environ[_WORKSPACE_ENV] = str(Path(ayaka_cache).expanduser())
    cache_dir = flashinfer_cache_directory()
    with contextlib.suppress(OSError):
        cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def load() -> BackendFamilies:
    """Import flashinfer and return the families this backend implements."""
    require_module(
        "torch",
        capability="ops.flashinfer",
        remedy="install PyTorch with `uv sync --extra cu130`",
    )
    configure_flashinfer_cache()
    with warnings.catch_warnings():
        # FlashInfer imports cutlass_dsl utilities that emit cutlass.utils DeprecationWarnings.
        warnings.filterwarnings("ignore", category=DeprecationWarning, message=r"cutlass\.utils\.")
        require_module(
            "flashinfer",
            capability="ops.flashinfer",
            remedy="install it on Linux or WSL2 with `uv sync --extra cu130 --extra flashinfer`",
        )
    from ayaka.ops.backends.flashinfer import attention, linear_attention, mla

    return {
        "attention": attention,
        "linear_attention": linear_attention,
        "mla": mla,
    }
