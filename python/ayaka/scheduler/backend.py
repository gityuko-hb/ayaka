"""Optional Rust scheduler backend bridge with automatic pure-Python fallback.

Exposes :func:`native_scheduler_available` and :func:`resolve_scheduler_backend` so callers
can opt into ``SchedulerConfig(backend="rust")`` when ``ayaka_native`` is built while falling
back cleanly to pure Python when the optional Rust extension is not installed.

Importing this module does not import torch.
"""

from __future__ import annotations

import importlib
import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from ayaka.configs.scheduler import SchedulerBackendName

__all__ = [
    "NativeSchedulerAdapter",
    "SchedulerBackendInfo",
    "native_scheduler_available",
    "resolve_scheduler_backend",
]

_LOG = logging.getLogger(__name__)


class _NativeCoreProto(Protocol):
    def add_request(
        self,
        request_id: str,
        tokens: NDArray[np.uint32],
        max_tokens: int,
        priority: int = 0,
        arrival_us: int = 0,
        deadline_us: int | None = None,
    ) -> None: ...

    def abort_with_reason(self, request_id: str, reason: str) -> bool: ...
    @property
    def has_unfinished(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class SchedulerBackendInfo:
    """Resolved scheduler backend selection and availability details."""

    requested: SchedulerBackendName
    active: Literal["python", "rust"]
    native_available: bool


def native_scheduler_available() -> bool:
    """Return True if the compiled ``ayaka_native`` Rust extension is importable."""
    try:
        mod = importlib.import_module("ayaka_native")
    except ImportError:
        return False
    return hasattr(getattr(mod, "NativeSchedulerCore", None), "fail_step")


def resolve_scheduler_backend(requested: SchedulerBackendName = "python") -> SchedulerBackendInfo:
    """Resolve ``requested`` scheduler backend, honoring ``AYAKA_SCHEDULER_BACKEND`` and falling
    back cleanly to pure Python when ``ayaka_native`` is unavailable.
    """
    env_override = os.environ.get("AYAKA_SCHEDULER_BACKEND", "").strip().lower()
    effective: SchedulerBackendName = requested
    if env_override == "auto":
        effective = "auto"
    elif env_override == "python":
        effective = "python"
    elif env_override == "rust":
        effective = "rust"

    avail = native_scheduler_available()
    if effective == "auto":
        return SchedulerBackendInfo(
            requested=effective,
            active="python",
            native_available=avail,
        )
    if effective == "rust" and not avail:
        _LOG.warning(
            "scheduler.backend='rust' requested but ayaka_native is not built; "
            "falling back to pure-Python scheduler"
        )
        return SchedulerBackendInfo(requested=effective, active="python", native_available=False)
    return SchedulerBackendInfo(
        requested=effective,
        active=effective,
        native_available=avail,
    )


class NativeSchedulerAdapter:
    """Thin Python wrapper around ``ayaka_native.NativeSchedulerCore`` when compiled."""

    def __init__(self, native_core: _NativeCoreProto) -> None:
        self._core = native_core

    @property
    def core(self) -> _NativeCoreProto:
        return self._core

    def add_request(
        self,
        request_id: str,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int,
        priority: int = 0,
        deadline_us: int | None = None,
        now_us: int = 0,
    ) -> None:
        self._core.add_request(
            request_id,
            np.asarray(prompt_tokens, dtype=np.uint32, order="C"),
            max_tokens,
            priority,
            now_us,
            deadline_us,
        )

    def abort(self, request_id: str, reason: str = "CANCELLED") -> bool:
        return self._core.abort_with_reason(request_id, reason.lower())

    @property
    def has_unfinished(self) -> bool:
        return self._core.has_unfinished
