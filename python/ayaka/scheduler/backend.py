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

from ayaka.utils.validation import require_int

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


class _RequestCore(Protocol):
    @property
    def has_unfinished(self) -> bool: ...
    def add_request(
        self,
        request_id: str,
        tokens: NDArray[np.uint32],
        max_tokens: int,
        priority: int,
        arrival_us: int,
        deadline_us: int | None,
        /,
    ) -> None: ...
    def abort(self, request_id: str, /) -> bool: ...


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

    def __init__(self, native_core: _RequestCore) -> None:
        self._core = native_core

    @property
    def core(self) -> _RequestCore:
        return self._core

    def add_request(
        self,
        request_id: str,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int,
        priority: int = 0,
        arrival_us: int = 0,
        now_us: int | None = None,
        deadline_us: int | None = None,
    ) -> None:
        if now_us is not None:
            if arrival_us and arrival_us != now_us:
                raise ValueError("inconsistent arrival time")
            arrival_us = now_us
        if not request_id or len(prompt_tokens) == 0:
            raise ValueError("request identifier and prompt are required")
        require_int(max_tokens, "max_tokens", minimum=1)
        if max_tokens > 0xFFFFFFFF or any(
            require_int(token, "token") > 0xFFFFFFFF for token in prompt_tokens
        ):
            raise ValueError("token values and limit must fit an unsigned 32-bit integer")
        for name, value, bits in (
            ("priority", priority, 32),
            ("arrival_us", arrival_us, 64),
            ("deadline_us", deadline_us, 64),
        ):
            if value is None and name == "deadline_us":
                continue
            limit = 1 << (bits - 1)
            if require_int(value, name, minimum=-limit) >= limit:
                raise ValueError(f"{name} must fit a signed {bits}-bit integer")
        tokens = np.asarray(prompt_tokens, dtype=np.uint32, order="C")
        self._core.add_request(request_id, tokens, max_tokens, priority, arrival_us, deadline_us)

    def abort(self, request_id: str, reason: str = "CANCELLED") -> bool:
        if reason.lower() == "cancelled":
            return self._core.abort(request_id)
        abort_with_reason = getattr(self._core, "abort_with_reason", None)
        if abort_with_reason is None:
            raise ValueError("scheduler does not support custom abort reasons")
        return bool(abort_with_reason(request_id, reason.lower()))

    @property
    def has_unfinished(self) -> bool:
        return self._core.has_unfinished
