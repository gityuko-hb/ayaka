"""Request admission for an explicitly supplied native scheduler."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np

from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["NativeSchedulerAdapter"]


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


class NativeSchedulerAdapter:
    """Pass contiguous unsigned tokens and preserve arrival and deadline order."""

    def __init__(self, core: _RequestCore) -> None:
        self._core = core

    @property
    def has_unfinished(self) -> bool:
        return self._core.has_unfinished

    def add_request(
        self,
        request_id: str,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int,
        priority: int = 0,
        arrival_us: int = 0,
        deadline_us: int | None = None,
    ) -> None:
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

    def abort(self, request_id: str) -> bool:
        return self._core.abort(request_id)
