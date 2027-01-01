"""What the engine measured about its own speed, and what the scheduler concludes from it.

:class:`OnlineLatencyModel` holds running estimates of two costs, fed by the engine with the
steps it ran. Nothing is profiled ahead: until the first step of a kind was measured its estimate
is ``None``, and callers keep the behavior they have without one.

Importing this module never loads torch.
"""

from __future__ import annotations

from typing import Final

from ayaka.utils.validation import require_number

__all__ = ["OnlineLatencyModel"]

#: A prefill of fewer tokens says more about the fixed cost of a step than about its speed.
_MIN_PREFILL_TOKENS: Final = 64


class OnlineLatencyModel:
    """Running estimates of the prefill time per token and the time of one decode step.

    The prefill rate is the ratio of two moving averages, seconds and tokens, so a long prompt
    counts for more than the short remainder of a cached one, whose time is mostly the step's
    fixed cost.

    Args:
        alpha: Weight of the newest sample, in ``(0, 1]``.
    """

    def __init__(self, *, alpha: float = 0.15) -> None:
        weight = require_number(alpha, "alpha")
        if not 0.0 < weight <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self._alpha = weight
        self._prefill_tokens = 0.0
        self._prefill_seconds = 0.0
        self._decode_seconds: float | None = None
        self._samples = 0

    @property
    def prefill_samples(self) -> int:
        """Prefill measurements taken so far."""
        return self._samples

    @property
    def prefill_seconds_per_token(self) -> float | None:
        """Estimated seconds to prefill one token, or ``None`` before the first measurement."""
        return self._prefill_seconds / self._prefill_tokens if self._samples else None

    @property
    def decode_step_seconds(self) -> float | None:
        """Estimated seconds of one decode step, or ``None`` before the first measurement."""
        return self._decode_seconds

    def prefill_seconds(self, num_tokens: int) -> float | None:
        """Estimated seconds to prefill ``num_tokens``, or ``None`` before a measurement."""
        rate = self.prefill_seconds_per_token
        return None if rate is None else rate * num_tokens

    def observe_prefill(self, num_tokens: int, seconds: float) -> None:
        """Record that prefilling ``num_tokens`` took ``seconds`` on a device that was waited for.

        Samples too short to tell a rate from are ignored.
        """
        if num_tokens < _MIN_PREFILL_TOKENS or seconds <= 0.0:
            return
        weight = self._alpha if self._samples else 1.0
        self._prefill_tokens += weight * (num_tokens - self._prefill_tokens)
        self._prefill_seconds += weight * (seconds - self._prefill_seconds)
        self._samples += 1

    def observe_decode(self, seconds: float) -> None:
        """Record the time of one decode step."""
        if seconds <= 0.0:
            return
        previous = self._decode_seconds
        self._decode_seconds = (
            seconds if previous is None else previous + self._alpha * (seconds - previous)
        )
