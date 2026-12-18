"""Select which step to try first without consuming any scheduler state."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from ayaka.core.types import RequestId
    from ayaka.scheduler.step import StepInput

__all__ = ["StepComposer"]


class StepComposer:
    """Try eligible mixed steps before applying the prefill fairness limit.

    A planner may return no step, for example when a prefill is waiting for
    cache space. Stop at the first usable plan because planning reserves rows.
    """

    def __init__(self, max_consecutive_prefills: int) -> None:
        self._limit = max_consecutive_prefills

    def compose(
        self,
        *,
        decode_ready: bool,
        prefill_streak: int,
        lookahead: Mapping[RequestId, int],
        mixed: Callable[[], StepInput | None] | None,
        prefill: Callable[[], StepInput | None],
        decode: Callable[[Mapping[RequestId, int]], StepInput | None],
    ) -> StepInput | None:
        if decode_ready and mixed is not None:
            step = mixed()
            if step is not None:
                return step
        if decode_ready and prefill_streak >= self._limit:
            return decode(lookahead) or prefill()
        return prefill() or decode(lookahead)
