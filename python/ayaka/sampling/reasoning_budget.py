"""Per-request reasoning token budget controller and runtime.

Tracks how many tokens a request has generated inside its reasoning block and forces
the configured closing marker sequence (single-token or multi-token) via a precomputed
``uint32`` allowed-token bitmask once ``max_reasoning_tokens`` is reached.

Designed to sit directly beside :class:`~ayaka.sampling.structured.runtime.ConstraintRuntime`:

- zero-allocation bitmask lookup during decode (precomputed single-bit masks per close token),
- exact :math:`O(k)` :meth:`ReasoningBudgetController.rollback` for speculative verification
  windows and tentative draft validation,
- seamless handoff to output constraints (``start_after``) as soon as ``close_token_ids``
  finishes emitting, and
- zero overhead for requests without a reasoning budget.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

from ayaka.core.errors import InvalidRequestError

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from numpy.typing import NDArray

    from ayaka.core.reasoning import ReasoningBudget
    from ayaka.core.types import RequestId

__all__ = [
    "BudgetPhase",
    "ReasoningBudgetController",
    "ReasoningBudgetRuntime",
]


class BudgetPhase(Enum):
    """Lifecycle phase of a request's reasoning token budget."""

    BEFORE_OPEN = "before_open"
    IN_REASONING = "in_reasoning"
    FORCING_CLOSE = "forcing_close"
    CLOSED = "closed"


type _State = tuple[BudgetPhase, int, int, int]


def _prefix_table(pattern: tuple[int, ...]) -> tuple[int, ...]:
    """KMP failure function for exact prefix-match fallback on multi-token markers."""
    n = len(pattern)
    if n == 0:
        return ()
    table = [0] * n
    k = 0
    for i in range(1, n):
        while k > 0 and pattern[k] != pattern[i]:
            k = table[k - 1]
        if pattern[k] == pattern[i]:
            k += 1
        table[i] = k
    return tuple(table)


def _advance_match(
    pattern: tuple[int, ...], lps: tuple[int, ...], matched: int, token_id: int
) -> int:
    """Advance prefix match count of ``pattern`` on ``token_id``."""
    k = matched
    while k > 0 and pattern[k] != token_id:
        k = lps[k - 1]
    if pattern[k] == token_id:
        k += 1
    return k


class ReasoningBudgetController:
    """Stateful reasoning-budget tracker for one request with exact ``rollback(k)``.

    Args:
        budget: Validated :class:`~ayaka.core.reasoning.ReasoningBudget`.
        vocab_size: Model vocabulary size (determines ``uint32`` bitmask width).
    """

    def __init__(self, budget: ReasoningBudget, vocab_size: int) -> None:
        if vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
        self._budget = budget
        self._vocab_size = vocab_size
        self._open = budget.open_token_ids
        self._close = budget.close_token_ids
        self._open_lps = _prefix_table(self._open)
        self._close_lps = _prefix_table(self._close)

        # Validate all marker token ids lie inside [0, vocab_size) so close masks are never empty.
        for token_id in self._close:
            if not (0 <= token_id < vocab_size):
                raise InvalidRequestError(
                    f"close_token_ids contains out-of-vocabulary token id {token_id} "
                    f"(vocab_size={vocab_size})"
                )
        for token_id in self._open:
            if not (0 <= token_id < vocab_size):
                raise InvalidRequestError(
                    f"open_token_ids contains out-of-vocabulary token id {token_id} "
                    f"(vocab_size={vocab_size})"
                )

        # Precompute one uint32 bitmask per unique close token id (zero hot-loop allocation).
        words = (vocab_size + 31) // 32
        self._close_masks: dict[int, NDArray[np.uint32]] = {}
        for token_id in self._close:
            if token_id not in self._close_masks:
                arr = np.zeros(words, dtype=np.uint32)
                arr[token_id // 32] = np.uint32(1 << (token_id % 32))
                arr.setflags(write=False)
                self._close_masks[token_id] = arr

        # Initial phase
        if budget.starts_inside:
            initial_phase = (
                BudgetPhase.FORCING_CLOSE
                if budget.max_reasoning_tokens == 0
                else BudgetPhase.IN_REASONING
            )
        else:
            initial_phase = BudgetPhase.BEFORE_OPEN

        self._phase: BudgetPhase = initial_phase
        self._reasoning_count: int = 0
        self._open_matched: int = 0
        self._close_index: int = 0
        self._history: list[_State] = []

    @property
    def budget(self) -> ReasoningBudget:
        """The immutable budget configuration."""
        return self._budget

    @property
    def phase(self) -> BudgetPhase:
        """Current phase of the controller."""
        return self._phase

    @property
    def reasoning_tokens(self) -> int:
        """Number of reasoning tokens counted so far."""
        return self._reasoning_count

    @property
    def active(self) -> bool:
        """Whether the next sampled token is constrained to a closing marker token."""
        return self._phase is BudgetPhase.FORCING_CLOSE

    def mask(self) -> NDArray[np.uint32] | None:
        """Single-bit ``uint32`` mask forcing the next close token, or ``None`` when free."""
        if self._phase is not BudgetPhase.FORCING_CLOSE:
            return None
        return self._close_masks[self._close[self._close_index]]

    def accept_one(self, token_id: int) -> None:
        """Advance state by one committed or tentative token."""
        self._history.append(
            (self._phase, self._reasoning_count, self._open_matched, self._close_index)
        )
        phase = self._phase
        if phase is BudgetPhase.CLOSED:
            return

        if phase is BudgetPhase.BEFORE_OPEN:
            # Match ReasoningParser / ConstraintMatcher semantics: reasoning may only open at
            # the start of the assistant turn; diverging closes BEFORE_OPEN permanently so a
            # literal <think> inside later answer prose/code never triggers forced closure.
            if token_id == self._open[self._open_matched]:
                self._open_matched += 1
                if self._open_matched == len(self._open):
                    self._open_matched = 0
                    self._close_index = 0
                    self._reasoning_count = 0
                    self._phase = (
                        BudgetPhase.FORCING_CLOSE
                        if self._budget.max_reasoning_tokens == 0
                        else BudgetPhase.IN_REASONING
                    )
            else:
                self._open_matched = 0
                self._phase = BudgetPhase.CLOSED
            return

        if phase is BudgetPhase.IN_REASONING:
            close_matched = _advance_match(
                self._close, self._close_lps, self._close_index, token_id
            )
            if close_matched == len(self._close):
                self._phase = BudgetPhase.CLOSED
                self._close_index = close_matched
                return
            self._reasoning_count += 1
            self._close_index = close_matched
            if self._reasoning_count >= self._budget.max_reasoning_tokens:
                self._phase = BudgetPhase.FORCING_CLOSE
            return

        # phase is BudgetPhase.FORCING_CLOSE
        expected = self._close[self._close_index]
        if token_id == expected:
            self._close_index += 1
            if self._close_index >= len(self._close):
                self._phase = BudgetPhase.CLOSED
        else:
            # Unexpected token (e.g., speculative draft mismatch): track partial close progress.
            self._close_index = _advance_match(
                self._close, self._close_lps, self._close_index, token_id
            )
            if self._close_index >= len(self._close):
                self._phase = BudgetPhase.CLOSED

    def accept(self, token_ids: Iterable[int]) -> None:
        """Advance state through an iterable of token ids."""
        for token_id in token_ids:
            self.accept_one(token_id)

    def rollback(self, num_tokens: int) -> None:
        """Undo ``num_tokens`` steps in :math:`O(k)` time."""
        if num_tokens < 0:
            raise ValueError(f"num_tokens must be >= 0, got {num_tokens}")
        if num_tokens == 0:
            return
        if num_tokens > len(self._history):
            raise ValueError(
                f"cannot roll back {num_tokens} token(s); history depth is {len(self._history)}"
            )
        target_index = len(self._history) - num_tokens
        phase, count, open_matched, close_index = self._history[target_index]
        del self._history[target_index:]
        self._phase = phase
        self._reasoning_count = count
        self._open_matched = open_matched
        self._close_index = close_index

    def validate_tokens(self, token_ids: Sequence[int]) -> bool:
        """Check whether draft ``token_ids`` obey the budget without mutating committed state."""
        steps = 0
        try:
            for token_id in token_ids:
                if (
                    self._phase is BudgetPhase.FORCING_CLOSE
                    and token_id != self._close[self._close_index]
                ):
                    return False
                self.accept_one(token_id)
                steps += 1
            return True
        finally:
            if steps:
                self.rollback(steps)

    def window_masks(self, draft_tokens: Sequence[int]) -> list[NDArray[np.uint32] | None]:
        """Per-row masks across a speculative verification window, leaving state unchanged."""
        masks: list[NDArray[np.uint32] | None] = [self.mask()]
        steps = 0
        try:
            for token_id in draft_tokens:
                self.accept_one(token_id)
                steps += 1
                masks.append(self.mask())
            return masks
        finally:
            if steps:
                self.rollback(steps)


class ReasoningBudgetRuntime:
    """Active reasoning-budget controllers for requests in flight, keyed by request id."""

    def __init__(self) -> None:
        self._controllers: dict[RequestId, ReasoningBudgetController] = {}

    def __len__(self) -> int:
        return len(self._controllers)

    def __contains__(self, request_id: object) -> bool:
        return request_id in self._controllers

    def admit(self, request_id: RequestId, controller: ReasoningBudgetController) -> None:
        """Start tracking a request's reasoning budget."""
        self._controllers[request_id] = controller

    def accept(self, request_id: RequestId, token_ids: Iterable[int]) -> None:
        """Feed committed tokens; ignored for requests without a reasoning budget."""
        controller = self._controllers.get(request_id)
        if controller is not None:
            controller.accept(token_ids)

    def validate_tokens(self, request_id: RequestId, token_ids: Sequence[int]) -> bool:
        """Check whether draft ``token_ids`` respect the request's reasoning budget."""
        controller = self._controllers.get(request_id)
        return True if controller is None else controller.validate_tokens(token_ids)

    def rollback(self, request_id: RequestId, num_tokens: int) -> None:
        """Undo ``num_tokens`` tentative steps for ``request_id``."""
        controller = self._controllers.get(request_id)
        if controller is not None:
            controller.rollback(num_tokens)

    def drop(self, request_id: RequestId) -> None:
        """Forget a request that finished or was cancelled."""
        self._controllers.pop(request_id, None)

    def active(self, request_id: RequestId) -> bool:
        """Whether the request's next draw is constrained to a close-marker token."""
        controller = self._controllers.get(request_id)
        return controller is not None and controller.active

    def mask(self, request_id: RequestId) -> NDArray[np.uint32] | None:
        """The request's forced-close ``uint32`` mask, or ``None`` when unconstrained."""
        controller = self._controllers.get(request_id)
        return controller.mask() if controller is not None else None

    def window_masks(
        self, request_id: RequestId, draft_tokens: Sequence[int]
    ) -> list[NDArray[np.uint32] | None] | None:
        """Per-row masks across a speculative verification window, or ``None`` when absent."""
        controller = self._controllers.get(request_id)
        if controller is None:
            return None
        return controller.window_masks(draft_tokens)
