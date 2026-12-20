"""Dependency-free contract for per-request reasoning token budgets.

A :class:`ReasoningBudget` specifies the maximum number of tokens a model may spend inside
its reasoning block (e.g. ``<think>...</think>``) before the sampler forces the closing
marker sequence so the answer or structured tool call can proceed cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass

from ayaka.utils.validation import require_bool, require_int, require_token_tuple

from .errors import InvalidRequestError

__all__ = ["ReasoningBudget"]


@dataclass(frozen=True, slots=True, kw_only=True)
class ReasoningBudget:
    """Validated token-budget contract for a single generation request.

    Attributes:
        max_reasoning_tokens: Maximum number of tokens emitted inside the reasoning block
            before the sampler forces ``close_token_ids``. ``0`` forces closure immediately
            upon entering (or starting inside) the reasoning block.
        open_token_ids: Token sequence that opens the reasoning block when
            ``starts_inside`` is ``False``. May be empty when ``starts_inside`` is ``True``.
        close_token_ids: Non-empty token sequence that closes the reasoning block (supports
            both single-token special markers and multi-token spelled markers).
        starts_inside: Whether the rendered prompt already opened the reasoning block
            (e.g. ends with ``<think>``).
    """

    max_reasoning_tokens: int
    close_token_ids: tuple[int, ...]
    open_token_ids: tuple[int, ...] = ()
    starts_inside: bool = False

    def __post_init__(self) -> None:
        require_int(self.max_reasoning_tokens, "max_reasoning_tokens", minimum=0)
        require_bool(self.starts_inside, "starts_inside")
        close_ids = require_token_tuple(self.close_token_ids, "close_token_ids")
        if not close_ids:
            raise InvalidRequestError("close_token_ids must contain at least one token id")
        open_ids = require_token_tuple(self.open_token_ids, "open_token_ids")
        if not self.starts_inside and not open_ids:
            raise InvalidRequestError(
                "open_token_ids must be non-empty when starts_inside is False"
            )
