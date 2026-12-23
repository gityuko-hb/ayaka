"""What a step's rows ask the sampler to do to their logits before it draws.

Most rows ask for nothing: their logits go straight to the draw, and :func:`build_controls`
returns ``None`` so the sampler keeps its short path (and a decode step can replay a CUDA
graph). A row that sets ``allowed_token_ids``, ``logit_bias``, ``min_tokens``, a penalty or
logprobs gets the transforms of :mod:`ayaka.ops.sampling` in their fixed order:

    1. one bitmask per row: the structural mask of an active constraint, allowed ids, and the
       stop ids (EOS unless ``ignore_eos``) while fewer than ``min_tokens`` tokens exist; the
       masks are intersected
    2. logit bias
    3. raw logprobs, when asked for (before penalties, temperature and filters)
    4. penalties, from :class:`~ayaka.sampling.penalties.PenaltyStates`
    5-8. temperature, filters, draw; logprobs of the sampling distribution, when asked for

Every transform is per row, so a row's token does not depend on the other rows of the step.

This module imports torch. Import it through ``ayaka.sampling``, which loads it on first use.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import torch

from ayaka.core.params import LogprobMode
from ayaka.sampling.penalties import uses_penalties

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from numpy.typing import NDArray

    from ayaka.core.params import SamplingParams
    from ayaka.core.types import RequestId, TokenId
    from ayaka.sampling.penalties import PenaltyStates
    from ayaka.sampling.reasoning_budget import ReasoningBudgetRuntime
    from ayaka.sampling.structured.runtime import ConstraintRuntime

__all__ = ["LogitControls", "LogitRow", "LogprobRequest", "build_controls", "needs_controls"]

_ALL_BITS = 0xFFFFFFFF


@dataclass(frozen=True, slots=True)
class LogitRow:
    """One row of logits and the request it draws for.

    Attributes:
        request_id: The request, for its penalty counts.
        params: Its sampling parameters.
        produced: Tokens the request emitted before this row's draw; ``min_tokens`` compares
            against it.
    """

    request_id: RequestId
    params: SamplingParams
    produced: int


@dataclass(frozen=True, slots=True)
class LogprobRequest:
    """What one row reports about its distribution.

    Attributes:
        top: How many of the most likely tokens to list (0: only the chosen one).
        token_ids: Explicit ids to list instead of the most likely ones.
        mode: ``RAW`` (before penalties and filters) or ``SAMPLING`` (the drawn distribution).
    """

    top: int
    token_ids: tuple[TokenId, ...] | None
    mode: LogprobMode


@dataclass(frozen=True, slots=True)
class LogitControls:
    """The tensors of a step's transforms; a field is ``None`` when no row needs it.

    Attributes:
        bitmask: ``[rows, ceil(vocab / 32)]`` int32 allowed-token bits.
        bias: ``(rows, tokens, biases)`` of the sparse logit bias.
        penalties: ``(prompt_and_output, output, repetition, frequency, presence)``.
        logprobs: Per row, what it reports, or ``None``.
    """

    bitmask: torch.Tensor | None
    bias: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
    penalties: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
    logprobs: tuple[LogprobRequest | None, ...]

    @property
    def any_raw_logprobs(self) -> bool:
        """Whether a row reports the raw distribution."""
        return any(r is not None and r.mode is LogprobMode.RAW for r in self.logprobs)

    @property
    def any_sampling_logprobs(self) -> bool:
        """Whether a row reports the distribution it was drawn from."""
        return any(r is not None and r.mode is LogprobMode.SAMPLING for r in self.logprobs)


def needs_controls(
    params: SamplingParams, produced: int | None = None, *, has_eos: bool = True
) -> bool:
    """Whether a request needs anything besides temperature, the filters and the draw.

    Args:
        params: The request's parameters.
        produced: Tokens it emitted before the draw; ``None`` asks whether it may ever need
            them. ``min_tokens`` needs a mask only until enough tokens exist, and only when
            there is a stop id or an EOS (not ignored) to hold back.
        has_eos: Whether the model has an end-of-sequence id.
    """
    if (
        params.allowed_token_ids is not None
        or bool(params.logit_bias)
        or uses_penalties(params)
        or params.logprobs is not None
        or params.logprob_token_ids is not None
    ):
        return True
    holds_back = bool(params.stop_token_ids) or (has_eos and not params.ignore_eos)
    if params.min_tokens == 0 or not holds_back:
        return False
    return produced is None or produced < params.min_tokens


def build_controls(
    rows: Sequence[LogitRow],
    *,
    vocab_size: int,
    eos_token_ids: Collection[TokenId],
    penalties: PenaltyStates | None,
    device: torch.device | str,
    constraints: ConstraintRuntime | None = None,
    reasoning_budgets: ReasoningBudgetRuntime | None = None,
    draft_tokens: Mapping[RequestId, Sequence[TokenId]] | None = None,
) -> LogitControls | None:
    """The transforms of a step, or ``None`` when no row asks for one.

    Args:
        rows: The step's logit rows, in order.
        vocab_size: Logits per row.
        eos_token_ids: The model's end-of-sequence ids, banned with the stop ids before
            ``min_tokens`` unless a request sets ``ignore_eos``.
        penalties: The requests' token counts.
        device: Where the logits are.
        constraints: The running output constraints; each row of a request's verification window
            receives the exact mask after tentatively advancing through prior draft tokens.
        draft_tokens: Optional speculative draft tokens keyed by ``request_id`` for guided
            speculative verification windows.
    """
    has_eos = bool(eos_token_ids)
    structural: list[NDArray[np.uint32] | None] = [None] * len(rows)
    if constraints is not None and len(constraints):
        _merge_window_masks(structural, rows, constraints, draft_tokens)
    if reasoning_budgets is not None and len(reasoning_budgets):
        _merge_window_masks(structural, rows, reasoning_budgets, draft_tokens)
    if all(mask is None for mask in structural) and not any(
        needs_controls(row.params, row.produced, has_eos=has_eos) for row in rows
    ):
        return None
    return LogitControls(
        bitmask=_bitmask(rows, vocab_size, eos_token_ids, device, structural),
        bias=_bias(rows, device),
        penalties=_penalties(rows, penalties, device),
        logprobs=tuple(_logprob_request(row.params) for row in rows),
    )


def _merge_window_masks(
    target: list[NDArray[np.uint32] | None],
    rows: Sequence[LogitRow],
    runtime: ConstraintRuntime | ReasoningBudgetRuntime,
    draft_tokens: Mapping[RequestId, Sequence[TokenId]] | None,
) -> None:
    """Intersect per-row window masks from ``runtime`` into ``target`` in place."""
    windows: dict[RequestId, list[NDArray[np.uint32] | None]] = {}
    offsets: dict[RequestId, int] = {}
    for index, row in enumerate(rows):
        rid = row.request_id
        window = windows.get(rid)
        if window is None:
            drafts = draft_tokens.get(rid, ()) if draft_tokens is not None else ()
            window = runtime.window_masks(rid, drafts)
            if window is None:
                windows[rid] = []
                offsets[rid] = 0
                continue
            windows[rid] = window
            offsets[rid] = 0
        offset = offsets[rid]
        if offset < len(window):
            mask = window[offset]
            if mask is not None:
                existing = target[index]
                if existing is None:
                    target[index] = mask
                else:
                    combined = np.bitwise_and(existing, mask)
                    # Never emit an all-zero bitmask (would crash eager batches with BackendError
                    # or corrupt CUDA-graph decode); fall back to the active forced mask.
                    target[index] = combined if bool(combined.any()) else mask
            offsets[rid] = offset + 1


def _bitmask(
    rows: Sequence[LogitRow],
    vocab: int,
    eos: Collection[TokenId],
    device: torch.device | str,
    structural: Sequence[NDArray[np.uint32] | None],
) -> torch.Tensor | None:
    words = (vocab + 31) // 32
    # One uint32 table, a row per logit row; a row that masks nothing stays all ones. It goes to
    # the device as one buffer: going through Python lists costs milliseconds per step at a
    # 128k vocabulary and a batch of 32 rows.
    table = np.full((len(rows), words), _ALL_BITS, dtype=np.uint32)
    masked = False
    for index, (row, grammar) in enumerate(zip(rows, structural, strict=True)):
        params = row.params
        banned: set[int] = set()
        if row.produced < params.min_tokens:
            banned |= params.stop_token_ids
            if not params.ignore_eos:
                banned |= set(eos)
        if params.allowed_token_ids is None and not banned:
            if grammar is not None:
                table[index] = grammar[:words]
                masked = True
            continue
        if params.allowed_token_ids is None:
            bits = np.full(words, _ALL_BITS, dtype=np.uint64)
        else:
            bits = np.zeros(words, dtype=np.uint64)
            allowed = np.fromiter(params.allowed_token_ids, dtype=np.int64)
            shifts = (allowed % 32).astype(np.uint64)
            np.bitwise_or.at(bits, allowed // 32, np.left_shift(np.uint64(1), shifts))
        for token in banned:
            if token < vocab:
                bits[token // 32] &= ~np.uint64(1 << (token % 32)) & np.uint64(_ALL_BITS)
        if grammar is not None:
            combined = bits & grammar[:words].astype(np.uint64)
            if bool(combined.any()):
                bits = combined
            elif bool(grammar[:words].any()):
                bits = grammar[:words].astype(np.uint64)
        table[index] = bits  # every word fits in 32 bits
        masked = True
    if not masked:
        return None
    return torch.as_tensor(table.view(np.int32), device=device)


def _bias(
    rows: Sequence[LogitRow], device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    row_ids: list[int] = []
    tokens: list[int] = []
    biases: list[float] = []
    for index, row in enumerate(rows):
        # SamplingParams stores the bias as sorted (token, bias) pairs.
        pairs = cast("tuple[tuple[int, float], ...]", row.params.logit_bias or ())
        for token, value in pairs:
            row_ids.append(index)
            tokens.append(token)
            biases.append(value)
    if not row_ids:
        return None
    return (
        torch.tensor(row_ids, dtype=torch.int64, device=device),
        torch.tensor(tokens, dtype=torch.int64, device=device),
        torch.tensor(biases, dtype=torch.float32, device=device),
    )


def _penalties(
    rows: Sequence[LogitRow], states: PenaltyStates | None, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if states is None or not any(uses_penalties(row.params) for row in rows):
        return None
    seen, output = states.rows(
        [row.request_id if uses_penalties(row.params) else None for row in rows]
    )

    def column(values: list[float]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.float32, device=device)

    return (
        seen,
        output,
        column([row.params.repetition_penalty for row in rows]),
        column([row.params.frequency_penalty for row in rows]),
        column([row.params.presence_penalty for row in rows]),
    )


def _logprob_request(params: SamplingParams) -> LogprobRequest | None:
    if params.logprobs is None and params.logprob_token_ids is None:
        return None
    ids = params.logprob_token_ids
    top = len(ids) if ids is not None else max(params.logprobs or 0, 0)
    return LogprobRequest(top=top, token_ids=ids, mode=params.logprob_mode)
