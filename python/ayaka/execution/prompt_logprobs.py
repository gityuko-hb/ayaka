"""The logprobs of the prompt tokens of a prefill step, for requests that ask for them.

Row ``j`` of a request's prefill chunk sits at position ``start + j`` and its logits predict the
token at ``start + j + 1``; the scheduler lists those tokens, while they are still part of the
prompt, in ``StepInput.prompt_targets``. This module projects the rows onto the vocabulary and
reads each target's logprob, its rank and the ``prompt_logprobs`` most likely alternatives.

The distribution is the model's own (a log-softmax of the raw logits): no temperature, penalty or
bias of the request applies to a prompt it did not sample. Logits are made a few hundred rows at a
time, so a long chunk never holds ``rows x vocabulary`` floats at once.

This module imports torch. Import it through ``ayaka.execution``'s runner, which loads it.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final, cast

import torch

from ayaka.core.outputs import TokenLogprob
from ayaka.sampling.logprobs import UNLIKELY_LOGPROB

if TYPE_CHECKING:
    from ayaka.models.base import CausalLM
    from ayaka.scheduler.step import StepInput

__all__ = ["PROMPT_LOGPROB_ROWS", "prompt_logprobs"]

#: Rows projected onto the vocabulary at once.
PROMPT_LOGPROB_ROWS: Final = 256


def prompt_logprobs(
    model: CausalLM,
    hidden: torch.Tensor,
    step: StepInput,
    *,
    vocab_size: int,
    rows_at_once: int = PROMPT_LOGPROB_ROWS,
) -> tuple[tuple[TokenLogprob, ...], ...]:
    """Per request of ``step``, the logprobs of its ``prompt_targets``; empty for the others.

    Args:
        model: The model whose head makes the logits.
        hidden: ``[rows, hidden_size]`` final hidden states of the step, requests in batch order.
        step: The prefill step.
        vocab_size: The real vocabulary; logits past it (padding) are left out.
        rows_at_once: Rows projected onto the vocabulary at once.
    """
    if not step.prompt_targets:
        return ()
    answers: list[tuple[TokenLogprob, ...]] = []
    offset = 0
    for index, targets in enumerate(step.prompt_targets):
        rows = step.rows_per_request[index]
        params = step.sampling_params[index]
        raw_top = params.prompt_logprobs or 0
        top = vocab_size if raw_top == -1 else min(raw_top, vocab_size)
        answers.append(
            _request_logprobs(
                model,
                hidden,
                offset=offset,
                targets=targets,
                top=top,
                vocab_size=vocab_size,
                rows_at_once=rows_at_once,
            )
        )
        offset += rows
    return tuple(answers)


def _listed[T](tensor: torch.Tensor, _: type[T]) -> T:
    return cast("T", tensor.tolist())  # pyright: ignore[reportUnknownMemberType]


def _finite(value: float) -> float:
    return value if math.isfinite(value) else UNLIKELY_LOGPROB


def _request_logprobs(
    model: CausalLM,
    hidden: torch.Tensor,
    *,
    offset: int,
    targets: tuple[int, ...],
    top: int,
    vocab_size: int,
    rows_at_once: int,
) -> tuple[TokenLogprob, ...]:
    if not targets:
        return ()
    chosen_chunks: list[torch.Tensor] = []
    rank_chunks: list[torch.Tensor] = []
    id_chunks: list[torch.Tensor] = []
    value_chunks: list[torch.Tensor] = []
    for first in range(0, len(targets), rows_at_once):
        chunk = targets[first : first + rows_at_once]
        states = hidden[offset + first : offset + first + len(chunk)]
        logits = model.compute_logits(states)[:, :vocab_size].float()
        logprobs = torch.log_softmax(logits, dim=-1)
        wanted = torch.tensor(chunk, dtype=torch.int64, device=logprobs.device).unsqueeze(1)
        chosen = logprobs.gather(1, wanted)
        ranks = (logprobs > chosen).sum(dim=1) + 1
        chosen_chunks.append(chosen.squeeze(1))
        rank_chunks.append(ranks)
        if top > 0:
            values, ids = logprobs.topk(top, dim=-1)
            id_chunks.append(ids)
            value_chunks.append(values)

    chosen_list = _listed(torch.cat(chosen_chunks, dim=0), list[float])
    rank_list = _listed(torch.cat(rank_chunks, dim=0), list[int])
    alternatives: list[list[tuple[int, float]]] = [[] for _ in targets]
    if top > 0:
        id_rows = _listed(torch.cat(id_chunks, dim=0), list[list[int]])
        value_rows = _listed(torch.cat(value_chunks, dim=0), list[list[float]])
        alternatives = [
            [(token, _finite(value)) for token, value in zip(id_row, value_row, strict=True)]
            for id_row, value_row in zip(id_rows, value_rows, strict=True)
        ]
    return tuple(
        TokenLogprob(token_id=token, logprob=_finite(logprob), rank=rank, top=tuple(alts))
        for token, logprob, rank, alts in zip(
            targets, chosen_list, rank_list, alternatives, strict=True
        )
    )
