"""Block drafts from Inkling 2's own draft model (see :mod:`ayaka.models.inkling2_dspark`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Final, Protocol

import torch

from ayaka.speculative.proposer import EMPTY_PROPOSAL, Proposal

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    from ayaka.configs.model import ModelConfig
    from ayaka.core.types import RequestId, TokenId

__all__ = ["DSparkDraft", "DSparkProposer"]

#: Tokens a context buffer grows by, so that most steps append without copying what is there.
_GROWTH: Final = 256


class DSparkDraft(Protocol):
    """What the proposer needs of the draft model."""

    def context(
        self, features: torch.Tensor, positions: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]: ...

    def summary(self, features: torch.Tensor) -> torch.Tensor: ...

    def draft(
        self,
        anchor: torch.Tensor,
        token: torch.Tensor,
        start: int,
        past: Sequence[tuple[torch.Tensor, torch.Tensor]],
        summary: torch.Tensor,
        count: int,
    ) -> torch.Tensor: ...


class _Context:
    """The keys and values of one draft layer for one request, the last ``window`` ones or all."""

    def __init__(self, window: int | None) -> None:
        self._window = window
        self._keys: torch.Tensor | None = None
        self._values: torch.Tensor | None = None
        self._first: int = 0  # rows in use
        self._stop: int = 0

    def append(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Add the rows of the next tokens."""
        window = self._window
        if window is not None:
            keys, values = keys[-window:], values[-window:]
        count = keys.shape[0]
        kept = self._stop - self._first
        if window is not None:
            kept = min(kept, window - count)
        if self._keys is None or self._values is None or self._stop + count > len(self._keys):
            size = kept + count + _GROWTH
            old_keys, old_values = self._keys, self._values
            self._keys = keys.new_empty((size, *keys.shape[1:]))
            self._values = values.new_empty((size, *values.shape[1:]))
            if kept and old_keys is not None and old_values is not None:
                self._keys[:kept] = old_keys[self._stop - kept : self._stop]
                self._values[:kept] = old_values[self._stop - kept : self._stop]
            self._stop = kept
        self._first = self._stop - kept
        self._keys[self._stop : self._stop + count] = keys
        self._values[self._stop : self._stop + count] = values
        self._stop += count

    def view(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys and values in order, oldest first."""
        if self._keys is None or self._values is None:
            raise RuntimeError("no context yet")
        rows = slice(self._first, self._stop)
        return self._keys[rows], self._values[rows]


@dataclass(slots=True)
class _Request:
    disabled: bool = False
    length: int = 0  # tokens the target has read
    last: TokenId | None = None  # the committed token after them
    summary: torch.Tensor | None = None
    layers: list[_Context] = field(default_factory=lambda: [])


class DSparkProposer:
    """Greedy drafts of up to ``block_size - 1`` tokens per request.

    Args:
        draft: The loaded draft, with the target's output head attached.
        embed: The target's normalized embedding of token ids.
        block_size: Rows of a block; one fewer is drafted.
        windows: Context each draft layer sees, ``None`` for all of it.
        target_layer_ids: The points of the target's forward pass the draft reads.
        target_runs: Layer runs of the target; the last id must name the final hidden state.
        hidden_size: Width of the target's hidden states.
    """

    name: ClassVar[str] = "dspark"

    def __init__(
        self,
        draft: DSparkDraft,
        embed: Callable[[torch.Tensor], torch.Tensor],
        *,
        block_size: int,
        windows: Sequence[int | None],
        target_layer_ids: Sequence[int],
        target_runs: int,
        hidden_size: int,
        device: torch.device | str,
    ) -> None:
        self._draft = draft
        self._embed = embed
        self._block_size = block_size
        self._windows = tuple(windows)
        self.target_layer_ids = tuple(target_layer_ids)
        self._target_runs = target_runs
        self._hidden_size = hidden_size
        self._device = torch.device(device)
        self._requests: dict[RequestId, _Request] = {}

    def supports(self, model_config: ModelConfig) -> str | None:
        """Why ``model_config`` is not the target this draft was made for, or ``None``."""
        if model_config.hidden_size != self._hidden_size:
            return (
                f"the draft expects hidden_size={self._hidden_size}, got {model_config.hidden_size}"
            )
        if self.target_layer_ids[-1] != self._target_runs:
            return (
                f"the draft reads the output of layer run {self.target_layer_ids[-1]}, "
                f"but the model has {self._target_runs}"
            )
        return None

    def on_admit(
        self,
        request_id: RequestId,
        prompt: Sequence[TokenId],
        *,
        prediction: Sequence[TokenId] = (),
        banned_tokens: Collection[TokenId] = (),
        allowed_tokens: Collection[TokenId] | None = None,
    ) -> None:
        del prompt, prediction, banned_tokens
        self._requests[request_id] = _Request(disabled=allowed_tokens is not None)

    def on_commit(self, request_id: RequestId, tokens: Sequence[TokenId]) -> None:
        """Nothing to do: :meth:`observe_features` brings the tokens with their features."""

    def release(self, request_id: RequestId) -> None:
        self._requests.pop(request_id, None)

    @torch.inference_mode()
    def observe_features(
        self,
        request_ids: Sequence[RequestId],
        start_positions: Sequence[int],
        rows_per_request: Sequence[int],
        emitted_tokens: Sequence[tuple[TokenId, ...]],
        features: torch.Tensor,
    ) -> None:
        """Take in the target's hidden states of a step; those of refused drafts are left out."""
        updates: list[tuple[_Request, int, int, tuple[TokenId, ...]]] = []
        pieces: list[torch.Tensor] = []
        positions: list[torch.Tensor] = []
        row = 0
        for index, request_id in enumerate(request_ids):
            first, rows = row, rows_per_request[index]
            row += rows
            request = self._requests.get(request_id)
            if request is None or request.disabled or rows <= 0:
                continue
            start, emitted = start_positions[index], emitted_tokens[index]
            if start != request.length:
                # A request that lost its cache starts over, and one that found its prefix in the
                # cache starts later: the draft then knows the rest of the text only.
                request.layers, request.last = [], None
            # After the first token, a step has one row per token it could commit.
            kept = rows if request.last is None else min(len(emitted), rows)
            if not kept:
                continue
            pieces.append(features[first : first + kept])
            positions.append(torch.arange(start, start + kept, device=self._device))
            updates.append((request, start + kept, kept, emitted))
        if not updates:
            return
        taken = torch.cat(pieces) if len(pieces) > 1 else pieces[0]
        layers = self._draft.context(taken, torch.cat(positions))
        row = 0
        for request, length, kept, emitted in updates:
            if not request.layers:
                request.layers = [_Context(window) for window in self._windows]
            for context, (keys, values) in zip(request.layers, layers, strict=True):
                context.append(keys[row : row + kept], values[row : row + kept])
            row += kept
            request.length = length
            if emitted:
                request.last = emitted[-1]
                request.summary = self._draft.summary(taken[row - 1 : row])

    @torch.inference_mode()
    def propose(self, request_id: RequestId, max_k: int) -> Proposal:
        request = self._requests.get(request_id)
        count = min(max_k, self._block_size - 1)
        if (
            count <= 0
            or request is None
            or request.disabled
            or request.last is None
            or request.summary is None
        ):
            return EMPTY_PROPOSAL
        token = torch.tensor([request.last], dtype=torch.int64, device=self._device)
        ids = self._draft.draft(
            self._embed(token),
            token,
            request.length,
            [context.view() for context in request.layers],
            request.summary,
            count,
        )
        tokens = tuple(int(token) for token in ids.cpu().numpy())
        return Proposal(tokens=tokens, confidence=len(tokens), source=self.name)
