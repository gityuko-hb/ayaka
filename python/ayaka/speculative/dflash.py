"""DFlash diffusion block drafter proposer (L5, protocol-only over draft model)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Protocol, runtime_checkable

import torch

from ayaka.speculative.ngram import LookupProposer
from ayaka.speculative.proposer import EMPTY_PROPOSAL, Proposal

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    from ayaka.configs.model import ModelConfig
    from ayaka.core.types import RequestId, TokenId

__all__ = ["DFlashDraftProtocol", "DFlashEmbedProtocol", "DFlashProposer"]


class DFlashDraftProtocol(Protocol):
    """Structural contract for a DFlash block draft model."""

    def compute_context_kv(
        self, target_features: torch.Tensor, positions: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]: ...

    def forward_block(
        self,
        noise_embeds: torch.Tensor,
        positions: torch.Tensor,
        ctx_ks: Sequence[torch.Tensor],
        ctx_vs: Sequence[torch.Tensor],
    ) -> torch.Tensor: ...


@runtime_checkable
class _BatchedDraft(Protocol):
    def forward_blocks(
        self,
        noise_embeds: torch.Tensor,
        positions: torch.Tensor,
        contexts: Sequence[tuple[Sequence[torch.Tensor], Sequence[torch.Tensor]]],
    ) -> torch.Tensor: ...


class DFlashEmbedProtocol(Protocol):
    """Structural contract for shared target token embeddings."""

    def __call__(self, token_ids: torch.Tensor) -> torch.Tensor: ...


@dataclass(slots=True)
class _DFlashRequestState:
    ctx_len: int = 0
    last_token: TokenId | None = None
    disabled: bool = False
    k_ctx: list[torch.Tensor] = field(default_factory=lambda: [])
    v_ctx: list[torch.Tensor] = field(default_factory=lambda: [])


class DFlashProposer:
    """Lossless DFlash block speculative proposer with cached per-request context KV."""

    name: ClassVar[str] = "dflash"

    def __init__(
        self,
        draft_model: DFlashDraftProtocol,
        embed_tokens: DFlashEmbedProtocol,
        compute_logits: Callable[[torch.Tensor], torch.Tensor],
        *,
        block_size: int,
        mask_token_id: int,
        target_layer_ids: Sequence[int],
        target_hidden_size: int,
        target_num_layers: int,
        device: torch.device | str,
        confidence_threshold: float = 0.0,
        context_cap: int = 0,
        lookup_override_match: int = 0,
    ) -> None:
        self._draft = draft_model
        self._embed = embed_tokens
        self._compute_logits = compute_logits
        self._block_size = block_size
        self._mask_token_id = mask_token_id
        self._target_layer_ids = tuple(target_layer_ids)
        self._target_hidden_size = target_hidden_size
        self._target_num_layers = target_num_layers
        self._device = torch.device(device)
        self._confidence_threshold = confidence_threshold
        self._context_cap = context_cap
        self._lookup_override = lookup_override_match
        self._lookup = (
            LookupProposer(min_match=max(1, lookup_override_match))
            if lookup_override_match > 0
            else None
        )
        self._states: dict[RequestId, _DFlashRequestState] = {}

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        """Target decoder layer indices required by this DFlash checkpoint."""
        return self._target_layer_ids

    def supports(self, model_config: ModelConfig) -> str | None:
        """Verify target hidden width and layer depth match the loaded DFlash checkpoint."""
        if model_config.hidden_size != self._target_hidden_size:
            return (
                f"DFlash expects target hidden_size={self._target_hidden_size}, "
                f"got {model_config.hidden_size}"
            )
        if max(self._target_layer_ids, default=-1) >= model_config.num_layers:
            return (
                f"DFlash target_layer_ids={self._target_layer_ids} exceeds target "
                f"num_layers={model_config.num_layers}"
            )
        return None

    def on_admit(
        self,
        request_id: RequestId,
        prompt: Sequence[TokenId],
        *,
        prediction: Sequence[TokenId] = (),
        allowed_tokens: Collection[TokenId] | None = None,
    ) -> None:
        self._states[request_id] = _DFlashRequestState(disabled=allowed_tokens is not None)
        if self._lookup is not None:
            self._lookup.on_admit(
                request_id,
                prompt,
                prediction=prediction,
                allowed_tokens=allowed_tokens,
            )

    @torch.inference_mode()
    def observe_features(
        self,
        request_ids: Sequence[RequestId],
        start_positions: Sequence[int],
        rows_per_request: Sequence[int],
        emitted_tokens: Sequence[tuple[TokenId, ...]],
        features: torch.Tensor,
    ) -> None:
        """Append newly committed target layer features to each request's DFlash context KV."""
        offset = 0
        segments: list[torch.Tensor] = []
        locations: list[torch.Tensor] = []
        updates: list[tuple[_DFlashRequestState, int, int, tuple[TokenId, ...]]] = []
        for idx, request_id in enumerate(request_ids):
            total_rows = rows_per_request[idx]
            row_start = offset
            offset += total_rows
            state = self._states.get(request_id)
            if state is None or state.disabled or total_rows <= 0:
                continue
            emitted = emitted_tokens[idx] if idx < len(emitted_tokens) else ()
            start_pos = start_positions[idx]
            # A re-prefill after eviction replaces the old context. A fresh request
            # may also start part way through the prompt on a prefix cache hit.
            if start_pos != state.ctx_len:
                state.k_ctx.clear()
                state.v_ctx.clear()
                state.last_token = None
            # Once the prompt has emitted its first token, only the committed
            # part of the verification window may enter the drafter's context.
            kept = total_rows if state.last_token is None else min(len(emitted), total_rows)
            if not kept:
                continue
            segments.append(features[row_start : row_start + kept])
            locations.append(torch.arange(start_pos, start_pos + kept, device=self._device))
            updates.append((state, start_pos, kept, emitted))

        if not updates:
            return
        # Project once per step, even when acceptance lengths differ between requests.
        ks, vs = self._draft.compute_context_kv(
            segments[0] if len(segments) == 1 else torch.cat(segments),
            locations[0] if len(locations) == 1 else torch.cat(locations),
        )
        offset = 0
        for state, start_pos, kept, emitted in updates:
            for cache, projected in ((state.k_ctx, ks), (state.v_ctx, vs)):
                for layer, values in enumerate(projected):
                    part = values[:, offset : offset + kept]
                    if layer < len(cache):
                        part = torch.cat((cache[layer], part), dim=1)
                    if self._context_cap > 0 and part.shape[1] > self._context_cap:
                        part = part[:, -self._context_cap :]
                    # A single-head view can already be contiguous and retain the whole batch.
                    if part.untyped_storage().nbytes() > part.numel() * part.element_size():
                        part = part.clone(memory_format=torch.contiguous_format)
                    if layer < len(cache):
                        cache[layer] = part
                    else:
                        cache.append(part)
            offset += kept
            state.ctx_len = start_pos + kept
            if emitted:
                state.last_token = emitted[-1]

    @torch.inference_mode()
    def propose_batch(
        self, request_ids: Sequence[RequestId], max_k: int
    ) -> dict[RequestId, Proposal]:
        """One shared embedding, draft forward, vocabulary projection and ID readback."""

        if (
            max_k <= 0
            or self._lookup is not None
            or self._confidence_threshold > 0
            or not isinstance(self._draft, _BatchedDraft)
        ):
            return {rid: self.propose(rid, max_k) for rid in request_ids}
        proposals = dict.fromkeys(request_ids, EMPTY_PROPOSAL)
        active: list[RequestId] = []
        inputs: list[list[int]] = []
        starts: list[int] = []
        contexts: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []
        for rid in request_ids:
            state = self._states.get(rid)
            if state is None or state.disabled or state.last_token is None or not state.k_ctx:
                continue
            active.append(rid)
            inputs.append([state.last_token] + [self._mask_token_id] * (self._block_size - 1))
            starts.append(state.ctx_len)
            contexts.append((state.k_ctx, state.v_ctx))
        lengths = [keys[0].shape[1] for keys, _ in contexts]
        if len(active) < 2 or len(active) * max(lengths) > 2 * sum(lengths):
            for rid in active:
                proposals[rid] = self.propose(rid, max_k)
            return proposals
        ids = torch.tensor(inputs, dtype=torch.int64, device=self._device)
        pos = torch.tensor(starts, device=self._device)[:, None] + torch.arange(
            self._block_size, device=self._device
        )
        hidden = self._draft.forward_blocks(self._embed(ids.flatten()), pos.flatten(), contexts)
        limit = min(max_k, self._block_size - 1)
        selected = hidden.view(len(active), self._block_size, -1)[:, 1 : 1 + limit].flatten(0, 1)
        picked = self._compute_logits(selected).argmax(-1).view(len(active), limit).cpu().numpy()
        for rid, row in zip(active, picked, strict=True):
            proposals[rid] = Proposal(
                tokens=tuple(map(int, row)), confidence=limit, source=self.name
            )
        return proposals

    def propose(self, request_id: RequestId, max_k: int) -> Proposal:
        if max_k <= 0:
            return EMPTY_PROPOSAL
        state = self._states.get(request_id)
        if state is None or state.disabled or state.last_token is None or not state.k_ctx:
            return EMPTY_PROPOSAL
        if self._lookup is not None:
            look = self._lookup.propose(request_id, max_k)
            if look.confidence >= self._lookup_override and look.tokens:
                return look

        block_tokens = [state.last_token, *([self._mask_token_id] * (self._block_size - 1))]
        blk_tensor = torch.tensor(block_tokens, dtype=torch.int64, device=self._device)
        positions = torch.arange(
            state.ctx_len,
            state.ctx_len + self._block_size,
            dtype=torch.int64,
            device=self._device,
        )
        with torch.inference_mode():
            hid = self._draft.forward_block(
                self._embed(blk_tensor), positions, state.k_ctx, state.v_ctx
            )
            logits = self._compute_logits(hid[1:])
            limit = min(max_k, int(logits.shape[0]))
            logits = logits[:limit]
            top_ids = torch.argmax(logits, dim=-1).cpu()
            draft_ids = tuple(int(top_ids[i].item()) for i in range(limit))

            if self._confidence_threshold > 0.0:
                probs_t = torch.softmax(logits.float(), dim=-1).max(dim=-1).values.cpu()
                probs = tuple(float(probs_t[i].item()) for i in range(limit))
                kept = _cut_by_confidence(probs, self._confidence_threshold)
                draft_ids = draft_ids[:kept]
                probs = probs[:kept]
                confidence = round(sum(probs))
            else:
                probs = ()
                confidence = len(draft_ids)

        if not draft_ids:
            return EMPTY_PROPOSAL
        return Proposal(
            tokens=draft_ids,
            confidence=confidence,
            source=self.name,
            probs=probs,
        )

    def on_commit(self, request_id: RequestId, tokens: Sequence[TokenId]) -> None:
        if self._lookup is not None:
            self._lookup.on_commit(request_id, tokens)

    def release(self, request_id: RequestId) -> None:
        self._states.pop(request_id, None)
        if self._lookup is not None:
            self._lookup.release(request_id)


def _cut_by_confidence(probs: Sequence[float], threshold: float) -> int:
    """Keep leading draft tokens whose cumulative max-prob product stays >= ``threshold``."""
    cum = 1.0
    kept = 0
    for idx, prob in enumerate(probs):
        cum *= prob
        if cum < threshold and idx > 0:
            break
        kept = idx + 1
    return kept
