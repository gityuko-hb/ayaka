"""Multimodal vision feature caching and embedding splice helpers for ``ModelRunner``."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Final

from ayaka.core.errors import EngineError
from ayaka.core.types import ForwardMode

if TYPE_CHECKING:
    from collections import OrderedDict

    import torch

    from ayaka.core.multimodal import ImageInput
    from ayaka.execution.staged import ModelInputs
    from ayaka.models.base import CausalLM
    from ayaka.scheduler.step import StepInput

__all__ = ["prepare_multimodal_inputs"]

_MAX_VISION_CACHE: Final = 16


def prepare_multimodal_inputs(
    model: CausalLM,
    vision_cache: OrderedDict[str, torch.Tensor],
    step: StepInput,
    inputs: ModelInputs,
    device: torch.device,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    tuple[tuple[int, int], ...],
]:
    """Compute M-RoPE positions, cache vision features, and splice image embeddings for ``step``."""
    if not step.images:
        return None, None, None, ()
    mrope_pos, rope_offsets = model.multimodal_position_ids(
        step.prompt_lengths,
        step.image_spans,
        step.start_positions,
        step.rows_per_request,
        is_prefill=(step.mode is ForwardMode.PREFILL),
        device=device,
    )
    if step.mode is not ForwardMode.PREFILL:
        return None, mrope_pos, rope_offsets, ()

    missing: list[tuple[str, ImageInput]] = []
    seen: set[str] = set()
    for req_idx, (start, rows) in enumerate(
        zip(step.start_positions, step.rows_per_request, strict=True)
    ):
        for span in step.image_spans[req_idx]:
            if min(start + rows, span.token_offset + span.token_count) <= max(
                start, span.token_offset
            ):
                continue
            img = step.images[req_idx][span.image_index]
            digest = hashlib.sha256(img.data).hexdigest()
            if digest not in vision_cache and digest not in seen:
                seen.add(digest)
                missing.append((digest, img))

    if missing:
        encoded = model.encode_images([item[1] for item in missing])
        for (digest, _), feat in zip(missing, encoded, strict=True):
            vision_cache[digest] = feat
            vision_cache.move_to_end(digest)
            while len(vision_cache) > _MAX_VISION_CACHE:
                vision_cache.popitem(last=False)

    embeds = model.embed_input_ids(inputs.token_ids).clone()
    bidir_spans: list[tuple[int, int]] = []
    use_bidir = model.uses_bidirectional_vision()
    batch_offset = 0
    for req_idx, (start, rows) in enumerate(
        zip(step.start_positions, step.rows_per_request, strict=True)
    ):
        for span in step.image_spans[req_idx]:
            lo = max(start, span.token_offset)
            hi = min(start + rows, span.token_offset + span.token_count)
            if hi <= lo:
                continue
            img = step.images[req_idx][span.image_index]
            digest = hashlib.sha256(img.data).hexdigest()
            feat = vision_cache[digest]
            vision_cache.move_to_end(digest)
            if feat.shape[0] != span.token_count:
                raise EngineError(
                    f"vision feature length {feat.shape[0]} != span {span.token_count}"
                )
            row_lo = batch_offset + (lo - start)
            row_hi = batch_offset + (hi - start)
            feat_lo = lo - span.token_offset
            feat_hi = hi - span.token_offset
            embeds[row_lo:row_hi].copy_(feat[feat_lo:feat_hi].to(embeds.device, embeds.dtype))
            if use_bidir:
                bidir_spans.append((row_lo, row_hi))
        batch_offset += rows
    return embeds, mrope_pos, rope_offsets, tuple(bidir_spans)
