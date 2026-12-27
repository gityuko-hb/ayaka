"""Layer-Grouped Prefill for prompts exceeding VRAM KV capacity.

When ``prompt_tokens`` exceeds total VRAM KV block capacity (for example 128K-1M prefill on a
4-24 GB consumer GPU with FlashCore v2 NVMe paging), standard layer-by-layer chunked prefill
evicts early chunks' KV to NVMe and then reads them back on every subsequent chunk across every
layer (``O(chunks^2 * L)`` SSD readback thrashing).

Layer-Grouped Prefill partitions the ``L`` decoder layers into ``G`` contiguous groups such that
all KV blocks of the paged layers inside one group fit simultaneously in VRAM:

1. Stream all prompt chunks through group ``0`` (100% VRAM KV hits, zero SSD KV reads), stashing
   only the boundary activations ``(x, residual)`` into ONE pre-allocated host stash buffer via an
   async D2H stream (zero per-chunk ``cudaHostAlloc`` and zero blocking GPU sync per chunk).
2. Seal and spill group ``0`` KV blocks asynchronously to NVMe Arena and reclaim 100% of VRAM KV.
3. Stream boundary activations chunk-by-chunk through group ``1``, ..., ``G - 1``, applying the
   final RMSNorm after the last group.

Importing this module does not import torch.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from ayaka.utils.math_utils import div_ceil
from ayaka.utils.torch_utils import require_torch
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import Tensor

    from ayaka.layers.context import ForwardContext

__all__ = [
    "LayerGroup",
    "LayerGroupedPrefillPlan",
    "plan_layer_grouped_prefill",
    "run_layer_grouped_prefill",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LayerGroup:
    """One contiguous slice ``[start_layer, end_layer)`` of decoder layers."""

    group_idx: int
    start_layer: int
    end_layer: int
    paged_layers: tuple[int, ...]

    @property
    def num_layers(self) -> int:
        return self.end_layer - self.start_layer


@dataclass(frozen=True, slots=True)
class LayerGroupedPrefillPlan:
    """Partition of a model's layers into VRAM-fitting prefill groups."""

    num_layers: int
    prompt_tokens: int
    block_size: int
    groups: tuple[LayerGroup, ...]
    needs_grouping: bool

    @property
    def num_groups(self) -> int:
        return len(self.groups)


def plan_layer_grouped_prefill(
    num_layers: int,
    *,
    paged_layer_ids: Sequence[int],
    prompt_tokens: int,
    vram_kv_blocks_total: int,
    block_size: int = 16,
) -> LayerGroupedPrefillPlan:
    """Partition ``num_layers`` into the minimum number of groups whose KV fits in VRAM."""
    require_int(num_layers, "num_layers", minimum=1)
    require_int(prompt_tokens, "prompt_tokens", minimum=1)
    require_int(vram_kv_blocks_total, "vram_kv_blocks_total", minimum=1)
    require_int(block_size, "block_size", minimum=1)

    paged_sorted = tuple(sorted({int(lid) for lid in paged_layer_ids}))
    blocks_per_layer = div_ceil(prompt_tokens, block_size)
    max_paged_per_group = max(1, vram_kv_blocks_total // max(1, blocks_per_layer))

    if len(paged_sorted) <= max_paged_per_group:
        return LayerGroupedPrefillPlan(
            num_layers=num_layers,
            prompt_tokens=prompt_tokens,
            block_size=block_size,
            groups=(
                LayerGroup(
                    group_idx=0,
                    start_layer=0,
                    end_layer=num_layers,
                    paged_layers=paged_sorted,
                ),
            ),
            needs_grouping=False,
        )

    paged_set = frozenset(paged_sorted)
    groups: list[LayerGroup] = []
    cur_start = 0
    cur_paged: list[int] = []
    for lid in range(num_layers):
        if lid in paged_set:
            if len(cur_paged) >= max_paged_per_group:
                groups.append(
                    LayerGroup(
                        group_idx=len(groups),
                        start_layer=cur_start,
                        end_layer=lid,
                        paged_layers=tuple(cur_paged),
                    )
                )
                cur_start = lid
                cur_paged = []
            cur_paged.append(lid)
    if cur_start < num_layers:
        groups.append(
            LayerGroup(
                group_idx=len(groups),
                start_layer=cur_start,
                end_layer=num_layers,
                paged_layers=tuple(cur_paged),
            )
        )

    return LayerGroupedPrefillPlan(
        num_layers=num_layers,
        prompt_tokens=prompt_tokens,
        block_size=block_size,
        groups=tuple(groups),
        needs_grouping=len(groups) > 1,
    )


def run_layer_grouped_prefill(
    model: Any,
    token_ids: Tensor,
    *,
    chunk_size: int,
    plan: LayerGroupedPrefillPlan,
    make_context: Callable[[int, int, int], ForwardContext],
    on_group_start: Callable[[LayerGroup], None] | None = None,
    on_group_complete: Callable[[LayerGroup], None] | None = None,
    stash_on_host: bool = True,
    max_pinned_stash_mb: int = 512,
) -> Tensor:
    """Execute a prefill prompt group-by-group, stashing boundary activations between groups.

    Uses a single pre-allocated reusable host stash buffer (pinned when within
    ``max_pinned_stash_mb``, otherwise pageable host RAM to prevent OS pin OOM on 1M-token
    prompts) and a dedicated async CUDA copy stream with ``non_blocking=True`` so there is
    never a ``cudaHostAlloc`` or blocking GPU sync inside the per-chunk loop.

    Supports both standard ``(x, residual, ctx) -> (x, residual)`` decoder layers and
    Gemma4-style ``(x, layer_ple, ctx) -> x`` layers.
    """
    torch = require_torch(capability="sealkv")
    require_int(chunk_size, "chunk_size", minimum=1)
    require_int(max_pinned_stash_mb, "max_pinned_stash_mb", minimum=0)
    total_tokens = int(token_ids.shape[0])
    if total_tokens == 0:
        return model.embed_tokens(token_ids[:0])

    device = token_ids.device
    chunks: list[tuple[int, int]] = [
        (start, min(start + chunk_size, total_tokens))
        for start in range(0, total_tokens, chunk_size)
    ]

    use_host_stash = stash_on_host and plan.num_groups > 1 and device.type == "cuda"
    ple_fn: Callable[[Tensor, Tensor], Tensor | None] | None = getattr(
        model, "_per_layer_inputs", None
    )
    embed_scale = float(getattr(model, "_embed_scale", 1.0))
    is_single_stream_layer = ple_fn is not None

    # Pre-allocate ONE reusable host stash pair (zero per-chunk cudaHostAlloc!)
    host_x_buf: Tensor | None = None
    host_res_buf: Tensor | None = None
    has_stashed_res = False
    stash_stream: Any = None
    stash_done_event: Any = None
    chunk_ready_event: Any = None
    if use_host_stash:
        stash_stream = torch.cuda.Stream(device=device)
        stash_done_event = torch.cuda.Event()
        chunk_ready_event = torch.cuda.Event()

    dev_stashed_x: list[Tensor] = []
    dev_stashed_res: list[Tensor | None] = []
    final_outputs: list[Tensor] = []

    def _ensure_host_buffers(
        cur_x: Tensor | None,
        cur_res: Tensor | None,
        sample_x: Tensor,
        need_res: bool,
    ) -> tuple[Tensor, Tensor | None]:
        if cur_x is None:
            hidden_dim = int(sample_x.shape[-1])
            elem_bytes = int(sample_x.element_size())
            est_bytes = (2 if need_res else 1) * total_tokens * hidden_dim * elem_bytes
            pin = est_bytes <= max_pinned_stash_mb * 1024 * 1024
            if not pin:
                logger.warning(
                    "layer-grouped prefill stash (%.1f MiB) exceeds pinned budget (%d MiB); "
                    "falling back to pageable host RAM",
                    est_bytes / (1024.0 * 1024.0),
                    max_pinned_stash_mb,
                )
            cur_x = cast(
                "Tensor",
                torch.empty((total_tokens, hidden_dim), dtype=sample_x.dtype, pin_memory=pin),
            )
            if need_res:
                cur_res = cast(
                    "Tensor",
                    torch.empty((total_tokens, hidden_dim), dtype=sample_x.dtype, pin_memory=pin),
                )
        elif need_res and cur_res is None:
            hidden_dim = int(sample_x.shape[-1])
            pin = bool(cur_x.is_pinned())
            cur_res = cast(
                "Tensor",
                torch.empty((total_tokens, hidden_dim), dtype=sample_x.dtype, pin_memory=pin),
            )
        return cur_x, cur_res

    for g_idx, group in enumerate(plan.groups):
        if on_group_start is not None:
            on_group_start(group)

        is_first = g_idx == 0
        is_last = g_idx == plan.num_groups - 1
        next_dev_x: list[Tensor] = []
        next_dev_res: list[Tensor | None] = []

        # Wait for the previous group's async D2H stash transfers before reading them back
        if use_host_stash and not is_first and stash_done_event is not None:
            torch.cuda.current_stream(device).wait_event(stash_done_event)

        for c_idx, (c_start, c_end) in enumerate(chunks):
            ctx = make_context(g_idx, c_start, c_end)
            chunk_toks = token_ids[c_start:c_end]
            ple: Tensor | None = None
            x: Tensor
            residual: Tensor | None
            if is_first:
                x = (
                    ctx.input_embeds
                    if ctx.input_embeds is not None
                    else model.embed_tokens(chunk_toks) * embed_scale
                )
                residual = None
            elif use_host_stash:
                if host_x_buf is None:
                    raise RuntimeError("layer-grouped prefill host stash buffer was not allocated")
                x = host_x_buf[c_start:c_end].to(device=device, non_blocking=True)
                residual = (
                    host_res_buf[c_start:c_end].to(device=device, non_blocking=True)
                    if (has_stashed_res and host_res_buf is not None)
                    else None
                )
            else:
                x = dev_stashed_x[c_idx]
                residual = dev_stashed_res[c_idx]

            if is_single_stream_layer and ple_fn is not None:
                ple = ple_fn(chunk_toks, x)

            on_layer_end: Callable[[int, Tensor, Tensor | None], None] | None = getattr(
                ctx, "on_layer_end", None
            )
            for layer_idx in range(group.start_layer, group.end_layer):
                layer = model.layers[layer_idx]
                if is_single_stream_layer:
                    layer_ple = ple[:, layer_idx, :] if ple is not None else None
                    x = cast("Tensor", layer(x, layer_ple, ctx))
                    residual = None
                else:
                    x, residual = cast("tuple[Tensor, Tensor | None]", layer(x, residual, ctx))
                if on_layer_end is not None:
                    on_layer_end(layer_idx, x, residual)

            if is_last:
                if residual is None:
                    x = model.norm(x)
                else:
                    model.norm.fused_add(x, residual)
                final_outputs.append(x)
            elif use_host_stash:
                host_x_buf, host_res_buf = _ensure_host_buffers(
                    host_x_buf, host_res_buf, x, residual is not None
                )
                if stash_stream is None or chunk_ready_event is None:
                    raise RuntimeError("layer-grouped prefill host stash stream unavailable")
                main_stream = torch.cuda.current_stream(device)
                chunk_ready_event.record(main_stream)
                stash_stream.wait_event(chunk_ready_event)
                with torch.cuda.stream(stash_stream):
                    host_x_buf[c_start:c_end].copy_(x, non_blocking=True)
                    x.record_stream(stash_stream)
                    if residual is not None and host_res_buf is not None:
                        host_res_buf[c_start:c_end].copy_(residual, non_blocking=True)
                        residual.record_stream(stash_stream)
                        has_stashed_res = True
                    else:
                        has_stashed_res = False
            else:
                next_dev_x.append(x.detach())
                if residual is not None:
                    next_dev_res.append(residual.detach())
                else:
                    next_dev_res.append(None)

        if (
            use_host_stash
            and not is_last
            and stash_stream is not None
            and stash_done_event is not None
        ):
            stash_done_event.record(stash_stream)
        elif not use_host_stash:
            dev_stashed_x = next_dev_x
            dev_stashed_res = next_dev_res

        if on_group_complete is not None:
            if use_host_stash and not is_last and stash_done_event is not None:
                torch.cuda.current_stream(device).wait_event(stash_done_event)
            on_group_complete(group)

    if not final_outputs:
        return model.embed_tokens(token_ids[:0])
    return torch.cat(final_outputs, dim=0)
