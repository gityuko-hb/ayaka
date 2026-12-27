"""Layer-Grouped Prefill for prompts exceeding VRAM KV capacity.

When ``prompt_tokens`` exceeds total VRAM KV block capacity (for example 128K-1M prefill on a
4-24 GB consumer GPU with FlashCore v2 NVMe paging), standard layer-by-layer chunked prefill
evicts early chunks' KV to NVMe and then reads them back on every subsequent chunk across every
layer (``O(chunks^2 * L)`` SSD readback thrashing).

Layer-Grouped Prefill partitions the ``L`` decoder layers into ``G`` contiguous groups such that
all KV blocks of the paged layers inside one group fit simultaneously in VRAM:

1. Stream all prompt chunks through group ``0`` (100% VRAM KV hits, zero SSD KV reads), stashing
   only the boundary activations ``(x, residual)`` in host memory.
2. Seal and spill group ``0`` KV blocks asynchronously to NVMe Arena and reclaim 100% of VRAM KV.
3. Stream boundary activations chunk-by-chunk through group ``1``, ..., ``G - 1``, applying the
   final RMSNorm after the last group.

Importing this module does not import torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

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
) -> Tensor:
    """Execute a prefill prompt group-by-group, stashing boundary ``(x, residual)`` between groups.

    Args:
        model: CausalLM exposing ``embed_tokens``, ``layers`` (each taking ``(x, residual, ctx)``),
            and final ``norm`` (with ``fused_add``).
        token_ids: 1-D ``[prompt_tokens]`` token id tensor on the model's device.
        chunk_size: Maximum tokens processed per chunk within each layer group.
        plan: Partition returned by :func:`plan_layer_grouped_prefill`.
        make_context: Callback ``(group_idx, start_pos, end_pos) -> ForwardContext`` building
            attention & KV metadata for the active chunk within ``group_idx``.
        on_group_start: Optional hook invoked before running chunks of ``group``.
        on_group_complete: Optional hook invoked after all chunks finish ``group`` (e.g. seal and
            spill group KV blocks to NVMe Arena and reclaim VRAM KV for the next group).
        stash_on_host: When ``True`` and ``plan.num_groups > 1``, store inter-group boundary
            activations in pinned/CPU host memory so GPU VRAM is freed for KV cache.

    Returns:
        Final normalized hidden states ``[prompt_tokens, hidden_size]`` on ``token_ids.device``,
        mathematically equivalent to standard chunked prefill.
    """
    torch = require_torch(capability="sealkv")
    require_int(chunk_size, "chunk_size", minimum=1)
    total_tokens = int(token_ids.shape[0])
    device = token_ids.device
    chunks: list[tuple[int, int]] = [
        (start, min(start + chunk_size, total_tokens))
        for start in range(0, total_tokens, chunk_size)
    ]

    stashed_x: list[Tensor] = []
    stashed_res: list[Tensor | None] = []
    final_outputs: list[Tensor] = []
    use_host_stash = stash_on_host and plan.num_groups > 1 and device.type == "cuda"

    for g_idx, group in enumerate(plan.groups):
        if on_group_start is not None:
            on_group_start(group)

        is_first = g_idx == 0
        is_last = g_idx == plan.num_groups - 1
        next_x: list[Tensor] = []
        next_res: list[Tensor | None] = []

        for c_idx, (c_start, c_end) in enumerate(chunks):
            ctx = make_context(g_idx, c_start, c_end)
            if is_first:
                x: Tensor = (
                    ctx.input_embeds
                    if ctx.input_embeds is not None
                    else model.embed_tokens(token_ids[c_start:c_end])
                )
                residual: Tensor | None = None
            else:
                x = stashed_x[c_idx].to(device=device, non_blocking=True)
                prev_r = stashed_res[c_idx]
                residual = (
                    prev_r.to(device=device, non_blocking=True) if prev_r is not None else None
                )

            on_layer_end: Callable[[int, Tensor, Tensor | None], None] | None = getattr(
                ctx, "on_layer_end", None
            )
            for layer_idx in range(group.start_layer, group.end_layer):
                x, residual = model.layers[layer_idx](x, residual, ctx)
                if on_layer_end is not None:
                    on_layer_end(layer_idx, x, residual)

            if is_last:
                if residual is None:
                    x = model.norm(x)
                else:
                    model.norm.fused_add(x, residual)
                final_outputs.append(x)
            else:
                if use_host_stash:
                    hx = torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
                    hx.copy_(x, non_blocking=False)
                    next_x.append(hx)
                    if residual is not None:
                        hr = torch.empty(residual.shape, dtype=residual.dtype, pin_memory=True)
                        hr.copy_(residual, non_blocking=False)
                        next_res.append(hr)
                    else:
                        next_res.append(None)
                else:
                    next_x.append(x.detach())
                    next_res.append(residual.detach() if residual is not None else None)

        stashed_x = next_x
        stashed_res = next_res

        if on_group_complete is not None:
            on_group_complete(group)

    if not final_outputs:
        return model.embed_tokens(token_ids[:0])
    return torch.cat(final_outputs, dim=0)
