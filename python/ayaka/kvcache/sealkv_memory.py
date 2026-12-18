"""Account for the raw and startup buffers before sizing compressed SealKV storage."""

from __future__ import annotations

from dataclasses import dataclass

from ayaka.kvcache.sealkv import SEALKV_BLOCK_SIZE, SealKVSpec
from ayaka.utils.math_utils import div_ceil
from ayaka.utils.validation import require_int

__all__ = ["SealKVMemoryPlan", "plan_sealkv_memory"]


@dataclass(frozen=True, slots=True)
class SealKVMemoryPlan:
    """Sizes for the buffers sharing a single cache budget across all layers."""

    raw_blocks: int
    startup_blocks: int
    fixed_bytes: int
    sealed_blocks: int
    allocated_bytes: int


def plan_sealkv_memory(
    spec: SealKVSpec, *, budget_bytes: int, max_running: int, chunk_tokens: int
) -> SealKVMemoryPlan:
    """Reserve an uncapped raw ring and one padded startup pool.

    Each running request retains its sink, its tail and two in-flight blocks.
    The prefill token budget is shared across the batch. Reserve it once in the
    ring and once in the plain pool used for startup profiling. The rotation
    uses one shared float32 sign vector. The caller budgets other workspace
    separately and must leave room for at least one sealed block.
    """
    require_int(budget_bytes, "budget_bytes", minimum=0)
    require_int(max_running, "max_running", minimum=1)
    require_int(chunk_tokens, "chunk_tokens", minimum=1)
    chunk_blocks = div_ceil(chunk_tokens, SEALKV_BLOCK_SIZE)
    raw_blocks = max_running * (spec.sink_blocks + spec.window_blocks + 2) + chunk_blocks
    startup_blocks = 1 + chunk_blocks
    signs_bytes = spec.head_dim * 4
    fixed_bytes = (raw_blocks + startup_blocks) * spec.raw_bytes_per_block() + signs_bytes
    block_bytes = spec.sealed_bytes_per_block()
    sealed_blocks = (budget_bytes - fixed_bytes) // block_bytes
    if sealed_blocks < 1:
        raise ValueError(
            f"SealKV needs at least {fixed_bytes + block_bytes} bytes, got {budget_bytes}"
        )
    return SealKVMemoryPlan(
        raw_blocks=raw_blocks,
        startup_blocks=startup_blocks,
        fixed_bytes=fixed_bytes,
        sealed_blocks=sealed_blocks,
        allocated_bytes=fixed_bytes + sealed_blocks * block_bytes,
    )
