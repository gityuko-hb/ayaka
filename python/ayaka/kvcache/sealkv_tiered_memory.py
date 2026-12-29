"""Two-tier (GPU VRAM + Host RAM) byte ledger for SealKV Tiered long-context planning.

Mirrors the exact byte accounting verified against ``benchmarks/results/sealkv-v3/budget.py``
and extends it with engine-level prefill chunk buffers, pinned staging, fallback headroom,
and admission checks for sequences up to 1,010,000 tokens (Qwen2.5-7B-Instruct-1M).

Importing this module does not import torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from ayaka.kvcache.sealkv import SEALKV_BLOCK_SIZE, SealKVSpec, sealkv_record_bytes
from ayaka.utils.math_utils import div_ceil
from ayaka.utils.validation import require_int

__all__ = [
    "SEALKV_TIERED_DIRECTORY_BYTES_PER_PAGE",
    "SEALKV_TIERED_GROUP_BLOCKS",
    "SEALKV_TIERED_GROUP_TOKENS",
    "SEALKV_TIERED_INDEX_ENTRY_COMPACT",
    "SEALKV_TIERED_INDEX_ENTRY_GUARD_BOX4",
    "SEALKV_TIERED_INDEX_ENTRY_TAIL",
    "SEALKV_TIERED_MIN_HOT_TOKENS",
    "SealKVTieredPlan",
    "plan_sealkv_tiered_memory",
    "sealkv_tiered_group_count",
    "sealkv_tiered_hot_slots",
]

#: Eight 16-token SealKV blocks form one 128-token indexed cold group.
SEALKV_TIERED_GROUP_BLOCKS: Final[int] = 8
SEALKV_TIERED_GROUP_TOKENS: Final[int] = SEALKV_BLOCK_SIZE * SEALKV_TIERED_GROUP_BLOCKS  # 128

#: Minimum uncompressed hot tokens retained on GPU (128 sink + 256 recent = 384).
SEALKV_TIERED_MIN_HOT_TOKENS: Final[int] = 384

#: Compact GPU index entry size (center_k Q4 + anchor_k Q4 + radius + handle = 144 B).
SEALKV_TIERED_INDEX_ENTRY_COMPACT: Final[int] = 144

#: Tail-compensated GPU index entry size (+ mean_v Q4 + r_v + eps_v = 224 B).
SEALKV_TIERED_INDEX_ENTRY_TAIL: Final[int] = 224

#: Box4 + Tail GPU index entry size (+ conservative UINT4 K half-width box = 288 B).
SEALKV_TIERED_INDEX_ENTRY_GUARD_BOX4: Final[int] = 288

#: Per-logical-page GPU directory + two signed int32 tables (16 + 4 + 4 = 24 B).
SEALKV_TIERED_DIRECTORY_BYTES_PER_PAGE: Final[int] = 24


def sealkv_tiered_group_count(
    seq_len: int, *, min_hot_tokens: int = SEALKV_TIERED_MIN_HOT_TOKENS
) -> int:
    """Return number of complete 128-token cold groups for a sequence of ``seq_len`` tokens."""
    require_int(seq_len, "seq_len", minimum=1)
    require_int(min_hot_tokens, "min_hot_tokens", minimum=0)
    if seq_len <= min_hot_tokens:
        return 0
    return (seq_len - min_hot_tokens) // SEALKV_TIERED_GROUP_TOKENS


def sealkv_tiered_hot_slots(
    seq_len: int, *, min_hot_tokens: int = SEALKV_TIERED_MIN_HOT_TOKENS
) -> int:
    """Return aligned BF16/FP16 hot token slots on GPU (in ``[384, 512]`` when ``S >= 448``)."""
    require_int(seq_len, "seq_len", minimum=1)
    pages = div_ceil(seq_len, SEALKV_BLOCK_SIZE)
    groups = sealkv_tiered_group_count(seq_len, min_hot_tokens=min_hot_tokens)
    return pages * SEALKV_BLOCK_SIZE - groups * SEALKV_TIERED_GROUP_TOKENS


@dataclass(frozen=True, slots=True)
class SealKVTieredPlan:
    """Exact GPU VRAM and Host RAM byte breakdown for a SealKV Tiered cache."""

    seq_len: int
    max_running: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    group_budget: int
    index_entry_bytes: int
    num_pages_per_req: int
    num_groups_per_req: int
    hot_slots_per_req: int
    chunk_tokens: int
    # Per-tier GPU byte breakdown (strictly KV cache + staging + index + chunk raw ring)
    hot_gpu_bytes: int
    index_gpu_bytes: int
    staging_gpu_bytes: int
    directory_gpu_bytes: int
    chunk_raw_gpu_bytes: int
    total_gpu_kv_bytes: int
    total_gpu_bytes_with_chunk: int
    # Host RAM breakdown
    host_cold_bytes: int
    host_pinned_bytes: int
    total_host_bytes: int
    # Reference baselines & per-step transfer estimate
    full_bf16_bytes: int
    full_sealed_gpu_bytes: int
    h2d_miss_bytes_per_step: int
    prefer_dense_gpu: bool


def plan_sealkv_tiered_memory(
    spec: SealKVSpec,
    *,
    seq_len: int,
    group_budget: int = 64,
    index_entry_bytes: int = SEALKV_TIERED_INDEX_ENTRY_GUARD_BOX4,
    max_running: int = 1,
    chunk_tokens: int = 0,
    gpu_budget_bytes: int | None = None,
    host_budget_bytes: int | None = None,
    min_hot_tokens: int = SEALKV_TIERED_MIN_HOT_TOKENS,
) -> SealKVTieredPlan:
    """Compute exact two-tier GPU and Host RAM byte requirements for SealKV Tiered.

    When ``max_running == 1`` and ``chunk_tokens == 0``, ``total_gpu_kv_bytes`` and
    ``host_cold_bytes`` match ``benchmarks/results/sealkv-v3/budget.py`` byte-for-byte.

    Raises:
        ValueError: If parameters are out of range or if explicit GPU/Host budgets cannot fit
            even the tiered layout plus worst-case staging/fallback reserves.
    """
    require_int(seq_len, "seq_len", minimum=1)
    require_int(group_budget, "group_budget", minimum=1)
    require_int(index_entry_bytes, "index_entry_bytes", minimum=16)
    require_int(max_running, "max_running", minimum=1)
    require_int(chunk_tokens, "chunk_tokens", minimum=0)
    if index_entry_bytes % 16 != 0:
        raise ValueError(f"index_entry_bytes must be a multiple of 16, got {index_entry_bytes}")

    pages = div_ceil(seq_len, SEALKV_BLOCK_SIZE)
    groups = sealkv_tiered_group_count(seq_len, min_hot_tokens=min_hot_tokens)
    hot_slots = sealkv_tiered_hot_slots(seq_len, min_hot_tokens=min_hot_tokens)

    # Exact bytes per token / block across all layers and KV heads
    raw_bytes_per_token = spec.dtype.nbytes(2 * spec.num_layers * spec.num_kv_heads * spec.head_dim)
    k_rec = sealkv_record_bytes(spec.head_dim, spec.k_bits)
    v_rec = sealkv_record_bytes(spec.head_dim, spec.v_bits)
    sealed_bytes_per_block = spec.num_layers * spec.num_kv_heads * (k_rec + v_rec)
    sealed_bytes_per_group = SEALKV_TIERED_GROUP_BLOCKS * sealed_bytes_per_block

    hot_gpu_bytes = max_running * hot_slots * raw_bytes_per_token
    index_gpu_bytes = max_running * groups * spec.num_layers * spec.num_kv_heads * index_entry_bytes
    active_groups_per_step = min(groups, group_budget) if groups > 0 else group_budget
    h2d_miss_bytes_per_step = active_groups_per_step * sealed_bytes_per_group
    # Double-buffered Slab A + Slab B sized for worst-case active batch staging
    staging_gpu_bytes = 2 * max_running * h2d_miss_bytes_per_step
    directory_gpu_bytes = max_running * pages * SEALKV_TIERED_DIRECTORY_BYTES_PER_PAGE
    chunk_blocks = div_ceil(chunk_tokens, SEALKV_BLOCK_SIZE) if chunk_tokens > 0 else 0
    # Two raw chunk buffers (active prefill chunk + sealing scratch) when chunk_tokens > 0
    chunk_raw_gpu_bytes = chunk_blocks * SEALKV_BLOCK_SIZE * raw_bytes_per_token

    total_gpu_kv_bytes = hot_gpu_bytes + index_gpu_bytes + staging_gpu_bytes + directory_gpu_bytes
    total_gpu_bytes_with_chunk = total_gpu_kv_bytes + chunk_raw_gpu_bytes

    host_cold_bytes = max_running * groups * sealed_bytes_per_group
    # Two pinned staging buffers for overlapped H2D/D2H copy without pinning the entire cold store
    host_pinned_bytes = 2 * max_running * h2d_miss_bytes_per_step
    total_host_bytes = host_cold_bytes + host_pinned_bytes

    full_bf16_bytes = max_running * pages * SEALKV_BLOCK_SIZE * raw_bytes_per_token
    full_sealed_gpu_bytes = hot_gpu_bytes + host_cold_bytes
    prefer_dense_gpu = (
        gpu_budget_bytes is not None
        and full_sealed_gpu_bytes + chunk_raw_gpu_bytes <= gpu_budget_bytes
    )

    if gpu_budget_bytes is not None:
        require_int(gpu_budget_bytes, "gpu_budget_bytes", minimum=0)
        if total_gpu_bytes_with_chunk > gpu_budget_bytes:
            deficit = total_gpu_bytes_with_chunk - gpu_budget_bytes
            raise ValueError(
                f"SealKV Tiered GPU KV requires {total_gpu_bytes_with_chunk} bytes "
                f"(hot={hot_gpu_bytes}, index={index_gpu_bytes}, staging={staging_gpu_bytes}, "
                f"dir={directory_gpu_bytes}, chunk={chunk_raw_gpu_bytes}), exceeding GPU budget "
                f"{gpu_budget_bytes} by {deficit} bytes"
            )
    if host_budget_bytes is not None and not prefer_dense_gpu:
        require_int(host_budget_bytes, "host_budget_bytes", minimum=0)
        if total_host_bytes > host_budget_bytes:
            deficit = total_host_bytes - host_budget_bytes
            raise ValueError(
                f"SealKV Tiered cold host RAM requires {total_host_bytes} bytes "
                f"(cold={host_cold_bytes}, pinned={host_pinned_bytes}), exceeding host budget "
                f"{host_budget_bytes} by {deficit} bytes"
            )

    # Sanity guard against integer overflow on 32-bit page tables
    if pages > 0x7FFF_FFFF:
        raise ValueError(f"logical page count {pages} overflows int32 table")

    return SealKVTieredPlan(
        seq_len=seq_len,
        max_running=max_running,
        num_layers=spec.num_layers,
        num_kv_heads=spec.num_kv_heads,
        head_dim=spec.head_dim,
        group_budget=group_budget,
        index_entry_bytes=index_entry_bytes,
        num_pages_per_req=pages,
        num_groups_per_req=groups,
        hot_slots_per_req=hot_slots,
        chunk_tokens=chunk_tokens,
        hot_gpu_bytes=hot_gpu_bytes,
        index_gpu_bytes=index_gpu_bytes,
        staging_gpu_bytes=staging_gpu_bytes,
        directory_gpu_bytes=directory_gpu_bytes,
        chunk_raw_gpu_bytes=chunk_raw_gpu_bytes,
        total_gpu_kv_bytes=total_gpu_kv_bytes,
        total_gpu_bytes_with_chunk=total_gpu_bytes_with_chunk,
        host_cold_bytes=host_cold_bytes,
        host_pinned_bytes=host_pinned_bytes,
        total_host_bytes=total_host_bytes,
        full_bf16_bytes=full_bf16_bytes,
        full_sealed_gpu_bytes=full_sealed_gpu_bytes,
        h2d_miss_bytes_per_step=h2d_miss_bytes_per_step,
        prefer_dense_gpu=prefer_dense_gpu,
    )
