"""Two-tier (GPU VRAM + Host RAM) byte ledger for SealKV Tiered long-context planning.

Accounts for per-layer staging, sentinel slots and the prefill chunk separately
from the logical amount of data transferred during one complete model step.

Importing this module does not import torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

from ayaka.kvcache.sealkv import (
    SEALKV_BLOCK_SIZE,
    SEALKV_SUPPORTED_HEAD_DIMS,
    SealKVSpec,
    sealkv_record_bytes,
)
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
    "TieredIndexLayout",
    "plan_sealkv_tiered_memory",
    "sealkv_tiered_entry_bytes",
    "sealkv_tiered_group_count",
    "sealkv_tiered_hot_slots",
]

type TieredIndexLayout = Literal["compact", "tail", "guard_box4"]

#: Eight 16-token SealKV blocks form one 128-token indexed cold group.
SEALKV_TIERED_GROUP_BLOCKS: Final[int] = 8
SEALKV_TIERED_GROUP_TOKENS: Final[int] = SEALKV_BLOCK_SIZE * SEALKV_TIERED_GROUP_BLOCKS  # 128

#: Minimum uncompressed hot tokens retained on GPU (128 sink + 256 recent = 384).
SEALKV_TIERED_MIN_HOT_TOKENS: Final[int] = 384

#: Reference ``head_dim=128`` compact GPU index entry size (center_k + anchor_k + meta = 144 B).
SEALKV_TIERED_INDEX_ENTRY_COMPACT: Final[int] = 144

#: Reference ``head_dim=128`` tail GPU index entry size (+ mean_v Q4 + r_v + eps_v = 224 B).
SEALKV_TIERED_INDEX_ENTRY_TAIL: Final[int] = 224

#: Reference ``head_dim=128`` Box4 + Tail GPU index entry size (+ UINT4 K half-width box = 288 B).
SEALKV_TIERED_INDEX_ENTRY_GUARD_BOX4: Final[int] = 288

#: Per-logical-page GPU directory + two signed int32 tables (16 + 4 + 4 = 24 B).
SEALKV_TIERED_DIRECTORY_BYTES_PER_PAGE: Final[int] = 24


def sealkv_tiered_entry_bytes(head_dim: int, layout: TieredIndexLayout = "guard_box4") -> int:
    """Return the 16-byte-aligned ABI size of one ``(layer, kv_head, slot)`` index entry.

    Scales linearly with ``head_dim`` (``Q = head_dim // 2``):
    - ``compact``: ``2Q + 16`` (80 / 144 / 208 / 272 B for ``d = 64 / 128 / 192 / 256``)
    - ``tail``: ``3Q + 32`` (128 / 224 / 320 / 416 B)
    - ``guard_box4``: ``4Q + 32`` (160 / 288 / 416 / 544 B)
    """
    if head_dim not in SEALKV_SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim={head_dim} not in {sorted(SEALKV_SUPPORTED_HEAD_DIMS)}")
    q = head_dim // 2
    if layout == "compact":
        return 2 * q + 16
    if layout == "tail":
        return 3 * q + 32
    if layout == "guard_box4":
        return 4 * q + 32
    raise ValueError(f"unknown index layout {layout!r}")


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
    index_entry_bytes: int | None = None,
    index_layout: TieredIndexLayout = "guard_box4",
    max_running: int = 1,
    chunk_tokens: int = 0,
    gpu_budget_bytes: int | None = None,
    host_budget_bytes: int | None = None,
    min_hot_tokens: int = SEALKV_TIERED_MIN_HOT_TOKENS,
) -> SealKVTieredPlan:
    """Compute exact two-tier GPU and Host RAM byte requirements for SealKV Tiered.

    Staging buffers are reused across layers and allocated for the full group
    budget, even when a short request will transfer fewer groups. When
    ``index_entry_bytes`` is omitted, it is derived from ``(spec.head_dim, index_layout)``
    so non-128 head dimensions (e.g. 64, 192, 256) match ``GroupIndexPool`` byte-for-byte.

    Raises:
        ValueError: If parameters are out of range or if explicit GPU/Host budgets cannot fit
            even the tiered layout plus worst-case staging/fallback reserves.
    """
    require_int(seq_len, "seq_len", minimum=1)
    require_int(group_budget, "group_budget", minimum=1)
    resolved_entry_bytes = (
        sealkv_tiered_entry_bytes(spec.head_dim, index_layout)
        if index_entry_bytes is None
        else index_entry_bytes
    )
    require_int(resolved_entry_bytes, "index_entry_bytes", minimum=16)
    require_int(max_running, "max_running", minimum=1)
    require_int(chunk_tokens, "chunk_tokens", minimum=0)
    if resolved_entry_bytes % 16 != 0:
        raise ValueError(f"index_entry_bytes must be a multiple of 16, got {resolved_entry_bytes}")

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
    slots = max(2, max_running * groups + 1)  # slot zero is the padding sentinel
    index_gpu_bytes = slots * spec.num_layers * spec.num_kv_heads * resolved_entry_bytes
    h2d_miss_bytes_per_step = min(groups, group_budget) * sealed_bytes_per_group
    # ActiveColdSlabStore reuses two single-layer slabs for the entire model.
    staging_gpu_bytes = 2 * max_running * group_budget * (sealed_bytes_per_group // spec.num_layers)
    directory_gpu_bytes = max_running * pages * SEALKV_TIERED_DIRECTORY_BYTES_PER_PAGE
    chunk_blocks = div_ceil(chunk_tokens, SEALKV_BLOCK_SIZE) if chunk_tokens > 0 else 0
    # Two raw chunk buffers (active prefill chunk + sealing scratch) when chunk_tokens > 0
    chunk_raw_gpu_bytes = chunk_blocks * SEALKV_BLOCK_SIZE * raw_bytes_per_token

    total_gpu_kv_bytes = hot_gpu_bytes + index_gpu_bytes + staging_gpu_bytes + directory_gpu_bytes
    total_gpu_bytes_with_chunk = total_gpu_kv_bytes + chunk_raw_gpu_bytes

    host_cold_bytes = slots * sealed_bytes_per_group
    host_pinned_bytes = staging_gpu_bytes
    total_host_bytes = host_cold_bytes + host_pinned_bytes

    full_bf16_bytes = max_running * pages * SEALKV_BLOCK_SIZE * raw_bytes_per_token
    full_sealed_gpu_bytes = hot_gpu_bytes + max_running * groups * sealed_bytes_per_group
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
    # Dense preference is advisory. An explicitly tiered engine still allocates RAM.
    if host_budget_bytes is not None:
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
        index_entry_bytes=resolved_entry_bytes,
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
