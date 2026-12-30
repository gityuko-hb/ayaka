"""Two-tier (GPU VRAM + Host RAM) byte ledger tests for SealKV Tiered."""

from __future__ import annotations

import math

import pytest

from ayaka.kvcache.sealkv import SEALKV_K4V2_CODEC, SealKVSpec, sealkv_record_bytes
from ayaka.kvcache.sealkv_host_tier import ActiveColdSlabStore
from ayaka.kvcache.sealkv_index import GroupIndexPool
from ayaka.kvcache.sealkv_tiered_memory import (
    SEALKV_TIERED_GROUP_TOKENS,
    SEALKV_TIERED_INDEX_ENTRY_COMPACT,
    SEALKV_TIERED_INDEX_ENTRY_GUARD_BOX4,
    SEALKV_TIERED_INDEX_ENTRY_TAIL,
    plan_sealkv_tiered_memory,
    sealkv_tiered_entry_bytes,
    sealkv_tiered_group_count,
    sealkv_tiered_hot_slots,
)
from ayaka.utils.dtypes import DType

pytestmark = pytest.mark.unit


def _qwen25_7b_spec(codec: str = SEALKV_K4V2_CODEC) -> SealKVSpec:
    return SealKVSpec(num_layers=28, num_kv_heads=4, head_dim=128, dtype=DType.BF16, codec=codec)


def _qwen3_4b_spec(codec: str = SEALKV_K4V2_CODEC) -> SealKVSpec:
    return SealKVSpec(num_layers=36, num_kv_heads=8, head_dim=128, dtype=DType.BF16, codec=codec)


def test_1m_qwen25_7b_accounts_for_allocated_slots_and_per_layer_staging() -> None:
    spec = _qwen25_7b_spec()
    plan_144 = plan_sealkv_tiered_memory(
        spec,
        seq_len=1_000_000,
        group_budget=64,
        index_entry_bytes=SEALKV_TIERED_INDEX_ENTRY_COMPACT,
    )
    plan_224 = plan_sealkv_tiered_memory(
        spec, seq_len=1_000_000, group_budget=64, index_entry_bytes=SEALKV_TIERED_INDEX_ENTRY_TAIL
    )
    plan_288 = plan_sealkv_tiered_memory(
        spec,
        seq_len=1_000_000,
        group_budget=64,
        index_entry_bytes=SEALKV_TIERED_INDEX_ENTRY_GUARD_BOX4,
    )

    assert plan_144.num_groups_per_req == 7809
    assert plan_144.hot_slots_per_req == 448
    assert plan_144.full_bf16_bytes == 57_344_000_000
    assert plan_144.host_cold_bytes == (999_552 + 128) * 12_320
    assert plan_144.full_sealed_gpu_bytes == plan_144.hot_gpu_bytes + 999_552 * 12_320
    assert plan_144.h2d_miss_bytes_per_step == 8192 * 12_320
    # Exact integer byte figures matching benchmarks/results/sealkv-v3/budget.py
    for plan, entry in [(plan_144, 144), (plan_224, 224), (plan_288, 288)]:
        assert plan.index_gpu_bytes == 7810 * 28 * 4 * entry
        assert plan.staging_gpu_bytes == 2 * 8192 * 12_320 // 28
        assert plan.total_gpu_kv_bytes == (
            448 * 57_344 + 7810 * 28 * 4 * entry + 2 * 8192 * 440 + 62_500 * 24
        )


@pytest.mark.parametrize(
    ("spec_fn", "layers", "heads"),
    [(_qwen25_7b_spec, 28, 4), (_qwen3_4b_spec, 36, 8)],
)
@pytest.mark.parametrize(
    "seq_len", [2048, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1_000_000, 1_010_000]
)
@pytest.mark.parametrize("budget", [16, 64, 256, 1024])
@pytest.mark.parametrize("entry_bytes", [144, 224])
def test_160_budget_combinations_cross_check(
    spec_fn: object,
    layers: int,
    heads: int,
    seq_len: int,
    budget: int,
    entry_bytes: int,
) -> None:
    """Cross-check all 160 (model x seq_len x B x entry_bytes) ledger combinations."""
    spec = _qwen25_7b_spec() if layers == 28 else _qwen3_4b_spec()
    plan = plan_sealkv_tiered_memory(
        spec, seq_len=seq_len, group_budget=budget, index_entry_bytes=entry_bytes
    )
    pages = math.ceil(seq_len / 16)
    groups = (seq_len - 384) // 128
    hot_slots = pages * 16 - groups * 128
    raw_per_tok = 4 * layers * heads * 128
    sealed_per_page = layers * heads * (sealkv_record_bytes(128, 4) + sealkv_record_bytes(128, 2))
    assert plan.num_pages_per_req == pages
    assert plan.num_groups_per_req == groups
    assert plan.hot_slots_per_req == hot_slots
    assert plan.hot_gpu_bytes == hot_slots * raw_per_tok
    slots = max(2, groups + 1)
    assert plan.index_gpu_bytes == slots * entry_bytes * layers * heads
    assert plan.host_cold_bytes == slots * 8 * sealed_per_page
    assert plan.staging_gpu_bytes == 2 * budget * 8 * sealed_per_page // layers
    assert plan.host_pinned_bytes == plan.staging_gpu_bytes
    assert plan.directory_gpu_bytes == pages * 24
    assert (
        plan.total_gpu_kv_bytes
        == plan.hot_gpu_bytes
        + plan.index_gpu_bytes
        + plan.staging_gpu_bytes
        + plan.directory_gpu_bytes
    )


def test_hot_slot_bounds_hold_for_every_sequence_length() -> None:
    for s in range(448, 4096):
        g = sealkv_tiered_group_count(s)
        hot = sealkv_tiered_hot_slots(s)
        assert 384 <= hot <= 512
        assert hot + g * SEALKV_TIERED_GROUP_TOKENS == 16 * math.ceil(s / 16)


def test_budget_enforcement_and_dense_gpu_preference() -> None:
    spec = _qwen25_7b_spec()
    # 24 GiB GPU budget fits dense K4/V2 (12.34 GB) + 2048-token chunk raw ring
    dense_plan = plan_sealkv_tiered_memory(
        spec,
        seq_len=1_000_000,
        chunk_tokens=2048,
        gpu_budget_bytes=24 * 10**9,
        host_budget_bytes=16 * 10**9,
    )
    assert dense_plan.prefer_dense_gpu is True
    with pytest.raises(ValueError, match="exceeding host budget"):
        plan_sealkv_tiered_memory(
            spec,
            seq_len=1_000_000,
            chunk_tokens=2048,
            gpu_budget_bytes=24 * 10**9,
            host_budget_bytes=10**9,
        )

    # 2 GB GPU budget needs host tier; rejects if host RAM is insufficient
    with pytest.raises(ValueError, match="exceeding host budget"):
        plan_sealkv_tiered_memory(
            spec,
            seq_len=1_000_000,
            chunk_tokens=2048,
            gpu_budget_bytes=2 * 10**9,
            host_budget_bytes=8 * 10**9,
        )

    # Rejects if GPU budget cannot fit even tiered hot + index + staging + chunk
    with pytest.raises(ValueError, match="exceeding GPU budget"):
        plan_sealkv_tiered_memory(
            spec,
            seq_len=1_000_000,
            chunk_tokens=2048,
            gpu_budget_bytes=100 * 10**6,
            host_budget_bytes=32 * 10**9,
        )


@pytest.mark.parametrize("head_dim", [64, 128, 192, 256])
@pytest.mark.parametrize("layout", ["compact", "tail", "guard_box4"])
def test_default_entry_bytes_scale_with_head_dim_and_match_allocations(
    head_dim: int,
    layout: str,
) -> None:
    pytest.importorskip("torch")
    spec = SealKVSpec(num_layers=6, num_kv_heads=2, head_dim=head_dim, dtype=DType.BF16)
    plan = plan_sealkv_tiered_memory(
        spec,
        seq_len=4480,
        group_budget=4,
        index_layout=layout,  # type: ignore[arg-type]
    )
    assert plan.index_entry_bytes == sealkv_tiered_entry_bytes(head_dim, layout)  # type: ignore[arg-type]
    slots = max(2, plan.num_groups_per_req + 1)
    idx = GroupIndexPool(spec, max_slots=slots, layout=layout, device="cpu")  # type: ignore[arg-type]
    store = ActiveColdSlabStore(
        spec,
        max_slots=slots,
        max_stage_groups=plan.group_budget,
        max_batch=1,
        device="cpu",
        pinned_staging=False,
    )
    stats = store.stats()
    assert plan.index_gpu_bytes == idx.nbytes
    assert plan.host_cold_bytes == stats.host_cold_bytes
    assert plan.staging_gpu_bytes == stats.gpu_staging_bytes
    assert plan.host_pinned_bytes == stats.host_pinned_bytes
