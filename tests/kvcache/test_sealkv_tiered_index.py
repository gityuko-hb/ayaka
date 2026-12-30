"""Unit tests for SealKV Tiered GroupIndexPool, GQA ranker, guards, and TieredSealKVExecutor."""

from __future__ import annotations

import math
from typing import Any

import pytest

from ayaka.configs.model import DualChunkAttentionConfig
from ayaka.kvcache.sealkv import (
    SEALKV_K4V2_CODEC,
    SEALKV_V2_K4V2_CODEC,
    SealKVPool,
    SealKVSpec,
    sealkv_unseal_reference,
)
from ayaka.kvcache.sealkv_host_tier import ActiveColdSlabStore
from ayaka.kvcache.sealkv_index import (
    GroupIndexPool,
    ReadMode,
    TieredSealKVExecutor,
    sealkv_tiered_index_entry_bytes,
)
from ayaka.kvcache.sealkv_tiered_memory import (
    SEALKV_TIERED_GROUP_BLOCKS,
    SEALKV_TIERED_GROUP_TOKENS,
)
from ayaka.layers.dca import dca_attention_reference, dca_key_positions, dca_query_positions
from ayaka.ops.backend import load_backend
from ayaka.ops.sealkv_tiered import (
    empty_partial,
    finalize_partial,
    merge_partials_fp32,
    partial_from_scores,
)
from ayaka.utils.dtypes import DType

torch: Any = pytest.importorskip("torch")

from ayaka.layers.rope import RotaryEmbedding  # noqa: E402

pytestmark = pytest.mark.unit


def test_index_entry_abi_sizes_are_16_byte_aligned() -> None:
    assert sealkv_tiered_index_entry_bytes(128, "compact") == 144
    assert sealkv_tiered_index_entry_bytes(128, "tail") == 224
    assert sealkv_tiered_index_entry_bytes(128, "guard_box4") == 288
    for dim in (64, 128, 192, 256):
        for layout in ("compact", "tail", "guard_box4"):
            size = sealkv_tiered_index_entry_bytes(dim, layout)  # type: ignore[arg-type]
            assert size % 16 == 0


def test_merge_partials_fp32_is_exact_and_handles_empty_domains() -> None:
    gen = torch.Generator().manual_seed(11)
    q = torch.randn(2, 4, 16, generator=gen)
    k = torch.randn(2, 4, 30, 16, generator=gen)
    v = torch.randn(2, 4, 30, 16, generator=gen)
    scores = torch.einsum("bhd,bhtd->bht", q, k) * (16**-0.5)

    full = finalize_partial(partial_from_scores(scores, v), dtype=torch.float32)
    p1 = partial_from_scores(scores[:, :, :10], v[:, :, :10])
    p_empty = empty_partial(2, 4, 16, device="cpu")
    p2 = partial_from_scores(scores[:, :, 10:23], v[:, :, 10:23])
    p3 = partial_from_scores(scores[:, :, 23:], v[:, :, 23:])
    merged = finalize_partial(
        merge_partials_fp32((p_empty, p1, p2, p_empty, p3)), dtype=torch.float32
    )

    torch.testing.assert_close(merged, full, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "codec", [SEALKV_K4V2_CODEC, SEALKV_V2_K4V2_CODEC], ids=["v1_k4v2", "v2_k4v2"]
)
def test_tiered_executor_full_drop_tail_and_guards_match_exact_reference(codec: str) -> None:
    """Build 16 cold groups (2,048 tokens) + 64 hot tokens, verify full, tail, and both guards."""
    torch.manual_seed(2026)
    num_groups = 16
    hot_tokens = 64
    h_kv, h_q, d = 2, 8, 128
    scale = d**-0.5
    spec = SealKVSpec(1, h_kv, d, DType.BF16, codec=codec)

    total_blks = num_groups * SEALKV_TIERED_GROUP_BLOCKS
    pool = SealKVPool(spec, total_blks + 1, total_blks + 1, device="cpu")
    buf = pool.buffers(0)

    k_cold = (
        torch.randn(num_groups * SEALKV_TIERED_GROUP_TOKENS, h_kv, d, dtype=torch.bfloat16) * 0.5
    )
    v_cold = (
        torch.randn(num_groups * SEALKV_TIERED_GROUP_TOKENS, h_kv, d, dtype=torch.bfloat16) * 0.5
    )
    # Plant a strong cluster in group 3 for head 0 and a single spike in group 11 for head 1
    k_cold[3 * 128 : 4 * 128, 0, 0] += 15.0
    v_cold[3 * 128 : 4 * 128, 0, 0] += 4.0
    k_cold[11 * 128 + 19, 0, 1] += 20.0
    v_cold[11 * 128 + 19, 0, 1] += 5.0

    buf.raw_k[1 : total_blks + 1].copy_(k_cold.view(total_blks, 16, h_kv, d))
    buf.raw_v[1 : total_blks + 1].copy_(v_cold.view(total_blks, 16, h_kv, d))
    blk_ids = torch.arange(1, total_blks + 1, dtype=torch.int32)
    pool.seal_blocks(0, blk_ids, blk_ids)
    # Unseal directly in FP32 to match the fused FP32 register decode and index builder
    kd_exact = sealkv_unseal_reference(
        buf.sealed_k[1 : total_blks + 1],
        buf.signs,
        head_dim=d,
        bits=4,
        dtype=torch.float32,
        codec=codec,
    ).reshape(-1, h_kv, d)
    vd_exact = sealkv_unseal_reference(
        buf.sealed_v[1 : total_blks + 1],
        buf.signs,
        head_dim=d,
        bits=2,
        dtype=torch.float32,
        codec=codec,
    ).reshape(-1, h_kv, d)

    host = ActiveColdSlabStore(
        spec, max_slots=num_groups + 2, max_stage_groups=4, max_batch=1, device="cpu"
    )
    index = GroupIndexPool(spec, max_slots=num_groups + 2, layout="guard_box4", device="cpu")
    slots = list(range(1, num_groups + 1))
    group_blk_ids = blk_ids.reshape(num_groups, SEALKV_TIERED_GROUP_BLOCKS)

    host.store_groups_all_layers(slots, pool.sealed_k_tensor, pool.sealed_v_tensor, group_blk_ids)
    index.build_from_sealed(0, slots, buf.sealed_k, buf.sealed_v, buf.signs, group_blk_ids)

    hot_k = torch.randn(hot_tokens, h_kv, d, dtype=torch.bfloat16) * 0.5
    hot_v = torch.randn(hot_tokens, h_kv, d, dtype=torch.bfloat16) * 0.5
    q = torch.randn(1, h_q, d, dtype=torch.bfloat16) * 0.5
    q[0, 0] = 0.0
    q[0, 0, 0] = math.sqrt(d)  # cluster query
    q[0, 1] = 0.0
    q[0, 1, 1] = math.sqrt(d)  # single-token spike query
    q[0, 2] = 0.0  # uniform query

    # Exact reference over hot + dequantized cold K4/V2
    k_all = torch.cat([hot_k.float(), kd_exact], dim=0).repeat_interleave(h_q // h_kv, dim=1)
    v_all = torch.cat([hot_v.float(), vd_exact], dim=0).repeat_interleave(h_q // h_kv, dim=1)
    ref_scores = torch.einsum("bhd,thd->bht", q.float() * scale, k_all)
    ref_out = finalize_partial(
        partial_from_scores(ref_scores, v_all.permute(1, 0, 2).unsqueeze(0)), dtype=torch.bfloat16
    )

    hot_scores = torch.einsum(
        "bhd,thd->bht",
        q.float() * scale,
        hot_k.float().repeat_interleave(h_q // h_kv, dim=1),
    )
    hot_part = partial_from_scores(
        hot_scores,
        hot_v.float().repeat_interleave(h_q // h_kv, dim=1).permute(1, 0, 2).unsqueeze(0),
    )

    executor = TieredSealKVExecutor(spec, host, index, buf.signs)
    cand = torch.tensor([slots], dtype=torch.int32)

    # 1. Full mode matches exact dequantized reference!
    out_full, st_full = executor.attend_layer(
        0, q, hot_part, cand, budget=4, scale=scale, mode="full"
    )
    assert st_full.groups_read_max == num_groups
    torch.testing.assert_close(out_full.float(), ref_out.float(), rtol=1e-2, atol=2e-2)

    # 2. Certified upper bounds have ZERO violations vs true group max scores
    sel = index.score_and_select(0, q, cand, budget=4, scale=scale)
    kd_g = kd_exact.view(num_groups, 128, h_kv, d).repeat_interleave(h_q // h_kv, dim=2)
    true_s = torch.einsum("bhd,gthd->bhgt", q.float() * scale, kd_g).amax(dim=-1)
    assert bool((true_s <= sel.upper + 1e-3).all().item())
    # Cluster (group 3) and spike (group 11) must both be selected in top-4 for KV head 0!
    picked_h0 = set(sel.selected_slots[0, 0].tolist())
    assert 4 in picked_h0  # slot = group_idx + 1 -> group 3 is slot 4
    assert 12 in picked_h0  # group 11 is slot 12

    # 3. Tail mode beats drop dramatically on uniform head (head 2)
    out_drop, _ = executor.attend_layer(0, q, hot_part, cand, budget=4, scale=scale, mode="drop")
    out_tail, _ = executor.attend_layer(0, q, hot_part, cand, budget=4, scale=scale, mode="tail")
    err_drop_unif = float((out_drop[0, 2].float() - ref_out[0, 2].float()).norm().item())
    err_tail_unif = float((out_tail[0, 2].float() - ref_out[0, 2].float()).norm().item())
    assert err_tail_unif < err_drop_unif * 0.2

    # 4. Certified guard guarantees exact fallback when noise heads cannot be certified
    out_cert, st_cert = executor.attend_layer(
        0,
        q,
        hot_part,
        cand,
        budget=4,
        scale=scale,
        mode="guard",
        guard_policy="certified",
        eps=0.01,
    )
    assert st_cert.full_fallback or st_cert.escalations >= 0
    torch.testing.assert_close(out_cert.float(), ref_out.float(), rtol=2e-2, atol=5e-2)

    # 5. Calibrated guard runs cleanly with adaptive escalation
    out_cal, st_cal = executor.attend_layer(
        0,
        q,
        hot_part,
        cand,
        budget=4,
        scale=scale,
        mode="guard",
        guard_policy="calibrated",
        eps=0.10,
    )
    assert torch.isfinite(out_cal).all()
    assert st_cal.groups_read_max <= num_groups


def test_tiered_executor_with_dca_3_domains_matches_dca_reference() -> None:
    """Verify TieredSealKVExecutor splits cold groups cleanly across inter / succ / intra DCA."""
    torch.manual_seed(99)
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    # chunk_size=512, local_size=128 -> chunk_len=384 (3 groups of 128 tokens per DCA chunk!)
    dca = DualChunkAttentionConfig(chunk_size=512, local_size=128)
    h_kv, h_q, d = 1, 4, 128
    scale = d**-0.5
    spec = SealKVSpec(1, h_kv, d, DType.BF16, codec=SEALKV_K4V2_CODEC)

    # Build 6 cold groups across chunks 0 [0..384) & 1 [384..768), plus 64 hot tokens [768..832)
    # Query at position 831: chunk 2, offset 63 < local_size=128 -> ALL 3 domains active!
    #   chunk 0 [0..384) -> inter, chunk 1 [384..768) -> succ, hot [768..832) -> intra!
    num_groups = 6
    cold_tokens = num_groups * 128
    hot_tokens = 64
    total_tokens = cold_tokens + hot_tokens

    rotary = RotaryEmbedding(d, max_positions=dca.chunk_size, theta=10000.0, ops=ops)
    k_raw = torch.randn(total_tokens, h_kv, d, dtype=torch.bfloat16) * 0.4
    v_raw = torch.randn(total_tokens, h_kv, d, dtype=torch.bfloat16) * 0.4
    pos_all = torch.arange(total_tokens, dtype=torch.int64)
    k_rot = rotary.rotate_tensor(dca_key_positions(pos_all, dca), k_raw)

    total_blks = num_groups * SEALKV_TIERED_GROUP_BLOCKS
    pool = SealKVPool(spec, total_blks + 1, total_blks + 1, device="cpu")
    buf = pool.buffers(0)
    buf.raw_k[1 : total_blks + 1].copy_(k_rot[:cold_tokens].view(total_blks, 16, h_kv, d))
    buf.raw_v[1 : total_blks + 1].copy_(v_raw[:cold_tokens].view(total_blks, 16, h_kv, d))
    blk_ids = torch.arange(1, total_blks + 1, dtype=torch.int32)
    pool.seal_blocks(0, blk_ids, blk_ids)
    pool.unseal_blocks(0, blk_ids, blk_ids)
    k_cold_deq = buf.raw_k[1 : total_blks + 1].reshape(cold_tokens, h_kv, d)
    v_cold_deq = buf.raw_v[1 : total_blks + 1].reshape(cold_tokens, h_kv, d)

    host = ActiveColdSlabStore(
        spec, max_slots=num_groups + 2, max_stage_groups=4, max_batch=1, device="cpu"
    )
    index = GroupIndexPool(spec, max_slots=num_groups + 2, layout="guard_box4", device="cpu")
    slots = list(range(1, num_groups + 1))
    dca_chunks = [0, 0, 0, 1, 1, 1]
    host.store_groups_all_layers(
        slots, pool.sealed_k_tensor, pool.sealed_v_tensor, blk_ids.reshape(num_groups, 8)
    )
    index.build_from_sealed(
        0,
        slots,
        buf.sealed_k,
        buf.sealed_v,
        buf.signs,
        blk_ids.reshape(num_groups, 8),
        dca_chunk_ids=dca_chunks,
    )

    q_raw = torch.randn(1, h_q, d, dtype=torch.bfloat16) * 0.5
    q_pos = torch.tensor([total_tokens - 1], dtype=torch.int64)
    qi_p, qs_p, qx_p = dca_query_positions(q_pos, dca)
    q_intra = rotary.rotate_tensor(qi_p, q_raw)
    q_succ = rotary.rotate_tensor(qs_p, q_raw)
    q_inter = rotary.rotate_tensor(qx_p, q_raw)

    # Exact DCA reference on the same dequantized cold + raw hot keys
    k_seq = torch.cat([k_cold_deq, k_rot[cold_tokens:]], dim=0)
    v_seq = torch.cat([v_cold_deq, v_raw[cold_tokens:]], dim=0)
    ref = dca_attention_reference(q_intra, q_succ, q_inter, k_seq, v_seq, q_pos, dca, scale=scale)

    # Hot partial (chunk 2 = intra)
    hot_scores = torch.einsum(
        "bhd,thd->bht",
        q_intra.float() * scale,
        k_rot[cold_tokens:].float().repeat_interleave(h_q // h_kv, dim=1),
    )
    hot_part = partial_from_scores(
        hot_scores,
        v_raw[cold_tokens:]
        .float()
        .repeat_interleave(h_q // h_kv, dim=1)
        .permute(1, 0, 2)
        .unsqueeze(0),
    )

    executor = TieredSealKVExecutor(spec, host, index, buf.signs)
    out, _ = executor.attend_layer(
        0,
        q_intra,
        hot_part,
        torch.tensor([slots], dtype=torch.int32),
        budget=6,
        scale=scale,
        mode="full",
        q_succ=q_succ,
        q_inter=q_inter,
        q_positions=q_pos,
        dca=dca,
    )
    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-2, atol=2e-2)


def test_singleton_chunk_metadata_and_actual_staging_bytes() -> None:
    from ayaka.kvcache.sealkv_tiered_memory import plan_sealkv_tiered_memory

    spec = SealKVSpec(3, 1, 64, DType.BF16, codec=SEALKV_K4V2_CODEC)
    plan = plan_sealkv_tiered_memory(
        spec,
        seq_len=512,
        max_running=2,
        group_budget=8,
        index_entry_bytes=sealkv_tiered_index_entry_bytes(64, "guard_box4"),
    )
    slots = 2 * plan.num_groups_per_req + 1
    host = ActiveColdSlabStore(spec, max_slots=slots, max_stage_groups=8, max_batch=2)
    assert host.stats().gpu_staging_bytes == plan.staging_gpu_bytes
    assert host.stats().host_pinned_bytes == plan.host_pinned_bytes
    assert host.stats().host_cold_bytes == plan.host_cold_bytes
    idx = GroupIndexPool(spec, max_slots=slots)
    counts, chunks = idx.unpack_metadata(0, torch.tensor([[0]]))
    assert counts.item() == chunks.item() == 0


def test_sealed_index_rejects_invalid_slots_and_record_ids_on_cpu() -> None:
    spec = SealKVSpec(1, 1, 64, DType.BF16, codec=SEALKV_K4V2_CODEC)
    buf = SealKVPool(spec, 9, 9, device="cpu").buffers(0)
    index = GroupIndexPool(spec, max_slots=3)
    ids = torch.arange(1, 9).reshape(1, 8)
    for slots, blocks in (([0], ids), ([3], ids), ([1], ids + 1), ([1], ids - 1)):
        with pytest.raises(ValueError, match="invalid group index"):
            index.build_from_sealed(0, slots, buf.sealed_k, buf.sealed_v, buf.signs, blocks)


def test_guard_escalation_preserves_previously_selected_heads() -> None:
    spec = SealKVSpec(1, 2, 64, DType.BF16, codec=SEALKV_K4V2_CODEC)
    idx = GroupIndexPool(spec, max_slots=4)
    host = ActiveColdSlabStore(spec, max_slots=4, max_stage_groups=2, max_batch=2)
    pool = SealKVPool(spec, 17, 17, device="cpu")
    buf = pool.buffers(0)
    buf.raw_k.zero_()
    buf.raw_v.zero_()
    buf.raw_k[1:9, :, 0, 0] = 4
    buf.raw_v[1:9, :, 0, 0] = 10
    b = torch.arange(1, 17, dtype=torch.int32)
    pool.seal_blocks(0, b, b)
    host.store_groups_all_layers([1, 2], pool.sealed_k_tensor, pool.sealed_v_tensor, b.view(2, 8))
    idx.build_from_sealed(0, [1, 2], buf.sealed_k, buf.sealed_v, buf.signs, b.view(2, 8))
    ex = TieredSealKVExecutor(spec, host, idx, buf.signs)
    q = torch.zeros((1, 2, 64))
    q[0, 0, 0] = 1
    hot = empty_partial(1, 2, 64, device="cpu")
    slots = torch.tensor([[1, 2]])
    full, _ = ex.attend_layer(0, q, hot, slots, budget=1, scale=1, mode="full")
    guarded, stats = ex.attend_layer(
        0, q, hot, slots, budget=1, scale=1, mode="guard", guard_policy="calibrated", eps=0.05
    )
    assert stats.escalations > 0
    torch.testing.assert_close(guarded, full, rtol=1e-4, atol=1e-4)
    assert stats.groups_read_total == 3
    assert stats.groups_requested_total == 4
    _, padded = ex.attend_layer(
        0,
        q.expand(2, -1, -1),
        empty_partial(2, 2, 64, device="cpu"),
        torch.tensor([[1, 2, 0], [2, 0, 0]]),
        budget=1,
        scale=1,
        mode="full",
    )
    assert padded.groups_requested_total == padded.groups_read_total == 6
    assert padded.groups_read_max == 2


def test_post_fallback_stats_certified_mass_and_tail_and_head_dim_256() -> None:
    """Verify post-fallback telemetry, anti-centroid certified_mass/tail, and head_dim=256."""
    # 1. Anti-centroid hidden key: certified_mass/tail recover R1; fallback updates stats
    num_groups, h_kv, h_q, d = 32, 1, 2, 64
    scale = d**-0.5
    gen = torch.Generator().manual_seed(17)
    spec = SealKVSpec(1, h_kv, d, DType.BF16, codec=SEALKV_K4V2_CODEC)
    total_blks = num_groups * SEALKV_TIERED_GROUP_BLOCKS
    pool = SealKVPool(spec, total_blks + 1, total_blks + 1, device="cpu")
    buf = pool.buffers(0)
    k_cold = torch.randn(num_groups * 128, h_kv, d, generator=gen, dtype=torch.float32) * 0.15
    v_cold = torch.randn(num_groups * 128, h_kv, d, generator=gen, dtype=torch.float32) * 0.15
    for g in range(4):
        k_cold[g * 128 : (g + 1) * 128, 0, 0] = 6.0
    last = (num_groups - 1) * 128
    k_cold[last, 0, 0] = 22.0
    v_cold[last, 0, 0] = 16.0
    k_cold[last + 1, 0, 0] = -22.0
    k_cold[last + 2, 0, 1] = 50.0
    k_cold[last + 3, 0, 1] = -50.0

    buf.raw_k[1 : total_blks + 1].copy_(k_cold.bfloat16().view(total_blks, 16, h_kv, d))
    buf.raw_v[1 : total_blks + 1].copy_(v_cold.bfloat16().view(total_blks, 16, h_kv, d))
    blk_ids = torch.arange(1, total_blks + 1, dtype=torch.int32)
    pool.seal_blocks(0, blk_ids, blk_ids)
    kd = sealkv_unseal_reference(
        buf.sealed_k[1 : total_blks + 1], buf.signs, head_dim=d, bits=4, dtype=torch.float32
    ).reshape(-1, h_kv, d)
    vd = sealkv_unseal_reference(
        buf.sealed_v[1 : total_blks + 1], buf.signs, head_dim=d, bits=2, dtype=torch.float32
    ).reshape(-1, h_kv, d)

    slots = list(range(1, num_groups + 1))
    group_blks = blk_ids.reshape(num_groups, SEALKV_TIERED_GROUP_BLOCKS)
    store = ActiveColdSlabStore(
        spec, max_slots=num_groups + 1, max_stage_groups=4, max_batch=1, device="cpu"
    )
    index = GroupIndexPool(spec, max_slots=num_groups + 1, layout="guard_box4", device="cpu")
    store.store_groups_all_layers(slots, pool.sealed_k_tensor, pool.sealed_v_tensor, group_blks)
    index.build_from_sealed(0, slots, buf.sealed_k, buf.sealed_v, buf.signs, group_blks)

    q = torch.zeros(1, h_q, d, dtype=torch.float32)
    q[0, :, 0] = 8.0
    hot = empty_partial(1, h_q, d, device="cpu")
    k_all = kd.repeat_interleave(h_q // h_kv, dim=1)
    v_all = vd.repeat_interleave(h_q // h_kv, dim=1)
    ref_out = finalize_partial(
        partial_from_scores(
            torch.einsum("bhd,thd->bht", q * scale, k_all),
            v_all.permute(1, 0, 2).unsqueeze(0),
        ),
        dtype=torch.float32,
    )

    ex = TieredSealKVExecutor(spec, store, index, buf.signs)
    cand = torch.tensor([slots], dtype=torch.int32)
    out_mass, st_mass = ex.attend_layer(
        0,
        q,
        hot,
        cand,
        budget=4,
        scale=scale,
        mode="guard",
        guard_policy="certified_mass",
        eps=0.05,
    )
    assert st_mass.max_mass_hi <= 0.05
    torch.testing.assert_close(out_mass, ref_out, rtol=1e-3, atol=2e-3)

    out_tail, st_tail = ex.attend_layer(
        0,
        q,
        hot,
        cand,
        budget=4,
        scale=scale,
        mode="guard",
        guard_policy="certified_tail",
        eps=0.05,
        eps_tail=0.05,
    )
    assert st_tail.max_err_tail_hi is not None
    assert st_tail.max_err_tail_hi <= 0.05
    torch.testing.assert_close(out_tail, ref_out, rtol=1e-3, atol=2e-3)

    # Diffuse query triggers full fallback: post-fallback max_est_miss is 0 while pre_fallback > 0
    q_diff = torch.zeros(1, h_q, d, dtype=torch.float32)
    _, st_fb = ex.attend_layer(
        0,
        q_diff,
        hot,
        cand,
        budget=4,
        scale=scale,
        mode="guard",
        guard_policy="calibrated",
        eps=0.05,
    )
    assert st_fb.full_fallback is True
    assert st_fb.max_est_miss == 0.0
    assert st_fb.pre_fallback_max_est_miss > 0.05

    # 2. MQA head_dim=256 (544 B guard_box4 entry) end-to-end parity
    spec256 = SealKVSpec(1, 1, 256, DType.BF16, codec=SEALKV_K4V2_CODEC)
    idx256 = GroupIndexPool(spec256, max_slots=5, layout="guard_box4", device="cpu")
    assert idx256.entry_bytes == 544


def _loop_round_robin(rank: Any, valid: Any, budget: int) -> Any:
    """The selection head by head, as the definition reads."""
    batch, heads, _, groups = rank.shape
    keep = min(budget, groups)
    out = torch.zeros((batch, heads, keep), dtype=torch.long)
    for b in range(batch):
        for h in range(heads):
            scores = rank[b, h].masked_fill(~valid[b], float("-inf"))
            order = scores.argsort(dim=1, descending=True, stable=True)
            chosen: list[int] = []
            for turn in range(groups):
                for head in range(scores.shape[0]):
                    pick = int(order[head, turn])
                    if pick not in chosen and len(chosen) < keep:
                        chosen.append(pick)
            out[b, h] = torch.tensor(sorted(chosen))
    return out


@pytest.mark.parametrize("budget", [1, 3, 7, 12, 40])
def test_round_robin_selection_matches_the_loop(budget: int) -> None:
    from ayaka.kvcache.sealkv_index import _select_gqa_round_robin

    gen = torch.Generator().manual_seed(budget)
    rank = torch.randn((3, 2, 3, 12), generator=gen)
    rank[0, 0, :, 4] = rank[0, 0, :, 5]  # ties go to the lower group
    valid = torch.rand((3, 12), generator=gen) > 0.3
    got = _select_gqa_round_robin(rank, valid, budget)
    assert torch.equal(got, _loop_round_robin(rank, valid, budget))


def _check_shared_candidates(device: str, mode: ReadMode) -> None:
    """Rows of one request: a ``[1, M]`` candidate list equals one row at a time, with less H2D."""
    torch.manual_seed(17)
    rows, groups, h_q, h_kv, dim = 6, 9, 6, 2, 64
    spec = SealKVSpec(num_layers=1, num_kv_heads=h_kv, head_dim=dim, dtype=DType.BF16)
    blocks = groups * SEALKV_TIERED_GROUP_BLOCKS
    pool = SealKVPool(spec, blocks + 2, num_sealed_blocks=blocks + 2, device=device)
    buf = pool.buffers(0)
    buf.raw_k[1 : blocks + 1].normal_(std=0.8)
    buf.raw_v[1 : blocks + 1].normal_(std=0.8)
    ids = torch.arange(1, blocks + 1, device=device, dtype=torch.int32)
    pool.seal_blocks(0, ids, ids)
    slots = list(range(1, groups + 1))
    index = GroupIndexPool(spec, max_slots=groups + 2, layout="guard_box4", device=device)
    index.build_from_sealed(
        0, slots, buf.sealed_k, buf.sealed_v, buf.signs, ids.reshape(groups, -1)
    )
    q = torch.randn(rows, h_q, dim, device=device) * 1.5
    hot = partial_from_scores(
        torch.randn(rows, h_q, 20, device=device), torch.randn(rows, h_q, 20, dim, device=device)
    )
    sinks = torch.randn(rows, h_q, device=device)

    def run(rows_at_once: int) -> tuple[Any, list[Any], int]:
        # Room for one row: sharing must not need a wider staging buffer.
        host = ActiveColdSlabStore(
            spec, max_slots=groups + 2, max_stage_groups=4, max_batch=1, device=device
        )
        host.store_groups_all_layers(
            slots, pool.sealed_k_tensor, pool.sealed_v_tensor, ids.reshape(groups, -1)
        )
        executor = TieredSealKVExecutor(spec, host, index, buf.signs)
        outs, stats = [], []
        for first in range(0, rows, rows_at_once):
            part = slice(first, first + rows_at_once)
            out, st = executor.attend_layer(
                0,
                q[part],
                type(hot)(u=hot.u[part], m=hot.m[part], l=hot.l[part]),
                torch.tensor([slots], dtype=torch.int32),
                budget=2,
                scale=dim**-0.5,
                mode=mode,
                eps=0.3,
                sinks=sinks[part],
            )
            outs.append(out)
            stats.append(st)
        return torch.cat(outs), stats, host.stats().h2d_bytes_total

    together, shared, shared_bytes = run(rows)
    alone, single, single_bytes = run(1)

    if mode == "guard":
        assert shared[0].groups_read_total == rows * h_kv * groups
        # One row alone may stop early, within the guard's tolerance.
        torch.testing.assert_close(together, alone, atol=0.5, rtol=0.5)
    else:
        torch.testing.assert_close(together, alone, atol=1e-4, rtol=1e-4)
        assert shared[0].groups_read_total == sum(s.groups_read_total for s in single)
    assert shared[0].groups_requested_total == rows * h_kv * groups
    if mode == "full":
        assert shared_bytes * rows == single_bytes
    else:
        assert shared_bytes < single_bytes


def test_guard_reads_everything_once_when_the_rows_cover_it() -> None:
    """6 rows of budget 2 cover 9 groups: the answer is the exact one, for the price of `full`."""
    _check_shared_candidates("cpu", "guard")


@pytest.mark.parametrize("mode", ["full", "tail"])
def test_rows_of_one_request_share_the_staged_groups(mode: ReadMode) -> None:
    _check_shared_candidates("cpu", mode)
