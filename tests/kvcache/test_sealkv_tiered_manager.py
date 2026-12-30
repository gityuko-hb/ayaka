"""End-to-end lifecycle, attention parity, DCA, and Prometheus tests for SealKV Tiered manager."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest

from ayaka.configs.model import DualChunkAttentionConfig
from ayaka.core.types import KVLayoutKind
from ayaka.engine.kv_metrics import KVCacheCollector
from ayaka.kvcache.manager import KVCacheManager
from ayaka.kvcache.sealkv import (
    SEALKV_BLOCK_SIZE,
    SealKVPool,
    SealKVSpec,
    sealkv_unseal_reference,
)
from ayaka.kvcache.sealkv_groups import GroupDirectory
from ayaka.kvcache.sealkv_host_tier import ActiveColdSlabStore, ColdSlotUnavailableError
from ayaka.kvcache.sealkv_index import GroupIndexPool, ReadMode
from ayaka.kvcache.sealkv_manager import SealKVSessionManager
from ayaka.kvcache.storage.spec import KVGroup, KVSpec
from ayaka.layers.dca import dca_attention_reference, dca_key_positions, dca_query_positions
from ayaka.ops.backend import load_backend
from ayaka.utils.dtypes import DType

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch")

from ayaka.layers.rope import RotaryEmbedding

pytestmark = pytest.mark.unit


def _make_tiered_manager(
    *,
    num_layers: int = 2,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    codec: str = "sealkv_k4v2",
    read_mode: ReadMode = "full",
    group_budget: int = 2,
    dca: DualChunkAttentionConfig | None = None,
    max_cold_slots: int = 32,
) -> tuple[SealKVSessionManager, GroupDirectory, ActiveColdSlabStore, GroupIndexPool]:
    spec = SealKVSpec(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=DType.FP32,
        layout=KVLayoutKind.NHD,
        codec=codec,
        sink_blocks=4,
        window_blocks=4,
    )
    pool = SealKVPool(spec, num_raw_blocks=64, num_sealed_blocks=64, device="cpu")
    mgr = SealKVSessionManager(pool, model_id="test/sealkv-tiered", enable_prefix_cache=True)
    directory = GroupDirectory(max_cold_slots)
    host_store = ActiveColdSlabStore(
        spec,
        max_slots=max_cold_slots,
        max_batch=2,
        max_stage_groups=max(2, group_budget),
        device="cpu",
    )
    index_pool = GroupIndexPool(spec, max_slots=max_cold_slots, layout="guard_box4", device="cpu")
    mgr.attach_tiered(
        directory=directory,
        host_store=host_store,
        index_pool=index_pool,
        group_budget=group_budget,
        read_mode=read_mode,
        guard_policy="calibrated",
        guard_eps=0.05,
        dca=dca,
    )
    return mgr, directory, host_store, index_pool


def _exact_attention_from_kv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    """q: [1, Hq, D], k/v: [T, Hkv, D] -> [1, Hq, D]."""
    h_q = int(q.shape[1])
    h_kv = int(k.shape[1])
    group = h_q // h_kv
    k_exp = k.repeat_interleave(group, dim=1)
    v_exp = v.repeat_interleave(group, dim=1)
    scores = torch.einsum("bhd,thd->bht", q.float() * scale, k_exp.float())
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("bht,thd->bhd", probs, v_exp.float())


def test_chunked_prefill_offload_decode_parity_and_reclaim() -> None:
    torch.manual_seed(123)
    num_layers = 2
    h_q, h_kv, head_dim = 4, 2, 64
    scale = 1.0 / math.sqrt(head_dim)
    # 512 prompt tokens -> 32 blocks (4 sink, 4 GPU sealed, 16 cold = 2 groups of 128).
    # Prefill 448 tokens (28 blocks): 0..3 sink, 4..7 GPU sealed, 8..23 cold, 24..27 raw window!
    prompt_len = 448
    chunk = 128
    mgr, directory, _host, _index = _make_tiered_manager(
        num_layers=num_layers, num_kv_heads=h_kv, head_dim=head_dim, read_mode="full"
    )
    layer_map = {0: 0, 1: 1}
    tokens = list(range(100, 100 + prompt_len))
    mgr.register_pending("req-1", tokens)

    # Ground truth K/V per layer
    k_all = [torch.randn(prompt_len + 1, h_kv, head_dim) for _ in range(num_layers)]
    v_all = [torch.randn(prompt_len + 1, h_kv, head_dim) for _ in range(num_layers)]

    # Chunked prefill
    pos = 0
    while pos < prompt_len:
        end = min(prompt_len, pos + chunk)
        rows = end - pos
        req_of_row = torch.zeros(rows, dtype=torch.int32)
        row_pos = torch.arange(pos, end, dtype=torch.int32)
        view = mgr.make_step_view(["req-1"], layer_map, [end], req_of_row, row_pos, is_decode=False)
        for lid in range(num_layers):
            view.store_raw(lid, k_all[lid][pos:end], v_all[lid][pos:end])
            q_chunk = torch.randn(rows, h_q, head_dim)
            out_chunk = torch.empty_like(q_chunk)
            view.attend(lid, q_chunk, out_chunk, scale=scale)
            assert torch.isfinite(out_chunk).all()
        mgr.seal_eligible("req-1", computed_tokens=end)
        pos = end

    # Verify 2 aligned 128-token cold groups (blocks 8..15 and 16..23) were offloaded to host RAM
    cold_slots = mgr.request_cold_slots("req-1")
    assert len(cold_slots) == 2
    tiered_st = mgr.tiered_stats()
    assert tiered_st.active is True
    assert tiered_st.groups_live == 2
    assert tiered_st.groups_published_total == 2
    assert tiered_st.d2h_bytes_total > 0
    assert tiered_st.host_cold_bytes_used > 0

    # GPU sealed pool should ONLY hold the 4 unaligned blocks (4..7), NOT the 16 offloaded blocks!
    mgr_st = mgr.stats()
    assert mgr_st.sealed_used_blocks == 4

    # Now append 1 decode token at position 448 and verify exact full-mode attention parity!
    mgr.append_tokens("req-1", [999])
    decode_pos = prompt_len
    view_d = mgr.make_step_view(
        ["req-1"],
        layer_map,
        [decode_pos + 1],
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([decode_pos], dtype=torch.int32),
        is_decode=True,
    )
    assert mgr.has_cold_groups(["req-1"]) is True
    assert mgr.can_overlap_decode(["req-1"], [decode_pos]) is False

    for lid in range(num_layers):
        view_d.store_raw(
            lid, k_all[lid][decode_pos : decode_pos + 1], v_all[lid][decode_pos : decode_pos + 1]
        )
        q_dec = torch.randn(1, h_q, head_dim)
        out_tiered = torch.empty_like(q_dec)
        view_d.attend(lid, q_dec, out_tiered, scale=scale)

        # Build exact reference K/V using raw for sink/window and post-seal unsealed for middle!
        k_ref = k_all[lid].clone()
        v_ref = v_all[lid].clone()
        from ayaka.kvcache.sealkv import sealkv_seal_reference

        # Middle blocks are 4..23 (tokens 64..384)
        mid_k = k_all[lid][64:384].reshape(20, SEALKV_BLOCK_SIZE, h_kv, head_dim)
        mid_v = v_all[lid][64:384].reshape(20, SEALKV_BLOCK_SIZE, h_kv, head_dim)
        sk_ref = sealkv_seal_reference(mid_k, mgr.pool.signs_tensor, bits=4, codec=mgr.spec.codec)
        sv_ref = sealkv_seal_reference(mid_v, mgr.pool.signs_tensor, bits=2, codec=mgr.spec.codec)
        k_ref[64:384] = sealkv_unseal_reference(
            sk_ref,
            mgr.pool.signs_tensor,
            head_dim=head_dim,
            bits=4,
            dtype=torch.float32,
            codec=mgr.spec.codec,
        ).reshape(320, h_kv, head_dim)
        v_ref[64:384] = sealkv_unseal_reference(
            sv_ref,
            mgr.pool.signs_tensor,
            head_dim=head_dim,
            bits=2,
            dtype=torch.float32,
            codec=mgr.spec.codec,
        ).reshape(320, h_kv, head_dim)
        expected = _exact_attention_from_kv(q_dec, k_ref, v_ref, scale)
        torch.testing.assert_close(out_tiered, expected, atol=1e-4, rtol=1e-4)

    # Check telemetry incremented for the decode step (+2 groups per layer)
    tiered_after = mgr.tiered_stats()
    # Each layer requests two groups independently for every KV head.
    expected_groups = 2 * num_layers * h_kv
    assert tiered_after.groups_requested_total - tiered_st.groups_requested_total == expected_groups
    assert tiered_after.groups_read_total - tiered_st.groups_read_total == expected_groups
    assert tiered_after.h2d_bytes_total > tiered_st.h2d_bytes_total

    # Prefix deduplication: second request with identical prompt hits the 2 cold groups cleanly
    mgr.register_pending("req-2", tokens)
    view2 = mgr.make_step_view(
        ["req-2"],
        layer_map,
        [prompt_len],
        torch.zeros(prompt_len, dtype=torch.int32),
        torch.arange(prompt_len, dtype=torch.int32),
        is_decode=False,
    )
    for lid in range(num_layers):
        view2.store_raw(lid, k_all[lid][:prompt_len], v_all[lid][:prompt_len])
    mgr.seal_eligible("req-2", computed_tokens=prompt_len)
    assert mgr.request_cold_slots("req-2") == cold_slots
    assert mgr.tiered_stats().groups_prefix_hits >= 2

    # Release req-1 (cold groups stay live due to req-2), then release req-2 (all reclaimed!)
    mgr.release("req-1")
    assert mgr.tiered_stats().groups_live == 2
    mgr.release("req-2")
    assert mgr.tiered_stats().groups_live == 0
    assert mgr.tiered_stats().groups_retired_total == 2
    directory.check_integrity()


def test_hot_gqa_spans_tiles_with_sparse_keys_and_window() -> None:
    from ayaka.kvcache.sealkv_manager import _dense_kv_tiles, _hot_partial_for_rows
    from ayaka.ops.sealkv_tiered import finalize_partial

    gen = torch.Generator().manual_seed(88)
    q = torch.randn((35, 8, 16), generator=gen)
    k, v = torch.randn((2, 1100, 2, 16), generator=gen)
    kp = torch.arange(1100) * 2
    rp = torch.arange(35) + 2080
    part = _hot_partial_for_rows(q, _dense_kv_tiles(k, v, kp), rp, scale=0.25, window=128)
    out = finalize_partial(part, dtype=q.dtype)
    mask = (kp <= rp[:, None]) & (kp > rp[:, None] - 128)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1),
        k.repeat_interleave(4, 1).transpose(0, 1),
        v.repeat_interleave(4, 1).transpose(0, 1),
        attn_mask=mask,
    )
    torch.testing.assert_close(out, ref.transpose(0, 1))


def test_unaligned_dca_cannot_strand_cold_groups_on_gpu() -> None:
    with pytest.raises(ValueError, match="multiple of 128"):
        _make_tiered_manager(dca=DualChunkAttentionConfig(chunk_size=128, local_size=32))


def test_tiered_dca_attend_matches_dca_attention_reference() -> None:
    torch.manual_seed(456)
    h_q, h_kv, head_dim = 4, 2, 64
    scale = 1.0 / math.sqrt(head_dim)
    # Toy DCA geometry aligned to 128 tokens: chunk_size=384, local_size=128 -> chunk_len=256!
    dca = DualChunkAttentionConfig(
        chunk_size=384, local_size=128, original_max_position_embeddings=384
    )
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    rope = RotaryEmbedding(
        rotary_dim=head_dim, max_positions=dca.chunk_size, theta=10000.0, ops=ops
    )
    mgr, directory, _host, _index = _make_tiered_manager(
        num_layers=1, num_kv_heads=h_kv, head_dim=head_dim, read_mode="full", dca=dca
    )

    # Context spans 3 DCA chunks: chunk 0 [0..255], chunk 1 [256..511], chunk 2 [512..576]
    # Prefill 576 tokens (36 full blocks -> 4 sink, 4 GPU sealed, 3 cold groups 128..511, 4 window)
    # Then decode token 577 at position 576 (chunk 2, offset 64 < local_size=128):
    #   - chunk 0 [0..255] -> INTER domain (sink 0..63, GPU sealed 64..127, cold group 128..255!)
    #   - chunk 1 [256..511] -> SUCC domain (cold groups 256..383 and 384..511!)
    #   - chunk 2 [512..576] -> INTRA domain (raw window 512..576!)
    prompt_len = 576
    seq_len = prompt_len + 1
    tokens = list(range(1, prompt_len + 1))
    mgr.register_pending("dca-req", tokens)

    k_raw = torch.randn(seq_len, h_kv, head_dim)
    v_raw = torch.randn(seq_len, h_kv, head_dim)
    k_pos = dca_key_positions(torch.arange(seq_len, dtype=torch.long), dca)
    k_rot = rope.rotate_tensor(k_pos, k_raw)

    # Prefill 576 tokens in 128-token chunks and seal/offload
    for start in range(0, prompt_len, 128):
        end = min(prompt_len, start + 128)
        rows = end - start
        v_step = mgr.make_step_view(
            ["dca-req"],
            {0: 0},
            [end],
            torch.zeros(rows, dtype=torch.int32),
            torch.arange(start, end, dtype=torch.int32),
            is_decode=False,
        )
        v_step.store_raw(0, k_rot[start:end], v_raw[start:end])
        mgr.seal_eligible("dca-req", computed_tokens=end)

    # Groups 128..255 (chunk 0), 256..383 (chunk 1), 384..511 (chunk 1) must be cold!
    assert len(mgr.request_cold_slots("dca-req")) == 3

    # Decode token 577 at position 576 using attend_dca
    mgr.append_tokens("dca-req", [999])
    q_raw = torch.randn(1, h_q, head_dim)
    q_pos_t = torch.tensor([prompt_len], dtype=torch.long)
    qi_p, qs_p, qt_p = dca_query_positions(q_pos_t, dca)
    q_intra = rope.rotate_tensor(qi_p, q_raw)
    q_succ = rope.rotate_tensor(qs_p, q_raw)
    q_inter = rope.rotate_tensor(qt_p, q_raw)

    v_dec = mgr.make_step_view(
        ["dca-req"],
        {0: 0},
        [seq_len],
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([prompt_len], dtype=torch.int32),
        is_decode=True,
    )
    v_dec.store_raw(0, k_rot[prompt_len:seq_len], v_raw[prompt_len:seq_len])
    out_tiered = torch.empty_like(q_raw)
    # The layer passes temperature-adjusted, rotated queries into the step view.
    from ayaka.layers.dca import scale_dca_queries

    qi, qs, qx = scale_dca_queries(q_intra, q_succ, q_inter, q_pos_t, dca)
    v_dec.attend_dca(0, qi, qs, qx, dca, out_tiered, scale=scale)

    # Build post-seal exact K/V sequence for exact DCA reference
    from ayaka.kvcache.sealkv import sealkv_seal_reference

    k_ref = k_rot.clone()
    v_ref = v_raw.clone()
    # Blocks 4..31 (tokens 64..512) were sealed (blocks 4..7 on GPU, 8..31 cold in RAM)
    mid_k = k_rot[64:512].reshape(28, SEALKV_BLOCK_SIZE, h_kv, head_dim)
    mid_v = v_raw[64:512].reshape(28, SEALKV_BLOCK_SIZE, h_kv, head_dim)
    sk_ref = sealkv_seal_reference(mid_k, mgr.pool.signs_tensor, bits=4, codec=mgr.spec.codec)
    sv_ref = sealkv_seal_reference(mid_v, mgr.pool.signs_tensor, bits=2, codec=mgr.spec.codec)
    k_ref[64:512] = sealkv_unseal_reference(
        sk_ref,
        mgr.pool.signs_tensor,
        head_dim=head_dim,
        bits=4,
        dtype=torch.float32,
        codec=mgr.spec.codec,
    ).reshape(448, h_kv, head_dim)
    v_ref[64:512] = sealkv_unseal_reference(
        sv_ref,
        mgr.pool.signs_tensor,
        head_dim=head_dim,
        bits=2,
        dtype=torch.float32,
        codec=mgr.spec.codec,
    ).reshape(448, h_kv, head_dim)

    expected = dca_attention_reference(
        q_intra, q_succ, q_inter, k_ref, v_ref, q_pos_t, dca, scale=scale
    )
    torch.testing.assert_close(out_tiered, expected, atol=1e-4, rtol=1e-4)

    mgr.release("dca-req")
    directory.check_integrity()


def test_prometheus_collector_and_fault_injection() -> None:
    mgr, _dir, host_store, _idx = _make_tiered_manager(
        num_layers=1, num_kv_heads=2, head_dim=64, read_mode="guard", group_budget=1
    )
    group = KVGroup(
        layer_ids=(0,),
        spec=KVSpec(
            num_layers=1,
            num_kv_heads=2,
            head_dim=64,
            block_size=16,
            dtype=DType.FP32,
            layout=KVLayoutKind.NHD,
            codec="sealkv_k4v2",
        ),
    )
    kv = KVCacheManager([group], [64], max_requests=2, max_blocks_per_request=32)
    kv.attach_sealkv(mgr, chunk_tokens=128)

    # Populate 1 cold group (320 tokens = 20 blks: 0..3 sink, 4..7 sealed, 8..15 cold, 16..19 win)
    mgr.register_pending("m-req", list(range(1, 321)))
    view = mgr.make_step_view(
        ["m-req"],
        {0: 0},
        [320],
        torch.zeros(320, dtype=torch.int32),
        torch.arange(320, dtype=torch.int32),
        is_decode=False,
    )
    view.store_raw(0, torch.randn(320, 2, 64), torch.randn(320, 2, 64))
    mgr.seal_eligible("m-req", computed_tokens=320)
    assert len(mgr.request_cold_slots("m-req")) == 1

    # Scrape Prometheus collector (disk_prefix is None -> must still emit ayaka_sealkv_tiered_*!)
    collector = KVCacheCollector(kv)
    metrics = {m.name: m for m in collector.collect()}
    assert "ayaka_sealkv_tiered_groups_live" in metrics
    assert "ayaka_sealkv_tiered_gpu_index_bytes" in metrics
    assert "ayaka_sealkv_tiered_host_cold_bytes_used" in metrics
    assert metrics["ayaka_sealkv_tiered_groups_live"].samples[0].value == 1.0

    # Fault injection on host cold store must raise explicitly (no silent zero-fill!)
    host_store.inject_read_failure()
    view_d = mgr.make_step_view(
        ["m-req"],
        {0: 0},
        [320],
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([319], dtype=torch.int32),
        is_decode=True,
    )
    with pytest.raises(ColdSlotUnavailableError):
        view_d.attend(0, torch.randn(1, 4, 64), torch.empty(1, 4, 64), scale=0.125)

    mgr.release("m-req")
