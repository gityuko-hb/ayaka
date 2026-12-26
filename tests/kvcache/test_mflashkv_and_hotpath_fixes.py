"""Tests for GDN chunked prefill, Qwen3.5 multi-stream MoE, PagedExpertPool overlap/PureCache,
MFlashKV-style SealKV Arena + ZeroBouncePinnedRing + Cold SMEM attention, and hybrid launchable.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

import pytest

pytest.importorskip("torch")

import torch

from ayaka.configs.model import ModelConfig
from ayaka.core.params import SamplingParams
from ayaka.core.types import ForwardMode, RequestId
from ayaka.kvcache.io_link import ARENA_PAGE_BYTES, ArenaSealLog
from ayaka.kvcache.lookahead_index import CrossLayerMoEPrefetcher, LookaheadCentroidIndex
from ayaka.kvcache.sealkv import (
    SEALKV_BLOCK_SIZE,
    SEALKV_K4V4_CODEC,
    SealKVPool,
    SealKVSpec,
    sealkv_decode_reference,
)
from ayaka.kvcache.sealkv_manager import SealKVSessionManager
from ayaka.layers.ffn.moe import MoEBlock
from ayaka.memory.expert_pool import PagedExpertPool
from ayaka.memory.pinned_ring import ZeroBouncePinnedRing
from ayaka.models.qwen3_5 import _SparseMLP
from ayaka.ops.backend import load_backend
from ayaka.ops.backends.torch.linear_attention import _delta_step, gated_delta_rule
from ayaka.scheduler.step import StepInput
from ayaka.utils.dtypes import DType
from ayaka.utils.math_utils import div_ceil
from ayaka.utils.native_lib import load_native_kernels, native_kernels_path

if TYPE_CHECKING:
    from pathlib import Path


def _gdn_reference_token_loop(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state_init: torch.Tensor,
    *,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    k_dim = q.shape[-1]
    qf = q.float()
    kf = k.float()
    if use_qk_l2norm:
        qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
        kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    qf = qf * (k_dim**-0.5)
    repeat = v.shape[1] // q.shape[1]
    if repeat > 1:
        qf = qf.repeat_interleave(repeat, dim=1)
        kf = kf.repeat_interleave(repeat, dim=1)
    vf = v.float()
    bf = beta.float()
    decay = torch.exp(g.float()).unsqueeze(-1).unsqueeze(-1)
    state = state_init.float().clone()
    outs = []
    for t in range(q.shape[0]):
        y_t, state = _delta_step(
            qf[t : t + 1],
            kf[t : t + 1],
            vf[t : t + 1],
            decay[t : t + 1],
            bf[t : t + 1],
            state.unsqueeze(0),
        )
        state = state.squeeze(0)
        outs.append(y_t.squeeze(0))
    return torch.stack(outs, dim=0), state


@pytest.mark.unit
@pytest.mark.parametrize("seq_len", [16, 64, 95, 193])
def test_gdn_chunked_wy_prefill_matches_token_recurrence_cpu(seq_len: int) -> None:
    """Chunked WY GDN prefill matches sequential recurrence across chunks and extreme decays."""
    torch.manual_seed(42 + seq_len)
    hk, hv, kd, vd = 2, 4, 16, 16
    q = torch.randn(seq_len, hk, kd, dtype=torch.float32)
    k = torch.randn(seq_len, hk, kd, dtype=torch.float32)
    v = torch.randn(seq_len, hv, vd, dtype=torch.float32)
    # Mix mild and sharp negative decays (up to -8.0) as seen in real Qwen3.5 GDN layers.
    g = -torch.rand(seq_len, hv, dtype=torch.float32) * 8.0
    beta = torch.sigmoid(torch.randn(seq_len, hv, dtype=torch.float32))
    init_state = torch.randn(hv, kd, vd, dtype=torch.float32) * 0.25

    ref_y, ref_state = _gdn_reference_token_loop(q, k, v, g, beta, init_state)

    ssm_state = torch.zeros(3, hv, kd, vd, dtype=torch.float32)
    ssm_state[2].copy_(init_state)
    out = torch.empty(seq_len, hv, vd, dtype=torch.float32)
    gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        ssm_state,
        torch.tensor([2], dtype=torch.int32),
        torch.tensor([0, seq_len], dtype=torch.int32),
        is_prefill=True,
        scale=None,
        use_qk_l2norm=True,
        out=out,
    )
    torch.testing.assert_close(out, ref_y, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ssm_state[2], ref_state, atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
def test_gdn_chunked_wy_prefill_matches_reference_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(7)
    seq_len, hk, hv, kd, vd = 257, 4, 8, 64, 64
    q = torch.randn(seq_len, hk, kd, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(seq_len, hk, kd, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(seq_len, hv, vd, dtype=torch.bfloat16, device="cuda")
    g = -torch.rand(seq_len, hv, dtype=torch.float32, device="cuda") * 2.0
    beta = torch.sigmoid(torch.randn(seq_len, hv, dtype=torch.float32, device="cuda"))
    init_state = torch.randn(hv, kd, vd, dtype=torch.float32, device="cuda") * 0.1

    ref_y, ref_state = _gdn_reference_token_loop(
        q.cpu(), k.cpu(), v.cpu(), g.cpu(), beta.cpu(), init_state.cpu()
    )
    ssm_state = torch.zeros(2, hv, kd, vd, dtype=torch.float32, device="cuda")
    ssm_state[1].copy_(init_state)
    out = torch.empty(seq_len, hv, vd, dtype=torch.bfloat16, device="cuda")
    gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        ssm_state,
        torch.tensor([1], dtype=torch.int32, device="cuda"),
        torch.tensor([0, seq_len], dtype=torch.int32, device="cuda"),
        is_prefill=True,
        scale=None,
        use_qk_l2norm=True,
        out=out,
    )
    torch.testing.assert_close(out.cpu().float(), ref_y, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(ssm_state[1].cpu(), ref_state, atol=2e-3, rtol=2e-3)


@pytest.mark.gpu
def test_qwen35_sparse_mlp_multistream_and_cuda_graph_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(11)
    cfg = ModelConfig(
        architecture="Qwen3_5MoeForConditionalGeneration",
        hidden_size=128,
        intermediate_size=128,
        num_layers=2,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=32,
        vocab_size=256,
        max_position_embeddings=256,
        norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=False,
        num_experts=8,
        experts_per_token=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    ops = load_backend(["torch"], dtype=DType.BF16, device="cuda", cuda_graph=True)
    mlp = _SparseMLP(cfg, ops=ops, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        for p in mlp.parameters():
            p.normal_(mean=0.0, std=0.05)

    x = torch.randn(4, 128, dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        # Sequential reference
        expected = MoEBlock.forward(mlp, x) + torch.sigmoid(
            mlp.shared_expert_gate(x)
        ) * mlp.shared_expert(x)
        actual = mlp(x)
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)

    # Verify multi-stream fork/join captures cleanly inside a CUDA Graph
    x_buf = x.clone()
    out_buf = torch.empty_like(x_buf)
    with torch.inference_mode():
        for _ in range(2):
            out_buf.copy_(mlp(x_buf))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(graph):
        out_buf.copy_(mlp(x_buf))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_buf, expected, atol=1e-3, rtol=1e-3)


@pytest.mark.unit
def test_paged_expert_pool_pure_cache_routing_and_cold_overlap_cpu() -> None:
    torch.manual_seed(19)
    ops = load_backend(["torch"], dtype=DType.FP32, device="cpu")
    pool_pc = PagedExpertPool(
        slots=6,
        num_layers=2,
        num_experts=8,
        hidden_size=32,
        intermediate_size=16,
        dtype=torch.float32,
        device="cpu",
        use_pure_cache=True,
        pure_cache_routing=True,
    )
    gu_host = torch.randn(8, 32, 32) * 0.1
    dn_host = torch.randn(8, 32, 16) * 0.1
    rows = torch.randn(2, 32)
    ids = torch.tensor([[1, 3], [2, 3]], dtype=torch.int32)
    weights = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32)

    out1 = pool_pc.dispatch_exact(0, rows, gu_host, dn_host, weights, ids, ops.moe.expert_rows)
    assert pool_pc.misses == 3
    out2 = pool_pc.dispatch_exact(0, rows, gu_host, dn_host, weights, ids, ops.moe.expert_rows)
    assert pool_pc.misses == 3
    assert pool_pc.hits >= 4
    torch.testing.assert_close(out1, out2, atol=1e-5, rtol=1e-5)

    # Verify cold host overlap path matches exact reference
    pool_cold = PagedExpertPool(
        slots=4,
        num_layers=2,
        num_experts=8,
        hidden_size=32,
        intermediate_size=16,
        dtype=torch.float32,
        device="cpu",
        host_compute_max_rows=2,
    )
    pool_cold.stage_experts(0, [3], gu_host, dn_host)
    out_cold = pool_cold.dispatch_exact(
        0, rows, gu_host, dn_host, weights, ids, ops.moe.expert_rows
    )
    assert pool_cold.host_compute_calls == 2  # experts 1 and 2 ran on host while 3 hit pool
    torch.testing.assert_close(out_cold, out1, atol=1e-5, rtol=1e-5)

    # Verify CrossLayerMoEPrefetcher schedules prefetch without error
    next_router = torch.randn(8, 32)
    prefetched = CrossLayerMoEPrefetcher.schedule_next_layer_prefetch(
        pool_cold,
        1,
        out_cold,
        next_router,
        gu_host,
        dn_host,
        top_k=2,
        prefetch_extra=1,
    )
    assert prefetched >= 1


@pytest.mark.unit
def test_lookahead_centroid_gpu_vectorized_adaptive_bonus_and_seal_auto_index() -> None:
    torch.manual_seed(23)
    spec = SealKVSpec(
        num_layers=2,
        num_kv_heads=2,
        head_dim=64,
        dtype=DType.FP32,
        codec=SEALKV_K4V4_CODEC,
        sink_blocks=1,
        window_blocks=1,
    )
    pool = SealKVPool(spec, num_raw_blocks=8, num_sealed_blocks=8, device="cpu")
    idx = LookaheadCentroidIndex(
        num_layers=2, max_blocks=8, num_kv_heads=2, head_dim=64, device="cpu"
    )
    pool.attach_centroid_index(idx)

    # Write distinct K blocks into raw slots 1..4 and seal them into sealed slots 1..4
    for b in range(1, 5):
        k_val = torch.randn(SEALKV_BLOCK_SIZE, 2, 64) * 0.1
        if b == 3:
            k_val.fill_(2.0)  # block 3 strongly aligned with all-ones query
        v_val = torch.randn(SEALKV_BLOCK_SIZE, 2, 64) * 0.1
        pool._raw_k[:, b].copy_(k_val.unsqueeze(0).expand(2, -1, -1, -1))
        pool._raw_v[:, b].copy_(v_val.unsqueeze(0).expand(2, -1, -1, -1))
    pool.seal_blocks_all_layers(
        torch.tensor([1, 2, 3, 4], dtype=torch.int32),
        torch.tensor([1, 2, 3, 4], dtype=torch.int32),
    )

    q_ones = torch.ones(1, 4, 64, dtype=torch.float32)
    bt = torch.tensor([[1, -1, -2, -3, -4, 2]], dtype=torch.int32)
    nblks = torch.tensor([6], dtype=torch.int32)
    pred = idx.predict_top_k_cold(
        0, q_ones, bt, nblks, top_k=1, sink_blocks=1, window_blocks=1, cofetch_next=True
    )
    # Logical index 3 holds sealed block -3 (the all-2.0 block), plus successor cofetch 4!
    assert int(pred.cold_counts[0].item()) == 2
    assert pred.cold_block_indices[0, :2].tolist() == [3, 4]

    # Verify MFlashKV adaptive cache bonus shifts selection toward resident block 1 when boosted
    bonus = idx.update_adaptive_bonus(
        0, observed_misses=20, target_misses=4, step=0.5, max_bonus=50.0
    )
    assert bonus > 0.0
    resident = torch.tensor([[False, True, False, False, False, False]])
    pred_boosted = idx.predict_top_k_cold(
        0,
        q_ones,
        bt,
        nblks,
        top_k=1,
        sink_blocks=1,
        window_blocks=1,
        cofetch_next=False,
        resident_mask=resident,
        cache_bonus=1000.0,
    )
    assert pred_boosted.cold_block_indices[0, 0].item() == 1


@pytest.mark.unit
def test_sealkv_arena_pinned_ring_cold_smem_e2e_cpu(tmp_path: Path) -> None:
    """End-to-end Seal -> ArenaSealLog -> ZeroBouncePinnedRing -> sealkv_cold_smem_attention."""
    torch.manual_seed(31)
    spec = SealKVSpec(
        num_layers=2,
        num_kv_heads=2,
        head_dim=64,
        dtype=DType.FP32,
        codec=SEALKV_K4V4_CODEC,
        sink_blocks=1,
        window_blocks=1,
    )
    pool = SealKVPool(spec, num_raw_blocks=8, num_sealed_blocks=8, device="cpu")
    arena = ArenaSealLog(tmp_path / "arena", max_bytes=4 * 1024 * 1024)
    payload_bytes = (
        spec.num_layers * spec.num_kv_heads * (spec.k_record_bytes + spec.v_record_bytes)
    )
    slot_bytes = div_ceil(payload_bytes + 32, ARENA_PAGE_BYTES) * ARENA_PAGE_BYTES
    ring = ZeroBouncePinnedRing(num_slots=4, slot_bytes=slot_bytes, register_cuda=False)
    mgr = SealKVSessionManager(
        pool,
        model_id="test-arena-e2e",
        enable_prefix_cache=True,
        arena_log=arena,
        pinned_ring=ring,
        auto_spill_to_arena=True,
    )
    try:
        tokens = list(range(10, 10 + 4 * SEALKV_BLOCK_SIZE))  # 4 blocks: 1 sink, 2 middle, 1 win
        mgr.admit("req-1", tokens)
        # Fill raw K/V with random data
        for b in range(1, 5):
            pool._raw_k[:, b].normal_(0.0, 0.5)
            pool._raw_v[:, b].normal_(0.0, 0.5)
        sealed_n = mgr.seal_eligible("req-1")
        assert sealed_n == 2
        assert arena.stats().unique_entries == 2

        digests = mgr.block_digests("req-1", 4)[1:3]
        q = torch.randn(1, 4, 64, dtype=torch.float32)
        scale = 64**-0.5
        cold_o, _cold_m, cold_l = mgr.attend_cold_from_arena(0, q, digests, scale=scale)
        assert cold_o.shape == q.shape
        assert torch.isfinite(cold_o).all()
        assert (cold_l > 0).all()

        # Compare against VRAM sealed reference over the same two sealed blocks!
        req_blocks = mgr._requests["req-1"].signed_blocks[1:3]
        bt_ref = torch.tensor([req_blocks], dtype=torch.int32)
        kv_len_ref = torch.tensor([2 * SEALKV_BLOCK_SIZE], dtype=torch.int32)
        ref_o = sealkv_decode_reference(q, pool.buffers(0), bt_ref, kv_len_ref, scale=scale)
        torch.testing.assert_close(cold_o, ref_o, atol=1e-4, rtol=1e-4)
    finally:
        mgr.close()


@pytest.mark.gpu
def test_sealkv_arena_doorbell_cold_smem_e2e_cuda(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(37)
    assert load_native_kernels() is not None
    spec = SealKVSpec(
        num_layers=2,
        num_kv_heads=2,
        head_dim=64,
        dtype=DType.BF16,
        codec=SEALKV_K4V4_CODEC,
        sink_blocks=1,
        window_blocks=1,
    )
    pool = SealKVPool(spec, num_raw_blocks=8, num_sealed_blocks=8, device="cuda")
    arena = ArenaSealLog(tmp_path / "arena_cuda", max_bytes=4 * 1024 * 1024, enable_doorbell=True)
    payload_bytes = (
        spec.num_layers * spec.num_kv_heads * (spec.k_record_bytes + spec.v_record_bytes)
    )
    slot_bytes = div_ceil(payload_bytes + 32, ARENA_PAGE_BYTES) * ARENA_PAGE_BYTES
    ring = ZeroBouncePinnedRing(num_slots=4, slot_bytes=slot_bytes, register_cuda=True)
    mgr = SealKVSessionManager(
        pool,
        model_id="test-arena-cuda",
        enable_prefix_cache=True,
        arena_log=arena,
        pinned_ring=ring,
        auto_spill_to_arena=True,
    )
    try:
        assert arena.io_link.has_doorbell
        tokens = list(range(100, 100 + 4 * SEALKV_BLOCK_SIZE))
        mgr.admit("req-cuda", tokens)
        for b in range(1, 5):
            pool._raw_k[:, b].normal_(0.0, 0.5)
            pool._raw_v[:, b].normal_(0.0, 0.5)
        assert mgr.seal_eligible("req-cuda") == 2

        digests = mgr.block_digests("req-cuda", 4)[1:3]
        q = torch.randn(1, 4, 64, dtype=torch.bfloat16, device="cuda")
        scale = 64**-0.5
        cold_o, _m, cold_l = mgr.attend_cold_from_arena(0, q, digests, scale=scale)
        torch.cuda.synchronize()
        assert torch.isfinite(cold_o).all()
        assert (cold_l > 0).all()

        req_blocks = mgr._requests["req-cuda"].signed_blocks[1:3]
        bt_ref = torch.tensor([req_blocks], dtype=torch.int32, device="cuda")
        kv_len_ref = torch.tensor([2 * SEALKV_BLOCK_SIZE], dtype=torch.int32, device="cuda")
        ref_o = sealkv_decode_reference(q, pool.buffers(0), bt_ref, kv_len_ref, scale=scale)
        torch.testing.assert_close(cold_o.float(), ref_o.float(), atol=5e-2, rtol=5e-2)
    finally:
        mgr.close()


@pytest.mark.unit
def test_hybrid_state_slots_launchable_in_decode_only() -> None:
    from ayaka.execution.runner import ModelRunner

    class _DummyRunner:
        _verify_scratch = None
        _sealkv_manager = None

        def can_run_ahead(self, _rid: str) -> bool:
            return True

    decode_hybrid = StepInput(
        step_id=1,
        mode=ForwardMode.DECODE,
        request_ids=(RequestId("r1"),),
        batch_rows=(0,),
        rows_per_request=(1,),
        start_positions=(10,),
        tokens=((42,),),
        need_logits=(True,),
        sampling_params=(SamplingParams(temperature=0.0),),
        state_slots=(1,),
    )
    prefill_hybrid = StepInput(
        step_id=2,
        mode=ForwardMode.PREFILL,
        request_ids=(RequestId("r1"),),
        batch_rows=(0,),
        rows_per_request=(3,),
        start_positions=(0,),
        tokens=((1, 2, 3),),
        need_logits=(True,),
        sampling_params=(SamplingParams(temperature=0.0),),
        state_slots=(1,),
    )
    assert ModelRunner.launchable(_DummyRunner(), decode_hybrid) is True  # type: ignore[arg-type]
    assert ModelRunner.launchable(_DummyRunner(), prefill_hybrid) is False  # type: ignore[arg-type]


@pytest.mark.unit
def test_native_lib_env_override_and_missing_warning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake_lib = tmp_path / "custom_kernels.so"
    fake_lib.write_bytes(b"")
    monkeypatch.setenv("AYAKA_CUDA_KERNELS_LIB", str(fake_lib))
    assert native_kernels_path() == fake_lib

    # Verify reload warning path when pointed at an empty directory
    monkeypatch.delenv("AYAKA_CUDA_KERNELS_LIB", raising=False)
    monkeypatch.setenv("AYAKA_NATIVE_LIB_DIR", str(tmp_path / "nonexistent"))
    import ayaka.utils.native_lib as native_lib_mod

    monkeypatch.setattr(native_lib_mod, "_candidate_dirs", lambda: (tmp_path / "nonexistent",))
    monkeypatch.setattr(native_lib_mod, "_warned_missing", False)
    with caplog.at_level(logging.WARNING, logger="ayaka.native_lib"):
        assert load_native_kernels(reload=True) is None
    assert any("native CUDA kernel library not found" in rec.message for rec in caplog.records)
    # Restore real cached library for subsequent tests
    monkeypatch.undo()
    load_native_kernels(reload=True)
    assert time.monotonic() > 0


@pytest.mark.unit
def test_cpu_fp8_block128_gemv_and_paged_pool_fp8_cold_host() -> None:
    """AVX-512/AVX2 block-128x128 FP8 CPU GEMV matches exact dequant and runs FP8 cold experts."""
    from ayaka.memory.cpu_simd import cpu_fp8_block128_gemv

    torch.manual_seed(55)
    ops = load_backend(["torch"], dtype=DType.FP32, device="cpu")
    x = torch.randn(2, 128, dtype=torch.float32)
    w_gu = (torch.randn(4, 256, 128) * 0.5).to(torch.float8_e4m3fn)
    s_gu = torch.rand(4, 2, 1, dtype=torch.float32) * 0.25 + 0.05
    w_dn = (torch.randn(4, 128, 128) * 0.5).to(torch.float8_e4m3fn)
    s_dn = torch.rand(4, 1, 1, dtype=torch.float32) * 0.25 + 0.05

    # Exact GEMV parity against expanded float32 reference
    ref = torch.nn.functional.linear(
        x, w_gu[0].float() * s_gu[0].repeat_interleave(128, 0).repeat_interleave(128, 1)
    )
    got = cpu_fp8_block128_gemv(x, w_gu[0], s_gu[0])
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)

    # PagedExpertPool FP8 cold host execution matches standard FP8 slot execution
    pool_cold = PagedExpertPool(
        slots=2,
        num_layers=1,
        num_experts=4,
        hidden_size=128,
        intermediate_size=128,
        dtype=torch.float32,
        device="cpu",
        host_compute_max_rows=2,
        fp8=True,
    )
    pool_std = PagedExpertPool(
        slots=4,
        num_layers=1,
        num_experts=4,
        hidden_size=128,
        intermediate_size=128,
        dtype=torch.float32,
        device="cpu",
        host_compute_max_rows=0,
        fp8=True,
    )
    ids = torch.tensor([[0, 2], [1, 2]], dtype=torch.int32)
    weights = torch.tensor([[0.6, 0.4], [0.3, 0.7]], dtype=torch.float32)
    pool_cold.stage_experts(0, [2], w_gu, w_dn, scales=(s_gu, s_dn))
    out_cold = pool_cold.dispatch_exact(
        0, x, w_gu, w_dn, weights, ids, ops.moe.expert_rows, scales=(s_gu, s_dn)
    )
    out_std = pool_std.dispatch_exact(
        0, x, w_gu, w_dn, weights, ids, ops.moe.expert_rows, scales=(s_gu, s_dn)
    )
    assert pool_cold.host_compute_calls == 2  # experts 0 and 1 ran on CPU AVX-512/AVX2
    torch.testing.assert_close(out_cold, out_std, atol=1e-4, rtol=1e-4)


@pytest.mark.unit
def test_fp8_block128_weight_units_match_paged_pool_slab_bytes() -> None:
    """Phase P5 FP8 block-128 ROUTED units match PagedExpertPool's 4-slice contiguous slab."""
    from ayaka.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration
    from ayaka.weights.quant import read_quant_format

    cfg = ModelConfig(
        architecture="Qwen3_5MoeForConditionalGeneration",
        hidden_size=128,
        intermediate_size=128,
        num_layers=1,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=32,
        vocab_size=256,
        max_position_embeddings=256,
        norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=False,
        rope_theta=1_000_000.0,
        num_experts=4,
        experts_per_token=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
    )
    quant = read_quant_format(
        {
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
            }
        }
    )
    ops = load_backend(["torch"], dtype=DType.BF16, device="cpu")
    model = Qwen3_5MoeForConditionalGeneration(
        cfg, ops=ops, dtype=DType.BF16, device="meta", quant=quant
    )
    units = model.weight_units()
    routed = [u for u in units if u.access.value == "routed"]
    assert len(routed) == 4
    assert len(routed[0].slices) == 4
    pool = PagedExpertPool(
        slots=4,
        num_layers=1,
        num_experts=4,
        hidden_size=128,
        intermediate_size=128,
        dtype=torch.bfloat16,
        device="cpu",
        fp8=True,
        contiguous=True,
    )
    assert routed[0].slab_bytes == pool.slab_bytes


@pytest.mark.gpu
def test_torch_backend_uses_triton_gdn_and_conv1d_decode_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from ayaka.ops.backends.torch.linear_attention import causal_conv1d

    torch.manual_seed(61)
    b, hk, hv, kd, vd = 2, 4, 8, 64, 64
    q = torch.randn(b, hk, kd, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(b, hk, kd, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(b, hv, vd, dtype=torch.bfloat16, device="cuda")
    g = -torch.rand(b, hv, dtype=torch.float32, device="cuda") * 0.5
    beta = torch.sigmoid(torch.randn(b, hv, dtype=torch.float32, device="cuda"))
    init_state = torch.randn(hv, kd, vd, dtype=torch.float32, device="cuda") * 0.1

    ssm = torch.zeros(3, hv, kd, vd, dtype=torch.float32, device="cuda")
    ssm[1].copy_(init_state)
    ssm[2].copy_(init_state)
    out = torch.empty(b, hv, vd, dtype=torch.bfloat16, device="cuda")
    gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        ssm,
        torch.tensor([1, 2], dtype=torch.int32, device="cuda"),
        torch.empty(0, dtype=torch.int32, device="cuda"),
        is_prefill=False,
        scale=None,
        use_qk_l2norm=True,
        out=out,
    )
    for i in range(b):
        ref_y, ref_s = _gdn_reference_token_loop(
            q[i : i + 1].cpu(),
            k[i : i + 1].cpu(),
            v[i : i + 1].cpu(),
            g[i : i + 1].cpu(),
            beta[i : i + 1].cpu(),
            init_state.cpu(),
        )
        torch.testing.assert_close(out[i : i + 1].cpu().float(), ref_y, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(ssm[i + 1].cpu(), ref_s, atol=1e-3, rtol=1e-3)

    # Verify causal_conv1d Triton decode parity
    c_dim, k_sz = 256, 4
    xc = torch.randn(b, c_dim, dtype=torch.bfloat16, device="cuda")
    wc = torch.randn(c_dim, k_sz, dtype=torch.bfloat16, device="cuda")
    cs = torch.randn(3, c_dim, k_sz, dtype=torch.bfloat16, device="cuda")
    cs_ref = cs.clone()
    out_c = torch.empty_like(xc)
    causal_conv1d(
        xc,
        wc,
        cs,
        torch.tensor([1, 2], dtype=torch.int32, device="cuda"),
        torch.empty(0, dtype=torch.int32, device="cuda"),
        is_prefill=False,
        out=out_c,
    )
    updated = torch.cat([cs_ref[1:3, :, 1:], xc.unsqueeze(-1)], dim=-1)
    ref_c = torch.nn.functional.silu((updated.float() * wc.float()[None]).sum(dim=-1)).to(
        torch.bfloat16
    )
    torch.testing.assert_close(out_c, ref_c, atol=2e-2, rtol=2e-2)
