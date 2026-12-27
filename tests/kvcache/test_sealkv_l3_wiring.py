"""Tests for SealKV L3 ArenaSealLog, LookaheadCentroidIndex, and hybrid async decode."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.core.params import SamplingParams  # noqa: E402
from ayaka.core.types import ForwardMode, RequestId  # noqa: E402
from ayaka.execution.runner import ModelRunner  # noqa: E402
from ayaka.kvcache.io_link import ARENA_PAGE_BYTES, ArenaSealLog  # noqa: E402
from ayaka.kvcache.lookahead_index import LookaheadCentroidIndex  # noqa: E402
from ayaka.kvcache.sealkv import (  # noqa: E402
    SEALKV_BLOCK_SIZE,
    SEALKV_K4V4_CODEC,
    SealKVPool,
    SealKVSpec,
    sealkv_decode_reference,
)
from ayaka.kvcache.sealkv_manager import SealKVSessionManager  # noqa: E402
from ayaka.memory.pinned_ring import ZeroBouncePinnedRing  # noqa: E402
from ayaka.scheduler.step import StepInput  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.utils.math_utils import div_ceil  # noqa: E402
from ayaka.utils.native_lib import load_native_kernels  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path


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

    for b in range(1, 5):
        k_val = torch.randn(SEALKV_BLOCK_SIZE, 2, 64) * 0.1
        if b == 3:
            k_val.fill_(2.0)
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
    assert int(pred.cold_counts[0].item()) == 2
    assert pred.cold_block_indices[0, :2].tolist() == [3, 4]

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
        tokens = list(range(10, 10 + 4 * SEALKV_BLOCK_SIZE))
        mgr.admit("req-1", tokens)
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

        req_blocks = mgr._requests["req-1"].signed_blocks[1:3]
        bt_ref = torch.tensor([req_blocks], dtype=torch.int32)
        kv_len_ref = torch.tensor([2 * SEALKV_BLOCK_SIZE], dtype=torch.int32)
        ref_o = sealkv_decode_reference(q, pool.buffers(0), bt_ref, kv_len_ref, scale=scale)
        torch.testing.assert_close(cold_o, ref_o, atol=1e-4, rtol=1e-4)
    finally:
        mgr.close()


@pytest.mark.gpu
def test_sealkv_arena_doorbell_cold_smem_e2e_cuda(tmp_path: Path) -> None:
    if not torch.cuda.is_available() or load_native_kernels() is None:
        pytest.skip("CUDA or native library unavailable")
    torch.manual_seed(37)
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
