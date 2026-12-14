"""Tests for PR-17 Piecewise CUDA Graphs and 1-step Async Overlap Scheduling."""

from __future__ import annotations

import importlib
import math
from typing import Any

import numpy as np
import pytest

from ayaka.core.types import KVLayoutKind


@pytest.mark.unit
def test_packed_metadata_slab_single_copy_and_stable_addresses_cpu() -> None:
    pytest.importorskip("torch")
    from ayaka.execution.async_overlap import DoubleBufferedStaging

    staging = DoubleBufferedStaging(max_rows=32, max_requests=8, device="cpu")
    slab0 = staging.begin_stage(0)
    ptr_tokens = slab0.device_tensor("tokens").data_ptr()
    ptr_temp = slab0.device_tensor("temperature").data_ptr()

    slab0.host_array("tokens")[:4] = np.array([10, 20, 30, 40], dtype=np.int64)
    slab0.host_array("temperature")[:4] = np.array([0.0, 0.7, 1.0, 0.0], dtype=np.float32)
    staging.commit_h2d(0)
    staging.wait_h2d_on_compute(0)

    assert slab0.device_tensor("tokens").data_ptr() == ptr_tokens
    assert slab0.device_tensor("temperature").data_ptr() == ptr_temp
    assert slab0.device_tensor("tokens")[:4].tolist() == [10, 20, 30, 40]

    staging.sampled_device_buffer(0)[:4].copy_(slab0.device_tensor("tokens")[:4] + 1)
    pending = staging.submit_readback(0, 4)
    assert pending.resolve() == [11, 21, 31, 41]


@pytest.mark.unit
@pytest.mark.parametrize("num_slots", [2, 3, 4])
def test_ring_staging_multi_slot_and_token_chaining_cpu(num_slots: int) -> None:
    torch = pytest.importorskip("torch")
    from ayaka.execution.async_overlap import RingStaging

    staging = RingStaging(max_rows=16, max_requests=4, device="cpu", num_slots=num_slots)
    assert staging.num_slots == num_slots

    # Simulate step 1 producing tokens [100, 200, 300], step 2 producing [400, 500].
    p1 = staging.copy_sampled_into_slot(
        staging.slot_index(1), torch.tensor([100, 200, 300], dtype=torch.int64), 3
    )
    p2 = staging.copy_sampled_into_slot(
        staging.slot_index(2), torch.tensor([400, 500], dtype=torch.int64), 2
    )
    assert p1.is_ready()
    assert p2.is_ready()
    assert p1.resolve() == [100, 200, 300]
    assert p2.resolve() == [400, 500]

    # Step 3 chains row 0 from (step 1, row 2), row 1 stays CPU-known (None),
    # and rows 2..3 chain from (step 2, rows 1 and 0) in swapped batch order!
    token_ids = torch.tensor([9, 42, 9, 9], dtype=torch.int64)
    staging.chain_prev_tokens(token_ids, [(1, 2), None, (2, 1), (2, 0)])
    assert token_ids.tolist() == [300, 42, 500, 400]


@pytest.mark.gpu
def test_double_buffered_async_overlap_on_cuda() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.execution.async_overlap import DoubleBufferedStaging

    staging = DoubleBufferedStaging(max_rows=16, max_requests=4, device="cuda")
    pending_prev = None
    expected_prev: list[int] | None = None

    for step_id in range(6):
        slot = staging.slot_index(step_id)
        slab = staging.begin_stage(slot)
        vals = [step_id * 100 + i for i in range(4)]
        slab.host_array("tokens")[:4] = vals
        staging.commit_h2d(slot)
        staging.wait_h2d_on_compute(slot)

        # Simulated GPU compute reading slot's tokens into sampled output
        staging.sampled_device_buffer(slot)[:4].copy_(slab.device_tensor("tokens")[:4] + 7)
        pending_cur = staging.submit_readback(slot, 4)

        # Resolve step t-1 while step t is already in flight (1-step async overlap)
        if pending_prev is not None and expected_prev is not None:
            assert pending_prev.resolve() == expected_prev
        pending_prev = pending_cur
        expected_prev = [v + 7 for v in vals]

    assert pending_prev is not None
    assert expected_prev is not None
    assert pending_prev.resolve() == expected_prev


@pytest.mark.gpu
def test_piecewise_cuda_graph_mixed_step_matches_eager() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.execution.piecewise_graph import PiecewiseGraphRunner, PiecewiseSegment
    from ayaka.ops.kvcache import RAW_CODEC, KVBuffers

    try:
        cuda_attn: Any = importlib.import_module("ayaka.ops.backends.cuda.attention")
        kernels: Any = importlib.import_module("ayaka.ops.backends.cuda.kernels")
    except ImportError:
        pytest.skip("cuda attention backend not installed")

    if not kernels.is_available():
        pytest.skip("ayaka_cuda_kernels not built")

    torch.manual_seed(55)
    device = torch.device("cuda")
    bucket_rows, hidden, num_heads, num_kv_heads, head_dim, block_size = 16, 256, 4, 2, 64, 16
    scale = 1.0 / math.sqrt(head_dim)

    w_q = torch.randn((hidden, num_heads * head_dim), dtype=torch.bfloat16, device=device) * 0.05
    w_o = torch.randn((num_heads * head_dim, hidden), dtype=torch.bfloat16, device=device) * 0.05
    w_ff1 = torch.randn((hidden, hidden * 2), dtype=torch.bfloat16, device=device) * 0.05
    w_ff2 = torch.randn((hidden * 2, hidden), dtype=torch.bfloat16, device=device) * 0.05

    kv_shape = (32, block_size, num_kv_heads, head_dim)
    k_cache = torch.randn(kv_shape, dtype=torch.bfloat16, device=device) * 0.2
    v_cache = torch.randn(kv_shape, dtype=torch.bfloat16, device=device) * 0.2
    kv_bufs = KVBuffers(k=k_cache, v=v_cache, layout=KVLayoutKind.NHD, codec=RAW_CODEC)

    # Fixed static activation buffers for piecewise CUDA Graph capture
    x_buf = torch.randn((bucket_rows, hidden), dtype=torch.bfloat16, device=device)
    q_buf = torch.empty((bucket_rows, num_heads, head_dim), dtype=torch.bfloat16, device=device)
    attn_out_buf = torch.empty_like(q_buf)
    y_buf = torch.empty_like(x_buf)

    meta = cuda_attn.mixed_graph_metadata(bucket_rows, 4, 8, block_size, device)
    rows_cpu = torch.tensor([10, 1, 5, 0], dtype=torch.int32)
    lens_cpu = torch.tensor([30, 48, 20, 0], dtype=torch.int32)
    bt_cpu = torch.randint(1, 32, (4, 8), dtype=torch.int32)
    bt_cpu[3] = 0
    cuda_attn.update_mixed_graph_metadata(meta, rows_cpu, lens_cpu, bt_cpu)

    def pre_attn() -> None:
        q_buf.copy_((x_buf @ w_q).view(bucket_rows, num_heads, head_dim))

    def run_mixed_attn() -> None:
        cuda_attn.attend(q_buf, kv_bufs, meta, attn_out_buf, scale=scale)

    def post_attn_mlp() -> None:
        h = x_buf + attn_out_buf.reshape(bucket_rows, num_heads * head_dim) @ w_o
        ff = torch.nn.functional.silu(h @ w_ff1) @ w_ff2
        y_buf.copy_(h + ff)

    # 1. Eager reference
    pre_attn()
    run_mixed_attn()
    post_attn_mlp()
    torch.cuda.synchronize()
    eager_ref = y_buf.clone()

    # 2. Piecewise CUDA Graph capture & replay with new MIXED lengths
    runner = PiecewiseGraphRunner(device=device)
    stat = runner.capture_piecewise(
        "mixed",
        bucket_rows,
        [PiecewiseSegment("pre_attn", pre_attn), PiecewiseSegment("post_attn_mlp", post_attn_mlp)],
        between_hooks=[run_mixed_attn],
    )
    assert stat.num_graphs == 2
    assert runner.pick_bucket("mixed", 12, piecewise=True) == bucket_rows

    y_buf.zero_()
    runner.replay_piecewise("mixed", bucket_rows, between_hooks=[run_mixed_attn])
    torch.cuda.synchronize()

    max_err = (eager_ref.float() - y_buf.float()).abs().max().item()
    assert max_err < 1e-2, f"piecewise graph vs eager mismatch: {max_err}"
