"""Unit and RTX 3050 GPU tests for Wave 4: In-Graph Paged Experts and SplitGatedMLP."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.layers.ffn.dense import GatedMLP, SplitGatedMLP  # noqa: E402
from ayaka.layers.ffn.moe import MoEBlock  # noqa: E402
from ayaka.memory.expert_pool import PagedExpertPool  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.scheduler.roofline import (  # noqa: E402
    ExecutionPath,
    HardwareProfile,
    OnlineRooflineSwitcher,
    SpilledSegment,
)
from ayaka.utils.dtypes import DType  # noqa: E402

pytestmark = pytest.mark.unit


def _copy_moe_weights(src: MoEBlock, dst: MoEBlock) -> None:
    with torch.no_grad():
        dst.gate.weight.copy_(src.gate.weight.to(dst.gate.weight.device))
        dst.experts.gate_up_proj.copy_(src.experts.gate_up_proj.to(dst.experts.gate_up_proj.device))
        dst.experts.down_proj.copy_(src.experts.down_proj.to(dst.experts.down_proj.device))


def test_paged_expert_pool_exact_parity_lfu_and_host_cold_cpu() -> None:
    torch.manual_seed(7)
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    h, inner, n_exp, top_k = 32, 64, 8, 2

    ref = MoEBlock(h, inner, n_exp, top_k, renormalize=True, ops=ops, dtype=torch.float32)
    with torch.no_grad():
        for p in ref.parameters():
            p.normal_(0.0, 0.15)

    # 3 VRAM slots for 8 experts, with cold host-CPU fallback for <= 1 token per cold expert.
    pool = PagedExpertPool(
        slots=3,
        num_layers=2,
        num_experts=n_exp,
        hidden_size=h,
        intermediate_size=inner,
        dtype=torch.float32,
        device="cpu",
        host_compute_max_rows=1,
    )
    paged = MoEBlock(
        h,
        inner,
        n_exp,
        top_k,
        renormalize=True,
        ops=ops,
        dtype=torch.float32,
        device="cpu",
        expert_pool=pool,
        layer_id=0,
    )
    _copy_moe_weights(ref, paged)

    # Warm up hot experts 0 and 1 repeatedly so LFU-EMA retains them over cold experts.
    gu_host, dn_host = paged.experts.stacked()
    for _ in range(5):
        pool.stage_experts(0, [0, 1], gu_host, dn_host)

    # Stage cold experts 2, 3, 4 one by one -> only slot 3 rotates; hot 0 & 1 stay resident!
    for cold in (2, 3, 4):
        pool.stage_experts(0, [cold], gu_host, dn_host)
    assert pool.slot_of(0, 0) > 0
    assert pool.slot_of(0, 1) > 0
    assert pool.stats().evictions >= 2

    # Exact forward parity across batch sizes M=1 (hits + host cold) and M=8 (hits + GPU misses).
    for m in (1, 8):
        x = torch.randn(m, h, dtype=torch.float32)
        y_ref = ref(x)
        y_paged = paged(x)
        assert torch.allclose(y_paged, y_ref, atol=1e-5, rtol=1e-5)

    st = pool.stats()
    assert st.hits + st.misses > 0
    assert st.hit_rate >= 0.0


@pytest.mark.parametrize("activation", ["silu", "gelu", "gelu_tanh"])
def test_split_gated_mlp_exact_parity_cpu(activation: Any) -> None:
    torch.manual_seed(13)
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    h, inner = 32, 96
    dense = GatedMLP(h, inner, activation=activation, ops=ops, dtype=torch.float32)
    with torch.no_grad():
        for p in dense.parameters():
            p.normal_(0.0, 0.15)

    split = SplitGatedMLP.from_gated_mlp(
        dense,
        vram_channels=32,
        ops=ops,
        activation=activation,
        stream_chunks=3,
        host_compute_max_rows=2,
    )
    x_low = torch.randn(2, h, dtype=torch.float32)
    x_high = torch.randn(8, h, dtype=torch.float32)

    assert torch.allclose(split(x_low), dense(x_low), atol=1e-5, rtol=1e-5)
    assert split.host_compute_steps == 1
    assert split.stream_steps == 0

    assert torch.allclose(split(x_high), dense(x_high), atol=1e-5, rtol=1e-5)
    assert split.stream_steps == 1


def test_split_gated_mlp_roofline_switcher_and_edge_splits() -> None:
    torch.manual_seed(21)
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    h, inner = 32, 64
    dense = GatedMLP(h, inner, activation="silu", ops=ops, dtype=torch.float32)
    with torch.no_grad():
        for p in dense.parameters():
            p.normal_(0.0, 0.15)

    hw = HardwareProfile(
        bw_pcie_bps=16e9,
        bw_cpu_bps=80e9,
        bw_dram_total_bps=80e9,
        f_cpu_flops=2e12,
    )
    switcher = OnlineRooflineSwitcher(hw, hysteresis_steps=1)

    def _route(rows: int, host_bytes: int) -> bool:
        seg = SpilledSegment(
            nbytes=max(host_bytes, 64 * 1024 * 1024),
            bits=4.0,
        )
        return switcher.decide(seg, b_eff=rows).path is ExecutionPath.CPU

    split = SplitGatedMLP.from_gated_mlp(
        dense, vram_channels=16, ops=ops, route_host_compute=_route
    )
    x1 = torch.randn(1, h)
    x128 = torch.randn(128, h)
    assert torch.allclose(split(x1), dense(x1), atol=1e-5, rtol=1e-5)
    assert split.host_compute_steps == 1
    assert torch.allclose(split(x128), dense(x128), atol=1e-5, rtol=1e-5)
    assert split.stream_steps == 1

    # Edge cases: 0% VRAM (all host) and 100% VRAM (all device)
    all_host = SplitGatedMLP.from_gated_mlp(dense, vram_channels=0, ops=ops)
    all_vram = SplitGatedMLP.from_gated_mlp(dense, vram_channels=inner, ops=ops)
    assert torch.allclose(all_host(x1), dense(x1), atol=1e-5, rtol=1e-5)
    assert torch.allclose(all_vram(x1), dense(x1), atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
def test_single_token_expert_batch_independent_of_slot_hits() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(7)
    ops = load_backend(("torch",), device="cuda", dtype=DType.FP16, cuda_graph=False)
    pool = PagedExpertPool(
        4, 1, 4, 1024, 3072, dtype=torch.float16, device="cuda", host_compute_max_rows=0
    )
    gu = torch.randn((4, 6144, 1024), dtype=torch.float16).mul_(0.03).pin_memory()
    down = torch.randn((4, 1024, 3072), dtype=torch.float16).mul_(0.02).pin_memory()
    x = torch.randn(1, 1024, dtype=torch.float16, device="cuda")
    ids = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    weights = torch.tensor([[0.625, 0.375]], device="cuda")
    pool.prefetch_layer(0, [0], gu, down)
    calls: list[int] = []

    def run(rows: Any, gate: Any, proj: Any, slots: Any) -> Any:
        calls.append(len(slots))
        return ops.moe.expert_rows(rows, gate, proj, slots)

    mixed = pool.dispatch_exact(0, x, gu, down, weights, ids, run)
    hot = pool.dispatch_exact(0, x, gu, down, weights, ids, run)
    assert calls == [2, 2]
    assert pool.stats().hits == 3
    torch.testing.assert_close(mixed, hot, atol=0, rtol=0)


def test_paged_pool_pinned_slots_limit_batch_size() -> None:
    torch.manual_seed(11)
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    pool = PagedExpertPool(
        4, 2, 4, 16, 32, dtype=torch.float32, device="cpu", host_compute_max_rows=0
    )
    gu0 = torch.randn((4, 64, 16), dtype=torch.float32) * 0.1
    dn0 = torch.randn((4, 16, 32), dtype=torch.float32) * 0.1
    gu1 = torch.randn((4, 64, 16), dtype=torch.float32) * 0.1
    dn1 = torch.randn((4, 16, 32), dtype=torch.float32) * 0.1
    pool.stage_experts(0, [0, 1, 2], gu0, dn0, pin=True)

    x = torch.randn(1, 16, dtype=torch.float32)
    ids = torch.tensor([[0, 1]], dtype=torch.int32)
    weights = torch.tensor([[0.6, 0.4]], dtype=torch.float32)
    calls: list[int] = []

    def run(rows: Any, gate: Any, proj: Any, slots: Any) -> Any:
        calls.append(len(slots))
        return ops.moe.expert_rows(rows, gate, proj, slots)

    out = pool.dispatch_exact(1, x, gu1, dn1, weights, ids, run)
    ref_each = ops.moe.expert_rows(
        x.repeat(2, 1), gu1, dn1, torch.tensor([0, 1], dtype=torch.int32)
    )
    ref = (ref_each.view(1, 2, 16) * weights.unsqueeze(-1)).sum(dim=1)
    assert calls == [1, 1]
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
def test_single_token_dispatch_respects_pinned_slots() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(17)
    ops = load_backend(("torch",), device="cuda", dtype=DType.FP16, cuda_graph=False)
    pool = PagedExpertPool(
        4, 2, 4, 64, 128, dtype=torch.float16, device="cuda", host_compute_max_rows=0
    )
    gu0 = torch.randn((4, 256, 64), dtype=torch.float16).mul_(0.05).pin_memory()
    dn0 = torch.randn((4, 64, 128), dtype=torch.float16).mul_(0.05).pin_memory()
    gu1 = torch.randn((4, 256, 64), dtype=torch.float16).mul_(0.05).pin_memory()
    dn1 = torch.randn((4, 64, 128), dtype=torch.float16).mul_(0.05).pin_memory()
    pool.stage_experts(0, [0, 1, 2], gu0, dn0, pin=True)

    x = torch.randn(1, 64, dtype=torch.float16, device="cuda")
    weights = torch.tensor([[0.625, 0.375]], device="cuda")
    calls: list[int] = []

    def run(rows: Any, gate: Any, proj: Any, slots: Any) -> Any:
        calls.append(len(slots))
        return ops.moe.expert_rows(rows, gate, proj, slots)

    # Disjoint misses: 3 pinned + 2 misses > capacity(4), so must stage 1 miss at a time.
    out1 = pool.dispatch_exact(
        1, x, gu1, dn1, weights, torch.tensor([[0, 1]], dtype=torch.int32, device="cuda"), run
    )
    ref1_each = ops.moe.expert_rows(
        x.repeat(2, 1),
        gu1.cuda(),
        dn1.cuda(),
        torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
    )
    ref1 = (ref1_each.float().view(1, 2, 64) * weights.unsqueeze(-1)).sum(dim=1).half()
    assert calls == [1, 1]
    torch.testing.assert_close(out1, ref1, atol=1e-2, rtol=1e-2)

    # Overlapping pinned hit (0, 0) + miss (0, 3): {(0,0),(0,3)} | _pinned has size 4 == capacity.
    calls.clear()
    out0 = pool.dispatch_exact(
        0, x, gu0, dn0, weights, torch.tensor([[0, 3]], dtype=torch.int32, device="cuda"), run
    )
    ref0_each = ops.moe.expert_rows(
        x.repeat(2, 1),
        gu0.cuda(),
        dn0.cuda(),
        torch.tensor([0, 3], dtype=torch.int32, device="cuda"),
    )
    ref0 = (ref0_each.float().view(1, 2, 64) * weights.unsqueeze(-1)).sum(dim=1).half()
    assert calls == [2]
    torch.testing.assert_close(out0, ref0, atol=0, rtol=0)

    # Multi-row async DMA path with pinned slots (capacity=4, 3 pinned -> unpinned_cap=1).
    x2 = x.repeat(2, 1)
    w2 = weights.repeat(2, 1)
    out2 = pool.dispatch_exact(
        1,
        x2,
        gu1,
        dn1,
        w2,
        torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device="cuda"),
        ops.moe.expert_rows,
    )
    assert out2.shape == (2, 64)


@pytest.mark.gpu
def test_pending_prefetch_cross_stream_dma_synchronization() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(23)
    ops = load_backend(("torch",), device="cuda", dtype=DType.FP16, cuda_graph=False)
    h, inner = 1024, 4096
    pool = PagedExpertPool(
        2, 2, 2, h, inner, dtype=torch.float16, device="cuda", host_compute_max_rows=0
    )
    gu0 = torch.randn((2, 2 * inner, h), dtype=torch.float16).mul_(0.02).pin_memory()
    dn0 = torch.randn((2, h, inner), dtype=torch.float16).mul_(0.02).pin_memory()
    gu1 = torch.randn((2, 2 * inner, h), dtype=torch.float16).mul_(0.02).pin_memory()
    dn1 = torch.randn((2, h, inner), dtype=torch.float16).mul_(0.02).pin_memory()

    x = torch.randn(1, h, dtype=torch.float16, device="cuda")
    ids = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    weights = torch.tensor([[0.6, 0.4]], device="cuda")

    gu0_dev, dn0_dev = gu0.cuda(), dn0.cuda()
    gu1_dev, dn1_dev = gu1.cuda(), dn1.cuda()
    ref0 = (
        (
            (
                ops.moe.expert_rows(x.repeat(2, 1), gu0_dev, dn0_dev, ids.reshape(-1))
                .float()
                .view(1, 2, h)
            )
            * weights.unsqueeze(-1)
        )
        .sum(dim=1)
        .half()
    )
    ref1 = (
        (
            (
                ops.moe.expert_rows(x.repeat(2, 1), gu1_dev, dn1_dev, ids.reshape(-1))
                .float()
                .view(1, 2, h)
            )
            * weights.unsqueeze(-1)
        )
        .sum(dim=1)
        .half()
    )

    # 1) Pending prefetch_layer(1) on _dma_stream while dispatch_exact(0) evicts those slots
    #    and writes on compute_stream (single-token path).
    for _ in range(4):
        pool.clear()
        pool.prefetch_layer(1, [0, 1], gu1, dn1)
        out0 = pool.dispatch_exact(0, x, gu0, dn0, weights, ids, ops.moe.expert_rows)
        torch.testing.assert_close(out0, ref0, atol=0, rtol=0)

    # 2) In-flight compute_stream reads of layer 0 slots while prefetch_layer(1) evicts
    #    those slots onto _dma_stream.
    x_batch = x.repeat(16, 1)
    w_batch = weights.repeat(16, 1)
    ids_batch = ids.repeat(16, 1)
    ref0_batch = ref0.repeat(16, 1)
    pool.clear()
    pool.stage_experts(0, [0, 1], gu0, dn0)
    queued_outputs = [
        pool.dispatch_exact(0, x_batch, gu0, dn0, w_batch, ids_batch, ops.moe.expert_rows)
        for _ in range(6)
    ]
    pool.prefetch_layer(1, [0, 1], gu1, dn1)
    out1 = pool.dispatch_exact(1, x, gu1, dn1, weights, ids, ops.moe.expert_rows)
    torch.cuda.synchronize()
    for out0_b in queued_outputs:
        torch.testing.assert_close(out0_b, ref0_batch, atol=0, rtol=0)
    torch.testing.assert_close(out1, ref1, atol=0, rtol=0)

    # 3) prefetch_layer(0) followed by synchronous stage_experts(0, hit, pin=True) must wait
    #    for the pending DMA before compute_stream reads the slot.
    pool.clear()
    pool.prefetch_layer(0, [0], gu0, dn0)
    pool.stage_experts(0, [0], gu0, dn0, pin=True, async_dma=False)
    slot = pool.slot_of(0, 0)
    torch.testing.assert_close(pool.gate_up[slot], gu0_dev[0], atol=0, rtol=0)


@pytest.mark.gpu
def test_paged_experts_in_graph_cuda_and_async_prefetch() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(42)
    ops = load_backend(("torch",), device="cuda", dtype=DType.BF16, cuda_graph=True)
    h, inner, n_exp, top_k = 64, 128, 8, 2

    ref0 = MoEBlock(
        h, inner, n_exp, top_k, renormalize=True, ops=ops, dtype=torch.bfloat16, device="cuda"
    )
    ref1 = MoEBlock(
        h, inner, n_exp, top_k, renormalize=True, ops=ops, dtype=torch.bfloat16, device="cuda"
    )
    with torch.no_grad():
        for p in (*ref0.parameters(), *ref1.parameters()):
            p.normal_(0.0, 0.1)

    # Pool holds 8 slots shared across 2 layers (16 total experts -> 50% VRAM budget).
    pool = PagedExpertPool(
        slots=8,
        num_layers=2,
        num_experts=n_exp,
        hidden_size=h,
        intermediate_size=inner,
        dtype=torch.bfloat16,
        device="cuda",
        host_compute_max_rows=1,
    )
    moe0 = MoEBlock(
        h,
        inner,
        n_exp,
        top_k,
        renormalize=True,
        ops=ops,
        dtype=torch.bfloat16,
        device="cuda",
        expert_pool=pool,
        layer_id=0,
    )
    moe1 = MoEBlock(
        h,
        inner,
        n_exp,
        top_k,
        renormalize=True,
        ops=ops,
        dtype=torch.bfloat16,
        device="cuda",
        expert_pool=pool,
        layer_id=1,
    )
    _copy_moe_weights(ref0, moe0)
    _copy_moe_weights(ref1, moe1)

    # 1) Async DMA prefetch of Layer 1 while Layer 0 runs -> exact parity on both layers!
    x = torch.randn(4, h, device="cuda", dtype=torch.bfloat16)
    gu1, dn1 = moe1.experts.stacked()
    pool.prefetch_layer(1, list(range(4)), gu1, dn1)
    y0 = moe0(x)
    y1 = moe1(x)
    torch.cuda.synchronize()
    assert torch.allclose(y0, ref0(x), atol=5e-2, rtol=5e-2)
    assert torch.allclose(y1, ref1(x), atol=5e-2, rtol=5e-2)
    assert pool.stats().prefetches > 0

    # 2) In-Graph CUDA Graph Capture & Replay via fixed-address slot_table!
    pool.clear()
    gu0, dn0 = moe0.experts.stacked()
    pool.stage_experts(0, list(range(n_exp)), gu0, dn0, pin=True)
    torch.cuda.synchronize()

    static_x = torch.randn(2, h, device="cuda", dtype=torch.bfloat16)
    # Warmup before capture
    _ = moe0(static_x)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = moe0(static_x)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.allclose(static_out, ref0(static_x), atol=5e-2, rtol=5e-2)

    # Mutate input & replay the SAME graph (proving in-graph indirection works cleanly!)
    new_x = torch.randn(2, h, device="cuda", dtype=torch.bfloat16)
    static_x.copy_(new_x)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.allclose(static_out, ref0(new_x), atol=5e-2, rtol=5e-2)


@pytest.mark.gpu
def test_split_gated_mlp_cuda_double_buffered_stream_and_host_compute() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(99)
    ops = load_backend(("torch",), device="cuda", dtype=DType.BF16)
    h, inner = 128, 512
    dense = GatedMLP(h, inner, activation="silu", ops=ops, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        for p in dense.parameters():
            p.normal_(0.0, 0.08)

    split = SplitGatedMLP.from_gated_mlp(
        dense,
        vram_channels=192,
        ops=ops,
        activation="silu",
        stream_chunks=4,
        host_compute_max_rows=2,
    )
    x_decode = torch.randn(1, h, device="cuda", dtype=torch.bfloat16)
    x_verify = torch.randn(16, h, device="cuda", dtype=torch.bfloat16)

    y_dec = split(x_decode)
    y_ver = split(x_verify)
    torch.cuda.synchronize()

    assert split.host_compute_steps == 1
    assert split.stream_steps == 1
    assert torch.allclose(y_dec, dense(x_decode), atol=5e-2, rtol=5e-2)
    assert torch.allclose(y_ver, dense(x_verify), atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("bad", ["missing", "dtype", "shape", "weights", "late_id"])
def test_fp8_validation_precedes_eviction(bad: str) -> None:
    pool = PagedExpertPool(1, 1, 2, 128, 128, dtype=torch.float32, device="cpu", fp8=True)
    gu = torch.ones((2, 256, 128), dtype=torch.float8_e4m3fn)
    dn = torch.ones((2, 128, 128), dtype=torch.float8_e4m3fn)
    scales = (torch.full((2, 2, 1), 2.0), torch.full((2, 1, 1), 3.0))
    with pytest.raises(ValueError, match="scales"):
        pool.stage_experts(0, [0], gu, dn)
    assert pool.stage_experts(0, [0], gu, dn, scales=scales) == 1
    before = pool.stats()
    invalid = {
        "missing": None,
        "dtype": (scales[0], scales[1].half()),
        "shape": (scales[0], scales[1][:1]),
    }.get(bad, scales)
    with pytest.raises(ValueError, match=r"scales|weights|expert_id"):
        pool.stage_experts(
            0,
            [1, 2] if bad == "late_id" else [1],
            gu.float() if bad == "weights" else gu,
            dn,
            scales=invalid,
        )
    with pytest.raises(ValueError, match="scales"):
        pool.dispatch_exact(
            0,
            torch.ones(1, 128),
            gu,
            dn,
            torch.ones(1, 1),
            torch.tensor([[1]]),
            lambda *args: torch.empty(0),
        )
    assert pool.stats() == before
    assert pool.slot_of(0, 0) == 1
    assert pool.slot_of(0, 1) == 0
    scales[0][1].fill_(4.0)
    pool.stage_experts(0, [1], gu, dn, scales=scales)
    assert pool.gate_up_scale is not None
    torch.testing.assert_close(pool.gate_up_scale[1], scales[0][1])


@pytest.mark.parametrize("slots", [2, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a_paged_prefill_multiplies_each_expert_once_like_the_resident_path(
    slots: int, dtype: Any
) -> None:
    torch.manual_seed(5)
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    h, inner, count, top_k, rows = 32, 64, 8, 2, 96
    gu = (torch.randn(count, 2 * inner, h) * 0.1).to(dtype)
    down = (torch.randn(count, h, inner) * 0.1).to(dtype)
    x = torch.randn(rows, h).to(dtype)
    ids = torch.stack([torch.randperm(count)[:top_k] for _ in range(rows)]).int()
    weights = torch.rand(rows, top_k)
    pool = PagedExpertPool(slots, 1, count, h, inner, dtype=dtype, device="cpu")

    def gathered(*_: Any) -> Any:
        raise AssertionError("a prefill group must not gather a weight copy per route")

    if slots < count:  # several groups: each is still far above the gathering limit
        assert rows * top_k * slots / count > 32
    paged = pool.dispatch_exact(0, x, gu, down, weights, ids, gathered)

    resident = torch.empty_like(x)
    ops.moe.experts(x, gu, down, weights, ids, resident)
    # The same products over the same rows, so nothing may differ, not even by rounding.
    torch.testing.assert_close(paged, resident, atol=0, rtol=0)


def test_split_gated_mlp_rejects_quantized_and_biased_projections() -> None:
    from ayaka.layers.quantization.fp8 import Fp8Method
    from ayaka.layers.quantization.lut2 import Lut2Method
    from ayaka.layers.quantization.lut3 import Lut3Method
    from ayaka.layers.quantization.w4a16 import W4A16Method
    from ayaka.weights.quant import QuantFormat

    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    fp8_fmt = QuantFormat(
        producer="fp8",
        weight_dtype=DType.FP8_E4M3,
        scale_layout="block",
        block=(16, 16),
        scale_name="weight_scale_inv",
    )
    w4_fmt = QuantFormat(
        producer="awq",
        weight_dtype=DType.INT4,
        scale_layout="group",
        block=None,
        scale_name="scales",
        group_size=32,
        weight_name="qweight",
        zero_point_name="qzeros",
        symmetric=False,
        packing="awq",
    )
    lut2_fmt = QuantFormat(
        producer="lut2",
        weight_dtype=DType.INT2,
        scale_layout="group",
        block=None,
        scale_name="weight_scale",
        group_size=32,
        weight_name="weight_packed",
        packing="lut2",
    )
    lut3_fmt = QuantFormat(
        producer="lut3",
        weight_dtype=DType.INT3,
        scale_layout="group",
        block=None,
        scale_name="weight_scale",
        group_size=32,
        weight_name="weight_packed",
        packing="lut3",
    )

    with pytest.raises(ValueError, match="unquantized"):
        SplitGatedMLP(
            32,
            64,
            vram_channels=32,
            ops=ops,
            dtype=torch.float32,
            quant=Fp8Method(fp8_fmt),
        )
    with pytest.raises(ValueError, match="unquantized"):
        SplitGatedMLP(
            32,
            64,
            vram_channels=32,
            ops=ops,
            dtype=torch.float32,
            down_quant=Fp8Method(fp8_fmt),
        )

    for method in (
        Fp8Method(fp8_fmt),
        W4A16Method(w4_fmt),
        Lut2Method(lut2_fmt),
        Lut3Method(lut3_fmt),
    ):
        quant_mlp = GatedMLP(
            32,
            64,
            ops=ops,
            dtype=torch.float32,
            device="cpu",
            quant=method,
        )
        with pytest.raises(ValueError, match="unquantized"):
            SplitGatedMLP.from_gated_mlp(quant_mlp, vram_channels=32, ops=ops)

    biased = GatedMLP(32, 64, bias=True, ops=ops, dtype=torch.float32, device="cpu")
    with pytest.raises(ValueError, match="bias-free"):
        SplitGatedMLP.from_gated_mlp(biased, vram_channels=32, ops=ops)
