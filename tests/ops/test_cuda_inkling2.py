"""GPU parity and CUDA-Graph tests for Inkling 2 native CUDA MoE and RelativeAttention kernels."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.core.types import ForwardMode, KVLayoutKind  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.ops.backends.cuda import kernels as cuda_kernels  # noqa: E402
from ayaka.ops.backends.torch import relative_attention as torch_rel  # noqa: E402
from ayaka.ops.kvcache import FP8_E4M3_CODEC, RAW_CODEC, KVBuffers  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.weights.modelopt import (  # noqa: E402
    MXFP8,
    NVFP4,
    dequantize_modelopt_nvfp4,
    dequantize_mxfp8,
)

pytestmark = pytest.mark.gpu


def _require_cuda_dll() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if not cuda_kernels.is_available():
        pytest.skip("ayaka_cuda_kernels library not built")
    if not cuda_kernels.has_inkling_moe() or not cuda_kernels.has_relative_attention():
        pytest.skip("Inkling 2 CUDA kernels not present in loaded library")


def _reference_inkling_swiglu(hidden: Any, gate_cap: float, up_cap: float) -> Any:
    gate, up = hidden[..., ::2].float(), hidden[..., 1::2].float()
    capped = torch.tanh(gate / gate_cap) * gate_cap
    up_c = torch.tanh(up / up_cap) * up_cap
    return (capped * torch.sigmoid(gate) * up_c).to(hidden.dtype)


def _reference_moe(
    x: Any,
    gu_dense: Any,
    dn_dense: Any,
    ids: Any,
    weights: Any,
    *,
    gate_cap: float,
    up_cap: float,
) -> Any:
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    num_tokens, top_k = ids.shape
    for tok in range(num_tokens):
        for j in range(top_k):
            e = int(ids[tok, j].item())
            h = torch.nn.functional.linear(x[tok : tok + 1], gu_dense[e])
            a = _reference_inkling_swiglu(h, gate_cap, up_cap)
            y = torch.nn.functional.linear(a, dn_dense[e])
            out[tok] += y[0].float() * float(weights[tok, j].item())
    return out.to(x.dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dims", [(32, 32, 4, 2, 3), (256, 512, 8, 4, 5)])
def test_nvfp4_inkling_moe_matches_reference(
    dtype: Any, dims: tuple[int, int, int, int, int]
) -> None:
    _require_cuda_dll()
    hidden, inner, num_experts, top_k, num_tokens = dims
    torch.manual_seed(42)
    device = torch.device("cuda")

    x = torch.randn(num_tokens, hidden, dtype=dtype, device=device) * 0.5
    gu_blocks = torch.randint(
        0, 256, (num_experts, 2 * inner, hidden // 2), dtype=torch.uint8, device=device
    )
    gu_scales = (
        torch.rand(num_experts, 2 * inner, hidden // 16, dtype=torch.float32, device=device) * 3.0
        + 0.25
    ).to(torch.float8_e4m3fn)
    gu_amax = torch.rand(num_experts, dtype=torch.float32, device=device) * 2.0 + 0.5
    gu_denom = torch.tensor([448.0 * 6.0], dtype=torch.float32, device=device)

    dn_blocks = torch.randint(
        0, 256, (num_experts, hidden, inner // 2), dtype=torch.uint8, device=device
    )
    dn_scales = (
        torch.rand(num_experts, hidden, inner // 16, dtype=torch.float32, device=device) * 3.0
        + 0.25
    ).to(torch.float8_e4m3fn)
    dn_amax = torch.rand(num_experts, dtype=torch.float32, device=device) * 2.0 + 0.5
    dn_denom = torch.tensor([448.0 * 6.0], dtype=torch.float32, device=device)

    ids = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int32, device=device)
    weights = torch.softmax(
        torch.randn(num_tokens, top_k, dtype=torch.float32, device=device), dim=-1
    )

    got = cuda_kernels.nvfp4_inkling_moe(
        x,
        gu_blocks,
        gu_scales,
        gu_amax,
        gu_denom,
        dn_blocks,
        dn_scales,
        dn_amax,
        dn_denom,
        ids,
        weights,
        gate_cap=4.0,
        up_cap=25.0,
    )
    gu_dense = dequantize_modelopt_nvfp4(gu_blocks, gu_scales, gu_amax / gu_denom[0], dtype=dtype)
    dn_dense = dequantize_modelopt_nvfp4(dn_blocks, dn_scales, dn_amax / dn_denom[0], dtype=dtype)
    want = _reference_moe(x, gu_dense, dn_dense, ids, weights, gate_cap=4.0, up_cap=25.0)

    atol = 2e-2 if dtype is torch.bfloat16 else 1e-4
    rtol = 2e-2 if dtype is torch.bfloat16 else 1e-4
    torch.testing.assert_close(got, want, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dims", [(32, 32, 4, 2, 3), (256, 512, 8, 4, 5)])
def test_mxfp8_inkling_moe_matches_reference(
    dtype: Any, dims: tuple[int, int, int, int, int]
) -> None:
    _require_cuda_dll()
    hidden, inner, num_experts, top_k, num_tokens = dims
    torch.manual_seed(99)
    device = torch.device("cuda")

    x = torch.randn(num_tokens, hidden, dtype=dtype, device=device) * 0.5
    gu_w = (
        torch.randn(num_experts, 2 * inner, hidden, dtype=torch.float32, device=device) * 0.5
    ).to(torch.float8_e4m3fn)
    gu_s = torch.randint(
        120, 125, (num_experts, 2 * inner, hidden // 32), dtype=torch.uint8, device=device
    )
    dn_w = (torch.randn(num_experts, hidden, inner, dtype=torch.float32, device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    dn_s = torch.randint(
        120, 125, (num_experts, hidden, inner // 32), dtype=torch.uint8, device=device
    )

    ids = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int32, device=device)
    weights = torch.softmax(
        torch.randn(num_tokens, top_k, dtype=torch.float32, device=device), dim=-1
    )

    got = cuda_kernels.mxfp8_inkling_moe(
        x, gu_w, gu_s, dn_w, dn_s, ids, weights, gate_cap=4.0, up_cap=25.0
    )
    gu_dense = dequantize_mxfp8(gu_w, gu_s, dtype=dtype)
    dn_dense = dequantize_mxfp8(dn_w, dn_s, dtype=dtype)
    want = _reference_moe(x, gu_dense, dn_dense, ids, weights, gate_cap=4.0, up_cap=25.0)

    atol = 2e-2 if dtype is torch.bfloat16 else 1e-4
    rtol = 2e-2 if dtype is torch.bfloat16 else 1e-4
    torch.testing.assert_close(got, want, atol=atol, rtol=rtol)


@pytest.mark.parametrize("fmt", [NVFP4, MXFP8])
def test_inkling_moe_cuda_graph_capture_exact(fmt: Any) -> None:
    _require_cuda_dll()
    device = torch.device("cuda")
    hidden, inner, num_experts, top_k, num_tokens = 128, 256, 8, 4, 2
    torch.manual_seed(7)

    x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5
    ids = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int32, device=device)
    weights = torch.softmax(
        torch.randn(num_tokens, top_k, dtype=torch.float32, device=device), dim=-1
    )
    out = torch.empty_like(x)

    if fmt == NVFP4:
        gu_b = torch.randint(
            0, 256, (num_experts, 2 * inner, hidden // 2), dtype=torch.uint8, device=device
        )
        gu_s = (torch.rand(num_experts, 2 * inner, hidden // 16, device=device) + 0.5).to(
            torch.float8_e4m3fn
        )
        gu_a = torch.ones(num_experts, dtype=torch.float32, device=device)
        gu_d = torch.tensor([16.0], dtype=torch.float32, device=device)
        dn_b = torch.randint(
            0, 256, (num_experts, hidden, inner // 2), dtype=torch.uint8, device=device
        )
        dn_s = (torch.rand(num_experts, hidden, inner // 16, device=device) + 0.5).to(
            torch.float8_e4m3fn
        )
        dn_a = torch.ones(num_experts, dtype=torch.float32, device=device)
        dn_d = torch.tensor([16.0], dtype=torch.float32, device=device)

        def run() -> None:
            cuda_kernels.nvfp4_inkling_moe(
                x,
                gu_b,
                gu_s,
                gu_a,
                gu_d,
                dn_b,
                dn_s,
                dn_a,
                dn_d,
                ids,
                weights,
                gate_cap=4.0,
                up_cap=25.0,
                out=out,
            )
    else:
        gu_w = torch.randn(num_experts, 2 * inner, hidden, device=device).to(torch.float8_e4m3fn)
        gu_s = torch.randint(
            124, 128, (num_experts, 2 * inner, hidden // 32), dtype=torch.uint8, device=device
        )
        dn_w = torch.randn(num_experts, hidden, inner, device=device).to(torch.float8_e4m3fn)
        dn_s = torch.randint(
            124, 128, (num_experts, hidden, inner // 32), dtype=torch.uint8, device=device
        )

        def run() -> None:
            cuda_kernels.mxfp8_inkling_moe(
                x, gu_w, gu_s, dn_w, dn_s, ids, weights, gate_cap=4.0, up_cap=25.0, out=out
            )

    run()
    eager = out.clone()
    out.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, eager, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("dtype", [DType.FP32, DType.BF16])
@pytest.mark.parametrize("head_dim", [8, 64, 128])
def test_cuda_relative_attention_window_decode_matches_torch(dtype: DType, head_dim: int) -> None:
    _require_cuda_dll()
    device = torch.device("cuda")
    tdtype = dtype.torch_dtype
    batch, heads, kv_heads, window, d_rel = 3, 8, 2, 16, 4
    scale = head_dim**-0.5
    torch.manual_seed(123)

    ops_cuda = load_backend(["cuda", "torch"], device="cuda", dtype=dtype, cuda_graph=True)
    assert ops_cuda.providers["relative_attention"] == "cuda"

    ring_cuda = torch.full(
        (5, 2 * kv_heads, window, head_dim), float("nan"), dtype=tdtype, device=device
    )
    ring_cuda[1:4].normal_()
    ring_ref = ring_cuda.clone()

    q = torch.randn(batch, heads, head_dim, dtype=tdtype, device=device)
    kv = torch.randn(batch, 2 * kv_heads, head_dim, dtype=tdtype, device=device)
    rel_states = torch.randn(batch, heads, d_rel, dtype=tdtype, device=device)
    rel_profile = torch.randn(d_rel, window, dtype=tdtype, device=device)
    sinks = torch.randn(batch, heads, dtype=torch.float32, device=device)
    slots = torch.tensor([1, 2, 3], dtype=torch.int32, device=device)
    # Test boundary: pos=0 (only 1 valid entry, rest NaN), pos=5 (< window), pos=25 (wrapped)
    positions = torch.tensor([0, 5, 25], dtype=torch.int32, device=device)
    ring_cuda[1, :, 1:].fill_(float("nan"))
    ring_ref[1, :, 1:].fill_(float("nan"))

    out_cuda = torch.empty_like(q)
    out_ref = torch.empty_like(q)
    ops_cuda.relative_attention.attend_window(
        q,
        kv,
        rel_states,
        rel_profile,
        sinks,
        ring_cuda,
        out_cuda,
        scale=scale,
        slots=slots,
        positions=positions,
        spans=None,
    )
    torch_rel.attend_window(
        q,
        kv,
        rel_states,
        rel_profile,
        sinks,
        ring_ref,
        out_ref,
        scale=scale,
        slots=slots,
        positions=positions,
        spans=None,
    )
    atol = 1e-2 if dtype is DType.BF16 else 1e-5
    rtol = 1e-2 if dtype is DType.BF16 else 1e-5
    torch.testing.assert_close(out_cuda, out_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(ring_cuda[1:4, :, 0], ring_ref[1:4, :, 0])


@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
@pytest.mark.parametrize("codec", [RAW_CODEC, FP8_E4M3_CODEC])
@pytest.mark.parametrize("dtype", [DType.FP32, DType.BF16])
def test_cuda_relative_attention_paged_decode_matches_torch_and_graph(
    layout: KVLayoutKind, codec: str, dtype: DType
) -> None:
    _require_cuda_dll()
    device = torch.device("cuda")
    tdtype = dtype.torch_dtype
    batch, heads, kv_heads, head_dim, block_size, d_rel, extent = 3, 8, 2, 64, 4, 4, 6
    scale = head_dim**-0.5
    torch.manual_seed(456)

    ops_cuda = load_backend(["cuda", "torch"], device="cuda", dtype=dtype, cuda_graph=True)
    assert ops_cuda.providers["relative_attention"] == "cuda"

    num_blocks = 32
    shape = (
        (num_blocks, block_size, kv_heads, head_dim)
        if layout is KVLayoutKind.NHD
        else (num_blocks, kv_heads, block_size, head_dim)
    )
    if codec == FP8_E4M3_CODEC:
        k_buf = (torch.randn(shape, device=device) * 2.0).to(torch.float8_e4m3fn)
        v_buf = (torch.randn(shape, device=device) * 2.0).to(torch.float8_e4m3fn)
        buffers = KVBuffers(k_buf, v_buf, layout, FP8_E4M3_CODEC, k_scale=0.25, v_scale=0.5)
    else:
        k_buf = torch.randn(shape, dtype=tdtype, device=device)
        v_buf = torch.randn(shape, dtype=tdtype, device=device)
        buffers = KVBuffers(k_buf, v_buf, layout, RAW_CODEC)

    block_table = torch.tensor(
        [
            [1, 2, 3, 4, 5, 6, 0, 0],
            [7, 8, 9, 10, 0, 0, 0, 0],
            [11, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.int32,
        device=device,
    )
    # Include length > extent (22), length == extent (6), and length == 1 (1)
    kv_lengths = torch.tensor([22, 6, 1], dtype=torch.int32, device=device)
    meta = ops_cuda.attention.plan(
        ForwardMode.DECODE,
        torch.ones(batch, dtype=torch.int32, device=device),
        kv_lengths,
        block_table,
        block_size,
    )

    q = torch.randn(batch, heads, head_dim, dtype=tdtype, device=device)
    rel_states = torch.randn(batch, heads, d_rel, dtype=tdtype, device=device)
    rel_profile = torch.randn(d_rel, extent, dtype=tdtype, device=device)
    sinks = torch.randn(batch, heads, dtype=torch.float32, device=device)

    out_cuda = torch.empty_like(q)
    out_ref = torch.empty_like(q)
    ops_cuda.relative_attention.attend_paged(
        q, rel_states, rel_profile, sinks, buffers, meta, out_cuda, scale=scale
    )
    torch_rel.attend_paged(q, rel_states, rel_profile, sinks, buffers, meta, out_ref, scale=scale)
    atol = 1e-2 if dtype is DType.BF16 else 1e-5
    rtol = 1e-2 if dtype is DType.BF16 else 1e-5
    torch.testing.assert_close(out_cuda, out_ref, atol=atol, rtol=rtol)

    # Verify CUDA Graph capture replays bit-identically
    out_graph = torch.zeros_like(q)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ops_cuda.relative_attention.attend_paged(
            q, rel_states, rel_profile, sinks, buffers, meta, out_graph, scale=scale
        )
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_graph, out_cuda, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("max_blocks", [4, 32])
@pytest.mark.parametrize("codec", [RAW_CODEC, FP8_E4M3_CODEC])
def test_cuda_relative_attention_paged_decode_vec4_split_and_single_stage(
    max_blocks: int, codec: str
) -> None:
    """Exercise single-stage (max_blocks<8) and Split-KV with empty tail splits (VEC4 D=128)."""
    _require_cuda_dll()
    device = torch.device("cuda")
    dtype = DType.BF16
    tdtype = dtype.torch_dtype
    batch, heads, kv_heads, head_dim, block_size, d_rel, extent = 3, 16, 4, 128, 16, 16, 128
    scale = head_dim**-0.5
    torch.manual_seed(789)

    ops_cuda = load_backend(["cuda", "torch"], device="cuda", dtype=dtype, cuda_graph=True)
    num_blocks = max_blocks * batch + 4
    shape = (num_blocks, block_size, kv_heads, head_dim)
    if codec == FP8_E4M3_CODEC:
        k_buf = (torch.randn(shape, device=device) * 2.0).to(torch.float8_e4m3fn)
        v_buf = (torch.randn(shape, device=device) * 2.0).to(torch.float8_e4m3fn)
        buffers = KVBuffers(
            k_buf, v_buf, KVLayoutKind.NHD, FP8_E4M3_CODEC, k_scale=0.25, v_scale=0.5
        )
    else:
        k_buf = torch.randn(shape, dtype=tdtype, device=device)
        v_buf = torch.randn(shape, dtype=tdtype, device=device)
        buffers = KVBuffers(k_buf, v_buf, KVLayoutKind.NHD, RAW_CODEC)

    block_table = torch.arange(1, 1 + batch * max_blocks, dtype=torch.int32, device=device).reshape(
        batch, max_blocks
    )
    kv_lengths = torch.tensor(
        [max_blocks * block_size - 7, min(193, max_blocks * block_size // 2), 1],
        dtype=torch.int32,
        device=device,
    )
    meta = ops_cuda.attention.plan(
        ForwardMode.DECODE,
        torch.ones(batch, dtype=torch.int32, device=device),
        kv_lengths,
        block_table,
        block_size,
    )

    q = torch.randn(batch, heads, head_dim, dtype=tdtype, device=device)
    rel_states = torch.randn(batch, heads, d_rel, dtype=tdtype, device=device)
    rel_profile = torch.randn(d_rel, extent, dtype=tdtype, device=device)
    sinks = torch.randn(batch, heads, dtype=torch.float32, device=device)

    out_cuda = torch.empty_like(q)
    out_ref = torch.empty_like(q)
    ops_cuda.relative_attention.attend_paged(
        q, rel_states, rel_profile, sinks, buffers, meta, out_cuda, scale=scale
    )
    torch_rel.attend_paged(q, rel_states, rel_profile, sinks, buffers, meta, out_ref, scale=scale)
    torch.testing.assert_close(out_cuda, out_ref, atol=1.5e-2, rtol=1.5e-2)

    out_graph = torch.zeros_like(q)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ops_cuda.relative_attention.attend_paged(
            q, rel_states, rel_profile, sinks, buffers, meta, out_graph, scale=scale
        )
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_graph, out_cuda, atol=0.0, rtol=0.0)
