"""Unit and GPU parity tests for LUT-3 3-bit W3A16 packing, Lut3Method, and CUDA GEMM/GEMV."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import torch

from ayaka.layers.quantization.lut3 import (
    LLOYD_MAX_3BIT_LUT,
    pack_lut3_weights,
    quantize_lut3_weights,
    unpack_lut3_weights,
)
from ayaka.ops.backend import load_backend
from ayaka.ops.backends.torch.linear import dequantize_lut3
from ayaka.utils.dtypes import DType


@pytest.mark.unit
def test_lut3_bitpack_roundtrip_and_gaussian_quality() -> None:
    torch.manual_seed(42)
    idx = torch.randint(0, 8, (64, 256), dtype=torch.int64)
    packed = pack_lut3_weights(idx)
    assert packed.dtype == torch.int32
    assert packed.shape == (64, (256 // 32) * 3)
    assert packed.nbytes == (64 * 256 * 3) // 8
    unpacked = unpack_lut3_weights(packed)
    assert torch.equal(idx, unpacked)

    w = torch.randn(128, 256, dtype=torch.float32)
    qw, scales, lut = quantize_lut3_weights(w, group_size=128)
    rec = dequantize_lut3(qw, scales, lut, group_size=128, dtype=torch.float32)
    cos = torch.nn.functional.cosine_similarity(w.flatten(), rec.flatten(), dim=0).item()
    assert cos > 0.980

    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    x = torch.randn((3, 256), dtype=torch.float32)
    bias = torch.randn((128,), dtype=torch.float32)
    out = torch.empty((3, 128), dtype=torch.float32)
    ops.linear.lut3_linear(x, qw, scales, lut, bias, out, group_size=128)
    torch.testing.assert_close(out, torch.nn.functional.linear(x, rec, bias), atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("m_dim", [1, 4, 9, 16, 32, 64])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_cuda_lut3_linear_matches_reference_and_graph_capture(
    m_dim: int, dtype: torch.dtype
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not cuda_kernels.is_available():
        pytest.skip("ayaka_cuda_kernels native library not built")

    torch.manual_seed(123 + m_dim)
    device = torch.device("cuda")
    n_dim, k_dim, group_size = 256, 512, 128
    w = torch.randn((n_dim, k_dim), dtype=dtype, device=device)
    qw, scales, lut = quantize_lut3_weights(w, group_size=group_size, lut=LLOYD_MAX_3BIT_LUT)
    x = torch.randn((m_dim, k_dim), dtype=dtype, device=device)
    bias = torch.randn((n_dim,), dtype=dtype, device=device)

    out_cuda = torch.empty((m_dim, n_dim), dtype=dtype, device=device)
    cuda_kernels.lut3_linear(x, qw, scales, lut, bias, out_cuda, group_size=group_size)

    ref_dtype = (
        dtype if (m_dim >= 4 and dtype in (torch.float16, torch.bfloat16)) else torch.float32
    )
    dense_ref = dequantize_lut3(qw, scales, lut, group_size=group_size, dtype=ref_dtype)
    out_ref = torch.nn.functional.linear(x.to(ref_dtype), dense_ref, bias.to(ref_dtype)).to(dtype)
    atol = 2e-2 if dtype is torch.float16 else (0.125 if dtype is torch.bfloat16 else 1e-4)
    torch.testing.assert_close(out_cuda, out_ref, atol=atol, rtol=2e-2)

    if m_dim == 9 and dtype is torch.bfloat16:
        out_graph = torch.empty_like(out_cuda)
        g = torch.cuda.CUDAGraph()
        cuda_kernels.lut3_linear(x, qw, scales, lut, bias, out_graph, group_size=group_size)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            cuda_kernels.lut3_linear(x, qw, scales, lut, bias, out_graph, group_size=group_size)
        out_graph.zero_()
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_graph, out_cuda, atol=0.0, rtol=0.0)
