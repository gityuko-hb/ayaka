"""Eager and captured LUT2-4D projections with ragged m16n8 tails."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import torch

from ayaka.layers.quantization.lut2 import (
    default_lut2_codebook,
    dequantize_lut2,
    lut2_linear,
    quantize_lut2,
)
from ayaka.ops.backends.cuda.kernels import lut2_gemm


@pytest.mark.unit
def test_lut2() -> None:
    w = torch.linspace(-1, 1, 512).view(4, 128).bfloat16()
    codes, scales, book = quantize_lut2(w)
    assert codes.nbytes == 128
    assert book.nbytes == 2048
    assert scales.nbytes == 8
    x = torch.randn(3, 128).bfloat16()
    assert torch.equal(
        lut2_linear(x, codes, scales, book, native=True), x @ dequantize_lut2(codes, scales, book).T
    )
    with pytest.raises(ValueError, match="whole groups"):
        quantize_lut2(w[:, :99])


@pytest.mark.unit
def test_lut2_voronoi4d_beats_cartesian() -> None:
    g = torch.Generator().manual_seed(123)
    w = torch.randn((128, 256), dtype=torch.bfloat16, generator=g)
    axis = torch.tensor([-1.5104, -0.4528, 0.4528, 1.5104])
    cart = torch.cartesian_prod(axis, axis, axis, axis).bfloat16()
    vor = default_lut2_codebook()
    assert vor.shape == (256, 4)
    assert vor.dtype == torch.bfloat16
    assert torch.isfinite(vor).all()
    w_cart = dequantize_lut2(*quantize_lut2(w, table=cart))
    w_vor = dequantize_lut2(*quantize_lut2(w, table=vor))
    mse_cart = (w.float() - w_cart.float()).square().mean().item()
    mse_vor = (w.float() - w_vor.float()).square().mean().item()
    assert mse_vor < mse_cart * 0.88


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m", [1, 2, 3, 4, 16, 17])
@pytest.mark.parametrize(("n", "k", "group"), [(37, 256, 128), (21, 1120, 32)])
def test_lut2_native(m: int, n: int, k: int, group: int, dtype: torch.dtype) -> None:
    torch.manual_seed(28)
    w = torch.randn(n, k, dtype=dtype, device="cuda") / 16
    q, s, t = quantize_lut2(w, group_size=group)
    x = torch.randn(m, k, dtype=dtype, device="cuda")
    guarded = x.new_full((m * n + 64,), 7.0)
    out = guarded[: m * n].view(m, n)
    assert lut2_gemm(x, q, s, t, out, group)
    assert bool((guarded[m * n :] == 7.0).all())  # nothing written past the last row
    dense = dequantize_lut2(q, s, t)
    torch.testing.assert_close(out, x @ dense.T, atol=0.015625, rtol=0.01)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = lut2_linear(x, q, s, t, native=True)
    for _ in range(2):
        x.normal_()
        graph.replay()
        torch.testing.assert_close(result, x @ dense.T, atol=0.015625, rtol=0.01)
