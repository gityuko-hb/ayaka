"""Check fused MXFP4 against unfused torch, including exceptional exponents."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import torch

from ayaka.ops.backends.cuda.kernels import mxfp4_gemm
from ayaka.weights.mxfp4 import dequantize_mxfp4, mxfp4_linear, nvfp4_supported


@pytest.mark.unit
def test_mx_signed_zero_overflow_underflow() -> None:
    blocks = torch.full((3, 1, 16), 0x18, dtype=torch.uint8)
    scales = torch.tensor([[0], [254], [255]], dtype=torch.uint8)
    w = dequantize_mxfp4(blocks, scales)
    assert torch.signbit(w[:, 0]).all()
    assert w[0, 1].item() == 2.0**-128
    assert w[2, 1].item() == 2.0**127
    blocks[2, 0, 0] = 7
    assert torch.isinf(dequantize_mxfp4(blocks, scales)[2, 0])
    assert not nvfp4_supported(torch.device("cpu"))


@pytest.mark.gpu
@pytest.mark.parametrize("m", [1, 2, 3, 4, 17])
@pytest.mark.parametrize("width", [4, 35])  # blocks of 32 weights; a warp takes 32 per step
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mx_fused(m: int, width: int, dtype: torch.dtype) -> None:
    torch.manual_seed(12)
    blocks = torch.randint(0, 256, (39, width, 16), device="cuda", dtype=torch.uint8)
    scales = torch.randint(115, 124, (39, width), device="cuda", dtype=torch.uint8)
    x = torch.randn(m, 32 * width, device="cuda", dtype=dtype)
    guarded = x.new_full((m * 39 + 64,), 7.0)
    y = guarded[: m * 39].view(m, 39)
    assert mxfp4_gemm(x, blocks, scales, y)
    assert bool((guarded[m * 39 :] == 7.0).all())  # nothing written past the last row
    torch.testing.assert_close(y, mxfp4_linear(x, blocks, scales), rtol=0.01, atol=0.015625)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = mxfp4_linear(x, blocks, scales, native=True)
    for _ in range(2):
        blocks.random_(0, 256)
        graph.replay()
        torch.testing.assert_close(
            actual, mxfp4_linear(x, blocks, scales), rtol=0.01, atol=0.015625
        )
    if torch.cuda.get_device_capability()[0] < 10:
        assert not nvfp4_supported(x.device)


@pytest.mark.gpu
@pytest.mark.parametrize("m", [1, 2, 4, 5])
def test_mx_extremes(m: int) -> None:
    x = torch.ones((m, 32), device="cuda", dtype=torch.bfloat16)
    b = torch.zeros((5, 1, 16), device="cuda", dtype=torch.uint8)
    b[:, 0, 0] = torch.tensor([1, 8, 1, 7, 15], device="cuda", dtype=torch.uint8)
    s = torch.tensor([[0], [255], [255], [254], [254]], device="cuda", dtype=torch.uint8)
    torch.testing.assert_close(
        mxfp4_linear(x, b, s, native=True), mxfp4_linear(x, b, s), rtol=0, atol=0
    )


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [16, 32, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mx_gemm_decodes_every_weight_at_every_scale(rows: int, dtype: torch.dtype) -> None:
    """With one-hot rows the product is the weight matrix itself, so it has to match bit for bit."""
    codes = torch.arange(16, dtype=torch.uint8, device="cuda")
    blocks = (codes | ((15 - codes) << 4)).expand(64, 4, 16).contiguous()
    scales = torch.arange(256, dtype=torch.uint8, device="cuda").view(64, 4)
    dense = dequantize_mxfp4(blocks, scales, dtype=dtype)
    finite = dense.isfinite().all(dim=1)  # an infinite weight makes the other columns NaN
    assert int(finite.sum()) >= 35
    out = torch.cat(
        [
            mxfp4_linear(part, blocks, scales, native=True)
            for part in torch.eye(128, dtype=dtype, device="cuda").split(rows)
        ]
    )
    assert torch.equal(out[:, finite], dense.t()[:, finite])


@pytest.mark.gpu
@pytest.mark.parametrize("m", [5, 17, 70])
def test_mx_gemm_takes_unaligned_blocks_and_partial_tiles(m: int) -> None:
    torch.manual_seed(m)
    raw = torch.randint(0, 256, (41 * 5 * 16 + 1,), device="cuda", dtype=torch.uint8)
    scales = torch.randint(115, 124, (41, 5), device="cuda", dtype=torch.uint8)
    x = torch.randn(m, 160, device="cuda", dtype=torch.bfloat16)
    guarded = x.new_full((m * 41 + 64,), 7.0)
    for start in (0, 1):
        blocks = raw[start : start + 41 * 5 * 16].view(41, 5, 16)
        y = guarded[: m * 41].view(m, 41)
        assert mxfp4_gemm(x, blocks, scales, y)
        torch.testing.assert_close(y, mxfp4_linear(x, blocks, scales), rtol=0.01, atol=0.03125)
        assert bool((guarded[m * 41 :] == 7.0).all())


@pytest.mark.gpu
@pytest.mark.parametrize("m", [16, 32, 64])
def test_mx_gemm_replays_in_a_cuda_graph(m: int) -> None:
    blocks = torch.randint(0, 256, (96, 12, 16), device="cuda", dtype=torch.uint8)
    scales = torch.randint(115, 124, (96, 12), device="cuda", dtype=torch.uint8)
    x = torch.randn(m, 384, device="cuda", dtype=torch.bfloat16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = mxfp4_linear(x, blocks, scales, native=True)
    for _ in range(10):
        x.normal_()
        graph.replay()
        assert torch.equal(captured, mxfp4_linear(x, blocks, scales, native=True))
