"""Tests for vectorized CUDA FP8 block-128x128 GEMV (M=1..4) and indexed MoE kernels."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")
from torch.nn import functional  # noqa: E402

from ayaka.ops.backends.cuda import kernels  # noqa: E402
from ayaka.ops.backends.torch import linear  # noqa: E402
from ayaka.ops.backends.triton.moe_offload import triton_indexed_moe_rows  # noqa: E402


@pytest.mark.unit
def test_cuda_fp8_wrappers_return_false_on_cpu_tensors() -> None:
    x = torch.randn(1, 128, dtype=torch.bfloat16)
    w = torch.zeros(128, 128, dtype=torch.float8_e4m3fn)
    s = torch.ones(1, 1, dtype=torch.float32)
    out = torch.empty(1, 128, dtype=torch.bfloat16)
    assert kernels.fp8_block128_gemv(x, w, s, None, out) is False

    gu = torch.zeros(2, 256, 128, dtype=torch.float8_e4m3fn)
    dn = torch.zeros(2, 128, 128, dtype=torch.float8_e4m3fn)
    gus = torch.ones(2, 2, 1, dtype=torch.float32)
    dns = torch.ones(2, 1, 1, dtype=torch.float32)
    act = torch.empty(2, 128, dtype=torch.bfloat16)
    moe_out = torch.empty(2, 128, dtype=torch.bfloat16)
    assert (
        kernels.fp8_indexed_moe(
            x,
            torch.zeros(2, dtype=torch.int32),
            gu,
            dn,
            torch.tensor([1, 0], dtype=torch.int32),
            gus,
            dns,
            act,
            moe_out,
        )
        is False
    )


@pytest.mark.gpu
@pytest.mark.parametrize("m_dim", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_cuda_fp8_block128_gemv_matches_fp32_reference(
    m_dim: int, dtype: Any, with_bias: bool
) -> None:
    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA or native library unavailable")
    torch.manual_seed(17 + m_dim)
    x = torch.randn(m_dim, 512, dtype=dtype, device="cuda")
    w = (torch.randn(384, 512, device="cuda") * 0.4).to(torch.float8_e4m3fn)
    s = torch.rand(3, 4, dtype=torch.float32, device="cuda") * 0.3 + 0.05
    bias = torch.randn(384, dtype=dtype, device="cuda") * 0.1 if with_bias else None
    out = torch.empty(m_dim, 384, dtype=dtype, device="cuda")

    assert kernels.fp8_block128_gemv(x, w, s, bias, out) is True
    w_ref = w.float() * s.repeat_interleave(128, 0).repeat_interleave(128, 1)
    ref = functional.linear(x.float(), w_ref, None if bias is None else bias.float()).to(dtype)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    via_linear = torch.empty_like(out)
    linear.scaled_linear(x, w, s, bias, via_linear, block=(128, 128))
    torch.testing.assert_close(via_linear, out, atol=0.0, rtol=0.0)


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [1, 4, 5, 32, 33, 200])
def test_block_fp8_needs_neither_triton_nor_dequantized_weights(
    rows: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA or native library unavailable")
    monkeypatch.setattr(linear, "has_triton", lambda: False)
    sliced: list[int] = []
    slice_rows = linear.slice_rows
    monkeypatch.setattr(
        linear, "slice_rows", lambda *shape: sliced.append(rows) or slice_rows(*shape)
    )
    torch.manual_seed(rows)
    x = torch.randn(rows, 512, dtype=torch.bfloat16, device="cuda")
    w = (torch.randn(384, 512, device="cuda") * 0.4).to(torch.float8_e4m3fn)
    s = torch.rand(3, 4, dtype=torch.float32, device="cuda") * 0.3 + 0.05
    out = torch.empty(rows, 384, dtype=torch.bfloat16, device="cuda")
    linear.scaled_linear(x, w, s, None, out, block=(128, 128))

    assert not sliced
    dense = w.float() * s.repeat_interleave(128, 0).repeat_interleave(128, 1)
    # More rows have their activations rounded to FP8, which leaves about 1% of a typical result.
    atol = 0.05 if rows <= 32 else 0.5
    torch.testing.assert_close(out.float(), x.float() @ dense.t(), rtol=0.02, atol=atol)


def _block_fp8(n: int, k: int) -> tuple[Any, Any, Any]:
    """Random weights and block scales, and the FP32 matrix they stand for."""
    w = (torch.randn(n, k, device="cuda") * 0.4).to(torch.float8_e4m3fn)
    s = torch.rand(-(-n // 128), k // 128, device="cuda") * 0.3 + 0.05
    return w, s, w.float() * s.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [16, 32, 128])
def test_block_fp8_gemm_decodes_every_weight(rows: int, dtype: Any) -> None:
    """With one-hot rows the product is the weight matrix itself, so it has to match bit for bit."""
    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA or native library unavailable")
    codes = torch.arange(256, device="cuda").repeat(4)
    shifted = (codes + torch.arange(200, device="cuda")[:, None]) % 256
    w = shifted.to(torch.uint8).view(torch.float8_e4m3fn)
    s = torch.rand(2, 8, device="cuda") * 0.02 + 0.001
    dense = w.float() * s.repeat_interleave(128, 0)[:200].repeat_interleave(128, 1)
    first = 300
    x = torch.eye(1024, dtype=dtype, device="cuda")[first : first + rows]
    out = torch.empty(rows, 200, dtype=dtype, device="cuda")
    assert kernels.fp8_block128_gemm(x, w, s, None, out)
    expected = dense.to(dtype).t()[first : first + rows]
    finite = expected.isfinite()  # NaN weights are read as numbers
    assert torch.equal(out[finite], expected[finite])


@pytest.mark.gpu
@pytest.mark.parametrize("fp8_activations", [False, True])
@pytest.mark.parametrize(("rows", "n", "k"), [(5, 40, 256), (64, 384, 1024), (70, 200, 640)])
def test_block_fp8_gemm_fills_partial_tiles_and_replays(
    rows: int, n: int, k: int, fp8_activations: bool
) -> None:
    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA or native library unavailable")
    if fp8_activations and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 Tensor Cores need SM 8.9")
    torch.manual_seed(n)
    w, s, dense = _block_fp8(n, k)
    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda")
    x = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
    guarded = torch.full((rows * n + 64,), 7.0, dtype=x.dtype, device="cuda")
    out = guarded[: rows * n].view(rows, n)

    def run(target: Any) -> bool:
        return kernels.fp8_block128_gemm(x, w, s, bias, target, fp8_activations=fp8_activations)

    assert run(out)
    activations = x.float()
    if fp8_activations:  # every 128 activations are rounded with a scale of their own
        blocks = activations.view(rows, -1, 128)
        scales = (blocks.abs().amax(-1, keepdim=True) / 448.0).clamp_min(1e-12)
        rounded = (blocks / scales).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        activations = (rounded.float() * scales).view(rows, k)
    expected = (activations @ dense.t() + bias.float()).to(x.dtype)
    torch.testing.assert_close(out, expected, rtol=0.02, atol=0.05)
    assert bool((guarded[rows * n :] == 7.0).all())  # nothing written past the last row

    captured = torch.empty_like(out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert run(captured)
    for _ in range(10):
        x.normal_()
        graph.replay()
        assert run(out)
        assert torch.equal(captured, out)


@pytest.mark.gpu
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
def test_cuda_fp8_indexed_moe_matches_reference_and_skips_slot_zero(
    id_dtype: Any,
) -> None:
    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA or native library unavailable")
    torch.manual_seed(29)
    rows = torch.randn(2, 256, dtype=torch.bfloat16, device="cuda")
    tok_ids = torch.tensor([0, 0, 1, 1], dtype=id_dtype, device="cuda")
    slots = torch.tensor([1, 0, 2, 0], dtype=id_dtype, device="cuda")
    gu = (torch.randn(4, 512, 256, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    dn = (torch.randn(4, 256, 256, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    # Fill slot 0 with non-zero junk to prove the kernel truly skips reading slot 0.
    gu[0].fill_(1.0)
    dn[0].fill_(1.0)
    gus = torch.rand(4, 4, 2, dtype=torch.float32, device="cuda") * 0.2 + 0.05
    dns = torch.rand(4, 2, 2, dtype=torch.float32, device="cuda") * 0.2 + 0.05

    out = triton_indexed_moe_rows(rows, tok_ids, gu, dn, slots, gate_up_scale=gus, down_scale=dns)
    assert out is not None
    assert out[1].abs().max().item() == 0.0
    assert out[3].abs().max().item() == 0.0

    for route, tok, slot in ((0, 0, 1), (2, 1, 2)):
        gu_w = gu[slot].float() * gus[slot].repeat_interleave(128, 0).repeat_interleave(128, 1)
        dn_w = dn[slot].float() * dns[slot].repeat_interleave(128, 0).repeat_interleave(128, 1)
        hidden = functional.linear(rows[tok : tok + 1].float(), gu_w)
        act = (functional.silu(hidden[:, :256]) * hidden[:, 256:]).to(torch.bfloat16).float()
        ref = functional.linear(act, dn_w).to(torch.bfloat16).squeeze(0)
        torch.testing.assert_close(out[route], ref, atol=2e-2, rtol=2e-2)
