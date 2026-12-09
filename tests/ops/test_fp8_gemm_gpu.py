"""GPU parity and CUDA-graph capture tests for fast per-tensor and per-row FP8 GEMM (sm_89+)."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.ops.backends.torch import fp8_gemm  # noqa: E402
from ayaka.ops.backends.torch import linear as ops  # noqa: E402
from fp8_support import dequantize, quantize  # noqa: E402

pytestmark = pytest.mark.gpu


def _require_sm89() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is not available")
    cc = torch.cuda.get_device_capability()
    if cc < (8, 9):
        pytest.skip(f"native FP8 GEMM requires sm_89+, got sm_{cc[0]}{cc[1]}")


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
@pytest.mark.parametrize("layout", ["tensor", "channel"])
@pytest.mark.parametrize("static_act", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("rows", [1, 4, 33])
def test_scaled_mm_matches_dequant_reference(
    dtype_name: str, layout: str, static_act: bool, with_bias: bool, rows: int
) -> None:
    _require_sm89()
    device = torch.device("cuda")
    dtype = getattr(torch, dtype_name)
    gen = torch.Generator(device="cpu").manual_seed(17)
    out_features, in_features = 512, 256
    weight_fp32 = torch.randn(out_features, in_features, generator=gen) * 0.05
    stored, scale = quantize(weight_fp32, layout)
    if layout == "tensor":
        scale = scale.reshape(1, 1).expand(out_features, 1).contiguous()
    stored = stored.to(device)
    scale = scale.to(device)
    x = torch.randn(rows, in_features, generator=gen).to(device=device, dtype=dtype)
    bias = (
        torch.randn(out_features, generator=gen).to(device=device, dtype=dtype)
        if with_bias
        else None
    )
    input_scale = (
        (x.abs().amax().float() / 448.0).clamp_min(1e-12).reshape(1) if static_act else None
    )
    out = torch.empty((rows, out_features), device=device, dtype=dtype)

    assert fp8_gemm.can_use_scaled_mm(x, stored, scale, block=None)
    ops.scaled_linear(x, stored, scale, bias, out, block=None, input_scale=input_scale)

    dense = dequantize(stored.cpu(), scale.cpu(), None).to(device)
    expected = torch.nn.functional.linear(x.float(), dense, None if bias is None else bias.float())
    diff = (out.float() - expected).abs()
    rel = diff.mean().item() / expected.abs().mean().clamp_min(1e-6).item()
    assert rel < 0.04, f"FP8 relative error too high: {rel:.4f}"
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), expected.flatten(), dim=0)
    assert cos.item() > 0.998


def test_scaled_mm_cuda_graph_capture_and_replay_zero_alloc() -> None:
    _require_sm89()
    device = torch.device("cuda")
    out_features, in_features = 1024, 512
    gen = torch.Generator(device="cpu").manual_seed(99)
    weight_fp32 = torch.randn(out_features, in_features, generator=gen) * 0.05
    stored, scale = quantize(weight_fp32, "channel")
    stored = stored.to(device)
    scale = scale.to(device)
    x = torch.randn(2, in_features, generator=gen).to(device=device, dtype=torch.bfloat16)
    bias = torch.randn(out_features, generator=gen).to(device=device, dtype=torch.bfloat16)
    out = torch.empty((2, out_features), device=device, dtype=torch.bfloat16)

    # Warmup allocates scratch outside capture
    for _ in range(2):
        ops.scaled_linear(x, stored, scale, bias, out, block=None)
    torch.cuda.synchronize()

    expected = out.clone()
    before_alloc = torch.cuda.memory_allocated(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.scaled_linear(x, stored, scale, bias, out, block=None)
    after_alloc = torch.cuda.memory_allocated(device)
    assert after_alloc == before_alloc

    # Replay with new activation values
    x_new = torch.randn(2, in_features, generator=gen).to(device=device, dtype=torch.bfloat16)
    x.copy_(x_new)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()

    eager = torch.empty_like(out)
    ops.scaled_linear(x_new, stored, scale, bias, eager, block=None)
    torch.testing.assert_close(out, eager, rtol=0, atol=0)
    assert not torch.equal(out, expected)


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
@pytest.mark.parametrize("static_act", [False, True])
def test_quantize_activations_pytorch_fallback_without_triton(
    monkeypatch: pytest.MonkeyPatch, dtype_name: str, static_act: bool
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is not available")
    monkeypatch.setattr(fp8_gemm, "has_triton", lambda: False)
    device = torch.device("cuda")
    dtype = getattr(torch, dtype_name)
    gen = torch.Generator(device="cpu").manual_seed(23)
    x = torch.randn(6, 64, generator=gen).to(device=device, dtype=dtype)
    input_scale = (
        (x.abs().amax().float() / 448.0).clamp_min(1e-12).reshape(1) if static_act else None
    )
    x_fp8, x_scale = fp8_gemm._quantize_activations(x, input_scale)  # pyright: ignore[reportPrivateUsage]
    assert x_fp8.dtype == torch.float8_e4m3fn
    assert x_scale.dtype == torch.float32
    assert tuple(x_fp8.shape) == (6, 64)
    assert tuple(x_scale.shape) == (6, 1)
    reconstructed = x_fp8.float() * x_scale
    rel = (reconstructed - x.float()).abs().mean() / x.float().abs().mean().clamp_min(1e-6)
    assert rel.item() < 0.05


def test_act_workspace_growth_preserves_captured_cuda_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is not available")
    monkeypatch.setattr(fp8_gemm, "has_triton", lambda: False)
    fp8_gemm.clear_act_workspaces()
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(31)
    x = torch.randn(2, 64, generator=gen).to(device=device, dtype=torch.bfloat16)
    out_q = torch.empty((2, 64), device=device, dtype=torch.float32)

    # Warmup and capture at small M=2.
    q0, s0 = fp8_gemm._quantize_activations(x, None)  # pyright: ignore[reportPrivateUsage]
    out_q.copy_(q0.float() * s0)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        qg, sg = fp8_gemm._quantize_activations(x, None)  # pyright: ignore[reportPrivateUsage]
        out_q.copy_(qg.float() * sg)

    # Trigger both graph-tier growth (M=16) and eager-prefill temporary (M=128) + cache flush.
    _ = fp8_gemm._quantize_activations(  # pyright: ignore[reportPrivateUsage]
        torch.randn(16, 256, device=device, dtype=torch.bfloat16), None
    )
    _ = fp8_gemm._quantize_activations(  # pyright: ignore[reportPrivateUsage]
        torch.randn(128, 256, device=device, dtype=torch.bfloat16), None
    )
    torch.cuda.empty_cache()
    _clobber = torch.full((128, 256), 123.0, device=device, dtype=torch.float32)
    del _clobber

    x_new = torch.randn(2, 64, generator=gen).to(device=device, dtype=torch.bfloat16)
    x.copy_(x_new)
    out_q.zero_()
    graph.replay()
    torch.cuda.synchronize()

    q_ref, s_ref = fp8_gemm._quantize_activations(x_new, None)  # pyright: ignore[reportPrivateUsage]
    torch.testing.assert_close(out_q, q_ref.float() * s_ref, rtol=0, atol=0)
    fp8_gemm.clear_act_workspaces()
