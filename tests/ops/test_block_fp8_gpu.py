"""GPU parity and CUDA-graph capture tests for Triton 128x128 block-FP8 and W8A16 kernels."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")
pytest.importorskip("triton")

from ayaka.ops.backend import available_backends, load_backend  # noqa: E402
from ayaka.ops.backends.torch import linear as ops  # noqa: E402
from ayaka.ops.backends.triton import fp8_block  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from fp8_support import dequantize, quantize  # noqa: E402

pytestmark = pytest.mark.gpu


def _require_cuda_sm80() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is not available")
    cc = torch.cuda.get_device_capability()
    if cc < (8, 0):
        pytest.skip(f"Triton quantized kernels require sm_80+, got sm_{cc[0]}{cc[1]}")


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
@pytest.mark.parametrize("rows", [1, 2, 4, 8, 32, 128])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize(
    ("out_features", "in_features", "block"),
    [(512, 512, (128, 128)), (300, 260, (128, 128)), (128, 128, (64, 64))],
    ids=["aligned-128", "unaligned-128", "block-64"],
)
def test_block_fp8_matches_dequant_reference(
    dtype_name: str,
    rows: int,
    with_bias: bool,
    out_features: int,
    in_features: int,
    block: tuple[int, int],
) -> None:
    _require_cuda_sm80()
    device = torch.device("cuda")
    dtype = getattr(torch, dtype_name)
    gen = torch.Generator(device="cpu").manual_seed(23)
    weight_fp32 = torch.randn(out_features, in_features, generator=gen) * 0.04
    stored, scale = quantize(weight_fp32, "block", block)
    stored = stored.to(device)
    scale = scale.to(device)
    x = torch.randn(rows, in_features, generator=gen).to(device=device, dtype=dtype)
    bias = (
        torch.randn(out_features, generator=gen).to(device=device, dtype=dtype)
        if with_bias
        else None
    )
    out = torch.empty((rows, out_features), device=device, dtype=dtype)

    assert fp8_block.can_use_triton_block_fp8(x, stored, scale, block=block)
    ops.scaled_linear(x, stored, scale, bias, out, block=block)

    dense = dequantize(stored.cpu(), scale.cpu(), block).to(device)
    expected = torch.nn.functional.linear(x.float(), dense, None if bias is None else bias.float())
    diff = (out.float() - expected).abs()
    rel = diff.mean().item() / expected.abs().mean().clamp_min(1e-6).item()
    # Decode (M <= 16) keeps 16-bit activations -> tight tolerance; prefill uses FP8 dot.
    limit = 0.01 if rows <= 16 else 0.04
    assert rel < limit, f"Block-FP8 relative error too high (M={rows}): {rel:.4f}"
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), expected.flatten(), dim=0)
    assert cos.item() > 0.998


@pytest.mark.parametrize("rows", [1, 4, 64])
def test_rowwise_w8a16_kernel_matches_dequant_reference(rows: int) -> None:
    _require_cuda_sm80()
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(31)
    out_features, in_features = 512, 384
    weight_fp32 = torch.randn(out_features, in_features, generator=gen) * 0.04
    stored, scale = quantize(weight_fp32, "channel")
    stored = stored.to(device)
    scale = scale.to(device)
    x = torch.randn(rows, in_features, generator=gen).to(device=device, dtype=torch.bfloat16)
    bias = torch.randn(out_features, generator=gen).to(device=device, dtype=torch.bfloat16)
    out = torch.empty((rows, out_features), device=device, dtype=torch.bfloat16)

    fp8_block.triton_w8a16_rowwise_linear(x, stored, scale, bias, out)
    dense = dequantize(stored.cpu(), scale.cpu(), None).to(device)
    expected = torch.nn.functional.linear(x.float(), dense, bias.float())
    rel = (out.float() - expected).abs().mean().item() / expected.abs().mean().clamp_min(
        1e-6
    ).item()
    assert rel < 0.01


def test_block_fp8_cuda_graph_capture_and_replay_zero_alloc() -> None:
    _require_cuda_sm80()
    device = torch.device("cuda")
    out_features, in_features = 1024, 512
    gen = torch.Generator(device="cpu").manual_seed(77)
    weight_fp32 = torch.randn(out_features, in_features, generator=gen) * 0.04
    stored, scale = quantize(weight_fp32, "block", (128, 128))
    stored = stored.to(device)
    scale = scale.to(device)
    x = torch.randn(1, in_features, generator=gen).to(device=device, dtype=torch.bfloat16)
    out = torch.empty((1, out_features), device=device, dtype=torch.bfloat16)

    for _ in range(2):
        ops.scaled_linear(x, stored, scale, None, out, block=(128, 128))
    torch.cuda.synchronize()

    before = torch.cuda.memory_allocated(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.scaled_linear(x, stored, scale, None, out, block=(128, 128))
    after = torch.cuda.memory_allocated(device)
    assert after == before

    x_new = torch.randn(1, in_features, generator=gen).to(device=device, dtype=torch.bfloat16)
    x.copy_(x_new)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()

    eager = torch.empty_like(out)
    ops.scaled_linear(x_new, stored, scale, None, eager, block=(128, 128))
    torch.testing.assert_close(out, eager, rtol=0, atol=0)


def test_triton_backend_registered_and_loadable() -> None:
    _require_cuda_sm80()
    caps = next(c for c in available_backends() if c.name == "triton")
    assert caps.families == frozenset({"linear"})
    assert caps.min_compute_capability == (8, 0)
    cc = torch.cuda.get_device_capability()
    loaded = load_backend(
        ["triton", "torch"],
        device="cuda",
        dtype=DType.BF16,
        cuda_graph=True,
        compute_capability=cc,
    )
    assert loaded.providers["linear"] == "triton"


@pytest.mark.parametrize("rows", [1, 16])
def test_rowwise_decodes_every_e4m3fn_encoding(rows: int) -> None:
    """A one-hot input isolates each weight, including subnormals, 448 and both NaNs."""
    _require_cuda_sm80()
    raw = torch.zeros((256, 64), dtype=torch.uint8)
    raw[:, 0] = torch.arange(256, dtype=torch.uint8)
    weights = raw.view(torch.float8_e4m3fn)
    expected = weights[:, 0].to(torch.float16).expand(rows, -1)
    x = torch.zeros((rows, 64), device="cuda", dtype=torch.float16)
    x[:, 0] = 1
    scale = torch.ones(256, device="cuda")
    out = torch.empty((rows, 256), device="cuda", dtype=x.dtype)
    fp8_block.triton_w8a16_rowwise_linear(x, weights.cuda(), scale, None, out)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0, equal_nan=True)
