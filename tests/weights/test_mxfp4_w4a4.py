"""Products of two MXFP4 matrices: the rounding, and the kernel against it."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.weights import mxfp4  # noqa: E402
from ayaka.weights.mxfp4 import (  # noqa: E402
    FP4_E2M1_LUT,
    dequantize_mxfp4,
    mxfp4_linear,
    quantize_mxfp4,
    rounds_activations,
)


@pytest.mark.unit
def test_values_with_a_code_stay_as_they_are() -> None:
    values = torch.tensor(FP4_E2M1_LUT * 2)
    x = torch.stack([values * 2.0**e for e in (-20, -1, 0, 3, 40)])
    blocks, scales = quantize_mxfp4(x)
    assert torch.equal(dequantize_mxfp4(blocks, scales, dtype=torch.float32), x)
    assert scales.flatten().tolist() == [107, 126, 127, 130, 167]


@pytest.mark.unit
def test_every_value_takes_the_nearest_code() -> None:
    generator = torch.Generator().manual_seed(2)
    x = torch.randn((50, 96), generator=generator) * torch.logspace(-6, 6, 50)[:, None]
    x[7] = 0.0
    blocks, scales = quantize_mxfp4(x)
    back = dequantize_mxfp4(blocks, scales, dtype=torch.float32)
    step = torch.exp2(scales.float() - 127).repeat_interleave(32, dim=1)
    codes = torch.tensor(FP4_E2M1_LUT)
    nearest = ((x / step)[..., None] - codes).abs().amin(-1) * step
    torch.testing.assert_close((x - back).abs(), nearest, rtol=1e-5, atol=0.0)
    assert ((x - back).abs() <= step).all()
    assert not back[7].any()


@pytest.mark.unit
def test_it_has_to_be_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (12, 0))
    assert not rounds_activations(device)
    monkeypatch.setenv("AYAKA_FP4_W4A4_PREFILL", "1")
    assert rounds_activations(device)
    assert not rounds_activations(torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (8, 9))
    assert not rounds_activations(device)


def _case(m: int, n: int, k: int, dtype: Any) -> tuple[Any, Any, Any]:
    generator = torch.Generator("cuda").manual_seed(m + n + k)

    def random(shape: tuple[int, ...], low: int, high: int) -> Any:
        return torch.randint(low, high, shape, device="cuda", generator=generator).to(torch.uint8)

    x = torch.randn((m, k), device="cuda", generator=generator).to(dtype)
    x *= torch.logspace(-2, 2, k // 32, device="cuda").repeat_interleave(32).to(dtype)
    return x, random((n, k // 32, 16), 0, 256), random((n, k // 32), 115, 124)


def _kernel() -> Any:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.ops.backends.cuda import kernels

    lib = kernels._load_library()  # pyright: ignore[reportPrivateUsage]
    if lib is None or not hasattr(lib, "ayaka_mxfp4_w4a4_gemm"):
        pytest.skip("ayaka_cuda_kernels without W4A4 products")
    return kernels.mxfp4_w4a4_gemm


@pytest.mark.gpu
@pytest.mark.parametrize("m", [1, 17, 64, 65, 200])
@pytest.mark.parametrize("n", [5, 64, 131])
@pytest.mark.parametrize("k", [32, 128, 160, 2880])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_the_kernel_multiplies_the_rounded_activations(m: int, n: int, k: int, dtype: str) -> None:
    multiply = _kernel()
    x, blocks, scales = _case(m, n, k, getattr(torch, dtype))
    guarded = x.new_full((m * n + 64,), 7.0)
    out = guarded[: m * n].view(m, n)
    assert multiply(x, blocks, scales, out)
    assert bool((guarded[m * n :] == 7.0).all())
    rounded = dequantize_mxfp4(*quantize_mxfp4(x), dtype=torch.float32)
    weight = dequantize_mxfp4(blocks, scales, dtype=torch.float32)
    # Every product is exact and the sums are kept in FP32.
    expected = (rounded.double() @ weight.double().T).to(x.dtype)
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-3)


@pytest.mark.gpu
def test_long_products_use_it_only_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    multiply = _kernel()
    x, blocks, scales = _case(100, 40, 256, torch.bfloat16)
    exact = mxfp4_linear(x, blocks, scales, native=True)
    rounded = torch.empty_like(exact)
    assert multiply(x, blocks, scales, rounded)
    assert not torch.equal(rounded, exact)
    monkeypatch.setattr(mxfp4, "rounds_activations", lambda _: True)
    assert torch.equal(mxfp4_linear(x, blocks, scales, native=True), rounded)
    few = mxfp4_linear(x[:64], blocks, scales, native=True)
    monkeypatch.undo()
    assert torch.equal(few, mxfp4_linear(x[:64], blocks, scales, native=True))
