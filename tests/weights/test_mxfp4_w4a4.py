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
    # Without allow_w4a4=True, long products stay on W4A16 even when rounds_activations is True.
    assert torch.equal(mxfp4_linear(x, blocks, scales, native=True), exact)
    assert torch.equal(mxfp4_linear(x, blocks, scales, native=True, allow_w4a4=True), rounded)
    few = mxfp4_linear(x[:64], blocks, scales, native=True, allow_w4a4=True)
    monkeypatch.undo()
    assert torch.equal(few, mxfp4_linear(x[:64], blocks, scales, native=True))


@pytest.mark.gpu
def test_w4a4_preserves_subnormal_and_extreme_ue8m0_scales() -> None:
    """UE8M0=0 subnormals must not flush to zero and UE8M0=254 * 2^-126 must not overflow to inf."""
    multiply = _kernel()
    m, n, k = 64, 64, 128

    # UE8M0 = 0 (2^-127): 128 * 1.0 * 2^-127 = 2^-120 (normal BF16 value ~7.523e-37).
    x_one = torch.ones((m, k), device="cuda", dtype=torch.bfloat16)
    blocks_one = torch.full((n, k // 32, 16), 0x22, device="cuda", dtype=torch.uint8)
    scales_zero = torch.zeros((n, k // 32), device="cuda", dtype=torch.uint8)
    out_sub = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    assert multiply(x_one, blocks_one, scales_zero, out_sub)
    want_sub = torch.nn.functional.linear(
        x_one.float(), dequantize_mxfp4(blocks_one, scales_zero, dtype=torch.float32)
    ).to(torch.bfloat16)
    torch.testing.assert_close(out_sub, want_sub, rtol=1e-2, atol=0.0)
    assert bool((out_sub > 0).all())

    # UE8M0 = 254 (2^+127) with code 7 (6.0) times x = 2^-126 -> 128 * 6.0 * 2.0 = 1536.0.
    x_small = torch.full((m, k), 2.0**-126, device="cuda", dtype=torch.bfloat16)
    blocks_max = torch.full((n, k // 32, 16), 0x77, device="cuda", dtype=torch.uint8)
    scales_max = torch.full((n, k // 32), 254, device="cuda", dtype=torch.uint8)
    out_ext = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    assert multiply(x_small, blocks_max, scales_max, out_ext)
    assert bool(torch.isfinite(out_ext).all())
    torch.testing.assert_close(out_ext, torch.full_like(out_ext, 1536.0), rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
def test_gpt_oss_wires_native_mxfp4_and_gates_w4a4_to_prefill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUDA-backed GptOssForCausalLM enables native MXFP4 and restricts W4A4 to PREFILL > 64."""
    from types import SimpleNamespace

    from ayaka.configs.model import ModelConfig
    from ayaka.core.types import ForwardMode
    from ayaka.models.gpt_oss import GptOssForCausalLM, _GptOssExperts
    from ayaka.ops.backend import load_backend
    from ayaka.ops.backends.cuda import kernels as cuda_kernels
    from ayaka.utils.dtypes import DType
    from ayaka.weights.quant import QuantFormat

    _kernel()
    cfg = ModelConfig(
        architecture="GptOssForCausalLM",
        vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        moe_intermediate_size=32,
        num_layers=1,
        num_attention_heads=2,
        num_kv_heads=2,
        head_dim=16,
        hidden_act="silu",
        norm_eps=1e-5,
        tie_word_embeddings=False,
        max_position_embeddings=128,
        rope_theta=10000.0,
        num_experts=2,
        experts_per_token=1,
        sliding_window=32,
    )
    quant = QuantFormat(
        producer="mxfp4",
        weight_dtype=DType.FP4_E2M1,
        scale_layout="block",
        block=(1, 32),
        scale_name="scales",
    )
    cuda_ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16)
    model_cuda = GptOssForCausalLM(cfg, ops=cuda_ops, dtype=DType.BF16, device="cuda", quant=quant)
    experts = [m for m in model_cuda.modules() if isinstance(m, _GptOssExperts)]
    assert experts
    assert all(e.native_mxfp4 for e in experts)

    torch_ops = load_backend(("torch",), device="cpu", dtype=DType.BF16)
    model_cpu = GptOssForCausalLM(cfg, ops=torch_ops, dtype=DType.BF16, device="cpu", quant=quant)
    cpu_experts = [m for m in model_cpu.modules() if isinstance(m, _GptOssExperts)]
    assert cpu_experts
    assert all(not e.native_mxfp4 for e in cpu_experts)

    # Spy W4A4 calls through _GptOssBlock.forward across PREFILL / DECODE / VERIFY / MIXED.
    block = model_cuda.layers[0]
    monkeypatch.setattr(block.attn, "forward", lambda h, _ctx: h)
    block.mlp.router.weight.zero_()  # type: ignore[union-attr]
    block.mlp.router.bias.zero_()  # type: ignore[union-attr]
    block.mlp.router.bias[0] = 10.0  # type: ignore[union-attr,index]
    for param in block.mlp.experts.parameters():  # type: ignore[union-attr]
        if param.dtype == torch.uint8:
            param.fill_(127)
        else:
            param.zero_()

    w4a4_calls = 0
    orig_w4a4 = cuda_kernels.mxfp4_w4a4_gemm

    def spy_w4a4(*args: Any, **kwargs: Any) -> bool:
        nonlocal w4a4_calls
        w4a4_calls += 1
        return orig_w4a4(*args, **kwargs)

    monkeypatch.setattr(mxfp4, "rounds_activations", lambda _: True)
    monkeypatch.setattr(cuda_kernels, "mxfp4_w4a4_gemm", spy_w4a4)

    for mode, rows, want_calls in (
        (ForwardMode.PREFILL, 64, 0),
        (ForwardMode.PREFILL, 65, 2),
        (ForwardMode.DECODE, 65, 0),
        (ForwardMode.VERIFY, 65, 0),
        (ForwardMode.MIXED, 65, 0),
    ):
        w4a4_calls = 0
        x = torch.randn(rows, 32, device="cuda", dtype=torch.bfloat16)
        ctx = SimpleNamespace(attention=SimpleNamespace(mode=mode))
        block(x, None, ctx)
        assert w4a4_calls == want_calls, (
            f"mode={mode} rows={rows}: got {w4a4_calls} != {want_calls}"
        )

    # Disabling native_mxfp4 disables W4A4 even in PREFILL with 65 rows.
    model_cuda.enable_native_mxfp4(False)
    w4a4_calls = 0
    block(
        torch.randn(65, 32, device="cuda", dtype=torch.bfloat16),
        None,
        SimpleNamespace(attention=SimpleNamespace(mode=ForwardMode.PREFILL)),
    )
    assert w4a4_calls == 0
