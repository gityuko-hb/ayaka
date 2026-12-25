"""Unit and GPU parity tests for Step 2 fused CUDA/Triton kernels."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.layers.norm import RMSNorm, RMSNormGated  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402


@pytest.mark.unit
@pytest.mark.parametrize("unit_offset", [False, True], ids=["standard", "unit_offset"])
def test_rmsnorm_cpu_fallback_and_fused_add(unit_offset: bool) -> None:
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    torch.manual_seed(11)
    norm = RMSNorm(128, eps=1e-6, unit_offset=unit_offset, ops=ops, dtype=torch.float32)
    with torch.no_grad():
        norm.weight.uniform_(-0.2, 0.2)
    x = torch.randn(4, 128)
    r = torch.randn(4, 128)

    scale = (1.0 + norm.weight) if unit_offset else norm.weight
    xf = x.float()
    expected = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * scale
    torch.testing.assert_close(norm(x), expected, atol=1e-5, rtol=1e-5)

    x_fa, r_fa = x.clone(), r.clone()
    norm.fused_add(x_fa, r_fa)
    total = x + r
    expected_fa = total * torch.rsqrt(total.pow(2).mean(-1, keepdim=True) + 1e-6) * scale
    torch.testing.assert_close(r_fa, total, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_fa, expected_fa, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("hidden", [128, 256, 2048], ids=["h128", "h256", "h2048"])
def test_unit_offset_rms_norm_cuda_and_triton_parity(dtype: Any, hidden: int) -> None:
    from ayaka.ops.backends.cuda import kernels as cuda_kernels
    from ayaka.ops.backends.triton import fused_ops as triton_fused

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("requires CUDA GPU and built ayaka_cuda_kernels")

    torch.manual_seed(17)
    ops = load_backend(
        ("torch",), device="cuda", dtype=DType.BF16 if dtype == torch.bfloat16 else DType.FP16
    )
    norm = RMSNorm(hidden, eps=1e-6, unit_offset=True, ops=ops, dtype=dtype, device="cuda")
    with torch.no_grad():
        norm.weight.uniform_(-0.3, 0.3)
    x = torch.randn(8, hidden, dtype=dtype, device="cuda")
    res = torch.randn(8, hidden, dtype=dtype, device="cuda")

    xf = x.float()
    expected = (
        xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + norm.weight.float())
    ).to(dtype)

    out_cu = torch.empty_like(x)
    assert cuda_kernels.fused_rms_norm(x, norm.weight, out_cu, eps=1e-6, weight_offset=1.0)
    torch.testing.assert_close(out_cu, expected, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(norm(x), expected, rtol=1e-2, atol=1e-2)

    out_tr = torch.empty_like(x)
    assert triton_fused.triton_rms_norm(x, norm.weight, out_tr, eps=1e-6, weight_offset=1.0)
    torch.testing.assert_close(out_tr, expected, rtol=1e-2, atol=1e-2)

    x_cu, r_cu = x.clone(), res.clone()
    norm.fused_add(x_cu, r_cu)
    x_tr, r_tr = x.clone(), res.clone()
    assert triton_fused.triton_fused_add_rms_norm(
        x_tr, r_tr, norm.weight, eps=1e-6, weight_offset=1.0
    )
    sum_ref = (x.float() + res.float()).to(dtype)
    sf = sum_ref.float()
    exp_norm = (
        sf * torch.rsqrt(sf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + norm.weight.float())
    ).to(dtype)
    torch.testing.assert_close(r_cu, sum_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x_cu, exp_norm, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x_tr, exp_norm, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("hidden", [128, 384], ids=["warp_h128", "scalar_h384"])
def test_fused_gated_rms_norm_parity(dtype: Any, hidden: int) -> None:
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("requires CUDA GPU and built ayaka_cuda_kernels")

    torch.manual_seed(23)
    layer = RMSNormGated(hidden, eps=1e-6, dtype=dtype, device="cuda")
    with torch.no_grad():
        layer.weight.uniform_(0.5, 1.5)
    x = torch.randn(4, 32, hidden, dtype=dtype, device="cuda")
    z = torch.randn(4, 32, hidden, dtype=dtype, device="cuda")

    xf = x.float()
    normed = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(dtype)
    expected = ((layer.weight * normed) * torch.nn.functional.silu(z.float())).to(dtype)

    out = layer(x, z)
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("ab_dtype", [torch.bfloat16, torch.float16], ids=["ab_bf16", "ab_fp16"])
@pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float32], ids=["p_bf16", "p_f32"])
def test_fused_gdn_gate_parity(ab_dtype: Any, param_dtype: Any) -> None:
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("requires CUDA GPU and built ayaka_cuda_kernels")

    torch.manual_seed(31)
    rows, heads = 17, 32
    a = torch.randn(rows, heads, dtype=ab_dtype, device="cuda") * 8.0
    a[0, :4] = 25.0  # Exercise softplus > 20 threshold regime
    b = torch.randn(rows, heads, dtype=ab_dtype, device="cuda") * 4.0
    a_log = torch.randn(heads, dtype=param_dtype, device="cuda") * 0.5
    dt_bias = torch.randn(heads, dtype=param_dtype, device="cuda")

    g_ref = -a_log.float().exp() * torch.nn.functional.softplus(a.float() + dt_bias.float())
    beta_ref = torch.sigmoid(b.float())

    g_cu = torch.empty((rows, heads), dtype=torch.float32, device="cuda")
    beta_cu = torch.empty_like(g_cu)
    assert cuda_kernels.fused_gdn_gate(a, b, a_log, dt_bias, g_cu, beta_cu)
    torch.testing.assert_close(g_cu, g_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(beta_cu, beta_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32], ids=["bf16", "fp16", "fp32"]
)
@pytest.mark.parametrize("num_experts", [8, 256, 512, 1024], ids=["e8", "e256", "e512", "e1024"])
@pytest.mark.parametrize("renormalize", [False, True], ids=["raw", "renorm"])
def test_fused_moe_route_and_tie_breaking_parity(
    dtype: Any, num_experts: int, renormalize: bool
) -> None:
    from ayaka.ops.backends.cuda import kernels as cuda_kernels
    from ayaka.ops.backends.torch import moe as moe_ops

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("requires CUDA GPU and built ayaka_cuda_kernels")

    torch.manual_seed(43)
    rows, top_k = 6, min(8, num_experts)
    logits = torch.randn(rows, num_experts, dtype=dtype, device="cuda")
    # Force exact ties in last two rows to verify lower-expert-id tie breaking.
    logits[-2, :] = 1.25
    logits[-1, 3] = 5.0
    logits[-1, 7] = 5.0
    if num_experts > 260:
        logits[-1, 259] = 5.0

    probs = torch.softmax(logits.float(), dim=-1)
    ref_w, ref_i = torch.sort(probs, dim=-1, descending=True, stable=True)
    ref_w = ref_w[:, :top_k]
    if renormalize:
        ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True)
    ref_i = ref_i[:, :top_k].int()

    cu_w = torch.empty((rows, top_k), dtype=torch.float32, device="cuda")
    cu_i = torch.empty((rows, top_k), dtype=torch.int32, device="cuda")
    moe_ops.route(logits, cu_w, cu_i, renormalize=renormalize)

    assert torch.equal(cu_i[-2:], ref_i[-2:])
    assert torch.equal(cu_i, ref_i)
    torch.testing.assert_close(cu_w, ref_w, rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("hidden", [2048, 140], ids=["vec8_h2048", "scalar_h140"])
def test_fused_moe_weighted_sum_parity(dtype: Any, hidden: int) -> None:
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("requires CUDA GPU and built ayaka_cuda_kernels")

    torch.manual_seed(59)
    rows, top_k = 5, 8
    values = torch.randn(rows * top_k, hidden, dtype=dtype, device="cuda")
    weights = torch.rand(rows, top_k, dtype=torch.float32, device="cuda")

    ref = (values.float().view(rows, top_k, hidden) * weights.unsqueeze(-1)).sum(dim=1).to(dtype)
    out = torch.empty(rows, hidden, dtype=dtype, device="cuda")
    assert cuda_kernels.fused_moe_weighted_sum(values, weights, out, top_k=top_k)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
def test_fused_moe_route_large_batch_deterministic() -> None:
    from ayaka.ops.backends.cuda import kernels as cuda_kernels
    from ayaka.ops.backends.torch import moe as moe_ops

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("requires CUDA GPU and built ayaka_cuda_kernels")

    torch.manual_seed(71)
    rows, num_experts, top_k = 2048, 256, 8
    logits = torch.randn(rows, num_experts, dtype=torch.bfloat16, device="cuda")
    # Stress multi-warp block_reduce_max -> block_reduce_sum barrier ordering across waves.
    probs = torch.softmax(logits.float(), dim=-1)
    ref_w, ref_i = torch.sort(probs, dim=-1, descending=True, stable=True)
    ref_w = ref_w[:, :top_k] / ref_w[:, :top_k].sum(dim=-1, keepdim=True)
    ref_i = ref_i[:, :top_k].int()

    cu_w = torch.empty((rows, top_k), dtype=torch.float32, device="cuda")
    cu_i = torch.empty((rows, top_k), dtype=torch.int32, device="cuda")
    first_w: Any = None
    first_i: Any = None
    for step in range(30):
        moe_ops.route(logits, cu_w, cu_i, renormalize=True)
        if step == 0:
            assert torch.equal(cu_i, ref_i)
            torch.testing.assert_close(cu_w, ref_w, rtol=1e-5, atol=1e-5)
            first_w = cu_w.clone()
            first_i = cu_i.clone()
        else:
            assert torch.equal(cu_i, first_i)
            assert torch.equal(cu_w, first_w)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_paged_pool_weighted_sum_passes_the_kernel_the_right_dtype(dtype: Any) -> None:
    """The pool binds the kernel itself, so its dtype codes need a check of their own."""
    from ayaka.memory.expert_pool import _weighted_expert_sum
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("requires CUDA GPU and built ayaka_cuda_kernels")
    torch.manual_seed(5)
    rows, top_k, hidden = 3, 8, 2048
    values = torch.randn((rows * top_k, hidden), dtype=dtype, device="cuda")
    weights = torch.rand((rows, top_k), device="cuda")
    expected = (values.float().view(rows, top_k, hidden) * weights.unsqueeze(-1)).sum(1).to(dtype)
    # The kernel accumulates in another order than torch, so a result may round to the neighbour.
    ulp = max(torch.finfo(dtype).eps, 1e-6)
    torch.testing.assert_close(
        _weighted_expert_sum(values, weights, rows, top_k, dtype), expected, rtol=ulp, atol=ulp
    )
