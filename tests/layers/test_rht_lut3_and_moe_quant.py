"""Tests for PR 3: Block-RHT Lloyd-Max LUT3 (RHT-LUT3), LS scale refinement, and MoE QuantPlan."""

from __future__ import annotations

import math
from typing import Any

import pytest

from ayaka.utils.dtypes import DType
from ayaka.weights.quant import (
    QuantFormat,
    qwen3_5_target13_quant_plan,
    qwen3_6_moe_quant_plan,
    read_quant_format,
)

torch: Any = pytest.importorskip("torch")
from torch.nn import functional  # noqa: E402

from ayaka.layers.ffn.moe import MoEBlock  # noqa: E402
from ayaka.layers.linear import Linear  # noqa: E402
from ayaka.layers.quantization.lut3 import (  # noqa: E402
    Lut3Method,
    dequantize_lut3_weights,
    quantize_lut3_weights,
)
from ayaka.layers.quantization.rht import block_rht, block_rht_inverse  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402


def _rht_lut3_recipe(group_size: int = 128, rht_block_size: int = 128) -> QuantFormat:
    return QuantFormat(
        producer="lut3",
        weight_dtype=DType.INT3,
        scale_layout="group",
        block=None,
        scale_name="weight_scale",
        group_size=group_size,
        weight_name="weight",
        zero_point_name="weight_zero_point",
        symmetric=True,
        packing="lut3",
        rht_block_size=rht_block_size,
    )


@pytest.mark.unit
def test_block_rht_exact_algebraic_invariance() -> None:
    torch.manual_seed(123)
    x = torch.randn(17, 512, dtype=torch.float32)
    w = torch.randn(128, 512, dtype=torch.float32)

    # 1. Exact inverse: Q_b @ Q_b.T == I
    w_rot = block_rht(w, block_size=128)
    w_rec = block_rht_inverse(w_rot, block_size=128)
    assert (w_rec - w).abs().max().item() < 1e-5

    # 2. Exact linear preservation: (x @ Q_b) @ (W @ Q_b).T == x @ W.T
    x_rot = block_rht(x, block_size=128)
    y_ref = functional.linear(x, w)
    y_rot = functional.linear(x_rot, w_rot)
    rel_err = (y_rot - y_ref).abs().max().item() / y_ref.abs().max().item()
    assert rel_err < 1e-5


@pytest.mark.unit
def test_rht_lut3_beats_plain_lut3_on_heavy_tailed_outliers() -> None:
    """Incoherence processing + LS scale cuts outlier MSE dramatically at identical 3.125 bpw."""
    torch.manual_seed(2026)
    n, k = 128, 512
    w = torch.randn(n, k, dtype=torch.float32) * 0.05
    # Inject 1% heavy-tailed channel outliers (typical of transformer FFN/attention weights).
    outlier_cols = torch.arange(0, k, 64)
    w[:, outlier_cols] *= 18.0

    # Plain LUT3 without RHT and without LS refinement.
    q_plain, s_plain, cb = quantize_lut3_weights(
        w, group_size=128, rht_block_size=None, refine_iters=0
    )
    w_plain = dequantize_lut3_weights(q_plain, s_plain, cb)
    mse_plain = (w - w_plain).square().mean().item()

    # RHT-LUT3 (block 128) + LS refinement — EXACT SAME byte footprint!
    q_rht, s_rht, cb_rht = quantize_lut3_weights(
        w, group_size=128, rht_block_size=128, refine_iters=2
    )
    assert q_rht.nbytes == q_plain.nbytes
    assert s_rht.nbytes == s_plain.nbytes
    w_rht = dequantize_lut3_weights(q_rht, s_rht, cb_rht, rht_block_size=128)
    mse_rht = (w - w_rht).square().mean().item()

    # RHT-LUT3 must slash MSE by >40% (typically 3x-10x on heavy-tailed matrices).
    assert mse_rht < 0.60 * mse_plain
    sqnr_plain = 10.0 * math.log10(w.square().mean().item() / mse_plain)
    sqnr_rht = 10.0 * math.log10(w.square().mean().item() / mse_rht)
    assert sqnr_rht > sqnr_plain + 2.0


@pytest.mark.unit
def test_ls_scale_refinement_is_monotonically_non_increasing() -> None:
    torch.manual_seed(77)
    w = torch.randn(64, 256, dtype=torch.float32) * 0.1
    q0, s0, cb = quantize_lut3_weights(w, group_size=128, rht_block_size=128, refine_iters=0)
    q2, s2, _ = quantize_lut3_weights(w, group_size=128, rht_block_size=128, refine_iters=2)
    mse0 = (w - dequantize_lut3_weights(q0, s0, cb, rht_block_size=128)).square().mean().item()
    mse2 = (w - dequantize_lut3_weights(q2, s2, cb, rht_block_size=128)).square().mean().item()
    assert mse2 <= mse0 + 1e-12


@pytest.mark.unit
def test_lut3_linear_method_with_rht_matches_dequant_reference() -> None:
    torch.manual_seed(11)
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    recipe = _rht_lut3_recipe(group_size=128, rht_block_size=128)
    layer = Linear(256, 96, bias=True, ops=ops, dtype=torch.float32, quant=Lut3Method(recipe))
    w = torch.randn(96, 256, dtype=torch.float32) * 0.08
    b = torch.randn(96, dtype=torch.float32) * 0.02
    qw, sc, cb = quantize_lut3_weights(w, group_size=128, rht_block_size=128, refine_iters=2)
    with torch.no_grad():
        layer.weight.copy_(qw)
        assert layer.weight_scale is not None
        layer.weight_scale.copy_(sc)
        assert layer.weight_zero_point is not None
        layer.weight_zero_point.copy_(cb)
        assert layer.bias is not None
        layer.bias.copy_(b)

    x = torch.randn(5, 256, dtype=torch.float32)
    y = layer(x)
    w_deq = dequantize_lut3_weights(qw, sc, cb, rht_block_size=128)
    y_ref = functional.linear(x, w_deq, b)
    assert torch.allclose(y, y_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.unit
def test_qwen36_moe_quant_plan_and_config_parsing() -> None:
    plan = qwen3_6_moe_quant_plan(expert_mode="rht_lut3", group_size=128, rht_block_size=128)
    # Critical gates stay in BF16 (None).
    assert plan.format_for("layers.0.attn.in_proj_a") is None
    assert plan.format_for("layers.0.attn.in_proj_b") is None
    assert plan.format_for("layers.0.mlp.gate") is None
    assert plan.format_for("layers.0.mlp.shared_expert_gate") is None
    # Routed experts -> 3-bit RHT-LUT3.
    exp_fmt = plan.format_for("layers.0.mlp.experts.gate_up_proj")
    assert exp_fmt is not None
    assert exp_fmt.is_lut3
    assert exp_fmt.rht_block_size == 128
    assert exp_fmt.name == "int3/rht_lut3-b128-g128"
    # Attention & lm_head -> W4A16.
    attn_fmt = plan.format_for("layers.3.attn.qkv_proj")
    assert attn_fmt is not None
    assert attn_fmt.is_w4a16

    # target13 with optional RHT.
    t13 = qwen3_5_target13_quant_plan(group_size=128, rht_block_size=128)
    ffn_fmt = t13.format_for("layers.0.mlp.gate_up_proj")
    assert ffn_fmt is not None
    assert ffn_fmt.rht_block_size == 128

    # HF config parsing round-trip.
    parsed = read_quant_format(
        {
            "quantization_config": {
                "quant_method": "lut3",
                "group_size": 128,
                "rht_block_size": 128,
                "rht_seed": 0x5A17,
            }
        }
    )
    assert parsed is not None
    assert parsed.rht_block_size == 128
    assert parsed.rht_seed == 0x5A17


@pytest.mark.unit
def test_moe_block_rht_lut3_forward_and_compression_ratio() -> None:
    torch.manual_seed(33)
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    block = MoEBlock(256, 128, 8, 2, renormalize=True, ops=ops, dtype=torch.float32)
    with torch.no_grad():
        for p in block.parameters():
            p.normal_(0.0, 0.05)

    x = torch.randn(6, 256, dtype=torch.float32)
    y_fp32 = block(x).clone()
    bf16_equivalent_bytes = (
        block.experts.gate_up_proj.numel() + block.experts.down_proj.numel()
    ) * 2

    recipe = _rht_lut3_recipe(group_size=128, rht_block_size=128)
    block.experts.quantize_to_lut3(recipe, refine_iters=2)
    packed_bytes = (
        block.experts.gate_up_proj.nbytes
        + block.experts.down_proj.nbytes
        + block.experts.get_buffer("gate_up_scale").nbytes // 2  # fp16 equiv
        + block.experts.get_buffer("down_scale").nbytes // 2
    )
    # 3.125 bpw vs 16 bpw -> >5x smaller than BF16.
    assert bf16_equivalent_bytes / packed_bytes > 4.9

    y_q = block(x)
    # 1. Exact parity against explicit dequantized RHT-LUT3 experts.
    gu_q, gu_s, dn_q, dn_s, cb = block.experts.stacked_lut3()
    deq_block = MoEBlock(256, 128, 8, 2, renormalize=True, ops=ops, dtype=torch.float32)
    with torch.no_grad():
        deq_block.gate.weight.copy_(block.gate.weight)
        gu_dense = torch.cat(
            [dequantize_lut3_weights(gu_q[e], gu_s[e], cb, rht_block_size=128) for e in range(8)],
            dim=0,
        )
        dn_dense = torch.cat(
            [dequantize_lut3_weights(dn_q[e], dn_s[e], cb, rht_block_size=128) for e in range(8)],
            dim=0,
        )
        deq_block.experts.gate_up_proj.copy_(gu_dense)
        deq_block.experts.down_proj.copy_(dn_dense)
    assert torch.allclose(y_q, deq_block(x), atol=1e-4, rtol=1e-4)

    # 2. Stays near the theoretical 3-bit 3-projection SwiGLU Lloyd-Max bound (~0.952 cosine).
    cos = functional.cosine_similarity(y_q.flatten(), y_fp32.flatten(), dim=0).item()
    assert cos > 0.93


@pytest.mark.gpu
def test_rht_lut3_moe_block_on_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    torch.manual_seed(55)
    ops = load_backend(("torch",), device="cuda", dtype=DType.FP16)
    block = MoEBlock(256, 128, 8, 2, renormalize=True, ops=ops, dtype=torch.float16, device="cuda")
    with torch.no_grad():
        for p in block.parameters():
            p.normal_(0.0, 0.05)

    x = torch.randn(4, 256, dtype=torch.float16, device="cuda")
    y_fp16 = block(x).clone()
    recipe = _rht_lut3_recipe(group_size=128, rht_block_size=128)
    block.experts.quantize_to_lut3(recipe, refine_iters=2)
    y_q = block(x)
    assert torch.isfinite(y_q).all().item()
    cos = functional.cosine_similarity(
        y_q.float().flatten(), y_fp16.float().flatten(), dim=0
    ).item()
    assert cos > 0.93
