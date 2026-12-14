"""Unit tests for QuantPlan, Qwen3.5 quantizable + host embedding, and PlacementPlanner."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import torch

from ayaka.configs.engine import check_removed_flags
from ayaka.configs.model import ModelConfig
from ayaka.core.errors import ConfigError
from ayaka.layers.quantization.lut3 import Lut3Method
from ayaka.layers.quantization.method import Unquantized
from ayaka.layers.quantization.w4a16 import W4A16Method
from ayaka.memory.placement import (
    PlacementInputs,
    PlacementTier,
    TensorWeightSpec,
    WeightRole,
    plan_placement,
)
from ayaka.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from ayaka.ops.backend import load_backend
from ayaka.utils.dtypes import DType
from ayaka.weights.quant import qwen3_5_target13_quant_plan, read_quant_format


@pytest.mark.unit
def test_read_quant_format_lut3_and_qwen35_target13_plan() -> None:
    fmt = read_quant_format({"quantization_config": {"quant_method": "lut3", "group_size": 128}})
    assert fmt is not None
    assert fmt.is_lut3
    assert fmt.bits == 3
    assert fmt.name == "int3/lut3-g128"

    plan = qwen3_5_target13_quant_plan(group_size=128)
    assert plan.format_for("layers.0.attn.in_proj_a") is None
    assert plan.format_for("layers.0.attn.in_proj_b") is None
    ffn_fmt = plan.format_for("layers.0.mlp.gate_up_proj")
    assert ffn_fmt is not None
    assert ffn_fmt.is_lut3
    gdn_qkv = plan.format_for("layers.0.attn.in_proj_qkv")
    assert gdn_qkv is not None
    assert gdn_qkv.is_w4a16


@pytest.mark.unit
def test_qwen35_quantizable_with_target13_plan_and_host_embedding() -> None:
    cfg = ModelConfig(
        architecture="Qwen3_5ForConditionalGeneration",
        num_layers=2,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=32,
        vocab_size=256,
        max_position_embeddings=512,
        hidden_act="silu",
        norm_eps=1e-6,
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
        tie_word_embeddings=False,
        layer_types=("linear_attention", "full_attention"),
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
    )
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    plan = qwen3_5_target13_quant_plan(group_size=128)
    model = Qwen3_5ForConditionalGeneration(
        cfg,
        ops=ops,
        dtype=DType.FP32,
        device="cpu",
        quant_plan=plan,
        host_embedding=True,
    )
    assert model.embed_tokens.host_resident is True
    assert model.embed_tokens.weight.device.type == "cpu"
    model.embed_tokens.weight.data.normal_()
    rows = model.embed_tokens(torch.tensor([1, 5, 1], dtype=torch.int64))
    assert rows.shape == (3, 128)
    assert torch.equal(rows[0], rows[2])

    gdn_block = model.layers[0]
    assert isinstance(gdn_block.attn.in_proj_a.method, Unquantized)  # type: ignore[union-attr]
    assert isinstance(gdn_block.attn.in_proj_b.method, Unquantized)  # type: ignore[union-attr]
    assert isinstance(gdn_block.attn.in_proj_qkv.method, W4A16Method)  # type: ignore[union-attr]
    assert isinstance(gdn_block.mlp.gate_up_proj.method, Lut3Method)  # type: ignore[union-attr]
    assert isinstance(gdn_block.mlp.down_proj.method, Lut3Method)  # type: ignore[union-attr]
    assert isinstance(model.lm_head.method, W4A16Method)

    roles = model.weight_roles()
    assert roles["embed_tokens"] is WeightRole.EMBED
    assert roles["lm_head"] is WeightRole.LM_HEAD
    assert roles["layers.0.attn.in_proj_a"] is WeightRole.GDN_GATE
    assert roles["layers.0.attn.in_proj_qkv"] is WeightRole.GDN_PROJ
    assert roles["layers.1.attn.q_proj"] is WeightRole.ATTN
    assert roles["layers.0.mlp.gate_up_proj"] is WeightRole.FFN_GATE_UP
    assert roles["layers.0.mlp.down_proj"] is WeightRole.FFN_DOWN


@pytest.mark.unit
def test_placement_planner_respects_vram_budget_and_roles() -> None:
    gb = 1024**3
    specs = (
        TensorWeightSpec("embed_tokens", WeightRole.EMBED, int(2.54 * gb)),
        TensorWeightSpec("gdn_gates", WeightRole.GDN_GATE, int(0.06 * gb)),
        TensorWeightSpec("lm_head", WeightRole.LM_HEAD, int(1.03 * gb)),
        TensorWeightSpec("gdn_attn", WeightRole.GDN_PROJ, int(4.50 * gb)),
        TensorWeightSpec("ffn_down", WeightRole.FFN_DOWN, int(2.60 * gb), tileable=True),
        TensorWeightSpec("ffn_gate_up", WeightRole.FFN_GATE_UP, int(4.10 * gb), tileable=True),
    )
    resident = plan_placement(
        specs,
        PlacementInputs(vram_weight_budget_bytes=13 * gb, pinned_host_budget_bytes=28 * gb),
    )
    assert resident.is_fully_resident
    assert resident.host_embedding
    assert resident.assignments[0].tier is PlacementTier.PINNED_HOST

    spilled = plan_placement(
        specs,
        PlacementInputs(vram_weight_budget_bytes=9 * gb, pinned_host_budget_bytes=28 * gb),
    )
    assert not spilled.is_fully_resident
    assert spilled.spilled_dense_bytes > 0
    by_name = {a.name: a for a in spilled.assignments}
    assert by_name["gdn_gates"].tier is PlacementTier.VRAM
    assert by_name["lm_head"].tier is PlacementTier.VRAM
    assert by_name["ffn_gate_up"].tier is PlacementTier.SPLIT_CPU_GPU


@pytest.mark.unit
def test_removed_flags_fail_fast() -> None:
    check_removed_flags(["--no-cuda-graph", "--port", "8000"])
    with pytest.raises(ConfigError, match="REMOVED_FLAG"):
        check_removed_flags(["--disable-cuda-graph"])
    with pytest.raises(ConfigError, match="--kv-dtype"):
        check_removed_flags(["--kv-fp8=true"])
