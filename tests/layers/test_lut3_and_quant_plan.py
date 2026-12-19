"""Unit and GPU tests for Wave 1: LUT-3 3-bit GEMM, QuantPlan, Qwen3.5, Placement, Roofline."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import torch

from ayaka.configs.engine import check_removed_flags
from ayaka.configs.model import ModelConfig
from ayaka.core.errors import ConfigError
from ayaka.layers.quantization.lut3 import (
    LLOYD_MAX_3BIT_LUT,
    Lut3Method,
    pack_lut3_weights,
    quantize_lut3_weights,
    unpack_lut3_weights,
)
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
from ayaka.ops.backends.torch.linear import dequantize_lut3
from ayaka.scheduler.roofline import (
    ExecutionPath,
    HardwareProfile,
    OnlineRooflineSwitcher,
    SpilledSegment,
    crossover_batch_size,
)
from ayaka.utils.dtypes import DType
from ayaka.weights.quant import qwen3_5_target13_quant_plan, read_quant_format


@pytest.mark.unit
def test_lut3_bitpack_roundtrip_and_gaussian_quality() -> None:
    torch.manual_seed(42)
    idx = torch.randint(0, 8, (64, 256), dtype=torch.int64)
    packed = pack_lut3_weights(idx)
    assert packed.dtype == torch.int32
    assert packed.shape == (64, (256 // 32) * 3)
    # Exact 3.00 bpw payload check
    assert packed.nbytes == (64 * 256 * 3) // 8
    unpacked = unpack_lut3_weights(packed)
    assert torch.equal(idx, unpacked)

    # Quantize Gaussian matrix and verify high Lloyd-Max cosine fidelity
    w = torch.randn(128, 256, dtype=torch.float32)
    qw, scales, lut = quantize_lut3_weights(w, group_size=128)
    rec = dequantize_lut3(qw, scales, lut, group_size=128, dtype=torch.float32)
    cos = torch.nn.functional.cosine_similarity(w.flatten(), rec.flatten(), dim=0).item()
    assert cos > 0.980, f"expected Lloyd-Max 3-bit cosine > 0.980, got {cos}"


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
    # 1. Host embedding stays on CPU and uses HostLookupTable
    assert model.embed_tokens.host_resident is True
    assert model.embed_tokens.weight.device.type == "cpu"
    model.embed_tokens.weight.data.normal_()
    rows = model.embed_tokens(torch.tensor([1, 5, 1], dtype=torch.int64))
    assert rows.shape == (3, 128)
    assert torch.equal(rows[0], rows[2])

    # 2. GDN gates stay Unquantized (BF16/compute), GDN projs use W4A16, FFN uses Lut3Method
    gdn_block = model.layers[0]
    assert isinstance(gdn_block.attn.in_proj_a.method, Unquantized)  # type: ignore[union-attr]
    assert isinstance(gdn_block.attn.in_proj_b.method, Unquantized)  # type: ignore[union-attr]
    assert isinstance(gdn_block.attn.in_proj_qkv.method, W4A16Method)  # type: ignore[union-attr]
    assert isinstance(gdn_block.mlp.gate_up_proj.method, Lut3Method)  # type: ignore[union-attr]
    assert isinstance(gdn_block.mlp.down_proj.method, Lut3Method)  # type: ignore[union-attr]
    assert isinstance(model.lm_head.method, W4A16Method)

    # 3. Declarative weight roles classify gates, projections, full attn, FFN, embed, lm_head
    roles = model.weight_roles()
    assert roles["embed_tokens"] is WeightRole.EMBED
    assert roles["lm_head"] is WeightRole.LM_HEAD
    assert roles["layers.0.attn.in_proj_a"] is WeightRole.GDN_GATE
    assert roles["layers.0.attn.in_proj_qkv"] is WeightRole.GDN_PROJ
    assert roles["layers.1.attn.q_proj"] is WeightRole.ATTN
    assert roles["layers.0.mlp.gate_up_proj"] is WeightRole.FFN_GATE_UP
    assert roles["layers.0.mlp.down_proj"] is WeightRole.FFN_DOWN


@pytest.mark.unit
def test_placement_planner_and_online_roofline_switcher() -> None:
    gb = 1024**3
    specs = (
        TensorWeightSpec("embed_tokens", WeightRole.EMBED, int(2.54 * gb)),
        TensorWeightSpec("gdn_gates", WeightRole.GDN_GATE, int(0.06 * gb)),
        TensorWeightSpec("lm_head", WeightRole.LM_HEAD, int(1.03 * gb)),
        TensorWeightSpec("gdn_attn", WeightRole.GDN_PROJ, int(4.50 * gb)),
        TensorWeightSpec("ffn_down", WeightRole.FFN_DOWN, int(2.60 * gb), tileable=True),
        TensorWeightSpec("ffn_gate_up", WeightRole.FFN_GATE_UP, int(4.10 * gb), tileable=True),
    )
    # Fits cleanly inside 13 GiB VRAM weight budget when embed_tokens is host-resident
    resident = plan_placement(
        specs,
        PlacementInputs(vram_weight_budget_bytes=13 * gb, pinned_host_budget_bytes=28 * gb),
    )
    assert resident.is_fully_resident
    assert resident.host_embedding
    assert resident.assignments[0].tier is PlacementTier.PINNED_HOST

    # Tighter 9 GiB budget splits tileable FFN cleanly without spilling GDN gates or lm_head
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

    # Online Roofline switcher: B* ~ 7.5 for 4.25 bpw on Gen5 (52.8 GB/s, F_cpu=1.5 TF)
    prof = HardwareProfile(
        bw_pcie_bps=52.8e9,
        bw_cpu_bps=62.0e9,
        bw_dram_total_bps=62.0e9,
        f_cpu_flops=1.5e12,
    )
    b_star = crossover_batch_size(prof, bits=4.25)
    assert 7.0 < b_star < 8.0

    switcher = OnlineRooflineSwitcher(prof, hysteresis_steps=3)
    seg = SpilledSegment(nbytes=8 * gb, bits=4.25, num_sync_points=64)
    # At B_eff = 1, CPU beats PCIe stream
    d1 = switcher.decide(seg, b_eff=1)
    assert d1.path is ExecutionPath.CPU
    # At verify window B_eff = 12 (> B*), after 3 hysteresis steps switcher flips away from CPU
    # to HYBRID (q* ~ 0.61 beats both CPU 259ms and pure STREAM 163ms); prefill picks STREAM.
    assert switcher.decide(seg, b_eff=12).path is ExecutionPath.CPU
    assert switcher.decide(seg, b_eff=12).path is ExecutionPath.CPU
    d_flip = switcher.decide(seg, b_eff=12)
    assert d_flip.path is ExecutionPath.HYBRID
    assert 0.55 < d_flip.q_star < 0.70
    assert d_flip.est_stream_s < d_flip.est_cpu_s
    assert d_flip.switched is True
    # Prefill always streams spilled weights to GPU (after hysteresis)
    switcher_pf = OnlineRooflineSwitcher(prof, hysteresis_steps=1)
    assert switcher_pf.decide(seg, b_eff=512, is_prefill=True).path is ExecutionPath.STREAM

    # MoE offload spec guard: DSV4-Flash (E=256, k=6, miss=1.0, V=9 -> expansion 8.2x > accept 4.0)
    assert not switcher.should_speculate_on_moe(
        num_experts=256, top_k=6, verify_rows=9, expected_accept=4.0, miss_rate=1.0
    )
    assert switcher.should_speculate_on_moe(
        num_experts=256, top_k=6, verify_rows=9, expected_accept=4.0, miss_rate=0.02
    )


@pytest.mark.unit
def test_removed_flags_fail_fast() -> None:
    check_removed_flags(["--no-cuda-graph", "--port", "8000"])
    with pytest.raises(ConfigError, match="REMOVED_FLAG"):
        check_removed_flags(["--disable-cuda-graph"])
    with pytest.raises(ConfigError, match="--kv-dtype"):
        check_removed_flags(["--kv-fp8=true"])


@pytest.mark.gpu
@pytest.mark.parametrize("m_dim", [1, 4, 9, 16, 32, 64])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_cuda_lut3_linear_matches_reference_and_graph_capture(
    m_dim: int, dtype: torch.dtype
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not cuda_kernels.is_available():
        pytest.skip("ayaka_cuda_kernels native library not built")

    torch.manual_seed(123 + m_dim)
    device = torch.device("cuda")
    n_dim, k_dim, group_size = 256, 512, 128
    w = torch.randn((n_dim, k_dim), dtype=dtype, device=device)
    qw, scales, lut = quantize_lut3_weights(w, group_size=group_size, lut=LLOYD_MAX_3BIT_LUT)
    x = torch.randn((m_dim, k_dim), dtype=dtype, device=device)
    bias = torch.randn((n_dim,), dtype=dtype, device=device)

    out_cuda = torch.empty((m_dim, n_dim), dtype=dtype, device=device)
    cuda_kernels.lut3_linear(x, qw, scales, lut, bias, out_cuda, group_size=group_size)

    # Tensor Core MMA (M >= 4, FP16/BF16) rounds unpacked B weights to compute dtype before MMA;
    # GEMV path (M < 4 or FP32) accumulates in FP32 directly. Match the exact hardware precision.
    ref_dtype = (
        dtype if (m_dim >= 4 and dtype in (torch.float16, torch.bfloat16)) else torch.float32
    )
    dense_ref = dequantize_lut3(qw, scales, lut, group_size=group_size, dtype=ref_dtype)
    out_ref = torch.nn.functional.linear(x.to(ref_dtype), dense_ref, bias.to(ref_dtype)).to(dtype)
    atol = 2e-2 if dtype is torch.float16 else (0.125 if dtype is torch.bfloat16 else 1e-4)
    torch.testing.assert_close(out_cuda, out_ref, atol=atol, rtol=2e-2)

    # Verify CUDA Graph capture & replay (only for one shape to keep test fast)
    if m_dim == 9 and dtype is torch.bfloat16:
        out_graph = torch.empty_like(out_cuda)
        g = torch.cuda.CUDAGraph()
        # Warmup
        cuda_kernels.lut3_linear(x, qw, scales, lut, bias, out_graph, group_size=group_size)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            cuda_kernels.lut3_linear(x, qw, scales, lut, bias, out_graph, group_size=group_size)
        out_graph.zero_()
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_graph, out_cuda, atol=0.0, rtol=0.0)
