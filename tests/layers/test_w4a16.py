"""Safetensors W4A16 (AWQ, GPTQ, compressed-tensors INT4) loader, plan sizing, and GPU kernels."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.engine._plan_helpers import weights_bytes  # noqa: E402
from ayaka.layers.quantization.w4a16 import W4A16Method, repack_w4a16_tensors  # noqa: E402
from ayaka.model_loader.loader import describe_model, load_model  # noqa: E402
from ayaka.ops.backends.torch import linear as ops  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from gpt2_support import run_paged, tensor_data  # noqa: E402
from llama_support import (  # noqa: E402
    llama_config,
    llama_config_dict,
    llama_reference_hidden,
    llama_state,
)
from safetensors_files import write_safetensors  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

    from ayaka.configs.model import ModelConfig


def _pack_awq(u4: Any) -> Any:
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32, device=u4.device)
    grouped = u4.to(torch.int32).reshape(*u4.shape[:-1], u4.shape[-1] // 8, 8)
    return (grouped << shifts).sum(dim=-1).to(torch.int32)


def _pack_seq_last(u4: Any) -> Any:
    shifts = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28], dtype=torch.int32, device=u4.device)
    grouped = u4.to(torch.int32).reshape(*u4.shape[:-1], u4.shape[-1] // 8, 8)
    return (grouped << shifts).sum(dim=-1).to(torch.int32)


def _pack_seq_first(u4: Any) -> Any:
    shifts = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28], dtype=torch.int32, device=u4.device)
    grouped = u4.to(torch.int32).reshape(u4.shape[0] // 8, 8, u4.shape[1])
    return (grouped << shifts.view(1, 8, 1)).sum(dim=1).to(torch.int32)


def _quantize_w4_projection(
    weight_nk: Any, *, packing: str, group_size: int, symmetric: bool, zp_offset: int
) -> tuple[dict[str, Any], Any]:
    """Quantize a ``[N, K]`` weight into W4A16 checkpoint tensors and its dequantized form."""
    out_features, in_features = weight_nk.shape
    num_groups = in_features // group_size
    w_kn = weight_nk.t().contiguous().float()  # [K, N]
    grouped = w_kn.view(num_groups, group_size, out_features)
    if symmetric:
        amax = grouped.abs().amax(dim=1).clamp_min(1e-6)
        scales_gn = amax / 7.0
        zeros_gn = torch.full((num_groups, out_features), 8, dtype=torch.int32)
        q_gn = torch.round(grouped / scales_gn.unsqueeze(1) + 8.0).clamp(0, 15).to(torch.int32)
    else:
        w_min = grouped.amin(dim=1)
        w_max = grouped.amax(dim=1)
        scales_gn = ((w_max - w_min) / 15.0).clamp_min(1e-6)
        zeros_gn = torch.round(-w_min / scales_gn).clamp(zp_offset, 15).to(torch.int32)
        q_gn = (
            torch.round(grouped / scales_gn.unsqueeze(1) + zeros_gn.unsqueeze(1).float())
            .clamp(0, 15)
            .to(torch.int32)
        )
    w_u4_kn = q_gn.reshape(in_features, out_features)
    dense_nk = (
        (w_u4_kn.float() - zeros_gn.repeat_interleave(group_size, dim=0).float())
        * scales_gn.repeat_interleave(group_size, dim=0)
    ).t()

    if packing == "awq":
        tensors: dict[str, Any] = {
            "qweight": _pack_awq(w_u4_kn),
            "scales": scales_gn.float(),
        }
        if not symmetric:
            tensors["qzeros"] = _pack_awq(zeros_gn)
        return tensors, dense_nk

    if packing == "gptq":
        tensors = {
            "qweight": _pack_seq_first(w_u4_kn),
            "scales": scales_gn.float(),
            "g_idx": (torch.arange(in_features, dtype=torch.int32) // group_size),
            # Real AutoGPTQ / GPTQModel checkpoints still serialize qzeros when sym=True.
            "qzeros": _pack_seq_last(zeros_gn - zp_offset),
        }
        return tensors, dense_nk

    # compressed-tensors pack-quantized
    tensors = {
        "weight_packed": _pack_seq_last(w_u4_kn.t().contiguous()),
        "weight_scale": scales_gn.t().contiguous().float(),
        "weight_shape": torch.tensor([out_features, in_features], dtype=torch.int32),
    }
    if not symmetric:
        tensors["weight_zero_point"] = _pack_seq_last(zeros_gn.t().contiguous())
    return tensors, dense_nk


def _build_w4_checkpoint(
    directory: Path,
    config: ModelConfig,
    *,
    packing: str,
    group_size: int = 32,
    symmetric: bool = False,
    zp_offset: int = 0,
    seed: int = 11,
    qk_norm: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    state = llama_state(config, seed=seed, qk_norm=qk_norm)
    stored: dict[str, Any] = {}
    dense: dict[str, Any] = {}
    for name, tensor in state.items():
        if name.endswith("_proj.weight") and ".layers." in name:
            prefix = name.removesuffix("weight")
            parts, deq = _quantize_w4_projection(
                tensor,
                packing=packing,
                group_size=group_size,
                symmetric=symmetric,
                zp_offset=zp_offset,
            )
            for suffix, val in parts.items():
                stored[f"{prefix}{suffix}"] = val
            dense[name] = deq
        else:
            stored[name] = tensor
            dense[name] = tensor

    if packing == "awq":
        recipe: dict[str, object] = {
            "quant_method": "awq",
            "bits": 4,
            "group_size": group_size,
            "version": "gemm",
            "zero_point": not symmetric,
        }
    elif packing == "gptq":
        recipe = {
            "quant_method": "gptq",
            "bits": 4,
            "group_size": group_size,
            "sym": symmetric,
            "desc_act": False,
            "checkpoint_format": "gptq_v2" if zp_offset == 0 else "gptq",
        }
    else:
        recipe = {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "quantization_status": "compressed",
            "ignore": ["lm_head"],
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "type": "int",
                        "num_bits": 4,
                        "strategy": "group",
                        "group_size": group_size,
                        "symmetric": True,
                        "dynamic": False,
                    },
                }
            },
        }

    directory.mkdir(parents=True, exist_ok=True)
    raw = llama_config_dict(config)
    raw["quantization_config"] = recipe
    (directory / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    sf_tensors = {
        name: (
            ("I32", tuple(t.shape), t.contiguous().numpy().tobytes())
            if t.dtype == torch.int32
            else tensor_data(t, torch.float32)
        )
        for name, t in stored.items()
    }
    write_safetensors(directory / "model.safetensors", sf_tensors)
    return directory, dense


@pytest.mark.unit
@pytest.mark.parametrize(
    ("packing", "symmetric", "zp_offset", "arch", "qk_norm"),
    [
        ("awq", False, 0, "Qwen3ForCausalLM", "head"),
        ("awq", True, 0, "LlamaForCausalLM", None),
        ("gptq", False, 1, "LlamaForCausalLM", None),
        ("gptq", False, 0, "LlamaForCausalLM", None),
        ("gptq", True, 0, "LlamaForCausalLM", None),
        ("packed_k", True, 0, "LlamaForCausalLM", None),
    ],
    ids=["awq-qwen3", "awq-sym", "gptq-v1", "gptq-v2", "gptq-sym", "ct-int4-sym"],
)
def test_w4a16_checkpoints_load_and_match_reference(
    tmp_path: Path,
    packing: str,
    symmetric: bool,
    zp_offset: int,
    arch: str,
    qk_norm: str | None,
) -> None:
    config = llama_config(architecture=arch, hidden_size=64, intermediate_size=128)
    ckpt_dir, dense = _build_w4_checkpoint(
        tmp_path / "ckpt",
        config,
        packing=packing,
        group_size=32,
        symmetric=symmetric,
        zp_offset=zp_offset,
        qk_norm=qk_norm,
    )
    model: Any = load_model(ModelSourceConfig(str(ckpt_dir)), DeviceConfig(dtype=DType.FP32))

    qkv = model.layers[0].attn.qkv_proj
    assert isinstance(qkv.method, W4A16Method)
    assert qkv.weight.dtype == torch.int32
    if symmetric:
        assert qkv.weight_zero_point is None
    else:
        assert qkv.weight_zero_point is not None

    gen = torch.Generator().manual_seed(5)
    sequences = [torch.randint(0, 64, (n,), generator=gen) for n in (9, 5)]
    outputs = run_paged(model, sequences, prompt_lengths=[6, 5], chunk=3)
    for sequence, hidden in zip(sequences, outputs, strict=True):
        expected = llama_reference_hidden(dense, config, sequence)
        torch.testing.assert_close(hidden, expected, rtol=1e-4, atol=1e-4)


_QWEN35_TINY: dict[str, Any] = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "tie_word_embeddings": False,
    "text_config": {
        "vocab_size": 64,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "attn_output_gate": True,
        "linear_num_key_heads": 6,
        "linear_num_value_heads": 6,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 128,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
        },
    },
}


@pytest.mark.unit
@pytest.mark.parametrize("packing", ["gptq", "awq"])
def test_modules_a_packer_left_in_16_bit_are_read_from_the_header(
    tmp_path: Path, packing: str
) -> None:
    """The gates have one output per head, which 4-bit packers skip without a note in the config."""

    def write(name: str, tensors: dict[str, Any], recipe: dict[str, object] | None) -> Any:
        directory = tmp_path / name
        directory.mkdir()
        raw = (
            dict(_QWEN35_TINY)
            if recipe is None
            else {**_QWEN35_TINY, "quantization_config": recipe}
        )
        (directory / "config.json").write_text(json.dumps(raw), encoding="utf-8")
        write_safetensors(
            directory / "model.safetensors",
            {
                key: ("I32", tuple(t.shape), t.contiguous().numpy().tobytes())
                if t.dtype == torch.int32
                else tensor_data(t, torch.float32)
                for key, t in tensors.items()
            },
        )
        return directory

    from ayaka.configs.model import ModelConfig
    from ayaka.models.qwen3_5 import Qwen3_5ForConditionalGeneration
    from ayaka.ops.backend import load_backend

    skeleton = Qwen3_5ForConditionalGeneration(
        ModelConfig.from_hf_config(_QWEN35_TINY),
        ops=load_backend(["torch"], device="cpu", dtype=DType.FP32),
        dtype=DType.FP32,
        device="meta",
    )
    gen = torch.Generator().manual_seed(3)
    stored: dict[str, Any] = {}
    dense: dict[str, Any] = {}
    for spec in skeleton.checkpoint_specs():
        value = torch.randn(spec.shape, generator=gen) * 0.1
        if spec.name.endswith(("_proj.weight", "in_proj_qkv.weight", "in_proj_z.weight")):
            parts, value = _quantize_w4_projection(
                value, packing=packing, group_size=32, symmetric=True, zp_offset=0
            )
            stored |= {f"{spec.name.removesuffix('weight')}{k}": v for k, v in parts.items()}
        else:
            stored[spec.name] = value
        dense[spec.name] = value
    recipe: dict[str, object] = {"quant_method": packing, "bits": 4, "group_size": 32}
    recipe |= {"sym": True, "checkpoint_format": "gptq_v2"} if packing == "gptq" else {}
    recipe |= {"version": "gemm", "zero_point": False} if packing == "awq" else {}

    cpu = DeviceConfig(dtype=DType.FP32)
    packed: Any = load_model(ModelSourceConfig(str(write("packed", stored, recipe))), cpu)
    plain: Any = load_model(ModelSourceConfig(str(write("dense", dense, None))), cpu)

    gdn = packed.layers[0].attn
    assert isinstance(gdn.in_proj_qkv.method, W4A16Method)
    assert gdn.in_proj_a.weight.dtype == gdn.in_proj_b.weight.dtype == torch.float32
    assert packed.lm_head.weight.dtype == torch.float32
    linears = {n: m for n, m in packed.named_modules() if hasattr(m, "method")}
    gdn_names = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
    assert {f"layers.0.attn.{name}" for name in gdn_names} <= set(linears)
    assert {"layers.1.attn.q_proj", "layers.1.mlp.gate_up_proj", "lm_head"} <= set(linears)
    for name, module in linears.items():
        reference = plain.get_submodule(name)
        x = torch.randn((3, reference.weight.shape[1]), generator=gen)
        torch.testing.assert_close(module(x), reference(x), rtol=1e-4, atol=1e-4)


@pytest.mark.unit
def test_ayaka_plan_counts_exact_4bit_weight_bytes_and_repack_preserves_size(
    tmp_path: Path,
) -> None:
    config = llama_config(architecture="Qwen3ForCausalLM", hidden_size=64, intermediate_size=128)
    ckpt_dir, _ = _build_w4_checkpoint(
        tmp_path / "awq", config, packing="awq", group_size=32, symmetric=False, qk_norm="head"
    )
    _, meta_model = describe_model(ModelSourceConfig(str(ckpt_dir)), DeviceConfig(dtype=DType.BF16))
    planned_bytes = weights_bytes(meta_model)

    loaded: Any = load_model(ModelSourceConfig(str(ckpt_dir)), DeviceConfig(dtype=DType.BF16))
    actual_bytes = weights_bytes(loaded)
    assert actual_bytes == planned_bytes

    # Repacking preserves exact byte count for every W4A16 linear layer.
    qkv: Any = loaded.layers[0].attn.qkv_proj
    before = (
        qkv.weight.numel() * qkv.weight.element_size()
        + qkv.weight_scale.numel() * qkv.weight_scale.element_size()
        + qkv.weight_zero_point.numel() * qkv.weight_zero_point.element_size()
    )
    rw, rs, rz = repack_w4a16_tensors(
        qkv.weight.data, qkv.weight_scale.data, qkv.weight_zero_point.data, packing="awq"
    )
    assert rz is not None
    after = (
        rw.numel() * rw.element_size()
        + rs.numel() * rs.element_size()
        + rz.numel() * rz.element_size()
    )
    assert after == before


@pytest.mark.unit
def test_w4a16_linear_rejects_bad_qzeros_dtype_and_shapes() -> None:
    from ayaka.core.errors import BackendError

    x = torch.randn(2, 32, dtype=torch.float32)
    out = torch.empty(2, 16, dtype=torch.float32)
    qw_gptq = torch.zeros((4, 16), dtype=torch.int32)
    scales_gptq = torch.ones((1, 16), dtype=torch.float32)

    with pytest.raises(BackendError, match="int32"):
        ops.w4a16_linear(
            x,
            qw_gptq,
            scales_gptq,
            torch.zeros((1, 2), dtype=torch.int16),
            None,
            out,
            group_size=32,
            packing="gptq",
            symmetric=False,
        )

    qw_odd = torch.zeros((4, 12), dtype=torch.int32)
    scales_odd = torch.ones((1, 12), dtype=torch.float32)
    with pytest.raises(BackendError, match="multiple of 8"):
        ops.w4a16_linear(
            x,
            qw_odd,
            scales_odd,
            torch.zeros((1, 1), dtype=torch.int32),
            None,
            torch.empty(2, 12, dtype=torch.float32),
            group_size=32,
            packing="gptq",
            symmetric=False,
        )

    qw_pk = torch.zeros((16, 4), dtype=torch.int32)
    scales_pk = torch.ones((16, 1), dtype=torch.float32)
    with pytest.raises(BackendError, match="qzeros must be"):
        ops.w4a16_linear(
            x,
            qw_pk,
            scales_pk,
            torch.zeros((16, 3), dtype=torch.int32),
            None,
            out,
            group_size=32,
            packing="packed_k",
            symmetric=False,
        )


@pytest.mark.gpu
@pytest.mark.parametrize("packing", ["awq", "gptq", "packed_k"])
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
@pytest.mark.parametrize("rows", [1, 4, 64])
@pytest.mark.parametrize("with_bias", [False, True])
def test_triton_w4a16_gpu_parity(
    packing: Any, symmetric: bool, dtype_name: str, rows: int, with_bias: bool
) -> None:
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is not available")
    cc = torch.cuda.get_device_capability()
    if cc < (8, 0):
        pytest.skip(f"Triton W4A16 requires sm_80+, got sm_{cc[0]}{cc[1]}")

    device = torch.device("cuda")
    dtype = getattr(torch, dtype_name)
    gen = torch.Generator().manual_seed(101)
    # Test K=2048, N=512 (triggers split-K at M=1!)
    in_features, out_features, group_size = 2048, 512, 128
    zp_offset = 1 if (packing == "gptq" and not symmetric) else 0
    weight_nk = torch.randn(out_features, in_features, generator=gen) * 0.04
    parts, dense_nk = _quantize_w4_projection(
        weight_nk,
        packing=packing,
        group_size=group_size,
        symmetric=symmetric,
        zp_offset=zp_offset,
    )
    if packing in ("awq", "gptq"):
        qw = parts["qweight"].to(device)
        sc = parts["scales"].to(device=device, dtype=dtype)
        qz = None if symmetric else parts["qzeros"].to(device)
    else:
        qw = parts["weight_packed"].to(device)
        sc = parts["weight_scale"].to(device=device, dtype=dtype)
        qz = None if symmetric else parts["weight_zero_point"].to(device)

    rw, rs, rz = repack_w4a16_tensors(qw, sc, qz, packing=packing)
    x = torch.randn(rows, in_features, generator=gen).to(device=device, dtype=dtype)
    bias = (
        torch.randn(out_features, generator=gen).to(device=device, dtype=dtype)
        if with_bias
        else None
    )
    out = torch.empty((rows, out_features), device=device, dtype=dtype)

    ops.w4a16_linear(
        x,
        rw,
        rs,
        rz,
        bias,
        out,
        group_size=group_size,
        packing="marlin",
        symmetric=symmetric,
        zp_offset=zp_offset,
    )
    expected = torch.nn.functional.linear(
        x.float(), dense_nk.to(device), None if bias is None else bias.float()
    )
    rel = (out.float() - expected).abs().mean().item() / expected.abs().mean().clamp_min(
        1e-6
    ).item()
    assert rel < 0.01, f"W4A16 Triton relative error too high: {rel:.4f}"


@pytest.mark.gpu
def test_triton_w4a16_cuda_graph_capture_and_replay() -> None:
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is not available")
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Triton W4A16 requires sm_80+")

    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(55)
    in_features, out_features, group_size = 2048, 512, 128
    weight_nk = torch.randn(out_features, in_features, generator=gen) * 0.04
    parts, _ = _quantize_w4_projection(
        weight_nk, packing="awq", group_size=group_size, symmetric=False, zp_offset=0
    )
    rw, rs, rz = repack_w4a16_tensors(
        parts["qweight"].to(device),
        parts["scales"].to(device=device, dtype=torch.bfloat16),
        parts["qzeros"].to(device),
        packing="awq",
    )
    x = torch.randn(1, in_features, generator=gen).to(device=device, dtype=torch.bfloat16)
    out = torch.empty((1, out_features), device=device, dtype=torch.bfloat16)

    for _ in range(2):
        ops.w4a16_linear(x, rw, rs, rz, None, out, group_size=group_size, packing="marlin")
    torch.cuda.synchronize()

    before = torch.cuda.memory_allocated(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.w4a16_linear(x, rw, rs, rz, None, out, group_size=group_size, packing="marlin")
    assert torch.cuda.memory_allocated(device) == before

    x_new = torch.randn(1, in_features, generator=gen).to(device=device, dtype=torch.bfloat16)
    x.copy_(x_new)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()

    eager = torch.empty_like(out)
    ops.w4a16_linear(x_new, rw, rs, rz, None, eager, group_size=group_size, packing="marlin")
    torch.testing.assert_close(out, eager, rtol=0, atol=0)
