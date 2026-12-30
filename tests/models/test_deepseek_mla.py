"""Unit and transformers parity tests for DeepSeek V2/V3 Multi-Head Latent Attention."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.model import ModelConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.core.types import ForwardMode, KVLayoutKind  # noqa: E402
from ayaka.kvcache.storage.pool import LatentKVPool  # noqa: E402
from ayaka.kvcache.storage.spec import LatentKVGroup, LatentKVSpec  # noqa: E402
from ayaka.layers.context import ForwardContext  # noqa: E402
from ayaka.model_loader.loader import load_model  # noqa: E402
from ayaka.models.deepseek_mla import DeepseekV2ForCausalLM  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.weights.manifest import WeightManifest  # noqa: E402
from gpt2_support import load_hf_state, tensor_data  # noqa: E402
from safetensors_files import write_safetensors  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path


def _tiny_ds2_config(*, moe: bool) -> dict[str, Any]:
    return {
        "architectures": ["DeepseekV2ForCausalLM"],
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 16,
        "q_lora_rank": 12,
        "kv_lora_rank": 8,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "tie_word_embeddings": False,
        "rope_theta": 10000.0,
        "rope_interleave": True,
        "n_routed_experts": 4 if moe else 0,
        "num_experts_per_tok": 2 if moe else 0,
        "moe_intermediate_size": 24 if moe else 0,
        "n_shared_experts": 1 if moe else 0,
        "first_k_dense_replace": 1 if moe else 2,
    }


@pytest.mark.unit
def test_deepseek_mla_halves_kv_cache_and_matches_chunked_decode() -> None:
    # Full-scale DeepSeek V2/V3 compression: (512 + 64) vs 2 * 16 * 128 = 4096 => 0.14x
    spec_v2 = LatentKVSpec(
        num_layers=60, kv_lora_rank=512, qk_rope_head_dim=64, block_size=16, dtype=DType.BF16
    )
    assert spec_v2.compression_ratio_vs_kv(num_kv_heads=16, head_dim=128) <= 0.5

    cfg = ModelConfig.from_hf_config(_tiny_ds2_config(moe=False))
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    model = DeepseekV2ForCausalLM(cfg, ops=ops, dtype=DType.FP32)
    torch.manual_seed(9)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.fill_(1.0)
            else:
                param.normal_(0.0, 0.2)

    groups = model.kv_specs(block_size=4, layout=KVLayoutKind.NHD)
    assert len(groups) == 1
    assert isinstance(groups[0], LatentKVGroup)
    assert groups[0].spec.compression_ratio_vs_kv(cfg.num_kv_heads, cfg.head_dim) <= 0.5

    tokens = torch.tensor([2, 5, 11, 17, 23, 29, 35], dtype=torch.int64)
    pool_full = LatentKVPool(groups[0], 8, device="cpu")
    m_full = ops.attention.plan(
        ForwardMode.PREFILL,
        torch.tensor([7], dtype=torch.int32),
        torch.tensor([7], dtype=torch.int32),
        torch.tensor([[1, 2]], dtype=torch.int32),
        4,
    )
    with torch.no_grad():
        h_full = model(
            tokens,
            ForwardContext(
                attention=m_full,
                kv_buffers={},
                latent_kv_buffers={0: pool_full.buffers(0), 1: pool_full.buffers(1)},
            ),
        )

    pool_chunk = LatentKVPool(groups[0], 8, device="cpu")
    bufs = {0: pool_chunk.buffers(0), 1: pool_chunk.buffers(1)}
    parts: list[Any] = []
    for pos, end in ((0, 4), (4, 6), (6, 7)):
        count = end - pos
        pages = math.ceil(end / 4)
        m = ops.attention.plan(
            ForwardMode.DECODE if count == 1 else ForwardMode.PREFILL,
            torch.tensor([count], dtype=torch.int32),
            torch.tensor([end], dtype=torch.int32),
            torch.tensor([list(range(1, pages + 1))], dtype=torch.int32),
            4,
        )
        with torch.no_grad():
            parts.append(
                model(
                    tokens[pos:end],
                    ForwardContext(attention=m, kv_buffers={}, latent_kv_buffers=bufs),
                )
            )
    h_chunk = torch.cat(parts, dim=0)
    torch.testing.assert_close(h_full, h_chunk, rtol=1e-5, atol=1e-5)


@pytest.mark.integration
def test_deepseek_v2_matches_transformers_tiny_cpu() -> None:
    transformers: Any = pytest.importorskip("transformers")
    raw = _tiny_ds2_config(moe=False)
    hf_cfg = transformers.DeepseekV2Config(**raw, attn_implementation="eager")
    ref = transformers.DeepseekV2ForCausalLM(hf_cfg).float().eval()
    torch.manual_seed(31)
    with torch.no_grad():
        for name, param in ref.named_parameters():
            if "norm" in name:
                param.normal_(1.0, 0.1)
            else:
                param.normal_(0.0, 0.2)

    cfg = ModelConfig.from_hf_config(raw)
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    ours = DeepseekV2ForCausalLM(cfg, ops=ops, dtype=DType.FP32)
    load_hf_state(ours, dict(ref.state_dict()))

    tokens = torch.tensor([1, 8, 15, 22, 30, 41], dtype=torch.int64)
    group = ours.kv_specs(block_size=4, layout=ops.kvcache.layout())[0]
    pool = LatentKVPool(group, 8, device="cpu")
    meta = ops.attention.plan(
        ForwardMode.PREFILL,
        torch.tensor([6], dtype=torch.int32),
        torch.tensor([6], dtype=torch.int32),
        torch.tensor([[1, 2]], dtype=torch.int32),
        4,
    )
    ctx = ForwardContext(
        attention=meta,
        kv_buffers={},
        latent_kv_buffers={lid: pool.buffers(lid) for lid in group.layer_ids},
    )
    with torch.no_grad():
        expected = ref(input_ids=tokens[None]).logits[0]
        actual = ours.compute_logits(ours(tokens, ctx))
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def _export_ayaka_ds2_as_hf_state(model: DeepseekV2ForCausalLM) -> dict[str, Any]:
    """Convert an Ayaka DeepseekV2 model state into Hugging Face checkpoint key layout."""
    state: dict[str, Any] = {}
    for name, param in model.named_parameters():
        tensor = param.detach().clone()
        if name == "embed_tokens.weight":
            state["model.embed_tokens.weight"] = tensor
        elif name == "norm.weight":
            state["model.norm.weight"] = tensor
        elif name == "lm_head.weight":
            state["lm_head.weight"] = tensor
        elif name.startswith("layers."):
            parts = name.split(".")
            layer_id = parts[1]
            sub = parts[2]
            if sub in ("input_layernorm", "post_attention_layernorm"):
                state[f"model.layers.{layer_id}.{sub}.weight"] = tensor
            elif sub == "attn":
                proj = parts[3]
                state[f"model.layers.{layer_id}.self_attn.{proj}.weight"] = tensor
            elif sub == "mlp":
                if parts[3] == "gate_up_proj":
                    gate, up = tensor.chunk(2, dim=0)
                    state[f"model.layers.{layer_id}.mlp.gate_proj.weight"] = gate
                    state[f"model.layers.{layer_id}.mlp.up_proj.weight"] = up
                elif parts[3] == "down_proj":
                    state[f"model.layers.{layer_id}.mlp.down_proj.weight"] = tensor
                elif parts[3] == "routed" and parts[4] == "gate":
                    state[f"model.layers.{layer_id}.mlp.gate.weight"] = tensor
                elif parts[3] == "routed" and parts[4] == "experts":
                    num_experts = model.config.num_experts
                    if parts[5] == "gate_up_proj":
                        by_expert = tensor.reshape(num_experts, 2, -1, tensor.shape[1])
                        for expert in range(num_experts):
                            prefix = f"model.layers.{layer_id}.mlp.experts.{expert}"
                            state[f"{prefix}.gate_proj.weight"] = by_expert[expert, 0]
                            state[f"{prefix}.up_proj.weight"] = by_expert[expert, 1]
                    elif parts[5] == "down_proj":
                        by_expert = tensor.reshape(num_experts, -1, tensor.shape[1])
                        for expert in range(num_experts):
                            key = f"model.layers.{layer_id}.mlp.experts.{expert}.down_proj.weight"
                            state[key] = by_expert[expert]
                elif parts[3] == "shared":
                    if parts[4] == "gate_up_proj":
                        gate, up = tensor.chunk(2, dim=0)
                        shared = f"model.layers.{layer_id}.mlp.shared_experts"
                        state[f"{shared}.gate_proj.weight"] = gate
                        state[f"{shared}.up_proj.weight"] = up
                    elif parts[4] == "down_proj":
                        shared = f"model.layers.{layer_id}.mlp.shared_experts"
                        state[f"{shared}.down_proj.weight"] = tensor
    return state


@pytest.mark.unit
def test_deepseek_v2_moe_checkpoint_mapping_and_load_model(tmp_path: Path) -> None:
    raw = _tiny_ds2_config(moe=True)
    cfg = ModelConfig.from_hf_config(raw)
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    ref = DeepseekV2ForCausalLM(cfg, ops=ops, dtype=DType.FP32)
    torch.manual_seed(17)
    with torch.no_grad():
        for name, param in ref.named_parameters():
            if "norm" in name:
                param.fill_(1.0)
            else:
                param.normal_(0.0, 0.2)

    hf_state = _export_ayaka_ds2_as_hf_state(ref)
    ckpt_dir = tmp_path / "ds2-moe"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    write_safetensors(
        ckpt_dir / "model.safetensors",
        {name: tensor_data(tensor, torch.float32) for name, tensor in hf_state.items()},
    )

    mapping = DeepseekV2ForCausalLM.weight_mapping(cfg)
    plan = mapping.bind(WeightManifest.from_directory(ckpt_dir), ref.checkpoint_specs())
    assert len(plan) == len(hf_state)

    loaded = load_model(
        ModelSourceConfig(str(ckpt_dir), offline=True),
        DeviceConfig(device="cpu", dtype=DType.FP32),
        ops=ops,
    )
    assert isinstance(loaded, DeepseekV2ForCausalLM)

    group = loaded.kv_specs(block_size=4, layout=ops.kvcache.layout())[0]
    tokens = torch.tensor([1, 7, 13, 19, 25], dtype=torch.int64)
    ref_pool = LatentKVPool(group, 8, device="cpu")
    load_pool = LatentKVPool(group, 8, device="cpu")
    ref_bufs = {lid: ref_pool.buffers(lid) for lid in group.layer_ids}
    load_bufs = {lid: load_pool.buffers(lid) for lid in group.layer_ids}

    m_pre = ops.attention.plan(
        ForwardMode.PREFILL,
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([[1]], dtype=torch.int32),
        4,
    )
    m_dec = ops.attention.plan(
        ForwardMode.DECODE,
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([5], dtype=torch.int32),
        torch.tensor([[1, 2]], dtype=torch.int32),
        4,
    )
    with torch.no_grad():
        ref_pre = ref.compute_logits(
            ref(
                tokens[:4],
                ForwardContext(attention=m_pre, kv_buffers={}, latent_kv_buffers=ref_bufs),
            )
        )
        load_pre = loaded.compute_logits(
            loaded(
                tokens[:4],
                ForwardContext(attention=m_pre, kv_buffers={}, latent_kv_buffers=load_bufs),
            )
        )
        ref_dec = ref.compute_logits(
            ref(
                tokens[4:],
                ForwardContext(attention=m_dec, kv_buffers={}, latent_kv_buffers=ref_bufs),
            )
        )
        load_dec = loaded.compute_logits(
            loaded(
                tokens[4:],
                ForwardContext(attention=m_dec, kv_buffers={}, latent_kv_buffers=load_bufs),
            )
        )
    torch.testing.assert_close(load_pre, ref_pre, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(load_dec, ref_dec, rtol=1e-5, atol=1e-5)


@pytest.mark.integration
def test_deepseek_v2_moe_matches_transformers_tiny_cpu() -> None:
    transformers: Any = pytest.importorskip("transformers")
    raw = {
        **_tiny_ds2_config(moe=True),
        "routed_scaling_factor": 1.0,
        "norm_topk_prob": False,
        "topk_method": "greedy",
        "scoring_func": "softmax",
    }
    hf_cfg = transformers.DeepseekV2Config(**raw, attn_implementation="eager")
    ref = transformers.DeepseekV2ForCausalLM(hf_cfg).float().eval()
    torch.manual_seed(31)
    with torch.no_grad():
        for name, param in ref.named_parameters():
            if "norm" in name:
                param.normal_(1.0, 0.1)
            else:
                param.normal_(0.0, 0.2)

    hf_state: dict[str, Any] = {}
    for name, tensor in ref.state_dict().items():
        if name.endswith(".mlp.experts.gate_up_proj"):
            prefix = name.removesuffix("gate_up_proj")
            for expert in range(tensor.shape[0]):
                gate, up = tensor[expert].chunk(2, dim=0)
                hf_state[f"{prefix}{expert}.gate_proj.weight"] = gate
                hf_state[f"{prefix}{expert}.up_proj.weight"] = up
        elif name.endswith(".mlp.experts.down_proj"):
            prefix = name.removesuffix("down_proj")
            for expert in range(tensor.shape[0]):
                hf_state[f"{prefix}{expert}.down_proj.weight"] = tensor[expert]
        else:
            hf_state[name] = tensor

    cfg = ModelConfig.from_hf_config(raw)
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    ours = DeepseekV2ForCausalLM(cfg, ops=ops, dtype=DType.FP32)
    load_hf_state(ours, hf_state)

    tokens = torch.tensor([1, 8, 15, 22, 30, 41], dtype=torch.int64)
    group = ours.kv_specs(block_size=4, layout=ops.kvcache.layout())[0]
    pool = LatentKVPool(group, 8, device="cpu")
    meta = ops.attention.plan(
        ForwardMode.PREFILL,
        torch.tensor([6], dtype=torch.int32),
        torch.tensor([6], dtype=torch.int32),
        torch.tensor([[1, 2]], dtype=torch.int32),
        4,
    )
    ctx = ForwardContext(
        attention=meta,
        kv_buffers={},
        latent_kv_buffers={lid: pool.buffers(lid) for lid in group.layer_ids},
    )
    with torch.no_grad():
        expected = ref(input_ids=tokens[None]).logits[0]
        actual = ours.compute_logits(ours(tokens, ctx))
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
