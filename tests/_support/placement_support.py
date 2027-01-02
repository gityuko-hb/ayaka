"""Tiny checkpoints of several architectures, and one way to run a prompt through any of them.

The weight placement does not know architectures, so its tests run the same assertions over a
dense model, models with experts stored one by one, a model with latent attention and the hybrid
ones. :func:`write_random_checkpoint` writes what a model declares it reads, over as many shards
as the test asks for; :func:`run_prompt` prefills it in pieces over a fresh cache.

Import this module only from a test that has already done ``pytest.importorskip("torch")``.
"""

from __future__ import annotations

import json
import math
import re
from typing import TYPE_CHECKING, Any, Final

import torch

from ayaka.configs.model import ModelConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.core.types import ForwardMode
from ayaka.kvcache.storage.pool import KVPool, LatentKVPool, RecurrentStatePool
from ayaka.kvcache.storage.spec import LatentKVGroup
from ayaka.layers.context import ForwardContext
from ayaka.memory.placement import (
    PlacementLimits,
    WeightAccess,
    WeightTier,
    plan_placement,
)
from ayaka.models.registry import resolve_model
from ayaka.ops.backend import load_backend
from ayaka.ops.linear_attention import LinearAttentionMetadata
from ayaka.utils.dtypes import DType
from ayaka.weights.quant import read_quant_format
from fp8_support import fp8_data
from gpt2_support import tensor_data
from safetensors_files import write_safetensors

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from ayaka.memory.placement import WeightPlacement
    from ayaka.models.base import CausalLM

__all__ = [
    "ARCHITECTURES",
    "place",
    "projection_shard",
    "random_state",
    "run_prompt",
    "tiny_config",
    "write_checkpoint",
    "write_random_checkpoint",
]

_TOKENS: Final = {torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16"}
_COMMON: Final[dict[str, object]] = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 128,
    "tie_word_embeddings": False,
    "rope_theta": 10000.0,
}
_HYBRID: Final[dict[str, object]] = {
    **{k: v for k, v in _COMMON.items() if k not in ("tie_word_embeddings", "rope_theta")},
    "num_hidden_layers": 4,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "head_dim": 16,
    "attn_output_gate": True,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "linear_conv_kernel_dim": 4,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.5,
    },
}
#: A dense model, two mixtures with experts stored one by one (one of them with a dense first
#: layer and a shared expert beside the routed ones), and the two hybrid models.
ARCHITECTURES: Final[dict[str, dict[str, object]]] = {
    "llama": {
        **_COMMON,
        "architectures": ["LlamaForCausalLM"],
        "num_hidden_layers": 3,
        "head_dim": 8,
    },
    "qwen3_moe": {
        **_COMMON,
        "architectures": ["Qwen3MoeForCausalLM"],
        "num_hidden_layers": 3,
        "head_dim": 8,
        "num_experts": 6,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 12,
        "norm_topk_prob": True,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
    },
    "deepseek": {
        **_COMMON,
        "architectures": ["DeepseekV2ForCausalLM"],
        "num_hidden_layers": 3,
        "num_key_value_heads": 4,
        "head_dim": 16,
        "q_lora_rank": 12,
        "kv_lora_rank": 8,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
        "rope_interleave": True,
        "n_routed_experts": 6,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 24,
        "n_shared_experts": 1,
        "first_k_dense_replace": 1,
    },
    "hybrid": {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "tie_word_embeddings": False,
        "text_config": _HYBRID,
    },
    "hybrid_moe": {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "tie_word_embeddings": False,
        "text_config": {
            **{k: v for k, v in _HYBRID.items() if k != "intermediate_size"},
            "num_experts": 6,
            "num_experts_per_tok": 2,
            # Not hidden_size / 2: a square gate_up would hide a transposed tensor.
            "moe_intermediate_size": 12,
            "shared_expert_intermediate_size": 24,
        },
    },
}


def tiny_config(name: str, **overrides: object) -> dict[str, object]:
    """The ``config.json`` of a tiny model, with ``overrides`` in its text configuration."""
    raw: dict[str, object] = json.loads(json.dumps(ARCHITECTURES[name]))
    text = raw.get("text_config")
    (text if isinstance(text, dict) else raw).update(overrides)
    return raw


def random_state(
    raw: Mapping[str, object], *, stacked: bool = False, seed: int = 0
) -> dict[str, torch.Tensor]:
    """A random tensor for everything the model reads, experts stacked per layer on request."""
    config = ModelConfig.from_hf_config(raw)
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    model_class = resolve_model(config.architecture)
    model = model_class(config, ops=ops, dtype=DType.FP32, device="meta")
    if stacked:
        names = [
            f"model.language_model.layers.0.mlp.experts.{part}"
            for part in ("gate_up_proj", "down_proj")
        ]
        model.adapt_checkpoint_specs(names, model_class.weight_mapping(config))
    generator = torch.Generator().manual_seed(seed)
    state: dict[str, torch.Tensor] = {}
    for spec in model.checkpoint_specs():
        value = torch.randn(spec.shape, generator=generator)
        if spec.name.endswith("a_log"):
            value = value * 0.3 - 0.8
        elif "norm" in spec.name:  # the hybrid models store a norm's offset from one
            value = value * 0.05 + (0.0 if "text_config" in raw else 1.0)
        else:
            value = value * 0.2
        state[spec.name] = value
    return state


def projection_shard(name: str) -> int:
    """Put ``down`` projections in the second shard, as the released stacked checkpoint does."""
    return int("down_proj" in name)


def write_checkpoint(
    directory: Path,
    raw: Mapping[str, object],
    state: Mapping[str, torch.Tensor],
    *,
    shard_of: Callable[[str], int] = projection_shard,
    dtype: torch.dtype = torch.float32,
) -> Path:
    """Write ``config.json``, the shards ``shard_of`` assigns the tensors to, and their index."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    shards: dict[int, dict[str, torch.Tensor]] = {}
    for name, tensor in state.items():
        shards.setdefault(shard_of(name), {})[name] = tensor
    weight_map: dict[str, str] = {}
    for position, (_, tensors) in enumerate(sorted(shards.items()), start=1):
        filename = f"model-{position:05d}-of-{len(shards):05d}.safetensors"
        entries: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        for name, tensor in tensors.items():
            stored = tensor.to(dtype).contiguous()
            payload = stored.reshape(-1).view(torch.uint8).numpy().tobytes()
            entries[name] = (_TOKENS[dtype], tuple(tensor.shape), payload)
            weight_map[name] = filename
        write_safetensors(directory / filename, entries)
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )
    return directory


def write_random_checkpoint(
    directory: Path,
    name: str,
    *,
    stacked: bool = False,
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
    **overrides: object,
) -> Path:
    """A two-shard checkpoint of the tiny model ``name``, ready for ``load_model``."""
    raw = tiny_config(name, **overrides)
    state = random_state(raw, stacked=stacked, seed=seed)
    return write_checkpoint(directory, raw, state, dtype=dtype)


def write_fp8_experts(directory: Path, *, stacked: bool = False) -> ModelSourceConfig:
    """A block FP8 MoE with its scales in a shard before the weights, experts stacked on request."""
    raw: dict[str, Any] = tiny_config(
        "hybrid_moe",
        hidden_size=128,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
    )
    gates = [f"model.language_model.layers.{layer}.mlp.gate" for layer in range(8)]
    raw["quantization_config"] = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "modules_to_not_convert": ["lm_head", *gates],
    }
    config = ModelConfig.from_hf_config(raw)
    model: Any = resolve_model(config.architecture)(
        config,
        ops=load_backend(["torch"], device="cpu", dtype=DType.FP32),
        dtype=DType.FP32,
        device="meta",
        quant=read_quant_format(raw),
    )
    model._stacked_experts = stacked
    generator = torch.Generator().manual_seed(5)
    shards: tuple[dict[str, Any], dict[str, Any]] = ({}, {})
    for spec in model.checkpoint_specs():
        value = torch.randn(spec.shape, generator=generator)
        is_scale = spec.name.endswith("_scale")
        name = re.sub(r"weight_scale$", "weight_scale_inv", spec.name)
        if spec.dtype is DType.FP8_E4M3:
            entry = fp8_data(value.to(torch.float8_e4m3fn))
        else:
            entry = tensor_data(value.abs() * 0.03 + 1e-3 if is_scale else value * 0.2)
        shards[0 if is_scale else 1][name] = entry
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    weight_map: dict[str, str] = {}
    for position, entries in enumerate(shards, start=1):
        filename = f"model-{position:05d}-of-00002.safetensors"
        write_safetensors(directory / filename, entries)
        weight_map |= dict.fromkeys(entries, filename)
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    return ModelSourceConfig(str(directory), offline=True)


def run_prompt(
    model: CausalLM, tokens: Sequence[int], pieces: Sequence[int], *, device: str = "cpu"
) -> torch.Tensor:
    """Logits of every position of ``tokens``, computed in ``pieces`` over a fresh cache.

    The pieces are the rows of successive steps of one request: ``[5, 1, 1]`` prefills five
    tokens and decodes two.
    """
    assert sum(pieces) == len(tokens)
    block_size = 4
    blocks = math.ceil(len(tokens) / block_size) + 1
    groups = model.kv_specs(block_size=block_size, layout=model.ops.kvcache.layout())
    kv_buffers: dict[int, Any] = {}
    latent: dict[int, Any] = {}
    for group in groups:
        if isinstance(group, LatentKVGroup):
            pool: Any = LatentKVPool(group, blocks, device=device)
            latent |= {layer: pool.buffers(layer) for layer in group.layer_ids}
        else:
            pool = KVPool(group, blocks, device=device)
            kv_buffers |= {layer: pool.buffers(layer) for layer in group.layer_ids}
    state_group = model.state_spec()
    states: dict[int, Any] = {}
    if state_group is not None:
        state_pool = RecurrentStatePool(state_group, 2, device=device)
        state_pool.zero_slot(1)
        states = {layer: state_pool.buffers(layer) for layer in state_group.layer_ids}
    ids = torch.tensor(list(tokens), dtype=torch.int64, device=device)

    def ints(values: Sequence[Any]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device=device)

    logits: list[torch.Tensor] = []
    start = 0
    for index, count in enumerate(pieces):
        end = start + count
        meta = model.ops.attention.plan(
            ForwardMode.PREFILL if count > 1 or index == 0 else ForwardMode.DECODE,
            ints([count]),
            ints([end]),
            ints([list(range(1, math.ceil(end / block_size) + 1))]),
            block_size,
        )
        linear = LinearAttentionMetadata(
            is_prefill=count > 1 or index == 0,
            cu_seqlens=ints([0, count]),
            state_slots=ints([1]),
            rows_per_request=ints([count]),
        )
        context = ForwardContext(
            attention=meta,
            kv_buffers=kv_buffers,
            latent_kv_buffers=latent,
            state_buffers=states,
            linear_attention=linear if states else None,
        )
        with torch.no_grad():
            logits.append(model.compute_logits(model(ids[start:end], context)))
        start = end
    return torch.cat(logits)


def place(
    model: CausalLM,
    *,
    resident: float = 0.0,
    in_file: float = 0.0,
    block_buffers: int = 2,
    routed_slots: int = 2,
) -> WeightPlacement:
    """A placement that leaves about ``resident`` of the movable weights on the device.

    ``in_file`` of what is left has no room in the RAM either and stays in the checkpoint file.
    """
    units = model.weight_units()
    kinds = {
        access: [unit for unit in units if unit.access is access]
        for access in (WeightAccess.BLOCK, WeightAccess.ROUTED)
    }
    always = sum(unit.nbytes for unit in units if unit.access is WeightAccess.ALWAYS)
    overhead = 0
    if blocks := kinds[WeightAccess.BLOCK]:
        overhead += block_buffers * max(unit.slab_bytes for unit in blocks)
    if experts := kinds[WeightAccess.ROUTED]:
        overhead += (routed_slots + 1) * experts[0].slab_bytes + 4 * len(experts)
    movable = sum(unit.nbytes for group in kinds.values() for unit in group)
    # Short of the whole model, which would need no buffers at all.
    device = min(always + overhead + int(resident * movable), always + movable - 1)

    def plan(host: int, *, file_tier: bool) -> WeightPlacement:
        limits = PlacementLimits(
            device,
            host,
            file_tier=file_tier,
            block_buffers=block_buffers,
            routed_slots=routed_slots,
        )
        return plan_placement(units, limits)

    everything = plan(1 << 40, file_tier=False)
    if not in_file:
        return everything
    table = sum(unit.nbytes for unit, _ in everything.select(WeightAccess.ROWS, WeightTier.HOST))
    kept = int((1 - in_file) * (everything.host_bytes - table))
    return plan(everything.staging.pinned_bytes + table + kept, file_tier=True)
