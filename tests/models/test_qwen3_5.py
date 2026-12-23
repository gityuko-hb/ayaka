"""Unit and transformers parity tests for Qwen3.5 hybrid Gated DeltaNet + full attention."""

from __future__ import annotations

import math
from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.model import ModelConfig  # noqa: E402
from ayaka.configs.scheduler import SchedulerConfig  # noqa: E402
from ayaka.core.params import SamplingParams  # noqa: E402
from ayaka.core.request import TokenizedRequest  # noqa: E402
from ayaka.core.types import ForwardMode, KVLayoutKind, RequestId  # noqa: E402
from ayaka.execution.runner import ModelRunner  # noqa: E402
from ayaka.kvcache.manager import KVCacheManager  # noqa: E402
from ayaka.kvcache.prefix.hash_cache import HashPrefixCache  # noqa: E402
from ayaka.kvcache.prefix.hashing import ChainRoot  # noqa: E402
from ayaka.kvcache.state_slots import StateCheckpointStore, StateSlotPool  # noqa: E402
from ayaka.kvcache.storage.pool import KVPool, RecurrentStatePool  # noqa: E402
from ayaka.kvcache.storage.spec import KVGroup, RecurrentStateGroup  # noqa: E402
from ayaka.layers.context import ForwardContext  # noqa: E402
from ayaka.models.qwen3_5 import Qwen3_5ForConditionalGeneration, Qwen3_5MoeForConditionalGeneration  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.ops.linear_attention import LinearAttentionMetadata  # noqa: E402
from ayaka.scheduler.scheduler import Scheduler  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from gpt2_support import load_hf_state  # noqa: E402

_LINEAR = "linear_attention"
_FULL = "full_attention"


def _tiny_config_dict() -> dict[str, Any]:
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "tie_word_embeddings": False,
        "text_config": {
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "layer_types": [_LINEAR, _LINEAR, _LINEAR, _FULL],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "attn_output_gate": True,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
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


def _init_random(model: Any, *, seed: int = 7) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "a_log" in name:
                param.uniform_(-2.0, 0.5)
            elif "norm" in name or "dt_bias" in name:
                param.normal_(0.0, 0.1)
            else:
                param.normal_(0.0, 0.2)


def _collect_all_tokens(
    model: Qwen3_5ForConditionalGeneration,
    prompts: list[list[int]],
    *,
    max_tokens_per_step: int,
    prefix_cache: bool,
    gen_tokens: int = 4,
) -> list[list[int]]:
    block_size = 4
    kv_groups = model.kv_specs(block_size=block_size, layout=model.ops.kvcache.layout())
    state_group = model.state_spec()
    assert state_group is not None
    pools = [KVPool(g, 32, device="cpu") for g in kv_groups]
    state_slots = StateSlotPool(4)
    state_pool = RecurrentStatePool(state_group, 4, device="cpu")
    checkpoints = StateCheckpointStore(1 << 20, stride_blocks=1) if prefix_cache else None
    prefix = (
        HashPrefixCache(ChainRoot(model_id="tiny-q35", dtype="fp32", codec="raw", block_size=4))
        if prefix_cache
        else None
    )
    kv = KVCacheManager(
        kv_groups,
        [32],
        max_requests=3,
        max_blocks_per_request=32,
        prefix=prefix,
        state_slots=state_slots,
        state_checkpoints=checkpoints,
    )
    scheduler = Scheduler(
        SchedulerConfig(max_running=3, max_tokens_per_step=max_tokens_per_step),
        kv,
        max_model_len=128,
        max_chunk_tokens=max_tokens_per_step,
        eos_token_ids=frozenset(),
    )
    runner = ModelRunner(
        model,
        pools,
        kv.table,
        max_rows=ModelRunner.required_rows(
            token_budget=max_tokens_per_step, max_running=3, lookahead=0
        ),
        device="cpu",
        eos_token_ids=frozenset(),
        state_pool=state_pool,
        state_checkpoints=checkpoints,
    )
    results: list[list[int]] = []
    for idx, prompt in enumerate(prompts):
        rid = RequestId(f"r-{idx}")
        scheduler.add_request(
            TokenizedRequest(
                request_id=rid,
                prompt_token_ids=tuple(prompt),
                sampling=SamplingParams(temperature=0.0, max_tokens=gen_tokens),
            )
        )
        req_toks: list[int] = []
        while (step := scheduler.schedule()) is not None:
            out = runner.execute(step)
            scheduler.update(out)
            for row_toks in out.tokens:
                if row_toks:
                    req_toks.extend(int(t) for t in row_toks)
        results.append(req_toks)
    return results


@pytest.mark.unit
def test_qwen3_5_specs_and_chunk_state_prefix_invariance() -> None:
    cfg = ModelConfig.from_hf_config(_tiny_config_dict())
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    model = Qwen3_5ForConditionalGeneration(cfg, ops=ops, dtype=DType.FP32)
    _init_random(model)

    kv_groups = model.kv_specs(block_size=4, layout=KVLayoutKind.NHD)
    assert len(kv_groups) == 1
    assert isinstance(kv_groups[0], KVGroup)
    assert kv_groups[0].layer_ids == (3,)

    state_group = model.state_spec()
    assert isinstance(state_group, RecurrentStateGroup)
    assert state_group.layer_ids == (0, 1, 2)

    prefix = [3, 7, 11, 15, 19, 23, 27, 31]  # 2 exact 4-token blocks
    cold = _collect_all_tokens(
        model, [[*prefix, 5, 9, 13]], max_tokens_per_step=64, prefix_cache=False
    )
    chunked = _collect_all_tokens(
        model, [[*prefix, 5, 9, 13]], max_tokens_per_step=3, prefix_cache=False
    )
    warm = _collect_all_tokens(
        model,
        [[*prefix, 1, 2], [*prefix, 5, 9, 13]],
        max_tokens_per_step=6,
        prefix_cache=True,
    )
    assert cold[0] == chunked[0] == warm[1]
    assert len(cold[0]) == 4


def _moe_config() -> dict[str, Any]:
    raw = _tiny_config_dict()
    raw["architectures"] = ["Qwen3_5MoeForConditionalGeneration"]
    tc = raw["text_config"]
    del tc["intermediate_size"]
    tc.update(
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=24,
    )
    return raw


@pytest.mark.unit
def test_qwen35_moe_text_config() -> None:
    from ayaka.models.registry import resolve_model

    raw = _moe_config()
    raw["vision_config"] = {"depth": 4}
    raw["image_token_id"] = 63
    cfg = ModelConfig.from_hf_config(raw)
    assert cfg.is_moe
    assert not cfg.has_vision
    assert cfg.moe_intermediate_size == 16
    assert cfg.shared_expert_intermediate_size == 24
    assert resolve_model(cfg.architecture) is Qwen3_5MoeForConditionalGeneration
    model = Qwen3_5MoeForConditionalGeneration(
        cfg, ops=load_backend(["torch"], device="cpu", dtype=DType.FP32), dtype=DType.FP32
    )
    _init_random(model)
    prompt = [[1, 2, 3, 4, 5, 6, 7]]
    assert _collect_all_tokens(
        model, prompt, max_tokens_per_step=4, prefix_cache=False
    ) == _collect_all_tokens(model, prompt, max_tokens_per_step=16, prefix_cache=False)


@pytest.mark.integration
@pytest.mark.parametrize("moe", [False, True])
def test_qwen3_5_matches_transformers_tiny_cpu(moe: bool) -> None:
    transformers: Any = pytest.importorskip("transformers")
    raw = _moe_config() if moe else _tiny_config_dict()
    tc = dict(raw["text_config"])
    tc["attn_implementation"] = "eager"
    prefix = "Qwen3_5Moe" if moe else "Qwen3_5"
    hf_cfg = getattr(transformers, prefix + "Config")(
        tie_word_embeddings=False,
        text_config=getattr(transformers, prefix + "TextConfig")(**tc),
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "num_heads": 4,
            "intermediate_size": 64,
            "out_hidden_size": 32,
        },
    )
    ref = getattr(transformers, prefix + "ForConditionalGeneration")(hf_cfg).float().eval()
    torch.manual_seed(17)
    with torch.no_grad():
        for name, param in ref.named_parameters():
            if "A_log" in name:
                param.uniform_(-1.5, 0.2)
            elif "norm" in name or "dt_bias" in name:
                param.normal_(0.0, 0.1)
            else:
                param.normal_(0.0, 0.2)

    cfg = ModelConfig.from_hf_config(raw)
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    cls = Qwen3_5MoeForConditionalGeneration if moe else Qwen3_5ForConditionalGeneration
    ours = cls(cfg, ops=ops, dtype=DType.FP32)
    state = {k: v for k, v in ref.state_dict().items() if not k.startswith("model.visual.")}
    # Transformers stacks experts in memory, the checkpoint stores each separately.
    for name in tuple(state):
        if name.endswith(".experts.gate_up_proj"):
            for i, pair in enumerate(state.pop(name)):
                gate, up = pair.chunk(2, dim=0)
                base = name.removesuffix("gate_up_proj") + str(i)
                state[base + ".gate_proj.weight"] = gate
                state[base + ".up_proj.weight"] = up
        elif name.endswith(".experts.down_proj"):
            for i, weight in enumerate(state.pop(name)):
                state[name.removesuffix("down_proj") + str(i) + ".down_proj.weight"] = weight
    load_hf_state(ours, state)

    tokens = torch.tensor([2, 14, 9, 27, 33, 41, 8], dtype=torch.int64)
    block_size = 4
    kv_group = ours.kv_specs(block_size=block_size, layout=ops.kvcache.layout())[0]
    state_group = ours.state_spec()
    assert state_group is not None
    kv_pool = KVPool(kv_group, 8, device="cpu")
    st_pool = RecurrentStatePool(state_group, 2, device="cpu")
    st_pool.zero_slot(1)

    seq_len = tokens.shape[0]
    pages = math.ceil(seq_len / block_size)
    table = torch.tensor([[1, 2][:pages]], dtype=torch.int32)
    attn_meta = ops.attention.plan(
        ForwardMode.PREFILL,
        torch.tensor([seq_len], dtype=torch.int32),
        torch.tensor([seq_len], dtype=torch.int32),
        table,
        block_size,
    )
    lin_meta = LinearAttentionMetadata(
        is_prefill=True,
        cu_seqlens=torch.tensor([0, seq_len], dtype=torch.int32),
        state_slots=torch.tensor([1], dtype=torch.int32),
        rows_per_request=torch.tensor([seq_len], dtype=torch.int32),
    )
    ctx = ForwardContext(
        attention=attn_meta,
        kv_buffers={lid: kv_pool.buffers(lid) for lid in kv_group.layer_ids},
        state_buffers={lid: st_pool.buffers(lid) for lid in state_group.layer_ids},
        linear_attention=lin_meta,
    )
    with torch.no_grad():
        expected = ref(input_ids=tokens[None]).logits[0]
        hidden = ours(tokens, ctx)
        actual = ours.compute_logits(hidden)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def _stored_fp8(state: dict[str, Any], layer: str) -> tuple[Any, Any]:
    """Weight and scales of a projection, with the gate and up parts of a fused one stacked."""
    parts = [layer]
    if layer.endswith("gate_up_proj"):
        base = layer.removesuffix("gate_up_proj")
        parts = [base + "gate_proj", base + "up_proj"]
    return (
        torch.cat([state[part + ".weight"] for part in parts]),
        torch.cat([state[part + ".weight_scale_inv"] for part in parts]),
    )


@pytest.mark.unit
@pytest.mark.parametrize("order", ["single", "weights-first", "scales-first"])
def test_paged_fp8_qwen35_matches_resident_dequantization(tmp_path: Any, order: str) -> None:
    """Read block scales, routed and shared experts through the safetensors loader."""
    import json

    from ayaka.configs.device import DeviceConfig
    from ayaka.configs.model_source import ModelSourceConfig
    from ayaka.model_loader.loader import load_model
    from ayaka.weights.quant import read_quant_format
    from fp8_support import fp8_data
    from gpt2_support import tensor_data
    from safetensors_files import write_safetensors

    raw = _moe_config()
    raw["text_config"].update(
        hidden_size=128,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_hidden_layers=1,
        layer_types=[_FULL],
    )
    raw["quantization_config"] = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "modules_to_not_convert": ["lm_head", "model.language_model.layers.0.mlp.gate"],
    }
    cfg = ModelConfig.from_hf_config(raw)
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    model = Qwen3_5MoeForConditionalGeneration(
        cfg, ops=ops, dtype=DType.FP32, quant=read_quant_format(raw), device="meta"
    )
    generator = torch.Generator().manual_seed(123)
    state: dict[str, Any] = {}
    for spec in model.checkpoint_specs():
        name = spec.name.replace("weight_scale", "weight_scale_inv")
        value = torch.randn(spec.shape, generator=generator)
        if spec.dtype is DType.FP8_E4M3:
            value = value.to(torch.float8_e4m3fn)
        elif name.endswith("scale_inv"):
            value = value.abs() * 0.03
        else:
            value = value * 0.05
        state[name] = value

    def _encoded(tensors: dict[str, Any]) -> dict[str, Any]:
        return {
            name: fp8_data(value) if value.dtype == torch.float8_e4m3fn else tensor_data(value)
            for name, value in tensors.items()
        }

    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    if order == "single":
        write_safetensors(tmp_path / "model.safetensors", _encoded(state))
    else:
        weight_map = {}
        for idx in (1, 2):
            scales_only = (idx == 1) == (order == "scales-first")
            shard = {
                name: value
                for name, value in state.items()
                if name.endswith("scale_inv") == scales_only
            }
            filename = f"model-{idx:05d}-of-00002.safetensors"
            write_safetensors(tmp_path / filename, _encoded(shard))
            weight_map.update(dict.fromkeys(shard, filename))
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map}), encoding="utf-8"
        )
    src = ModelSourceConfig(str(tmp_path), offline=True)
    resident = load_model(src, DeviceConfig())
    paged = load_model(src, DeviceConfig(), offload_experts_to_cpu=True)
    from ayaka.configs.engine import EngineConfig
    from ayaka.configs.host_memory import HostMemoryConfig
    from ayaka.engine.memory_setup import configure_weight_offload

    configure_weight_offload(
        paged,
        EngineConfig(source=src, host_memory=HostMemoryConfig(paged_expert_slots=2)),
        ops=paged.ops,
        device="cpu",
    )
    x = torch.randn((5, 128), generator=generator)
    block = "layers.0.mlp"
    assert paged.get_parameter(block + ".experts.gate_up_proj").dtype == torch.float8_e4m3fn
    for stored in ("mlp.shared_expert.gate_up_proj", "mlp.shared_expert.down_proj", "attn.q_proj"):
        layer = paged.get_submodule("layers.0." + stored)
        source = _stored_fp8(state, "layers.0." + stored)
        assert layer.weight.dtype == torch.float8_e4m3fn
        torch.testing.assert_close(layer.weight.float(), source[0].float(), atol=0, rtol=0)
        torch.testing.assert_close(layer.weight_scale, source[1], atol=0, rtol=0)
    assert paged.get_parameter(block + ".gate.weight").dtype == torch.float32
    for batch in (x, x[:1], x.flip(0), x):
        torch.testing.assert_close(
            resident.get_submodule(block)(batch), paged.get_submodule(block)(batch)
        )


@pytest.mark.unit
def test_fp8_text_projection_exclusion_is_explicit() -> None:
    from ayaka.core.errors import ModelLoadError
    from ayaka.weights.quant import read_quant_format

    raw = _moe_config()
    raw["quantization_config"] = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "modules_to_not_convert": ["model.language_model.layers.0.mlp.experts.1.down_proj"],
    }
    with pytest.raises(ModelLoadError, match="down_proj"):
        read_quant_format(raw)
