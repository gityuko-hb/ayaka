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


@pytest.mark.unit
def test_qwen3_6_and_qwen3_8_hf_config_defaults_and_tensor_counts() -> None:
    """Official Qwen3.6-35B-A3B and Qwen3.8-27B configs omit attn_output_gate and layer_types."""
    q36_raw: dict[str, Any] = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "tie_word_embeddings": False,
        "text_config": {
            "vocab_size": 248320,
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "full_attention_interval": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 262144,
        },
    }
    q36 = ModelConfig.from_hf_config(q36_raw)
    assert q36.attn_output_gate is True
    assert q36.partial_rotary_factor == 0.25
    assert q36.rope_theta == 10000000.0
    assert q36.mrope_interleaved is True
    assert q36.mrope_section == (11, 11, 10)
    assert q36.norm_topk_prob is True
    assert q36.layer_types.count("linear_attention") == 30
    assert q36.layer_types.count("full_attention") == 10

    ops = load_backend(["torch"], device="cpu", dtype=DType.BF16)
    m36 = Qwen3_5MoeForConditionalGeneration(q36, ops=ops, dtype=DType.BF16, device="meta")
    assert len(m36.checkpoint_specs()) == 31333  # 613 non-expert + 30,720 per-expert 2D
    mapping = Qwen3_5MoeForConditionalGeneration.weight_mapping(q36)
    m36.adapt_checkpoint_specs(["model.language_model.layers.0.mlp.experts.gate_up_proj"], mapping)
    stacked_specs = m36.checkpoint_specs()
    assert len(stacked_specs) == 693  # 613 non-expert + 80 stacked 3D
    by_name = {s.name: s.shape for s in stacked_specs}
    assert by_name["layers.0.mlp.experts.gate_up_proj"] == (256, 1024, 2048)
    assert by_name["layers.0.mlp.experts.down_proj"] == (256, 2048, 512)
    # Verify exact recurrent state slot size: 61.875 MiB
    st36 = m36.state_spec()
    assert st36 is not None
    assert st36.spec.bytes_per_slot() == int(61.875 * 1024 * 1024)

    q38_raw: dict[str, Any] = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "tie_word_embeddings": False,
        "text_config": {
            "vocab_size": 248320,
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "full_attention_interval": 4,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 262144,
        },
    }
    q38 = ModelConfig.from_hf_config(q38_raw)
    assert q38.attn_output_gate is True
    assert q38.partial_rotary_factor == 0.25
    assert q38.layer_types.count("linear_attention") == 48
    assert q38.layer_types.count("full_attention") == 16
    m38 = Qwen3_5ForConditionalGeneration(q38, ops=ops, dtype=DType.BF16, device="meta")
    assert len(m38.checkpoint_specs()) == 851
    st38 = m38.state_spec()
    assert st38 is not None
    assert st38.spec.bytes_per_slot() == int(147.75 * 1024 * 1024)


@pytest.mark.unit
@pytest.mark.parametrize("use_fp8", [False, True])
def test_qwen35_moe_stacked_3d_matches_split_2d_safetensors(tmp_path: Any, use_fp8: bool) -> None:
    """Stacked 3D MoE checkpoints stream cleanly and match per-expert 2D checkpoints bit-for-bit."""
    import json

    from ayaka.configs.device import DeviceConfig
    from ayaka.configs.model_source import ModelSourceConfig
    from ayaka.core.errors import ModelLoadError
    from ayaka.model_loader.loader import load_model
    from ayaka.weights.quant import read_quant_format

    safetensors: Any = pytest.importorskip("safetensors.torch")
    raw = _moe_config()
    raw["text_config"].update(
        hidden_size=128,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_hidden_layers=1,
        layer_types=[_FULL],
    )
    if use_fp8:
        raw["quantization_config"] = {
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["lm_head", "model.language_model.layers.0.mlp.gate"],
        }
    cfg = ModelConfig.from_hf_config(raw)
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    quant = read_quant_format(raw) if use_fp8 else None
    meta = Qwen3_5MoeForConditionalGeneration(
        cfg, ops=ops, dtype=DType.FP32, quant=quant, device="meta"
    )
    gen = torch.Generator().manual_seed(99)
    split_state: dict[str, Any] = {}
    for spec in meta.checkpoint_specs():
        hf_name = spec.name.replace("weight_scale", "weight_scale_inv")
        val = torch.randn(spec.shape, generator=gen)
        if spec.dtype is DType.FP8_E4M3:
            val = val.to(torch.float8_e4m3fn)
        elif hf_name.endswith("scale_inv"):
            val = val.abs() * 0.02
        else:
            val = val * 0.05
        split_state[hf_name] = val

    # Build equivalent stacked 3D state dict directly from split_state.
    stacked_state: dict[str, Any] = {}
    for k, v in split_state.items():
        if ".mlp.experts." not in k:
            stacked_state[k] = v
    gu_list = []
    dn_list = []
    gu_s_list = []
    dn_s_list = []
    for e in range(cfg.num_experts):
        base = f"layers.0.mlp.experts.{e}"
        gu_list.append(
            torch.cat(
                [split_state[f"{base}.gate_proj.weight"], split_state[f"{base}.up_proj.weight"]],
                dim=0,
            )
        )
        dn_list.append(split_state[f"{base}.down_proj.weight"])
        if use_fp8:
            gu_s_list.append(
                torch.cat(
                    [
                        split_state[f"{base}.gate_proj.weight_scale_inv"],
                        split_state[f"{base}.up_proj.weight_scale_inv"],
                    ],
                    dim=0,
                )
            )
            dn_s_list.append(split_state[f"{base}.down_proj.weight_scale_inv"])
    stacked_state["model.language_model.layers.0.mlp.experts.gate_up_proj"] = torch.stack(
        gu_list, dim=0
    )
    stacked_state["model.language_model.layers.0.mlp.experts.down_proj"] = torch.stack(
        dn_list, dim=0
    )
    if use_fp8:
        stacked_state["model.language_model.layers.0.mlp.experts.gate_up_proj_scale_inv"] = (
            torch.stack(gu_s_list, dim=0)
        )
        stacked_state["model.language_model.layers.0.mlp.experts.down_proj_scale_inv"] = (
            torch.stack(dn_s_list, dim=0)
        )

    split_dir = tmp_path / "split"
    stacked_dir = tmp_path / "stacked"
    split_dir.mkdir()
    stacked_dir.mkdir()
    (split_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    (stacked_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    safetensors.save_file(split_state, str(split_dir / "model.safetensors"))
    safetensors.save_file(stacked_state, str(stacked_dir / "model.safetensors"))

    m_split = load_model(ModelSourceConfig(str(split_dir), offline=True), DeviceConfig())
    m_stacked = load_model(ModelSourceConfig(str(stacked_dir), offline=True), DeviceConfig())
    m_stacked_offload = load_model(
        ModelSourceConfig(str(stacked_dir), offline=True),
        DeviceConfig(),
        offload_experts_to_cpu=True,
    )
    x = torch.randn((4, 128), generator=gen)
    torch.testing.assert_close(
        m_split.get_submodule("layers.0.mlp")(x),
        m_stacked.get_submodule("layers.0.mlp")(x),
        atol=0.0,
        rtol=0.0,
    )
    if not use_fp8:
        torch.testing.assert_close(
            m_stacked.get_parameter("layers.0.mlp.experts.gate_up_proj"),
            m_stacked_offload.get_parameter("layers.0.mlp.experts.gate_up_proj"),
            atol=0.0,
            rtol=0.0,
        )
    else:
        assert (
            m_stacked_offload.get_parameter("layers.0.mlp.experts.gate_up_proj").dtype
            == torch.float8_e4m3fn
        )

    # Malformed mixed layout must raise explicitly.
    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    (mixed_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    mixed_state = dict(stacked_state)
    mixed_state["layers.0.mlp.experts.0.down_proj.weight"] = split_state[
        "layers.0.mlp.experts.0.down_proj.weight"
    ]
    safetensors.save_file(mixed_state, str(mixed_dir / "model.safetensors"))
    with pytest.raises(ModelLoadError, match="mixes stacked 3D and per-expert 2D"):
        load_model(ModelSourceConfig(str(mixed_dir), offline=True), DeviceConfig())


@pytest.mark.integration
def test_qwen3_5_moe_loads_stacked_transformers_state_directly() -> None:
    """Load transformers Qwen3_5Moe state_dict() directly without unpacking stacked experts."""
    transformers: Any = pytest.importorskip("transformers")
    raw = _moe_config()
    # Omit attn_output_gate & layer_types to verify HF defaults match transformers exactly.
    tc = dict(raw["text_config"])
    tc.pop("attn_output_gate", None)
    tc.pop("layer_types", None)
    raw_minimal = {**raw, "text_config": tc}
    hf_cfg = transformers.Qwen3_5MoeConfig(
        tie_word_embeddings=False,
        text_config=transformers.Qwen3_5MoeTextConfig(**{**tc, "attn_implementation": "eager"}),
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "num_heads": 4,
            "intermediate_size": 64,
            "out_hidden_size": 32,
        },
    )
    ref = transformers.Qwen3_5MoeForConditionalGeneration(hf_cfg).float().eval()
    torch.manual_seed(29)
    with torch.no_grad():
        for name, param in ref.named_parameters():
            if "A_log" in name:
                param.uniform_(-1.5, 0.2)
            elif "norm" in name or "dt_bias" in name:
                param.normal_(0.0, 0.1)
            else:
                param.normal_(0.0, 0.2)

    cfg = ModelConfig.from_hf_config(raw_minimal)
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    ours = Qwen3_5MoeForConditionalGeneration(cfg, ops=ops, dtype=DType.FP32)
    # Direct load WITHOUT unpacking experts.gate_up_proj / experts.down_proj!
    load_hf_state(ours, dict(ref.state_dict()))

    tokens = torch.tensor([2, 11, 7, 19, 25, 31, 4], dtype=torch.int64)
    block_size = 4
    kv_group = ours.kv_specs(block_size=block_size, layout=ops.kvcache.layout())[0]
    state_group = ours.state_spec()
    assert state_group is not None
    kv_pool = KVPool(kv_group, 8, device="cpu")
    st_pool = RecurrentStatePool(state_group, 2, device="cpu")
    st_pool.zero_slot(1)
    seq_len = tokens.shape[0]
    table = torch.tensor([[1, 2][: math.ceil(seq_len / block_size)]], dtype=torch.int32)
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
        actual = ours.compute_logits(ours(tokens, ctx))
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
