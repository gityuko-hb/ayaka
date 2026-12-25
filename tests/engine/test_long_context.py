"""Long-context contract, YaRN extension, boundary checks, and RoPE cache isolation tests."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.model import ModelConfig, RopeScaling, recommended_yarn_scaling
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.core.errors import ConfigError, InvalidRequestError
from ayaka.core.params import SamplingParams
from ayaka.core.request import TokenizedRequest
from ayaka.core.types import RequestId
from ayaka.engine._plan_helpers import resolve_serving_model_config, rotary_buffer_bytes
from ayaka.entrypoints.cli._flags import build_parser
from ayaka.entrypoints.cli.command import _engine_config
from ayaka.kvcache.prefix.hashing import ChainRoot, root_digest
from ayaka.scheduler.planning import check_context
from ayaka.utils.dtypes import DType

if TYPE_CHECKING:
    from pathlib import Path

torch: Any = pytest.importorskip("torch")


def _qwen36_model_config() -> ModelConfig:
    return ModelConfig.from_hf_config(
        {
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
                "partial_rotary_factor": 0.25,
                "rope_theta": 10_000_000.0,
                "layer_types": [
                    "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)
                ],
            },
        }
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "boundary",
    [32768, 65536, 131072, 262144, 524288, 1_000_000],
)
def test_context_boundaries_exact_t_minus_1_t_and_t_plus_1(boundary: int) -> None:
    """Verify T-1, T (with T-256 prompt + 256 output), and T+1 rejection with no truncation."""
    prompt_len = boundary - 256
    req_exact = TokenizedRequest(
        request_id=RequestId("exact"),
        prompt_token_ids=(1,) * prompt_len,
        sampling=SamplingParams(max_tokens=256),
    )
    assert req_exact.max_total_length == boundary
    check_context(req_exact, boundary)

    req_minus_1 = TokenizedRequest(
        request_id=RequestId("minus1"),
        prompt_token_ids=(1,) * (prompt_len - 1),
        sampling=SamplingParams(max_tokens=256),
    )
    assert req_minus_1.max_total_length == boundary - 1
    check_context(req_minus_1, boundary)

    req_plus_1 = TokenizedRequest(
        request_id=RequestId("plus1"),
        prompt_token_ids=(1,) * prompt_len,
        sampling=SamplingParams(max_tokens=257),
    )
    with pytest.raises(InvalidRequestError, match="must be <= the model context"):
        check_context(req_plus_1, boundary)

    req_prompt_at_cap = TokenizedRequest(
        request_id=RequestId("at-cap"),
        prompt_token_ids=(1,) * boundary,
        sampling=SamplingParams(max_tokens=None),
    )
    with pytest.raises(InvalidRequestError, match="must be shorter than the model context"):
        check_context(req_prompt_at_cap, boundary)


@pytest.mark.unit
def test_qwen36_recommended_yarn_policy_and_caps() -> None:
    """Native <=262144, YaRN 2x through 524288, YaRN 4x through 1,000,000, reject >4x."""
    orig = 262144
    assert recommended_yarn_scaling(orig, 131072) is None
    assert recommended_yarn_scaling(orig, 262144) is None

    s2 = recommended_yarn_scaling(orig, 524288)
    assert s2 == RopeScaling(kind="yarn", factor=2.0, original_max_position_embeddings=orig)

    s4 = recommended_yarn_scaling(orig, 1_000_000)
    assert s4 == RopeScaling(kind="yarn", factor=4.0, original_max_position_embeddings=orig)

    s4_max = recommended_yarn_scaling(orig, 1_010_000)
    assert s4_max == RopeScaling(kind="yarn", factor=4.0, original_max_position_embeddings=orig)

    with pytest.raises(ConfigError) as exc_info:
        recommended_yarn_scaling(orig, orig * 4 + 1)
    assert exc_info.value.code == "MAX_MODEL_LEN_EXCEEDS_CONTEXT"


@pytest.mark.unit
def test_resolve_serving_model_config_and_rotary_buffer_accounting() -> None:
    """Explicit YaRN extends max_position_embeddings; rotary buffer size is accounted accurately."""
    from ayaka.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration
    from ayaka.ops.backend import load_backend

    base = _qwen36_model_config()
    src = ModelSourceConfig("dummy", offline=True)

    # Without explicit scaling, model_config stays native (262144).
    native_cfg = EngineConfig(source=src, max_model_len=262144)
    assert resolve_serving_model_config(base, native_cfg) == base

    # With auto_yarn and 1M target, selects YaRN 4x while preserving original=262144.
    yarn_1m_cfg = EngineConfig(source=src, max_model_len=1_000_000, auto_yarn=True)
    extended = resolve_serving_model_config(base, yarn_1m_cfg)
    assert extended.original_context_length == 262144
    assert extended.max_position_embeddings == 1_000_000
    assert extended.rope_scaling == RopeScaling(
        kind="yarn", factor=4.0, original_max_position_embeddings=262144
    )

    # Requesting 1M with yarn_factor=2.0 must fail cleanly instead of extrapolating beyond 2x.
    with pytest.raises(ConfigError) as exc_info:
        resolve_serving_model_config(
            base, EngineConfig(source=src, max_model_len=1_000_000, yarn_factor=2.0)
        )
    assert exc_info.value.code == "MAX_MODEL_LEN_EXCEEDS_CONTEXT"

    # Rotary cache buffer on meta device is exactly 1,000,000 * 64 * 4 = 256,000,000 bytes.
    ops = load_backend(["torch"], device="cpu", dtype=DType.BF16)
    meta_1m = Qwen3_5MoeForConditionalGeneration(extended, ops=ops, dtype=DType.BF16, device="meta")
    assert rotary_buffer_bytes(meta_1m) == 1_000_000 * 64 * 4


@pytest.mark.unit
def test_prefix_cache_root_isolates_native_vs_yarn_2x_vs_yarn_4x() -> None:
    """Switching RoPE scaling must produce disjoint prefix-cache roots."""
    base = _qwen36_model_config()
    ext2 = base.with_rope_extension(
        RopeScaling(kind="yarn", factor=2.0, original_max_position_embeddings=262144),
        max_position_embeddings=524288,
    )
    ext4 = base.with_rope_extension(
        RopeScaling(kind="yarn", factor=4.0, original_max_position_embeddings=262144),
        max_position_embeddings=1_000_000,
    )

    roots = [
        root_digest(
            ChainRoot(
                model_id="same-id",
                dtype="bf16",
                codec="sealkv_k4v2",
                block_size=16,
                rope_signature=cfg.rope_cache_signature(),
            ),
            salt=None,
        )
        for cfg in (base, ext2, ext4)
    ]
    assert len(set(roots)) == 3


@pytest.mark.unit
def test_cli_rope_scaling_flag_parsing() -> None:
    """Verify --rope-scaling accepts yarn:auto, yarn:<factor>, and JSON objects."""
    parser = build_parser()

    args_auto = parser.parse_args(
        ["plan", "dummy", "--max-model-len", "1000000", "--rope-scaling", "yarn:auto"]
    )
    cfg_auto = _engine_config(args_auto, max_running=1)
    assert cfg_auto.auto_yarn is True
    assert cfg_auto.yarn_factor is None
    assert cfg_auto.rope_scaling is None

    args_f4 = parser.parse_args(
        ["plan", "dummy", "--max-model-len", "1000000", "--rope-scaling", "yarn:4.0"]
    )
    cfg_f4 = _engine_config(args_f4, max_running=1)
    assert cfg_f4.yarn_factor == 4.0
    assert cfg_f4.auto_yarn is False

    raw_json = json.dumps(
        {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 262144}
    )
    args_json = parser.parse_args(["plan", "dummy", "--rope-scaling", raw_json])
    cfg_json = _engine_config(args_json, max_running=1)
    assert cfg_json.rope_scaling == RopeScaling(
        kind="yarn", factor=2.0, original_max_position_embeddings=262144
    )

    with pytest.raises(ConfigError) as exc_info:
        _engine_config(parser.parse_args(["plan", "dummy", "--rope-scaling", "bad-spec"]))
    assert exc_info.value.code == "INVALID_ROPE_SCALING"


@pytest.mark.unit
def test_engine_build_extends_tiny_qwen3_5_with_yarn_and_rejects_unscaled(tmp_path: Path) -> None:
    """End-to-end build_engine rejects >native without YaRN, succeeds and generates with YaRN."""
    from ayaka.configs.cache import CacheConfig
    from ayaka.configs.scheduler import SchedulerConfig
    from ayaka.core.request import GenerateRequest
    from ayaka.engine.build import build_engine
    from ayaka.models.qwen3_5 import Qwen3_5ForConditionalGeneration
    from ayaka.ops.backend import load_backend
    from tiny_model import tiny_tokenizer
    from tokenizer_fakes import FakeTokenizer

    safetensors: Any = pytest.importorskip("safetensors.torch")
    raw_cfg: dict[str, Any] = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "tie_word_embeddings": False,
        "text_config": {
            "vocab_size": FakeTokenizer().vocab_size,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "full_attention_interval": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
            },
        },
    }
    cfg = ModelConfig.from_hf_config(raw_cfg)
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    model = Qwen3_5ForConditionalGeneration(cfg, ops=ops, dtype=DType.FP32)
    gen = torch.Generator().manual_seed(42)
    state: dict[str, Any] = {}
    for spec in model.checkpoint_specs():
        state[spec.name] = torch.randn(spec.shape, generator=gen) * 0.05
    (tmp_path / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
    safetensors.save_file(state, str(tmp_path / "model.safetensors"))

    base_engine_cfg = EngineConfig(
        source=ModelSourceConfig(str(tmp_path), offline=True),
        device=DeviceConfig(device="cpu", dtype=DType.FP32),
        cache=CacheConfig(block_size=4, num_blocks=48, kv_reserve_tokens=128),
        scheduler=SchedulerConfig(max_running=1, max_tokens_per_step=32),
        max_model_len=128,
    )
    # Without --rope-scaling, max_model_len=128 > native 64 MUST be rejected.
    with pytest.raises(ConfigError) as exc_info:
        build_engine(base_engine_cfg, tokenizer=tiny_tokenizer())
    assert exc_info.value.code == "MAX_MODEL_LEN_EXCEEDS_CONTEXT"

    # With auto_yarn=True, extends 64 -> 128 using static YaRN 2x and serves a 90-token prompt!
    ext_cfg = replace(base_engine_cfg, auto_yarn=True)
    engine = build_engine(ext_cfg, tokenizer=tiny_tokenizer())
    try:
        assert engine.model_config.original_context_length == 64
        assert engine.model_config.max_position_embeddings == 128
        assert engine.model_config.rope_scaling is not None
        assert engine.model_config.rope_scaling.factor == 2.0
        req_id = RequestId("yarn-long")
        engine.add_request(
            GenerateRequest(
                request_id=req_id,
                prompt="a" * 90,
                sampling=SamplingParams(temperature=0.0, max_tokens=4),
            )
        )
        outputs = []
        while engine.has_unfinished:
            outputs.extend(engine.step())
        final = [o for o in outputs if o.request_id == req_id and o.finished][-1]
        assert len(final.outputs[0].token_ids) == 4
        assert final.usage.completion_tokens == 4
        assert final.usage.prompt_tokens == 91
        # Exact T+1 rejection at 128-token extended cap (124 prompt tokens + 5 output = 129 > 128).
        with pytest.raises(InvalidRequestError, match="exceed the maximum context length of 128"):
            engine.add_request(
                GenerateRequest(
                    request_id=RequestId("over-cap"),
                    prompt="a" * 123,
                    sampling=SamplingParams(temperature=0.0, max_tokens=5),
                )
            )
    finally:
        engine.shutdown()
