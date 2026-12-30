"""The Inkling 2 Loop configuration: the published file, the loop schedule and refused variants."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from ayaka.configs.inkling import LayerExecution
from ayaka.configs.model import ModelConfig
from ayaka.core.errors import ConfigError, ModelLoadError
from inkling_official import OFFICIAL_CONFIG

pytestmark = pytest.mark.unit


def _with(**text: Any) -> dict[str, Any]:
    config = copy.deepcopy(OFFICIAL_CONFIG)
    config["text_config"].update(text)
    return config


def test_the_published_config_parses() -> None:
    config = ModelConfig.from_hf_config(OFFICIAL_CONFIG)

    assert config.architecture == "Inkling2LoopForConditionalGeneration"
    assert (config.vocab_size, config.hidden_size, config.num_layers) == (200058, 2304, 24)
    assert (config.num_attention_heads, config.num_kv_heads, config.head_dim) == (24, 8, 128)
    assert (config.num_experts, config.experts_per_token) == (128, 8)
    assert config.moe_intermediate_size == 1152
    assert config.sliding_window == 1024
    assert config.context_length == 1_048_576  # the window does not cap the context
    assert config.rope_theta is None
    assert not config.tie_word_embeddings
    assert [i for i, kind in enumerate(config.layer_types) if kind == "full_attention"] == [
        5,
        11,
        17,
        23,
    ]
    inkling = config.inkling
    assert inkling is not None
    assert inkling.padded_vocab_size == 201024
    assert (inkling.loop_start, inkling.loop_end, inkling.loop_passes) == (6, 18, 3)
    assert inkling.loop_gate_rank == 64
    assert (inkling.rel_dim, inkling.rel_extent, inkling.log_scale_floor) == (16, 1024, 8192)
    json.dumps(config.to_dict())  # the fingerprint of the profile and of the disk cache


def test_images_are_squares_of_two_by_two_patches() -> None:
    config = ModelConfig.from_hf_config(OFFICIAL_CONFIG)
    spec = config.vision_spec

    assert config.has_vision
    assert spec is not None
    assert (spec.family, spec.patch_size, spec.spatial_merge_size) == ("inkling2", 20, 2)
    # The published config does not name the placeholder.
    assert spec.image_token_id == 200054
    assert ModelConfig.from_hf_config({**OFFICIAL_CONFIG, "image_token_id": 7}).image_token_id == 7


def test_without_a_vision_config_there_is_no_image_token() -> None:
    raw = {key: value for key, value in OFFICIAL_CONFIG.items() if key != "vision_config"}
    config = ModelConfig.from_hf_config(raw)
    assert not config.has_vision
    assert config.image_token_id is None


def test_schedule_runs_the_core_three_times_with_a_cache_per_run() -> None:
    config = ModelConfig.from_hf_config(OFFICIAL_CONFIG)
    assert config.inkling is not None
    schedule = config.inkling.schedule(config.num_layers)

    assert len(schedule) == 48 == config.inkling.num_executions(24)
    assert [run.execution_id for run in schedule] == list(range(48))
    core = list(range(6, 18))
    assert [run.layer_id for run in schedule] == [*range(6), *core, *core, *core, *range(18, 24)]
    assert sorted(run.cache_id for run in schedule) == list(range(48))
    assert schedule[6] == LayerExecution(6, 6, 0, 6)
    assert schedule[18] == LayerExecution(18, 6, 1, 24)
    assert schedule[30] == LayerExecution(30, 6, 2, 36)
    assert schedule[42] == LayerExecution(42, 18, 0, 18)


def test_cache_ids_follow_the_cache_offset_of_the_reference() -> None:
    config = ModelConfig.from_hf_config(OFFICIAL_CONFIG)
    assert config.inkling is not None
    start, end = 6, 18
    for run in config.inkling.schedule(24):
        # modeling_inkling2_loop.py: cache_offset = num_hidden_layers
        #   + (loop_idx - 1) * num_loop_layers - loop_start, added to the layer index
        offset = 24 + (run.pass_id - 1) * (end - start) - start if run.pass_id else 0
        assert run.cache_id == run.layer_id + offset


def test_the_names_transformers_saves_mean_the_same() -> None:
    config = copy.deepcopy(OFFICIAL_CONFIG)
    text = config["text_config"]
    loop = text.pop("loop_config")
    text |= {
        "loop_layer_index_start": loop["core_start"],
        "loop_layer_index_end": loop["core_end"],
        "loop_num_passes": loop["num_passes"],
        "loop_gate_rank": loop["gate_rank"],
        "max_position_embeddings": text.pop("model_max_length"),
        "conv_kernel_size": text.pop("sconv_kernel_size"),
        "moe_intermediate_size": text.pop("intermediate_size"),
    }
    local = set(text.pop("local_layer_ids"))
    text["layer_types"] = ["hybrid_sliding" if i in local else "hybrid" for i in range(24)]

    assert ModelConfig.from_hf_config(config) == ModelConfig.from_hf_config(OFFICIAL_CONFIG)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ({"use_gate_bias": False}, "use_gate_bias=False is not implemented"),
        ({"q_bias": True}, "q_bias=True is not implemented"),
        ({"attn_res_normalize_values": False}, "attn_res_normalize_values=False"),
        ({"n_shared_experts": 1}, "n_shared_experts=1"),
        ({"scoring_func": "softmax"}, "scoring_func='softmax'"),
        ({"tie_word_embeddings": True}, "separate embedding and output"),
        ({"sconv_kernel_size": 1}, "conv_kernel_size"),
        ({"n_layers_per_attn_res_block": 5}, "multiple of the 5 layers"),
        ({"local_layer_ids": [0, 24]}, "layer 24 is not one of the 24 layers"),
        ({"unpadded_vocab_size": 300000}, "do not fit"),
        ({"num_experts_per_tok": 129}, "between 1 and num_experts"),
    ],
)
def test_variants_it_does_not_run_are_refused(text: dict[str, Any], message: str) -> None:
    with pytest.raises((ConfigError, ValueError), match=message):
        ModelConfig.from_hf_config(_with(**text))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"is_varloop": True}, "variable-loop"),
        ({"core_end": 30}, "ends at layer 30"),
        ({"core_start": 18}, "has no layers"),
        ({"core_start": 7}, "multiple of the 6 layers"),
        ({"num_passes": 0}, "num_passes"),
    ],
)
def test_loops_it_does_not_run_are_refused(change: dict[str, Any], message: str) -> None:
    loop = OFFICIAL_CONFIG["text_config"]["loop_config"] | change
    with pytest.raises((ConfigError, ValueError), match=message):
        ModelConfig.from_hf_config(_with(loop_config=loop))


def test_a_missing_key_is_named() -> None:
    config = _with()
    del config["text_config"]["d_rel"]
    with pytest.raises(ModelLoadError, match="lacks d_rel"):
        ModelConfig.from_hf_config(config)
