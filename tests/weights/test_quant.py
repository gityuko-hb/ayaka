"""The quantization recipe read from ``config.json``: what is accepted, what is refused and why."""

from __future__ import annotations

import copy

import pytest

from ayaka.core.errors import ModelLoadError
from ayaka.utils.dtypes import DType
from ayaka.weights.quant import QuantFormat, read_quant_format

pytestmark = pytest.mark.unit

# Verbatim from the checkpoints' config.json (Hugging Face Hub, read 2026-11-24).
QWEN3_8B_FP8 = {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "quant_method": "fp8",
    "weight_block_size": [128, 128],
}
LLAMA_31_8B_FP8 = {
    "config_groups": {
        "group_0": {
            "input_activations": {
                "block_structure": None,
                "dynamic": False,
                "group_size": None,
                "num_bits": 8,
                "observer": "minmax",
                "observer_kwargs": {},
                "strategy": "tensor",
                "symmetric": True,
                "type": "float",
            },
            "output_activations": None,
            "targets": ["Linear"],
            "weights": {
                "block_structure": None,
                "dynamic": False,
                "group_size": None,
                "num_bits": 8,
                "observer": "minmax",
                "observer_kwargs": {},
                "strategy": "tensor",
                "symmetric": True,
                "type": "float",
            },
        }
    },
    "format": "naive-quantized",
    "global_compression_ratio": 1.4590163747613412,
    "ignore": ["lm_head"],
    "kv_cache_scheme": None,
    "quant_method": "compressed-tensors",
    "quantization_status": "compressed",
}
PHI_4_FP8_DYNAMIC = {
    "config_groups": {
        "group_0": {
            "input_activations": {
                "actorder": None,
                "block_structure": None,
                "dynamic": True,
                "group_size": None,
                "num_bits": 8,
                "observer": None,
                "observer_kwargs": {},
                "strategy": "token",
                "symmetric": True,
                "type": "float",
            },
            "output_activations": None,
            "targets": ["Linear"],
            "weights": {
                "actorder": None,
                "block_structure": None,
                "dynamic": False,
                "group_size": None,
                "num_bits": 8,
                "observer": "mse",
                "observer_kwargs": {},
                "strategy": "channel",
                "symmetric": True,
                "type": "float",
            },
        }
    },
    "format": "float-quantized",
    "global_compression_ratio": 1.2816636668151653,
    "ignore": ["lm_head"],
    "kv_cache_scheme": None,
    "quant_method": "compressed-tensors",
    "quantization_status": "compressed",
}


def test_a_checkpoint_without_a_recipe_is_not_quantized() -> None:
    assert read_quant_format({"architectures": ["LlamaForCausalLM"]}) is None


def test_hugging_face_fp8_is_e4m3_with_128_by_128_blocks() -> None:
    found = read_quant_format({"quantization_config": QWEN3_8B_FP8})

    assert found is not None
    assert found == QuantFormat(
        producer="fp8",
        weight_dtype=DType.FP8_E4M3,
        scale_layout="block",
        block=(128, 128),
        scale_name="weight_scale_inv",
    )
    assert found.name == "fp8_e4m3/block-128x128"
    assert found.bits == 8


def test_compressed_tensors_per_tensor_with_static_inputs_ignores_the_input_scales() -> None:
    found = read_quant_format({"quantization_config": LLAMA_31_8B_FP8})

    assert found is not None
    assert (found.producer, found.scale_layout, found.block) == (
        "compressed-tensors",
        "tensor",
        None,
    )
    assert found.scale_name == "weight_scale"
    assert found.ignored == ("input_scale",)


def test_compressed_tensors_per_channel_with_dynamic_inputs_stores_no_input_scale() -> None:
    found = read_quant_format({"quantization_config": PHI_4_FP8_DYNAMIC})

    assert found is not None
    assert (found.scale_layout, found.ignored, found.name) == ("channel", (), "fp8_e4m3/channel")


def test_compressed_tensors_blocks_take_their_block_structure() -> None:
    recipe = copy.deepcopy(PHI_4_FP8_DYNAMIC)
    weights = recipe["config_groups"]["group_0"]["weights"]  # type: ignore[index]
    weights.update({"strategy": "block", "block_structure": [128, 64]})

    found = read_quant_format({"quantization_config": recipe})

    assert found is not None
    assert (found.scale_layout, found.block) == ("block", (128, 64))


def _with(base: dict[str, object], path: tuple[str, ...], value: object) -> dict[str, object]:
    recipe = copy.deepcopy(base)
    node: dict[str, object] = recipe
    for key in path[:-1]:
        node = node[key]  # type: ignore[assignment]
    node[path[-1]] = value
    return recipe


_WEIGHTS = ("config_groups", "group_0", "weights")


@pytest.mark.parametrize(
    ("recipe", "message"),
    [
        ({"quant_method": "bitsandbytes"}, "quant_method 'bitsandbytes' is not supported"),
        ({"quant_method": "awq", "bits": 8}, "awq bits 8 is not supported"),
        ({"quant_method": "awq", "bits": 4, "version": "marlin"}, "awq version 'marlin'"),
        ({"quant_method": "gptq", "bits": 4, "desc_act": True}, "desc_act=True"),
        (_with(QWEN3_8B_FP8, ("fmt",), "e5m2"), "fmt 'e5m2'"),
        (_with(QWEN3_8B_FP8, ("activation_scheme",), "static"), "activation_scheme 'static'"),
        (_with(QWEN3_8B_FP8, ("weight_block_size",), None), "without weight_block_size"),
        (_with(QWEN3_8B_FP8, ("weight_block_size",), [128]), "two positive integers"),
        (
            _with(QWEN3_8B_FP8, ("modules_to_not_convert",), ["lm_head", "model.layers.0.mlp"]),
            r"leaves \['model.layers.0.mlp'\] in 16 bit",
        ),
        (_with(PHI_4_FP8_DYNAMIC, ("format",), "int-quantized"), "format 'int-quantized'"),
        (_with(PHI_4_FP8_DYNAMIC, ("kv_cache_scheme",), {"num_bits": 8}), "kv_cache_scheme"),
        (_with(PHI_4_FP8_DYNAMIC, ("ignore",), ["lm_head", "re:.*down_proj"]), "16 bit"),
        (_with(PHI_4_FP8_DYNAMIC, (*_WEIGHTS, "type"), "int"), "type is 'int'"),
        (_with(PHI_4_FP8_DYNAMIC, (*_WEIGHTS, "num_bits"), 4), "num_bits is 4"),
        (_with(PHI_4_FP8_DYNAMIC, (*_WEIGHTS, "symmetric"), False), "not symmetric"),
        (_with(PHI_4_FP8_DYNAMIC, (*_WEIGHTS, "strategy"), "group"), "strategy 'group'"),
        (
            _with(PHI_4_FP8_DYNAMIC, ("config_groups", "group_0", "targets"), ["Attention"]),
            "targets",
        ),
        (
            _with(PHI_4_FP8_DYNAMIC, ("quantization_status",), "frozen"),
            "quantization_status 'frozen'",
        ),
    ],
)
def test_what_is_not_run_is_refused_with_the_reason(recipe: object, message: str) -> None:
    with pytest.raises(ModelLoadError, match=message):
        read_quant_format({"quantization_config": recipe})


def test_awq_gptq_and_compressed_int4_recipes_are_accepted() -> None:
    awq = read_quant_format(
        {
            "quantization_config": {
                "quant_method": "awq",
                "bits": 4,
                "group_size": 128,
                "version": "gemm",
                "zero_point": True,
            }
        }
    )
    assert awq is not None
    assert (awq.producer, awq.weight_dtype, awq.group_size, awq.packing, awq.symmetric) == (
        "awq",
        DType.INT4,
        128,
        "awq",
        False,
    )
    assert (awq.weight_name, awq.scale_name, awq.zero_point_name) == ("qweight", "scales", "qzeros")
    assert awq.name == "int4/awq-g128"

    gptq_v1 = read_quant_format(
        {
            "quantization_config": {
                "quant_method": "gptq",
                "bits": 4,
                "group_size": 128,
                "sym": False,
                "desc_act": False,
            }
        }
    )
    assert gptq_v1 is not None
    assert (gptq_v1.packing, gptq_v1.zp_offset, gptq_v1.ignored) == ("gptq", 1, ("g_idx",))

    gptq_v2 = read_quant_format(
        {
            "quantization_config": {
                "quant_method": "gptq",
                "bits": 4,
                "group_size": 128,
                "sym": True,
                "checkpoint_format": "gptq_v2",
            }
        }
    )
    assert gptq_v2 is not None
    assert (
        gptq_v2.symmetric,
        gptq_v2.zero_point_name,
        gptq_v2.zp_offset,
        gptq_v2.ignored,
    ) == (True, None, 0, ("g_idx", "qzeros"))

    ct_int4 = read_quant_format(
        {
            "quantization_config": {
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
                            "group_size": 128,
                            "symmetric": True,
                            "dynamic": False,
                        },
                    }
                },
            }
        }
    )
    assert ct_int4 is not None
    assert (ct_int4.packing, ct_int4.weight_name, ct_int4.scale_name, ct_int4.symmetric) == (
        "packed_k",
        "weight_packed",
        "weight_scale",
        True,
    )


@pytest.mark.parametrize(
    ("overrides", "group_overrides", "message"),
    [
        ({}, {"input_activations": {"num_bits": 8, "type": "int"}}, "W4A8"),
        ({"actorder": "weight"}, {}, "actorder"),
        ({"symmetric": False}, {}, "asymmetric"),
    ],
)
def test_unsupported_compressed_tensors_int4_variants_are_refused(
    overrides: dict[str, object], group_overrides: dict[str, object], message: str
) -> None:
    weights: dict[str, object] = {
        "type": "int",
        "num_bits": 4,
        "strategy": "group",
        "group_size": 128,
        "symmetric": True,
        "dynamic": False,
        **overrides,
    }
    group: dict[str, object] = {"targets": ["Linear"], "weights": weights, **group_overrides}
    recipe: dict[str, object] = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "ignore": ["lm_head"],
        "config_groups": {"group_0": group},
    }
    with pytest.raises(ModelLoadError, match=message):
        read_quant_format({"quantization_config": recipe})


def test_two_config_groups_are_refused() -> None:
    recipe = copy.deepcopy(PHI_4_FP8_DYNAMIC)
    groups = recipe["config_groups"]  # type: ignore[index]
    groups["group_1"] = groups["group_0"]

    with pytest.raises(ModelLoadError, match="2 groups"):
        read_quant_format({"quantization_config": recipe})


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"scale_layout": "block", "block": None}, "block is given exactly"),
        ({"scale_layout": "channel", "block": (1, 1)}, "block is given exactly"),
        ({"scale_layout": "block", "block": (0, 128)}, "positive"),
        ({"weight_dtype": DType.INT8}, "8-bit float"),
    ],
)
def test_an_inconsistent_record_is_refused(fields: dict[str, object], message: str) -> None:
    base: dict[str, object] = {
        "producer": "fp8",
        "weight_dtype": DType.FP8_E4M3,
        "scale_layout": "channel",
        "block": None,
        "scale_name": "weight_scale",
    }
    base.update(fields)

    with pytest.raises(ValueError, match=message):
        QuantFormat(**base)  # type: ignore[arg-type]  # the fields, by design


def test_qwen3_5_dense_fp8_exclusions_are_accepted_and_projections_refused() -> None:
    cfg: dict[str, object] = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": [
                "lm_head",
                "model.embed_tokens",
                "model.language_model.layers.0.input_layernorm",
                "model.language_model.layers.0.linear_attn.A_log",
                "model.language_model.layers.0.linear_attn.conv1d",
                "model.language_model.layers.0.linear_attn.dt_bias",
                "model.language_model.layers.0.linear_attn.in_proj_a",
                "model.language_model.layers.0.linear_attn.in_proj_b",
                "model.language_model.layers.0.linear_attn.norm",
                "model.visual.blocks.0.attn.proj",
                "visual.blocks.0.attn.qkv_proj",
                "mtp.fc",
            ],
        },
    }
    fmt = read_quant_format(cfg)
    assert fmt is not None
    assert (fmt.producer, fmt.weight_dtype, fmt.scale_layout, fmt.block) == (
        "fp8",
        DType.FP8_E4M3,
        "block",
        (128, 128),
    )

    bad = copy.deepcopy(cfg)
    bad_qc = bad["quantization_config"]
    assert isinstance(bad_qc, dict)
    bad_qc["modules_to_not_convert"] = ["lm_head", "model.language_model.layers.0.mlp.down_proj"]
    with pytest.raises(ModelLoadError, match="requires block FP8"):
        read_quant_format(bad)
