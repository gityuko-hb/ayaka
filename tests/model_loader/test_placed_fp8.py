"""Experts of an FP8 checkpoint with 128x128 blocks compute the same logits wherever they are."""

from __future__ import annotations

import gc
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.model import ModelConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.core.errors import ConfigError  # noqa: E402
from ayaka.engine.weight_placement import placement_units  # noqa: E402
from ayaka.layers.ffn.moe import paged_experts  # noqa: E402
from ayaka.memory.placement import (  # noqa: E402
    PlacementLimits,
    WeightAccess,
    WeightTier,
    plan_placement,
)
from ayaka.model_loader.loader import describe_model, load_model  # noqa: E402
from ayaka.models.registry import resolve_model  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.weights.quant import read_quant_format  # noqa: E402
from fp8_support import HF_FP8_BLOCK, fp8_data  # noqa: E402
from gpt2_support import tensor_data  # noqa: E402
from placement_support import place, run_prompt, tiny_config  # noqa: E402
from safetensors_files import write_safetensors  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

    from ayaka.memory.placement import WeightPlacement

TOKENS = [3, 9, 27, 14, 42, 5, 11, 60, 33, 8, 21, 50]
PIECES = [9, 1, 1, 1]
CONFIGS = {
    "cpu": DeviceConfig(),
    "cuda": DeviceConfig(device="cuda", dtype=DType.BF16, backends=("torch",), cuda_graph=False),
}
#: The resident model computes in the model's type, the pool in FP8; BF16 rounds them apart.
TOLERANCE = {"cpu": 2e-5, "cuda": 1e-1}

on_every_device = pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.unit),
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.gpu,
                pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning"),
            ],
        ),
    ],
)


def _raw() -> dict[str, Any]:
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
    return raw


def _on_meta(raw: dict[str, Any], dtype: DType) -> Any:
    config = ModelConfig.from_hf_config(raw)
    ops = load_backend(["torch"], device="cpu", dtype=dtype)
    model_class = resolve_model(config.architecture)
    return model_class(config, ops=ops, dtype=dtype, device="meta", quant=read_quant_format(raw))


def _write(directory: Path, *, scales_first: bool = False) -> ModelSourceConfig:
    """A random checkpoint in one file, or with the scales in a shard before the weights."""
    raw = _raw()
    generator = torch.Generator().manual_seed(5)
    shards: dict[int, dict[str, Any]] = {}
    for spec in _on_meta(raw, DType.FP32).checkpoint_specs():
        name = spec.name.replace("weight_scale", "weight_scale_inv")
        value = torch.randn(spec.shape, generator=generator)
        if spec.dtype is DType.FP8_E4M3:
            entry = fp8_data(value.to(torch.float8_e4m3fn))
        elif name.endswith("scale_inv"):
            entry = tensor_data(value.abs() * 0.03 + 1e-3)
        elif name.endswith("a_log"):
            entry = tensor_data(value * 0.3 - 0.8)
        else:
            entry = tensor_data(value * (0.05 if "norm" in name else 0.2))
        shards.setdefault(int(scales_first and "scale_inv" not in name), {})[name] = entry
    (directory / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    weight_map: dict[str, str] = {}
    for position, (_, entries) in enumerate(sorted(shards.items()), start=1):
        filename = f"model-{position:05d}-of-{len(shards):05d}.safetensors"
        write_safetensors(directory / filename, entries)
        weight_map |= dict.fromkeys(entries, filename)
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    return ModelSourceConfig(str(directory), offline=True)


def _logits(source: ModelSourceConfig, device: str, placement: WeightPlacement | None) -> Any:
    model = load_model(source, CONFIGS[device], placement=placement)
    return run_prompt(model, TOKENS, PIECES, device=device), model


@on_every_device
@pytest.mark.parametrize("scales_first", [False, True])
@pytest.mark.parametrize(
    "options",
    [{}, {"resident": 0.4}, {"resident": 0.3, "in_file": 0.5}, {"in_file": 1.0}],
    ids=["ram", "some-owned", "three-tiers", "file"],
)
def test_the_logits_do_not_depend_on_where_the_experts_are(
    tmp_path: Path, device: str, scales_first: bool, options: Any
) -> None:
    source = _write(tmp_path, scales_first=scales_first)
    _, meta = describe_model(source, CONFIGS[device])
    placement = place(meta, **options)
    assert bool(placement.file_bytes) == ("in_file" in options)
    owned = replace(placement, tiers=(WeightTier.DEVICE,) * len(placement.units))
    reference, _ = _logits(source, device, owned)
    actual, model = _logits(source, device, placement)
    pool = paged_experts(model)
    assert pool is not None
    assert pool.fp8
    assert pool.stats().misses > 0
    assert torch.equal(actual, reference)
    resident, _ = _logits(source, device, None)
    tolerance = TOLERANCE[device]
    torch.testing.assert_close(reference, resident, rtol=tolerance, atol=tolerance)


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
@pytest.mark.parametrize("fits", [False, True])
def test_the_device_holds_what_the_plan_says(tmp_path: Path, fits: bool) -> None:
    """Also when every expert fits: the resident model would hold them in BF16, twice as large."""
    source = _write(tmp_path)
    _, meta = describe_model(source, CONFIGS["cuda"])
    if fits:
        limits = PlacementLimits(device_bytes=1 << 30, host_bytes=1 << 30, routed_slots=3)
        placement = plan_placement(meta.weight_units(), limits)
        assert not placement.select(WeightAccess.ROUTED, WeightTier.HOST, WeightTier.FILE)
    else:
        placement = place(meta, resident=0.4, routed_slots=3)
    assert _held(source, placement) - placement.device_total_bytes < 512


def _held(source: ModelSourceConfig, placement: WeightPlacement) -> int:
    """Bytes that a model loaded on ``placement`` asks the device for, without its rotary table."""
    gc.collect()
    torch.cuda.synchronize()
    before = torch.cuda.memory_stats()["requested_bytes.all.current"]
    model = load_model(source, CONFIGS["cuda"], placement=placement)
    held = torch.cuda.memory_stats()["requested_bytes.all.current"] - before
    assert paged_experts(model) is not None
    return held - model.get_buffer("rotary.cache").nbytes


@pytest.mark.unit
def test_an_expert_unit_holds_its_weights_and_scales() -> None:
    model = _on_meta(_raw(), DType.BF16)
    routed = [unit for unit in model.weight_units() if unit.access is WeightAccess.ROUTED]
    assert len(routed) == 24
    assert [part.nbytes for part in routed[0].slices] == [256 * 128, 128 * 128, 2 * 4, 1 * 4]
    assert [part.start for part in routed[1].slices] == [256, 128, 2, 1]


@pytest.mark.unit
def test_another_block_size_is_refused() -> None:
    raw: dict[str, Any] = tiny_config("llama")
    raw["quantization_config"] = HF_FP8_BLOCK
    with pytest.raises(ConfigError, match="128x128 FP8"):
        placement_units(_on_meta(raw, DType.BF16))
