"""Stacked experts whose two projections lie in different shards, as the released files do."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.core.errors import ModelLoadError  # noqa: E402
from ayaka.model_loader import loader  # noqa: E402
from ayaka.model_loader.loader import load_model  # noqa: E402
from placement_support import (  # noqa: E402
    projection_shard,
    random_state,
    run_prompt,
    tiny_config,
    write_checkpoint,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

_GATE_UP = "layers.0.mlp.experts.gate_up_proj"
_DOWN = "layers.0.mlp.experts.down_proj"


def _load(directory: Path) -> Any:
    return load_model(ModelSourceConfig(str(directory), offline=True), DeviceConfig())


def _split_layout(stacked: dict[str, Any], inner: int) -> dict[str, Any]:
    """The same experts stored one projection at a time: gate rows first, then the up rows."""
    split: dict[str, Any] = {}
    for name, tensor in stacked.items():
        if name.endswith(".experts.gate_up_proj"):
            base = name.removesuffix("gate_up_proj")
            for expert, matrix in enumerate(tensor):
                split[f"{base}{expert}.gate_proj.weight"] = matrix[:inner]
                split[f"{base}{expert}.up_proj.weight"] = matrix[inner:]
        elif name.endswith(".experts.down_proj"):
            base = name.removesuffix("down_proj")
            for expert, matrix in enumerate(tensor):
                split[f"{base}{expert}.down_proj.weight"] = matrix
        else:
            split[name] = tensor
    return split


@pytest.mark.parametrize("stored", [torch.float32, torch.bfloat16])
def test_projections_in_different_shards_load_as_the_split_layout_does(
    tmp_path: Path, stored: Any
) -> None:
    raw = tiny_config("hybrid_moe")
    state = random_state(raw, stacked=True)
    assert projection_shard(_GATE_UP) != projection_shard(_DOWN)
    experts = state[_GATE_UP]
    assert len({matrix.sum().item() for matrix in experts}) == len(experts)

    stacked = _load(write_checkpoint(tmp_path / "stacked", raw, state, dtype=stored))
    split = _load(write_checkpoint(tmp_path / "split", raw, _split_layout(state, 12), dtype=stored))

    weights = dict(split.named_parameters())
    assert weights.keys() == dict(stacked.named_parameters()).keys()
    for name, parameter in stacked.named_parameters():
        assert torch.equal(parameter, weights[name]), name
    expected = state[_GATE_UP].to(stored).to(torch.float32).reshape(-1, 32)
    assert torch.equal(stacked.get_parameter(_GATE_UP), expected)

    tokens, pieces = [3, 9, 27, 14, 42, 5, 11, 60], [6, 1, 1]
    assert torch.equal(run_prompt(stacked, tokens, pieces), run_prompt(split, tokens, pieces))


def _without_down(state: dict[str, Any]) -> dict[str, Any]:
    return {name: tensor for name, tensor in state.items() if name != _DOWN}


def _transposed(state: dict[str, Any]) -> dict[str, Any]:
    return {**state, _GATE_UP: state[_GATE_UP].transpose(1, 2)}


def _claimed_twice(state: dict[str, Any]) -> dict[str, Any]:
    return {**state, f"model.language_model.{_DOWN}": state[_DOWN]}


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_without_down, "missing 1 parameters"),
        (_transposed, "wrong shape"),
        (_claimed_twice, "claimed by several tensors"),
    ],
)
def test_a_wrong_checkpoint_fails_before_anything_is_allocated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: Any, message: str
) -> None:
    raw = tiny_config("hybrid_moe")
    directory = write_checkpoint(tmp_path, raw, damage(random_state(raw, stacked=True)))
    monkeypatch.setattr(loader, "_materialize_model", _must_not_run)
    with pytest.raises(ModelLoadError, match=message):
        _load(directory)


def _must_not_run(*args: object, **kwargs: object) -> None:
    pytest.fail("the model was allocated before its checkpoint was checked")


@pytest.mark.parametrize("damage", ["dtype", "truncated"])
def test_a_wrong_dtype_or_a_short_shard_fails_before_anything_is_allocated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    raw = tiny_config("hybrid_moe")
    directory = write_checkpoint(tmp_path, raw, random_state(raw, stacked=True))
    shard = max(directory.glob("*.safetensors"))
    data = shard.read_bytes()
    if damage == "truncated":
        shard.write_bytes(data[:-64])
        message = "truncated download"
    else:
        # I32 is as wide as F32, so the byte ranges still agree with the shapes.
        shard.write_bytes(data.replace(b'"dtype": "F32"', b'"dtype": "I32"', 1))
        message = "in a dtype this build cannot load"
    monkeypatch.setattr(loader, "_materialize_model", _must_not_run)
    with pytest.raises(ModelLoadError, match=message):
        _load(directory)
