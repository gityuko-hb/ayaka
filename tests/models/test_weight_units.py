"""What each model declares about its weights: every parameter once, by how a step reads it."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.model import ModelConfig  # noqa: E402
from ayaka.engine._plan_helpers import weights_bytes  # noqa: E402
from ayaka.memory.placement import WeightAccess  # noqa: E402
from ayaka.models.registry import resolve_model  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from placement_support import ARCHITECTURES, tiny_config  # noqa: E402

pytestmark = pytest.mark.unit


def _on_meta(name: str, **overrides: object) -> Any:
    config = ModelConfig.from_hf_config(tiny_config(name, **overrides))
    ops = load_backend(["torch"], device="cpu", dtype=DType.BF16)
    return resolve_model(config.architecture)(config, ops=ops, dtype=DType.BF16, device="meta")


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_the_units_cover_every_parameter_row_exactly_once(name: str) -> None:
    model = _on_meta(name)
    units = model.weight_units()
    assert sum(unit.nbytes for unit in units) == weights_bytes(model)
    assert len({unit.name for unit in units}) == len(units)
    rows: dict[str, list[tuple[int, int]]] = {}
    for unit in units:
        for part in unit.slices:
            rows.setdefault(part.parameter, []).append((part.start, part.rows))
    parameters = dict(model.named_parameters())
    assert rows.keys() == parameters.keys()
    for parameter, spans in rows.items():
        end = 0
        for start, count in sorted(spans):
            assert start == end, parameter
            end = start + count
        assert end == parameters[parameter].shape[0], parameter


@pytest.mark.parametrize(
    ("name", "blocks", "experts"),
    [
        ("llama", 3, 0),
        ("qwen3_moe", 0, 18),
        ("deepseek", 1, 12),
        ("hybrid", 4, 0),
        ("hybrid_moe", 0, 24),
    ],
)
def test_the_access_follows_from_the_kind_of_module(name: str, blocks: int, experts: int) -> None:
    units = _on_meta(name).weight_units()
    kinds = Counter(unit.access for unit in units)
    assert kinds[WeightAccess.BLOCK] == blocks
    assert kinds[WeightAccess.ROUTED] == experts
    assert kinds[WeightAccess.ROWS] == 1
    always = {unit.name for unit in units if unit.access is WeightAccess.ALWAYS}
    assert "lm_head.weight" in always
    assert any("norm" in unit for unit in always)
    shared = [unit for unit in always if "shared" in unit]
    assert bool(shared) == (name in ("deepseek", "hybrid_moe"))


def test_a_tied_table_is_read_by_every_token() -> None:
    model = _on_meta("llama", tie_word_embeddings=True)
    units = model.weight_units()
    assert not [unit for unit in units if unit.access is WeightAccess.ROWS]
    assert sum(unit.nbytes for unit in units) == weights_bytes(model)


def test_expert_units_name_the_layer_and_the_expert() -> None:
    routed = [
        unit for unit in _on_meta("deepseek").weight_units() if unit.access is WeightAccess.ROUTED
    ]
    # Layer 0 of this model is dense, so the first layer with experts is its second.
    assert (routed[0].name, routed[0].layer, routed[0].index) == (
        "layers.1.mlp.routed.experts.0",
        0,
        0,
    )
    gate_up, down = routed[7].slices
    assert (gate_up.start, gate_up.rows) == (48, 48)
    assert (down.start, down.rows) == (32, 32)
    assert gate_up.parameter.startswith("layers.2.")
