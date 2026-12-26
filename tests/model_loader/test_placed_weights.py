"""Models of five architectures compute the same logits wherever their weights are.

Dense models are compared with the resident model, bit for bit. For routed experts the resident
kernels add the experts of a row in another order than the expert pool does, so the last digits
differ even when no expert is ever copied. The reference for them, bit for bit, is therefore the
same pool owning every expert; the resident model is compared with a tolerance.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

import ayaka  # noqa: E402
from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.core.errors import EngineError, ModelLoadError  # noqa: E402
from ayaka.engine.weight_placement import measured_ranking  # noqa: E402
from ayaka.layers.embedding.token import TokenEmbedding  # noqa: E402
from ayaka.layers.ffn.moe import paged_experts  # noqa: E402
from ayaka.layers.ffn.streamed import StreamedGatedMLP  # noqa: E402
from ayaka.memory import weight_store  # noqa: E402
from ayaka.memory.placement import WeightAccess, WeightTier  # noqa: E402
from ayaka.model_loader.loader import describe_model, load_model  # noqa: E402
from ayaka.models import registry  # noqa: E402
from placement_support import ARCHITECTURES, place, run_prompt, write_random_checkpoint  # noqa: E402

pytestmark = pytest.mark.unit

TOKENS = [3, 9, 27, 14, 42, 5, 11, 60, 33, 8, 21, 50]
#: One long chunk and single tokens, two chunks, and tokens only.
PIECES = ([9, 1, 1, 1], [6, 6], [1] * 12)


def _load(directory: Path, **options: Any) -> tuple[Any, Any]:
    """The model on a placement made with ``options``, and that placement."""
    source = ModelSourceConfig(str(directory), offline=True)
    _, meta = describe_model(source, DeviceConfig())
    placement = place(meta, **options)
    return load_model(source, DeviceConfig(), placement=placement), placement


def _resident(directory: Path) -> Any:
    return load_model(ModelSourceConfig(str(directory), offline=True), DeviceConfig())


def _reference(directory: Path) -> Any:
    """The model that never copies a weight, computing as the placed one does."""
    source = ModelSourceConfig(str(directory), offline=True)
    _, meta = describe_model(source, DeviceConfig())
    if not any(unit.access is WeightAccess.ROUTED for unit in meta.weight_units()):
        return _resident(directory)
    placement = place(meta)
    pool = replace(placement.staging, block_buffers=0, block_bytes=0)
    owned = replace(placement, tiers=(WeightTier.DEVICE,) * len(placement.units), staging=pool)
    return load_model(source, DeviceConfig(), placement=owned)


@pytest.mark.parametrize("name", ARCHITECTURES)
@pytest.mark.parametrize(
    "options",
    [
        {"resident": 0.0},
        {"resident": 0.0, "block_buffers": 1, "routed_slots": 1},
        {"resident": 0.5},
        {"resident": 0.4, "in_file": 0.5},
        {"resident": 0.0, "in_file": 1.0, "routed_slots": 3},
    ],
    ids=["ram", "ram-one-buffer", "half-resident", "three-tiers", "file"],
)
def test_the_logits_do_not_depend_on_where_the_weights_are(
    tmp_path: Path, name: str, options: Any
) -> None:
    directory = write_random_checkpoint(tmp_path, name)
    reference, resident = _reference(directory), _resident(directory)
    model, placement = _load(directory, **options)
    assert not placement.is_resident
    assert bool(placement.file_bytes) == ("in_file" in options)
    for pieces in PIECES:
        expected = run_prompt(reference, TOKENS, pieces)
        assert torch.isfinite(expected).all()
        assert torch.equal(run_prompt(model, TOKENS, pieces), expected), pieces
        torch.testing.assert_close(
            expected, run_prompt(resident, TOKENS, pieces), rtol=2e-5, atol=2e-5
        )


@pytest.mark.parametrize("stacked", [False, True])
def test_bf16_files_and_stacked_experts_are_converted_on_every_path(
    tmp_path: Path, stacked: bool
) -> None:
    """The model computes in FP32, so experts read from the file are converted as they are read."""
    directory = write_random_checkpoint(
        tmp_path, "hybrid_moe", stacked=stacked, dtype=torch.bfloat16
    )
    expected = run_prompt(_reference(directory), TOKENS, [9, 1, 1, 1])
    model, placement = _load(directory, resident=0.3, in_file=0.5)
    tiers = Counter(tier for _, tier in placement.select(WeightAccess.ROUTED))
    assert min(tiers[tier] for tier in WeightTier) > 0
    assert torch.equal(run_prompt(model, TOKENS, [9, 1, 1, 1]), expected)


def test_no_weight_is_held_twice(tmp_path: Path) -> None:
    directory = write_random_checkpoint(tmp_path, "hybrid_moe")
    model, placement = _load(directory, resident=0.4)
    pool = paged_experts(model)
    assert pool is not None
    owned = len(placement.select(WeightAccess.ROUTED, WeightTier.DEVICE))
    assert pool.capacity == owned + placement.staging.routed_slots
    held = sum(p.nbytes for p in model.parameters() if p.device.type != "meta")
    table = sum(p.nbytes for p in [model.embed_tokens.weight])
    pool_bytes = (pool.capacity + 1) * pool.slab_bytes + pool.slot_table.nbytes
    # On a CPU the device's share and the RAM's are both host memory, but still separate.
    assert held - table + pool_bytes == placement.device_total_bytes
    assert model.weight_store is not None
    slabs = {id(s.untyped_storage()): s.untyped_storage() for s in _host_slabs(model.weight_store)}
    assert sum(s.nbytes() for s in slabs.values()) + table == placement.host_bytes


def _host_slabs(store: Any) -> list[Any]:
    return [
        store._slabs[name] for name, (_, tier) in store._units.items() if tier is WeightTier.HOST
    ]


@pytest.mark.parametrize("layers", [3, 9])
def test_the_number_of_buffers_does_not_grow_with_the_layers(tmp_path: Path, layers: int) -> None:
    directory = write_random_checkpoint(tmp_path, "llama", num_hidden_layers=layers)
    model, placement = _load(directory)
    streamed = [m for m in model.modules() if isinstance(m, StreamedGatedMLP)]
    assert len(streamed) == layers
    size = placement.staging.block_bytes
    assert model.get_buffer("_weight_stage_cache").nbytes == 2 * size == 2 * 3 * 32 * 48 * 4
    expected = run_prompt(_resident(directory), TOKENS, [9, 3])
    assert torch.equal(run_prompt(model, TOKENS, [9, 3]), expected)


def test_few_rows_can_run_where_the_weights_are(tmp_path: Path) -> None:
    directory = write_random_checkpoint(tmp_path, "llama")
    expected = run_prompt(_resident(directory), TOKENS, [9, 1, 1, 1])
    model, _ = _load(directory, resident=0.0, in_file=0.4)
    layers = [m for m in model.modules() if isinstance(m, StreamedGatedMLP)]
    in_ram = [layer for layer in layers if layer.host_weights is not None]
    assert 0 < len(in_ram) < len(layers)
    for layer in layers:
        layer.host_rows = 1
    # On a CPU both sides are the same kernel, so even this path is exact here.
    assert torch.equal(run_prompt(model, TOKENS, [9, 1, 1, 1]), expected)
    assert [layer.host_steps for layer in in_ram] == [3] * len(in_ram)
    assert all(layer.host_steps == 0 for layer in layers if layer.host_weights is None)


def test_a_table_in_ram_is_read_by_row(tmp_path: Path) -> None:
    model, placement = _load(write_random_checkpoint(tmp_path, "qwen3_moe"))
    assert placement.select(WeightAccess.ROWS, WeightTier.HOST)
    assert isinstance(model.embed_tokens, TokenEmbedding)
    assert model.embed_tokens.host_resident


def test_files_are_not_read_once_everything_is_in_memory(tmp_path: Path) -> None:
    model, _ = _load(write_random_checkpoint(tmp_path, "hybrid_moe"), resident=0.3)
    run_prompt(model, TOKENS, [9, 3])
    stats = model.weight_store.stats
    assert stats.host_reads > 0
    assert (stats.file_reads, stats.file_bytes) == (0, 0)


def test_a_failed_read_is_named_and_can_be_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = write_random_checkpoint(tmp_path, "hybrid_moe")
    expected = run_prompt(_reference(directory), TOKENS, [9, 3])
    model, _ = _load(directory, resident=0.3, in_file=1.0)
    read = weight_store._ShardFile.read_into
    calls = 0

    def failing(self: Any, view: memoryview, offset: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 5:
            raise OSError("the disk went away")
        read(self, view, offset)

    monkeypatch.setattr(weight_store._ShardFile, "read_into", failing)
    with pytest.raises(EngineError, match=r"layers\.\d+\.mlp\.experts\.\d+ from .*safetensors"):
        run_prompt(model, TOKENS, [9, 3])
    pool = paged_experts(model)
    assert pool is not None
    owned = pool.stats().owned_slots
    assert len(pool._free_slots) + pool.stats().occupied_slots == pool.capacity
    assert owned > 0
    assert torch.equal(run_prompt(model, TOKENS, [9, 3]), expected)


def test_a_file_that_changed_after_the_load_is_refused(tmp_path: Path) -> None:
    directory = write_random_checkpoint(tmp_path, "llama")
    model, _ = _load(directory, in_file=1.0)
    for shard in directory.glob("*.safetensors"):
        os.utime(shard, ns=(1, 1))
    with pytest.raises(EngineError, match="changed after it was opened"):
        run_prompt(model, TOKENS, [12])


def test_the_uses_of_a_run_rank_the_experts_of_the_next(tmp_path: Path) -> None:
    directory = write_random_checkpoint(tmp_path, "hybrid_moe")
    model, _ = _load(directory)
    assert measured_ranking(model) == {}
    run_prompt(model, TOKENS, [1] * 12)
    ranking = measured_ranking(model)
    # Twelve steps of one row send it to two experts in each of four layers.
    assert sum(ranking.values()) == 12 * 4 * 2
    units = {unit.name for unit in model.weight_store.routed_units()}
    assert ranking.keys() <= units


def test_clearing_the_pool_keeps_the_experts_it_owns(tmp_path: Path) -> None:
    directory = write_random_checkpoint(tmp_path, "qwen3_moe")
    model, _ = _load(directory, resident=0.5)
    expected = run_prompt(model, TOKENS, [9, 3])
    pool = paged_experts(model)
    assert pool is not None
    pool.clear()
    assert pool.stats().occupied_slots == pool.stats().owned_slots > 0
    assert torch.equal(run_prompt(model, TOKENS, [9, 3]), expected)
    assert pool.stats().owned_hits > 0


def test_a_placement_of_another_model_is_refused(tmp_path: Path) -> None:
    _, small = describe_model(
        ModelSourceConfig(str(write_random_checkpoint(tmp_path / "a", "llama")), offline=True),
        DeviceConfig(),
    )
    other = write_random_checkpoint(tmp_path / "b", "llama", num_hidden_layers=5)
    with pytest.raises(ModelLoadError, match="planned for another model"):
        load_model(
            ModelSourceConfig(str(other), offline=True), DeviceConfig(), placement=place(small)
        )


def test_the_placement_code_names_no_architecture() -> None:
    """A new model declares its weights; the planner, the store and the loader stay as they are."""
    root = Path(ayaka.__file__).parent
    names = [re.sub(r"(ForCausalLM|ForConditionalGeneration)$", "", a) for a in registry._BUILTIN]
    assert len(names) > 5
    pattern = re.compile("|".join(sorted(set(names))), re.IGNORECASE)
    for module in (
        "memory/placement.py",
        "memory/weight_store.py",
        "memory/staging.py",
        "layers/ffn/streamed.py",
        "model_loader/placed.py",
        "models/_weight_units.py",
        "engine/weight_placement.py",
    ):
        found = pattern.findall((root / module).read_text(encoding="utf-8"))
        assert not found, f"{module} names {found}"
