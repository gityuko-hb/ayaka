"""Placed weights on a GPU: copies on their own stream, checked against a model that copies none."""

from __future__ import annotations

import gc
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.layers.ffn.moe import paged_experts  # noqa: E402
from ayaka.memory.placement import WeightTier  # noqa: E402
from ayaka.model_loader.loader import describe_model, load_model  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from placement_support import place, run_prompt, write_random_checkpoint  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.gpu,
    # Triton builds its AST nodes in a way that Python 3.13 deprecates.
    pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning"),
]

DEVICE = DeviceConfig(device="cuda", dtype=DType.BF16, backends=("torch",), cuda_graph=False)
TOKENS = [(7 * at + 3) % 64 for at in range(80)]
PIECES = [64, 10, 1, 1, 1, 1, 1, 1]
#: Wide enough that a product still runs when the copy behind it is queued.
DENSE: dict[str, Any] = {
    "hidden_size": 1024,
    "intermediate_size": 8192,
    "num_hidden_layers": 6,
    "head_dim": 128,
}
EXPERTS: dict[str, Any] = {
    "hidden_size": 1024,
    "moe_intermediate_size": 768,
    "num_experts": 24,
    "num_experts_per_tok": 4,
}


def _load(directory: Path, *, owned: bool = False, **options: Any) -> tuple[Any, Any]:
    source = ModelSourceConfig(str(directory), offline=True)
    _, meta = describe_model(source, DEVICE)
    placement = place(meta, **options)
    if owned:
        placement = replace(placement, tiers=(WeightTier.DEVICE,) * len(placement.units))
    return load_model(source, DEVICE, placement=placement), placement


def _expected(directory: Path, reference: Any) -> tuple[Path, Any]:
    logits = run_prompt(reference, TOKENS, PIECES, device="cuda")
    assert torch.isfinite(logits).all()
    return directory, logits


@pytest.fixture(scope="module")
def dense(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Any]:
    """A dense checkpoint and the logits of the resident model."""
    directory = tmp_path_factory.mktemp("dense")
    write_random_checkpoint(directory, "llama", dtype=torch.bfloat16, **DENSE)
    return _expected(directory, load_model(ModelSourceConfig(str(directory), offline=True), DEVICE))


@pytest.fixture(scope="module", params=["hybrid_moe", "qwen3_moe"])
def routed(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Any:
    """A checkpoint with experts and the logits of the pool that owns them all."""
    directory = tmp_path_factory.mktemp("routed")
    write_random_checkpoint(directory, request.param, dtype=torch.bfloat16, **EXPERTS)
    reference, _ = _load(directory, owned=True)
    found = _expected(directory, reference)
    assert reference.weight_store.stats.host_reads == 0
    return found


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"block_buffers": 1},
        {"resident": 0.3},
        {"in_file": 1.0},
        {"resident": 0.2, "in_file": 0.5},
    ],
    ids=["two-buffers", "one-buffer", "some-resident", "file", "three-tiers"],
)
def test_streamed_layers_equal_resident_ones(dense: tuple[Path, Any], options: Any) -> None:
    directory, expected = dense
    model, placement = _load(directory, **options)
    assert not placement.is_resident
    for _ in range(3):
        assert torch.equal(run_prompt(model, TOKENS, PIECES, device="cuda"), expected)


@pytest.mark.parametrize(
    "options",
    [
        {"routed_slots": 16},
        {"routed_slots": 5},
        {"resident": 0.4, "routed_slots": 8},
        {"resident": 0.2, "in_file": 0.6, "routed_slots": 8},
    ],
    ids=["ram", "few-slots", "some-owned", "three-tiers"],
)
def test_copied_experts_equal_owned_ones(routed: tuple[Path, Any], options: Any) -> None:
    directory, expected = routed
    model, placement = _load(directory, **options)
    for _ in range(3):
        assert torch.equal(run_prompt(model, TOKENS, PIECES, device="cuda"), expected)
    pool = paged_experts(model)
    assert pool is not None
    stats, reads = pool.stats(), model.weight_store.stats
    assert stats.misses == reads.host_reads + reads.file_reads > 0
    assert bool(reads.file_reads) == bool(placement.file_bytes)


def _requested() -> int:
    """Bytes of the live tensors on the device.

    ``memory_allocated`` counts whole blocks, and a cached one may be up to 1 MiB larger than the
    tensor it is reused for, depending on the tests before.
    """
    return torch.cuda.memory_stats()["requested_bytes.all.current"]


def test_the_device_holds_what_the_plan_says(routed: tuple[Path, Any]) -> None:
    directory, _ = routed
    gc.collect()  # what earlier tests left must not be freed between the two readings
    torch.cuda.synchronize()
    before = _requested()
    model, placement = _load(directory, resident=0.4, routed_slots=8)
    held = _requested() - before
    rotary = sum(b.nbytes for n, b in model.named_buffers() if "rotary" in n or "cache" in n)
    pool = paged_experts(model)
    assert pool is not None
    rotary -= pool.gate_up.nbytes + pool.down.nbytes + pool.slot_table.nbytes
    assert 0 <= held - placement.device_total_bytes - rotary < 512
