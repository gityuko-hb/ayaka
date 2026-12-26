"""The weight planner on the geometry of several models: sizes and access patterns, no names."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace
from typing import Final

import pytest

from ayaka.core.errors import CapacityError
from ayaka.memory.placement import (
    PlacementLimits,
    WeightAccess,
    WeightPlacement,
    WeightSlice,
    WeightTier,
    WeightUnit,
    plan_placement,
)

pytestmark = pytest.mark.unit

MIB: Final = 2**20
DEVICE, HOST, FILE = WeightTier


def _unit(access: WeightAccess, nbytes: int, layer: int = 0, index: int = 0) -> WeightUnit:
    name = f"{access.value}.{layer}.{index}"
    return WeightUnit(name, access, (WeightSlice(name, 0, 1, nbytes),), layer, index)


def _model(
    *,
    always: int,
    table: int = 0,
    blocks: tuple[int, int] = (0, 0),
    experts: tuple[int, int, int] = (0, 0, 0),
) -> list[WeightUnit]:
    """``blocks`` is ``(layers, bytes)`` and ``experts`` ``(layers, per layer, bytes)``."""
    units = [_unit(WeightAccess.ALWAYS, always)]
    if table:
        units.append(_unit(WeightAccess.ROWS, table))
    units += [_unit(WeightAccess.BLOCK, blocks[1], layer) for layer in range(blocks[0])]
    layers, count, nbytes = experts
    units += [
        _unit(WeightAccess.ROUTED, nbytes, layer, index)
        for layer in range(layers)
        for index in range(count)
    ]
    return units


def _swiglu(hidden: int, inner: int) -> int:
    return 3 * hidden * inner * 2


#: Geometry from the config.json of the checkpoints on the Hub (read 2026-12-26), in BF16. The
#: bytes that every token reads are what the rest of the checkpoint holds.
QWEN35_27B = _model(
    always=int(16_235.05 * MIB), table=2_425 * MIB, blocks=(64, _swiglu(5_120, 17_408))
)
QWEN35_35B = _model(
    always=int(3_699.87 * MIB), table=970 * MIB, experts=(40, 256, _swiglu(2_048, 512))
)
MUSE_GLIMMER_30B = _model(
    always=14_729 * MIB, table=202_048 * 6_656 * 2, blocks=(52, _swiglu(6_656, 19_968))
)
#: Qwen4-35B-A3B has the experts of Qwen3.5-35B and a lookup table larger than most hosts' RAM.
QWEN4_35B = _model(
    always=5_000 * MIB, table=38 * 1024 * MIB, experts=(40, 256, _swiglu(2_048, 512))
)
#: DeepSeek-V4.1-Flash, had it been stored in BF16: a terabyte of experts.
DEEPSEEK_V41 = _model(
    always=20_000 * MIB, table=1_263 * MIB, experts=(40, 384, _swiglu(5_120, 2_304))
)
MODELS = {
    "qwen3.5-27b": QWEN35_27B,
    "qwen3.5-35b": QWEN35_35B,
    "muse-glimmer-30b": MUSE_GLIMMER_30B,
    "qwen4-35b": QWEN4_35B,
    "deepseek-v4.1": DEEPSEEK_V41,
}
#: An L4 after a 4,096-token cache, its state and the runtime, and 47 GiB of host RAM for weights.
L4 = PlacementLimits(device_bytes=19_000 * MIB, host_bytes=47 * 1024 * MIB)


def _check(plan: WeightPlacement, limits: PlacementLimits) -> None:
    """What holds for every placement: one owner per unit, exact sums, both limits kept."""
    owned = Counter[WeightTier]()
    for unit, tier in zip(plan.units, plan.tiers, strict=True):
        owned[tier] += unit.nbytes
        if unit.access is WeightAccess.ALWAYS:
            assert tier is DEVICE
        if unit.access is WeightAccess.ROWS:
            assert tier is not FILE
    assert sum(owned.values()) == sum(unit.nbytes for unit in plan.units)
    assert plan.device_total_bytes <= limits.device_bytes
    assert plan.host_total_bytes <= limits.host_bytes
    assert plan.device_bytes >= owned[DEVICE]
    assert plan.host_bytes >= owned[HOST]
    assert plan.file_bytes == owned[FILE]
    assert limits.file_tier or owned[FILE] == 0


@pytest.mark.parametrize("name", ["qwen3.5-27b", "muse-glimmer-30b"])
def test_a_wide_dense_model_streams_whole_layers_through_buffers_of_its_own_size(name: str) -> None:
    units = MODELS[name]
    size = max(unit.nbytes for unit in units if unit.access is WeightAccess.BLOCK)
    plan = plan_placement(units, L4)
    _check(plan, L4)
    assert (plan.staging.block_buffers, plan.staging.block_bytes) == (2, size)
    assert plan.staging.routed_slots == 0
    staged = plan.select(WeightAccess.BLOCK, HOST)
    # One more resident layer would not have fitted.
    assert plan.device_total_bytes + size > L4.device_bytes
    assert plan.step_bytes(HOST, FILE, routed_per_layer=8) == len(staged) * size


def test_block_sizes_of_the_two_dense_models_are_the_published_ones() -> None:
    assert QWEN35_27B[-1].nbytes == 510 * MIB
    assert MUSE_GLIMMER_30B[-1].nbytes == int(760.5 * MIB)


def test_experts_have_one_owner_and_are_spread_over_the_layers() -> None:
    limits = PlacementLimits(device_bytes=19_000 * MIB, host_bytes=60 * 1024 * MIB)
    plan = plan_placement(QWEN35_35B, limits)
    _check(plan, limits)
    resident = plan.select(WeightAccess.ROUTED, DEVICE)
    hosted = plan.select(WeightAccess.ROUTED, HOST)
    assert len(resident) + len(hosted) == 40 * 256
    per_layer = Counter(unit.layer for unit, _ in resident)
    assert max(per_layer.values()) - min(per_layer.values()) <= 1
    # The slots for copies and the zero slot are on top of the experts the device owns.
    experts = len(resident) * 6 * MIB
    assert plan.staging.device_bytes == 16 * 6 * MIB
    always = QWEN35_35B[0].nbytes
    assert plan.device_bytes == always + experts + 6 * MIB + 40 * 256 * 4
    assert plan.step_bytes(HOST, routed_per_layer=8) == 40 * 8 * 6 * MIB


def test_a_ranking_decides_which_experts_the_device_owns() -> None:
    ranking = {f"routed.{layer}.200": 1.0 for layer in range(40)}
    limits = PlacementLimits(device_bytes=19_000 * MIB, host_bytes=60 * 1024 * MIB)
    plan = plan_placement(QWEN35_35B, limits, ranking=ranking)
    owned = {unit.name for unit, _ in plan.select(WeightAccess.ROUTED, DEVICE)}
    assert ranking.keys() <= owned


def test_the_file_keeps_only_what_the_ram_cannot() -> None:
    """47 GiB of RAM for weights and their staging; the least useful experts stay in the file."""
    limits = PlacementLimits(
        device_bytes=19_000 * MIB, host_bytes=(47 * 1024 - 4_096) * MIB, file_tier=True
    )
    plan = plan_placement(QWEN35_35B, limits)
    _check(plan, limits)
    assert plan.file_bytes > 0
    assert limits.host_bytes - plan.host_total_bytes < 6 * MIB
    assert plan.step_bytes(FILE, routed_per_layer=8) <= plan.step_bytes(
        HOST, FILE, routed_per_layer=8
    )
    with pytest.raises(CapacityError, match="host RAM"):
        plan_placement(QWEN35_35B, PlacementLimits(limits.device_bytes, limits.host_bytes))


def test_a_table_larger_than_the_ram_is_refused_not_paged() -> None:
    limits = PlacementLimits(device_bytes=19_000 * MIB, host_bytes=32 * 1024 * MIB, file_tier=True)
    with pytest.raises(CapacityError) as caught:
        plan_placement(QWEN4_35B, limits)
    assert caught.value.context["tier"] == "host"


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("file_tier", [False, True])
def test_a_shortfall_is_exact_to_the_byte(name: str, file_tier: bool) -> None:
    """Granting what the error asks for is enough, and one byte less is not."""
    device, host = 8_000 * MIB, 8_000 * MIB
    for _ in range(4):
        try:
            limits = PlacementLimits(device, host, file_tier=file_tier)
            _check(plan_placement(MODELS[name], limits), limits)
            break
        except CapacityError as exc:
            short, tier = exc.context["short"], exc.context["tier"]
            assert isinstance(short, int)
            assert short > 0
        device += short if tier == "device" else 0
        host += short if tier == "host" else 0
        less = PlacementLimits(
            device - (tier == "device"), host - (tier == "host"), file_tier=file_tier
        )
        with pytest.raises(CapacityError) as caught:
            plan_placement(MODELS[name], less)
        assert caught.value.context["short"] == 1
    else:
        pytest.fail("the planner kept asking for more")


def test_one_buffer_replaces_two_before_the_plan_fails() -> None:
    units = _model(always=100 * MIB, table=MIB, blocks=(4, 10 * MIB))
    host = 200 * MIB
    two = plan_placement(units, PlacementLimits(120 * MIB, host))
    one = plan_placement(units, PlacementLimits(119 * MIB, host))
    assert (two.staging.block_buffers, one.staging.block_buffers) == (2, 1)
    with pytest.raises(CapacityError, match="device memory"):
        plan_placement(units, PlacementLimits(110 * MIB - 1, host))


def test_a_model_that_fits_is_fully_resident_and_staged_through_nothing() -> None:
    units = _model(always=MIB, table=MIB, blocks=(2, MIB), experts=(2, 4, MIB))
    total = sum(unit.nbytes for unit in units)
    plan = plan_placement(units, PlacementLimits(total, 0))
    assert plan.is_resident
    assert (plan.device_total_bytes, plan.host_total_bytes, plan.file_bytes) == (total, 0, 0)


def test_the_table_leaves_the_device_first() -> None:
    units = _model(always=MIB, table=2 * MIB, blocks=(2, MIB))
    plan = plan_placement(units, PlacementLimits(3 * MIB, 2 * MIB))
    assert [tier for _, tier in plan.select(WeightAccess.ROWS)] == [HOST]
    assert len(plan.select(WeightAccess.BLOCK, DEVICE)) == 2
    assert plan.staging.device_bytes == 0


@pytest.mark.parametrize("seed", range(60))
def test_random_models_and_limits_keep_every_promise(seed: int) -> None:
    rng = random.Random(seed)  # noqa: S311 -- shapes for a test, nothing secret
    units = _model(
        always=rng.randrange(1, 5_000),
        table=rng.choice([0, rng.randrange(1, 3_000)]),
        blocks=(rng.randrange(0, 5), rng.randrange(1, 2_000)),
        experts=(rng.randrange(0, 4), rng.randrange(1, 9), rng.randrange(1, 400)),
    )
    for device in range(0, 30_000, 1_500):
        limits = PlacementLimits(
            device,
            rng.randrange(0, 40_000),
            file_tier=rng.random() < 0.5,
            routed_slots=rng.randrange(1, 5),
        )
        try:
            plan = plan_placement(units, limits)
        except CapacityError as exc:
            need, have = exc.context["need"], exc.context["have"]
            assert isinstance(need, int)
            assert isinstance(have, int)
            assert need > have
            continue
        _check(plan, limits)


def test_slices_are_laid_out_at_aligned_offsets() -> None:
    unit = WeightUnit(
        "e", WeightAccess.ROUTED, (WeightSlice("a", 0, 1, 20), WeightSlice("b", 0, 1, 16))
    )
    assert (unit.nbytes, unit.offsets, unit.slab_bytes) == (36, (0, 32), 48)


def test_experts_that_need_the_pool_get_it_even_when_everything_fits() -> None:
    limits = PlacementLimits(device_bytes=1024 * 1024 * MIB, host_bytes=64 * 1024 * MIB)
    assert plan_placement(QWEN35_35B, limits).is_resident
    packed = [replace(unit, pooled=unit.access is WeightAccess.ROUTED) for unit in QWEN35_35B]
    placement = plan_placement(packed, limits)
    assert not placement.is_resident
    assert placement.staging.routed_slots == limits.routed_slots
    assert not placement.select(WeightAccess.ROUTED, WeightTier.HOST, WeightTier.FILE)
