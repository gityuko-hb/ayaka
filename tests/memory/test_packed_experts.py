"""The device cache of packed experts: what it returns, what it evicts, and how it shares slots."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.memory.packed_experts import (  # noqa: E402
    PackedExpertCache,
    packed_bytes,
    piece_offsets,
    split_slots,
)

pytestmark = pytest.mark.unit


def _pieces(value: int) -> tuple[Any, ...]:
    """Three tensors of different dtypes and sizes that are not multiples of 16 bytes."""
    return (
        torch.full((3, 5), value, dtype=torch.uint8),
        torch.full((3,), float(value), dtype=torch.float8_e4m3fn),
        torch.tensor(value / 7, dtype=torch.float32),
    )


SIZE = packed_bytes(_pieces(0))


def _cache(slots: int, order: tuple[int, ...] = (0, 1, 2)) -> PackedExpertCache:
    return PackedExpertCache({SIZE: slots}, "cpu", layer_order=order)


def _touch(cache: PackedExpertCache, layer: int, expert: int) -> None:
    value = 10 * layer + expert + 1
    for found, wanted in zip(
        cache.fetch((layer, expert), _pieces(value)), _pieces(value), strict=True
    ):
        assert found.dtype == wanted.dtype
        assert found.shape == wanted.shape
        assert torch.equal(found.float(), wanted.float())


def test_a_slot_holds_every_piece_aligned() -> None:
    assert SIZE == 16 + 16 + 16


def test_a_second_fetch_copies_nothing() -> None:
    cache = _cache(2)
    _touch(cache, 0, 0)
    _touch(cache, 0, 0)

    assert (cache.stats.hits, cache.stats.misses, cache.stats.evictions) == (1, 1, 0)
    assert cache.stats.uploaded_bytes == SIZE
    assert cache.stats.hit_rate == 0.5
    assert cache.nbytes == 2 * SIZE


def test_the_same_expert_id_of_two_layers_is_two_entries() -> None:
    cache = _cache(2)
    _touch(cache, 0, 3)
    _touch(cache, 1, 3)
    _touch(cache, 0, 3)

    assert cache.stats.misses == 2


def test_the_layer_that_runs_again_last_loses_its_expert() -> None:
    cache = _cache(2, order=(0, 1, 2))
    _touch(cache, 0, 0)
    _touch(cache, 1, 0)
    # While layer 2 runs, layer 0 is next and layer 1 after it: layer 1 goes, although older.
    _touch(cache, 2, 0)
    _touch(cache, 0, 0)

    assert (cache.stats.hits, cache.stats.evictions) == (1, 1)


def test_a_looped_layer_hits_on_its_next_pass() -> None:
    order = (0, 1, 2, 1, 2, 1, 2, 3)
    cache = _cache(3, order=order)
    for _ in range(3):
        for layer in order:
            _touch(cache, layer, 0)

    # Four layers share three slots, and still every repeated pass over 1 and 2 hits.
    assert cache.stats.hits >= 3 * 4


def test_the_least_recently_used_expert_of_a_layer_goes_first() -> None:
    cache = _cache(2, order=(0,))
    _touch(cache, 0, 0)
    _touch(cache, 0, 1)
    _touch(cache, 0, 0)
    _touch(cache, 0, 2)
    _touch(cache, 0, 0)

    assert (cache.stats.hits, cache.stats.misses) == (2, 3)


def _stage(cache: PackedExpertCache, layer: int, experts: list[int]) -> list[tuple[int, ...]]:
    """Run one layer over ``experts`` and check the bytes each batch would compute with."""
    batches = cache.stage(layer, experts, SIZE)
    slabs = {
        slab.data_ptr() + i * SIZE: slab[i] for slab in _slabs(cache) for i in range(len(slab))
    }
    for batch in batches:
        cache.fill(layer, batch, lambda expert: _pieces(10 * layer + expert + 1))
        assert len(set(batch.addresses.values())) == len(batch.addresses)
        for expert, address in batch.addresses.items():
            views = cache._views(slabs[address], _pieces(0))
            for found, wanted in zip(views, _pieces(10 * layer + expert + 1), strict=True):
                assert torch.equal(found.float(), wanted.float())
    assert sorted(e for batch in batches for e in batch.addresses) == sorted(experts)
    return [tuple(batch.addresses) for batch in batches]


def _slabs(cache: PackedExpertCache) -> list[Any]:
    return [*cache._storage.values(), *cache._owned_storage.values()]


def test_a_layer_gets_all_its_experts_in_one_batch_when_they_fit() -> None:
    cache = _cache(4)
    assert _stage(cache, 0, [5, 1, 3]) == [(5, 1, 3)]
    assert _stage(cache, 0, [1, 3, 7]) == [(1, 3, 7)]
    assert (cache.stats.hits, cache.stats.misses, cache.stats.evictions) == (2, 4, 0)
    assert cache.stats.uploaded_bytes == 4 * SIZE


@pytest.mark.parametrize("slots", [1, 2, 3])
def test_more_experts_than_slots_take_several_batches(slots: int) -> None:
    cache = _cache(slots)
    _stage(cache, 0, [4])
    batches = _stage(cache, 0, [0, 1, 2, 3, 4, 5, 6])

    assert batches[0][0] == 4  # what is on the device is computed before its slot is taken
    assert [len(batch) for batch in batches] == [slots] * (7 // slots) + [7 % slots] * (
        7 % slots > 0
    )
    assert (cache.stats.hits, cache.stats.misses) == (1, 7)
    # The slots hold the last experts now, and the cache knows which.
    assert _stage(cache, 0, [6]) == [(6,)]
    assert cache.stats.hits == 2


def test_staging_takes_the_slots_of_the_layer_that_runs_again_last() -> None:
    cache = _cache(4, order=(0, 1, 2))
    _stage(cache, 0, [0, 1])
    _stage(cache, 1, [0, 1])
    # Layer 0 runs next, layer 1 after it: layer 1 loses its slots, although layer 0 is older.
    assert _stage(cache, 2, [0, 1]) == [(0, 1)]
    _stage(cache, 0, [0, 1])
    assert (cache.stats.hits, cache.stats.misses, cache.stats.evictions) == (2, 6, 2)


def test_staging_keeps_the_experts_of_its_own_batch() -> None:
    cache = _cache(3, order=(0,))
    _stage(cache, 0, [0, 1, 2])
    # Expert 0 is the oldest, but this step needs it: expert 1 goes.
    assert _stage(cache, 0, [0, 3]) == [(0, 3)]
    assert _stage(cache, 0, [0, 2, 3]) == [(0, 2, 3)]
    assert cache.stats.evictions == 1


def test_a_failed_copy_leaves_no_expert_booked() -> None:
    cache = _cache(3)

    def broken(expert: int) -> tuple[Any, ...]:
        if expert == 1:
            raise OSError("gone")
        return _pieces(expert)

    (batch,) = cache.stage(0, [0, 1, 2], SIZE)
    with pytest.raises(OSError, match="gone"):
        cache.fill(0, batch, broken)
    assert _stage(cache, 0, [0, 1, 2]) == [(0, 1, 2)]
    assert cache.stats.hits == 0


def test_the_offsets_of_the_pieces_are_those_of_the_views() -> None:
    pieces = _pieces(3)
    offsets, size = piece_offsets([(tuple(p.shape), p.dtype) for p in pieces])
    slab = torch.zeros(SIZE, dtype=torch.uint8)
    views = PackedExpertCache._views(slab, pieces)
    assert size == SIZE
    assert [view.data_ptr() - slab.data_ptr() for view in views] == list(offsets)


def test_clear_forgets_everything() -> None:
    cache = _cache(1)
    _touch(cache, 0, 0)
    cache.clear()
    assert cache.stats.misses == 0
    _touch(cache, 0, 0)
    assert cache.stats.misses == 1


def test_what_it_was_not_made_for_is_refused() -> None:
    cache = _cache(1)
    with pytest.raises(ValueError, match="no slots of 16 bytes"):
        cache.fetch((0, 0), (torch.zeros(4),))
    with pytest.raises(ValueError, match="layer 9 is not one of the layers"):
        cache.fetch((9, 0), _pieces(1))
    with pytest.raises(ValueError, match="no slots of 32 bytes"):
        cache.stage(0, [1], 32)
    with pytest.raises(RuntimeError, match="without a store"):
        cache.fill(0, cache.stage(0, [1], SIZE)[0])
    with pytest.raises(ValueError, match="slot size"):
        PackedExpertCache({}, "cpu", layer_order=(0,))
    with pytest.raises(ValueError, match="order the layers run in"):
        PackedExpertCache({16: 1}, "cpu", layer_order=())


def test_slots_are_shared_by_the_number_of_layers() -> None:
    assert split_slots(24, {100: 20, 200: 4}) == {100: 20, 200: 4}
    assert split_slots(1, {100: 20, 200: 4}) == {100: 1, 200: 1}
    with pytest.raises(ValueError, match="slots"):
        split_slots(0, {100: 1})


def test_staged_rolls_back_on_failure_before_or_between_fills() -> None:
    """An exception after staging but outside fill() must not leave stale resident hits."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from ayaka.models._inkling_moe import InklingExperts
    from ayaka.ops.backends.cuda import kernels

    def pieces(expert: int) -> tuple[Any, ...]:
        return (torch.full((16,), 10 + expert, dtype=torch.uint8),)

    stub = SimpleNamespace(
        layer_id=0,
        _slot_bytes=16,
        _piece_offsets=[0],
        gate_up=SimpleNamespace(format="mxfp8"),
        down=None,
        gate_cap=1,
        up_cap=1,
        _pieces=pieces,
    )

    # 1. Failure AFTER fill(0) and BEFORE fill(1): expert 1 must not hit expert 0's bytes.
    cache = PackedExpertCache({16: 1}, "cpu", layer_order=[0])

    def fail_between(*_args: Any, fill: Any, **_kwargs: Any) -> Any:
        fill(0)
        raise RuntimeError("launch 0 failed")

    with (
        patch.object(kernels, "inkling_moe_slots", fail_between),
        pytest.raises(RuntimeError, match="launch 0 failed"),
    ):
        InklingExperts._from_slots(
            stub,  # type: ignore[arg-type]
            cache,
            torch.ones(1, 128),
            torch.tensor([[0, 1]]),
            torch.ones(1, 2),
            128,
        )
    loaded = cache.fetch((0, 1), pieces(1))
    assert int(loaded[0][0].item()) == 11
    assert cache.stats.hits == 0

    # 2. Failure BEFORE fill(0) (e.g. OOM allocating workspace): expert 0 must not hit garbage.
    cache2 = PackedExpertCache({16: 1}, "cpu", layer_order=[0])

    def fail_before(*_args: Any, fill: Any, **_kwargs: Any) -> Any:
        del fill
        raise RuntimeError("workspace OOM")

    with (
        patch.object(kernels, "inkling_moe_slots", fail_before),
        pytest.raises(RuntimeError, match="workspace OOM"),
    ):
        InklingExperts._from_slots(
            stub,  # type: ignore[arg-type]
            cache2,
            torch.ones(1, 128),
            torch.tensor([[0, 1]]),
            torch.ones(1, 2),
            128,
        )
    loaded0 = cache2.fetch((0, 0), pieces(0))
    assert int(loaded0[0][0].item()) == 10
    assert cache2.stats.hits == 0

    # 3. Happy multi-batch path keeps the final batch resident, and an early exit without
    # filling every batch rolls back staged resident entries while keeping owned slots intact.
    cache3 = PackedExpertCache({16: 1}, "cpu", layer_order=[0])
    owned_slab = torch.full((1, 16), 19, dtype=torch.uint8)
    cache3._owned[(0, 9)] = (16, 0)
    cache3._owned_storage[16] = owned_slab
    with cache3.staged(0, [0, 1], 16) as batches:
        assert len(batches) == 2
        for batch in batches:
            cache3.fill(0, batch, pieces)
    assert cache3.stats.hits == 0
    # Expert 1 (from the last filled batch) is now a resident hit.
    hit1 = cache3.fetch((0, 1), pieces(1))
    assert int(hit1[0][0].item()) == 11
    assert cache3.stats.hits == 1
    # Leaving staged() without filling rolls back staged entries but preserves owned slots.
    with cache3.staged(0, [2], 16):
        pass
    assert (0, 9) in cache3._owned
    with cache3.staged(0, [9], 16) as owned_batches:
        assert len(owned_batches) == 1
        assert owned_batches[0].addresses[9] == owned_slab.data_ptr()
    # Expert 2 was never filled, so fetch must miss and load 12.
    hits_before = cache3.stats.hits
    loaded2 = cache3.fetch((0, 2), pieces(2))
    assert int(loaded2[0][0].item()) == 12
    assert cache3.stats.hits == hits_before
