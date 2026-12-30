"""The device cache of packed experts: what it returns, what it evicts, and how it shares slots."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.memory.packed_experts import (  # noqa: E402
    PackedExpertCache,
    packed_bytes,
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
    with pytest.raises(ValueError, match="slot size"):
        PackedExpertCache({}, "cpu", layer_order=(0,))
    with pytest.raises(ValueError, match="order the layers run in"):
        PackedExpertCache({16: 1}, "cpu", layer_order=())


def test_slots_are_shared_by_the_number_of_layers() -> None:
    assert split_slots(24, {100: 20, 200: 4}) == {100: 20, 200: 4}
    assert split_slots(1, {100: 20, 200: 4}) == {100: 1, 200: 1}
    with pytest.raises(ValueError, match="slots"):
        split_slots(0, {100: 1})
