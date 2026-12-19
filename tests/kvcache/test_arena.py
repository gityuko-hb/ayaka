"""Failed batch operations leave both mapping and free capacity unchanged."""

import pytest

from ayaka.core.errors import CapacityError
from ayaka.kvcache.arena import BandKind, UnifiedArena

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("step_id", [None, 7])
@pytest.mark.parametrize("failure", ["duplicate", "stale", "wrong band"])
def test_invalid_release_preserves_every_mapping(failure: str, step_id: int | None) -> None:
    arena = UnifiedArena(4)
    first, second = arena.acquire(BandKind.KV, 2)
    [tile] = arena.acquire(BandKind.TILE, 1)
    invalid = {"duplicate": first, "stale": 999, "wrong band": tile}[failure]
    before = arena.stats()
    with pytest.raises(ValueError, match=r"duplicate|owned"):
        arena.free(BandKind.KV, [first, second, invalid], step_id=step_id)
    assert arena.stats() == before
    assert (arena.resolve(first), arena.resolve(second)) == (3, 2)
    arena.check_integrity()


def test_retiring_one_step_cannot_release_another_steps_pages() -> None:
    arena = UnifiedArena(5)
    state = arena.acquire(BandKind.GDN_STATE, 2)
    cache = arena.acquire(BandKind.KV, 2)
    [tile] = arena.acquire(BandKind.TILE, 1)
    assert [arena.resolve(page) for page in (*state, tile, *cache)] == [0, 1, 2, 4, 3]
    arena.free(BandKind.KV, cache, step_id=11)
    arena.free(BandKind.GDN_STATE, state, step_id=12)
    assert arena.resolve(state[0]) is None
    assert arena.stats().pending_free == 4
    assert arena.on_step_processed(12) == 2
    assert arena.on_step_processed(12) == 0
    before = arena.stats()
    with pytest.raises(CapacityError):
        arena.acquire(BandKind.KV, 3)
    assert arena.stats() == before
    reused = arena.acquire(BandKind.KV, 2)
    assert [arena.resolve(page) for page in reused] == [1, 0]
    assert not set(reused).intersection(state)
    assert arena.on_step_processed(11) == 2
    arena.check_integrity()


def test_late_release_is_atomic_even_after_callbacks_in_reverse_order() -> None:
    arena = UnifiedArena(2)
    pages = arena.acquire(BandKind.KV, 2)
    assert arena.on_step_processed(12) == 0
    assert arena.on_step_processed(10) == 0
    arena.free(BandKind.KV, pages[:1], step_id=11)
    before = arena.stats()
    with pytest.raises(ValueError, match="processed"):
        arena.free(BandKind.KV, pages[1:], step_id=12)
    assert arena.stats() == before
    assert arena.on_step_processed(11) == 1
    assert arena.on_step_processed(11) == 0
    arena.free(BandKind.KV, pages[1:])
    arena.check_integrity()


def test_deferred_free_uses_same_retirement_history_for_both_callers() -> None:
    arena = UnifiedArena(2)
    pages = arena.acquire(BandKind.KV, 2)
    arena.free(BandKind.KV, pages[:1], fwd_id=8)
    assert arena.on_step_processed(8) == 1
    with pytest.raises(ValueError, match="processed"):
        arena.free(BandKind.KV, pages[1:], step_id=8)
    assert arena.resolve(pages[1]) is not None
    arena.check_integrity()
