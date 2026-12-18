"""An old worker cannot reclaim ownership after expiry or release."""

import pytest

from ayaka.cluster.leases import RequestLeases

pytestmark = pytest.mark.unit


def test_exact_expiry_and_reacquisition_by_same_owner() -> None:
    leases = RequestLeases()
    first = leases.acquire("chat", "prefill", ttl_ms=3, now_ms=1)
    assert first is not None
    assert leases.acquire("chat", "decode", ttl_ms=4, now_ms=3) is None
    assert not leases.current(first, now_ms=4)
    second = leases.acquire("chat", "prefill", ttl_ms=10, now_ms=4)
    assert second is not None
    assert second.epoch > first.epoch
    assert not leases.release(first, now_ms=5)
    assert leases.release(second, now_ms=5)
    assert not leases.release(second, now_ms=5)


def test_expiry_is_reported_once_and_does_not_release_other_requests() -> None:
    leases = RequestLeases()
    first = leases.acquire("chat", "prefill", ttl_ms=3, now_ms=0)
    other = leases.acquire("image", "prefill", ttl_ms=9, now_ms=0)
    assert other is not None
    assert leases.expire(now_ms=3) == (first,)
    assert leases.expire(now_ms=3) == ()
    assert leases.current(other, now_ms=4)
    with pytest.raises(ValueError, match="now_ms"):
        leases.current(other, now_ms=2)


@pytest.mark.parametrize(
    ("key", "owner", "ttl"), [("", "prefill", 1), ("chat", "  ", 1), ("chat", "decode", 0)]
)
def test_invalid_grant(key: str, owner: str, ttl: int) -> None:
    with pytest.raises(ValueError, match=r"name|ttl_ms"):
        RequestLeases().acquire(key, owner, ttl_ms=ttl, now_ms=0)


@pytest.mark.parametrize("cleanup_first", [True, False])
def test_cleanup_at_reacquisition_cannot_release_replacement(*, cleanup_first: bool) -> None:
    leases = RequestLeases()
    old = leases.acquire("request", "a", ttl_ms=5, now_ms=0)
    assert old is not None
    if cleanup_first:
        assert leases.expire(now_ms=5) == (old,)
    new = leases.acquire("request", "b", ttl_ms=5, now_ms=5)
    assert new is not None
    assert leases.expire(now_ms=5) == (() if cleanup_first else (old,))
    assert leases.expire(now_ms=5) == ()
    assert not leases.release(old, now_ms=5)
    assert leases.current(new, now_ms=5)
    assert leases.expire(now_ms=10) == (new,)
