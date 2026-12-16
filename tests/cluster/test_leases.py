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
