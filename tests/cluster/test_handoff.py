"""A complete cache changes ownership exactly once."""

import pytest

from ayaka.cluster.handoff import handoff_prefill
from ayaka.cluster.leases import RequestLeases

pytestmark = pytest.mark.unit
_LAYERS = ((b"first key", b"first value"), (b"second key", b"second value"))


def test_local_handoff_fences_the_prefill_owner() -> None:
    leases = RequestLeases()
    source = leases.acquire("chat", "prefill", ttl_ms=10, now_ms=0)
    assert source is not None
    result = handoff_prefill(leases, source, "decode", _LAYERS, expected_layers=2, now_ms=2)
    assert result.layers == _LAYERS
    assert result.lease.owner == "decode"
    assert result.lease.epoch > source.epoch
    assert not leases.release(source, now_ms=3)
    with pytest.raises(ValueError, match="stale"):
        handoff_prefill(leases, source, "decode", _LAYERS, expected_layers=2, now_ms=3)
    assert leases.current(result.lease, now_ms=9)
    assert not leases.current(result.lease, now_ms=10)


def test_failed_transfer_preserves_the_original_owner() -> None:
    leases = RequestLeases()
    source = leases.acquire("chat", "prefill", ttl_ms=10, now_ms=0)
    assert source is not None
    with pytest.raises(ValueError, match="incomplete"):
        handoff_prefill(leases, source, "decode", _LAYERS[:1], expected_layers=2, now_ms=2)
    with pytest.raises(ValueError, match="empty"):
        handoff_prefill(leases, source, "decode", ((b"", b"value"),), expected_layers=1, now_ms=2)
    with pytest.raises(ValueError, match="different"):
        handoff_prefill(leases, source, "prefill", _LAYERS, expected_layers=2, now_ms=2)
    assert leases.current(source, now_ms=3)
    with pytest.raises(ValueError, match="stale"):
        handoff_prefill(leases, source, "decode", _LAYERS, expected_layers=2, now_ms=10)


def test_bad_buffer_cannot_create_implicit_zero_bytes_or_transfer_ownership() -> None:
    from typing import Any

    leases = RequestLeases()
    grant = leases.acquire("r", "a", ttl_ms=5, now_ms=0)
    assert grant is not None
    bad: Any = ((7, b"value"),)
    with pytest.raises(TypeError, match="bytes-like"):
        handoff_prefill(leases, grant, "b", bad, expected_layers=1, now_ms=2)
    assert leases.current(grant, now_ms=3)
    with pytest.raises(ValueError, match="stale"):
        handoff_prefill(leases, grant, "b", bad, expected_layers=1, now_ms=5)
