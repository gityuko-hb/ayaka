"""Only the selected request and epoch may fill a pending cache."""

import pytest

from ayaka.cluster.handoff import LayerReceiver
from ayaka.cluster.leases import RequestLeases

pytestmark = pytest.mark.unit


def test_wrong_epoch_cannot_overwrite_a_retried_request() -> None:
    leases = RequestLeases()
    old = leases.acquire("chat", "prefill", ttl_ms=4, now_ms=0)
    current = leases.acquire("chat", "prefill", ttl_ms=5, now_ms=4)
    assert old is not None
    assert current is not None
    receiver = LayerReceiver(leases, current, expected_layers=2)
    for request, epoch in (("chat", old.epoch), ("other", current.epoch)):
        with pytest.raises(ValueError, match="stale"):
            receiver.receive(request, epoch, 0, b"late", b"value", now_ms=5)
    receiver.receive("chat", current.epoch, 1, b"second", b"value", now_ms=5)
    for layer in (1, 2):
        with pytest.raises(ValueError, match="index"):
            receiver.receive("chat", current.epoch, layer, b"duplicate", b"value", now_ms=5)
    with pytest.raises(ValueError, match="incomplete"):
        receiver.finish("decode", now_ms=5)
    receiver.receive("chat", current.epoch, 0, b"first", b"value", now_ms=6)
    assert receiver.finish("decode", now_ms=6).layers == (
        (b"first", b"value"),
        (b"second", b"value"),
    )
    with pytest.raises(ValueError, match="stale"):
        receiver.receive("chat", current.epoch, 0, b"late", b"value", now_ms=7)


def test_expiry_between_receive_and_finish() -> None:
    leases = RequestLeases()
    source = leases.acquire("chat", "prefill", ttl_ms=3, now_ms=0)
    assert source is not None
    receiver = LayerReceiver(leases, source, expected_layers=1)
    receiver.receive("chat", source.epoch, 0, b"key", b"value", now_ms=2)
    with pytest.raises(ValueError, match="stale"):
        receiver.finish("decode", now_ms=3)
