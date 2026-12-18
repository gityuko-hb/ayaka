"""Local handoff of an immutable sequence of key and value buffers."""

from dataclasses import dataclass

from ayaka.cluster.leases import RequestLease, RequestLeases
from ayaka.utils.validation import require_int

__all__ = ["DecodeCache", "LayerReceiver", "handoff_prefill"]


@dataclass(frozen=True, slots=True)
class DecodeCache:
    """Layer order matches the model. The recipient must check the lease before use."""

    lease: RequestLease
    layers: tuple[tuple[bytes, bytes], ...]


def _is_buffer(value: object) -> bool:
    return isinstance(value, (bytes, bytearray, memoryview))


def handoff_prefill(
    leases: RequestLeases,
    source: RequestLease,
    recipient: str,
    layers: tuple[tuple[bytes, bytes], ...],
    *,
    expected_layers: int,
    now_ms: int,
) -> DecodeCache:
    """Validate raw key and value payloads before transferring request ownership."""
    require_int(expected_layers, "expected_layers", minimum=1)
    if not leases.current(source, now_ms=now_ms):
        raise ValueError("stale request lease")
    if len(layers) != expected_layers:
        raise ValueError("incomplete prefill cache")
    if any(not _is_buffer(buf) for pair in layers for buf in pair):
        raise TypeError("cache buffers must be bytes-like")
    if any(not key or not value for key, value in layers):
        raise ValueError("empty key or value")
    payload = tuple((bytes(key), bytes(value)) for key, value in layers)
    grant = leases.handoff(source, recipient, now_ms=now_ms)
    return DecodeCache(grant, payload)


class LayerReceiver:
    """Stage an ordered local cache from out-of-order layer deliveries."""

    def __init__(
        self, leases: RequestLeases, source: RequestLease, *, expected_layers: int
    ) -> None:
        self._leases = leases
        self._source = source
        self._count = require_int(expected_layers, "expected_layers", minimum=1)
        self._layers: dict[int, tuple[bytes, bytes]] = {}

        self._closed = False

    def discard(self) -> None:
        """Drop all staged data permanently. Ownership stays with the coordinator."""
        self._layers.clear()
        self._closed = True

    def _check_live(self, now_ms: int) -> None:
        if self._closed or not self._leases.current(self._source, now_ms=now_ms):
            self.discard()
            raise ValueError("stale layer delivery")

    def receive(
        self, request_id: str, epoch: int, layer: int, key: bytes, value: bytes, *, now_ms: int
    ) -> None:
        """Reject stale or duplicate messages before retaining their payloads."""
        self._check_live(now_ms)
        if (
            request_id != self._source.request_id
            or require_int(epoch, "epoch", minimum=1) != self._source.epoch
        ):
            raise ValueError("stale layer delivery")
        if require_int(layer, "layer") >= self._count or layer in self._layers:
            raise ValueError("unexpected layer index")
        if not _is_buffer(key) or not _is_buffer(value):
            raise TypeError("cache buffers must be bytes-like")
        if not key or not value:
            raise ValueError("empty key or value")
        self._layers[layer] = (bytes(key), bytes(value))

    def finish(self, recipient: str, *, now_ms: int) -> DecodeCache:
        """Recheck the lease when the last layer is consumed."""
        self._check_live(now_ms)
        result = handoff_prefill(
            self._leases,
            self._source,
            recipient,
            tuple(self._layers[index] for index in sorted(self._layers)),
            expected_layers=self._count,
            now_ms=now_ms,
        )
        self.discard()
        return result
