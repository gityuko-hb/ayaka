"""Local handoff of an immutable sequence of key and value buffers."""

from dataclasses import dataclass

from ayaka.cluster.leases import RequestLease, RequestLeases
from ayaka.utils.validation import require_int

__all__ = ["DecodeCache", "handoff_prefill"]


@dataclass(frozen=True, slots=True)
class DecodeCache:
    """Layer order matches the model. The recipient must check the lease before use."""

    lease: RequestLease
    layers: tuple[tuple[bytes, bytes], ...]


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
    if len(layers) != expected_layers:
        raise ValueError("incomplete prefill cache")
    if any(not key or not value for key, value in layers):
        raise ValueError("empty key or value")
    payload = tuple((bytes(key), bytes(value)) for key, value in layers)
    grant = leases.handoff(source, recipient, now_ms=now_ms)
    return DecodeCache(grant, payload)
