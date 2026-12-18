"""The physical readback ring may wrap while an old ticket still exists."""

import pytest

pytest.importorskip("torch")

import torch

from ayaka.core.errors import EngineError
from ayaka.execution.pipeline import Readback
from tiny_model import build_tiny_stack


@pytest.mark.unit
def test_reused_slot_rejects_stale_ticket_and_wrong_count() -> None:
    builder = build_tiny_stack(max_tokens_per_step=8).runner.builder
    ring = Readback(2, torch.device("cpu"))
    first = ring.capture(builder, 1)
    second = ring.capture(builder, 1)
    with pytest.raises(EngineError, match="unread"):
        ring.capture(builder, 1)
    with pytest.raises(EngineError, match="oldest"):
        ring.read(second, 1)
    assert len(ring.read(first, 1)) == 1
    third = ring.capture(builder, 1)
    assert len(ring.read(second, 1)) == 1
    with pytest.raises(EngineError, match="oldest"):
        ring.read(first, 1)
    with pytest.raises(EngineError, match="count"):
        ring.read(third, 2)
    assert len(ring.read(third, 1)) == 1


@pytest.mark.unit
def test_reset_invalidates_outstanding_copies() -> None:
    builder = build_tiny_stack(max_tokens_per_step=8).runner.builder
    ring = Readback(2, torch.device("cpu"))
    for invalid in (-1, 3):
        with pytest.raises(EngineError, match="capacity"):
            ring.capture(builder, invalid)
    stale = ring.capture(builder, 0)
    ring.capture(builder, 0)
    ring.reset()
    current = ring.capture(builder, 0)
    with pytest.raises(EngineError, match="oldest"):
        ring.read(stale, 0)
    assert ring.read(current, 0) == []


@pytest.mark.parametrize(
    "device",
    [pytest.param("cpu", marks=pytest.mark.unit), pytest.param("cuda", marks=pytest.mark.gpu)],
)
def test_full_reset_keeps_both_old_tickets_stale(device: str) -> None:
    builder = build_tiny_stack(max_tokens_per_step=8, device=device).runner.builder
    ring = Readback(2, torch.device(device))
    stale = [ring.capture(builder, 1) for _ in range(2)]
    ring.reset()
    fresh = []
    for token in (17, 29):
        builder._sampled.device[0] = token
        fresh.append(ring.capture(builder, 1))
    for ticket, current, token in zip(stale, fresh, (17, 29), strict=True):
        with pytest.raises(EngineError, match="oldest"):
            ring.read(ticket, 1)
        assert ring.read(current, 1) == [token]
