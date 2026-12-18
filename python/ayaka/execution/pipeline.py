"""Reading a step's tokens back without waiting for the device when the step is launched.

With asynchronous scheduling the engine launches a decode step, plans and launches the next one,
and only then reads the first step's tokens. :class:`Readback` makes that possible: each launched
step queues a copy of its sampled tokens into one of two pinned host buffers and records a CUDA
event after it, so reading them later waits for that step alone. Two buffers are enough because at
most two steps are in flight, and they are read in launch order.

It also guards the host buffers the inputs are staged from. A step's inputs are copied to the
device asynchronously from fixed pinned buffers; the next step may write those buffers only once
the copies have run, so :meth:`Readback.staged` records an event after a step's input copies and
:meth:`Readback.wait_staged` waits for it before the next step is staged. The copies run right
after the step before on the device, so the wait is short and never covers the step's compute.

On the CPU every copy happens when it is queued, and the events are not needed.

This module imports torch. Import it through ``ayaka.execution``, which loads it on first use.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ayaka.core.errors import EngineError

if TYPE_CHECKING:
    from ayaka.core.outputs import TokenLogprob
    from ayaka.core.types import TokenId
    from ayaka.execution.inputs import InputBuilder
    from ayaka.scheduler.step import StepInput, StepOutput

__all__ = ["LaunchedStep", "Readback"]


@dataclass(frozen=True, slots=True, eq=False)
class LaunchedStep:
    """A decode step queued on the device, whose tokens are not read yet.

    Attributes:
        step: The step.
        slot: Unique readback ticket for this launch; ``-1`` when the launch failed.
        count: Its sampled rows: one per request.
        logprobs: Per sampled row, its logprobs, when the step asked for them (they are made on
            the host when the step is launched).
        failed: The step's answer when launching it failed: the device refused it or ran out of
            memory. Nothing is read for it.
    """

    step: StepInput
    slot: int
    count: int
    logprobs: tuple[TokenLogprob | None, ...] = ()
    failed: StepOutput | None = None


class Readback:
    """Two pinned host buffers for the sampled tokens of the steps in flight, and their events.

    Args:
        rows: Most sampled rows of one step.
        device: The device the model runs on.
    """

    def __init__(self, rows: int, device: torch.device) -> None:
        cuda = device.type == "cuda"
        self._slots = tuple(torch.zeros(rows, dtype=torch.int64, pin_memory=cuda) for _ in range(2))
        self._done = tuple(torch.cuda.Event() for _ in range(2)) if cuda else ()
        self._staged_event = torch.cuda.Event() if cuda else None
        self._staged = False
        self._next = 0
        self._unread: list[tuple[int, int]] = []

    def wait_staged(self) -> None:
        """Wait until the input copies of the last launched step have run on the device."""
        if self._staged_event is not None and self._staged:
            self._staged_event.synchronize()
        self._staged = False

    def staged(self) -> None:
        """Mark the end of a step's input copies, before its compute is queued."""
        if self._staged_event is not None:
            self._staged_event.record()
            self._staged = True

    def check_capacity(self) -> None:
        """Reject a launch before it can change model or sampling state."""
        if len(self._unread) == len(self._slots):
            raise EngineError("two launched steps are unread; read one before launching another")

    def capture(self, builder: InputBuilder, count: int) -> int:
        """Queue the copy of a step's ``count`` sampled tokens; returns a unique ticket.

        Raises:
            EngineError: If two steps are already waiting to be read.
        """
        self.check_capacity()
        if not 0 <= count <= self._slots[0].numel():
            raise EngineError("sample count exceeds readback capacity")
        ticket = self._next
        slot = ticket % len(self._slots)
        builder.copy_sampled(count, self._slots[slot])
        if self._done:
            self._done[slot].record()
        self._unread.append((ticket, count))
        self._next += 1
        return ticket

    def read(self, slot: int, count: int) -> list[TokenId]:
        """Wait for a step's tokens and return them.

        Raises:
            EngineError: If ``slot`` is not the oldest unread step.
        """
        if not self._unread or self._unread[0] != (slot, count):
            raise EngineError(
                f"readback ticket {slot} or count {count} does not match the oldest launch"
            )
        slot %= len(self._slots)
        if self._done:
            self._done[slot].synchronize()
        tokens: list[int] = self._slots[slot][:count].numpy().tolist()
        self._unread.pop(0)
        return tokens

    def reset(self) -> None:
        """Forget every unread step (after a failure that drops them)."""
        self.wait_staged()
        if self._done:
            for ticket, _ in self._unread:
                self._done[ticket % len(self._slots)].synchronize()
        self._unread.clear()
