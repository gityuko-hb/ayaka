"""Bounded buffers that weights pass through on their way to the device.

:class:`StagingRing` is the page-locked side: a few slots that are filled on the host and copied
from by the device. :class:`BlockStager` adds the device side for units that every step reads as a
whole. It keeps the next one on its way while the current one is in use, so that the copy and the
product overlap. The number of buffers does not depend on the number of layers.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

import torch

from ayaka.core.errors import EngineError
from ayaka.utils.torch_memory import empty_host_tensor
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayaka.memory.weight_store import WeightStore

__all__ = ["BlockStager", "StagingRing"]

logger = logging.getLogger(__name__)


class StagingRing:
    """Page-locked slots, each reused only after the copy that last read it has finished.

    Where the host refuses to lock the memory, the slots are ordinary RAM. Copies are then slower
    and still correct: the driver takes a copy of its own before it returns.
    """

    def __init__(self, slots: int, slot_bytes: int) -> None:
        self.slots = require_int(slots, "slots", minimum=1)
        self.slot_bytes = require_int(slot_bytes, "slot_bytes", minimum=1)
        self._memory, self.pinned = empty_host_tensor(
            (slots, slot_bytes), torch.uint8, pinned=True, allow_pageable=True
        )
        self._events: list[Any] = [None] * slots
        self._next = 0

    @property
    def nbytes(self) -> int:
        """Bytes of the slots."""
        return self._memory.nbytes

    def acquire(self) -> tuple[int, torch.Tensor]:
        """The next slot and its memory, once the device no longer reads it."""
        index = self._next
        self._next = (index + 1) % self.slots
        if self._events[index] is not None:
            self._events[index].synchronize()
            self._events[index] = None
        return index, self._memory[index]

    def submitted(self, index: int, stream: Any) -> None:
        """Keep the slot until the copies queued on ``stream`` so far are done."""
        event = cast("Any", torch.cuda.Event())
        event.record(stream)
        self._events[index] = event


class BlockStager:
    """Copies of whole layers in one or two device buffers that all layers share.

    :meth:`fetch` returns the matrices of a unit, ready to be read by work queued on the current
    stream; :meth:`release` says that this work is queued, and with a second buffer starts the
    copy of the unit that comes next. After the last unit that is the first one again: the next
    step begins there. A buffer keeps its unit until another one needs the buffer.

    Args:
        store: Where the units are read from.
        units: Their names, in the order a step uses them.
        buffers: Device buffers.
        buffer_bytes: Bytes of each; at least the largest unit.
        device: The device that reads the buffers.
    """

    def __init__(
        self,
        store: WeightStore,
        units: Sequence[str],
        *,
        buffers: int,
        buffer_bytes: int,
        device: torch.device | str,
    ) -> None:
        self._store = store
        self._units = tuple(units)
        self._device = torch.device(device)
        count = require_int(buffers, "buffers", minimum=1)
        self.memory = torch.empty((count, buffer_bytes), dtype=torch.uint8, device=self._device)
        self._held: list[int | None] = [None] * count
        self._turn = 0
        self._cuda = self._device.type == "cuda"
        self._ring = StagingRing(count, buffer_bytes) if self._cuda else None
        self._stream: Any = torch.cuda.Stream(device=self._device) if self._cuda else None
        self._ready: list[Any] = [None] * count
        self._in_use: list[Any] = [None] * count
        self._lent: int | None = None
        self.copies = 0

    def fetch(self, position: int) -> tuple[torch.Tensor, ...]:
        """The matrices of unit ``position`` on the device, valid until the next :meth:`fetch`."""
        if position not in self._held:
            self._load(position, self._turn)
        buffer = self._held.index(position)
        # The buffer after this one is the next to be filled.
        self._turn = (buffer + 1) % len(self._held)
        self._lent = buffer
        if self._ready[buffer] is not None:
            torch.cuda.current_stream(self._device).wait_event(self._ready[buffer])
        return self._store.views(self._units[position], self.memory[buffer])

    def release(self, position: int) -> None:
        """Say that the work reading unit ``position`` is queued, and fetch ahead."""
        self._mark_in_use(self._held.index(position))
        following = (position + 1) % len(self._units)
        if len(self._held) > 1 and following not in self._held:
            try:
                self._load(following, self._turn)
            except EngineError as exc:
                # This step may not need it, and the step that does reads it again.
                logger.warning("fetching ahead failed: %s", exc)

    def _mark_in_use(self, buffer: int) -> None:
        """Remember the work queued so far, which may read ``buffer``."""
        if self._cuda:
            event = cast("Any", torch.cuda.Event())
            event.record(torch.cuda.current_stream(self._device))
            self._in_use[buffer] = event
        self._lent = None

    def _load(self, position: int, buffer: int) -> None:
        # Until the copy is queued the buffer holds nothing: a failed read must not leave a unit
        # behind that looks loaded.
        self._held[buffer] = None
        if self._lent == buffer:  # the step that borrowed it failed before release()
            self._mark_in_use(buffer)
        name = self._units[position]
        if self._ring is None:
            self._store.read_into(name, self.memory[buffer])
        else:
            index, staged = self._ring.acquire()
            self._store.read_into(name, staged)
            if self._in_use[buffer] is not None:
                self._stream.wait_event(self._in_use[buffer])
            with torch.cuda.stream(self._stream):
                self.memory[buffer].copy_(staged, non_blocking=True)
            self._ring.submitted(index, self._stream)
            ready = cast("Any", torch.cuda.Event())
            ready.record(self._stream)
            self._ready[buffer] = ready
        self._held[buffer] = position
        self.copies += 1
