"""Read the entries of an ``AYPK01`` pack in parts, so that several threads share a large one.

With one thread per entry, the threads that are done wait for whoever got the largest one. Here the
work is cut into runs of whole rows first. An entry has one checksum in the file; each part gets
its own while it is read, and the last thread to finish a part of an entry puts them together.
"""

from __future__ import annotations

import os
import threading
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from ayaka.core.errors import ModelLoadError
from ayaka.model_loader.stream import for_each_with_buffer, read_bytes
from ayaka.utils.crc32 import crc32_combine
from ayaka.utils.host_info import host_headroom_bytes
from ayaka.weights.stripes import STRIPE_BYTES

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import torch

    from ayaka.model_loader.aypk_targets import PackCopy
    from ayaka.utils.shard_file import ShardFile
    from ayaka.weights.aypk import AypkTensorEntry

__all__ = ["EntryPart", "copy_in_parts", "reader_count", "split_entries"]

#: Most threads that read at a time, as many as read whole entries.
_MAX_READERS: Final = 8
#: Most of the free host RAM that the buffers of all readers take together.
_BUFFER_SHARE: Final = 0.5
#: Extra bytes per slot reserved by ``for_each_with_buffer`` for direct I/O alignment.
_DIRECT_HEADROOM: Final = 2 * 4096


@dataclass(frozen=True, slots=True)
class EntryPart:
    """Whole rows of one entry that are read together.

    Attributes:
        index: The entry, counted in the sequence that was split.
        first: The first row.
        start: Where the rows begin, from the first byte of the entry.
        nbytes: Their length.
    """

    index: int
    first: int
    start: int
    nbytes: int


def split_entries(entries: Sequence[AypkTensorEntry], *, limit: int) -> list[EntryPart]:
    """Cut every entry into runs of rows of at most ``limit`` bytes, or of one row if that is more.

    The parts are in the order of the entries, and those of an entry in the order of its rows.
    """
    parts: list[EntryPart] = []
    for index, entry in enumerate(entries):
        rows = entry.shape[0] if entry.shape else 1
        if not entry.nbytes:
            continue
        row_bytes = entry.nbytes // rows
        step = max(1, limit // row_bytes)
        for first in range(0, rows, step):
            count = min(step, rows - first)
            parts.append(EntryPart(index, first, first * row_bytes, count * row_bytes))
    return parts


def reader_count(buffer_bytes: int, *, headroom: int | None) -> int:
    """How many threads may have a buffer of ``buffer_bytes`` each, given the free host RAM.

    Raises:
        ModelLoadError: If not even one buffer fits.
    """
    readers = min(_MAX_READERS, os.cpu_count() or 1)
    if headroom is None:
        return readers
    if buffer_bytes > headroom:
        raise ModelLoadError(
            f"reading the pack needs a buffer of {buffer_bytes} bytes, but the host has "
            f"{headroom} bytes of RAM left",
            context={"buffer_bytes": buffer_bytes, "headroom_bytes": headroom},
        )
    return max(1, min(readers, (headroom // 2) // max(1, buffer_bytes)))


class _Entry:
    """Collects the parts of one entry that were read, whatever their order."""

    def __init__(self, copy: PackCopy) -> None:
        self.copy = copy
        self._lock = threading.Lock()
        self._left = copy.entry.nbytes
        self._parts: list[tuple[int, int, int]] = []

    def add(self, part: EntryPart, checksum: int) -> bool:
        """Note a part whose rows were written; whether all expected bytes have arrived."""
        with self._lock:
            self._parts.append((part.start, part.nbytes, checksum))
            self._left -= part.nbytes
            return self._left <= 0

    def checksum(self) -> int:
        """The CRC32 of the entry, from those of its parts.

        Raises:
            ModelLoadError: If the parts leave a gap, overlap, or are incomplete.
        """
        with self._lock:
            parts = sorted(self._parts)
            left = self._left
        end = total = 0
        for start, nbytes, checksum in parts:
            if start != end:
                break
            total = crc32_combine(total, checksum, nbytes)
            end += nbytes
        if end != self.copy.entry.nbytes or left != 0:
            raise ModelLoadError(
                f"the parts read of {self.copy.entry.name} do not cover it exactly once",
                context={"parameter": self.copy.entry.name},
            )
        return total


def copy_in_parts(
    file: ShardFile, copies: Sequence[PackCopy], *, verify: bool, direct: bool, path: Path
) -> int:
    """Read the entries of ``copies`` and hand their rows over; the number of threads that read.

    Args:
        file: The pack.
        copies: What is to be read, in the order of the file.
        verify: Whether to compare the checksum of every entry with the one in the file.
        direct: Whether ``file`` is read past the page cache, which needs aligned buffers.
        path: Names the pack in an error.

    Raises:
        ModelLoadError: If the file cannot be read, a checksum does not match, or there is no RAM
            for a buffer. Some rows may have been written then.
    """
    parts = split_entries([copy.entry for copy in copies], limit=STRIPE_BYTES)
    largest = max((part.nbytes for part in parts), default=0)
    slot_bytes = largest + (_DIRECT_HEADROOM if direct and largest > 0 else 0)
    readers = reader_count(slot_bytes, headroom=host_headroom_bytes())
    entries = [_Entry(copy) for copy in copies]

    def _check_entry(owner: _Entry) -> None:
        entry = owner.copy.entry
        found = owner.checksum()
        if verify and found != entry.crc32:
            raise ModelLoadError(
                f"{path}: the bytes of {entry.name} do not match their checksum",
                context={"path": str(path), "parameter": entry.name},
            )

    def read(part: EntryPart, buffer: torch.Tensor) -> None:
        owner = entries[part.index]
        entry = owner.copy.entry
        memory = read_bytes(file, entry.offset + part.start, part.nbytes, buffer)
        checksum = zlib.crc32(memoryview(memory.numpy())) if verify else 0
        owner.copy.write(part.first, memory)
        if owner.add(part, checksum):
            _check_entry(owner)

    workers = for_each_with_buffer(
        parts,
        read,
        buffer_bytes=largest,
        page_locked=any(copy.on_device for copy in copies),
        max_workers=readers,
        direct=direct,
    )
    # Re-verify every entry once all readers have joined so missing parts cannot pass silently
    # and ``finish()`` never runs before a duplicate/overlapping part is rejected.
    for owner in entries:
        if owner.copy.entry.nbytes == 0:
            continue
        _check_entry(owner)
        owner.copy.finish()
    return workers
