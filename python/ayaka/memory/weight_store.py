"""The weights that the device does not own, in host RAM or still in the checkpoint file.

A :class:`WeightStore` is filled once, while the checkpoint streams in, and is read only after
that. Each unit is laid out as the device reads it, one slice after the other in one piece of
memory, so handing it to a staging buffer is one copy. A unit that stays in the file is read from
there with a positioned read into that same buffer. Nothing is held twice: rows whose owner is the
device are written straight to the memory the device side gave for them (:meth:`WeightStore.claim`).

The store knows units and byte ranges, not what they are for. Dense layers and experts use it alike.
"""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from bisect import bisect_right
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import torch

from ayaka.core.errors import EngineError, ModelLoadError
from ayaka.memory.placement import WeightAccess, WeightTier
from ayaka.utils.shard_file import ShardFile

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from ayaka.memory.placement import WeightPlacement, WeightUnit

__all__ = ["FileRows", "WeightStore", "WeightStoreStats"]

_STAGED: Final = (WeightAccess.BLOCK, WeightAccess.ROUTED)


@dataclass(frozen=True, slots=True)
class FileRows:
    """Consecutive rows of a parameter as a checkpoint file stores them.

    Attributes:
        path: The file.
        offset: Where row ``start`` begins, from the start of the file.
        start: The parameter's row that the range begins with.
        rows: Rows in the range.
        row_bytes: Bytes of one stored row.
        dtype: The stored dtype. Reads convert it when the model computes in another one.
    """

    path: Path
    offset: int
    start: int
    rows: int
    row_bytes: int
    dtype: torch.dtype


@dataclass(slots=True)
class WeightStoreStats:
    """Units and bytes handed out since the store was filled, and the time the reads took."""

    host_reads: int = 0
    host_bytes: int = 0
    host_seconds: float = 0.0
    file_reads: int = 0
    file_bytes: int = 0
    file_seconds: float = 0.0


def _pageable_slab(rows: int, slab_bytes: int) -> torch.Tensor:
    return torch.empty((rows, slab_bytes), dtype=torch.uint8)


class WeightStore:
    """Every staged unit of a placement: written once by the loader, then copied to buffers.

    Args:
        placement: Which memory owns each unit.
        parameters: The model's parameters by name, for their shapes and dtypes. They may be on
            the meta device: the store never reads them.
        files: For each parameter with a unit in the file tier, the ranges that hold its rows.
        allocate: Makes the ``[units, bytes]`` slab of a layer in host RAM; ordinary RAM when
            ``None``.

    Raises:
        ModelLoadError: If a file cannot be opened, or a unit of the file tier has rows that no
            range covers.
    """

    def __init__(
        self,
        placement: WeightPlacement,
        parameters: Mapping[str, torch.Tensor],
        files: Mapping[str, Sequence[FileRows]] | None = None,
        *,
        allocate: Callable[[int, int], torch.Tensor] | None = None,
    ) -> None:
        self.stats = WeightStoreStats()
        self._widths: dict[str, tuple[torch.dtype, int]] = {}
        self._units: dict[str, tuple[WeightUnit, WeightTier]] = {}
        self._slabs: dict[str, torch.Tensor] = {}
        self._slab_np: dict[str, Any] = {}
        self._layer_slabs: dict[tuple[WeightAccess, int], torch.Tensor] = {}
        self._layers: dict[tuple[WeightAccess, int], list[WeightUnit]] = {}
        self._allocate = allocate or _pageable_slab
        self._allocating = threading.Lock()
        #: Whether every slab made so far is page-locked.
        self._pinned = allocate is not None
        #: Rows of each parameter, in order: first row, unit, slice position.
        self._rows: dict[str, list[tuple[int, str, int]]] = {}
        for unit, tier in zip(placement.units, placement.tiers, strict=True):
            staged = tier is not WeightTier.DEVICE or placement.staging.routed_slots > 0
            if unit.access not in _STAGED or not staged:
                continue
            if unit.access is WeightAccess.BLOCK and tier is WeightTier.DEVICE:
                continue
            self._units[unit.name] = (unit, tier)
            for position, part in enumerate(unit.slices):
                tensor = parameters[part.parameter]
                width = tensor.numel() // int(tensor.shape[0])
                self._widths[part.parameter] = (tensor.dtype, width)
                self._rows.setdefault(part.parameter, []).append((part.start, unit.name, position))
        for rows in self._rows.values():
            rows.sort()
        self._check: Callable[[str, tuple[torch.Tensor, ...]], None] | None = None
        self._unchecked: set[str] = set()
        self._shards: dict[Path, ShardFile] = {}
        self._ranges: dict[str, tuple[tuple[FileRows, int, int, int], ...]] = {}
        for unit, tier in self._units.values():
            if tier is WeightTier.HOST:
                self._layers.setdefault((unit.access, unit.layer), []).append(unit)
        try:
            self._open_files(files or {})
        except BaseException:
            self.close()
            raise

    def _memory(self, name: str) -> torch.Tensor:
        """The slab of a unit. That of a RAM-owned unit is made when it is first asked for.

        One piece of memory holds the units of a layer, so that huge pages can back it. Page-locking
        it takes a while, which a load spends waiting for the disk anyway.
        """
        slab = self._slabs.get(name)
        if slab is None:
            unit, _ = self._units[name]
            with self._allocating:
                if name not in self._slabs:
                    group = (unit.access, unit.layer)
                    units = self._layers[group]
                    memory = self._allocate(len(units), max(unit.slab_bytes for unit in units))
                    self._layer_slabs[group] = memory
                    self._pinned = self._pinned and memory.is_pinned()
                    layer_np = memory.numpy()
                    # Publish numpy views before ``_slabs`` so lock-free readers never see a key
                    # in ``_slabs`` before its matching entry in ``_slab_np`` exists.
                    self._slab_np.update((unit.name, layer_np[at]) for at, unit in enumerate(units))
                    self._slabs.update((unit.name, memory[at]) for at, unit in enumerate(units))
            slab = self._slabs[name]
        return slab

    def _open_files(self, files: Mapping[str, Sequence[FileRows]]) -> None:
        for name, (unit, tier) in self._units.items():
            if tier is not WeightTier.FILE:
                continue
            pieces: list[tuple[FileRows, int, int, int]] = []
            for position, part in enumerate(unit.slices):
                end, covered = part.start + part.rows, part.start
                for source in sorted(files.get(part.parameter, ()), key=lambda rows: rows.start):
                    first = max(covered, source.start)
                    last = min(end, source.start + source.rows)
                    if first != covered or last <= first:
                        continue
                    pieces.append((source, position, first, last - first))
                    covered = last
                    if source.path not in self._shards:
                        self._shards[source.path] = ShardFile(source.path)
                if covered != end:
                    raise ModelLoadError(
                        f"{name} was to stay in the checkpoint file, but no tensor there holds "
                        f"rows {covered} to {end} of {part.parameter}",
                        context={"unit": name, "parameter": part.parameter},
                    )
            self._ranges[name] = tuple(pieces)

    def routed_units(self) -> tuple[WeightUnit, ...]:
        """The experts, wherever they are."""
        return tuple(unit for unit, _ in self._units.values() if unit.access is WeightAccess.ROUTED)

    @property
    def parameters(self) -> frozenset[str]:
        """The parameters whose rows are written through the store, scales included."""
        return frozenset(self._rows)

    def holds(self, parameter: str) -> bool:
        """Whether the rows of ``parameter`` are written through the store."""
        return parameter in self._rows

    def claim(self, unit: str, memory: torch.Tensor) -> None:
        """Send the rows of a unit that the device owns to ``memory``, a ``uint8`` vector there."""
        owned, tier = self._units[unit]
        if tier is not WeightTier.DEVICE or memory.nbytes < owned.slab_bytes:
            raise ValueError(f"{unit} is owned by {tier.value} or does not fit the memory given")
        self._slabs[unit] = memory

    def _slice(self, unit: WeightUnit, memory: torch.Tensor, position: int) -> torch.Tensor:
        part = unit.slices[position]
        offset = unit.offsets[position]
        dtype, width = self._widths[part.parameter]
        return memory[offset : offset + part.nbytes].view(dtype).view(part.rows, width)

    def _slices(self, unit: WeightUnit, memory: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(self._slice(unit, memory, position) for position in range(len(unit.slices)))

    def views(self, unit: str, memory: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The slices of ``unit`` as matrices over ``memory``, which holds or will hold a copy."""
        return self._slices(self._units[unit][0], memory)

    def check_file_units(self, check: Callable[[str, tuple[torch.Tensor, ...]], None]) -> None:
        """Call ``check(unit, matrices)`` when a unit of the file tier is read for the first time.

        Such a unit is never in memory while the model loads, so the load cannot check it. What
        ``check`` raises leaves :meth:`read_into`, and the unit is checked again at the next read.
        It runs in the thread that reads.
        """
        self._check = check
        self._unchecked = {
            name for name, (_, tier) in self._units.items() if tier is WeightTier.FILE
        }

    def host_views(self, unit: str) -> tuple[torch.Tensor, ...] | None:
        """The matrices of a unit where the RAM owns them, or ``None`` for another owner."""
        owned, tier = self._units[unit]
        return self._slices(owned, self._memory(unit)) if tier is WeightTier.HOST else None

    def resident_views(self, unit: str) -> tuple[torch.Tensor, ...] | None:
        """The matrices of a unit in device or host RAM, or ``None`` if it stays in a file."""
        entry = self._units.get(unit)
        if entry is None:
            return None
        owned, tier = entry
        if tier is WeightTier.FILE:
            return None
        if tier is WeightTier.DEVICE:
            slab = self._slabs.get(unit)
            return None if slab is None else self._slices(owned, slab)
        return self._slices(owned, self._memory(unit))

    def host_slab(self, unit: str) -> torch.Tensor | None:
        """Contiguous ``uint8`` slab of a RAM-owned unit, or ``None`` for another owner."""
        _, tier = self._units[unit]
        return self._memory(unit) if tier is WeightTier.HOST else None

    def layer_slab(self, access: WeightAccess, layer: int) -> torch.Tensor | None:
        """``[units, bytes]`` of the RAM-owned units of one layer, in the order of the placement."""
        units = self._layers.get((access, layer))
        if not units:
            return None
        self._memory(units[0].name)
        return self._layer_slabs[access, layer]

    def wants_rows(self, parameter: str, start: int, rows: int) -> bool:
        """Whether :meth:`write_rows` would keep any of these rows; the others stay in the file."""
        owners = self._rows[parameter]
        at = max(0, bisect_right(owners, start, key=lambda owner: owner[0]) - 1)
        while at < len(owners) and owners[at][0] < start + rows:
            if self._units[owners[at][1]][1] is not WeightTier.FILE:
                return True
            at += 1
        return False

    def write_rows(self, parameter: str, start: int, tensor: torch.Tensor) -> None:
        """Copy rows ``start`` onwards of ``parameter`` to the memory of the units they belong to.

        Rows that stay in the file are skipped.
        """
        dtype, width = self._widths[parameter]
        rows = tensor.reshape(-1, width)
        row_bytes = width * dtype.itemsize
        same_cpu = rows.device.type == "cpu" and rows.dtype == dtype and rows.is_contiguous()
        owners = self._rows[parameter]
        end = start + int(rows.shape[0])
        at = max(0, bisect_right(owners, start, key=lambda owner: owner[0]) - 1)
        while at < len(owners) and owners[at][0] < end:
            first, name, position = owners[at]
            unit, tier = self._units[name]
            low, high = max(start, first), min(end, first + unit.slices[position].rows)
            if tier is not WeightTier.FILE and low < high:
                if tier is WeightTier.HOST and same_cpu:
                    slab = self._memory(name)
                    dst_off = unit.offsets[position] + (low - first) * row_bytes
                    src_off = (low - start) * row_bytes
                    ctypes.memmove(
                        slab.data_ptr() + dst_off,
                        rows.data_ptr() + src_off,
                        (high - low) * row_bytes,
                    )
                else:
                    target = self._slice(unit, self._memory(name), position)
                    target[low - first : high - first].copy_(rows[low - start : high - start])
            at += 1

    def write_raw_rows(
        self,
        parameter: str,
        start: int,
        source: torch.Tensor,
        byte_offset: int,
        nbytes: int,
        source_dtype: torch.dtype,
    ) -> None:
        """Copy rows directly from a contiguous CPU ``uint8`` byte buffer without creating views.

        Uses ``ctypes.memmove`` for matching host dtypes and a vectorized ``uint16 << 16`` shift
        for little-endian BF16 -> FP32 conversions (such as block FP8 expert scales), falling back
        to PyTorch ``copy_`` for device-owned units or other conversions.
        """
        store_dtype, width = self._widths[parameter]
        src_row_bytes = width * source_dtype.itemsize
        dst_row_bytes = width * store_dtype.itemsize
        row_count = nbytes // src_row_bytes
        end = start + row_count
        owners = self._rows[parameter]
        at = max(0, bisect_right(owners, start, key=lambda owner: owner[0]) - 1)
        src_ptr = source.data_ptr()
        src_np: Any = None
        while at < len(owners) and owners[at][0] < end:
            first, name, position = owners[at]
            unit, tier = self._units[name]
            low, high = max(start, first), min(end, first + unit.slices[position].rows)
            if tier is not WeightTier.FILE and low < high:
                dst_off = unit.offsets[position] + (low - first) * dst_row_bytes
                src_off = byte_offset + (low - start) * src_row_bytes
                if tier is WeightTier.HOST and source_dtype == store_dtype:
                    slab = self._memory(name)
                    ctypes.memmove(
                        slab.data_ptr() + dst_off,
                        src_ptr + src_off,
                        (high - low) * dst_row_bytes,
                    )
                elif (
                    tier is WeightTier.HOST
                    and source_dtype == torch.bfloat16
                    and store_dtype == torch.float32
                    and sys.byteorder == "little"
                ):
                    self._memory(name)
                    if src_np is None:
                        src_np = source.numpy()
                    n_elem = (high - low) * width
                    u16 = np.frombuffer(src_np[src_off : src_off + n_elem * 2], dtype="<u2")
                    dst_u32 = np.frombuffer(
                        self._slab_np[name][dst_off : dst_off + n_elem * 4], dtype="<u4"
                    )
                    np.left_shift(u16.astype(np.uint32), 16, out=dst_u32)
                else:
                    chunk = source[src_off : src_off + (high - low) * src_row_bytes]
                    if int(chunk.storage_offset()) % source_dtype.itemsize:
                        chunk = chunk.clone()
                    rows = chunk.view(source_dtype).view(high - low, width)
                    target = self._slice(unit, self._memory(name), position)
                    target[low - first : high - first].copy_(rows)
            at += 1

    def read_into(self, unit: str, memory: torch.Tensor) -> None:
        """Copy a unit to the start of ``memory``, a contiguous ``uint8`` vector.

        A copy from page-locked RAM to a GPU is only queued on the current stream. The unit does not
        change afterwards, so nothing has to wait for it.

        Raises:
            EngineError: If the checkpoint file cannot be read any more. ``memory`` then holds
                nothing useful, and the call can be repeated.
            ModelLoadError: If :meth:`check_file_units` was given a check that refuses the unit.
        """
        owned, tier = self._units[unit]
        started = time.perf_counter()
        if tier is not WeightTier.FILE:
            source = self._memory(unit)[: owned.slab_bytes]
            memory[: owned.slab_bytes].copy_(source, non_blocking=self._pinned)
            self.stats.host_reads += 1
            self.stats.host_bytes += owned.nbytes
            self.stats.host_seconds += time.perf_counter() - started
            return
        # A file is read into host RAM, and from there copied to a device in one piece.
        landing = memory if memory.device.type == "cpu" else torch.empty_like(memory, device="cpu")
        targets = self._slices(owned, landing)
        for source, position, first, count in self._ranges[unit]:
            low = first - owned.slices[position].start
            self._read_rows(unit, source, first, targets[position][low : low + count])
        if landing is not memory:
            memory[: owned.slab_bytes].copy_(landing[: owned.slab_bytes])
        self.stats.file_reads += 1
        self.stats.file_bytes += owned.nbytes
        self.stats.file_seconds += time.perf_counter() - started
        if self._check is not None and unit in self._unchecked:
            self._check(unit, targets)
            self._unchecked.discard(unit)

    def _read_rows(self, unit: str, source: FileRows, first: int, target: torch.Tensor) -> None:
        offset = source.offset + (first - source.start) * source.row_bytes
        same = source.dtype == target.dtype
        stored = target if same else torch.empty(target.shape, dtype=source.dtype)
        flat = stored.reshape(-1).view(torch.uint8)
        try:
            self._shards[source.path].read_into(memoryview(flat.numpy()), offset)
        except (OSError, ValueError) as exc:
            raise EngineError(
                f"cannot read {unit} from {source.path}: {exc}",
                context={"unit": unit, "path": str(source.path), "offset": offset},
            ) from exc
        if not same:
            target.copy_(stored)

    def close(self) -> None:
        """Close the checkpoint files. Safe to call twice; units in RAM stay readable."""
        for shard in self._shards.values():
            shard.close()

    def __del__(self) -> None:
        if hasattr(self, "_shards"):
            self.close()
