"""Wave P2: 2 MiB HugePage Zero-Bounce Pinned Ring Slab (NVMe Direct I/O + GPU UVA).

Allocates ONE page/hugepage-aligned host slab registered with CUDA (``cudaHostRegisterMapped``)
so the exact same physical memory serves as:
- The Direct I/O buffer for ``UnifiedIoLink`` (Win11 Registered ``IoRing`` / Linux ``io_uring``)
- The Zero-Copy GPU UVA staging buffer for Zero-HBM ``sealkv_cold_smem_attention`` & ``LUT-3``
- Shared First-Fit host slab with monotonic 64-bit ``allocation_id`` anti-ABA protection and
  progressive 64 MiB segment pinning (respecting Windows WDDM / ``RLIMIT_MEMLOCK`` fallback).

Importing this module never loads torch.
"""

from __future__ import annotations

import contextlib
import ctypes
import threading
from bisect import bisect_left
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from ayaka.utils.math_utils import div_ceil
from ayaka.utils.native_lib import load_native_kernels
from ayaka.utils.torch_utils import require_torch
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

__all__ = [
    "DEFAULT_PIN_SEGMENT_BYTES",
    "FreeSpanSet",
    "PinnedAllocation",
    "ZeroBouncePinnedRing",
]

_PAGE_ALIGN: Final[int] = 4096
#: Default progressive CUDA host-pinning granularity (64 MiB).
DEFAULT_PIN_SEGMENT_BYTES: Final[int] = 64 * 1024 * 1024
#: ``cudaHostRegisterPortable | cudaHostRegisterMapped``
_CUDA_HOST_REGISTER_FLAGS: Final[int] = 0x01 | 0x02


class FreeSpanSet:
    """First-Fit free-span allocator with 4-way coalescing, biased toward offset 0.

    Keeping allocations packed near offset 0 leaves the high-offset tail free so
    progressive segment pinning only page-locks the working prefix of the slab.
    """

    def __init__(self, capacity: int, *, alignment: int = _PAGE_ALIGN) -> None:
        self._capacity = require_int(capacity, "capacity", minimum=1)
        self._alignment = require_int(alignment, "alignment", minimum=1)
        self._starts: list[int] = [0]
        self._lengths: list[int] = [self._capacity]
        self._free_bytes: int = self._capacity

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def alignment(self) -> int:
        return self._alignment

    @property
    def free_bytes(self) -> int:
        return self._free_bytes

    @property
    def allocated_bytes(self) -> int:
        return self._capacity - self._free_bytes

    @property
    def span_count(self) -> int:
        return len(self._starts)

    @property
    def largest_free_span(self) -> int:
        return max(self._lengths, default=0)

    @property
    def high_water_offset(self) -> int:
        """Exclusive end offset of the highest live allocation, or ``0`` if empty."""
        if self._free_bytes == self._capacity:
            return 0
        if self._starts and self._starts[-1] + self._lengths[-1] == self._capacity:
            return self._starts[-1]
        return self._capacity

    def spans(self) -> tuple[tuple[int, int], ...]:
        """Snapshot of ``(offset, length)`` free spans in ascending offset order."""
        return tuple(zip(self._starts, self._lengths, strict=True))

    def allocate(self, nbytes: int, *, segment: int | None = None) -> int | None:
        """Carve the lowest free span of at least ``nbytes`` (aligned up).

        Args:
            nbytes: Bytes wanted.
            segment: When given, the span lies inside one of the segments of this many bytes that
                the slab divides into, and a request larger than one is never served.
        """
        req = require_int(nbytes, "nbytes", minimum=1)
        aligned = div_ceil(req, self._alignment) * self._alignment
        if aligned > self._free_bytes or (segment is not None and aligned > segment):
            return None
        for idx, span_len in enumerate(self._lengths):
            start = self._starts[idx]
            offset = start
            if segment is not None and offset % segment + aligned > segment:
                offset = div_ceil(offset, segment) * segment
            left, right = offset - start, start + span_len - (offset + aligned)
            if right < 0:
                continue
            pieces = [(at, n) for at, n in ((start, left), (offset + aligned, right)) if n]
            self._starts[idx : idx + 1] = [at for at, _ in pieces]
            self._lengths[idx : idx + 1] = [n for _, n in pieces]
            self._free_bytes -= aligned
            return offset
        return None

    def free(self, offset: int, length: int) -> None:
        """Return ``[offset, offset + length)`` to the free set with 4-way coalescing.

        Raises:
            ValueError: If the span is out of bounds or overlaps an already-free span.
        """
        off = require_int(offset, "offset", minimum=0)
        span_len = require_int(length, "length", minimum=1)
        end = off + span_len
        if end > self._capacity:
            raise ValueError(f"free span [{off}, {end}) exceeds capacity {self._capacity}")
        idx = bisect_left(self._starts, off)
        merge_left = False
        if idx > 0:
            prev_start = self._starts[idx - 1]
            prev_end = prev_start + self._lengths[idx - 1]
            if prev_end > off:
                raise ValueError(
                    f"free span [{off}, {end}) overlaps free region [{prev_start}, {prev_end})"
                )
            merge_left = prev_end == off
        merge_right = False
        if idx < len(self._starts):
            next_start = self._starts[idx]
            next_end = next_start + self._lengths[idx]
            if end > next_start:
                raise ValueError(
                    f"free span [{off}, {end}) overlaps free region [{next_start}, {next_end})"
                )
            merge_right = end == next_start
        if merge_left and merge_right:
            self._lengths[idx - 1] += span_len + self._lengths[idx]
            del self._starts[idx]
            del self._lengths[idx]
        elif merge_left:
            self._lengths[idx - 1] += span_len
        elif merge_right:
            self._starts[idx] = off
            self._lengths[idx] += span_len
        else:
            self._starts.insert(idx, off)
            self._lengths.insert(idx, span_len)
        self._free_bytes += span_len


@dataclass(frozen=True, slots=True)
class PinnedAllocation:
    """Span carved from :class:`ZeroBouncePinnedRing` with a monotonic anti-ABA id."""

    allocation_id: int
    offset: int
    nbytes: int
    host_ptr: int
    device_ptr: int
    pinned: bool
    view: Tensor


def _bind_pinned_slab() -> ctypes.CDLL | None:
    lib = load_native_kernels()
    if lib is None or not hasattr(lib, "ayaka_pinned_slab_alloc"):
        return None
    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    u64 = ctypes.c_uint64
    lib.ayaka_pinned_slab_alloc.argtypes = [
        u64,
        i32,
        ctypes.POINTER(vp),
        ctypes.POINTER(vp),
        ctypes.POINTER(u64),
        ctypes.POINTER(i32),
    ]
    lib.ayaka_pinned_slab_alloc.restype = i32
    lib.ayaka_pinned_slab_free.argtypes = [vp]
    lib.ayaka_pinned_slab_free.restype = i32
    return lib


#: Slabs that were given up while something could still copy from or to them. They stay allocated
#: and page-locked until the process ends: unlocking them would take memory from under the copy.
_ABANDONED: Final[list[object]] = []


class ZeroBouncePinnedRing:
    """4 KiB-aligned pinned HugePage slab with First-Fit anti-ABA spans and progressive pinning.

    A ring hands out its memory in one of two ways, never both: :meth:`allocate_slice` goes round
    the slab and does not know what is still in use, :meth:`allocate_span` keeps what it gave out
    until :meth:`release_span`.

    With ``progressive_pin`` the slab is page-locked one segment after the other, each on its own.
    CUDA refuses a copy whose host side reaches from one of them into the next, so a span lies
    inside one segment and cannot be larger than ``pin_segment_bytes``.
    """

    def __init__(
        self,
        total_bytes: int | None = None,
        *,
        num_slots: int | None = None,
        slot_bytes: int | None = None,
        register_cuda: bool = True,
        progressive_pin: bool = False,
        pin_segment_bytes: int = DEFAULT_PIN_SEGMENT_BYTES,
        allow_pageable_fallback: bool = True,
        max_pinned_bytes: int | None = None,
        wait_stream_idle: Callable[[], None] | None = None,
        pin_segment_fn: Callable[[int, int], bool] | None = None,
        unpin_segment_fn: Callable[[int], None] | None = None,
    ) -> None:
        torch = require_torch(capability="pinned_ring")
        if total_bytes is None:
            if num_slots is None or slot_bytes is None:
                raise ValueError("Provide either total_bytes or both num_slots and slot_bytes")
            require_int(num_slots, "num_slots", minimum=1)
            require_int(slot_bytes, "slot_bytes", minimum=_PAGE_ALIGN)
            aligned_slot = div_ceil(slot_bytes, _PAGE_ALIGN) * _PAGE_ALIGN
            total_bytes = num_slots * aligned_slot
            self._slot_bytes = aligned_slot
            self._num_slots = num_slots
        else:
            require_int(total_bytes, "total_bytes", minimum=_PAGE_ALIGN)
            self._slot_bytes = (
                div_ceil(slot_bytes, _PAGE_ALIGN) * _PAGE_ALIGN
                if slot_bytes is not None
                else _PAGE_ALIGN
            )
            self._num_slots = max(1, total_bytes // self._slot_bytes)
        require_int(pin_segment_bytes, "pin_segment_bytes", minimum=_PAGE_ALIGN)
        if max_pinned_bytes is not None:
            require_int(max_pinned_bytes, "max_pinned_bytes", minimum=0)

        self.total_bytes = div_ceil(total_bytes, _PAGE_ALIGN) * _PAGE_ALIGN
        self._register_cuda = bool(register_cuda)
        self._progressive_pin = bool(progressive_pin)
        self._pin_segment_bytes = div_ceil(pin_segment_bytes, _PAGE_ALIGN) * _PAGE_ALIGN
        self._allow_pageable_fallback = bool(allow_pageable_fallback)
        self._max_pinned_bytes = max_pinned_bytes
        self._wait_stream_idle = wait_stream_idle
        self._pin_segment_fn = pin_segment_fn
        self._unpin_segment_fn = unpin_segment_fn
        self._cudart: Any = None
        self._hands_out: str | None = None

        self._lock = threading.Lock()
        self._closed = False
        self._free_spans = FreeSpanSet(self.total_bytes, alignment=_PAGE_ALIGN)
        self._next_alloc_id: int = 1
        self._live_allocs: dict[int, tuple[int, int]] = {}
        self._registered_segments: list[int] = []
        self._pinned_limit: int = 0
        self._pageable_fallback: bool = False
        self._pin_sync_count: int = 0

        self._lib = None if self._progressive_pin else _bind_pinned_slab()
        self._handle: ctypes.c_void_p | None = None
        self._host_ptr: int = 0
        self._dev_ptr: int = 0
        self._used_hugepages: bool = False
        self._fallback_buf: Tensor | None = None
        self._cursor: int = 0

        if self._lib is not None:
            handle = ctypes.c_void_p()
            hptr = ctypes.c_void_p()
            dptr = ctypes.c_uint64(0)
            hp_flag = ctypes.c_int32(0)
            rc = int(
                self._lib.ayaka_pinned_slab_alloc(
                    ctypes.c_uint64(self.total_bytes),
                    1 if register_cuda else 0,
                    ctypes.byref(handle),
                    ctypes.byref(hptr),
                    ctypes.byref(dptr),
                    ctypes.byref(hp_flag),
                )
            )
            if rc == 0 and handle.value and hptr.value:
                self._handle = handle
                self._host_ptr = int(hptr.value)
                self._dev_ptr = int(dptr.value)
                self._used_hugepages = bool(hp_flag.value)
                self._pinned_limit = self.total_bytes if register_cuda else 0
                arr_type = ctypes.c_uint8 * self.total_bytes
                self._tensor_view: Tensor = torch.frombuffer(
                    arr_type.from_address(self._host_ptr), dtype=torch.uint8
                )
                return

        # Fallback (or progressive-pin mode): 4 KiB-aligned PyTorch host tensor.
        eager_pin = bool(register_cuda and not self._progressive_pin and torch.cuda.is_available())
        raw: Tensor
        if eager_pin:
            try:
                raw = torch.empty(
                    self.total_bytes + _PAGE_ALIGN,
                    dtype=torch.uint8,
                    pin_memory=True,
                )
                self._pinned_limit = self.total_bytes
            except RuntimeError:
                if not self._allow_pageable_fallback:
                    raise
                raw = torch.empty(self.total_bytes + _PAGE_ALIGN, dtype=torch.uint8)
                self._pageable_fallback = True
        else:
            raw = torch.empty(self.total_bytes + _PAGE_ALIGN, dtype=torch.uint8)
            if register_cuda and not self._progressive_pin and not torch.cuda.is_available():
                self._pageable_fallback = True
        base = raw.data_ptr()
        off = (_PAGE_ALIGN - (base % _PAGE_ALIGN)) % _PAGE_ALIGN
        self._fallback_buf = raw
        self._tensor_view = raw[off : off + self.total_bytes]
        self._host_ptr = int(self._tensor_view.data_ptr())

    @property
    def host_ptr(self) -> int:
        return self._host_ptr

    @property
    def device_ptr(self) -> int:
        """UVA device pointer for zero-copy GPU kernel access (0 if CPU-only)."""
        return self._dev_ptr

    @property
    def dev_ptr(self) -> int:
        """Alias for :attr:`device_ptr`."""
        return self._dev_ptr

    @property
    def slot_bytes(self) -> int:
        """Aligned byte stride of each fixed ring slot."""
        return self._slot_bytes

    @property
    def num_slots(self) -> int:
        """Number of fixed-size slots in this ring."""
        return self._num_slots

    @property
    def used_hugepages(self) -> bool:
        return self._used_hugepages

    @property
    def pinned_bytes(self) -> int:
        """Prefix length (bytes from offset 0) currently page-locked for DMA."""
        return self._pinned_limit

    @property
    def pageable_fallback(self) -> bool:
        """Whether pinning fell back to pageable memory (e.g. WDDM/memlock limit or CPU-only)."""
        return self._pageable_fallback

    @property
    def pin_sync_count(self) -> int:
        """How many times the stream idle barrier ran before pinning new segments."""
        return self._pin_sync_count

    @property
    def free_bytes(self) -> int:
        with self._lock:
            return self._free_spans.free_bytes

    @property
    def allocated_bytes(self) -> int:
        with self._lock:
            return self._free_spans.allocated_bytes

    @property
    def largest_free_span(self) -> int:
        with self._lock:
            return self._free_spans.largest_free_span

    @property
    def live_allocations(self) -> int:
        with self._lock:
            return len(self._live_allocs)

    def is_live(self, allocation_id: int) -> bool:
        """Whether ``allocation_id`` currently owns a live span (anti-ABA check)."""
        with self._lock:
            return allocation_id in self._live_allocs

    def slot_host_ptr(self, slot_index: int) -> int:
        """Return the 4 KiB-aligned host address of ``slot_index``."""
        if not 0 <= slot_index < self._num_slots:
            raise IndexError(f"slot_index {slot_index} out of range [0, {self._num_slots})")
        return self._host_ptr + slot_index * self._slot_bytes

    def slot_device_ptr(self, slot_index: int) -> int:
        """Return the CUDA UVA device address of ``slot_index`` (0 if CPU-only)."""
        if self._dev_ptr == 0:
            return 0
        if not 0 <= slot_index < self._num_slots:
            raise IndexError(f"slot_index {slot_index} out of range [0, {self._num_slots})")
        return self._dev_ptr + slot_index * self._slot_bytes

    @property
    def buffer(self) -> Tensor:
        """Full ``[total_bytes]`` uint8 CPU tensor directly backed by the pinned slab."""
        return self._tensor_view

    def _sync_before_pin(self) -> None:
        if self._wait_stream_idle is not None:
            self._wait_stream_idle()
        else:
            torch: Any = require_torch(capability="pinned_ring")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        self._pin_sync_count += 1

    def _pin_segment(self, ptr: int, nbytes: int) -> bool:
        if self._pin_segment_fn is not None:
            return bool(self._pin_segment_fn(ptr, nbytes))
        if not self._register_cuda:
            return False
        torch: Any = require_torch(capability="pinned_ring")
        if not torch.cuda.is_available():
            return False
        if self._cudart is None:
            torch.cuda.init()
            self._cudart = torch.cuda.cudart()
        return int(self._cudart.cudaHostRegister(ptr, nbytes, _CUDA_HOST_REGISTER_FLAGS)) == 0

    def _unpin_segment(self, ptr: int) -> None:
        if self._unpin_segment_fn is not None:
            self._unpin_segment_fn(ptr)
            return
        if self._cudart is not None:
            with contextlib.suppress(Exception):
                self._cudart.cudaHostUnregister(ptr)

    def _ensure_pinned_through_locked(self, end_offset: int) -> int:
        if not self._progressive_pin or not self._register_cuda:
            return self._pinned_limit
        if end_offset <= self._pinned_limit:
            return self._pinned_limit
        if self._pageable_fallback:
            return self._pinned_limit

        target = min(
            self.total_bytes,
            div_ceil(end_offset, self._pin_segment_bytes) * self._pin_segment_bytes,
        )
        if self._max_pinned_bytes is not None:
            # Whole segments only: a span must not begin page-locked and end pageable.
            whole = self._max_pinned_bytes // self._pin_segment_bytes * self._pin_segment_bytes
            target = min(target, whole)

        if target > self._pinned_limit:
            self._sync_before_pin()
            seg_start = self._pinned_limit
            while seg_start < target:
                seg_len = min(self._pin_segment_bytes, target - seg_start)
                ptr = self._host_ptr + seg_start
                if not self._pin_segment(ptr, seg_len):
                    if not self._allow_pageable_fallback:
                        raise MemoryError(
                            f"failed to pin host segment [{seg_start}, {seg_start + seg_len})"
                        )
                    self._pageable_fallback = True
                    return self._pinned_limit
                self._registered_segments.append(ptr)
                seg_start += seg_len
                self._pinned_limit = seg_start

        if end_offset > self._pinned_limit:
            if not self._allow_pageable_fallback:
                raise MemoryError(
                    f"requested pinned offset {end_offset} exceeds limit {self._pinned_limit}"
                )
            self._pageable_fallback = True
        return self._pinned_limit

    def ensure_pinned_through(self, end_offset: int) -> int:
        """Incrementally pin segments up to ``end_offset`` after waiting for streams to idle."""
        end = require_int(end_offset, "end_offset", minimum=0)
        if end > self.total_bytes:
            raise ValueError(f"end_offset {end} exceeds total_bytes {self.total_bytes}")
        with self._lock:
            if self._closed:
                raise RuntimeError("ZeroBouncePinnedRing is closed")
            return self._ensure_pinned_through_locked(end)

    def allocate_span(self, nbytes: int) -> PinnedAllocation | None:
        """Allocate a First-Fit 4 KiB-aligned span with a monotonic anti-ABA ``allocation_id``.

        Returns ``None`` while no free span is large enough.

        Raises:
            ValueError: If the ring can never serve ``nbytes``.
            RuntimeError: If the ring is closed or hands out slices.
            MemoryError: If the span cannot be page-locked and pageable memory is not allowed.
        """
        req = require_int(nbytes, "nbytes", minimum=1)
        aligned = div_ceil(req, _PAGE_ALIGN) * _PAGE_ALIGN
        segment = self._pin_segment_bytes if self._progressive_pin else None
        largest = self.total_bytes if segment is None else min(segment, self.total_bytes)
        if aligned > largest:
            raise ValueError(f"a span of {aligned} bytes exceeds the {largest} this ring can give")
        with self._lock:
            self._hand_out_locked("spans")
            offset = self._free_spans.allocate(aligned, segment=segment)
            if offset is None:
                return None
            try:
                self._ensure_pinned_through_locked(offset + aligned)
            except BaseException:
                self._free_spans.free(offset, aligned)
                raise
            alloc_id = self._next_alloc_id
            self._next_alloc_id += 1
            self._live_allocs[alloc_id] = (offset, aligned)
            return PinnedAllocation(
                allocation_id=alloc_id,
                offset=offset,
                nbytes=aligned,
                host_ptr=self._host_ptr + offset,
                device_ptr=self._dev_ptr + offset if self._dev_ptr else 0,
                pinned=(offset + aligned <= self._pinned_limit),
                view=self._tensor_view[offset : offset + aligned],
            )

    def _hand_out_locked(self, how: str) -> None:
        if self._closed:
            raise RuntimeError("ZeroBouncePinnedRing is closed")
        if self._hands_out not in (None, how):
            raise RuntimeError(f"this ring hands out {self._hands_out}; {how} would overlap them")
        self._hands_out = how

    def release_span(self, allocation_id: int) -> bool:
        """Release the span owned by ``allocation_id``; returns ``False`` for stale/unknown ids."""
        with self._lock:
            entry = self._live_allocs.pop(allocation_id, None)
            if entry is None:
                return False
            self._free_spans.free(entry[0], entry[1])
            return True

    def allocate_slice(self, nbytes: int) -> tuple[Tensor, int]:
        """Carve out a contiguous 4 KiB-aligned ``(tensor_view, byte_offset)`` from the ring.

        Retained for backward compatibility with fixed-ring callers such as ``FlashCorePager``
        and ``ArenaSealLog``; new slab consumers should prefer :meth:`allocate_span` /
        :meth:`release_span`. Not available with ``progressive_pin``, where a slice could reach
        from one page-locked segment into the next.
        """
        if self._progressive_pin:
            raise RuntimeError("a progressively pinned ring hands out spans, not slices")
        aligned = div_ceil(max(1, nbytes), _PAGE_ALIGN) * _PAGE_ALIGN
        if aligned > self.total_bytes:
            raise ValueError(
                f"requested {aligned} bytes exceeds pinned ring capacity {self.total_bytes}"
            )
        with self._lock:
            self._hand_out_locked("slices")
        if self._cursor + aligned > self.total_bytes:
            self._cursor = 0
        start = self._cursor
        self._cursor = (start + aligned) % self.total_bytes
        return self._tensor_view[start : start + aligned], start

    def __enter__(self) -> ZeroBouncePinnedRing:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, *_: object) -> None:
        if exc_type is not None and self.live_allocations:
            self.abandon()
        else:
            self.close()

    def abandon(self) -> None:
        """Give the slab up while copies may still use it.

        It stays allocated and page-locked until the process ends: to unlock or free it would take
        the memory from under them.
        """
        with self._lock:
            if self._closed:
                return
            _ABANDONED.append((self._tensor_view, self._fallback_buf))
            self._handle = None
            self._forget_locked()

    def close(self) -> None:
        """Unlock and free the slab.

        Raises:
            RuntimeError: If spans were not released: their copies may still run. Release them, or
                :meth:`abandon` the ring.
        """
        with self._lock:
            if self._closed:
                return
            if self._live_allocs:
                raise RuntimeError(f"{len(self._live_allocs)} spans of the ring are in use")
            for ptr in reversed(self._registered_segments):
                self._unpin_segment(ptr)
            if self._handle is not None and self._lib is not None:
                torch = require_torch(capability="pinned_ring")
                # Drop tensor reference before freeing backing memory.
                self._tensor_view = torch.empty(0, dtype=torch.uint8)
                self._lib.ayaka_pinned_slab_free(self._handle)
                self._handle = None
                self._host_ptr = 0
                self._dev_ptr = 0
            self._forget_locked()

    def _forget_locked(self) -> None:
        self._closed = True
        self._registered_segments.clear()
        self._pinned_limit = 0
        self._live_allocs.clear()
        self._fallback_buf = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            if self.live_allocations:
                self.abandon()
            else:
                self.close()
