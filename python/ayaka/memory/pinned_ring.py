"""Wave P2: 2 MiB HugePage Zero-Bounce Pinned Ring Slab (NVMe Direct I/O + GPU UVA).

Allocates ONE page/hugepage-aligned host slab registered with CUDA (``cudaHostRegisterMapped``)
so the exact same physical memory serves as:
- The Direct I/O buffer for ``UnifiedIoLink`` (Win11 Registered ``IoRing`` / Linux ``io_uring``)
- The Zero-Copy GPU UVA staging buffer for Zero-HBM ``sealkv_cold_smem_attention`` & ``LUT-3``
eliminating 100% of host RAM bounce ``memcpy`` copies and cutting TLB misses by up to 512x.
"""

from __future__ import annotations

import contextlib
import ctypes
from typing import Final

import torch

from ayaka.utils.math_utils import div_ceil
from ayaka.utils.native_lib import load_native_kernels
from ayaka.utils.validation import require_int

__all__ = ["ZeroBouncePinnedRing"]

_PAGE_ALIGN: Final[int] = 4096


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


class ZeroBouncePinnedRing:
    """Circular 4 KiB-aligned pinned HugePage slab shared by NVMe I/O and GPU UVA kernels."""

    def __init__(
        self,
        total_bytes: int | None = None,
        *,
        num_slots: int | None = None,
        slot_bytes: int | None = None,
        register_cuda: bool = True,
    ) -> None:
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
        self.total_bytes = div_ceil(total_bytes, _PAGE_ALIGN) * _PAGE_ALIGN
        self._lib = _bind_pinned_slab()
        self._handle: ctypes.c_void_p | None = None
        self._host_ptr: int = 0
        self._dev_ptr: int = 0
        self._used_hugepages: bool = False
        self._fallback_buf: torch.Tensor | None = None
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
                arr_type = ctypes.c_uint8 * self.total_bytes
                self._tensor_view: torch.Tensor = torch.frombuffer(
                    arr_type.from_address(self._host_ptr), dtype=torch.uint8
                )
                return

        # Fallback: 4 KiB-aligned PyTorch pinned tensor
        raw = torch.empty(
            self.total_bytes + _PAGE_ALIGN,
            dtype=torch.uint8,
            pin_memory=(register_cuda and torch.cuda.is_available()),
        )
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
    def used_hugepages(self) -> bool:
        return self._used_hugepages

    @property
    def buffer(self) -> torch.Tensor:
        """Full ``[total_bytes]`` uint8 CPU tensor directly backed by the pinned slab."""
        return self._tensor_view

    def allocate_slice(self, nbytes: int) -> tuple[torch.Tensor, int]:
        """Carve out a contiguous 4 KiB-aligned ``(tensor_view, byte_offset)`` from the ring."""
        aligned = div_ceil(max(1, nbytes), _PAGE_ALIGN) * _PAGE_ALIGN
        if aligned > self.total_bytes:
            raise ValueError(
                f"requested {aligned} bytes exceeds pinned ring capacity {self.total_bytes}"
            )
        if self._cursor + aligned > self.total_bytes:
            self._cursor = 0
        start = self._cursor
        self._cursor = (start + aligned) % self.total_bytes
        return self._tensor_view[start : start + aligned], start

    def __enter__(self) -> ZeroBouncePinnedRing:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._handle is not None and self._lib is not None:
            # Drop tensor reference before freeing backing memory
            self._tensor_view = torch.empty(0, dtype=torch.uint8)
            self._lib.ayaka_pinned_slab_free(self._handle)
            self._handle = None
            self._host_ptr = 0
            self._dev_ptr = 0
        self._fallback_buf = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()
