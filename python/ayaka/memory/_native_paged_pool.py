"""L0-backed ctypes wrappers for native contiguous slab DMA and C++ PagedExpertPool control.

Binds ``ayaka_cuda_kernels`` through :func:`ayaka.utils.native_lib.load_native_kernels` (L0)
so ``ayaka.memory`` (L2) never imports ``ayaka.ops`` (L2).
"""

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING

from ayaka.core.errors import BackendError
from ayaka.utils.native_lib import load_native_kernels

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

__all__ = [
    "alloc_pinned_host",
    "batch_copy_slabs",
    "free_pinned_host",
    "is_available",
    "paged_pool_assign_and_copy",
    "paged_pool_clear",
    "paged_pool_create",
    "paged_pool_destroy",
    "paged_pool_get_counters",
    "paged_pool_pull_state",
    "paged_pool_push_state",
]

_bound_lib_id: int = 0


def _load_bound() -> ctypes.CDLL | None:
    global _bound_lib_id
    lib = load_native_kernels()
    if lib is None:
        return None
    if id(lib) != _bound_lib_id:
        _bind_signatures(lib)
        _bound_lib_id = id(lib)
    return lib


def _require_lib() -> ctypes.CDLL:
    lib = _load_bound()
    if lib is None:
        raise BackendError("ayaka_cuda_kernels native library is not built or unavailable")
    return lib


def _bind_signatures(lib: ctypes.CDLL) -> None:
    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_f32 = ctypes.c_float

    if hasattr(lib, "ayaka_alloc_pinned_host"):
        lib.ayaka_alloc_pinned_host.argtypes = [ctypes.c_uint64]
        lib.ayaka_alloc_pinned_host.restype = c_vp
        lib.ayaka_free_pinned_host.argtypes = [c_vp]
        lib.ayaka_free_pinned_host.restype = None

    if hasattr(lib, "ayaka_batch_copy_slabs"):
        lib.ayaka_batch_copy_slabs.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i32, c_i64, c_vp]
        lib.ayaka_batch_copy_slabs.restype = c_i32

    if hasattr(lib, "ayaka_paged_pool_create"):
        lib.ayaka_paged_pool_create.argtypes = [c_i32, c_i32, c_i32, c_f32]
        lib.ayaka_paged_pool_create.restype = c_vp
        lib.ayaka_paged_pool_destroy.argtypes = [c_vp]
        lib.ayaka_paged_pool_destroy.restype = None
        lib.ayaka_paged_pool_clear.argtypes = [c_vp]
        lib.ayaka_paged_pool_clear.restype = None
        lib.ayaka_paged_pool_push_state.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i64,
            c_i64,
            c_i64,
            c_i64,
        ]
        lib.ayaka_paged_pool_push_state.restype = c_i32
        lib.ayaka_paged_pool_pull_state.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
        ]
        lib.ayaka_paged_pool_pull_state.restype = c_i32
        lib.ayaka_paged_pool_get_counters.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_vp]
        lib.ayaka_paged_pool_get_counters.restype = c_i32
        lib.ayaka_paged_pool_assign_and_copy.argtypes = [
            c_vp,
            c_i32,
            c_vp,
            c_i32,
            c_vp,
            c_vp,
            c_vp,
            c_i64,
            c_vp,
        ]
        lib.ayaka_paged_pool_assign_and_copy.restype = c_i32


def is_available() -> bool:
    """Return ``True`` when the compiled native library is loaded."""
    return _load_bound() is not None


def alloc_pinned_host(nbytes: int) -> int | None:
    """Allocate exact ``nbytes`` of page-locked host memory without power-of-2 padding."""
    lib = _require_lib()
    if nbytes <= 0 or not hasattr(lib, "ayaka_alloc_pinned_host"):
        return None
    ptr = lib.ayaka_alloc_pinned_host(ctypes.c_uint64(nbytes))
    return int(ptr) if ptr else None


def free_pinned_host(ptr: int) -> None:
    """Release memory returned by :func:`alloc_pinned_host`."""
    lib = _load_bound()
    if lib is not None and hasattr(lib, "ayaka_free_pinned_host") and ptr:
        lib.ayaka_free_pinned_host(ctypes.c_void_p(ptr))


def batch_copy_slabs(
    dst_slab: Tensor,
    src_slab: Tensor,
    dst_slots: Sequence[int],
    src_eids: Sequence[int],
    *,
    slab_bytes: int,
    stream_ptr: int,
) -> bool:
    """Copy ``count`` packed expert slabs from pinned host to GPU in one C call."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_batch_copy_slabs"):
        return False
    count = len(dst_slots)
    if count == 0:
        return True
    if count != len(src_eids):
        raise ValueError("dst_slots and src_eids length mismatch")
    arr_t = ctypes.c_int32 * count
    dst_arr = arr_t(*dst_slots)
    src_arr = arr_t(*src_eids)
    rc = int(
        lib.ayaka_batch_copy_slabs(
            ctypes.c_void_p(dst_slab.data_ptr()),
            ctypes.c_void_p(src_slab.data_ptr()),
            ctypes.cast(dst_arr, ctypes.c_void_p),
            ctypes.cast(src_arr, ctypes.c_void_p),
            count,
            int(slab_bytes),
            ctypes.c_void_p(stream_ptr),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_batch_copy_slabs failed with status {rc}")
    return True


def paged_pool_create(
    capacity: int, num_layers: int, num_experts: int, ema_decay: float
) -> int | None:
    """Create a native C++ PagedExpertPool controller handle if supported."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_paged_pool_create"):
        return None
    handle = lib.ayaka_paged_pool_create(capacity, num_layers, num_experts, float(ema_decay))
    return int(handle) if handle else None


def paged_pool_destroy(handle: int) -> None:
    """Destroy a native C++ PagedExpertPool handle."""
    lib = _load_bound()
    if lib is not None and hasattr(lib, "ayaka_paged_pool_destroy") and handle:
        lib.ayaka_paged_pool_destroy(ctypes.c_void_p(handle))


def paged_pool_clear(handle: int) -> None:
    """Clear slot mappings and eviction heap in the native C++ controller."""
    lib = _require_lib()
    if hasattr(lib, "ayaka_paged_pool_clear") and handle:
        lib.ayaka_paged_pool_clear(ctypes.c_void_p(handle))


def paged_pool_push_state(
    handle: int,
    key_to_slot: Tensor,
    ema_scores: Tensor,
    last_touch: Tensor,
    pinned: Tensor,
    *,
    step_clock: int,
    hits: int,
    misses: int,
    evictions: int,
) -> None:
    """Push Python pool state into the native C++ controller."""
    lib = _require_lib()
    rc = int(
        lib.ayaka_paged_pool_push_state(
            ctypes.c_void_p(handle),
            ctypes.c_void_p(key_to_slot.data_ptr()),
            ctypes.c_void_p(ema_scores.data_ptr()),
            ctypes.c_void_p(last_touch.data_ptr()),
            ctypes.c_void_p(pinned.data_ptr()),
            int(step_clock),
            int(hits),
            int(misses),
            int(evictions),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_paged_pool_push_state failed with status {rc}")


def paged_pool_pull_state(
    handle: int,
    key_to_slot: Tensor,
    ema_scores: Tensor,
    last_touch: Tensor,
) -> tuple[int, int, int, int]:
    """Pull slot mappings, EMA state, and counters from the native C++ controller."""
    lib = _require_lib()
    c_clock = ctypes.c_int64(0)
    c_hits = ctypes.c_int64(0)
    c_misses = ctypes.c_int64(0)
    c_evict = ctypes.c_int64(0)
    rc = int(
        lib.ayaka_paged_pool_pull_state(
            ctypes.c_void_p(handle),
            ctypes.c_void_p(key_to_slot.data_ptr()),
            ctypes.c_void_p(ema_scores.data_ptr()),
            ctypes.c_void_p(last_touch.data_ptr()),
            ctypes.byref(c_clock),
            ctypes.byref(c_hits),
            ctypes.byref(c_misses),
            ctypes.byref(c_evict),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_paged_pool_pull_state failed with status {rc}")
    return int(c_clock.value), int(c_hits.value), int(c_misses.value), int(c_evict.value)


def paged_pool_get_counters(handle: int) -> tuple[int, int, int, int, int]:
    """Read ``(occupied, pinned, hits, misses, evictions)`` from the C++ controller."""
    lib = _require_lib()
    c_occ = ctypes.c_int32(0)
    c_pin = ctypes.c_int32(0)
    c_hits = ctypes.c_int64(0)
    c_misses = ctypes.c_int64(0)
    c_evict = ctypes.c_int64(0)
    rc = int(
        lib.ayaka_paged_pool_get_counters(
            ctypes.c_void_p(handle),
            ctypes.byref(c_occ),
            ctypes.byref(c_pin),
            ctypes.byref(c_hits),
            ctypes.byref(c_misses),
            ctypes.byref(c_evict),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_paged_pool_get_counters failed with status {rc}")
    return (
        int(c_occ.value),
        int(c_pin.value),
        int(c_hits.value),
        int(c_misses.value),
        int(c_evict.value),
    )


def paged_pool_assign_and_copy(
    handle: int,
    layer_idx: int,
    routed_ptr: int,
    active: int,
    chosen_ptr: int,
    dst_slab_ptr: int,
    src_slab_ptr: int,
    slab_bytes: int,
    stream_ptr: int,
) -> int:
    """Assign slots and queue single-slab H2D copies in C++; return C error code."""
    lib = _require_lib()
    return int(
        lib.ayaka_paged_pool_assign_and_copy(
            ctypes.c_void_p(handle),
            int(layer_idx),
            ctypes.c_void_p(routed_ptr),
            int(active),
            ctypes.c_void_p(chosen_ptr),
            ctypes.c_void_p(dst_slab_ptr),
            ctypes.c_void_p(src_slab_ptr),
            int(slab_bytes),
            ctypes.c_void_p(stream_ptr),
        )
    )
