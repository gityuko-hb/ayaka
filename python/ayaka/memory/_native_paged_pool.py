"""L0-backed ctypes wrappers for native contiguous slab DMA and C++ PagedExpertPool control.

Binds ``ayaka_cuda_kernels`` through :func:`ayaka.utils.native_lib.load_native_kernels` (L0)
so ``ayaka.memory`` (L2) never imports ``ayaka.ops`` (L2).
"""

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING, Final

from ayaka.core.errors import BackendError
from ayaka.utils.native_lib import load_native_kernels

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from ayaka.memory.expert_format import ExpertSlabLayout

__all__ = [
    "HOST_EXPERT_ROWS",
    "NativeExpertLayoutV2",
    "NativeMonoStage",
    "NativeStage",
    "alloc_pinned_host",
    "batch_copy_slabs",
    "copy_i32",
    "expert_dma_create",
    "expert_dma_destroy",
    "expert_dma_set_host",
    "expert_dma_stats",
    "free_pinned_host",
    "host_experts_available",
    "host_experts_create",
    "host_experts_create_v2",
    "host_experts_destroy",
    "host_experts_run",
    "host_experts_run_v2",
    "host_experts_v2_available",
    "is_available",
    "merge_host_rows",
    "mono_absorb_hits",
    "mono_merge_host_rows",
    "mono_replay_available",
    "mono_replay_create",
    "mono_replay_destroy",
    "mono_replay_run",
    "mono_stage_route",
    "mono_step_done",
    "mono_wait_dma",
    "paged_pool_assign_and_copy",
    "paged_pool_clear",
    "paged_pool_create",
    "paged_pool_destroy",
    "paged_pool_get_counters",
    "paged_pool_pull_state",
    "paged_pool_push_state",
    "paged_replay_create",
    "paged_replay_destroy",
    "paged_replay_run",
    "replay_available",
]

#: Rows that one call of :func:`host_experts_run` takes at most.
HOST_EXPERT_ROWS: Final = 8

_bound_lib_id: int = 0


class NativeExpertLayoutV2(ctypes.Structure):
    """``AyakaExpertLayoutV2`` of ``csrc/include/ayaka_kernels.h``."""

    _fields_ = [
        ("format", ctypes.c_int32),
        ("compute_dtype", ctypes.c_int32),
        ("hidden", ctypes.c_int32),
        ("inner", ctypes.c_int32),
        ("group_size", ctypes.c_int32),
        ("zp_offset", ctypes.c_int32),
        ("slab_bytes", ctypes.c_int64),
        ("gate_up_at", ctypes.c_int64),
        ("gate_up_scale_at", ctypes.c_int64),
        ("gate_up_zp_at", ctypes.c_int64),
        ("down_at", ctypes.c_int64),
        ("down_scale_at", ctypes.c_int64),
        ("down_zp_at", ctypes.c_int64),
        ("gate_up_global_scale", ctypes.c_float),
        ("down_global_scale", ctypes.c_float),
    ]


class NativeStage(ctypes.Structure):
    """``AyakaPagedStage`` of ``csrc/include/ayaka_kernels.h``."""

    _fields_ = [
        ("layer", ctypes.c_int32),
        ("rows", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("hint_stages", ctypes.c_int32),
        ("hint_k", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
        ("routed", ctypes.c_void_p),
        ("chosen", ctypes.c_void_p),
        ("hints", ctypes.c_void_p),
        ("host_slab", ctypes.c_void_p),
        ("graph", ctypes.c_void_p),
        ("x", ctypes.c_void_p),
        ("values", ctypes.c_void_p),
        ("ready", ctypes.c_void_p),
        ("host_slabs", ctypes.c_void_p),
    ]


class NativeMonoStage(ctypes.Structure):
    """``AyakaMonoStage`` of ``csrc/include/ayaka_kernels.h``."""

    _fields_ = [
        ("layer", ctypes.c_int32),
        ("rows", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("mode", ctypes.c_int32),
        ("doorbell", ctypes.c_void_p),
        ("routed", ctypes.c_void_p),
        ("chosen", ctypes.c_void_p),
        ("updates", ctypes.c_void_p),
        ("ready", ctypes.c_void_p),
        ("x", ctypes.c_void_p),
        ("values", ctypes.c_void_p),
        ("host_slab", ctypes.c_void_p),
        ("host_slabs", ctypes.c_void_p),
    ]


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

    if hasattr(lib, "ayaka_paged_replay_run"):
        lib.ayaka_copy_i32.argtypes = [c_vp, c_vp, c_i32, c_vp]
        lib.ayaka_copy_i32.restype = c_i32
        lib.ayaka_expert_dma_create.argtypes = [c_vp, c_vp, c_i64, c_i64, c_vp]
        lib.ayaka_expert_dma_create.restype = c_vp
        lib.ayaka_expert_dma_destroy.argtypes = [c_vp]
        lib.ayaka_expert_dma_destroy.restype = None
        lib.ayaka_expert_dma_stats.argtypes = [c_vp, c_vp, c_i32]
        lib.ayaka_expert_dma_stats.restype = c_i32
        lib.ayaka_paged_replay_create.argtypes = [c_vp, c_vp, c_i32]
        lib.ayaka_paged_replay_create.restype = c_vp
        lib.ayaka_paged_replay_destroy.argtypes = [c_vp]
        lib.ayaka_paged_replay_destroy.restype = None
        lib.ayaka_paged_replay_run.argtypes = [c_vp, c_i32, c_vp]
        lib.ayaka_paged_replay_run.restype = c_i32

    if hasattr(lib, "ayaka_expert_dma_set_host"):
        lib.ayaka_merge_host_rows.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_vp]
        lib.ayaka_merge_host_rows.restype = c_i32
        lib.ayaka_host_experts_create.argtypes = [c_i32, c_i32, c_i64, c_i64, c_i64, c_i64, c_i32]
        lib.ayaka_host_experts_create.restype = c_vp
        if hasattr(lib, "ayaka_host_experts_create_v2"):
            lib.ayaka_host_experts_create_v2.argtypes = [c_vp, c_i32]
            lib.ayaka_host_experts_create_v2.restype = c_vp
        if hasattr(lib, "ayaka_host_experts_run_v2"):
            lib.ayaka_host_experts_run_v2.argtypes = [c_vp, c_vp, c_i32, c_vp, c_i32, c_vp]
            lib.ayaka_host_experts_run_v2.restype = c_i32
        lib.ayaka_host_experts_destroy.argtypes = [c_vp]
        lib.ayaka_host_experts_destroy.restype = None
        lib.ayaka_host_experts_run.argtypes = [c_vp, c_vp, c_i32, c_vp, c_i32, c_vp]
        lib.ayaka_host_experts_run.restype = c_i32
        lib.ayaka_expert_dma_set_host.argtypes = [c_vp, c_vp]
        lib.ayaka_expert_dma_set_host.restype = None

    if hasattr(lib, "ayaka_mono_replay_run"):
        lib.ayaka_mono_stage_route.argtypes = [
            *([c_vp] * 12),
            *([c_i32] * 6),
            c_vp,
        ]
        lib.ayaka_mono_stage_route.restype = c_i32
        lib.ayaka_mono_wait_dma.argtypes = [*([c_vp] * 7), c_i32, c_vp]
        lib.ayaka_mono_wait_dma.restype = c_i32
        lib.ayaka_mono_merge_host_rows.argtypes = [*([c_vp] * 6), c_i32, c_i32, c_vp]
        lib.ayaka_mono_merge_host_rows.restype = c_i32
        lib.ayaka_mono_step_done.argtypes = [c_vp, c_vp, c_vp]
        lib.ayaka_mono_step_done.restype = c_i32
        lib.ayaka_mono_replay_create.argtypes = [*([c_vp] * 7), c_i32]
        lib.ayaka_mono_replay_create.restype = c_vp
        lib.ayaka_mono_replay_destroy.argtypes = [c_vp]
        lib.ayaka_mono_replay_destroy.restype = None
        lib.ayaka_mono_replay_run.argtypes = [c_vp, c_i32, c_vp]
        lib.ayaka_mono_replay_run.restype = c_i32
        if hasattr(lib, "ayaka_mono_absorb_hits"):
            lib.ayaka_mono_absorb_hits.argtypes = [c_vp, c_vp, c_vp, c_vp]
            lib.ayaka_mono_absorb_hits.restype = c_i32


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
    capacity: int, num_layers: int, num_experts: int, half_life: float
) -> int | None:
    """Create a native C++ PagedExpertPool controller handle if supported."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_paged_pool_create"):
        return None
    handle = lib.ayaka_paged_pool_create(capacity, num_layers, num_experts, float(half_life))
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
    scores: Tensor,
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
            ctypes.c_void_p(scores.data_ptr()),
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
    scores: Tensor,
    last_touch: Tensor,
) -> tuple[int, int, int, int]:
    """Pull slot mappings, scores, and counters from the native C++ controller."""
    lib = _require_lib()
    c_clock = ctypes.c_int64(0)
    c_hits = ctypes.c_int64(0)
    c_misses = ctypes.c_int64(0)
    c_evict = ctypes.c_int64(0)
    rc = int(
        lib.ayaka_paged_pool_pull_state(
            ctypes.c_void_p(handle),
            ctypes.c_void_p(key_to_slot.data_ptr()),
            ctypes.c_void_p(scores.data_ptr()),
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


def replay_available() -> bool:
    """Whether the library can replay a step with paged experts (:func:`paged_replay_run`)."""
    lib = _load_bound()
    return lib is not None and hasattr(lib, "ayaka_paged_replay_run")


def copy_i32(source: Tensor, target: Tensor, *, stream_ptr: int) -> None:
    """Queue a kernel that copies ``int32`` values; either tensor may be pinned host memory."""
    rc = int(
        _require_lib().ayaka_copy_i32(
            ctypes.c_void_p(source.data_ptr()),
            ctypes.c_void_p(target.data_ptr()),
            int(source.numel()),
            ctypes.c_void_p(stream_ptr),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_copy_i32 failed with status {rc}")


def expert_dma_create(
    pool: int, device_slab: Tensor, *, slab_bytes: int, chunk_bytes: int, stream_ptr: int
) -> int | None:
    """The copies into the slots of a native pool, on the stream ``stream_ptr``."""
    handle = _require_lib().ayaka_expert_dma_create(
        ctypes.c_void_p(pool),
        ctypes.c_void_p(device_slab.data_ptr()),
        int(slab_bytes),
        int(chunk_bytes),
        ctypes.c_void_p(stream_ptr),
    )
    return int(handle) if handle else None


def expert_dma_destroy(handle: int) -> None:
    """Destroy a handle of :func:`expert_dma_create`; its replays must not run any more."""
    lib = _load_bound()
    if lib is not None and handle:
        lib.ayaka_expert_dma_destroy(ctypes.c_void_p(handle))


def expert_dma_stats(handle: int) -> tuple[int, ...]:
    """The eleven counters that ``ayaka_expert_dma_stats`` documents, in order."""
    values = (ctypes.c_int64 * 11)()
    rc = int(_require_lib().ayaka_expert_dma_stats(ctypes.c_void_p(handle), values, 11))
    if rc != 0:
        raise BackendError(f"ayaka_expert_dma_stats failed with status {rc}")
    return tuple(int(value) for value in values)


def host_experts_available() -> bool:
    """Whether the library can evaluate block-FP8 experts on the host during a replay."""
    lib = _load_bound()
    return lib is not None and hasattr(lib, "ayaka_expert_dma_set_host")


def host_experts_create(
    hidden_size: int, intermediate_size: int, layout: tuple[int, int, int, int], threads: int
) -> int | None:
    """Threads that evaluate block-FP8 experts from their slabs in host memory.

    Args:
        hidden_size: Width of the stream, a multiple of 128.
        intermediate_size: Width of one expert, a multiple of 128.
        layout: Offsets in a slab of the gate-up and down weights and of their scales.
        threads: Threads that work, the calling one included.
    """
    handle = _require_lib().ayaka_host_experts_create(
        int(hidden_size), int(intermediate_size), *layout, int(threads)
    )
    return int(handle) if handle else None


def host_experts_v2_available() -> bool:
    """Whether the library exposes format-polymorphic ``ayaka_host_experts_create_v2``."""
    lib = _load_bound()
    return lib is not None and hasattr(lib, "ayaka_host_experts_create_v2")


def host_experts_create_v2(layout: ExpertSlabLayout, threads: int) -> int | None:
    """Create format-polymorphic host expert worker threads from an :class:`ExpertSlabLayout`."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_host_experts_create_v2"):
        return None
    native_layout = NativeExpertLayoutV2(
        format=int(layout.format),
        compute_dtype=layout.compute_dtype_code,
        hidden=int(layout.hidden),
        inner=int(layout.inner),
        group_size=int(layout.group_size),
        zp_offset=int(layout.zp_offset),
        slab_bytes=int(layout.slab_bytes),
        gate_up_at=int(layout.gate_up_at),
        gate_up_scale_at=int(layout.gate_up_scale_at),
        gate_up_zp_at=int(layout.gate_up_zp_at),
        down_at=int(layout.down_at),
        down_scale_at=int(layout.down_scale_at),
        down_zp_at=int(layout.down_zp_at),
        gate_up_global_scale=float(layout.gate_up_global_scale),
        down_global_scale=float(layout.down_global_scale),
    )
    handle = lib.ayaka_host_experts_create_v2(ctypes.byref(native_layout), int(threads))
    return int(handle) if handle else None


def host_experts_run_v2(handle: int, slabs: Tensor, rows: Tensor) -> Tensor:
    """Evaluate every expert slab on ``rows`` (BF16, FP16, or FP32 matching ``layout``)."""
    experts = int(slabs.shape[0])
    out = rows.new_empty((experts, *rows.shape))
    pointers = (ctypes.c_void_p * experts)(*(slabs[index].data_ptr() for index in range(experts)))
    rc = int(
        _require_lib().ayaka_host_experts_run_v2(
            ctypes.c_void_p(handle),
            pointers,
            experts,
            ctypes.c_void_p(rows.data_ptr()),
            int(rows.shape[0]),
            ctypes.c_void_p(out.data_ptr()),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_host_experts_run_v2 failed with status {rc}")
    return out


def host_experts_destroy(handle: int) -> None:
    """Join the threads of :func:`host_experts_create`; no replay may use them any more."""
    lib = _load_bound()
    if lib is not None and handle:
        lib.ayaka_host_experts_destroy(ctypes.c_void_p(handle))


def host_experts_run(handle: int, slabs: Tensor, rows: Tensor) -> Tensor:
    """Every expert of ``slabs`` ``[experts, slab_bytes]`` applied to every one of ``rows``.

    Returns:
        ``[experts, rows, hidden]`` in BF16, like ``rows`` ``[rows, hidden]``.
    """
    experts = int(slabs.shape[0])
    out = rows.new_empty((experts, *rows.shape))
    pointers = (ctypes.c_void_p * experts)(*(slabs[index].data_ptr() for index in range(experts)))
    rc = int(
        _require_lib().ayaka_host_experts_run(
            ctypes.c_void_p(handle),
            pointers,
            experts,
            ctypes.c_void_p(rows.data_ptr()),
            int(rows.shape[0]),
            ctypes.c_void_p(out.data_ptr()),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_host_experts_run failed with status {rc}")
    return out


def expert_dma_set_host(dma: int, host_experts: int | None) -> None:
    """Let the replays of ``dma`` evaluate missing experts on ``host_experts``."""
    _require_lib().ayaka_expert_dma_set_host(ctypes.c_void_p(dma), ctypes.c_void_p(host_experts))


def merge_host_rows(
    host_rows: Tensor, ready: Tensor, marks: Tensor, out: Tensor, *, stream_ptr: int
) -> None:
    """Queue a kernel that takes the marked rows of ``out`` from pinned memory once they are ready.

    Args:
        host_rows: Pinned, shaped like ``out``.
        ready: Pinned ``int32`` flag per row; the host sets it after it has written the row.
        marks: ``int32`` per row on the device, nonzero for the rows to take.
        out: ``[rows, width]`` on the device.
        stream_ptr: The compute stream.
    """
    rc = int(
        _require_lib().ayaka_merge_host_rows(
            ctypes.c_void_p(host_rows.data_ptr()),
            ctypes.c_void_p(ready.data_ptr()),
            ctypes.c_void_p(marks.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            int(out.shape[0]),
            int(out.shape[1]) * out.element_size(),
            ctypes.c_void_p(stream_ptr),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_merge_host_rows failed with status {rc}")


def paged_replay_create(dma: int, stages: Sequence[NativeStage]) -> int | None:
    """A native replay of ``stages``; the caller keeps their memory and graphs alive."""
    array = (NativeStage * len(stages))(*stages)
    handle = _require_lib().ayaka_paged_replay_create(ctypes.c_void_p(dma), array, len(stages))
    return int(handle) if handle else None


def paged_replay_destroy(handle: int) -> None:
    """Destroy a handle of :func:`paged_replay_create`."""
    lib = _load_bound()
    if lib is not None and handle:
        lib.ayaka_paged_replay_destroy(ctypes.c_void_p(handle))


def paged_replay_run(handle: int, rows: int, *, stream_ptr: int) -> int:
    """Replay every stage for ``rows`` active rows; return the C status."""
    return int(
        _require_lib().ayaka_paged_replay_run(
            ctypes.c_void_p(handle), int(rows), ctypes.c_void_p(stream_ptr)
        )
    )


def mono_replay_available() -> bool:
    """Whether the library supports monolithic 1-CUDA-graph paged replay."""
    lib = _load_bound()
    return lib is not None and hasattr(lib, "ayaka_mono_replay_run")


def mono_stage_route(
    d_key_to_slot: Tensor,
    ids_gpu: Tensor,
    x_gpu: Tensor | None,
    slots_gpu: Tensor,
    marks_gpu: Tensor,
    d_has_miss: Tensor,
    d_step_counters: Tensor,
    d_gpu_hits: Tensor | None,
    hdr_pinned: Tensor,
    pinned_doorbell: Tensor,
    pinned_routed: Tensor,
    pinned_x: Tensor | None,
    *,
    layer_base: int,
    num_experts: int,
    max_rows: int,
    top_k: int,
    stream_ptr: int,
) -> None:
    """Queue in-graph GPU slot lookup that signals host only on cache miss."""
    row_bytes = 0 if x_gpu is None else int(x_gpu.shape[1]) * x_gpu.element_size()
    rc = int(
        _require_lib().ayaka_mono_stage_route(
            ctypes.c_void_p(d_key_to_slot.data_ptr()),
            ctypes.c_void_p(ids_gpu.data_ptr()),
            ctypes.c_void_p(0 if x_gpu is None else x_gpu.data_ptr()),
            ctypes.c_void_p(slots_gpu.data_ptr()),
            ctypes.c_void_p(marks_gpu.data_ptr()),
            ctypes.c_void_p(d_has_miss.data_ptr()),
            ctypes.c_void_p(d_step_counters.data_ptr()),
            ctypes.c_void_p(0 if d_gpu_hits is None else d_gpu_hits.data_ptr()),
            ctypes.c_void_p(hdr_pinned.data_ptr()),
            ctypes.c_void_p(pinned_doorbell.data_ptr()),
            ctypes.c_void_p(pinned_routed.data_ptr()),
            ctypes.c_void_p(0 if pinned_x is None else pinned_x.data_ptr()),
            int(layer_base),
            int(num_experts),
            int(max_rows),
            int(top_k),
            int(ids_gpu.element_size()),
            int(row_bytes),
            ctypes.c_void_p(stream_ptr),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_mono_stage_route failed with status {rc}")


def mono_wait_dma(
    d_key_to_slot: Tensor,
    slots_gpu: Tensor,
    d_has_miss: Tensor,
    hdr_pinned: Tensor,
    pinned_ready: Tensor,
    pinned_chosen: Tensor,
    pinned_updates: Tensor,
    *,
    total_routes: int,
    stream_ptr: int,
) -> None:
    """Queue in-graph DMA miss waiter; no-op when ``*d_has_miss == 0``."""
    rc = int(
        _require_lib().ayaka_mono_wait_dma(
            ctypes.c_void_p(d_key_to_slot.data_ptr()),
            ctypes.c_void_p(slots_gpu.data_ptr()),
            ctypes.c_void_p(d_has_miss.data_ptr()),
            ctypes.c_void_p(hdr_pinned.data_ptr()),
            ctypes.c_void_p(pinned_ready.data_ptr()),
            ctypes.c_void_p(pinned_chosen.data_ptr()),
            ctypes.c_void_p(pinned_updates.data_ptr()),
            int(total_routes),
            ctypes.c_void_p(stream_ptr),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_mono_wait_dma failed with status {rc}")


def mono_merge_host_rows(
    host_rows_pinned: Tensor,
    ready_pinned: Tensor,
    marks_gpu: Tensor,
    d_has_miss: Tensor,
    hdr_pinned: Tensor,
    out_gpu: Tensor,
    *,
    stream_ptr: int,
) -> None:
    """Queue in-graph host-compute merger; no-op when ``*d_has_miss == 0``."""
    rc = int(
        _require_lib().ayaka_mono_merge_host_rows(
            ctypes.c_void_p(host_rows_pinned.data_ptr()),
            ctypes.c_void_p(ready_pinned.data_ptr()),
            ctypes.c_void_p(marks_gpu.data_ptr()),
            ctypes.c_void_p(d_has_miss.data_ptr()),
            ctypes.c_void_p(hdr_pinned.data_ptr()),
            ctypes.c_void_p(out_gpu.data_ptr()),
            int(out_gpu.shape[0]),
            int(out_gpu.shape[1]) * out_gpu.element_size(),
            ctypes.c_void_p(stream_ptr),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_mono_merge_host_rows failed with status {rc}")


def mono_step_done(hdr_pinned: Tensor, d_step_counters: Tensor, *, stream_ptr: int) -> None:
    """Queue end-of-graph counter flush and step completion signal."""
    rc = int(
        _require_lib().ayaka_mono_step_done(
            ctypes.c_void_p(hdr_pinned.data_ptr()),
            ctypes.c_void_p(d_step_counters.data_ptr()),
            ctypes.c_void_p(stream_ptr),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_mono_step_done failed with status {rc}")


def mono_replay_create(
    dma: int,
    graph_exec: int,
    hdr_pinned: Tensor,
    d_key_to_slot: Tensor,
    d_gpu_hits: Tensor | None,
    h_gpu_hits_pinned: Tensor | None,
    stages: Sequence[NativeMonoStage],
) -> int | None:
    """Create a monolithic 1-CUDA-graph replay controller."""
    array = (NativeMonoStage * len(stages))(*stages)
    handle = _require_lib().ayaka_mono_replay_create(
        ctypes.c_void_p(dma),
        ctypes.c_void_p(graph_exec),
        ctypes.c_void_p(hdr_pinned.data_ptr()),
        ctypes.c_void_p(d_key_to_slot.data_ptr()),
        ctypes.c_void_p(0 if d_gpu_hits is None else d_gpu_hits.data_ptr()),
        ctypes.c_void_p(0 if h_gpu_hits_pinned is None else h_gpu_hits_pinned.data_ptr()),
        array,
        len(stages),
    )
    return int(handle) if handle else None


def mono_replay_destroy(handle: int) -> None:
    """Destroy a handle of :func:`mono_replay_create`."""
    lib = _load_bound()
    if lib is not None and handle:
        lib.ayaka_mono_replay_destroy(ctypes.c_void_p(handle))


def mono_replay_run(handle: int, rows: int, *, stream_ptr: int) -> int:
    """Launch the single monolithic graph and handle only missed stages on host."""
    return int(
        _require_lib().ayaka_mono_replay_run(
            ctypes.c_void_p(handle), int(rows), ctypes.c_void_p(stream_ptr)
        )
    )


def mono_absorb_hits(
    dma: int, d_gpu_hits: Tensor, h_gpu_hits_pinned: Tensor, *, stream_ptr: int
) -> None:
    """Flush pending DMA admits and absorb GPU hit counts into host frequency scores."""
    lib = _load_bound()
    if lib is None or not hasattr(lib, "ayaka_mono_absorb_hits"):
        return
    rc = int(
        lib.ayaka_mono_absorb_hits(
            ctypes.c_void_p(dma),
            ctypes.c_void_p(d_gpu_hits.data_ptr()),
            ctypes.c_void_p(h_gpu_hits_pinned.data_ptr()),
            ctypes.c_void_p(stream_ptr),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_mono_absorb_hits failed with status {rc}")
