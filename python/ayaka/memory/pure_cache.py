"""PureCache: GPU-resident S3-FIFO + 4-bit Count-Min Sketch + Device Pin Bitmask cache.

Evolved from MiniMax-AI/MFlashKV PureLRU (MIT) for universal SM 80+ GPUs:
- Unified 64-bit key space across ``KV_PAGE``, ``GDN_CKPT``, ``MOE_EXPERT``, ``DENSE_TILE``.
- 10% Probation / 90% Protected S3-FIFO rings + 64 KiB 4-bit CMS ghost filter block 1-hit
  long-context scans from evicting hot system prompts or hot MoE experts.
- Device pin bitmask protects Sink blocks, active window, shared experts, and in-flight I/O.
- 100% CUDA-Graph-safe when backed by the compiled ``ayaka_cuda_kernels`` native library, with
  an exact-semantics CPU fallback for unit tests and non-CUDA hosts.
"""

from __future__ import annotations

import contextlib
import ctypes
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Final

import torch

from ayaka.utils.native_lib import load_native_kernels
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "PURE_CACHE_ADMIT_DEFAULT",
    "PURE_CACHE_ADMIT_GHOST_BYPASS",
    "PURE_CACHE_EMPTY_KEY",
    "PURE_CACHE_SLOT_UVA_BYPASS",
    "PureCache",
    "PureCacheKind",
    "PureCacheStepResult",
    "decode_pure_cache_key",
    "encode_pure_cache_key",
]

#: Reserved sentinel representing an empty hash/slot entry.
PURE_CACHE_EMPTY_KEY: Final[int] = (1 << 64) - 1
#: Standard S3-FIFO admission policy (admits 1-hit misses into Probation).
PURE_CACHE_ADMIT_DEFAULT: Final[int] = 0
#: FlashCore v2 Ghost-Bypass policy (1-hit scan returns -2 / UVA bypass, 0 HBM evictions).
PURE_CACHE_ADMIT_GHOST_BYPASS: Final[int] = 1
#: Slot sentinel returned by ``PURE_CACHE_ADMIT_GHOST_BYPASS`` when a 1-hit scan bypasses HBM.
PURE_CACHE_SLOT_UVA_BYPASS: Final[int] = -2
_ID_MASK: Final[int] = (1 << 62) - 1
_CMS_BUCKETS: Final[int] = 65536
_CMS_MASK: Final[int] = _CMS_BUCKETS - 1


class PureCacheKind(IntEnum):
    """2-bit object kind tag stored in bits [63:62] of a 64-bit PureCache key."""

    KV_PAGE = 0
    GDN_CKPT = 1
    MOE_EXPERT = 2
    DENSE_TILE = 3


def encode_pure_cache_key(kind: PureCacheKind | int, obj_id: int) -> int:
    """Pack ``(kind, obj_id)`` into a unified 64-bit unsigned PureCache key."""
    k = int(kind)
    if not 0 <= k <= 3:
        raise ValueError(f"PureCacheKind must be in 0..3, got {k}")
    key = (k << 62) | (int(obj_id) & _ID_MASK)
    if key == PURE_CACHE_EMPTY_KEY:
        key ^= 1
    return key


def decode_pure_cache_key(key: int) -> tuple[PureCacheKind, int]:
    """Unpack a 64-bit unsigned PureCache key into ``(PureCacheKind, obj_id)``."""
    u = int(key) & PURE_CACHE_EMPTY_KEY
    return PureCacheKind((u >> 62) & 0x3), u & _ID_MASK


@dataclass(frozen=True, slots=True)
class PureCacheStepResult:
    """Output tensors of a single :meth:`PureCache.step` invocation."""

    slots: Tensor
    is_hit: Tensor
    evicted_keys: Tensor
    evicted_slots: Tensor
    num_evicted: Tensor


def _bind_native_pure_cache() -> ctypes.CDLL | None:
    lib = load_native_kernels()
    if lib is None or not hasattr(lib, "ayaka_pure_cache_create"):
        return None
    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    f32 = ctypes.c_float
    lib.ayaka_pure_cache_create.argtypes = [i32, f32, ctypes.POINTER(vp)]
    lib.ayaka_pure_cache_create.restype = i32
    lib.ayaka_pure_cache_destroy.argtypes = [vp]
    lib.ayaka_pure_cache_destroy.restype = i32
    lib.ayaka_pure_cache_reset.argtypes = [vp, vp]
    lib.ayaka_pure_cache_reset.restype = i32
    lib.ayaka_pure_cache_step.argtypes = [
        vp,
        vp,
        i32,
        vp,
        vp,
        vp,
        vp,
        vp,
        i32,
        i32,
        vp,
    ]
    lib.ayaka_pure_cache_step.restype = i32
    lib.ayaka_pure_cache_set_pin.argtypes = [vp, vp, i32, i32, vp]
    lib.ayaka_pure_cache_set_pin.restype = i32
    if hasattr(lib, "ayaka_pure_cache_probe_bitmask"):
        lib.ayaka_pure_cache_probe_bitmask.argtypes = [vp, vp, i32, vp, vp]
        lib.ayaka_pure_cache_probe_bitmask.restype = i32
    if hasattr(lib, "ayaka_pure_cache_step_v2"):
        lib.ayaka_pure_cache_step_v2.argtypes = [
            vp,
            vp,
            i32,
            vp,
            vp,
            vp,
            vp,
            vp,
            i32,
            i32,
            i32,
            vp,
        ]
        lib.ayaka_pure_cache_step_v2.restype = i32
    return lib


def _mix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & PURE_CACHE_EMPTY_KEY
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & PURE_CACHE_EMPTY_KEY
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & PURE_CACHE_EMPTY_KEY
    return (x ^ (x >> 31)) & PURE_CACHE_EMPTY_KEY


def _mix64_alt(x: int) -> int:
    x = (x ^ 0xD6E8FEB86659FD93) & PURE_CACHE_EMPTY_KEY
    x = ((x ^ (x >> 32)) * 0xD6E8FEB86659FD93) & PURE_CACHE_EMPTY_KEY
    x = ((x ^ (x >> 32)) * 0xD6E8FEB86659FD93) & PURE_CACHE_EMPTY_KEY
    return (x ^ (x >> 32)) & PURE_CACHE_EMPTY_KEY


class PureCache:
    """Unified GPU/CPU S3-FIFO + 4-bit CMS + Pin Bitmask slot manager."""

    def __init__(
        self,
        capacity: int,
        *,
        probation_ratio: float = 0.10,
        device: torch.device | str = "cpu",
    ) -> None:
        self.capacity = require_int(capacity, "capacity", minimum=2)
        if not 0.0 < probation_ratio < 1.0:
            raise ValueError(f"probation_ratio must be in (0, 1), got {probation_ratio}")
        self.probation_ratio = float(probation_ratio)
        self.device = torch.device(device)
        self._lib: ctypes.CDLL | None = None
        self._handle: ctypes.c_void_p | None = None

        if self.device.type == "cuda":
            lib = _bind_native_pure_cache()
            if lib is not None:
                handle = ctypes.c_void_p()
                with torch.cuda.device(self.device):
                    rc = int(
                        lib.ayaka_pure_cache_create(
                            self.capacity,
                            ctypes.c_float(self.probation_ratio),
                            ctypes.byref(handle),
                        )
                    )
                if rc == 0 and handle.value:
                    self._lib = lib
                    self._handle = handle

        # CPU / fallback state (exact S3-FIFO + 4-bit CMS + pin semantics)
        self._prob_limit = min(self.capacity - 1, max(1, round(self.capacity * probation_ratio)))
        self._key_to_slot: dict[int, int] = {}
        self._slot_keys: list[int] = [PURE_CACHE_EMPTY_KEY] * self.capacity
        self._slot_freq: list[int] = [0] * self.capacity
        self._pinned: set[int] = set()
        self._next_free: int = 0
        self._prob: deque[int] = deque()
        self._prot: deque[int] = deque()
        self._cms0: bytearray = bytearray(_CMS_BUCKETS)
        self._cms1: bytearray = bytearray(_CMS_BUCKETS)

    @property
    def is_native_cuda(self) -> bool:
        """Whether this instance executes directly on GPU via ``ayaka_pure_cache_step``."""
        return self._handle is not None and self._lib is not None

    def close(self) -> None:
        if self._handle is not None and self._lib is not None:
            self._lib.ayaka_pure_cache_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def reset(self) -> None:
        """Clear all cache entries, rings, CMS ghost counters, and pin bits."""
        if self.is_native_cuda and self._lib is not None and self._handle is not None:
            stream = int(torch.cuda.current_stream(self.device).cuda_stream)
            rc = int(self._lib.ayaka_pure_cache_reset(self._handle, ctypes.c_void_p(stream)))
            if rc != 0:
                raise RuntimeError(f"ayaka_pure_cache_reset failed with status {rc}")
            return
        self._key_to_slot.clear()
        self._slot_keys = [PURE_CACHE_EMPTY_KEY] * self.capacity
        self._slot_freq = [0] * self.capacity
        self._pinned.clear()
        self._next_free = 0
        self._prob.clear()
        self._prot.clear()
        self._cms0[:] = bytes(_CMS_BUCKETS)
        self._cms1[:] = bytes(_CMS_BUCKETS)

    def set_pin(self, slots: Tensor, *, pinned: bool) -> None:
        """Pin or unpin the given slot indices so pinned slots are never evicted."""
        s32 = slots.to(device=self.device, dtype=torch.int32).contiguous()
        n = int(s32.numel())
        if n == 0:
            return
        if self.is_native_cuda and self._lib is not None and self._handle is not None:
            stream = int(torch.cuda.current_stream(self.device).cuda_stream)
            rc = int(
                self._lib.ayaka_pure_cache_set_pin(
                    self._handle,
                    ctypes.c_void_p(s32.data_ptr()),
                    n,
                    1 if pinned else 0,
                    ctypes.c_void_p(stream),
                )
            )
            if rc != 0:
                raise RuntimeError(f"ayaka_pure_cache_set_pin failed with status {rc}")
            return
        s_cpu = s32.detach().cpu()
        for idx in range(int(s_cpu.numel())):
            slot = int(s_cpu[idx].item())
            if 0 <= slot < self.capacity:
                if pinned:
                    self._pinned.add(slot)
                else:
                    self._pinned.discard(slot)

    def probe_bitmask(
        self,
        keys: Tensor,
        *,
        out: Tensor | None = None,
    ) -> Tensor:
        """Read-only 1-pass residency check returning ``uint8`` (1=in HBM, 0=miss)."""
        n = int(keys.numel())
        keys_u64 = keys.reshape(-1).to(device=self.device)
        if keys_u64.dtype not in (torch.int64, torch.uint64):
            keys_u64 = keys_u64.to(torch.int64)
        keys_u64 = keys_u64.contiguous()
        res = out if out is not None else torch.empty((n,), dtype=torch.uint8, device=self.device)
        if n == 0:
            return res
        if (
            self.is_native_cuda
            and self._lib is not None
            and self._handle is not None
            and hasattr(self._lib, "ayaka_pure_cache_probe_bitmask")
        ):
            stream = int(torch.cuda.current_stream(self.device).cuda_stream)
            rc = int(
                self._lib.ayaka_pure_cache_probe_bitmask(
                    self._handle,
                    ctypes.c_void_p(keys_u64.data_ptr()),
                    n,
                    ctypes.c_void_p(res.data_ptr()),
                    ctypes.c_void_p(stream),
                )
            )
            if rc != 0:
                raise RuntimeError(f"ayaka_pure_cache_probe_bitmask failed with status {rc}")
            return res
        k_cpu = keys_u64.detach().cpu()
        flags = [
            1 if (int(k_cpu[i].item()) & PURE_CACHE_EMPTY_KEY) in self._key_to_slot else 0
            for i in range(n)
        ]
        res.copy_(torch.tensor(flags, dtype=torch.uint8, device=self.device))
        return res

    def step(
        self,
        keys: Tensor,
        *,
        pin_on_hit: bool = False,
        pin_on_admit: bool = False,
        admit_policy: int = PURE_CACHE_ADMIT_DEFAULT,
        out_slots: Tensor | None = None,
        out_is_hit: Tensor | None = None,
        out_evicted_keys: Tensor | None = None,
        out_evicted_slots: Tensor | None = None,
        out_num_evicted: Tensor | None = None,
    ) -> PureCacheStepResult:
        """Lookup and admit a batch of 64-bit keys in one CUDA-Graph-safe step.

        Pass preallocated output tensors to achieve 0 dynamic allocations inside CUDA Graphs.
        """
        n = int(keys.numel())
        keys_u64 = keys.reshape(-1).to(device=self.device)
        if keys_u64.dtype not in (torch.int64, torch.uint64):
            keys_u64 = keys_u64.to(torch.int64)
        keys_u64 = keys_u64.contiguous()

        slots = (
            out_slots
            if out_slots is not None
            else torch.empty((n,), dtype=torch.int32, device=self.device)
        )
        is_hit = (
            out_is_hit
            if out_is_hit is not None
            else torch.empty((n,), dtype=torch.uint8, device=self.device)
        )
        ev_keys = (
            out_evicted_keys
            if out_evicted_keys is not None
            else torch.empty((n,), dtype=keys_u64.dtype, device=self.device)
        )
        ev_slots = (
            out_evicted_slots
            if out_evicted_slots is not None
            else torch.empty((n,), dtype=torch.int32, device=self.device)
        )
        num_ev = (
            out_num_evicted
            if out_num_evicted is not None
            else torch.zeros((1,), dtype=torch.int32, device=self.device)
        )

        if self.is_native_cuda and self._lib is not None and self._handle is not None:
            stream = int(torch.cuda.current_stream(self.device).cuda_stream)
            if hasattr(self._lib, "ayaka_pure_cache_step_v2"):
                rc = int(
                    self._lib.ayaka_pure_cache_step_v2(
                        self._handle,
                        ctypes.c_void_p(keys_u64.data_ptr()),
                        n,
                        ctypes.c_void_p(slots.data_ptr()),
                        ctypes.c_void_p(is_hit.data_ptr()),
                        ctypes.c_void_p(ev_keys.data_ptr()),
                        ctypes.c_void_p(ev_slots.data_ptr()),
                        ctypes.c_void_p(num_ev.data_ptr()),
                        1 if pin_on_hit else 0,
                        1 if pin_on_admit else 0,
                        int(admit_policy),
                        ctypes.c_void_p(stream),
                    )
                )
            else:
                rc = int(
                    self._lib.ayaka_pure_cache_step(
                        self._handle,
                        ctypes.c_void_p(keys_u64.data_ptr()),
                        n,
                        ctypes.c_void_p(slots.data_ptr()),
                        ctypes.c_void_p(is_hit.data_ptr()),
                        ctypes.c_void_p(ev_keys.data_ptr()),
                        ctypes.c_void_p(ev_slots.data_ptr()),
                        ctypes.c_void_p(num_ev.data_ptr()),
                        1 if pin_on_hit else 0,
                        1 if pin_on_admit else 0,
                        ctypes.c_void_p(stream),
                    )
                )
            if rc != 0:
                raise RuntimeError(f"ayaka_pure_cache_step failed with status {rc}")
            return PureCacheStepResult(slots, is_hit, ev_keys, ev_slots, num_ev)

        return self._step_cpu(
            keys_u64,
            slots,
            is_hit,
            ev_keys,
            ev_slots,
            num_ev,
            pin_on_hit=pin_on_hit,
            pin_on_admit=pin_on_admit,
            admit_policy=admit_policy,
        )

    def _cms_record(self, key: int) -> None:
        b0 = _mix64(key) & _CMS_MASK
        b1 = _mix64_alt(key) & _CMS_MASK
        if self._cms0[b0] < 15:
            self._cms0[b0] += 1
        if self._cms1[b1] < 15:
            self._cms1[b1] += 1

    def _cms_ghost_hit(self, key: int) -> bool:
        b0 = _mix64(key) & _CMS_MASK
        b1 = _mix64_alt(key) & _CMS_MASK
        return self._cms0[b0] > 0 and self._cms1[b1] > 0

    def _step_cpu(
        self,
        keys_u64: Tensor,
        slots: Tensor,
        is_hit: Tensor,
        ev_keys: Tensor,
        ev_slots: Tensor,
        num_ev: Tensor,
        *,
        pin_on_hit: bool,
        pin_on_admit: bool,
        admit_policy: int = PURE_CACHE_ADMIT_DEFAULT,
    ) -> PureCacheStepResult:
        k_cpu = keys_u64.detach().cpu()
        raw_keys = [
            int(k_cpu[idx].item()) & PURE_CACHE_EMPTY_KEY for idx in range(int(k_cpu.numel()))
        ]
        n = len(raw_keys)
        out_s = [-1] * n
        out_h = [0] * n
        ev_k_list: list[int] = []
        ev_s_list: list[int] = []

        # Stage 1: hits
        for i, key in enumerate(raw_keys):
            if key == PURE_CACHE_EMPTY_KEY:
                continue
            slot = self._key_to_slot.get(key)
            if slot is not None:
                out_s[i] = slot
                out_h[i] = 1
                if self._slot_freq[slot] < 3:
                    self._slot_freq[slot] += 1
                if pin_on_hit:
                    self._pinned.add(slot)

        # Stage 2: S3-FIFO misses
        for i, key in enumerate(raw_keys):
            if out_h[i] or key == PURE_CACHE_EMPTY_KEY:
                continue
            existing = self._key_to_slot.get(key)
            if existing is not None:
                out_s[i] = existing
                if self._slot_freq[existing] < 3:
                    self._slot_freq[existing] += 1
                continue

            ghost = self._cms_ghost_hit(key)
            if admit_policy == PURE_CACHE_ADMIT_GHOST_BYPASS and not ghost:
                self._cms_record(key)
                out_s[i] = PURE_CACHE_SLOT_UVA_BYPASS
                continue

            slot = -1
            victim_key = PURE_CACHE_EMPTY_KEY
            if self._next_free < self.capacity:
                slot = self._next_free
                self._next_free += 1
            else:
                max_probes = self.capacity * 4 + 16
                for _ in range(max_probes):
                    if slot >= 0:
                        break
                    try_prob = bool(self._prob) and (
                        len(self._prob) >= self._prob_limit or not self._prot
                    )
                    if try_prob:
                        cand = self._prob.popleft()
                        if cand in self._pinned:
                            self._prob.append(cand)
                            continue
                        if self._slot_freq[cand] > 0:
                            self._slot_freq[cand] = 0
                            self._prot.append(cand)
                        else:
                            victim_key = self._slot_keys[cand]
                            self._cms_record(victim_key)
                            self._key_to_slot.pop(victim_key, None)
                            slot = cand
                    elif self._prot:
                        cand = self._prot.popleft()
                        if cand in self._pinned:
                            self._prot.append(cand)
                            continue
                        if self._slot_freq[cand] > 0:
                            self._slot_freq[cand] -= 1
                            self._prot.append(cand)
                        else:
                            victim_key = self._slot_keys[cand]
                            self._key_to_slot.pop(victim_key, None)
                            slot = cand
                    else:
                        break

            if slot < 0:
                out_s[i] = -1
                continue

            if victim_key != PURE_CACHE_EMPTY_KEY:
                ev_k_list.append(victim_key)
                ev_s_list.append(slot)

            self._slot_keys[slot] = key
            self._slot_freq[slot] = 0
            self._key_to_slot[key] = slot
            if ghost:
                self._prot.append(slot)
            else:
                self._prob.append(slot)
            if pin_on_admit:
                self._pinned.add(slot)
            out_s[i] = slot

        slots.copy_(torch.tensor(out_s, dtype=torch.int32, device=self.device))
        is_hit.copy_(torch.tensor(out_h, dtype=torch.uint8, device=self.device))
        num_ev.fill_(len(ev_s_list))
        if ev_s_list:
            ev_slots[: len(ev_s_list)].copy_(
                torch.tensor(ev_s_list, dtype=torch.int32, device=self.device)
            )
            ev_k_signed = [
                k - (1 << 64) if (ev_keys.dtype == torch.int64 and k >= (1 << 63)) else k
                for k in ev_k_list
            ]
            ev_keys[: len(ev_k_list)].copy_(
                torch.tensor(ev_k_signed, dtype=ev_keys.dtype, device=self.device)
            )
        return PureCacheStepResult(slots, is_hit, ev_keys, ev_slots, num_ev)
