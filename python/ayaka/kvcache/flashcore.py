"""Ayaka FlashCore v2 — Universal Lookahead, Adaptive PI Cache Bonus, and Zero-GIL NVMe Paging.

Coordinates:
- :class:`LookaheadSchedule`: automatic lookahead distance ``d`` and pinned-ring bank schedule
  for Hybrid GDN (Qwen3.5/3.6/4), Alternating Sliding Window (Gemma4/GPT-OSS), Dense GQA
  (Llama/Qwen2/Qwen3), and MLA (DeepSeek). Layers with ``layer_id < d`` are kept HBM-resident
  so no layer ever waits on an un-triggered doorbell.
- :class:`FlashCorePager`: fixed-address, 100% CUDA-Graph-safe Tier-2 orchestrator binding
  Persistent SphereIndex (with independent persistent block IDs), Tiled Sphere Top-K,
  Sharded ``PureCache v2`` (with CMS Ghost-Bypass & async H2D promotion on ``_promote_stream``),
  ``NativeIoDaemon`` (pure C++ ``IoRing v3`` / ``io_uring FIXED`` + self-rearming binary
  doorbells), banked ``ZeroBouncePinnedRing``, genuine In-Cache Reselection over
  ``R_HBM U P_UVA``, and ``sealkv_cold_smem_attention_v2``.

Importing this module does not import torch.
"""

from __future__ import annotations

import contextlib
import ctypes
import math
import time
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

from ayaka.kvcache.io_link import (
    IoDaemonStats,
    NativeIoDaemon,
    blake2b_16,
    pack_superpage_footer,
    verify_superpage_footer,
)
from ayaka.kvcache.sealkv import (
    SealKVPool,
    sealkv_superpage_bytes,
    sealkv_superpage_payload_bytes,
)
from ayaka.utils.torch_utils import require_torch
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from torch import Tensor

    from ayaka.configs.model import ModelConfig
    from ayaka.memory.pinned_ring import ZeroBouncePinnedRing
    from ayaka.memory.pure_cache import PureCache

__all__ = [
    "FlashCorePager",
    "FlashCoreStats",
    "LookaheadSchedule",
]

_UINT64_MAX_I64: Final[int] = -1


@dataclass(frozen=True, slots=True)
class LookaheadSchedule:
    """Automatic per-architecture lookahead distance ``d`` and pinned-ring bank schedule."""

    family: str
    num_layers: int
    paged_layers: tuple[int, ...]
    lookahead: int
    num_banks: int
    trigger_to_target: Mapping[int, int]
    layer_to_pool_idx: Mapping[int, int]
    layer_to_bank: Mapping[int, int]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "trigger_to_target", MappingProxyType(dict(self.trigger_to_target))
        )
        object.__setattr__(
            self, "layer_to_pool_idx", MappingProxyType(dict(self.layer_to_pool_idx))
        )
        object.__setattr__(self, "layer_to_bank", MappingProxyType(dict(self.layer_to_bank)))

    def is_paged_layer(self, layer_id: int) -> bool:
        """Return True iff ``layer_id`` is paged with a valid lookahead trigger ``layer_id - d``."""
        return layer_id in self.layer_to_bank

    @classmethod
    def from_model_config(
        cls,
        config: ModelConfig,
        *,
        paged_layer_ids: Sequence[int] | None = None,
        override_lookahead: int = 0,
    ) -> LookaheadSchedule:
        """Infer optimal lookahead ``d`` and bank count from ``ModelConfig`` (Zero-Retrain).

        Layers with ``layer_id < d`` are excluded from ``paged_layers`` (kept 100% HBM-resident)
        so every paged layer has a valid lookahead trigger ``layer_id - d >= 0`` and can never
        deadlock waiting on an un-triggered doorbell.
        """
        num_layers = config.num_layers
        require_int(override_lookahead, "override_lookahead", minimum=0)

        layer_types = config.layer_types
        has_linear = any(t == "linear_attention" for t in layer_types)
        has_sliding = any(t == "sliding_attention" for t in layer_types)

        # Preserve pool-layer index mapping against the full SealKV group layer list.
        all_group_layers: tuple[int, ...]
        if config.kv_lora_rank > 0:
            family = "mla"
            d = override_lookahead if override_lookahead > 0 else min(2, max(1, num_layers - 1))
            all_group_layers = (
                tuple(paged_layer_ids) if paged_layer_ids is not None else tuple(range(num_layers))
            )
            num_banks = d + 1
        elif has_linear:
            family = "hybrid_gdn"
            all_group_layers = (
                tuple(paged_layer_ids)
                if paged_layer_ids is not None
                else tuple(i for i, t in enumerate(layer_types) if t == "full_attention")
            )
            if len(all_group_layers) >= 2:
                gaps = [
                    all_group_layers[i + 1] - all_group_layers[i]
                    for i in range(len(all_group_layers) - 1)
                ]
                min_gap = max(1, min(gaps))
            else:
                min_gap = 3
            default_d = min(3, max(1, min_gap - 1)) if min_gap > 1 else 1
            if min_gap >= 4:
                default_d = 3
            d = override_lookahead if override_lookahead > 0 else default_d
            num_banks = 2 if min_gap > d else (d + 1)
        elif has_sliding:
            family = "alternating_window"
            all_group_layers = (
                tuple(paged_layer_ids)
                if paged_layer_ids is not None
                else tuple(i for i, t in enumerate(layer_types) if t == "full_attention")
            )
            if len(all_group_layers) >= 2:
                gaps = [
                    all_group_layers[i + 1] - all_group_layers[i]
                    for i in range(len(all_group_layers) - 1)
                ]
                min_gap = max(1, min(gaps))
            else:
                min_gap = 2
            default_d = max(1, min(5, min_gap - 1 if min_gap >= 3 else min_gap))
            d = override_lookahead if override_lookahead > 0 else default_d
            num_banks = 2 if min_gap > d else (d + 1)
        else:
            family = "dense_gqa"
            d = override_lookahead if override_lookahead > 0 else min(2, max(1, num_layers - 1))
            all_group_layers = (
                tuple(paged_layer_ids) if paged_layer_ids is not None else tuple(range(num_layers))
            )
            num_banks = d + 1

        if not all_group_layers and num_layers > 0:
            all_group_layers = tuple(range(num_layers))
        num_banks = max(2, num_banks)

        # CRITICAL: only layers with layer_id >= d have a valid lookahead trigger (layer_id - d).
        # Layers 0..d-1 stay 100% HBM-resident and never wait on a doorbell.
        group_index_of = {lid: idx for idx, lid in enumerate(all_group_layers)}
        paged = tuple(lid for lid in all_group_layers if lid >= d)

        trigger_to_target: dict[int, int] = {}
        layer_to_pool_idx: dict[int, int] = {}
        layer_to_bank: dict[int, int] = {}
        for paged_pos, layer_id in enumerate(paged):
            trig = layer_id - d
            if trig < 0 or trig in trigger_to_target:
                continue
            trigger_to_target[trig] = layer_id
            layer_to_pool_idx[layer_id] = group_index_of[layer_id]
            layer_to_bank[layer_id] = paged_pos % num_banks

        paged_active = tuple(lid for lid in paged if lid in layer_to_bank)
        return cls(
            family=family,
            num_layers=num_layers,
            paged_layers=paged_active,
            lookahead=d,
            num_banks=num_banks,
            trigger_to_target=trigger_to_target,
            layer_to_pool_idx=layer_to_pool_idx,
            layer_to_bank=layer_to_bank,
        )


@dataclass(frozen=True, slots=True)
class FlashCoreStats:
    """Live telemetry snapshot of :class:`FlashCorePager`."""

    family: str
    num_paged_layers: int
    lookahead: int
    num_banks: int
    superpage_bytes: int
    ring_total_bytes: int
    used_hugepages: bool
    io_backend: str
    total_spilled_blocks: int
    dedup_skipped_spills: int
    reselect_swaps_total: int
    daemon_stats: IoDaemonStats
    alpha_by_layer: tuple[float, ...]
    gamma_by_layer: tuple[float, ...]
    target_misses_by_layer: tuple[float, ...]


class FlashCorePager:
    """Closed-loop, 100% CUDA-Graph-safe Tier-2 NVMe + UVA pager for :class:`SealKVPool`."""

    def __init__(
        self,
        pool: SealKVPool,
        *,
        schedule: LookaheadSchedule,
        arena_path: Path | str,
        arena_bytes: int = 256 * 1024 * 1024,
        max_batch: int = 32,
        max_blocks: int = 4096,
        top_k_blocks: int = 128,
        max_persistent_blocks: int | None = None,
        slots_per_bank: int | None = None,
        bg_write_slots: int = 64,
        index_per_kv_head: bool | None = None,
        rope_dim: int = 0,
        tau_max: float = 1.25,
        beta_sphere: float = 1.0,
        verify_crc: bool = False,
        queue_depth: int = 256,
        pin_core: int = -1,
    ) -> None:
        torch = require_torch(capability="sealkv")
        from ayaka.memory.pinned_ring import ZeroBouncePinnedRing
        from ayaka.memory.pure_cache import PureCache
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        self._pool = pool
        self._spec = pool.spec
        self._schedule = schedule
        self._device = pool.device
        self._max_batch = require_int(max_batch, "max_batch", minimum=1)
        self._max_blocks = require_int(max_blocks, "max_blocks", minimum=1)
        self._top_k_blocks = require_int(top_k_blocks, "top_k_blocks", minimum=1)
        self._tau_max = float(tau_max)
        self._beta_sphere = float(beta_sphere)
        self._verify_crc = bool(verify_crc)

        # Size daemon & per-layer device state to pool.spec.num_layers so pool_idx == daemon slot
        # directly (no aliasing even when dense models keep layers 0..d-1 resident in HBM).
        self._num_pool_layers = self._spec.num_layers
        self._num_paged = len(schedule.paged_layers)
        if any(idx >= self._num_pool_layers for idx in schedule.layer_to_pool_idx.values()):
            raise ValueError(
                f"schedule maps a layer beyond pool num_layers ({self._num_pool_layers})"
            )

        self._max_persistent_blocks = (
            require_int(
                max_persistent_blocks,
                "max_persistent_blocks",
                minimum=pool.num_sealed_blocks,
            )
            if max_persistent_blocks is not None
            else pool.num_sealed_blocks
        )

        if index_per_kv_head is None:
            per_kv = self._spec.num_kv_heads <= 4
        else:
            per_kv = bool(index_per_kv_head)
        pool.enable_persistent_sphere_index(
            per_kv_head=per_kv,
            rope_dim=rope_dim,
            max_index_blocks=self._max_persistent_blocks,
        )
        self._index_per_kv_head = per_kv
        self._idx_heads = self._spec.num_kv_heads if per_kv else 1
        self._rope_dim = int(rope_dim)

        self._superpage_payload = sealkv_superpage_payload_bytes(
            self._spec.num_kv_heads,
            self._spec.head_dim,
            self._spec.k_bits,
            self._spec.v_bits,
        )
        self._superpage_bytes = sealkv_superpage_bytes(
            self._spec.num_kv_heads,
            self._spec.head_dim,
            self._spec.k_bits,
            self._spec.v_bits,
        )
        self._slots_per_bank = (
            require_int(slots_per_bank, "slots_per_bank", minimum=1)
            if slots_per_bank is not None
            else min(512, max(16, self._top_k_blocks))
        )
        self._bg_write_slots = require_int(bg_write_slots, "bg_write_slots", minimum=2)
        self._read_slots_total = schedule.num_banks * self._slots_per_bank
        total_ring_slots = self._read_slots_total + self._bg_write_slots
        self._total_ring_slots = total_ring_slots

        self._ring: ZeroBouncePinnedRing = ZeroBouncePinnedRing(
            num_slots=total_ring_slots,
            slot_bytes=self._superpage_bytes,
            register_cuda=(self._device.type == "cuda"),
        )
        self._daemon: NativeIoDaemon = NativeIoDaemon(
            arena_path,
            total_bytes=max(arena_bytes, 4 * 1024 * 1024),
            num_layers=self._num_pool_layers,
            ring=self._ring,
            queue_depth=queue_depth,
            pin_core=pin_core,
            verify_crc=self._verify_crc,
        )

        # Arena append-only circular cursor & per-layer BLAKE2b Seal-Once dedup index
        # Keyed by (pool_idx, digest16) so layers 1..N never alias layer 0's KV payload!
        self._arena_total_bytes = self._daemon.total_bytes
        self._arena_cursor: int = 0
        self._bg_slot_cursor: int = 0
        self._digest_to_arena_off: dict[tuple[int, bytes], int] = {}
        self._total_spilled_blocks: int = 0
        self._dedup_skipped_spills: int = 0

        # Per-pool-layer Sharded PureCache v2 (Ghost-Bypass enabled on cold scans)
        cache_cap = max(16, pool.num_sealed_blocks)
        self._caches: tuple[PureCache, ...] = tuple(
            PureCache(cache_cap, device=self._device) for _ in range(self._num_pool_layers)
        )

        # Hardware-calibrated per-pool-layer read miss budget R_target[L]
        self._target_misses: list[float] = [
            float(min(self._slots_per_bank, max(4, self._top_k_blocks // 4)))
            for _ in range(self._num_pool_layers)
        ]

        # Fixed-address CUDA-Graph-safe device state tensors (0 malloc on replay)
        dev = self._device
        head_dim = self._spec.head_dim
        max_cands = min(512, max(32, self._top_k_blocks * 2 + 32))
        sel_cap = min(max_cands, self._top_k_blocks * 2)
        self._max_cands = max_cands
        self._sel_cap = sel_cap
        scratch_elems = cuda_kernels.sphere_tiled_scratch_elems(
            self._max_batch, self._max_blocks, self._top_k_blocks
        )

        self.d_alpha: Tensor = torch.full(
            (self._num_pool_layers,), 0.10, dtype=torch.float32, device=dev
        )
        self.d_integral: Tensor = torch.zeros(
            (self._num_pool_layers,), dtype=torch.float32, device=dev
        )
        self.d_gamma: Tensor = torch.full(
            (self._num_pool_layers,), 0.50, dtype=torch.float32, device=dev
        )
        self.d_issued_misses: Tensor = torch.zeros(
            (self._num_pool_layers,), dtype=torch.int32, device=dev
        )
        self.d_survived: Tensor = torch.zeros(
            (self._num_pool_layers,), dtype=torch.int32, device=dev
        )
        self.d_reselect_swaps_total: Tensor = torch.zeros(
            (self._num_pool_layers,), dtype=torch.int64, device=dev
        )

        self.d_q_prev: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch, self._idx_heads, head_dim),
            dtype=torch.float32,
            device=dev,
        )
        self.d_q_est_pre: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch, self._idx_heads, head_dim),
            dtype=torch.float32,
            device=dev,
        )
        self.d_q_rot: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch, self._idx_heads, head_dim),
            dtype=torch.float32,
            device=dev,
        )
        self._d_q_rope_norm: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch, self._idx_heads),
            dtype=torch.float32,
            device=dev,
        )
        self._d_q_nope_norm: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch, self._idx_heads),
            dtype=torch.float32,
            device=dev,
        )
        self.d_index_to_arena_off: Tensor = torch.full(
            (self._num_pool_layers, self._max_persistent_blocks),
            _UINT64_MAX_I64,
            dtype=torch.int64,
            device=dev,
        )

        self._d_is_resident: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch, self._max_blocks),
            dtype=torch.uint8,
            device=dev,
        )
        self._d_selected_logical: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch, sel_cap), dtype=torch.int32, device=dev
        )
        self._d_selected_counts: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch), dtype=torch.int32, device=dev
        )
        self._d_cand_logical: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch, max_cands), dtype=torch.int32, device=dev
        )
        self._d_cand_index_ids: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch, max_cands), dtype=torch.int32, device=dev
        )
        self._d_cand_phys_or_slot: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch, max_cands), dtype=torch.int32, device=dev
        )
        self._d_cand_is_uva: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch, max_cands), dtype=torch.uint8, device=dev
        )
        self._d_cand_counts: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch), dtype=torch.int32, device=dev
        )
        self._d_hot_table_out: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch, self._max_blocks),
            dtype=torch.int32,
            device=dev,
        )
        self._d_cold_slots: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch, max_cands), dtype=torch.int32, device=dev
        )
        self._d_cold_counts: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch), dtype=torch.int32, device=dev
        )
        self._d_promo_logical: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch, max_cands), dtype=torch.int32, device=dev
        )
        self._d_promo_slots: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch, max_cands), dtype=torch.int32, device=dev
        )
        self._d_promo_counts: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch), dtype=torch.int32, device=dev
        )
        self._d_promo_keys: Tensor = torch.zeros(
            (self._num_pool_layers, self._max_batch * max_cands), dtype=torch.int64, device=dev
        )
        self._d_kv_num_blocks: Tensor = torch.zeros(
            (self._max_batch,), dtype=torch.int32, device=dev
        )
        self._d_sphere_scratch_scores: Tensor = torch.empty(
            (scratch_elems,), dtype=torch.float32, device=dev
        )
        self._d_sphere_scratch_idx: Tensor = torch.empty(
            (scratch_elems,), dtype=torch.int32, device=dev
        )
        self._d_hot_m: Tensor | None = None
        self._d_hot_l: Tensor | None = None
        self._d_split_scratch: Tensor | None = None
        self._d_split_m: Tensor | None = None
        self._d_split_l: Tensor | None = None
        self._promote_stream: Any = torch.cuda.Stream(device=dev) if dev.type == "cuda" else None
        self._promote_event: Any = torch.cuda.Event() if dev.type == "cuda" else None
        self._spill_stream: Any = torch.cuda.Stream(device=dev) if dev.type == "cuda" else None
        self._pool_idx_to_bank: dict[int, int] = {
            self._schedule.layer_to_pool_idx[lid]: self._schedule.layer_to_bank[lid]
            for lid in self._schedule.paged_layers
        }
        self._closed: bool = False

    @property
    def schedule(self) -> LookaheadSchedule:
        return self._schedule

    @property
    def ring(self) -> ZeroBouncePinnedRing:
        return self._ring

    @property
    def daemon(self) -> NativeIoDaemon:
        return self._daemon

    @property
    def superpage_bytes(self) -> int:
        return self._superpage_bytes

    @property
    def slots_per_bank(self) -> int:
        return self._slots_per_bank

    @property
    def max_persistent_blocks(self) -> int:
        return self._max_persistent_blocks

    @property
    def verify_crc(self) -> bool:
        """Whether live SuperPageV2 reads verify hardware CRC32C footers."""
        return self._verify_crc

    def is_paged_layer(self, layer_id: int) -> bool:
        """Return True iff ``layer_id`` is actively paged with a valid ``L - d`` trigger."""
        return self._schedule.is_paged_layer(layer_id)

    def bank_slot_base(self, pool_idx: int) -> int:
        bank = self._pool_idx_to_bank.get(pool_idx, pool_idx % self._schedule.num_banks)
        return bank * self._slots_per_bank

    def pure_cache(self, pool_idx: int) -> PureCache:
        return self._caches[pool_idx]

    def wake(self) -> None:
        """Wake the pinned C++ NativeIoDaemon from deep idle at step start."""
        if not self._closed:
            self._daemon.wake()

    def _alloc_arena_offset(self) -> int:
        if self._arena_cursor + self._superpage_bytes > self._arena_total_bytes:
            self._arena_cursor = 0
        off = self._arena_cursor
        self._arena_cursor += self._superpage_bytes
        return off

    def _claim_bg_slot(self) -> int:
        """Claim a background-write ring slot safely (never overwrites an in-flight DMA slot)."""
        # Backpressure against live in-flight count so ring slots cannot wrap while DMA reads them!
        if self._daemon.bg_inflight() >= self._bg_write_slots - 1:
            self._daemon.drain_bg_writes(timeout_ms=5000)
        slot = self._read_slots_total + self._bg_slot_cursor
        self._bg_slot_cursor = (self._bg_slot_cursor + 1) % self._bg_write_slots
        return slot

    def spill_sealed_blocks_batch(
        self,
        pool_idx: int,
        sealed_ids: Sequence[int],
        *,
        persistent_ids: Sequence[int] | None = None,
        digests16: Sequence[bytes | None] | None = None,
        drain: bool = False,
    ) -> list[int]:
        """Batch-pack sealed blocks into ``SuperPageV2``, stamp CRC32C footers, and enqueue writes.

        Uses 1 single GPU ``pack_superpage_v2`` launch + 1 batched D2H transfer per call (no
        per-block GPU sync), deduplicates strictly per ``(pool_idx, digest16)``, and enforces
        ring-slot backpressure via ``daemon.bg_inflight()`` so slots are never overwritten mid-DMA.
        """
        n = len(sealed_ids)
        if n == 0:
            return []
        torch = require_torch(capability="sealkv")
        p_ids = list(persistent_ids) if persistent_ids is not None else list(sealed_ids)
        d_list: list[bytes | None] = (
            list(digests16) if digests16 is not None else [None for _ in range(n)]
        )
        results: list[int] = [-1] * n
        need_pack_indices: list[int] = []
        need_sealed_ids: list[int] = []
        dedup_hits_pid: list[int] = []
        dedup_hits_off: list[int] = []

        # Fast-path: resolve per-layer digest dedup hits before touching GPU
        for i in range(n):
            d16 = d_list[i]
            if d16 is not None:
                key = (pool_idx, d16[:16])
                existing = self._digest_to_arena_off.get(key)
                if existing is not None:
                    self._dedup_skipped_spills += 1
                    results[i] = existing
                    dedup_hits_pid.append(p_ids[i])
                    dedup_hits_off.append(existing)
                    continue
            need_pack_indices.append(i)
            need_sealed_ids.append(int(sealed_ids[i]))

        if dedup_hits_pid:
            pid_t = torch.tensor(dedup_hits_pid, dtype=torch.int64, device=self._device)
            off_t = torch.tensor(dedup_hits_off, dtype=torch.int64, device=self._device)
            self.d_index_to_arena_off[pool_idx].index_copy_(0, pid_t, off_t)

        if not need_pack_indices:
            if drain:
                self._daemon.drain_bg_writes(timeout_ms=5000)
            return results

        # Pack all un-cached blocks for this layer in ONE GPU kernel launch + ONE batched D2H copy
        ids_t = torch.tensor(need_sealed_ids, dtype=torch.int32, device=self._device)
        if self._spill_stream is not None:
            self._spill_stream.wait_stream(torch.cuda.current_stream(self._device))
            with torch.cuda.stream(self._spill_stream):
                slab_gpu, _desc = self._pool.pack_superpage_v2(pool_idx, ids_t)
                slab_host = torch.empty(
                    (len(need_sealed_ids), self._superpage_payload),
                    dtype=torch.uint8,
                    pin_memory=True,
                )
                slab_host.copy_(slab_gpu[:, : self._superpage_payload], non_blocking=True)
            self._spill_stream.synchronize()
        else:
            slab_gpu, _desc = self._pool.pack_superpage_v2(pool_idx, ids_t)
            slab_host = slab_gpu[:, : self._superpage_payload].detach().cpu()

        slab_np = slab_host.numpy()
        new_pids: list[int] = []
        new_offs: list[int] = []
        for local_i, orig_i in enumerate(need_pack_indices):
            row_mv = memoryview(slab_np[local_i])
            d16 = d_list[orig_i]
            key_bytes = d16[:16] if d16 is not None else blake2b_16(row_mv.tobytes())
            layer_key = (pool_idx, key_bytes)
            existing = self._digest_to_arena_off.get(layer_key)
            if existing is not None:
                self._dedup_skipped_spills += 1
                results[orig_i] = existing
                new_pids.append(p_ids[orig_i])
                new_offs.append(existing)
                continue

            arena_off = self._alloc_arena_offset()
            bg_slot = self._claim_bg_slot()
            ring_byte_off = bg_slot * self._superpage_bytes
            view = self._ring.buffer[ring_byte_off : ring_byte_off + self._superpage_bytes]
            view.zero_()
            view[: self._superpage_payload].copy_(slab_host[local_i])
            pack_superpage_footer(
                memoryview(view.numpy()),
                payload_len=self._superpage_payload,
                digest16=key_bytes,
                codec_ver=2 if self._spec.paired else 1,
                flags=0,
            )
            while not self._daemon.enqueue_bg_write(
                arena_off, ring_byte_off, self._superpage_bytes
            ):
                self._daemon.drain_bg_writes(timeout_ms=100)

            self._digest_to_arena_off[layer_key] = arena_off
            results[orig_i] = arena_off
            new_pids.append(p_ids[orig_i])
            new_offs.append(arena_off)
            self._total_spilled_blocks += 1

        if new_pids:
            pid_t = torch.tensor(new_pids, dtype=torch.int64, device=self._device)
            off_t = torch.tensor(new_offs, dtype=torch.int64, device=self._device)
            self.d_index_to_arena_off[pool_idx].index_copy_(0, pid_t, off_t)

        if drain:
            self._daemon.drain_bg_writes(timeout_ms=5000)
        return results

    def spill_sealed_block(
        self,
        pool_idx: int,
        sealed_id: int,
        *,
        persistent_id: int | None = None,
        digest16: bytes | None = None,
        drain: bool = False,
    ) -> int:
        """Pack one sealed block into ``SuperPageV2``, stamp CRC32C footer, and enqueue bg write."""
        p_id = sealed_id if persistent_id is None else persistent_id
        return self.spill_sealed_blocks_batch(
            pool_idx,
            [sealed_id],
            persistent_ids=[p_id],
            digests16=[digest16],
            drain=drain,
        )[0]

    def drain_spills(self, *, timeout_ms: int = 5000) -> bool:
        """Wait until all queued LOW-priority Seal-Once writes have landed on the Arena."""
        return self._daemon.drain_bg_writes(timeout_ms=timeout_ms)

    def verify_spilled_block(
        self,
        pool_idx: int,
        persistent_id: int,
        *,
        expected_digest16: bytes | None = None,
    ) -> bool:
        """Verify an arena-resident SuperPageV2 tail integrity footer with hardware CRC32C."""
        off = int(self.d_index_to_arena_off[pool_idx, persistent_id].item())
        if off < 0:
            return False
        with self._daemon.arena_path.open("rb") as fh:
            fh.seek(off)
            page = fh.read(self._superpage_bytes)
        if len(page) != self._superpage_bytes:
            return False
        res = verify_superpage_footer(page, verify_crc=True)
        if res is None:
            return False
        return not (expected_digest16 is not None and res[0] != expected_digest16[:16])

    def calibrate_targets(
        self,
        t_hide_ms_by_layer: Sequence[float] | None = None,
        *,
        pcie_bw_gbps: float = 16.0,
    ) -> tuple[float, ...]:
        """Measure actual ``NativeIoDaemon`` random SuperPage bandwidth and set ``R_target[L]``.

        Uses non-contiguous strided offsets (>= 128 KiB apart) so ``NativeIoDaemon`` cannot
        coalesce the probe into 2 sequential 64 KiB reads.
        """
        torch = require_torch(capability="sealkv")
        measured_bw_bytes_s = 2.0e9
        if self._device.type == "cuda" and self._daemon.cmds_host_ptr != 0:
            n_probe = min(16, self._slots_per_bank)
            self.wake()
            # Stride >= 128 KiB (exceeds kCoalesceMaxBytes = 64 KiB) to prevent coalescing!
            stride = max(128 * 1024, 16 * self._superpage_bytes)
            usable_pages = max(1, self._arena_total_bytes // self._superpage_bytes)
            stride_pages = max(2, stride // self._superpage_bytes)
            cmd_addr = self._daemon.cmd_host_ptr(0)
            ctypes.c_uint32.from_address(cmd_addr + 0).value = n_probe
            ctypes.c_uint32.from_address(cmd_addr + 4).value = self._superpage_bytes
            for i in range(n_probe):
                page_idx = ((i * stride_pages) + (i * 7 + 3)) % usable_pages
                off = page_idx * self._superpage_bytes
                ctypes.c_uint64.from_address(cmd_addr + 8 + i * 8).value = off
                ctypes.c_uint32.from_address(cmd_addr + 8 + 4096 + i * 4).value = i
            stream = int(torch.cuda.current_stream(self._device).cuda_stream)
            restore_crc = self._verify_crc
            if restore_crc:
                self._daemon.set_verify_crc(False)
            try:
                torch.cuda.synchronize(self._device)
                t0 = time.perf_counter()
                iters = 4
                for _ in range(iters):
                    self._daemon.stream_signal_req(0, stream)
                    self._daemon.stream_wait_and_rearm(0, stream)
                torch.cuda.synchronize(self._device)
                elapsed = max(time.perf_counter() - t0, 1e-6)
                measured_bw_bytes_s = (iters * n_probe * self._superpage_bytes) / elapsed
            finally:
                if restore_crc:
                    self._daemon.set_verify_crc(True)

        eff_bw = min(measured_bw_bytes_s, pcie_bw_gbps * 1e9)
        for li in range(self._num_pool_layers):
            t_hide_s = (
                float(t_hide_ms_by_layer[li]) * 1e-3
                if t_hide_ms_by_layer is not None and li < len(t_hide_ms_by_layer)
                else (0.002 if self._schedule.family == "hybrid_gdn" else 0.001)
            )
            r_tgt = max(1, math.floor(0.80 * t_hide_s * eff_bw / self._superpage_bytes))
            self._target_misses[li] = float(min(self._slots_per_bank, r_tgt))
        return tuple(self._target_misses)

    def _ensure_hot_ml_buffers(self, batch: int, num_heads: int) -> tuple[Tensor, Tensor]:
        torch = require_torch(capability="sealkv")
        hm = self._d_hot_m
        hl = self._d_hot_l
        if hm is None or hl is None or hm.shape[0] < batch or hm.shape[1] != num_heads:
            cap_b = max(batch, self._max_batch)
            hm = torch.empty((cap_b, num_heads), dtype=torch.float32, device=self._device)
            hl = torch.empty((cap_b, num_heads), dtype=torch.float32, device=self._device)
            self._d_hot_m = hm
            self._d_hot_l = hl
        return hm[:batch], hl[:batch]

    def _ensure_split_buffers(
        self, batch: int, num_heads: int, num_splits: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        torch = require_torch(capability="sealkv")
        head_dim = self._spec.head_dim
        so = self._d_split_scratch
        sm = self._d_split_m
        sl = self._d_split_l
        if (
            so is None
            or sm is None
            or sl is None
            or so.shape[0] < batch
            or so.shape[1] != num_heads
            or so.shape[2] < num_splits
        ):
            cap_b = max(batch, self._max_batch)
            cap_s = max(num_splits, 8)
            so = torch.empty(
                (cap_b, num_heads, cap_s, head_dim), dtype=torch.float32, device=self._device
            )
            sm = torch.empty((cap_b, num_heads, cap_s), dtype=torch.float32, device=self._device)
            sl = torch.empty((cap_b, num_heads, cap_s), dtype=torch.float32, device=self._device)
            self._d_split_scratch = so
            self._d_split_m = sm
            self._d_split_l = sl
        return (
            so[:batch, :, :num_splits],
            sm[:batch, :, :num_splits],
            sl[:batch, :, :num_splits],
        )

    def emit_lookahead(
        self,
        pool_idx: int,
        q_est_pre: Tensor,
        index_block_table: Tensor,
        hbm_block_table: Tensor,
        kv_lengths: Tensor,
        *,
        cos_sin_cache: Tensor | None = None,
        positions: Tensor | None = None,
        req_slots: Tensor | None = None,
        is_resident_override: Tensor | None = None,
        top_k: int | None = None,
    ) -> None:
        """Layer ``L - d`` zero-sync lookahead: blend, pre-RHT norms, tiled Sphere, UVA cmd."""
        torch = require_torch(capability="sealkv")
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        batch = int(q_est_pre.shape[0])
        width = int(index_block_table.shape[1])
        if batch <= 0 or width <= 0:
            return
        k_top = min(self._top_k_blocks if top_k is None else top_k, self._sel_cap)

        # Collapse query heads to idx_heads if caller passed [batch, num_heads, head_dim]
        if q_est_pre.shape[1] != self._idx_heads:
            if self._idx_heads == 1:
                q_est = q_est_pre.mean(dim=1, keepdim=True)
            else:
                group = q_est_pre.shape[1] // self._idx_heads
                q_est = q_est_pre.view(batch, self._idx_heads, group, -1).mean(dim=2)
        else:
            q_est = q_est_pre
        self.d_q_est_pre[pool_idx, :batch].copy_(q_est.to(torch.float32))

        buf = self._pool.buffers(pool_idx)
        idx_c = self._pool.index_centroids_q4
        idx_m = self._pool.index_meta_fp16
        if idx_c is None or idx_m is None:
            raise RuntimeError("Persistent SphereIndex is not enabled on SealKVPool")

        # 1. Pre-RoPE temporal blending + optional RoPE(pos_t) + exact pre-RHT norms + RHT
        q_rot = self.d_q_rot[pool_idx, :batch]
        q_rn = self._d_q_rope_norm[pool_idx, :batch]
        q_nn = self._d_q_nope_norm[pool_idx, :batch]
        cuda_kernels.flashcore_query_blend_rht(
            self.d_q_est_pre[pool_idx, :batch],
            self.d_q_prev[pool_idx],
            self.d_gamma[pool_idx : pool_idx + 1],
            buf.signs,
            q_rot,
            cos_sin_cache=cos_sin_cache,
            positions=positions,
            req_slots=req_slots,
            q_rope_norm_out=q_rn,
            q_nope_norm_out=q_nn,
            rotary_dim=self._rope_dim,
        )

        # 2. Read-only residency mask (from HBM block_table or caller override)
        res_view = self._d_is_resident[pool_idx, :batch, :width]
        if is_resident_override is not None:
            res_view.copy_(is_resident_override.to(torch.uint8))
        else:
            res_view.copy_((hbm_block_table < 0).to(torch.uint8))

        # 3. 2-Stage Tiled Radix Sphere Top-K with scale-normalized Adaptive Cache Bonus
        sel_log = self._d_selected_logical[pool_idx, :batch]
        sel_cnt = self._d_selected_counts[pool_idx, :batch]
        kv_num_blks = self._d_kv_num_blocks[:batch]
        torch.div(kv_lengths + 15, 16, rounding_mode="floor", out=kv_num_blks)
        cuda_kernels.sphere_select_tiled(
            q_rot,
            idx_c[pool_idx],
            idx_m[pool_idx],
            index_block_table,
            kv_num_blks,
            self._d_sphere_scratch_scores,
            self._d_sphere_scratch_idx,
            sel_log,
            sel_cnt,
            top_k=k_top,
            sink_blocks=self._spec.sink_blocks,
            local_blocks=self._spec.window_blocks,
            rope_dim=self._rope_dim,
            cofetch=True,
            beta=self._beta_sphere,
            tau_max=self._tau_max,
            is_resident=res_view,
            d_alpha=self.d_alpha[pool_idx : pool_idx + 1],
            q_rope_norm=q_rn,
            q_nope_norm=q_nn,
        )

        # 4. Write fixed UVA AyakaLayerReadCmd[pool_idx] & full U_L = R_HBM U P_UVA candidate set
        cuda_kernels.flashcore_emit_read_cmd(
            sel_log,
            sel_cnt,
            index_block_table,
            hbm_block_table,
            self.d_index_to_arena_off[pool_idx],
            self._daemon.cmd_dev_ptr(pool_idx),
            self._d_cand_logical[pool_idx, :batch],
            self._d_cand_index_ids[pool_idx, :batch],
            self._d_cand_phys_or_slot[pool_idx, :batch],
            self._d_cand_is_uva[pool_idx, :batch],
            self._d_cand_counts[pool_idx, :batch],
            is_resident=res_view,
            d_issued_misses_out=self.d_issued_misses[pool_idx : pool_idx + 1],
            bank_slot_base=self.bank_slot_base(pool_idx),
            bank_slot_cap=self._slots_per_bank,
            superpage_bytes=self._superpage_bytes,
        )

        # 5. Signal NativeIoDaemon via CUDA-Graph-safe stream write32 (req_flag = 1)
        stream_ptr = int(torch.cuda.current_stream(self._device).cuda_stream)
        self._daemon.stream_signal_req(pool_idx, stream_ptr)

    def attend_layer(
        self,
        pool_idx: int,
        q_post_rope: Tensor,
        hbm_block_table: Tensor,
        kv_lengths: Tensor,
        out: Tensor,
        *,
        scale: float,
        q_pre_rope: Tensor | None = None,
        req_slots: Tensor | None = None,
        req_key_hi: Tensor | None = None,
        top_k: int | None = None,
        window: int | None = None,
        sinks: Tensor | None = None,
        num_splits: int = 1,
        update_pure_cache: bool = False,
    ) -> None:
        """Layer ``L`` zero-sync decode: wait doorbell, reselect (alpha=0), Hot+Cold merge, PI."""
        torch = require_torch(capability="sealkv")
        from ayaka.memory.pure_cache import PURE_CACHE_ADMIT_GHOST_BYPASS
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        batch, num_heads, _head_dim = q_post_rope.shape
        width = int(hbm_block_table.shape[1])
        k_top = min(self._top_k_blocks if top_k is None else top_k, self._max_cands)

        # 1. Wait for NativeIoDaemon done_flag == 1 (0% SM spin) and re-arm to 0
        cur_stream = torch.cuda.current_stream(self._device)
        stream_ptr = int(cur_stream.cuda_stream)
        self._daemon.stream_wait_and_rearm(pool_idx, stream_ptr)
        capturing = bool(torch.cuda.is_current_stream_capturing())
        if self._verify_crc and not capturing:
            # In eager mode with CRC verification enabled, fail fast before corrupt cold pages
            # can enter attention or be promoted back into HBM cache.
            cur_stream.synchronize()
            err = self._daemon.doorbell_error_code(pool_idx)
            if err != 0:
                raise RuntimeError(
                    f"FlashCore live NVMe read failed on layer {pool_idx} (error_code={err})"
                )

        # 2. Rotate real post-RoPE query + exact pre-RHT subspace norms for In-Cache Reselection
        if num_heads != self._idx_heads:
            if self._idx_heads == 1:
                q_real_idx = q_post_rope.mean(dim=1, keepdim=True)
            else:
                group = num_heads // self._idx_heads
                q_real_idx = q_post_rope.view(batch, self._idx_heads, group, -1).mean(dim=2)
        else:
            q_real_idx = q_post_rope

        buf = self._pool.buffers(pool_idx)
        idx_c = self._pool.index_centroids_q4
        idx_m = self._pool.index_meta_fp16
        if idx_c is None or idx_m is None:
            raise RuntimeError("Persistent SphereIndex is not enabled on SealKVPool")

        q_real_rot = self.d_q_rot[pool_idx, :batch]
        q_rn = self._d_q_rope_norm[pool_idx, :batch]
        q_nn = self._d_q_nope_norm[pool_idx, :batch]
        cuda_kernels.flashcore_query_blend_rht(
            q_real_idx.contiguous(),
            None,
            None,
            buf.signs,
            q_real_rot,
            q_rope_norm_out=q_rn,
            q_nope_norm_out=q_nn,
            rotary_dim=self._rope_dim,
        )

        # Keep raw Sink/Window blocks (>0) intact; zero sealed slots so reselection fills winners
        hot_table = self._d_hot_table_out[pool_idx, :batch, :width]
        hot_table.copy_(hbm_block_table.clamp_min(0))
        cold_slots = self._d_cold_slots[pool_idx, :batch]
        cold_counts = self._d_cold_counts[pool_idx, :batch]
        promo_logical = self._d_promo_logical[pool_idx, :batch]
        promo_slots = self._d_promo_slots[pool_idx, :batch]
        promo_counts = self._d_promo_counts[pool_idx, :batch]

        cuda_kernels.sphere_reselect_in_cache(
            q_real_rot,
            idx_c[pool_idx],
            idx_m[pool_idx],
            self._d_cand_logical[pool_idx, :batch],
            self._d_cand_index_ids[pool_idx, :batch],
            self._d_cand_phys_or_slot[pool_idx, :batch],
            self._d_cand_is_uva[pool_idx, :batch],
            self._d_cand_counts[pool_idx, :batch],
            cold_slots,
            cold_counts,
            top_k=k_top,
            rope_dim=self._rope_dim,
            beta=self._beta_sphere,
            hot_table_out=hot_table,
            promo_logical_out=promo_logical,
            promo_slots_out=promo_slots,
            promo_counts_out=promo_counts,
            d_survived_out=self.d_survived[pool_idx : pool_idx + 1],
            q_rope_norm=q_rn,
            q_nope_norm=q_nn,
        )
        if self._verify_crc and capturing:
            # Under CUDA graph capture/replay, zero cold_counts and promo_counts on-device if
            # the daemon flagged a CRC or I/O error so corrupt pages are neither read nor cached.
            cuda_kernels.flashcore_guard_io_error(
                self._daemon.error_code_dev_ptr(pool_idx),
                cold_counts,
                promo_counts,
            )

        # 3. Hot/Warm HBM Attention exporting exact (out_m, out_l)
        hot_m, hot_l = self._ensure_hot_ml_buffers(batch, num_heads)
        split_o, split_m, split_l = self._ensure_split_buffers(batch, num_heads, max(1, num_splits))
        cuda_kernels.sealkv_paged_decode_splitkv(
            q_post_rope.contiguous(),
            buf.raw_k,
            buf.raw_v,
            buf.sealed_k,
            buf.sealed_v,
            buf.signs,
            hot_table,
            kv_lengths,
            out,
            raw_layout=buf.layout,
            k_bits=self._spec.native_format(buf.k_bits),
            v_bits=self._spec.native_format(buf.v_bits),
            scale=scale,
            window=window,
            sinks=sinks,
            num_splits=max(1, num_splits),
            partial_o=split_o,
            partial_m=split_m,
            partial_l=split_l,
            out_m=hot_m,
            out_l=hot_l,
        )

        # 4. Cold UVA SMEM Attention v2: in-place exact merge (<1 us fast-exit on 0 misses)
        ring_slab = self._ring.buffer.view(-1, self._superpage_bytes)
        cuda_kernels.sealkv_cold_smem_attention_v2(
            q_post_rope.contiguous(),
            ring_slab,
            cold_slots,
            cold_counts,
            buf.signs,
            out,
            num_kv_heads=self._spec.num_kv_heads,
            superpage_bytes=self._superpage_bytes,
            k_format=self._spec.native_format(buf.k_bits),
            v_format=self._spec.native_format(buf.v_bits),
            scale=scale,
            hot_o=out,
            hot_m=hot_m,
            hot_l=hot_l,
            out_m=hot_m,
            out_l=hot_l,
            slab_dev_ptr=self._ring.device_ptr,
        )

        # 5. Update online EMA gamma_L and Scale-Normalized PI alpha_L on GPU (0 host sync)
        q_real_pre_idx: Tensor | None = None
        if q_pre_rope is not None:
            if q_pre_rope.shape[1] != self._idx_heads:
                if self._idx_heads == 1:
                    q_real_pre_idx = q_pre_rope.mean(dim=1, keepdim=True).contiguous()
                else:
                    group = q_pre_rope.shape[1] // self._idx_heads
                    q_real_pre_idx = (
                        q_pre_rope.view(batch, self._idx_heads, group, -1).mean(dim=2).contiguous()
                    )
            else:
                q_real_pre_idx = q_pre_rope.contiguous()

        cuda_kernels.flashcore_update_controllers(
            q_real_pre_idx,
            self.d_q_est_pre[pool_idx, :batch],
            self.d_q_prev[pool_idx],
            self.d_gamma[pool_idx : pool_idx + 1],
            self.d_alpha[pool_idx : pool_idx + 1],
            self.d_integral[pool_idx : pool_idx + 1],
            self.d_issued_misses[pool_idx : pool_idx + 1],
            self.d_survived[pool_idx : pool_idx + 1],
            req_slots=req_slots,
            d_reselect_swaps_total=self.d_reselect_swaps_total[pool_idx : pool_idx + 1],
            target_misses=self._target_misses[pool_idx],
            tau_max=self._tau_max,
        )

        # 6. Optional CMS Ghost-Bypass PureCache update + async H2D unpack on _promote_stream
        if update_pure_cache:
            # Mix (req_key_hi << 24) | (logical_blk & 0xFFFFFF) to prevent cross-request collisions
            n_keys = batch * self._max_cands
            keys_flat = self._d_promo_keys[pool_idx, :n_keys].view(batch, self._max_cands)
            if req_key_hi is not None:
                hi = (req_key_hi[:batch].to(torch.int64) & 0xFFFFFFFF).unsqueeze(1) << 24
            else:
                hi = torch.arange(batch, dtype=torch.int64, device=self._device).unsqueeze(1) << 24
            keys_flat.copy_(hi | (promo_logical.to(torch.int64) & 0xFFFFFF))
            step_res = self._caches[pool_idx].step(
                keys_flat.reshape(-1),
                admit_policy=PURE_CACHE_ADMIT_GHOST_BYPASS,
            )
            admit_slots = step_res.slots
            if self._promote_stream is not None and self._promote_event is not None:
                cur_stream = torch.cuda.current_stream(self._device)
                self._promote_event.record(cur_stream)
                self._promote_stream.wait_event(self._promote_event)
                with torch.cuda.stream(self._promote_stream):
                    cuda_kernels.flashcore_promote_uva_slots(
                        ring_slab,
                        promo_slots,
                        admit_slots.view(batch, self._max_cands),
                        promo_counts,
                        buf.sealed_k,
                        buf.sealed_v,
                        superpage_bytes=self._superpage_bytes,
                        total_ring_slots=self._total_ring_slots,
                        slab_dev_ptr=self._ring.device_ptr,
                    )

    def make_layer_end_hook(
        self,
        *,
        q_estimator_for_layer: Callable[[int, Tensor, Tensor | None], Tensor | None],
        block_tables_provider: Callable[[int], tuple[Tensor, Tensor, Tensor] | None],
        cos_sin_cache_for_layer: Callable[[int], Tensor | None] | None = None,
        cos_sin_cache: Tensor | None = None,
        positions_provider: Callable[[], Tensor | None] | None = None,
        req_slots_provider: Callable[[], Tensor | None] | None = None,
    ) -> Callable[[int, Tensor, Tensor | None], None]:
        """Return a ``ForwardContext.on_layer_end`` callback for lookahead at ``L - d``."""
        trig_map = self._schedule.trigger_to_target
        pool_map = self._schedule.layer_to_pool_idx

        def _hook(layer_id: int, x: Tensor, residual: Tensor | None) -> None:
            target = trig_map.get(layer_id)
            if target is None:
                return
            pool_idx = pool_map.get(target)
            if pool_idx is None:
                return
            tables = block_tables_provider(target)
            if tables is None:
                return
            q_est = q_estimator_for_layer(target, x, residual)
            if q_est is None:
                return
            idx_bt, hbm_bt, kv_lens = tables
            pos = positions_provider() if positions_provider is not None else None
            rslots = req_slots_provider() if req_slots_provider is not None else None
            cs = (
                cos_sin_cache_for_layer(target)
                if cos_sin_cache_for_layer is not None
                else cos_sin_cache
            )
            self.emit_lookahead(
                pool_idx,
                q_est,
                idx_bt,
                hbm_bt,
                kv_lens,
                cos_sin_cache=cs,
                positions=pos,
                req_slots=rslots,
            )

        return _hook

    def check_io_errors(self) -> None:
        """Raise ``RuntimeError`` if any paged layer doorbell recorded a live I/O or CRC error.

        Intended for callers that run :meth:`attend_layer` inside a CUDA graph (where eager host
        synchronization is disallowed): invoke after step/graph synchronization to fail fast.
        """
        for lid in self._schedule.paged_layers:
            pool_idx = self._schedule.layer_to_pool_idx[lid]
            err = self._daemon.doorbell_error_code(pool_idx)
            if err != 0:
                raise RuntimeError(
                    f"FlashCore live NVMe read failed on layer {pool_idx} (error_code={err})"
                )

    def stats(self) -> FlashCoreStats:
        """Return live pager, controller, and native I/O daemon telemetry."""
        paged_pool_indices = tuple(
            self._schedule.layer_to_pool_idx[lid] for lid in self._schedule.paged_layers
        )
        indices = paged_pool_indices if paged_pool_indices else tuple(range(self._num_pool_layers))
        return FlashCoreStats(
            family=self._schedule.family,
            num_paged_layers=self._num_paged,
            lookahead=self._schedule.lookahead,
            num_banks=self._schedule.num_banks,
            superpage_bytes=self._superpage_bytes,
            ring_total_bytes=self._ring.total_bytes,
            used_hugepages=self._ring.used_hugepages,
            io_backend=self._daemon.backend,
            total_spilled_blocks=self._total_spilled_blocks,
            dedup_skipped_spills=self._dedup_skipped_spills,
            reselect_swaps_total=int(self.d_reselect_swaps_total.sum().item()),
            daemon_stats=self._daemon.stats(),
            alpha_by_layer=tuple(float(self.d_alpha[i].item()) for i in indices),
            gamma_by_layer=tuple(float(self.d_gamma[i].item()) for i in indices),
            target_misses_by_layer=tuple(self._target_misses[i] for i in indices),
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self._daemon.drain_bg_writes(timeout_ms=2000)
        with contextlib.suppress(Exception):
            self._daemon.close()
        for cache in self._caches:
            with contextlib.suppress(Exception):
                cache.close()
        with contextlib.suppress(Exception):
            self._ring.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()
