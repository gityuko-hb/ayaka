"""3-region VRAM SealKV lifecycle manager with Sink/Sealed prefix reuse and RDMA handoff.

Coordinates two :class:`~ayaka.kvcache.blocks.BlockPool` ledgers (hot raw Sink/Window blocks and
cold compressed Sealed Middle blocks) with :class:`~ayaka.kvcache.sealkv.SealKVPool` and
:class:`~ayaka.kvcache.prefix.HashPrefixCache`:

- **Sink blocks** (``0 <= blk_idx < sink_blocks``): allocated from ``raw_pool`` and registered
  under ``tier:sink:raw`` digests so requests share raw Sink blocks cleanly.
- **Sealed Middle blocks** (``sink_blocks <= blk_idx < num_full_blocks - window_blocks``):
  sealed in-place on VRAM via fused BMS+RHT kernels, registered under ``tier:sealed:<codec>``
  digests in ``sealed_pool``, and their original raw blocks are **freed immediately** back to
  ``raw_pool`` (delivering real 3.6x-6.6x VRAM savings).
- **Recent Window blocks** (last ``window_blocks`` + partial tail): kept raw in ``raw_pool``
  until they age past the window, never blocking decode on the latest token.
- **Zero-re-encode RDMA export/import**: packs a request's sealed middle blocks directly on GPU
  into 4 KiB-aligned slabs for P->D disaggregated transfer.

Importing this module does not import torch.
"""

from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from ayaka.core.errors import CapacityError, UnsupportedFeatureError
from ayaka.core.types import KVLayoutKind
from ayaka.kvcache.blocks import BlockPool
from ayaka.kvcache.prefix.hash_cache import HashPrefixCache
from ayaka.kvcache.prefix.hashing import ChainRoot
from ayaka.kvcache.sealkv import (
    SEALKV_BLOCK_SIZE,
    RdmaSlabDescriptor,
    SealKVPool,
    SealKVSpec,
    SealKVUnsealPlan,
    sealkv_cold_smem_attention,
    sealkv_record_bytes,
    sealkv_unseal_reference,
)
from ayaka.kvcache.sealkv_tiered_memory import (
    SEALKV_TIERED_GROUP_BLOCKS,
    SEALKV_TIERED_GROUP_TOKENS,
)
from ayaka.ops.sealkv_tiered import (
    PartialAttentionState,
    empty_partial,
    finalize_partial,
    merge_partials_fp32,
)
from ayaka.utils.math_utils import div_ceil
from ayaka.utils.torch_utils import require_torch

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch import Tensor

    from ayaka.configs.model import DualChunkAttentionConfig
    from ayaka.kvcache.disk_prefix import DiskPrefix
    from ayaka.kvcache.flashcore import FlashCorePager
    from ayaka.kvcache.host_store import HostKVStore
    from ayaka.kvcache.io_link import ArenaSealLog
    from ayaka.kvcache.lookahead_index import LookaheadCentroidIndex
    from ayaka.kvcache.sealkv_groups import GroupDirectory
    from ayaka.kvcache.sealkv_host_tier import ActiveColdSlabStore
    from ayaka.kvcache.sealkv_index import (
        GroupIndexPool,
        GuardPolicy,
        ReadMode,
        TieredSealKVExecutor,
    )
    from ayaka.kvcache.storage.pool import KVPool
    from ayaka.memory.pinned_ring import ZeroBouncePinnedRing

__all__ = [
    "SealKVAdmitResult",
    "SealKVGraphBuffers",
    "SealKVManagerStats",
    "SealKVPromoteResult",
    "SealKVSessionManager",
    "SealKVStepAdapter",
    "SealKVTierStats",
]


@dataclass(frozen=True, slots=True)
class SealKVPromoteResult:
    """Outcome of promoting a SealKV prefix snapshot or raw sink."""

    num_blocks: int
    ram_promoted: int
    disk_promoted: int
    snapshot_hit: bool
    ram_bytes: int = 0
    disk_bytes: int = 0
    cost_gate_skipped: bool = False


@dataclass(slots=True)
class _HostSealedEntry:
    """Buffered sealed middle block in host RAM, with optional CUDA D2H completion event."""

    data: bytes | Tensor
    event: Any
    size: int

    def wait(self) -> None:
        if self.event is not None:
            self.event.synchronize()
            self.event = None

    def release(self) -> None:
        self.wait()


_SEAL_SNAP_MAGIC: Final[bytes] = b"AYSNAP01"
_SEAL_SNAP_HDR: Final = struct.Struct("<8sIIII")
_MAX_INMEM_SNAPSHOTS: Final[int] = 64


def _mid_key(digest: bytes) -> bytes:
    return hashlib.blake2b(b"sv-mid:" + digest, digest_size=16).digest()


def _win_key(tail_digest: bytes, block_idx: int) -> bytes:
    return hashlib.blake2b(
        b"sv-win:" + tail_digest + struct.pack("<I", block_idx), digest_size=16
    ).digest()


def _snap_key(tail_digest: bytes, chunk_tokens: int, num_blocks: int) -> bytes:
    return hashlib.blake2b(
        b"sv-snap-v1:" + tail_digest + struct.pack("<II", chunk_tokens, num_blocks),
        digest_size=16,
    ).digest()


@dataclass(frozen=True, slots=True)
class _SealKVSnapshot:
    """Complete append-only SealKV boundary: raw sink + sealed middle + raw window."""

    num_blocks: int
    sink_count: int
    middle_end: int
    chunk_tokens: int
    digests: tuple[bytes, ...]

    @property
    def tail_digest(self) -> bytes:
        return self.digests[-1]

    def pack(self) -> bytes:
        hdr = _SEAL_SNAP_HDR.pack(
            _SEAL_SNAP_MAGIC,
            self.num_blocks,
            self.sink_count,
            self.middle_end,
            self.chunk_tokens,
        )
        return hdr + b"".join(self.digests)

    @classmethod
    def unpack(cls, raw: bytes) -> _SealKVSnapshot | None:
        if len(raw) < _SEAL_SNAP_HDR.size:
            return None
        magic, num_blocks, sink_count, middle_end, chunk_tokens = _SEAL_SNAP_HDR.unpack_from(raw)
        if magic != _SEAL_SNAP_MAGIC or num_blocks <= 0:
            return None
        if sink_count > middle_end or middle_end > num_blocks:
            return None
        expected_len = _SEAL_SNAP_HDR.size + num_blocks * 16
        if len(raw) != expected_len:
            return None
        off = _SEAL_SNAP_HDR.size
        digests = tuple(raw[off + i * 16 : off + (i + 1) * 16] for i in range(num_blocks))
        return cls(
            num_blocks=num_blocks,
            sink_count=sink_count,
            middle_end=middle_end,
            chunk_tokens=chunk_tokens,
            digests=digests,
        )


@dataclass(frozen=True, slots=True)
class SealKVAdmitResult:
    """Outcome of admitting a request into :class:`SealKVSessionManager`."""

    request_id: str
    matched_tokens: int
    matched_sink_blocks: int
    matched_sealed_blocks: int
    allocated_raw_blocks: int
    signed_block_table: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SealKVManagerStats:
    """Live dual-tier VRAM ledger occupancy and prefix-reuse statistics."""

    num_requests: int
    raw_used_blocks: int
    raw_free_blocks: int
    sealed_used_blocks: int
    sealed_free_blocks: int
    total_sealed_transitions: int
    prefix_sink_hits: int
    prefix_sealed_hits: int


@dataclass(frozen=True, slots=True)
class SealKVTierStats:
    """Live residency and guard telemetry for opt-in SealKV Tiered two-tier host offload."""

    active: bool
    groups_live: int
    groups_retiring: int
    groups_free: int
    groups_published_total: int
    groups_retired_total: int
    groups_prefix_hits: int
    groups_requested_total: int
    groups_read_total: int
    guard_escalations_total: int
    guard_full_fallbacks_total: int
    h2d_bytes_total: int
    d2h_bytes_total: int
    host_cold_bytes_used: int
    gpu_index_bytes: int


def _empty_cold_groups() -> list[tuple[int, int, int, int, int, int]]:
    return []


@dataclass(slots=True)
class _SealKVTierState:
    """Attached SealKV Tiered host-RAM slab store, resident GPU index, and executor state."""

    directory: GroupDirectory
    host_store: ActiveColdSlabStore
    index_pool: GroupIndexPool
    executor: TieredSealKVExecutor
    group_budget: int
    read_mode: ReadMode
    guard_policy: GuardPolicy
    guard_eps: float
    dca: DualChunkAttentionConfig | None = None
    fwd_counter: int = 0
    groups_requested_total: int = 0
    groups_read_total: int = 0
    guard_escalations_total: int = 0
    guard_full_fallbacks_total: int = 0


@dataclass(slots=True)
class _RequestLedger:
    token_ids: list[int]
    salt: str | None
    signed_blocks: list[int]  # >0 raw_pool id, <0 -sealed_pool id, 0 evicted/offloaded
    registered_blocks: set[int]  # logical block indices already registered in prefix pool
    persistent_blocks: list[int] = field(default_factory=list[int])  # <0 -persistent_id (NVMe+HBM)
    computed_tokens: int = 0
    cache_sink: bool = True
    scheduled: bool = False
    chunk_spans: list[tuple[int, int]] = field(default_factory=list[tuple[int, int]])
    # Each entry: (group_idx, slot, version, token_start, token_count, dca_chunk_id)
    cold_groups: list[tuple[int, int, int, int, int, int]] = field(
        default_factory=_empty_cold_groups
    )


def _split_moe_chunk(start: int, end: int, chunk_size: int) -> list[tuple[int, int]]:
    """Split ``[start, end)`` into ``chunk_size`` pieces only when exceeding ``chunk_size``."""
    if end <= start:
        return []
    if chunk_size <= 0 or (end - start) <= chunk_size:
        return [(start, end)]
    spans: list[tuple[int, int]] = []
    cur = start
    if cur % chunk_size != 0:
        first_end = min(end, ((cur // chunk_size) + 1) * chunk_size)
        spans.append((cur, first_end))
        cur = first_end
    while cur < end:
        nxt = min(end, cur + chunk_size)
        spans.append((cur, nxt))
        cur = nxt
    return spans


@dataclass(slots=True)
class SealKVGraphBuffers:
    """Fixed-address GPU + 2-slot double-buffered pinned host staging for CUDA-Graph SealKV."""

    max_batch: int
    max_blocks: int
    block_table: Tensor
    index_block_table: Tensor
    kv_lengths: Tensor
    req_of_row: Tensor
    row_positions: Tensor
    slot_mapping: Tensor
    host_block_table: Tensor
    host_index_block_table: Tensor
    host_kv_lengths: Tensor
    host_row_positions: Tensor
    host_slot_mapping: Tensor
    _host_block_table_alt: Tensor
    _host_index_block_table_alt: Tensor
    _host_kv_lengths_alt: Tensor
    _host_row_positions_alt: Tensor
    _host_slot_mapping_alt: Tensor

    @classmethod
    def allocate(
        cls,
        *,
        max_batch: int,
        max_blocks: int,
        device: object,
    ) -> SealKVGraphBuffers:
        torch = require_torch(capability="sealkv")
        dev = torch.device(str(device))
        pin = dev.type == "cuda"
        return cls(
            max_batch=max_batch,
            max_blocks=max_blocks,
            block_table=torch.zeros((max_batch, max_blocks), dtype=torch.int32, device=dev),
            index_block_table=torch.zeros((max_batch, max_blocks), dtype=torch.int32, device=dev),
            kv_lengths=torch.ones((max_batch,), dtype=torch.int32, device=dev),
            req_of_row=torch.arange(max_batch, dtype=torch.int32, device=dev),
            row_positions=torch.zeros((max_batch,), dtype=torch.int32, device=dev),
            slot_mapping=torch.full((max_batch,), -1, dtype=torch.int64, device=dev),
            host_block_table=torch.zeros(
                (max_batch, max_blocks), dtype=torch.int32, pin_memory=pin
            ),
            host_index_block_table=torch.zeros(
                (max_batch, max_blocks), dtype=torch.int32, pin_memory=pin
            ),
            host_kv_lengths=torch.ones((max_batch,), dtype=torch.int32, pin_memory=pin),
            host_row_positions=torch.zeros((max_batch,), dtype=torch.int32, pin_memory=pin),
            host_slot_mapping=torch.full((max_batch,), -1, dtype=torch.int64, pin_memory=pin),
            _host_block_table_alt=torch.zeros(
                (max_batch, max_blocks), dtype=torch.int32, pin_memory=pin
            ),
            _host_index_block_table_alt=torch.zeros(
                (max_batch, max_blocks), dtype=torch.int32, pin_memory=pin
            ),
            _host_kv_lengths_alt=torch.ones((max_batch,), dtype=torch.int32, pin_memory=pin),
            _host_row_positions_alt=torch.zeros((max_batch,), dtype=torch.int32, pin_memory=pin),
            _host_slot_mapping_alt=torch.full((max_batch,), -1, dtype=torch.int64, pin_memory=pin),
        )

    def host_staging_slot(self, slot: int) -> tuple[Tensor, Tensor, Tensor]:
        """Return pinned host ``(block_table, kv_lengths, row_positions)`` for ``slot & 1``."""
        if (slot & 1) == 0:
            return self.host_block_table, self.host_kv_lengths, self.host_row_positions
        return self._host_block_table_alt, self._host_kv_lengths_alt, self._host_row_positions_alt

    def host_index_block_table_slot(self, slot: int) -> Tensor:
        """Return pinned host ``index_block_table`` buffer for ``slot & 1``."""
        return self.host_index_block_table if (slot & 1) == 0 else self._host_index_block_table_alt

    def host_slot_mapping_slot(self, slot: int) -> Tensor:
        """Return pinned host ``slot_mapping`` buffer for ``slot & 1``."""
        return self.host_slot_mapping if (slot & 1) == 0 else self._host_slot_mapping_alt

    def reset_for_capture(self, bucket: int) -> None:
        self.block_table[:bucket].zero_()
        self.index_block_table[:bucket].zero_()
        self.kv_lengths[:bucket].fill_(1)
        self.row_positions[:bucket].zero_()
        self.slot_mapping[:bucket].fill_(-1)


def _allocate_blocks(pool: BlockPool, count: int, kind: str) -> list[int]:
    """Atomically allocate ``count`` blocks from ``pool`` without evicting on shortfall."""
    if count <= 0:
        return []
    if count > pool.free_count:
        raise CapacityError(f"no free {kind} block")
    allocated: list[int] = []
    try:
        for _ in range(count):
            allocated.append(pool.allocate())
    except BaseException:
        for block_id in allocated:
            pool.free(block_id)
        raise
    return allocated


class SealKVSessionManager:
    """Dual-tier paged block manager for VRAM-resident SealKV + Sink/Sealed prefix caching."""

    def __init__(
        self,
        pool: SealKVPool,
        *,
        model_id: str,
        enable_prefix_cache: bool = True,
        arena_log: ArenaSealLog | None = None,
        pinned_ring: ZeroBouncePinnedRing | None = None,
        centroid_index: LookaheadCentroidIndex | None = None,
        flashcore_pager: FlashCorePager | None = None,
        auto_spill_to_arena: bool = False,
        moe_chunk_tokens: int = 0,
    ) -> None:
        self._pool = pool
        self._spec: SealKVSpec = pool.spec
        self._arena_log = arena_log
        self._pinned_ring = pinned_ring
        self._flashcore_pager = flashcore_pager
        self._auto_spill_to_arena = bool(auto_spill_to_arena)
        if centroid_index is not None:
            self._pool.attach_centroid_index(centroid_index)
        if self._arena_log is not None and self._pinned_ring is not None:
            self._arena_log.register_pinned_ring(self._pinned_ring)
        # BlockPool includes padding block 0 (usable IDs are 1..num_blocks-1)
        self._raw_blocks = BlockPool(pool.num_raw_blocks)
        self._sealed_blocks = BlockPool(pool.num_sealed_blocks)
        self._persistent_blocks: BlockPool | None = (
            BlockPool(flashcore_pager.max_persistent_blocks)
            if flashcore_pager is not None
            else None
        )
        self._sealed_to_persistent: dict[int, int] = {}
        self._spilled_persistent_ids: set[int] = set()
        self._evicted_to_nvme_count: int = 0
        self._prefix: HashPrefixCache | None = (
            HashPrefixCache(
                ChainRoot(
                    model_id=model_id,
                    dtype=self._spec.dtype.label,
                    codec=f"{self._spec.codec}/{pool.fingerprint}",
                    block_size=SEALKV_BLOCK_SIZE,
                    sink_blocks=self._spec.sink_blocks,
                    sealkv_seed=self._spec.seed,
                ),
                moe_chunk_tokens=moe_chunk_tokens,
            )
            if enable_prefix_cache
            else None
        )
        self._requests: dict[str, _RequestLedger] = {}
        self._pending: dict[str, tuple[list[int], str | None]] = {}
        self._sealed_transitions = 0
        self._prefix_sink_hits = 0
        self._prefix_sealed_hits = 0
        self._snapshot_hits = 0
        self._host: tuple[HostKVStore, KVPool] | None = None
        # Bounded host-RAM LRU for evicted sealed middle blocks when host tier is active.
        self._host_sealed: OrderedDict[bytes, _HostSealedEntry] = OrderedDict()
        self._host_sealed_bytes = 0
        self._host_sealed_cap_bytes = 0
        self._snapshots: OrderedDict[bytes, _SealKVSnapshot] = OrderedDict()
        self._window_aliases: OrderedDict[bytes, bytes] = OrderedDict()
        self._raw_block_bytes_cache: int | None = None
        self._sealed_block_bytes_cache: int | None = None
        self._tiered: _SealKVTierState | None = None

    def attach_tiered(
        self,
        *,
        directory: GroupDirectory,
        host_store: ActiveColdSlabStore,
        index_pool: GroupIndexPool,
        group_budget: int = 64,
        read_mode: ReadMode = "guard",
        guard_policy: GuardPolicy = "calibrated",
        guard_eps: float = 0.05,
        dca: DualChunkAttentionConfig | None = None,
    ) -> None:
        """Attach opt-in SealKV Tiered two-tier host-RAM cold slabs and resident GPU index."""
        from ayaka.kvcache.sealkv_index import TieredSealKVExecutor

        if dca is not None and dca.chunk_len % SEALKV_TIERED_GROUP_TOKENS:
            raise ValueError("SealKV Tiered requires DCA chunk_len to be a multiple of 128")

        executor = TieredSealKVExecutor(self._spec, host_store, index_pool, self._pool.signs_tensor)
        self._tiered = _SealKVTierState(
            directory=directory,
            host_store=host_store,
            index_pool=index_pool,
            executor=executor,
            group_budget=group_budget,
            read_mode=read_mode,
            guard_policy=guard_policy,
            guard_eps=guard_eps,
            dca=dca,
        )

    @property
    def tiered_active(self) -> bool:
        """Whether opt-in SealKV Tiered two-tier host offload is attached."""
        return self._tiered is not None

    def has_cold_groups(self, request_ids: Sequence[str]) -> bool:
        """Return True if any request in ``request_ids`` currently owns cold host groups."""
        if self._tiered is None:
            return False
        for rid in request_ids:
            req = self._requests.get(rid)
            if req is not None and req.cold_groups:
                return True
        return False

    def request_cold_slots(self, request_id: str) -> tuple[int, ...]:
        """Return the ordered cold host-RAM slot IDs currently owned by ``request_id``."""
        req = self._requests.get(request_id)
        if req is None:
            return ()
        return tuple(entry[1] for entry in req.cold_groups)

    def tiered_stats(self) -> SealKVTierStats:
        """Return live residency and guard telemetry for SealKV Tiered mode."""
        tier = self._tiered
        if tier is None:
            return SealKVTierStats(
                active=False,
                groups_live=0,
                groups_retiring=0,
                groups_free=0,
                groups_published_total=0,
                groups_retired_total=0,
                groups_prefix_hits=0,
                groups_requested_total=0,
                groups_read_total=0,
                guard_escalations_total=0,
                guard_full_fallbacks_total=0,
                h2d_bytes_total=0,
                d2h_bytes_total=0,
                host_cold_bytes_used=0,
                gpu_index_bytes=0,
            )
        dstats = tier.directory.stats()
        hstats = tier.host_store.stats()
        bytes_per_group_all_layers = (
            self._spec.num_layers
            * self._spec.num_kv_heads
            * SEALKV_TIERED_GROUP_BLOCKS
            * (self._spec.k_record_bytes + self._spec.v_record_bytes)
        )
        return SealKVTierStats(
            active=True,
            groups_live=dstats.live_slots,
            groups_retiring=dstats.retiring_slots,
            groups_free=dstats.free_slots,
            groups_published_total=dstats.total_published,
            groups_retired_total=dstats.total_retired,
            groups_prefix_hits=dstats.prefix_hits,
            groups_requested_total=tier.groups_requested_total,
            groups_read_total=tier.groups_read_total,
            guard_escalations_total=tier.guard_escalations_total,
            guard_full_fallbacks_total=tier.guard_full_fallbacks_total,
            h2d_bytes_total=hstats.h2d_bytes_total,
            d2h_bytes_total=hstats.d2h_bytes_total,
            host_cold_bytes_used=dstats.live_slots * bytes_per_group_all_layers,
            gpu_index_bytes=tier.index_pool.nbytes,
        )

    @property
    def pool(self) -> SealKVPool:
        return self._pool

    @property
    def spec(self) -> SealKVSpec:
        return self._spec

    @property
    def prefix_cache(self) -> HashPrefixCache | None:
        return self._prefix

    @property
    def arena_log(self) -> ArenaSealLog | None:
        """Optional L3 Seal-Once BLAKE2b Immutable NVMe Arena Log."""
        return self._arena_log

    @property
    def pinned_ring(self) -> ZeroBouncePinnedRing | None:
        """Optional HugePage ZeroBouncePinnedRing for zero-copy UVA cold attention."""
        return self._pinned_ring

    @property
    def centroid_index(self) -> LookaheadCentroidIndex | None:
        """Optional GPU-resident INT8 block centroid index populated at seal time."""
        return self._pool.centroid_index

    @property
    def flashcore_pager(self) -> FlashCorePager | None:
        """Optional FlashCore v2 zero-GIL NVMe + UVA Tier-2 pager."""
        return self._flashcore_pager

    @property
    def evicted_to_nvme_count(self) -> int:
        """Number of sealed HBM blocks evicted to the FlashCore NVMe Arena."""
        return self._evicted_to_nvme_count

    def evict_sealed_to_nvme(self, count: int) -> int:
        """Evict up to ``count`` spilled HBM sealed blocks to NVMe while preserving their index.

        Each evicted block has its HBM ``signed_blocks`` entry flipped to ``0`` and its HBM
        ``sealed_id`` freed back to ``_sealed_blocks``, while its ``persistent_blocks`` entry
        (``-persistent_id``) remains intact for Persistent SphereIndex and NVMe UVA paging.
        """
        if count <= 0 or self._flashcore_pager is None:
            return 0
        self._flashcore_pager.drain_spills(timeout_ms=5000)

        victims: list[int] = []
        victim_set: set[int] = set()
        for req in self._requests.values():
            for idx, entry in enumerate(req.signed_blocks):
                if entry < 0:
                    sid = -entry
                    if sid in victim_set:
                        continue
                    pid = (
                        -req.persistent_blocks[idx]
                        if idx < len(req.persistent_blocks) and req.persistent_blocks[idx] < 0
                        else sid
                    )
                    if pid in self._spilled_persistent_ids:
                        victims.append(sid)
                        victim_set.add(sid)
                        if len(victims) >= count:
                            break
            if len(victims) >= count:
                break

        if not victims:
            return 0

        for req in self._requests.values():
            for idx, entry in enumerate(req.signed_blocks):
                if entry < 0 and (-entry) in victim_set:
                    sid = -entry
                    req.signed_blocks[idx] = 0
                    self._sealed_blocks.free(sid)

        for sid in victims:
            self._sealed_to_persistent.pop(sid, None)
        self._evicted_to_nvme_count += len(victims)
        return len(victims)

    def close(self) -> None:
        """Release owned FlashCore pager, L3 Arena, and HugePage pinned ring resources."""
        if self._flashcore_pager is not None:
            self._flashcore_pager.close()
            self._flashcore_pager = None
        if self._pinned_ring is not None:
            self._pinned_ring.close()
            self._pinned_ring = None
        if self._arena_log is not None:
            self._arena_log.close()
            self._arena_log = None

    def attend_cold_from_arena(
        self,
        layer_id: int,
        q: Tensor,
        digests: Sequence[bytes],
        *,
        scale: float,
        hot_o: Tensor | None = None,
        hot_m: Tensor | None = None,
        hot_l: Tensor | None = None,
        out: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Zero-HBM cold attention: Arena -> HugePage Pinned Ring -> Doorbell -> SMEM attention.

        Reads content-addressed sealed blocks for ``digests`` from ``arena_log`` directly into
        ``pinned_ring`` (zero host bounce memcpy), synchronizes with the zero-spin doorbell when
        enabled on CUDA, and runs :func:`sealkv_cold_smem_attention` directly over the pinned UVA
        slices without allocating GPU HBM for the cold KV blocks.
        """
        torch = require_torch(capability="sealkv")
        if self._arena_log is None:
            raise RuntimeError("attend_cold_from_arena requires an attached ArenaSealLog")
        if int(q.shape[0]) != 1:
            raise ValueError(
                f"attend_cold_from_arena expects single-row query [1, H, D], got {list(q.shape)}"
            )
        buf = self._pool.buffers(layer_id)
        num_layers = self._spec.num_layers
        k_layer_bytes = self._spec.num_kv_heads * self._spec.k_record_bytes
        v_layer_bytes = self._spec.num_kv_heads * self._spec.v_record_bytes
        k_all_layers = num_layers * k_layer_bytes
        v_all_layers = num_layers * v_layer_bytes
        expected_payload = k_all_layers + v_all_layers

        if self._pinned_ring is None:
            from ayaka.memory.pinned_ring import ZeroBouncePinnedRing

            slot_bytes = div_ceil(expected_payload + 32, 4096) * 4096
            ring = ZeroBouncePinnedRing(
                num_slots=max(4, len(digests)),
                slot_bytes=slot_bytes,
                register_cuda=(q.device.type == "cuda"),
            )
            self._pinned_ring = ring
            self._arena_log.register_pinned_ring(ring)

        ring = self._pinned_ring
        use_doorbell = q.device.type == "cuda" and self._arena_log.io_link.has_doorbell
        slot_entries, doorbell_seq = self._arena_log.read_batch_into_pinned_ring(
            digests, ring, signal_doorbell=use_doorbell
        )
        if use_doorbell and doorbell_seq > 0:
            stream_ptr = int(torch.cuda.current_stream(q.device).cuda_stream)
            self._arena_log.io_link.stream_wait_doorbell(stream_ptr, doorbell_seq)

        found = [
            entry for entry in slot_entries if entry is not None and entry[2] == expected_payload
        ]
        if not found:
            out_t = out if out is not None else torch.empty_like(q)
            out_m = torch.full(
                (1, int(q.shape[1])), float("-inf"), dtype=torch.float32, device=q.device
            )
            out_l = torch.zeros((1, int(q.shape[1])), dtype=torch.float32, device=q.device)
            if hot_o is not None and hot_m is not None and hot_l is not None:
                out_t.copy_(hot_o.to(out_t.dtype))
                out_m.copy_(hot_m)
                out_l.copy_(hot_l)
            else:
                out_t.zero_()
            return out_t, out_m, out_l

        n_found = len(found)
        k_stride = div_ceil(k_layer_bytes, 16) * 16
        v_stride = div_ceil(v_layer_bytes, 16) * 16
        pin_mem = q.device.type == "cuda"
        cold_k = torch.zeros((n_found, k_stride), dtype=torch.uint8, pin_memory=pin_mem)
        cold_v = torch.zeros((n_found, v_stride), dtype=torch.uint8, pin_memory=pin_mem)
        ring_buf = ring.buffer
        k_layer_off = layer_id * k_layer_bytes
        v_layer_off = k_all_layers + layer_id * v_layer_bytes
        for i, (slot_idx, payload_off, _plen) in enumerate(found):
            base = slot_idx * ring.slot_bytes + payload_off
            cold_k[i, :k_layer_bytes].copy_(
                ring_buf[base + k_layer_off : base + k_layer_off + k_layer_bytes]
            )
            cold_v[i, :v_layer_bytes].copy_(
                ring_buf[base + v_layer_off : base + v_layer_off + v_layer_bytes]
            )

        offsets = torch.tensor([0, n_found], dtype=torch.int32, device=q.device)
        return sealkv_cold_smem_attention(
            q,
            cold_k,
            cold_v,
            offsets,
            buf.signs,
            num_kv_heads=self._spec.num_kv_heads,
            k_bits=self._spec.k_bits,
            v_bits=self._spec.v_bits,
            scale=scale,
            hot_o=hot_o,
            hot_m=hot_m,
            hot_l=hot_l,
            out=out,
        )

    def spill_sealed_block_to_arena(self, digest: bytes, sealed_block_id: int) -> bool:
        """Persist one committed sealed block across all layers into L3 Arena (Seal-Once)."""
        if self._arena_log is None or sealed_block_id <= 0:
            return False
        sk = self._pool.sealed_k_tensor
        sv = self._pool.sealed_v_tensor
        k_bytes = sk[:, sealed_block_id].detach().cpu().numpy().tobytes()
        v_bytes = sv[:, sealed_block_id].detach().cpu().numpy().tobytes()
        _, wrote = self._arena_log.put_seal_once(k_bytes + v_bytes, digest=digest)
        return wrote

    def restore_sealed_blocks_from_arena(self, digests: Sequence[bytes]) -> list[int | None]:
        """Restore a batch of sealed blocks from L3 Arena in one HIGH-priority IoRing batch."""
        if self._arena_log is None or not digests:
            return [None] * len(digests)
        torch = require_torch(capability="sealkv")
        payloads = self._arena_log.get_batch(digests)
        sk = self._pool.sealed_k_tensor
        sv = self._pool.sealed_v_tensor
        k_len = int(sk[:, 0].numel())
        v_len = int(sv[:, 0].numel())
        expected = k_len + v_len
        restored: list[int | None] = [None] * len(digests)
        valid_entries: list[tuple[int, bytes]] = []
        for idx, raw in enumerate(payloads):
            if raw is not None and len(raw) == expected:
                valid_entries.append((idx, raw))
        if not valid_entries:
            return restored

        dst_ids = _allocate_blocks(self._sealed_blocks, len(valid_entries), "sealed")
        try:
            for (idx, raw), dst_id in zip(valid_entries, dst_ids, strict=True):
                k_t = torch.frombuffer(bytearray(raw[:k_len]), dtype=torch.uint8).reshape(
                    sk[:, dst_id].shape
                )
                v_t = torch.frombuffer(bytearray(raw[k_len:]), dtype=torch.uint8).reshape(
                    sv[:, dst_id].shape
                )
                sk[:, dst_id].copy_(k_t, non_blocking=True)
                sv[:, dst_id].copy_(v_t, non_blocking=True)
                if self._prefix is not None:
                    self._sealed_blocks.register(dst_id, digests[idx])
                restored[idx] = dst_id
        except BaseException:
            for dst_id in dst_ids:
                self._sealed_blocks.free(dst_id)
            raise
        return restored

    def stats(self) -> SealKVManagerStats:
        raw_usable = self._raw_blocks.num_blocks - 1
        sealed_usable = self._sealed_blocks.num_blocks - 1
        return SealKVManagerStats(
            num_requests=len(self._requests),
            raw_used_blocks=raw_usable - self._raw_blocks.free_count,
            raw_free_blocks=self._raw_blocks.free_count,
            sealed_used_blocks=sealed_usable - self._sealed_blocks.free_count,
            sealed_free_blocks=self._sealed_blocks.free_count,
            total_sealed_transitions=self._sealed_transitions,
            prefix_sink_hits=self._prefix_sink_hits,
            prefix_sealed_hits=self._prefix_sealed_hits,
        )

    def register_pending(
        self,
        request_id: str,
        token_ids: Sequence[int],
        *,
        salt: str | None = None,
    ) -> None:
        """Record prompt tokens for a waiting request without allocating any raw VRAM blocks.

        Blocks are allocated lazily on the first scheduled prefill chunk so waiting-queue
        requests never starve running requests and long prompts (8K-256K+) never exceed the
        raw Sink/Window ring capacity.
        """
        if request_id in self._requests or request_id in self._pending:
            return
        tokens = [int(t) for t in token_ids]
        if not tokens:
            raise ValueError("token_ids must be non-empty")
        self._pending[request_id] = (tokens, salt)

    def resident_sink(self, digests: Sequence[bytes]) -> int:
        """Count contiguous raw blocks. The lossy middle depends on prefill boundaries."""
        count = 0
        for digest in digests[: self._spec.sink_blocks]:
            if self._raw_blocks.lookup(digest) is None:
                break
            count += 1
        return count

    def persist_sink(self, disk: DiskPrefix, digest: bytes, *, tenant: bytes = b"") -> None:
        block = self._raw_blocks.lookup(digest)
        if block is not None:
            disk.write(digest, self._pool.raw_block_tensors(block), tenant=tenant)

    @property
    def raw_block_bytes(self) -> int:
        if self._raw_block_bytes_cache is None:
            rk0, rv0 = self._pool.raw_block_tensors(0)
            self._raw_block_bytes_cache = int(rk0.numel()) * int(rk0.element_size()) + int(
                rv0.numel()
            ) * int(rv0.element_size())
        return self._raw_block_bytes_cache

    @property
    def sealed_block_bytes(self) -> int:
        if self._sealed_block_bytes_cache is None:
            sk0, sv0 = self._pool.sealed_block_tensors(0)
            self._sealed_block_bytes_cache = int(sk0.numel()) * int(sk0.element_size()) + int(
                sv0.numel()
            ) * int(sv0.element_size())
        return self._sealed_block_bytes_cache

    def _lookup_raw_block(self, key: bytes) -> int | None:
        bid = self._raw_blocks.lookup(key)
        if bid is not None:
            return bid
        canon = self._window_aliases.get(key)
        if canon is not None:
            return self._raw_blocks.lookup(canon)
        return None

    def _record_window_alias(self, alias_key: bytes, canonical_key: bytes) -> None:
        if alias_key == canonical_key:
            return
        max_aliases = _MAX_INMEM_SNAPSHOTS * max(1, self._spec.window_blocks)
        self._window_aliases.pop(alias_key, None)
        while len(self._window_aliases) >= max_aliases:
            self._window_aliases.popitem(last=False)
        self._window_aliases[alias_key] = canonical_key

    def attach_host(
        self,
        store: HostKVStore,
        raw: KVPool,
        *,
        sealed_budget_bytes: int | None = None,
    ) -> None:
        """Offload registered raw sink/window blocks and sealed middle blocks to host RAM."""
        if store.codec_name != "raw":
            raise ValueError("SealKV prefix reuse requires lossless raw host storage")
        self.detach_host()
        self._host = (store, raw)
        if sealed_budget_bytes is not None:
            self._host_sealed_cap_bytes = max(0, int(sealed_budget_bytes))
        else:
            raw_budget = store.capacity_blocks * self.raw_block_bytes
            self._host_sealed_cap_bytes = max(0, raw_budget // 4)

        def offload_raw(block: int, digest: bytes) -> None:
            store.offload(0, block, digest, raw)

        def offload_sealed(block: int, digest: bytes) -> None:
            if self._host_sealed_cap_bytes <= 0:
                return
            sk, sv = self._pool.sealed_block_tensors(block)
            k_bytes = int(sk.numel()) * int(sk.element_size())
            v_bytes = int(sv.numel()) * int(sv.element_size())
            size = k_bytes + v_bytes
            if size > self._host_sealed_cap_bytes:
                return
            torch = require_torch(capability="sealkv")
            k_u8 = sk.detach().contiguous().view(torch.uint8).reshape(-1)
            v_u8 = sv.detach().contiguous().view(torch.uint8).reshape(-1)
            if sk.is_cuda:
                # Non-blocking D2H into host staging avoids stalling the compute stream.
                staged = torch.empty(size, dtype=torch.uint8, pin_memory=store.pinned_memory)
                cur = torch.cuda.current_stream(sk.device)
                staged[:k_bytes].copy_(k_u8, non_blocking=True)
                staged[k_bytes:].copy_(v_u8, non_blocking=True)
                event = cur.record_event()
                entry = _HostSealedEntry(data=staged, event=event, size=size)
            else:
                buf = bytearray(size)
                dest = torch.frombuffer(buf, dtype=torch.uint8)
                dest[:k_bytes].copy_(k_u8)
                dest[k_bytes:].copy_(v_u8)
                entry = _HostSealedEntry(data=bytes(buf), event=None, size=size)
            old = self._host_sealed.pop(digest, None)
            if old is not None:
                self._host_sealed_bytes -= old.size
                old.release()
            while (
                self._host_sealed and self._host_sealed_bytes + size > self._host_sealed_cap_bytes
            ):
                _, dropped = self._host_sealed.popitem(last=False)
                self._host_sealed_bytes -= dropped.size
                dropped.release()
            self._host_sealed[digest] = entry
            self._host_sealed_bytes += size

        self._raw_blocks.set_eviction_hook(offload_raw)
        self._sealed_blocks.set_eviction_hook(offload_sealed)

    def detach_host(self) -> None:
        """Detach host tier, clear buffered sealed entries, and synchronize pending DMAs."""
        self._raw_blocks.set_eviction_hook(None)
        self._sealed_blocks.set_eviction_hook(None)
        for entry in self._host_sealed.values():
            entry.release()
        self._host_sealed.clear()
        self._host_sealed_bytes = 0
        self._host_sealed_cap_bytes = 0
        self._window_aliases.clear()
        self._host = None

    def _put_snapshot(self, snap: _SealKVSnapshot) -> None:
        key = snap.tail_digest
        self._snapshots.pop(key, None)
        while len(self._snapshots) >= _MAX_INMEM_SNAPSHOTS:
            self._snapshots.popitem(last=False)
        self._snapshots[key] = snap

    def capture_snapshot(
        self,
        request_id: str,
        digests: Sequence[bytes],
        *,
        chunk_tokens: int,
        disk: DiskPrefix | None = None,
        tenant: bytes = b"",
    ) -> bool:
        """Capture an exact append-only boundary snapshot (sink + sealed middle + raw window)."""
        req = self._requests.get(request_id)
        if req is None or not req.cache_sink or self._prefix is None:
            return False
        num_blocks = len(digests)
        if num_blocks <= self._spec.sink_blocks or num_blocks > len(req.signed_blocks):
            return False
        sink_count = self._spec.sink_blocks
        middle_end = max(sink_count, num_blocks - self._spec.window_blocks)
        signed = req.signed_blocks[:num_blocks]
        # Verify the exact cold-prefill partition before publishing the snapshot.
        if any(signed[i] <= 0 for i in range(sink_count)):
            return False
        if any(signed[i] >= 0 for i in range(sink_count, middle_end)):
            return False
        if any(signed[i] <= 0 for i in range(middle_end, num_blocks)):
            return False

        tail_digest = digests[-1]
        for idx in range(sink_count):
            raw_id = signed[idx]
            if self._raw_blocks.digest_of(raw_id) is None:
                self._raw_blocks.register(raw_id, digests[idx])
                req.registered_blocks.add(idx)
            if disk is not None:
                disk.write(digests[idx], self._pool.raw_block_tensors(raw_id), tenant=tenant)
        for idx in range(sink_count, middle_end):
            sealed_id = -signed[idx]
            mkey = _mid_key(digests[idx])
            if self._sealed_blocks.digest_of(sealed_id) is None:
                self._sealed_blocks.register(sealed_id, mkey)
                req.registered_blocks.add(idx)
            if disk is not None:
                disk.write(mkey, self._pool.sealed_block_tensors(sealed_id), tenant=tenant)
        for idx in range(middle_end, num_blocks):
            raw_id = signed[idx]
            wkey = _win_key(tail_digest, idx)
            existing_digest = self._raw_blocks.digest_of(raw_id)
            if existing_digest is None:
                self._raw_blocks.register(raw_id, wkey)
                req.registered_blocks.add(idx)
            elif existing_digest != wkey:
                # Overlapping window block shared with an earlier snapshot: alias both keys
                # in VRAM/RAM and still persist wkey independently on disk.
                self._record_window_alias(wkey, existing_digest)
            if disk is not None:
                disk.write(wkey, self._pool.raw_block_tensors(raw_id), tenant=tenant)

        snap = _SealKVSnapshot(
            num_blocks=num_blocks,
            sink_count=sink_count,
            middle_end=middle_end,
            chunk_tokens=chunk_tokens,
            digests=tuple(digests),
        )
        self._put_snapshot(snap)
        if disk is not None:
            disk.write_raw(
                _snap_key(tail_digest, chunk_tokens, num_blocks), snap.pack(), tenant=tenant
            )
        return True

    def _snapshot_is_resident(self, snap: _SealKVSnapshot) -> bool:
        tail = snap.tail_digest
        for idx in range(snap.sink_count):
            if self._raw_blocks.lookup(snap.digests[idx]) is None:
                return False
        for idx in range(snap.sink_count, snap.middle_end):
            if self._sealed_blocks.lookup(_mid_key(snap.digests[idx])) is None:
                return False
        for idx in range(snap.middle_end, snap.num_blocks):
            if self._lookup_raw_block(_win_key(tail, idx)) is None:
                return False
        return True

    def resident_prefix(self, digests: Sequence[bytes], *, chunk_tokens: int) -> int:
        """Return exact resident snapshot length if complete in VRAM, else resident sink count."""
        for k in range(len(digests) - 1, self._spec.sink_blocks - 1, -1):
            snap = self._snapshots.get(digests[k])
            if (
                snap is not None
                and snap.num_blocks == k + 1
                and snap.chunk_tokens == chunk_tokens
                and snap.digests == tuple(digests[: k + 1])
                and self._snapshot_is_resident(snap)
            ):
                self._snapshots.move_to_end(digests[k])
                return snap.num_blocks
        return self.resident_sink(digests)

    def _restore_sealed_payload(self, block_id: int, payload: bytes | _HostSealedEntry) -> bool:
        torch = require_torch(capability="sealkv")
        sk, sv = self._pool.sealed_block_tensors(block_id)
        k_len = int(sk.numel()) * int(sk.element_size())
        v_len = int(sv.numel()) * int(sv.element_size())
        if isinstance(payload, _HostSealedEntry):
            payload.wait()
            if payload.size != k_len + v_len:
                return False
            data = payload.data
            if isinstance(data, bytes):
                buf = torch.frombuffer(bytearray(data), dtype=torch.uint8)
                sk.copy_(buf[:k_len].reshape(sk.shape), non_blocking=False)
                sv.copy_(buf[k_len:].reshape(sv.shape), non_blocking=False)
            else:
                nb = bool(sk.is_cuda and data.is_pinned())
                sk.copy_(data[:k_len].reshape(sk.shape), non_blocking=nb)
                sv.copy_(data[k_len:].reshape(sv.shape), non_blocking=nb)
            return True
        if len(payload) != k_len + v_len:
            return False
        buf = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        sk.copy_(buf[:k_len].reshape(sk.shape), non_blocking=False)
        sv.copy_(buf[k_len:].reshape(sv.shape), non_blocking=False)
        return True

    def _raw_lookup_host_key(self, key: bytes) -> bytes | None:
        host = self._host
        if host is None:
            return None
        if host[0].has(key):
            return key
        canon = self._window_aliases.get(key)
        if canon is not None and host[0].has(canon):
            return canon
        return None

    def _try_promote_snapshot(
        self,
        snap: _SealKVSnapshot,
        disk: DiskPrefix | None,
    ) -> tuple[bool, int, int, int, int, bool]:
        """Atomically restore all raw + sealed blocks of ``snap`` in 3 passes.

        Pass 1 pins already-resident raw and sealed blocks so later allocations
        cannot evict them. Pass 2 checks remaining free capacity and the disk
        cost gate before touching any slots. Pass 3 allocates and restores
        missing blocks with rollback on any error.
        """
        tail = snap.tail_digest
        raw_keys = [snap.digests[i] for i in range(snap.sink_count)] + [
            _win_key(tail, i) for i in range(snap.middle_end, snap.num_blocks)
        ]
        mid_keys = [_mid_key(snap.digests[i]) for i in range(snap.sink_count, snap.middle_end)]

        held_raw: list[int] = []
        held_sealed: list[int] = []
        ram_promoted = 0
        disk_promoted = 0
        ram_bytes = 0
        disk_bytes = 0
        try:
            # Pass 1: Touch all already-resident raw and sealed blocks first.
            missing_raw: list[bytes] = []
            seen_held_raw: set[int] = set()
            for rkey in raw_keys:
                bid = self._lookup_raw_block(rkey)
                if bid is not None:
                    if bid not in seen_held_raw:
                        self._raw_blocks.touch(bid)
                        held_raw.append(bid)
                        seen_held_raw.add(bid)
                else:
                    missing_raw.append(rkey)

            missing_mid: list[bytes] = []
            seen_held_sealed: set[int] = set()
            for mkey in mid_keys:
                sid = self._sealed_blocks.lookup(mkey)
                if sid is not None:
                    if sid not in seen_held_sealed:
                        self._sealed_blocks.touch(sid)
                        held_sealed.append(sid)
                        seen_held_sealed.add(sid)
                else:
                    missing_mid.append(mkey)

            # Pass 2: Verify remaining free slots and disk cost gate.
            if len(missing_raw) > self._raw_blocks.free_count:
                return False, 0, 0, 0, 0, False
            if len(missing_mid) > self._sealed_blocks.free_count:
                return False, 0, 0, 0, 0, False

            host = self._host
            host_raw_map: dict[bytes, bytes] = {}
            ssd_raw: list[bytes] = []
            for rkey in missing_raw:
                hkey = self._raw_lookup_host_key(rkey)
                if hkey is not None:
                    host_raw_map[rkey] = hkey
                else:
                    ssd_raw.append(rkey)
            ssd_mid = [mkey for mkey in missing_mid if mkey not in self._host_sealed]
            raw_blk_bytes = self.raw_block_bytes
            sealed_blk_bytes = self.sealed_block_bytes
            if disk is not None and (ssd_raw or ssd_mid):
                est_blocks = len(ssd_raw) + len(ssd_mid)
                total_ssd_bytes = len(ssd_raw) * raw_blk_bytes + len(ssd_mid) * sealed_blk_bytes
                avg_blk_bytes = max(1, total_ssd_bytes // est_blocks)
                if not disk.should_restore(est_blocks, avg_blk_bytes, SEALKV_BLOCK_SIZE):
                    return False, 0, 0, 0, 0, True

            # Pass 3: Allocate and restore missing raw and sealed blocks.
            protect_ctx = (
                host[0].protect(list(host_raw_map.values()))
                if host is not None and host_raw_map
                else nullcontext()
            )
            with protect_ctx:
                for rkey in missing_raw:
                    hkey = host_raw_map.get(rkey)
                    if hkey is not None and host is not None:
                        bid = self._raw_blocks.allocate()
                        held_raw.append(bid)
                        if not host[0].promote(hkey, [bid], [host[1]]):
                            return False, 0, 0, 0, 0, False
                        if not self._raw_blocks.register(bid, rkey):
                            return False, 0, 0, 0, 0, False
                        ram_promoted += 1
                        ram_bytes += raw_blk_bytes
                    else:
                        payload = disk.read(rkey) if disk is not None else None
                        if disk is None or payload is None:
                            return False, 0, 0, 0, 0, False
                        bid = self._raw_blocks.allocate()
                        held_raw.append(bid)
                        if not disk.restore(payload, self._pool.raw_block_tensors(bid)):
                            return False, 0, 0, 0, 0, False
                        if not self._raw_blocks.register(bid, rkey):
                            return False, 0, 0, 0, 0, False
                        disk_promoted += 1
                        disk_bytes += raw_blk_bytes

            for mkey in missing_mid:
                host_entry = self._host_sealed.get(mkey)
                if host_entry is not None:
                    self._host_sealed.move_to_end(mkey)
                    sid = self._sealed_blocks.allocate()
                    held_sealed.append(sid)
                    if not self._restore_sealed_payload(sid, host_entry):
                        return False, 0, 0, 0, 0, False
                    if not self._sealed_blocks.register(sid, mkey):
                        return False, 0, 0, 0, 0, False
                    ram_promoted += 1
                    ram_bytes += sealed_blk_bytes
                else:
                    disk_payload = disk.read(mkey) if disk is not None else None
                    if disk_payload is None:
                        return False, 0, 0, 0, 0, False
                    sid = self._sealed_blocks.allocate()
                    held_sealed.append(sid)
                    if not self._restore_sealed_payload(sid, disk_payload):
                        return False, 0, 0, 0, 0, False
                    if not self._sealed_blocks.register(sid, mkey):
                        return False, 0, 0, 0, 0, False
                    disk_promoted += 1
                    disk_bytes += sealed_blk_bytes

            self._put_snapshot(snap)
            self._snapshot_hits += 1
            return True, ram_promoted, disk_promoted, ram_bytes, disk_bytes, False
        finally:
            self._raw_blocks.free_chain(held_raw)
            self._sealed_blocks.free_chain(held_sealed)

    def prepare_disk_prefix(
        self,
        disk: DiskPrefix | None,
        digests: Sequence[bytes],
        *,
        chunk_tokens: int,
    ) -> bool:
        """Prefetch the longest matching SealKV snapshot manifest and missing blocks."""
        if disk is None or len(digests) <= self._spec.sink_blocks:
            return True
        for k in range(len(digests) - 1, self._spec.sink_blocks - 1, -1):
            tail = digests[k]
            snap = self._snapshots.get(tail)
            if snap is None:
                manifest_key = _snap_key(tail, chunk_tokens, k + 1)
                if not disk.has(manifest_key):
                    continue
                if not disk.prefetch((manifest_key,)):
                    return False
                raw_manifest = disk.read_raw(manifest_key)
                if raw_manifest is None:
                    continue
                unpacked = _SealKVSnapshot.unpack(raw_manifest)
                if (
                    unpacked is None
                    or unpacked.num_blocks != k + 1
                    or unpacked.sink_count != self._spec.sink_blocks
                    or unpacked.middle_end
                    != max(self._spec.sink_blocks, k + 1 - self._spec.window_blocks)
                    or unpacked.chunk_tokens != chunk_tokens
                    or unpacked.digests != tuple(digests[: k + 1])
                ):
                    continue
                snap = unpacked
                self._put_snapshot(snap)
            if (
                snap.num_blocks == k + 1
                and snap.chunk_tokens == chunk_tokens
                and snap.digests == tuple(digests[: k + 1])
            ):
                tail = snap.digests[-1]
                raw_keys = list(snap.digests[: snap.sink_count]) + [
                    _win_key(tail, i) for i in range(snap.middle_end, snap.num_blocks)
                ]
                mid_keys = [
                    _mid_key(snap.digests[i]) for i in range(snap.sink_count, snap.middle_end)
                ]
                missing_raw = [
                    rkey
                    for rkey in raw_keys
                    if self._lookup_raw_block(rkey) is None
                    and self._raw_lookup_host_key(rkey) is None
                ]
                missing_mid = [
                    mkey
                    for mkey in mid_keys
                    if self._sealed_blocks.lookup(mkey) is None and mkey not in self._host_sealed
                ]
                if not missing_raw and not missing_mid:
                    return True
                est_blocks = len(missing_raw) + len(missing_mid)
                total_bytes = (
                    len(missing_raw) * self.raw_block_bytes
                    + len(missing_mid) * self.sealed_block_bytes
                )
                avg_bytes = max(1, total_bytes // est_blocks)
                if total_bytes > disk.max_prefetch_bytes:
                    return True
                if not disk.will_restore(est_blocks, avg_bytes, SEALKV_BLOCK_SIZE):
                    return True
                return disk.prefetch([*missing_raw, *missing_mid])
        return True

    def promote_prefix(
        self,
        disk: DiskPrefix | None,
        digests: Sequence[bytes],
        *,
        chunk_tokens: int,
    ) -> SealKVPromoteResult:
        """Restore a full SealKV snapshot if available, else fall back to raw sink promotion."""
        cost_gate_skipped = False
        for k in range(len(digests) - 1, self._spec.sink_blocks - 1, -1):
            tail = digests[k]
            snap = self._snapshots.get(tail)
            if snap is None and disk is not None:
                manifest_key = _snap_key(tail, chunk_tokens, k + 1)
                if not disk.has(manifest_key):
                    continue
                raw_manifest = disk.read_raw(manifest_key)
                if raw_manifest is not None:
                    unpacked = _SealKVSnapshot.unpack(raw_manifest)
                    if (
                        unpacked is not None
                        and unpacked.num_blocks == k + 1
                        and unpacked.sink_count == self._spec.sink_blocks
                        and unpacked.middle_end
                        == max(self._spec.sink_blocks, k + 1 - self._spec.window_blocks)
                        and unpacked.chunk_tokens == chunk_tokens
                        and unpacked.digests == tuple(digests[: k + 1])
                    ):
                        snap = unpacked
            if (
                snap is not None
                and snap.num_blocks == k + 1
                and snap.chunk_tokens == chunk_tokens
                and snap.digests == tuple(digests[: k + 1])
            ):
                ok, ram_p, disk_p, ram_b, disk_b, skipped = self._try_promote_snapshot(snap, disk)
                if skipped:
                    cost_gate_skipped = True
                if ok:
                    return SealKVPromoteResult(
                        num_blocks=snap.num_blocks,
                        ram_promoted=ram_p,
                        disk_promoted=disk_p,
                        snapshot_hit=True,
                        ram_bytes=ram_b,
                        disk_bytes=disk_b,
                        cost_gate_skipped=cost_gate_skipped,
                    )
        sink_count, ram_p, disk_p = self.promote_sink(disk, digests)
        raw_blk_bytes = self.raw_block_bytes
        return SealKVPromoteResult(
            num_blocks=sink_count,
            ram_promoted=ram_p,
            disk_promoted=disk_p,
            snapshot_hit=False,
            ram_bytes=ram_p * raw_blk_bytes,
            disk_bytes=disk_p * raw_blk_bytes,
            cost_gate_skipped=cost_gate_skipped,
        )

    def promote_sink(
        self, disk: DiskPrefix | None, digests: Sequence[bytes]
    ) -> tuple[int, int, int]:
        """Restore a contiguous raw prefix. Returns ``(count, ram_promoted, disk_promoted)``."""
        host = self._host
        candidate: list[bytes] = []
        resident: dict[int, int] = {}
        host_missing: list[bytes] = []
        disk_missing: set[bytes] = set()
        for idx, digest in enumerate(digests[: self._spec.sink_blocks]):
            block = self._raw_blocks.lookup(digest)
            if block is not None:
                resident[idx] = block
                candidate.append(digest)
            elif host is not None and host[0].has(digest):
                host_missing.append(digest)
                candidate.append(digest)
            elif disk is not None and disk.has(digest):
                disk_missing.add(digest)
                candidate.append(digest)
            else:
                break
        if not candidate:
            return 0, 0, 0
        held: list[int] = []
        ram_promoted = 0
        disk_promoted = 0
        try:
            # Touch already-resident sink blocks first so allocating missing ones cannot evict them.
            for block in resident.values():
                self._raw_blocks.touch(block)
                held.append(block)
            if not host_missing and not disk_missing:
                return len(candidate), 0, 0
            contiguous = 0
            protect_ctx = (
                host[0].protect(host_missing)
                if host is not None and host_missing
                else nullcontext()
            )
            with protect_ctx:
                for idx, digest in enumerate(candidate):
                    if idx in resident:
                        contiguous += 1
                        continue
                    if self._raw_blocks.free_count == 0:
                        break
                    from_host = host is not None and host[0].has(digest)
                    payload = disk.read(digest) if disk is not None and not from_host else None
                    if not from_host and payload is None:
                        break
                    block = self._raw_blocks.allocate()
                    try:
                        if from_host and host is not None:
                            restored = host[0].promote(digest, [block], [host[1]])
                        else:
                            restored = (
                                disk is not None
                                and payload is not None
                                and disk.restore(payload, self._pool.raw_block_tensors(block))
                            )
                        if not restored or not self._raw_blocks.register(block, digest):
                            break
                    finally:
                        if self._raw_blocks.lookup(digest) != block:
                            self._raw_blocks.free(block)
                    held.append(block)
                    contiguous += 1
                    if from_host:
                        ram_promoted += 1
                    else:
                        disk_promoted += 1
            return contiguous, ram_promoted, disk_promoted
        finally:
            self._raw_blocks.free_chain(held)

    def pin_sink(self, digests: Sequence[bytes]) -> int:
        """Pin resident physical raw sink blocks in ``_raw_blocks`` against LRU eviction."""
        pinned = 0
        for digest in digests[: self._spec.sink_blocks]:
            block = self._raw_blocks.lookup(digest)
            if block is None:
                break
            self._raw_blocks.pin(block)
            pinned += 1
        return pinned

    def unpin_sink(self, digests: Sequence[bytes]) -> int:
        """Release one pin from each pinned physical raw sink block."""
        unpinned = 0
        for digest in digests[: self._spec.sink_blocks]:
            block = self._raw_blocks.lookup(digest)
            if block is None:
                break
            if self._raw_blocks.is_pinned(block):
                self._raw_blocks.unpin(block)
                unpinned += 1
        return unpinned

    def can_extend(self, request_id: str, total_tokens: int) -> bool:
        """Return True if ``_raw_blocks`` has room to extend ``request_id`` to ``total_tokens``."""
        req = self._requests.get(request_id)
        if req is None:
            return False
        need = div_ceil(max(1, total_tokens), SEALKV_BLOCK_SIZE)
        extra = max(0, need - len(req.signed_blocks))
        return extra <= self._raw_blocks.free_count

    def available_raw_tokens(
        self,
        request_id: str,
        computed: int,
        *,
        shared_digests: Sequence[bytes] = (),
    ) -> int:
        """Return maximum tokens ``request_id`` can hold in ``_raw_blocks`` right now."""
        req = self._requests.get(request_id)
        if req is not None:
            held = max(0, len(req.signed_blocks) * SEALKV_BLOCK_SIZE - computed)
            return held + self._raw_blocks.free_count * SEALKV_BLOCK_SIZE
        free_shared = 0
        for digest in shared_digests[: self._spec.sink_blocks]:
            block = self._raw_blocks.lookup(digest)
            if block is not None and self._raw_blocks.is_free(block):
                free_shared += 1
        usable = max(0, self._raw_blocks.free_count - free_shared)
        return usable * SEALKV_BLOCK_SIZE

    def reserve_raw(
        self,
        request_id: str,
        total_tokens: int,
        *,
        chunk_start: int | None = None,
    ) -> tuple[int, int] | None:
        """Allocate raw blocks so ``request_id`` holds room for ``total_tokens``."""
        req = self._requests.get(request_id)
        if req is None:
            return None
        need = div_ceil(max(1, total_tokens), SEALKV_BLOCK_SIZE)
        extra = max(0, need - len(req.signed_blocks))
        if extra > 0:
            try:
                new_blocks = _allocate_blocks(self._raw_blocks, extra, "raw")
            except CapacityError:
                return None
            req.signed_blocks.extend(new_blocks)
            req.persistent_blocks.extend(new_blocks)
        added_spans = 0
        if (
            chunk_start is not None
            and total_tokens > chunk_start
            and self._prefix is not None
            and self._prefix.moe_chunk_tokens > 0
        ):
            spans = _split_moe_chunk(chunk_start, total_tokens, self._prefix.moe_chunk_tokens)
            req.chunk_spans.extend(spans)
            added_spans = len(spans)
        return extra, added_spans

    def rollback_raw(self, request_id: str, block_count: int, span_count: int = 0) -> None:
        """Free ``block_count`` tail blocks and drop ``span_count`` chunk spans on rollback."""
        req = self._requests.get(request_id)
        if req is None:
            return
        for _ in range(min(block_count, len(req.signed_blocks))):
            entry = req.signed_blocks.pop()
            if entry > 0:
                self._raw_blocks.free(entry)
            elif entry < 0:
                self._sealed_blocks.free(-entry)
            if len(req.persistent_blocks) > len(req.signed_blocks):
                p_entry = req.persistent_blocks.pop()
                if p_entry < 0 and self._persistent_blocks is not None:
                    self._persistent_blocks.free(-p_entry)
        for _ in range(min(span_count, len(req.chunk_spans))):
            req.chunk_spans.pop()

    def _activate_snapshot(
        self,
        request_id: str,
        tokens: list[int],
        salt: str | None,
        shared: int,
        *,
        cache: bool,
        target_tokens: int,
        chunk_tokens: int,
    ) -> bool:
        if self._prefix is None:
            return False
        root = self._prefix.root(salt)
        digests = self._prefix.digests(root, tokens[: shared * SEALKV_BLOCK_SIZE])
        if len(digests) != shared:
            return False
        tail = digests[-1]
        snap = self._snapshots.get(tail)
        if (
            snap is None
            or snap.num_blocks != shared
            or snap.chunk_tokens != chunk_tokens
            or snap.digests != tuple(digests)
        ):
            return False
        total_blocks = div_ceil(len(tokens), SEALKV_BLOCK_SIZE)
        target_blocks = min(total_blocks, div_ceil(max(1, target_tokens), SEALKV_BLOCK_SIZE))
        need_raw_tail = max(0, target_blocks - shared)
        signed_blocks: list[int] = []
        registered: set[int] = set()
        try:
            for idx in range(snap.sink_count):
                bid = self._raw_blocks.lookup(digests[idx])
                if bid is None:
                    self._free_signed_blocks(signed_blocks)
                    return False
                self._raw_blocks.touch(bid)
                signed_blocks.append(bid)
                registered.add(idx)
            for idx in range(snap.sink_count, snap.middle_end):
                sid = self._sealed_blocks.lookup(_mid_key(digests[idx]))
                if sid is None:
                    self._free_signed_blocks(signed_blocks)
                    return False
                self._sealed_blocks.touch(sid)
                signed_blocks.append(-sid)
                registered.add(idx)
            for idx in range(snap.middle_end, snap.num_blocks):
                bid = self._lookup_raw_block(_win_key(tail, idx))
                if bid is None:
                    self._free_signed_blocks(signed_blocks)
                    return False
                self._raw_blocks.touch(bid)
                signed_blocks.append(bid)
                registered.add(idx)
            tail_raw = _allocate_blocks(self._raw_blocks, need_raw_tail, "raw")
            signed_blocks.extend(tail_raw)
        except CapacityError:
            self._free_signed_blocks(signed_blocks)
            return False
        except BaseException:
            self._free_signed_blocks(signed_blocks)
            raise
        self._pending.pop(request_id, None)
        self._prefix_sink_hits += snap.sink_count
        self._prefix_sealed_hits += snap.middle_end - snap.sink_count
        chunk_spans: list[tuple[int, int]] = []
        if self._prefix.moe_chunk_tokens > 0:
            moe_chunk = self._prefix.moe_chunk_tokens
            matched_end = shared * SEALKV_BLOCK_SIZE
            for pos in range(0, matched_end, moe_chunk):
                chunk_spans.append((pos, min(matched_end, pos + moe_chunk)))
            target_end = min(len(tokens), max(matched_end, target_tokens))
            chunk_spans.extend(_split_moe_chunk(matched_end, target_end, moe_chunk))
        persistent_blocks = list(signed_blocks)
        if self._persistent_blocks is not None:
            for idx, entry in enumerate(signed_blocks):
                if entry < 0:
                    pid = self._sealed_to_persistent.get(-entry)
                    if pid is not None:
                        self._persistent_blocks.touch(pid)
                        persistent_blocks[idx] = -pid
        self._requests[request_id] = _RequestLedger(
            token_ids=tokens,
            salt=salt,
            signed_blocks=signed_blocks,
            registered_blocks=registered,
            persistent_blocks=persistent_blocks,
            computed_tokens=shared * SEALKV_BLOCK_SIZE,
            cache_sink=cache,
            scheduled=True,
            chunk_spans=chunk_spans,
        )
        return True

    def activate_scheduled(
        self,
        request_id: str,
        shared: int,
        *,
        cache: bool,
        target_tokens: int = 1,
        chunk_tokens: int = 0,
    ) -> bool:
        """Pin precisely the prefix accepted by the scheduler before skipping any rows."""
        pending = self._pending.get(request_id)
        if pending is None:
            return False
        tokens, salt = pending
        if shared > self._spec.sink_blocks:
            return self._activate_snapshot(
                request_id,
                tokens,
                salt,
                shared,
                cache=cache,
                target_tokens=target_tokens,
                chunk_tokens=chunk_tokens,
            )
        try:
            result = self.admit(
                request_id,
                tokens,
                salt=salt,
                allocate_tokens=max(1, target_tokens),
                reuse_blocks=shared,
            )
        except CapacityError:
            return False
        if result.matched_sink_blocks != shared:
            self.suspend(request_id)
            return False
        self._requests[request_id].cache_sink = cache
        return True

    def suspend(self, request_id: str) -> None:
        """Release physical refs on preemption. A terminal event also clears pending tokens."""
        req = self._requests.pop(request_id, None)
        if req is not None:
            self._free_signed_blocks(req.signed_blocks)
            if self._persistent_blocks is not None:
                for p_entry in req.persistent_blocks:
                    if p_entry < 0:
                        self._persistent_blocks.free(-p_entry)
            self._release_tiered_groups(request_id, req)
            self._pending[request_id] = (req.token_ids, req.salt)

    def _release_tiered_groups(self, request_id: str, req: _RequestLedger) -> None:
        tier = self._tiered
        if tier is None or not req.cold_groups:
            return
        tier.fwd_counter += 1
        fwd_id = tier.fwd_counter
        tier.directory.release_request(request_id, fwd_id=fwd_id)
        tier.directory.on_step_processed(fwd_id)
        req.cold_groups.clear()

    def _free_signed_blocks(self, entries: Sequence[int]) -> None:
        for entry in entries:
            if entry > 0:
                self._raw_blocks.free(entry)
            elif entry < 0:
                self._sealed_blocks.free(-entry)

    def _activate_pending(self, request_id: str, target_tokens: int) -> None:
        pending = self._pending.get(request_id)
        if pending is None:
            return
        tokens, salt = pending
        self.admit(request_id, tokens, salt=salt, allocate_tokens=max(1, target_tokens))

    def admit(
        self,
        request_id: str,
        token_ids: Sequence[int],
        *,
        salt: str | None = None,
        allocate_tokens: int | None = None,
        reuse_blocks: int | None = None,
    ) -> SealKVAdmitResult:
        """Admit a request, reusing cached raw Sink and sealed BMS Middle prefix blocks.

        When ``allocate_tokens`` is given (chunked prefill), raw blocks are allocated only up
        to ``max(matched_blocks, div_ceil(allocate_tokens, 16))`` instead of the entire prompt.
        """
        if request_id in self._requests:
            raise ValueError(f"request {request_id!r} is already admitted")
        tokens = [int(t) for t in token_ids]
        if not tokens:
            raise ValueError("token_ids must be non-empty")

        total_blocks = div_ceil(len(tokens), SEALKV_BLOCK_SIZE)
        target_blocks = (
            total_blocks
            if allocate_tokens is None
            else min(total_blocks, div_ceil(max(1, allocate_tokens), SEALKV_BLOCK_SIZE))
        )
        signed_blocks: list[int] = []
        registered: set[int] = set()
        matched_sink = 0
        matched_sealed = 0

        try:
            if self._prefix is not None:
                root = self._prefix.root(salt)
                digests = self._prefix.digests(root, tokens)
                # Keep at least 1 trailing token un-matched so prefill produces first logits
                max_match = (
                    len(digests) - 1
                    if len(digests) * SEALKV_BLOCK_SIZE >= len(tokens)
                    else len(digests)
                )
                if reuse_blocks is not None:
                    max_match = min(max_match, reuse_blocks, self._spec.sink_blocks)
                for idx in range(max_match):
                    digest = digests[idx]
                    if idx < self._spec.sink_blocks:
                        hit_raw = self._raw_blocks.lookup(digest)
                        if hit_raw is None:
                            break
                        self._raw_blocks.touch(hit_raw)
                        signed_blocks.append(hit_raw)
                        registered.add(idx)
                        matched_sink += 1
                    else:
                        hit_sealed = self._sealed_blocks.lookup(digest)
                        if hit_sealed is not None:
                            self._sealed_blocks.touch(hit_sealed)
                            signed_blocks.append(-hit_sealed)
                            registered.add(idx)
                            matched_sealed += 1
                        else:
                            # Check if the block is still hot/raw in raw_pool (e.g. recent window)
                            hit_raw = self._raw_blocks.lookup(digest)
                            if hit_raw is None:
                                break
                            self._raw_blocks.touch(hit_raw)
                            signed_blocks.append(hit_raw)
                            registered.add(idx)
                            matched_sink += 1

            matched_blocks = len(signed_blocks)
            need_raw = max(0, target_blocks - matched_blocks)
            allocated_raw = _allocate_blocks(self._raw_blocks, need_raw, "raw")
            signed_blocks.extend(allocated_raw)
        except BaseException:
            self._free_signed_blocks(signed_blocks)
            raise

        self._pending.pop(request_id, None)
        self._prefix_sink_hits += matched_sink
        self._prefix_sealed_hits += matched_sealed
        computed_init = (
            len(tokens) if allocate_tokens is None else matched_blocks * SEALKV_BLOCK_SIZE
        )
        chunk_spans: list[tuple[int, int]] = []
        if (
            reuse_blocks is not None
            and self._prefix is not None
            and self._prefix.moe_chunk_tokens > 0
        ):
            moe_chunk = self._prefix.moe_chunk_tokens
            matched_end = matched_blocks * SEALKV_BLOCK_SIZE
            for pos in range(0, matched_end, moe_chunk):
                chunk_spans.append((pos, min(matched_end, pos + moe_chunk)))
            target_end = min(len(tokens), max(matched_end, allocate_tokens or len(tokens)))
            chunk_spans.extend(_split_moe_chunk(matched_end, target_end, moe_chunk))
        persistent_blocks = list(signed_blocks)
        if self._persistent_blocks is not None:
            for idx, entry in enumerate(signed_blocks):
                if entry < 0:
                    sid = -entry
                    pid = self._sealed_to_persistent.get(sid)
                    if pid is not None:
                        self._persistent_blocks.touch(pid)
                        persistent_blocks[idx] = -pid
        self._requests[request_id] = _RequestLedger(
            token_ids=tokens,
            salt=salt,
            signed_blocks=signed_blocks,
            registered_blocks=registered,
            persistent_blocks=persistent_blocks,
            computed_tokens=computed_init,
            scheduled=reuse_blocks is not None,
            chunk_spans=chunk_spans,
        )
        return SealKVAdmitResult(
            request_id=request_id,
            matched_tokens=matched_blocks * SEALKV_BLOCK_SIZE,
            matched_sink_blocks=matched_sink,
            matched_sealed_blocks=matched_sealed,
            allocated_raw_blocks=need_raw,
            signed_block_table=tuple(signed_blocks),
        )

    def append_tokens(self, request_id: str, new_token_ids: Sequence[int]) -> tuple[int, ...]:
        """Append decoded tokens to a request, allocating raw tail blocks as needed."""
        if request_id in self._pending:
            self._activate_pending(request_id, len(self._pending[request_id][0]))
        req = self._requests[request_id]
        appended = [int(t) for t in new_token_ids]
        need_total = div_ceil(len(req.token_ids) + len(appended), SEALKV_BLOCK_SIZE)
        extra = max(0, need_total - len(req.signed_blocks))
        new_blocks = _allocate_blocks(self._raw_blocks, extra, "raw")
        req.token_ids.extend(appended)
        # The last sampled token has no K/V until the next forward.
        computed = len(req.token_ids) - int(req.scheduled)
        req.computed_tokens = max(req.computed_tokens, computed)
        req.signed_blocks.extend(new_blocks)
        req.persistent_blocks.extend(new_blocks)
        return tuple(req.signed_blocks)

    def _digests_for_request(
        self, req: _RequestLedger, tokens: Sequence[int], num_blocks: int
    ) -> list[bytes]:
        if self._prefix is None or num_blocks <= 0:
            return []
        root = self._prefix.root(req.salt)
        if self._prefix.moe_chunk_tokens and req.chunk_spans:
            limit_tokens = min(len(tokens), num_blocks * SEALKV_BLOCK_SIZE)
            active_spans = [
                (s, e) for s, e in req.chunk_spans if s < limit_tokens and e <= len(tokens)
            ]
            span_end = max((e for _, e in active_spans), default=limit_tokens)
            return self._prefix.digests(
                root,
                tokens[: max(limit_tokens, span_end)],
                chunk_spans=active_spans,
            )[:num_blocks]
        key_tokens = min(len(tokens), num_blocks * SEALKV_BLOCK_SIZE)
        chunk = self._prefix.moe_chunk_tokens
        if chunk:
            key_tokens = min(len(tokens), div_ceil(key_tokens, chunk) * chunk)
        return self._prefix.digests(root, tokens[:key_tokens])[:num_blocks]

    def block_digests(
        self,
        request_id: str,
        num_blocks: int,
        *,
        extra_tokens: Sequence[int] = (),
        extra_start: int = 0,
    ) -> list[bytes]:
        """Compute prefix digests for ``request_id`` matching its executed chunks."""
        if self._prefix is None or num_blocks <= 0:
            return []
        req = self._requests.get(request_id)
        if req is None:
            return []
        tokens = req.token_ids
        need_tokens = num_blocks * SEALKV_BLOCK_SIZE
        if len(tokens) < need_tokens and extra_tokens:
            merged = list(tokens)
            if extra_start <= len(merged):
                end_pos = extra_start + len(extra_tokens)
                if end_pos > len(merged):
                    merged.extend(int(t) for t in extra_tokens[len(merged) - extra_start :])
            tokens = merged
        return self._digests_for_request(req, tokens, num_blocks)

    def seal_eligible(
        self,
        request_id: str,
        *,
        computed_tokens: int | None = None,
    ) -> int:
        """Seal completed middle blocks past the recent window and free their raw VRAM blocks.

        Also registers completed Sink blocks in ``raw_pool`` and newly sealed Middle blocks in
        ``sealed_pool`` under their tier-tagged prefix digests. When ``computed_tokens`` is
        given (e.g. immediately after each prefill chunk), only blocks whose tokens have
        already been computed are eligible for sealing.

        Returns:
            Number of blocks transitioned from raw VRAM to sealed compressed VRAM.
        """
        req = self._requests.get(request_id)
        if req is None:
            return 0
        new_computed = (
            max(req.computed_tokens, computed_tokens)
            if computed_tokens is not None
            else req.computed_tokens
        )
        effective_tokens = min(len(req.token_ids), new_computed)
        full_blocks = min(effective_tokens // SEALKV_BLOCK_SIZE, len(req.signed_blocks))
        digests: list[bytes] = []
        if self._prefix is not None and req.cache_sink and full_blocks > 0:
            reusable = min(full_blocks, self._spec.sink_blocks) if req.scheduled else full_blocks
            digests = self._digests_for_request(req, req.token_ids[:effective_tokens], reusable)

        # 1. Register completed Sink blocks in raw_pool (tier:sink:raw)
        sink_limit = min(full_blocks, self._spec.sink_blocks)
        if self._prefix is not None:
            for idx in range(sink_limit):
                entry = req.signed_blocks[idx]
                if idx not in req.registered_blocks and entry > 0 and idx < len(digests):
                    self._raw_blocks.register(entry, digests[idx])
                    req.registered_blocks.add(idx)

        # 2. Identify completed Middle blocks past the Recent Window that are still raw
        seal_end = max(self._spec.sink_blocks, full_blocks - self._spec.window_blocks)
        to_seal_logical: list[int] = []
        src_raw_ids: list[int] = []
        dst_sealed_ids: list[int] = []
        dst_persistent_ids: list[int] = []
        reused_pairs: list[tuple[int, int, int]] = []

        try:
            for idx in range(self._spec.sink_blocks, seal_end):
                entry = req.signed_blocks[idx]
                if entry > 0:
                    # Deduplicate against an already-sealed identical prefix block.
                    if self._prefix is not None and idx < len(digests):
                        existing = self._sealed_blocks.lookup(digests[idx])
                        if existing is not None:
                            self._sealed_blocks.touch(existing)
                            reused_pairs.append((idx, entry, existing))
                            continue
                    to_seal_logical.append(idx)
                    src_raw_ids.append(entry)

            if (
                self._flashcore_pager is not None
                and len(to_seal_logical) > self._sealed_blocks.free_count
            ):
                need_evict = len(to_seal_logical) - self._sealed_blocks.free_count
                self.evict_sealed_to_nvme(need_evict)
            dst_sealed_ids = _allocate_blocks(self._sealed_blocks, len(to_seal_logical), "sealed")
            if self._persistent_blocks is not None and to_seal_logical:
                dst_persistent_ids = _allocate_blocks(
                    self._persistent_blocks, len(to_seal_logical), "persistent"
                )
            if to_seal_logical:
                torch = require_torch(capability="sealkv")
                src_t = torch.tensor(src_raw_ids, dtype=torch.int32, device=self._pool.device)
                dst_t = torch.tensor(dst_sealed_ids, dtype=torch.int32, device=self._pool.device)
                idx_t = (
                    torch.tensor(dst_persistent_ids, dtype=torch.int32, device=self._pool.device)
                    if dst_persistent_ids
                    else None
                )
                self._pool.seal_blocks_all_layers(src_t, dst_t, index_dst_ids=idx_t)
        except BaseException:
            for sealed_id in dst_sealed_ids:
                self._sealed_blocks.free(sealed_id)
            if self._persistent_blocks is not None:
                for pid in dst_persistent_ids:
                    self._persistent_blocks.free(pid)
            for _, _, existing_sealed in reused_pairs:
                self._sealed_blocks.free(existing_sealed)
            raise

        req.computed_tokens = new_computed
        for idx, raw_id, existing_sealed in reused_pairs:
            req.signed_blocks[idx] = -existing_sealed
            pid = self._sealed_to_persistent.get(existing_sealed, existing_sealed)
            if (
                self._persistent_blocks is not None
                and existing_sealed in self._sealed_to_persistent
            ):
                self._persistent_blocks.touch(pid)
            req.persistent_blocks[idx] = -pid
            req.registered_blocks.add(idx)
            self._raw_blocks.free(raw_id)
            self._prefix_sealed_hits += 1

        if not to_seal_logical:
            self._offload_sealed_groups(request_id, req, digests)
            return len(reused_pairs)

        # Flip block_table entries to negative sealed IDs, register digests, and batch-spill!
        spill_sealed: list[int] = []
        spill_persistent: list[int] = []
        spill_digests: list[bytes | None] = []
        for pos_i, (idx, raw_id, sealed_id) in enumerate(
            zip(to_seal_logical, src_raw_ids, dst_sealed_ids, strict=True)
        ):
            pid = dst_persistent_ids[pos_i] if dst_persistent_ids else sealed_id
            req.signed_blocks[idx] = -sealed_id
            req.persistent_blocks[idx] = -pid
            self._sealed_to_persistent[sealed_id] = pid
            d16: bytes | None = None
            if self._prefix is not None and idx < len(digests):
                d16 = digests[idx]
                self._sealed_blocks.register(sealed_id, d16)
                req.registered_blocks.add(idx)
            if self._flashcore_pager is not None:
                spill_sealed.append(sealed_id)
                spill_persistent.append(pid)
                spill_digests.append(d16)
            elif d16 is not None and self._auto_spill_to_arena and self._arena_log is not None:
                self.spill_sealed_block_to_arena(d16, sealed_id)
            self._raw_blocks.free(raw_id)

        if self._flashcore_pager is not None and spill_sealed:
            for layer_i in range(self._spec.num_layers):
                self._flashcore_pager.spill_sealed_blocks_batch(
                    layer_i,
                    spill_sealed,
                    persistent_ids=spill_persistent,
                    digests16=spill_digests,
                )
            self._spilled_persistent_ids.update(spill_persistent)

        self._sealed_transitions += len(to_seal_logical)
        self._offload_sealed_groups(request_id, req, digests)
        return len(to_seal_logical) + len(reused_pairs)

    def _offload_sealed_groups(
        self,
        request_id: str,
        req: _RequestLedger,
        digests: Sequence[bytes],
    ) -> int:
        """Promote aligned 8-block (128-token) sealed groups to the SealKV Tiered RAM store."""
        tier = self._tiered
        if tier is None:
            return 0
        # Align cold groups to multiples of 8 logical blocks (128 tokens) so no cold group
        # ever crosses a 128-token-aligned DCA chunk boundary.
        first_aligned = div_ceil(self._spec.sink_blocks, SEALKV_TIERED_GROUP_BLOCKS) * (
            SEALKV_TIERED_GROUP_BLOCKS
        )
        max_blocks = len(req.signed_blocks)
        offloaded = 0
        torch = require_torch(capability="sealkv")
        sk_all = self._pool.sealed_k_tensor
        sv_all = self._pool.sealed_v_tensor
        signs = self._pool.signs_tensor

        for b0 in range(
            first_aligned, max_blocks - SEALKV_TIERED_GROUP_BLOCKS + 1, SEALKV_TIERED_GROUP_BLOCKS
        ):
            window_entries = req.signed_blocks[b0 : b0 + SEALKV_TIERED_GROUP_BLOCKS]
            if not all(e < 0 for e in window_entries):
                continue
            token_start = b0 * SEALKV_BLOCK_SIZE
            token_end = token_start + SEALKV_TIERED_GROUP_TOKENS
            dca = tier.dca
            if dca is not None:
                start_chunk = token_start // dca.chunk_len
                if start_chunk != (token_end - 1) // dca.chunk_len:
                    continue
                dca_chunk_id = start_chunk
            else:
                dca_chunk_id = 0

            group_idx = b0 // SEALKV_TIERED_GROUP_BLOCKS
            prefix_digest = (
                digests[b0 + SEALKV_TIERED_GROUP_BLOCKS - 1]
                if (
                    self._prefix is not None
                    and req.cache_sink
                    and (b0 + SEALKV_TIERED_GROUP_BLOCKS - 1) < len(digests)
                )
                else None
            )

            tier.directory.reap_retired()
            entry, is_hit = tier.directory.begin_seal(
                request_id,
                group_idx,
                token_start=token_start,
                token_count=SEALKV_TIERED_GROUP_TOKENS,
                dca_chunk_id=dca_chunk_id,
                prefix_digest=prefix_digest,
            )
            slot = entry.slot
            version = entry.version
            sealed_ids = [-e for e in window_entries]
            if not is_hit:
                try:
                    blk_t = torch.tensor([sealed_ids], dtype=torch.int32, device=self._pool.device)
                    for layer_idx in range(self._spec.num_layers):
                        tier.index_pool.build_from_sealed(
                            layer_idx,
                            [slot],
                            sk_all[layer_idx],
                            sv_all[layer_idx],
                            signs,
                            blk_t,
                            tok_counts=[SEALKV_TIERED_GROUP_TOKENS],
                            dca_chunk_ids=[dca_chunk_id],
                        )
                    d2h_ev = tier.host_store.store_groups_all_layers([slot], sk_all, sv_all, blk_t)
                    if d2h_ev is not None:
                        sync = getattr(d2h_ev, "synchronize", None)
                        if callable(sync):
                            sync()
                    tier.directory.commit_publish(request_id, group_idx, entry, event=d2h_ev)
                except BaseException:
                    tier.directory.abort_seal(entry)
                    raise

            # Free the 8 temporary GPU sealed blocks and clear their entries in signed_blocks
            for sid in sealed_ids:
                self._sealed_blocks.free(sid)
            for off in range(SEALKV_TIERED_GROUP_BLOCKS):
                req.signed_blocks[b0 + off] = 0
            req.cold_groups.append(
                (group_idx, slot, version, token_start, SEALKV_TIERED_GROUP_TOKENS, dca_chunk_id)
            )
            offloaded += 1
        return offloaded

    def signed_block_table_tensor(self, request_ids: Sequence[str]) -> tuple[Tensor, Tensor]:
        """Build padded ``(block_table, kv_lengths)`` int32 tensors on the pool device."""
        torch = require_torch(capability="sealkv")
        rows = [self._requests[rid].signed_blocks for rid in request_ids]
        lens = [len(self._requests[rid].token_ids) for rid in request_ids]
        max_blks = max((len(r) for r in rows), default=1)
        padded = [r + [0] * (max_blks - len(r)) for r in rows]
        bt = torch.tensor(padded, dtype=torch.int32, device=self._pool.device)
        kv_len = torch.tensor(lens, dtype=torch.int32, device=self._pool.device)
        return bt, kv_len

    def export_rdma_sealed_blocks(
        self,
        request_id: str,
        layer_id: int,
        *,
        align_bytes: int | None = None,
    ) -> tuple[Tensor, Tensor, RdmaSlabDescriptor]:
        """Pack a request's sealed middle blocks into 4 KiB-aligned GPU RDMA slabs (zero CPU)."""
        torch = require_torch(capability="sealkv")
        req = self._requests[request_id]
        sealed_ids = [-entry for entry in req.signed_blocks if entry < 0]
        ids_t = torch.tensor(sealed_ids, dtype=torch.int32, device=self._pool.device)
        return self._pool.pack_rdma_slab(layer_id, ids_t, align_bytes=align_bytes)

    def import_rdma_sealed_blocks(
        self,
        layer_id: int,
        k_slab: Tensor,
        v_slab: Tensor,
        descriptor: RdmaSlabDescriptor,
    ) -> tuple[int, ...]:
        """Allocate destination sealed blocks and scatter incoming RDMA slabs directly on GPU."""
        torch = require_torch(capability="sealkv")
        count = len(descriptor.block_ids)
        dst_ids = _allocate_blocks(self._sealed_blocks, count, "sealed")
        try:
            dst_t = torch.tensor(dst_ids, dtype=torch.int32, device=self._pool.device)
            self._pool.unpack_rdma_slab(layer_id, k_slab, v_slab, dst_t, descriptor)
        except BaseException:
            for dst_id in dst_ids:
                self._sealed_blocks.free(dst_id)
            raise
        return tuple(dst_ids)

    def release(self, request_id: str) -> None:
        """Release all raw, sealed, and cold host blocks held by a completed request."""
        self._pending.pop(request_id, None)
        req = self._requests.pop(request_id, None)
        if req is None:
            return
        self._free_signed_blocks(req.signed_blocks)
        if self._persistent_blocks is not None:
            for entry in req.persistent_blocks:
                if entry < 0:
                    self._persistent_blocks.free(-entry)
        self._release_tiered_groups(request_id, req)

    def has_request(self, request_id: str) -> bool:
        """Return True if ``request_id`` is currently tracked (active or pending)."""
        return request_id in self._requests or request_id in self._pending

    def ensure_capacity(self, request_id: str, total_tokens: int) -> None:
        """Activate a pending request or extend raw tail blocks up to ``total_tokens``."""
        if request_id in self._pending:
            self._activate_pending(request_id, total_tokens)
        req = self._requests[request_id]
        need = div_ceil(max(1, total_tokens), SEALKV_BLOCK_SIZE)
        extra = max(0, need - len(req.signed_blocks))
        new_raw = _allocate_blocks(self._raw_blocks, extra, "raw")
        req.signed_blocks.extend(new_raw)
        req.persistent_blocks.extend(new_raw)

    def trim_tail(self, request_id: str) -> None:
        """Free any speculative tail blocks beyond committed ``len(token_ids)``."""
        req = self._requests.get(request_id)
        if req is None:
            return
        need = div_ceil(max(1, max(len(req.token_ids), req.computed_tokens)), SEALKV_BLOCK_SIZE)
        while len(req.signed_blocks) > need:
            entry = req.signed_blocks.pop()
            if entry > 0:
                self._raw_blocks.free(entry)
            elif entry < 0:
                self._sealed_blocks.free(-entry)
            if len(req.persistent_blocks) > len(req.signed_blocks):
                p_entry = req.persistent_blocks.pop()
                if p_entry < 0 and self._persistent_blocks is not None:
                    self._persistent_blocks.free(-p_entry)

    def make_graph_view(
        self,
        layer_id_to_idx: Mapping[int, int],
        graph_bufs: SealKVGraphBuffers,
        bucket: int,
        *,
        flashcore_active: bool = False,
    ) -> SealKVStepAdapter:
        """Build a fixed-address :class:`SealKVStepAdapter` for CUDA Graph capture/replay."""
        return SealKVStepAdapter(
            pool=self._pool,
            layer_id_to_idx=layer_id_to_idx,
            block_table=graph_bufs.block_table[:bucket],
            kv_lengths=graph_bufs.kv_lengths[:bucket],
            request_of_row=graph_bufs.req_of_row[:bucket],
            row_positions=graph_bufs.row_positions[:bucket],
            is_decode=True,
            slot_mapping=graph_bufs.slot_mapping[:bucket],
            graph_mode=True,
            index_block_table=graph_bufs.index_block_table[:bucket],
            flashcore_pager=self._flashcore_pager,
            flashcore_active=flashcore_active and self._flashcore_pager is not None,
        )

    def can_run_ahead_request(self, request_id: str) -> bool:
        """Return True if ``request_id`` can safely run one decode step ahead asynchronously.

        True for 15 of every 16 tokens (staying inside an already-allocated raw tail block
        without crossing a 16-token block boundary that triggers allocation or sealing).
        """
        req = self._requests.get(request_id)
        if req is None or not req.signed_blocks or req.signed_blocks[-1] <= 0:
            return False
        next_len = len(req.token_ids) + 1
        # Stay strictly inside current raw block so neither step N nor N+1 crosses a boundary.
        return (next_len % SEALKV_BLOCK_SIZE) != 0 and (next_len + 1) <= len(
            req.signed_blocks
        ) * SEALKV_BLOCK_SIZE

    def can_overlap_decode(
        self,
        request_ids: Sequence[str],
        start_positions: Sequence[int],
    ) -> bool:
        """Return True if all requests in a decode step stay within allocated raw tail blocks."""
        if self._tiered is not None and self.has_cold_groups(request_ids):
            return False
        for rid, pos in zip(request_ids, start_positions, strict=True):
            req = self._requests.get(rid)
            if req is None or not req.signed_blocks or req.signed_blocks[-1] <= 0:
                return False
            kv_len = int(pos) + 1
            if kv_len > len(req.signed_blocks) * SEALKV_BLOCK_SIZE:
                return False
            if (kv_len % SEALKV_BLOCK_SIZE) == 0:
                return False
        return True

    def stage_graph_decode(
        self,
        request_ids: Sequence[str],
        kv_lengths: Sequence[int],
        positions: Sequence[int],
        bucket: int,
        graph_bufs: SealKVGraphBuffers,
        *,
        slot: int = 0,
    ) -> None:
        """Copy per-step SealKV decode metadata into fixed CUDA Graph buffers (zero alloc)."""
        count = len(request_ids)
        h_bt_full, h_len_full, h_pos_full = graph_bufs.host_staging_slot(slot)
        h_idx_bt_full = graph_bufs.host_index_block_table_slot(slot)
        h_slot_full = graph_bufs.host_slot_mapping_slot(slot)
        h_bt = h_bt_full[:bucket]
        h_idx_bt = h_idx_bt_full[:bucket]
        h_len = h_len_full[:bucket]
        h_pos = h_pos_full[:bucket]
        h_slot = h_slot_full[:bucket]
        h_bt_np = h_bt.numpy()
        h_idx_bt_np = h_idx_bt.numpy()
        h_len_np = h_len.numpy()
        h_pos_np = h_pos.numpy()
        h_slot_np = h_slot.numpy()
        h_bt_np.fill(0)
        h_idx_bt_np.fill(0)
        h_len_np.fill(1)
        h_pos_np.fill(0)
        h_slot_np.fill(-1)
        max_blks = graph_bufs.max_blocks
        for idx in range(count):
            rid = request_ids[idx]
            kv_len = int(kv_lengths[idx])
            pos = int(positions[idx])
            self.ensure_capacity(rid, kv_len)
            req = self._requests[rid]
            blocks = req.signed_blocks
            p_blocks = req.persistent_blocks if req.persistent_blocks else blocks
            n_copy = min(len(blocks), max_blks)
            if n_copy > 0:
                h_bt_np[idx, :n_copy] = blocks[:n_copy]
                h_idx_bt_np[idx, :n_copy] = p_blocks[:n_copy]
            h_len_np[idx] = kv_len
            h_pos_np[idx] = pos
            blk_idx = pos // SEALKV_BLOCK_SIZE
            phys = blocks[blk_idx] if blk_idx < len(blocks) else 0
            h_slot_np[idx] = (
                phys * SEALKV_BLOCK_SIZE + (pos % SEALKV_BLOCK_SIZE) if phys > 0 else -1
            )
        graph_bufs.block_table[:bucket].copy_(h_bt, non_blocking=True)
        if self._flashcore_pager is not None:
            graph_bufs.index_block_table[:bucket].copy_(h_idx_bt, non_blocking=True)
        graph_bufs.kv_lengths[:bucket].copy_(h_len, non_blocking=True)
        graph_bufs.row_positions[:bucket].copy_(h_pos, non_blocking=True)
        graph_bufs.slot_mapping[:bucket].copy_(h_slot, non_blocking=True)

    def make_step_view(
        self,
        request_ids: Sequence[str],
        layer_id_to_idx: Mapping[int, int],
        kv_lengths: Sequence[int],
        request_of_row: Tensor,
        row_positions: Tensor,
        *,
        is_decode: bool,
        host_rows: tuple[int, ...] | None = None,
        flashcore_active: bool = False,
    ) -> SealKVStepAdapter:
        """Construct a per-step :class:`SealKVStepAdapter` for ``ForwardContext.sealkv``."""
        for rid, length in zip(request_ids, kv_lengths, strict=True):
            self.ensure_capacity(rid, length)
        torch = require_torch(capability="sealkv")
        rows = [self._requests[rid].signed_blocks for rid in request_ids]
        p_rows = [
            (self._requests[rid].persistent_blocks or self._requests[rid].signed_blocks)
            for rid in request_ids
        ]
        has_sealed = any(b < 0 for r in rows for b in r) or any(b < 0 for r in p_rows for b in r)
        max_blks = max((len(r) for r in rows), default=1)
        padded = [r + [0] * (max_blks - len(r)) for r in rows]
        bt = torch.tensor(padded, dtype=torch.int32, device=self._pool.device)
        idx_bt: Tensor | None = None
        if self._flashcore_pager is not None:
            p_padded = [r + [0] * (max_blks - len(r)) for r in p_rows]
            idx_bt = torch.tensor(p_padded, dtype=torch.int32, device=self._pool.device)
        kv_len = torch.tensor(list(kv_lengths), dtype=torch.int32, device=self._pool.device)
        req_idx = request_of_row.long()
        pos = row_positions.long()
        phys = bt[req_idx, pos // SEALKV_BLOCK_SIZE].long()
        slot_mapping = torch.where(
            phys > 0, phys * SEALKV_BLOCK_SIZE + (pos % SEALKV_BLOCK_SIZE), -1
        ).contiguous()
        cold_slots: Tensor | None = None
        cold_meta: tuple[tuple[tuple[int, int, int, int, int, int], ...], ...] = ()
        if self._tiered is not None and self.has_cold_groups(request_ids):
            self._tiered.fwd_counter += 1
            cold_rows = [tuple(self._requests[rid].cold_groups) for rid in request_ids]
            cold_meta = tuple(cold_rows)
            max_cold = max((len(r) for r in cold_rows), default=0)
            if max_cold > 0:
                padded_cold = [[g[1] for g in r] + [0] * (max_cold - len(r)) for r in cold_rows]
                cold_slots = torch.tensor(padded_cold, dtype=torch.int32, device=self._pool.device)
        return SealKVStepAdapter(
            pool=self._pool,
            layer_id_to_idx=layer_id_to_idx,
            block_table=bt,
            kv_lengths=kv_len,
            request_of_row=request_of_row,
            row_positions=row_positions,
            is_decode=is_decode,
            slot_mapping=slot_mapping,
            has_sealed=has_sealed,
            host_rows=host_rows,
            host_lengths=tuple(int(v) for v in kv_lengths),
            unseal=(
                SealKVUnsealPlan.of(rows, self._pool.device)
                if has_sealed and not is_decode and max(host_rows or (0,)) >= 512
                else None
            ),
            index_block_table=idx_bt,
            flashcore_pager=self._flashcore_pager,
            flashcore_active=flashcore_active and is_decode and self._flashcore_pager is not None,
            tiered=self._tiered,
            cold_slots=cold_slots,
            cold_meta=cold_meta,
        )


def _gather_hot_kv_for_request(
    pool: SealKVPool,
    pool_idx: int,
    block_table_row: Tensor,
    kv_len: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Gather all non-zero hot (raw + GPU sealed) tokens for one request in FP32.

    Returns ``(k_hot, v_hot, tok_positions)`` with shapes ``[T_hot, Hkv, D]``,
    ``[T_hot, Hkv, D]``, and ``[T_hot]`` (int64).
    """
    torch = require_torch(capability="sealkv")
    buf = pool.buffers(pool_idx)
    spec = pool.spec
    dev = buf.raw_k.device
    max_blk = min(int(block_table_row.shape[0]), div_ceil(kv_len, SEALKV_BLOCK_SIZE))
    if max_blk <= 0:
        return (
            torch.empty((0, spec.num_kv_heads, spec.head_dim), dtype=torch.float32, device=dev),
            torch.empty((0, spec.num_kv_heads, spec.head_dim), dtype=torch.float32, device=dev),
            torch.empty((0,), dtype=torch.int64, device=dev),
        )
    bt_slice = block_table_row[:max_blk]
    nz_idx = (bt_slice != 0).nonzero(as_tuple=False).flatten()
    if nz_idx.numel() == 0:
        return (
            torch.empty((0, spec.num_kv_heads, spec.head_dim), dtype=torch.float32, device=dev),
            torch.empty((0, spec.num_kv_heads, spec.head_dim), dtype=torch.float32, device=dev),
            torch.empty((0,), dtype=torch.int64, device=dev),
        )
    ids = bt_slice.index_select(0, nz_idx).long()  # [N_nz]
    raw_ids = ids.clamp_min(0)
    raw_k = buf.raw_k.index_select(0, raw_ids)
    raw_v = buf.raw_v.index_select(0, raw_ids)
    if buf.layout is KVLayoutKind.HND:
        raw_k = raw_k.transpose(1, 2)
        raw_v = raw_v.transpose(1, 2)
    k_blks = raw_k.float()
    v_blks = raw_v.float()

    is_sealed = ids < 0
    if bool(is_sealed.any().item()):
        sealed_ids = (-ids).clamp_min(0)
        k_un = sealkv_unseal_reference(
            buf.sealed_k.index_select(0, sealed_ids),
            buf.signs,
            head_dim=spec.head_dim,
            bits=spec.k_bits,
            dtype=torch.float32,
            codec=spec.codec,
        )
        v_un = sealkv_unseal_reference(
            buf.sealed_v.index_select(0, sealed_ids),
            buf.signs,
            head_dim=spec.head_dim,
            bits=spec.v_bits,
            dtype=torch.float32,
            codec=spec.codec,
        )
        sel_mask = is_sealed[:, None, None, None]
        k_blks = torch.where(sel_mask, k_un, k_blks)
        v_blks = torch.where(sel_mask, v_un, v_blks)

    n_nz = int(nz_idx.numel())
    tok_pos = (
        nz_idx.long().unsqueeze(1) * SEALKV_BLOCK_SIZE
        + torch.arange(SEALKV_BLOCK_SIZE, device=dev, dtype=torch.int64).unsqueeze(0)
    ).reshape(n_nz * SEALKV_BLOCK_SIZE)
    k_flat = k_blks.reshape(n_nz * SEALKV_BLOCK_SIZE, spec.num_kv_heads, spec.head_dim)
    v_flat = v_blks.reshape(n_nz * SEALKV_BLOCK_SIZE, spec.num_kv_heads, spec.head_dim)
    valid = tok_pos < kv_len
    return k_flat[valid], v_flat[valid], tok_pos[valid]


def _hot_partial_for_rows(
    q_intra: Tensor,
    k_hot: Tensor,
    v_hot: Tensor,
    tok_pos: Tensor,
    row_pos: Tensor,
    *,
    scale: float,
    window: int | None = None,
    q_succ: Tensor | None = None,
    q_inter: Tensor | None = None,
    dca: DualChunkAttentionConfig | None = None,
) -> PartialAttentionState:
    """Compute FP32 ``PartialAttentionState`` for rows ``[R, Hq, D]`` over hot tokens."""
    from ayaka.ops.attention_tiles import attention_partial, kv_tiles

    return PartialAttentionState(
        *attention_partial(
            q_intra,
            row_pos,
            kv_tiles(k_hot, v_hot, tok_pos),
            scale=scale,
            window=window,
            q_succ=q_succ,
            q_inter=q_inter,
            dca=dca,
        )
    )


def _hot_partial_relative(
    q: Tensor,
    rel_states: Tensor,
    rel_profile: Tensor,
    k_hot: Tensor,
    v_hot: Tensor,
    tok_pos: Tensor,
    row_pos: Tensor,
    *,
    scale: float,
    q_tile: int = 64,
    k_tile: int = 256,
) -> PartialAttentionState:
    """Tiled GQA FP32 partial attention with relative bias ``(dist < extent)``.

    Never materializes ``[R, H, T, D]``: tiles over queries and keys with branchless
    FP32 online-softmax accumulation and keeps K/V in native KV-head layout ``[tk, Hkv, D]``.
    """
    torch = require_torch(capability="sealkv")
    num_rows, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    t_hot = int(tok_pos.shape[0])
    if num_rows == 0 or t_hot == 0:
        return empty_partial(num_rows, num_heads, head_dim, device=q.device)
    h_kv = int(k_hot.shape[1])
    group_size = num_heads // h_kv
    extent = int(rel_profile.shape[1])
    tp_all = tok_pos.to(device=q.device, dtype=torch.int64)
    rp_all = row_pos.to(device=q.device, dtype=torch.int64)
    rel_prof_f = rel_profile.float() if extent > 0 else None

    u_out = torch.empty((num_rows, num_heads, head_dim), dtype=torch.float32, device=q.device)
    m_out = torch.empty((num_rows, num_heads), dtype=torch.float32, device=q.device)
    l_out = torch.empty((num_rows, num_heads), dtype=torch.float32, device=q.device)

    for q0 in range(0, num_rows, q_tile):
        q1 = min(num_rows, q0 + q_tile)
        rq = q1 - q0
        qf = q[q0:q1].float().reshape(rq, h_kv, group_size, head_dim) * scale
        rp = rp_all[q0:q1, None]  # [rq, 1]
        bias_tile = (
            torch.nn.functional.pad(torch.matmul(rel_states[q0:q1].float(), rel_prof_f), (0, 1))
            if rel_prof_f is not None
            else None
        )

        m_acc = torch.full((rq, num_heads), float("-inf"), dtype=torch.float32, device=q.device)
        l_acc = torch.zeros((rq, num_heads), dtype=torch.float32, device=q.device)
        u_acc = torch.zeros((rq, num_heads, head_dim), dtype=torch.float32, device=q.device)

        for k0 in range(0, t_hot, k_tile):
            k1 = min(t_hot, k0 + k_tile)
            tk = k1 - k0
            kf = k_hot[k0:k1].float()  # [tk, h_kv, D]
            vf = v_hot[k0:k1].float()  # [tk, h_kv, D]
            dist = rp - tp_all[None, k0:k1]  # [rq, tk]
            causal = dist >= 0

            scores = torch.einsum("rhgd,thd->rhgt", qf, kf).reshape(rq, num_heads, tk)
            if bias_tile is not None:
                idx = dist.clamp(0, extent)[:, None, :].expand(rq, num_heads, tk)
                scores = scores + bias_tile.gather(-1, idx)
            scores = scores.masked_fill(~causal[:, None, :], float("-inf"))

            m_blk = scores.amax(dim=-1)
            fin_blk = torch.isfinite(m_blk)
            m_new = torch.maximum(m_acc, m_blk)
            fin_new = torch.isfinite(m_new)
            safe_m_new = torch.where(fin_new, m_new, torch.zeros_like(m_new))
            alpha = torch.where(
                fin_new & torch.isfinite(m_acc),
                (m_acc - safe_m_new).exp(),
                torch.zeros_like(m_new),
            )
            w_blk = torch.where(
                fin_blk.unsqueeze(-1),
                (scores - safe_m_new.unsqueeze(-1)).exp(),
                torch.zeros_like(scores),
            )
            u_blk = torch.einsum(
                "rhgt,thd->rhgd", w_blk.reshape(rq, h_kv, group_size, tk), vf
            ).reshape(rq, num_heads, head_dim)
            u_acc = u_acc * alpha.unsqueeze(-1) + u_blk
            l_acc = l_acc * alpha + w_blk.sum(dim=-1)
            m_acc = torch.where(l_acc > 0.0, safe_m_new, torch.full_like(m_new, float("-inf")))

        u_out[q0:q1] = u_acc
        m_out[q0:q1] = m_acc
        l_out[q0:q1] = l_acc

    return PartialAttentionState(u=u_out, m=m_out, l=l_out)


def _unseal_cold_groups_for_request(
    pool: SealKVPool,
    tier: _SealKVTierState,
    pool_idx: int,
    entries: Sequence[tuple[int, int, int, int, int, int]],
    device: object,
) -> tuple[Tensor, Tensor, Tensor]:
    """Stage and unseal a small set of near cold groups overlapping ``rel_extent`` into FP32."""
    torch = require_torch(capability="sealkv")
    spec = pool.spec
    h_kv = spec.num_kv_heads
    head_dim = spec.head_dim
    if not entries:
        return (
            torch.empty((0, h_kv, head_dim), dtype=torch.float32, device=device),
            torch.empty((0, h_kv, head_dim), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.int64, device=device),
        )
    signs = pool.buffers(pool_idx).signs
    k_rec = sealkv_record_bytes(head_dim, spec.k_bits)
    v_rec = sealkv_record_bytes(head_dim, spec.v_bits)
    max_stage = max(1, tier.host_store.max_stage_groups)
    k_chunks: list[Tensor] = []
    v_chunks: list[Tensor] = []
    p_chunks: list[Tensor] = []
    for c0 in range(0, len(entries), max_stage):
        sub = entries[c0 : c0 + max_stage]
        g_cnt = len(sub)
        slots_kv = (
            torch.tensor([g[1] for g in sub], dtype=torch.int32, device=device)
            .view(1, 1, g_cnt)
            .expand(1, h_kv, g_cnt)
            .contiguous()
        )
        slab_k, slab_v, ev = tier.host_store.stage_layer_slab(pool_idx, 0, slots_kv)
        tier.host_store.wait_slab(ev)
        total_blks = h_kv * g_cnt * SEALKV_TIERED_GROUP_BLOCKS
        k_un = (
            sealkv_unseal_reference(
                slab_k.reshape(total_blks, 1, k_rec),
                signs,
                head_dim=head_dim,
                bits=spec.k_bits,
                dtype=torch.float32,
                codec=spec.codec,
            )
            .reshape(h_kv, g_cnt, SEALKV_TIERED_GROUP_TOKENS, head_dim)
            .permute(1, 2, 0, 3)
            .contiguous()
        )
        v_un = (
            sealkv_unseal_reference(
                slab_v.reshape(total_blks, 1, v_rec),
                signs,
                head_dim=head_dim,
                bits=spec.v_bits,
                dtype=torch.float32,
                codec=spec.codec,
            )
            .reshape(h_kv, g_cnt, SEALKV_TIERED_GROUP_TOKENS, head_dim)
            .permute(1, 2, 0, 3)
            .contiguous()
        )
        tier.host_store.mark_slab_consumed(0)
        for i, entry in enumerate(sub):
            start_tok, tok_count = int(entry[3]), int(entry[4])
            k_chunks.append(k_un[i, :tok_count])
            v_chunks.append(v_un[i, :tok_count])
            p_chunks.append(
                torch.arange(start_tok, start_tok + tok_count, dtype=torch.int64, device=device)
            )
    return torch.cat(k_chunks, dim=0), torch.cat(v_chunks, dim=0), torch.cat(p_chunks, dim=0)


@dataclass(frozen=True, slots=True)
class SealKVStepAdapter:
    """Implements :class:`~ayaka.ops.kvcache.SealKVStepView` for one forward step."""

    pool: SealKVPool
    layer_id_to_idx: Mapping[int, int]
    block_table: Tensor
    kv_lengths: Tensor
    request_of_row: Tensor
    row_positions: Tensor
    is_decode: bool
    slot_mapping: Tensor | None = None
    has_sealed: bool = True
    host_rows: tuple[int, ...] | None = None
    host_lengths: tuple[int, ...] | None = None
    graph_mode: bool = False
    unseal: SealKVUnsealPlan | None = None
    index_block_table: Tensor | None = None
    flashcore_pager: FlashCorePager | None = None
    flashcore_active: bool = False
    tiered: _SealKVTierState | None = None
    cold_slots: Tensor | None = None
    cold_meta: tuple[tuple[tuple[int, int, int, int, int, int], ...], ...] = ()

    def has_layer(self, layer_id: int) -> bool:
        return layer_id in self.layer_id_to_idx

    def raw_store_target(self, layer_id: int) -> tuple[Tensor, Tensor, object, Tensor] | None:
        """Return ``(raw_k, raw_v, layout, slot_mapping)`` for fused QKV+RoPE+store."""
        if self.slot_mapping is None or layer_id not in self.layer_id_to_idx:
            return None
        buf = self.pool.buffers(self.layer_id_to_idx[layer_id])
        return buf.raw_k, buf.raw_v, buf.layout, self.slot_mapping

    def store_raw(self, layer_id: int, k: Tensor, v: Tensor) -> None:
        pool_idx = self.layer_id_to_idx[layer_id]
        self.pool.store_raw(
            pool_idx,
            k,
            v,
            self.block_table,
            self.request_of_row,
            self.row_positions,
            slot_mapping=self.slot_mapping,
        )

    def _attend_tiered(
        self,
        pool_idx: int,
        q_intra: Tensor,
        out: Tensor,
        *,
        scale: float,
        window: int | None = None,
        sinks: Tensor | None = None,
        q_succ: Tensor | None = None,
        q_inter: Tensor | None = None,
        dca: DualChunkAttentionConfig | None = None,
    ) -> None:
        """Exact FP32 online-softmax merge of hot GPU blocks + SealKV Tiered cold host groups."""
        torch = require_torch(capability="sealkv")
        tier = self.tiered
        num_reqs = int(self.kv_lengths.shape[0])

        # Fast batched decode path: 1 row per request in request order with cold slots
        if (
            self.is_decode
            and tier is not None
            and self.cold_slots is not None
            and int(q_intra.shape[0]) == num_reqs
        ):
            hot_parts: list[PartialAttentionState] = []
            for b in range(num_reqs):
                kv_len = int(self.kv_lengths[b].item())
                k_h, v_h, t_h = _gather_hot_kv_for_request(
                    self.pool, pool_idx, self.block_table[b], kv_len
                )
                hot_parts.append(
                    _hot_partial_for_rows(
                        q_intra[b : b + 1],
                        k_h,
                        v_h,
                        t_h,
                        self.row_positions[b : b + 1],
                        scale=scale,
                        window=window,
                        q_succ=None if q_succ is None else q_succ[b : b + 1],
                        q_inter=None if q_inter is None else q_inter[b : b + 1],
                        dca=dca,
                    )
                )
            hot_batch = PartialAttentionState(
                u=torch.cat([p.u for p in hot_parts], dim=0),
                m=torch.cat([p.m for p in hot_parts], dim=0),
                l=torch.cat([p.l for p in hot_parts], dim=0),
            )
            res, stats = tier.executor.attend_layer(
                pool_idx,
                q_intra,
                hot_batch,
                self.cold_slots,
                budget=tier.group_budget,
                scale=scale,
                mode=tier.read_mode,
                guard_policy=tier.guard_policy,
                eps=tier.guard_eps,
                sinks=sinks,
                q_succ=q_succ,
                q_inter=q_inter,
                q_positions=self.row_positions if dca is not None else None,
                dca=dca,
            )
            tier.groups_requested_total += stats.groups_requested_total
            tier.groups_read_total += stats.groups_read_total
            tier.guard_escalations_total += stats.escalations
            tier.guard_full_fallbacks_total += int(stats.full_fallback)
            out.copy_(res)
            return

        # General path (chunked prefill / mixed batches / DCA without cold groups)
        for b in range(num_reqs):
            kv_len = int(self.kv_lengths[b].item())
            row_idx = (self.request_of_row == b).nonzero(as_tuple=False).flatten()
            if row_idx.numel() == 0:
                continue
            k_h, v_h, t_h = _gather_hot_kv_for_request(
                self.pool, pool_idx, self.block_table[b], kv_len
            )
            r_pos = self.row_positions.index_select(0, row_idx)
            q_i_b = q_intra.index_select(0, row_idx)
            q_s_b = None if q_succ is None else q_succ.index_select(0, row_idx)
            q_t_b = None if q_inter is None else q_inter.index_select(0, row_idx)
            hot_part = _hot_partial_for_rows(
                q_i_b,
                k_h,
                v_h,
                t_h,
                r_pos,
                scale=scale,
                window=window,
                q_succ=q_s_b,
                q_inter=q_t_b,
                dca=dca,
            )
            cold_entries = self.cold_meta[b] if b < len(self.cold_meta) else ()
            if tier is None or not cold_entries:
                merged = merge_partials_fp32((hot_part,), sinks=sinks)
                out[row_idx] = finalize_partial(merged, dtype=out.dtype)
                continue

            # Filter causal cold groups (cold groups behind window end at or before min_row_pos)
            n_rows_b = int(row_idx.numel())
            min_p = int(r_pos.min().item())
            max_b_stage = max(1, tier.host_store.stats().max_batch)
            if all(g[3] + g[4] - 1 <= min_p for g in cold_entries):
                base_slots = torch.tensor(
                    [[g[1] for g in cold_entries]], dtype=torch.int32, device=q_intra.device
                )
                for r0 in range(0, n_rows_b, max_b_stage):
                    r1 = min(n_rows_b, r0 + max_b_stage)
                    cur_n = r1 - r0
                    hp_sub = PartialAttentionState(
                        u=hot_part.u[r0:r1],
                        m=hot_part.m[r0:r1],
                        l=hot_part.l[r0:r1],
                    )
                    res_sub, stats_b = tier.executor.attend_layer(
                        pool_idx,
                        q_i_b[r0:r1],
                        hp_sub,
                        base_slots.expand(cur_n, len(cold_entries)).contiguous(),
                        budget=tier.group_budget,
                        scale=scale,
                        mode=tier.read_mode,
                        guard_policy=tier.guard_policy,
                        eps=tier.guard_eps,
                        sinks=sinks,
                        q_succ=None if q_s_b is None else q_s_b[r0:r1],
                        q_inter=None if q_t_b is None else q_t_b[r0:r1],
                        q_positions=r_pos[r0:r1] if dca is not None else None,
                        dca=dca,
                    )
                    tier.groups_requested_total += stats_b.groups_requested_total
                    tier.groups_read_total += stats_b.groups_read_total
                    tier.guard_escalations_total += stats_b.escalations
                    tier.guard_full_fallbacks_total += int(stats_b.full_fallback)
                    out[row_idx[r0:r1]] = res_sub
            else:
                for local_r in range(n_rows_b):
                    p_val = int(r_pos[local_r].item())
                    eligible = [g[1] for g in cold_entries if g[3] + g[4] - 1 <= p_val]
                    hp_r = PartialAttentionState(
                        u=hot_part.u[local_r : local_r + 1],
                        m=hot_part.m[local_r : local_r + 1],
                        l=hot_part.l[local_r : local_r + 1],
                    )
                    if not eligible:
                        merged_r = merge_partials_fp32((hp_r,), sinks=sinks)
                        out[row_idx[local_r]] = finalize_partial(merged_r, dtype=out.dtype)[0]
                        continue
                    slots_r = torch.tensor([eligible], dtype=torch.int32, device=q_intra.device)
                    res_r, stats_r = tier.executor.attend_layer(
                        pool_idx,
                        q_i_b[local_r : local_r + 1],
                        hp_r,
                        slots_r,
                        budget=tier.group_budget,
                        scale=scale,
                        mode=tier.read_mode,
                        guard_policy=tier.guard_policy,
                        eps=tier.guard_eps,
                        sinks=sinks,
                        q_succ=None if q_s_b is None else q_s_b[local_r : local_r + 1],
                        q_inter=None if q_t_b is None else q_t_b[local_r : local_r + 1],
                        q_positions=r_pos[local_r : local_r + 1] if dca is not None else None,
                        dca=dca,
                    )
                    tier.groups_requested_total += stats_r.groups_requested_total
                    tier.groups_read_total += stats_r.groups_read_total
                    tier.guard_escalations_total += stats_r.escalations
                    tier.guard_full_fallbacks_total += int(stats_r.full_fallback)
                    out[row_idx[local_r]] = res_r[0]

    def attend(
        self,
        layer_id: int,
        q: Tensor,
        out: Tensor,
        *,
        scale: float,
        window: int | None = None,
        sinks: Tensor | None = None,
    ) -> None:
        pool_idx = self.layer_id_to_idx[layer_id]
        if self.tiered is not None and self.cold_slots is not None:
            self._attend_tiered(pool_idx, q, out, scale=scale, window=window, sinks=sinks)
            return
        if self.is_decode:
            if (
                self.flashcore_active
                and self.flashcore_pager is not None
                and self.flashcore_pager.is_paged_layer(layer_id)
            ):
                self.flashcore_pager.attend_layer(
                    pool_idx,
                    q,
                    self.block_table,
                    self.kv_lengths,
                    out,
                    scale=scale,
                    window=window,
                    sinks=sinks,
                )
                return
            self.pool.decode_attend(
                pool_idx,
                q,
                self.block_table,
                self.kv_lengths,
                out,
                scale=scale,
                window=window,
                sinks=sinks,
                graph_mode=self.graph_mode,
            )
        else:
            self.pool.ragged_attend(
                pool_idx,
                q,
                self.block_table,
                self.kv_lengths,
                self.request_of_row,
                self.row_positions,
                out,
                scale=scale,
                window=window,
                sinks=sinks,
                has_sealed=self.has_sealed,
                host_rows=self.host_rows,
                host_lengths=self.host_lengths,
                unseal=self.unseal,
            )

    def attend_dca(
        self,
        layer_id: int,
        q_intra: Tensor,
        q_succ: Tensor,
        q_inter: Tensor,
        dca: DualChunkAttentionConfig,
        out: Tensor,
        *,
        scale: float,
        sinks: Tensor | None = None,
    ) -> None:
        """Attend under 3-domain Dual Chunk Attention across hot GPU and cold host groups."""
        pool_idx = self.layer_id_to_idx[layer_id]
        self._attend_tiered(
            pool_idx,
            q_intra,
            out,
            scale=scale,
            sinks=sinks,
            q_succ=q_succ,
            q_inter=q_inter,
            dca=dca,
        )

    def attend_relative(
        self,
        layer_id: int,
        q: Tensor,
        rel_states: Tensor,
        rel_profile: Tensor,
        sinks: Tensor,
        out: Tensor,
        *,
        scale: float,
    ) -> None:
        """Relative-position attention over SealKV / SealKV Tiered (exact for Inkling 2).

        Exploits the exact property that ``rel_bias(dist) == 0`` for all tokens at
        ``dist >= rel_extent`` and Inkling 2 has no RoPE:
        - Hot GPU blocks and any near cold groups overlapping ``dist < rel_extent`` are scored
          with exact ``(rel_states @ rel_profile)[dist]`` into an FP32 partial state.
        - All far cold host groups (every token at ``dist >= rel_extent``) run verbatim through
          :class:`~ayaka.kvcache.sealkv_index.TieredSealKVExecutor` (Box4 ∩ Sphere resident index,
          mean-V tail, guard escalation, and fused CUDA slab decode) and merge with per-query
          ``sinks`` in FP32 online softmax.
        """
        torch = require_torch(capability="sealkv")
        if self.graph_mode or (q.is_cuda and torch.cuda.is_current_stream_capturing()):
            raise UnsupportedFeatureError(
                "SealKV relative attention inspects sequence lengths on the host and cannot be "
                "captured in a CUDA graph; pass --no-cuda-graph",
                context={"features": ("sealkv", "cuda_graph")},
            )
        pool_idx = self.layer_id_to_idx[layer_id]
        tier = self.tiered
        extent = int(rel_profile.shape[1])
        num_reqs = int(self.kv_lengths.shape[0])

        for b in range(num_reqs):
            kv_len = int(self.kv_lengths[b].item())
            row_idx = (self.request_of_row == b).nonzero(as_tuple=False).flatten()
            if row_idx.numel() == 0:
                continue
            r_pos = self.row_positions.index_select(0, row_idx)
            q_b = q.index_select(0, row_idx)
            rel_b = rel_states.index_select(0, row_idx)
            sinks_b = sinks.index_select(0, row_idx).float()

            k_h, v_h, t_h = _gather_hot_kv_for_request(
                self.pool, pool_idx, self.block_table[b], kv_len
            )
            hot_part = _hot_partial_relative(
                q_b, rel_b, rel_profile, k_h, v_h, t_h, r_pos, scale=scale
            )
            cold_entries = self.cold_meta[b] if b < len(self.cold_meta) else ()
            if tier is None or not cold_entries:
                merged = merge_partials_fp32((hot_part,), sinks=sinks_b)
                out[row_idx] = finalize_partial(merged, dtype=out.dtype)
                continue

            min_p = int(r_pos.min().item())
            max_p = int(r_pos.max().item())
            far_entries: list[tuple[int, int, int, int, int, int]] = []
            near_entries: list[tuple[int, int, int, int, int, int]] = []
            for entry in cold_entries:
                start_tok, tok_count = int(entry[3]), int(entry[4])
                end_tok = start_tok + tok_count - 1
                if end_tok <= min_p - extent:
                    far_entries.append(entry)
                elif start_tok <= max_p:
                    near_entries.append(entry)

            if near_entries:
                k_near, v_near, t_near = _unseal_cold_groups_for_request(
                    self.pool, tier, pool_idx, near_entries, q.device
                )
                near_reads = int(row_idx.numel()) * self.pool.spec.num_kv_heads * len(near_entries)
                tier.groups_requested_total += near_reads
                tier.groups_read_total += near_reads
                near_part = _hot_partial_relative(
                    q_b, rel_b, rel_profile, k_near, v_near, t_near, r_pos, scale=scale
                )
                hot_part = merge_partials_fp32((hot_part, near_part))

            if not far_entries:
                merged = merge_partials_fp32((hot_part,), sinks=sinks_b)
                out[row_idx] = finalize_partial(merged, dtype=out.dtype)
                continue

            n_rows_b = int(row_idx.numel())
            max_b_stage = max(1, tier.host_store.stats().max_batch)
            base_slots = torch.tensor(
                [[g[1] for g in far_entries]], dtype=torch.int32, device=q.device
            )
            for r0 in range(0, n_rows_b, max_b_stage):
                r1 = min(n_rows_b, r0 + max_b_stage)
                cur_n = r1 - r0
                hp_sub = PartialAttentionState(
                    u=hot_part.u[r0:r1],
                    m=hot_part.m[r0:r1],
                    l=hot_part.l[r0:r1],
                )
                res_sub, stats_b = tier.executor.attend_layer(
                    pool_idx,
                    q_b[r0:r1],
                    hp_sub,
                    base_slots.expand(cur_n, len(far_entries)).contiguous(),
                    budget=tier.group_budget,
                    scale=scale,
                    mode=tier.read_mode,
                    guard_policy=tier.guard_policy,
                    eps=tier.guard_eps,
                    sinks=sinks_b[r0:r1],
                )
                tier.groups_requested_total += stats_b.groups_requested_total
                tier.groups_read_total += stats_b.groups_read_total
                tier.guard_escalations_total += stats_b.escalations
                tier.guard_full_fallbacks_total += int(stats_b.full_fallback)
                out[row_idx[r0:r1]] = res_sub
