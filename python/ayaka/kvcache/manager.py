"""The one object the scheduler asks for KV blocks and recurrent state slots.

:class:`KVCacheManager` joins a :class:`~ayaka.kvcache.blocks.BlockPool` per KV
(or latent KV) group to one :class:`~ayaka.kvcache.table.BlockTable`, and
optionally pairs them with a :class:`~ayaka.kvcache.state_slots.StateSlotPool`
and :class:`~ayaka.kvcache.state_slots.StateCheckpointStore` for hybrid
linear-attention models. It is pure bookkeeping: it never touches a tensor.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol

from ayaka.core.errors import EngineError, UnsupportedFeatureError
from ayaka.kvcache._integrity import (
    plan_group_allocation,
    resolve_group_block_caps,
    verify_cache_integrity,
)
from ayaka.kvcache.blocks import BlockPool
from ayaka.kvcache.prefix.base import PrefixMatch
from ayaka.kvcache.resize import offload_evicted, plan_pool_resize, reallocate_storage
from ayaka.kvcache.state_slots import PADDING_STATE_SLOT, StateCheckpointStore, StateSlotPool
from ayaka.kvcache.storage.spec import KVGroup, LatentKVGroup, SparseIndexGroup
from ayaka.kvcache.table import BlockTable
from ayaka.utils.math_utils import div_ceil
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ayaka.core.types import RequestId, TokenId
    from ayaka.kvcache.disk_prefix import DiskPrefix
    from ayaka.kvcache.host_store import HostKVStore
    from ayaka.kvcache.prefix.base import PrefixCache
    from ayaka.kvcache.sealkv_manager import SealKVSessionManager
    from ayaka.kvcache.storage.pool import KVPool, LatentKVPool

__all__ = [
    "KVCacheManager",
    "KVCacheStats",
    "PrefixLookup",
    "PrefixTierStats",
    "PromoteObserver",
]

#: Callback invoked after promoting KV blocks from RAM or SSD: ``(tier, nbytes, busy_s, total_s)``.
type PromoteObserver = Callable[[Literal["ram", "ssd"], int, float, float], None]


@dataclass(frozen=True, slots=True)
class PrefixLookup:
    """Read-only per-tier coverage of a prompt's cached prefix, without promoting any block."""

    vram_tokens: int = 0
    ram_tokens: int = 0
    disk_tokens: int = 0
    ram_bytes: int = 0
    disk_bytes: int = 0

    @property
    def total_tokens(self) -> int:
        """Total cached prefix tokens across VRAM, Host RAM, and local SSD."""
        return self.vram_tokens + self.ram_tokens + self.disk_tokens


@dataclass(frozen=True, slots=True)
class PrefixTierStats:
    """Per-tier prefix restoration telemetry across VRAM, Host RAM, and local SSD."""

    vram_hit_blocks: int
    ram_promoted_blocks: int
    disk_promoted_blocks: int
    ram_promoted_bytes: int
    disk_promoted_bytes: int
    ram_batch_promotes: int
    cost_gate_skips: int
    promote_calls: int
    promote_ms_total: float
    sealkv_snapshot_hits: int
    sealkv_snapshot_blocks: int


@dataclass(frozen=True, slots=True)
class KVCacheStats:
    """A snapshot of the cache's occupancy."""

    num_requests: int
    usable_blocks: tuple[int, ...]
    free_blocks: tuple[int, ...]
    evictions: int
    cached_blocks: tuple[int, ...] = ()
    lookups: int = 0
    hit_tokens: int = 0
    state_slots_used: int = 0
    state_slots_free: int = 0
    state_checkpoint_bytes: int = 0
    state_checkpoint_hits: int = 0
    state_checkpoint_misses: int = 0

    @property
    def used_blocks(self) -> tuple[int, ...]:
        """Blocks held by requests, per group."""
        return tuple(
            total - free for total, free in zip(self.usable_blocks, self.free_blocks, strict=True)
        )

    @property
    def utilization(self) -> float:
        """Share of the most loaded group's usable blocks that requests hold, in ``[0, 1]``."""
        return max(
            (
                used / total
                for used, total in zip(self.used_blocks, self.usable_blocks, strict=True)
            ),
            default=0.0,
        )


@dataclass(slots=True)
class _Chain:
    """The digests of a request's full blocks, and how many of its blocks are registered."""

    parent: bytes
    digests: list[bytes] = field(default_factory=list[bytes])
    registered: int = 0


class _ExternalLedger(Protocol):
    """Read-only access when the scheduler owns KV allocation and prefix state."""

    def stats(self) -> KVCacheStats: ...
    def check_integrity(self) -> None: ...
    def cached_prefix_blocks(self, token_ids: Sequence[TokenId], salt: str | None) -> int: ...


class KVCacheManager:
    """Hands blocks and recurrent state slots to requests, all groups or none."""

    def __init__(
        self,
        groups: Sequence[KVGroup | LatentKVGroup | SparseIndexGroup],
        num_blocks: Sequence[int],
        *,
        max_requests: int,
        max_blocks_per_request: int,
        prefix: PrefixCache | None = None,
        host_store: HostKVStore | None = None,
        pools: Sequence[KVPool | LatentKVPool] | None = None,
        state_slots: StateSlotPool | None = None,
        state_checkpoints: StateCheckpointStore | None = None,
    ) -> None:
        if not groups:
            raise ValueError("at least one KV group is required")
        if len(num_blocks) != len(groups):
            raise ValueError(
                f"{len(groups)} groups need {len(groups)} block counts, got {len(num_blocks)}"
            )
        sizes = {group.spec.block_size for group in groups}
        if len(sizes) != 1:
            raise ValueError(f"every group must use the same block_size, got {sorted(sizes)}")
        self._groups: tuple[KVGroup | LatentKVGroup | SparseIndexGroup, ...] = tuple(groups)
        self._block_size = sizes.pop()
        self._group_block_caps = resolve_group_block_caps(self._groups, self._block_size)
        if prefix is not None and prefix.block_size != self._block_size:
            raise ValueError(
                f"the prefix cache hashes blocks of {prefix.block_size} tokens, "
                f"the groups use {self._block_size}"
            )
        if pools is not None and len(pools) != len(groups):
            raise ValueError(
                f"{len(groups)} groups need {len(groups)} storage pools, got {len(pools)}"
            )
        if state_slots is not None and state_slots.usable_slots < max_requests:
            raise ValueError(
                f"state slot pool has {state_slots.usable_slots} usable slots, "
                f"fewer than max_requests={max_requests}"
            )
        self._pools = tuple(BlockPool(count) for count in num_blocks)
        self._storage_pools: tuple[KVPool | LatentKVPool, ...] | None = (
            tuple(pools) if pools is not None else None
        )
        self._host_store: HostKVStore | None = host_store
        self._disk: DiskPrefix | None = None
        self._sealkv: SealKVSessionManager | None = None
        self._seal_chunk = 0
        self._seal_whole_chunks = False
        self._external: _ExternalLedger | None = None
        self._table = BlockTable(len(self._groups), max_requests, max_blocks_per_request)
        self._committed: dict[RequestId, int] = {}
        self._prefix = prefix
        self._state_slots = state_slots
        self._state_checkpoints = state_checkpoints
        self._chains: dict[RequestId, _Chain] = {}
        self._lookups = 0
        self._hit_tokens = 0
        self._vram_hit_blocks = 0
        self._ram_promoted_blocks = 0
        self._disk_promoted_blocks = 0
        self._ram_promoted_bytes = 0
        self._disk_promoted_bytes = 0
        self._ram_batch_promotes = 0
        self._cost_gate_skips = 0
        self._promote_calls = 0
        self._promote_ms_total = 0.0
        self._sealkv_snapshot_hits = 0
        self._sealkv_snapshot_blocks = 0
        self._promote_observer: PromoteObserver | None = None
        self._wire_eviction_hooks()

    def set_promote_observer(self, observer: PromoteObserver | None) -> None:
        """Register a callback invoked after RAM or SSD prefix promotes with transfer timings."""
        self._promote_observer = observer

    def _wire_eviction_hooks(self) -> None:
        if self._host_store is None or self._storage_pools is None:
            for pool in self._pools:
                pool.set_eviction_hook(None)
            return
        host_store = self._host_store
        for group_idx, (pool, kv_pool) in enumerate(
            zip(self._pools, self._storage_pools, strict=True)
        ):

            def _hook(
                block_id: int,
                digest: bytes,
                g: int = group_idx,
                src: KVPool | LatentKVPool = kv_pool,
            ) -> None:
                host_store.offload(g, block_id, digest, src)

            pool.set_eviction_hook(_hook)

    def attach_storage(
        self,
        pools: Sequence[KVPool | LatentKVPool],
        host_store: HostKVStore | None = None,
        *,
        sealed_budget_bytes: int | None = None,
    ) -> None:
        """Bind storage pools (and optional host-RAM tier) to this manager."""
        if len(pools) != len(self._groups):
            raise ValueError(
                f"{len(self._groups)} groups need {len(self._groups)} storage pools, "
                f"got {len(pools)}"
            )
        if self._sealkv is not None:
            # Generic swap works on logical IDs and must never index the physical raw ring.
            if host_store is not None:
                from ayaka.kvcache.storage.pool import KVPool

                if not isinstance(pools[0], KVPool):
                    raise TypeError("SealKV host tier requires a standard KVPool")
                self._sealkv.attach_host(
                    host_store, pools[0], sealed_budget_bytes=sealed_budget_bytes
                )
            self._host_store = host_store
            return
        self._storage_pools = tuple(pools)
        if host_store is not None:
            self._host_store = host_store
        self._wire_eviction_hooks()

    @property
    def sealkv_sealed_block_bytes(self) -> int | None:
        """Byte size of one SealKV sealed middle block across layers, or ``None``."""
        if self._sealkv is None:
            return None
        return self._sealkv.sealed_block_bytes

    @property
    def sealkv_manager(self) -> SealKVSessionManager | None:
        """Attached VRAM SealKV lifecycle manager, when SealKV compression is active."""
        return self._sealkv

    def attach_sealkv(
        self, manager: SealKVSessionManager, *, chunk_tokens: int, whole_chunks: bool = False
    ) -> None:
        """Use the physical pool's digest namespace for all scheduler prefix decisions."""
        if self._chains or self._committed or self.prefix_lookahead:
            raise EngineError("SealKV requires a fresh cache without prefix lookahead")
        self._sealkv = manager
        self._prefix = manager.prefix_cache
        self._seal_whole_chunks = whole_chunks
        self._seal_chunk = max(
            self._block_size, (chunk_tokens // self._block_size) * self._block_size
        )

    def _reusable_seal_blocks(self, count: int) -> int:
        """Avoid changing MoE GEMM shapes by resuming inside a prefill chunk.

        A sealed snapshot cannot be shortened in the middle. Only its raw sink
        can be reused independently if the snapshot ends off the chunk boundary.
        """
        if not self._seal_whole_chunks or self._sealkv is None:
            return count
        blocks = self._seal_chunk // self._block_size
        if count % blocks == 0:
            return count
        sink = min(count, self._sealkv.spec.sink_blocks)
        return sink - sink % blocks

    def prefix_chunk_size(self, prefix: PrefixMatch, proposed: int) -> int:
        """Keep cold prefill boundaries when a sink hit ends inside a chunk.

        A later boundary would expose raw rather than sealed K/V to later queries.
        """
        if not self._seal_chunk:
            return proposed
        return min(proposed, self._seal_chunk - prefix.num_tokens % self._seal_chunk)

    def attach_disk(self, disk: DiskPrefix) -> None:
        """Attach a single-group, write-through text prefix store (including hybrid models)."""
        if (
            len(self._pools) != 1
            or not self.prefix_caching
            or (self._state_slots is not None and self._state_checkpoints is None)
        ):
            raise EngineError("disk KV requires one text prefix group")
        self._disk = disk

    @property
    def disk_prefix(self) -> DiskPrefix | None:
        return self._disk

    def tier_stats(self) -> PrefixTierStats:
        """Return cumulative prefix restoration telemetry across VRAM, RAM, and SSD."""
        return PrefixTierStats(
            vram_hit_blocks=self._vram_hit_blocks,
            ram_promoted_blocks=self._ram_promoted_blocks,
            disk_promoted_blocks=self._disk_promoted_blocks,
            ram_promoted_bytes=self._ram_promoted_bytes,
            disk_promoted_bytes=self._disk_promoted_bytes,
            ram_batch_promotes=self._ram_batch_promotes,
            cost_gate_skips=self._cost_gate_skips,
            promote_calls=self._promote_calls,
            promote_ms_total=self._promote_ms_total,
            sealkv_snapshot_hits=self._sealkv_snapshot_hits,
            sealkv_snapshot_blocks=self._sealkv_snapshot_blocks,
        )

    def detach_storage(self) -> None:
        """Drop the storage pools, so a shut-down engine holds no KV memory while referenced."""
        if self._sealkv is not None:
            self._sealkv.detach_host()
        if self._state_checkpoints is not None:
            self._state_checkpoints.detach_disk()
        self._storage_pools = None
        self._sealkv = None
        self._seal_chunk = 0
        self._seal_whole_chunks = False
        self._disk = None
        self._host_store = None
        self._wire_eviction_hooks()

    @property
    def host_store(self) -> HostKVStore | None:
        """Attached host-RAM KV cache store, or ``None`` when disabled."""
        return self._host_store

    @property
    def storage_pools(self) -> tuple[KVPool | LatentKVPool, ...] | None:
        """Attached tensor storage pools, or ``None`` for bookkeeping-only instances."""
        return self._storage_pools

    # -- reading ---------------------------------------------------------------------------

    @property
    def groups(self) -> tuple[KVGroup | LatentKVGroup | SparseIndexGroup, ...]:
        """The KV, latent KV, or sparse index groups, in order."""
        return self._groups

    def loop_share_source(self, group_idx: int) -> int | None:
        """Source KV group index for a looped pass group, or ``None``."""
        grp = self._groups[group_idx]
        return (
            grp.loop_binding.source_group_index
            if isinstance(grp, KVGroup) and grp.loop_binding
            else None
        )

    def coupled_group(self, group_idx: int) -> int | None:
        """Coupled KV group index for a sparse index group, or ``None``."""
        grp = self._groups[group_idx]
        return grp.coupled_with if isinstance(grp, SparseIndexGroup) else None

    def group_block_cap(self, group_idx: int) -> int | None:
        """Per-request block cap for a local sliding-window loop group, or ``None``."""
        return self._group_block_caps[group_idx]

    @property
    def block_size(self) -> int:
        """Tokens per block, the same for every group."""
        return self._block_size

    @property
    def table(self) -> BlockTable:
        """The block table; read it to build a step's block rows. Only the manager writes it."""
        return self._table

    @property
    def prefix_caching(self) -> bool:
        """Whether full blocks are shared between requests."""
        return self._prefix is not None

    @property
    def state_slots(self) -> StateSlotPool | None:
        """Recurrent state slot allocator for hybrid linear-attention models, or ``None``."""
        return self._state_slots

    @property
    def state_checkpoints(self) -> StateCheckpointStore | None:
        """Host checkpoint store for recurrent state prefix hits, or ``None``."""
        return self._state_checkpoints

    @property
    def prefix_lookahead(self) -> int:
        """Trailing tokens beyond a block required before hashing/caching."""
        return 0 if self._prefix is None else self._prefix.lookahead

    @property
    def max_tokens_per_request(self) -> int:
        """Longest context one request can hold: ``max_blocks_per_request * block_size``."""
        return self._table.max_blocks_per_request * self._block_size

    @property
    def max_context_tokens(self) -> int:
        """Longest context one request can reach."""
        usable = min(pool.num_blocks for pool in self._pools) - 1
        return min(self.max_tokens_per_request, usable * self._block_size)

    def bind_external_ledger(self, ledger: _ExternalLedger) -> None:
        """Hand an unused pool to the scheduler for the lifetime of this manager."""
        self.require_local_ledger("bind_external_ledger")
        if self._committed or any(pool.cached_count for pool in self._pools):
            raise EngineError("cannot transfer a nonempty KV pool to an external ledger")
        self._external = ledger

    def require_local_ledger(self, feature: str) -> None:
        """Reject changes that would invalidate the scheduler's block IDs."""
        if self._external is not None:
            raise UnsupportedFeatureError(
                f"{feature} requires the Python scheduler because Rust owns the KV block ledger",
                context={"features": (feature, "rust")},
            )

    @property
    def free_blocks(self) -> int:
        """Blocks a request could still be given in the scarcest group."""
        if self._external is not None:
            return min(self.free_counts)
        return min(pool.free_count for pool in self._pools)

    @property
    def free_counts(self) -> tuple[int, ...]:
        """Free blocks per group."""
        if self._external is not None:
            return self._external.stats().free_blocks
        return tuple(pool.free_count for pool in self._pools)

    @property
    def usable_counts(self) -> tuple[int, ...]:
        """Usable blocks per group (excluding the padding block), in O(groups) time."""
        return tuple(pool.num_blocks - 1 for pool in self._pools)

    @property
    def utilization(self) -> float:
        """Share of usable blocks currently held across the scarcest group, in ``[0, 1]``."""
        return max(
            (
                (total - free) / total
                for total, free in zip(self.usable_counts, self.free_counts, strict=True)
                if total > 0
            ),
            default=0.0,
        )

    def has(self, request_id: RequestId) -> bool:
        """Whether a request holds a block table row."""
        return request_id in self._committed

    def state_slot(self, request_id: RequestId) -> int:
        """The recurrent state slot owned by ``request_id``, or padding slot 0 when unused."""
        if self._state_slots is None:
            return PADDING_STATE_SLOT
        return self._state_slots.slot_of(request_id)

    def num_committed(self, request_id: RequestId) -> int:
        """Tokens of the request that are real, as recorded by :meth:`commit`."""
        return self._committed[request_id]

    def blocks(self, request_id: RequestId) -> tuple[tuple[int, ...], ...]:
        """The block ids a request holds, per group, in token order."""
        return tuple(self._table.blocks(request_id, group) for group in range(len(self._groups)))

    def chain_digests(self, request_id: RequestId) -> tuple[bytes, ...]:
        """Registered/known block chain digests for ``request_id`` (empty if uncached)."""
        chain = self._chains.get(request_id)
        return tuple(chain.digests) if chain is not None else ()

    def preview_state_checkpoints(
        self,
        request_id: RequestId,
        prefix_tokens: Sequence[TokenId],
        start_position: int,
        chunk_len: int,
        *,
        prompt_len: int | None = None,
    ) -> tuple[tuple[int, bytes], ...]:
        """Return ``(chunk_offset, digest)`` pairs where recurrent state should snapshot.

        Extends the request's internal block digest chain up to
        ``(start_position + chunk_len) // block_size`` so every checkpoint boundary
        aligned to ``state_checkpoints.stride_blocks`` can be captured during the
        prefill forward pass.

        With ``prompt_len``, the length of the whole prompt, one more boundary near its end
        is included whatever the stride: the last one with at least a block of tokens after
        it. The next turn of a conversation resumes there, also when its chat template
        writes the last few tokens of this prompt differently.
        """
        if (
            self._state_slots is None
            or self._state_checkpoints is None
            or self._prefix is None
            or chunk_len <= 0
        ):
            return ()
        chain = self._chains.get(request_id)
        if chain is None:
            return ()
        block_size = self._block_size
        stop_pos = start_position + chunk_len
        last_full = stop_pos // block_size
        first_block = start_position // block_size
        if last_full <= first_block:
            return ()
        known = len(chain.digests)
        if known < last_full:
            parent = chain.digests[known - 1] if known else chain.parent
            chain.digests.extend(
                self._prefix.digests(
                    parent, prefix_tokens[known * block_size : last_full * block_size]
                )
            )
        prompt_blocks = None if prompt_len is None else prompt_len // block_size
        tail = -1 if prompt_len is None else (prompt_len - block_size) // block_size - 1
        targets: list[tuple[int, bytes]] = []
        for block_idx in range(first_block, last_full):
            end_pos = (block_idx + 1) * block_size
            if start_position < end_pos <= stop_pos and (
                block_idx == tail
                or self._state_checkpoints.should_checkpoint(block_idx, prompt_blocks=prompt_blocks)
            ):
                targets.append((end_pos - start_position, chain.digests[block_idx]))
        return tuple(targets)

    def blocks_needed(self, request_id: RequestId, num_tokens: int) -> int:
        """How many new blocks per group :meth:`allocate` would take; changes nothing."""
        require_int(num_tokens, "num_tokens")
        if request_id in self._committed:
            wanted = div_ceil(self._committed[request_id] + num_tokens, self._block_size)
            return max(0, wanted - self._table.num_blocks(request_id, 0))
        return div_ceil(num_tokens, self._block_size)

    def stats(self) -> KVCacheStats:
        """The current occupancy."""
        if self._external is not None:
            return self._external.stats()
        slots, ckpts = self._state_slots, self._state_checkpoints
        return KVCacheStats(
            num_requests=len(self._committed),
            usable_blocks=tuple(pool.num_blocks - 1 for pool in self._pools),
            free_blocks=tuple(pool.free_count for pool in self._pools),
            evictions=sum(pool.evictions for pool in self._pools),
            cached_blocks=tuple(pool.cached_count for pool in self._pools),
            lookups=self._lookups,
            hit_tokens=self._hit_tokens,
            state_slots_used=slots.used_count if slots is not None else 0,
            state_slots_free=slots.free_count if slots is not None else 0,
            state_checkpoint_bytes=ckpts.current_bytes if ckpts is not None else 0,
            state_checkpoint_hits=ckpts.hits if ckpts is not None else 0,
            state_checkpoint_misses=ckpts.misses if ckpts is not None else 0,
        )

    def _align_to_checkpoint(
        self, match: PrefixMatch, limit: int, min_blocks: int = 0, *, allow_disk: bool = False
    ) -> PrefixMatch | None:
        """Trim ``match`` back to the longest cached block that holds a state checkpoint."""
        ckpts = self._state_checkpoints
        if ckpts is None:
            return None
        for idx in range(limit - 1, min_blocks - 1, -1):
            digest = match.digests[idx]
            if ckpts.contains(digest) or (allow_disk and ckpts.promote_from_disk(digest)):
                count = idx + 1
                return PrefixMatch(
                    num_tokens=count * self._block_size,
                    num_blocks=count,
                    root=match.root,
                    digests=match.digests,
                    blocks=tuple(ids[:count] for ids in match.blocks),
                    checkpoint_digest=digest,
                )
        return None

    def match_prefix(self, token_ids: Sequence[TokenId], salt: str | None) -> PrefixMatch | None:
        """The longest prefix of ``token_ids`` whose blocks (and state checkpoint) are cached."""
        if self._prefix is None:
            return None
        match = self._prefix.match(self._pools, token_ids, salt)
        if self._sealkv is not None:
            count = self._sealkv.resident_prefix(
                match.digests[: match.num_blocks], chunk_tokens=self._seal_chunk
            )
            count = self._reusable_seal_blocks(count)
            if count < match.num_blocks:
                match = PrefixMatch(
                    num_tokens=count * self._block_size,
                    num_blocks=count,
                    root=match.root,
                    digests=match.digests,
                    blocks=tuple(ids[:count] for ids in match.blocks),
                )
        if self._state_slots is None:
            return match
        if self._state_checkpoints is None or match.num_blocks == 0:
            return PrefixMatch.miss(match.root, match.digests, len(self._pools))
        aligned = self._align_to_checkpoint(match, match.num_blocks)
        return (
            aligned
            if aligned is not None
            else PrefixMatch.miss(match.root, match.digests, len(self._pools))
        )

    def prepare_disk_prefix(self, token_ids: Sequence[TokenId], salt: str | None = None) -> bool:
        """Start background disk reads for a prefix; return True once ready (or nothing to read)."""
        disk = self._disk
        if disk is None or self._prefix is None:
            return True
        if self._storage_pools is None and self._sealkv is None:
            return True
        if self._state_slots is not None and self._state_checkpoints is None:
            return True
        match = self.match_prefix(token_ids, salt)
        if match is None:
            return True
        digests = match.digests
        limit = len(digests) - int(len(digests) * self._block_size >= len(token_ids))
        if limit <= match.num_blocks:
            return True
        if self._state_slots is not None and self._state_checkpoints is not None:
            ckpts = self._state_checkpoints
            last = next(
                (
                    k
                    for k in range(limit - 1, match.num_blocks - 1, -1)
                    if ckpts.has_anywhere(digests[k])
                ),
                -1,
            )
            if last < 0:
                return True
            limit = last + 1
        if self._sealkv is not None:
            return self._sealkv.prepare_disk_prefix(
                disk, digests[:limit], chunk_tokens=self._seal_chunk
            )
        storage = self._storage_pools
        if storage is None:
            return True
        host = self._host_store
        bytes_per_block = sum(p.group.spec.bytes_per_block() for p in storage)
        prefer_disk_over_lossy_host = host is not None and host.codec_name != "raw"
        idx = match.num_blocks
        while idx < limit:
            if any(p.lookup(digests[idx]) is not None for p in self._pools):
                idx += 1
                continue
            if host is not None and not prefer_disk_over_lossy_host and host.has(digests[idx]):
                idx += 1
                continue
            break
        if idx >= limit or not disk.has(digests[idx]):
            return True
        max_free = min(p.free_count for p in self._pools)
        ssd_end = idx
        while ssd_end < limit and (ssd_end - idx) < max_free:
            d = digests[ssd_end]
            if any(p.lookup(d) is not None for p in self._pools):
                break
            if host is not None and not prefer_disk_over_lossy_host and host.has(d):
                break
            if not disk.has(d):
                break
            ssd_end += 1
        ssd_run = ssd_end - idx
        if ssd_run <= 0:
            return True
        if not disk.will_restore(ssd_run, bytes_per_block, self._block_size):
            return True
        chunk_cap = max(1, disk.max_prefetch_bytes // max(1, bytes_per_block))
        if ssd_run <= chunk_cap:
            return disk.prefetch(digests[idx:ssd_end])
        chunk = digests[idx : idx + chunk_cap]
        if not disk.prefetch(chunk):
            return False
        if idx != match.num_blocks or self._state_slots is not None:
            return True
        # Prefix exceeds the prefetch cache budget: promote this ready chunk into VRAM now,
        # then queue the next chunk in the background so large restores never livelock.
        promoted_count = self._promote_prefetched_chunk(disk, storage, chunk)
        if promoted_count <= 0:
            return True
        next_start = idx + promoted_count
        if next_start >= ssd_end:
            return True
        next_end = min(ssd_end, next_start + chunk_cap)
        disk.prefetch(digests[next_start:next_end])
        return False

    def _promote_prefetched_chunk(
        self,
        disk: DiskPrefix,
        storage: Sequence[KVPool | LatentKVPool],
        chunk: Sequence[bytes],
    ) -> int:
        held: list[tuple[BlockPool, int]] = []
        matched: list[list[int]] = [[] for _ in self._pools]
        entries: list[tuple[bytes, bytes, list[int]]] = []
        try:
            for d in chunk:
                payload = disk.read(d)
                if payload is None:
                    break
                row_ids = [pool.allocate() for pool in self._pools]
                for pool, bid in zip(self._pools, row_ids, strict=True):
                    held.append((pool, bid))
                entries.append((d, payload, row_ids))
            if not entries:
                return 0
            before = self._disk_promoted_blocks
            self._flush_disk_batch(disk, storage, entries, matched)
            return self._disk_promoted_blocks - before
        finally:
            for pool, bid in held:
                pool.free(bid)

    def match_and_promote_prefix(
        self, token_ids: Sequence[TokenId], salt: str | None
    ) -> PrefixMatch | None:
        """Promote a contiguous prefix across VRAM, batched Host RAM, and cost-gated SSD."""
        match = self.match_prefix(token_ids, salt)
        if match is None:
            return None
        self._vram_hit_blocks += match.num_blocks
        if self._host_store is None and self._disk is None:
            return match
        if self._storage_pools is None and self._sealkv is None:
            return match
        if self._state_slots is not None and self._state_checkpoints is None:
            return match
        digests = match.digests
        limit = len(digests) - int(len(digests) * self._block_size >= len(token_ids))
        if limit <= match.num_blocks:
            return match
        if self._state_slots is not None and self._state_checkpoints is not None:
            ckpts = self._state_checkpoints
            last = next(
                (
                    k
                    for k in range(limit - 1, match.num_blocks - 1, -1)
                    if ckpts.has_anywhere(digests[k])
                ),
                -1,
            )
            if last < 0:
                return match
            limit = last + 1

        t_start = time.perf_counter()
        self._promote_calls += 1
        sealkv_snap = False
        sealkv_ram_p = 0
        sealkv_disk_p = 0
        sealkv_ram_bytes = 0
        sealkv_disk_bytes = 0
        sealkv_cost_skip = False
        if self._sealkv is not None:
            promo = self._sealkv.promote_prefix(
                self._disk, digests[:limit], chunk_tokens=self._seal_chunk
            )
            limit = self._reusable_seal_blocks(promo.num_blocks)
            sealkv_ram_p = promo.ram_promoted
            sealkv_disk_p = promo.disk_promoted
            sealkv_ram_bytes = promo.ram_bytes
            sealkv_disk_bytes = promo.disk_bytes
            sealkv_cost_skip = promo.cost_gate_skipped
            if promo.snapshot_hit and limit == promo.num_blocks:
                sealkv_snap = True
        matched = [list(ids) for ids in match.blocks]
        # Pin the whole chain, including newly promoted blocks, until the lookup completes.
        held = [(p, b) for p, ids in zip(self._pools, matched, strict=True) for b in ids]
        for pool, block_id in held:
            pool.touch(block_id)
        try:
            if self._sealkv is not None:
                # Touch already-resident logical blocks first so allocating missing ones
                # cannot evict them from the free queue.
                resident_logical: dict[int, int] = {}
                for offset, digest in enumerate(digests[match.num_blocks : limit]):
                    existing = self._pools[0].lookup(digest)
                    if existing is not None:
                        self._pools[0].touch(existing)
                        held.append((self._pools[0], existing))
                        resident_logical[offset] = existing
                for offset, digest in enumerate(digests[match.num_blocks : limit]):
                    existing = resident_logical.get(offset)
                    if existing is not None:
                        matched[0].append(existing)
                        continue
                    if self._pools[0].free_count < 1:
                        break
                    bid = self._pools[0].allocate()
                    held.append((self._pools[0], bid))
                    if not self._pools[0].register(bid, digest):
                        break
                    matched[0].append(bid)
                # Full snapshots are atomic: if the logical pool ran short, fall back to sink.
                if sealkv_snap and len(matched[0]) != limit:
                    sink_cap = min(len(matched[0]), self._sealkv.spec.sink_blocks)
                    matched[0] = matched[0][:sink_cap]
                    sealkv_snap = False
            else:
                self._promote_plain_runs(digests, match.num_blocks, limit, matched, held)
        finally:
            for pool, block_id in held:
                pool.free(block_id)
            self._promote_ms_total += (time.perf_counter() - t_start) * 1000.0
        count = self._reusable_seal_blocks(len(matched[0])) if matched else 0
        if self._sealkv is not None:
            if sealkv_cost_skip:
                self._cost_gate_skips += 1
            if sealkv_snap and count == limit:
                self._sealkv_snapshot_hits += 1
                self._sealkv_snapshot_blocks += count
                self._ram_promoted_blocks += sealkv_ram_p
                self._disk_promoted_blocks += sealkv_disk_p
                self._ram_promoted_bytes += sealkv_ram_bytes
                self._disk_promoted_bytes += sealkv_disk_bytes
            elif not sealkv_snap and sealkv_ram_p + sealkv_disk_p > 0:
                if sealkv_disk_p == 0:
                    self._ram_promoted_blocks += min(sealkv_ram_p, max(0, count - match.num_blocks))
                    self._ram_promoted_bytes += sealkv_ram_bytes
                elif sealkv_ram_p == 0:
                    self._disk_promoted_blocks += min(
                        sealkv_disk_p, max(0, count - match.num_blocks)
                    )
                    self._disk_promoted_bytes += sealkv_disk_bytes
                else:
                    self._ram_promoted_blocks += sealkv_ram_p
                    self._disk_promoted_blocks += sealkv_disk_p
                    self._ram_promoted_bytes += sealkv_ram_bytes
                    self._disk_promoted_bytes += sealkv_disk_bytes
        if count <= match.num_blocks:
            return match
        promoted = PrefixMatch(
            num_tokens=count * self._block_size,
            num_blocks=count,
            root=match.root,
            digests=match.digests,
            blocks=tuple(tuple(ids[:count]) for ids in matched),
        )
        if self._state_slots is not None:
            aligned = self._align_to_checkpoint(
                promoted, count, min_blocks=match.num_blocks, allow_disk=True
            )
            return aligned if aligned is not None else match
        return promoted

    def _register_promoted_row(
        self,
        digest: bytes,
        row_ids: Sequence[int],
        matched: list[list[int]],
    ) -> bool:
        """Register promoted blocks across every group, rolling back ``matched`` on failure."""
        if any(pool.lookup(digest) is not None for pool in self._pools):
            return False
        registered: list[int] = []
        for g, (pool, bid) in enumerate(zip(self._pools, row_ids, strict=True)):
            if not pool.register(bid, digest):
                for prev_g in registered:
                    matched[prev_g].pop()
                return False
            matched[g].append(bid)
            registered.append(g)
        return True

    def _promote_plain_runs(
        self,
        digests: Sequence[bytes],
        start_idx: int,
        limit: int,
        matched: list[list[int]],
        held: list[tuple[BlockPool, int]],
    ) -> None:
        """Promote contiguous Host RAM runs in pipelined batches, then cost-gated SSD runs."""
        storage = self._storage_pools
        if storage is None:
            return
        host = self._host_store
        disk = self._disk
        prefer_disk_over_lossy_host = (
            disk is not None and host is not None and host.codec_name != "raw"
        )
        bytes_per_block = sum(int(pool.group.spec.bytes_per_block()) for pool in storage)
        idx = start_idx
        while idx < limit:
            vram_ids = [p.lookup(digests[idx]) for p in self._pools]
            if all(bid is not None for bid in vram_ids):
                for g, (pool, bid) in enumerate(zip(self._pools, vram_ids, strict=True)):
                    if bid is None:  # pragma: no cover - guarded by all(...)
                        break
                    pool.touch(bid)
                    held.append((pool, bid))
                    matched[g].append(bid)
                idx += 1
                continue
            if any(
                p.free_count < 1 or bid is not None
                for p, bid in zip(self._pools, vram_ids, strict=True)
            ):
                break
            # 1. Collect contiguous Host RAM run when host is lossless (or disk misses).
            ram_digests: list[bytes] = []
            if host is not None:
                max_free = min(p.free_count for p in self._pools)
                scan = idx
                while scan < limit and len(ram_digests) < max_free:
                    d = digests[scan]
                    if any(p.lookup(d) is not None for p in self._pools):
                        break
                    if not host.has(d):
                        break
                    if prefer_disk_over_lossy_host and disk is not None and disk.has(d):
                        break
                    ram_digests.append(d)
                    scan += 1
            if ram_digests and host is not None:
                t_ram_total = time.perf_counter()
                batch_ids: list[list[int]] = []
                # Pin queued digests in host RAM so pool.allocate() evictions never drop them.
                with host.protect(ram_digests):
                    for _ in ram_digests:
                        row_ids: list[int] = []
                        for pool in self._pools:
                            bid = pool.allocate()
                            held.append((pool, bid))
                            row_ids.append(bid)
                        batch_ids.append(row_ids)
                    t_ram_busy = time.perf_counter()
                    if len(ram_digests) >= 2:
                        handle = host.promote_batch_pipelined(ram_digests, batch_ids, storage)
                        if handle is None:
                            return
                        handle.wait_all()
                        self._ram_batch_promotes += 1
                    elif not host.promote(ram_digests[0], batch_ids[0], storage):
                        return
                    ram_busy_s = max(time.perf_counter() - t_ram_busy, 1e-9)
                promoted_ram = 0
                for d, row_ids in zip(ram_digests, batch_ids, strict=True):
                    if not self._register_promoted_row(d, row_ids, matched):
                        if promoted_ram > 0 and self._promote_observer is not None:
                            self._promote_observer(
                                "ram",
                                promoted_ram * bytes_per_block,
                                ram_busy_s,
                                max(time.perf_counter() - t_ram_total, ram_busy_s),
                            )
                        return
                    self._ram_promoted_blocks += 1
                    self._ram_promoted_bytes += bytes_per_block
                    promoted_ram += 1
                    idx += 1
                if promoted_ram > 0 and self._promote_observer is not None:
                    self._promote_observer(
                        "ram",
                        promoted_ram * bytes_per_block,
                        ram_busy_s,
                        max(time.perf_counter() - t_ram_total, ram_busy_s),
                    )
                continue

            # 2. Otherwise promote a contiguous SSD run, guarded by T_resume < T_cold.
            if disk is None or not disk.has(digests[idx]):
                break
            max_free = min(p.free_count for p in self._pools)
            ssd_end = idx
            while ssd_end < limit and (ssd_end - idx) < max_free:
                d = digests[ssd_end]
                if any(p.lookup(d) is not None for p in self._pools):
                    break
                if host is not None and not prefer_disk_over_lossy_host and host.has(d):
                    break
                if not disk.has(d):
                    break
                ssd_end += 1
            ssd_run = ssd_end - idx
            if ssd_run <= 0:
                break
            if not disk.should_restore(ssd_run, bytes_per_block, self._block_size):
                self._cost_gate_skips += 1
                break
            pending_entries: list[tuple[bytes, bytes, list[int]]] = []
            progressed = False
            t_ssd_total = time.perf_counter()
            ssd_read_busy = 0.0
            for d in digests[idx:ssd_end]:
                t_read = time.perf_counter()
                payload = disk.read(d)
                read_elapsed = max(time.perf_counter() - t_read, 0.0)
                if payload is None:
                    if pending_entries:
                        if not self._flush_disk_batch(
                            disk,
                            storage,
                            pending_entries,
                            matched,
                            read_busy_s=ssd_read_busy,
                            total_started=t_ssd_total,
                        ):
                            return
                        idx += len(pending_entries)
                        pending_entries.clear()
                        ssd_read_busy = 0.0
                        t_ssd_total = time.perf_counter()
                        progressed = True
                    # Fallback to lossy host RAM if disk entry was corrupt/missing.
                    if host is not None and host.has(d):
                        t_fb_total = time.perf_counter()
                        with host.protect((d,)):
                            row_ids = [pool.allocate() for pool in self._pools]
                            for pool, bid in zip(self._pools, row_ids, strict=True):
                                held.append((pool, bid))
                            t_fb_busy = time.perf_counter()
                            if not host.promote(d, row_ids, storage):
                                return
                            fb_busy_s = max(time.perf_counter() - t_fb_busy, 1e-9)
                        if not self._register_promoted_row(d, row_ids, matched):
                            return
                        self._ram_promoted_blocks += 1
                        self._ram_promoted_bytes += bytes_per_block
                        if self._promote_observer is not None:
                            self._promote_observer(
                                "ram",
                                bytes_per_block,
                                fb_busy_s,
                                max(time.perf_counter() - t_fb_total, fb_busy_s),
                            )
                        idx += 1
                        progressed = True
                        t_ssd_total = time.perf_counter()
                        continue
                    return
                ssd_read_busy += read_elapsed
                row_ids = [pool.allocate() for pool in self._pools]
                for pool, bid in zip(self._pools, row_ids, strict=True):
                    held.append((pool, bid))
                pending_entries.append((d, payload, row_ids))
            if pending_entries:
                if not self._flush_disk_batch(
                    disk,
                    storage,
                    pending_entries,
                    matched,
                    read_busy_s=ssd_read_busy,
                    total_started=t_ssd_total,
                ):
                    return
                idx += len(pending_entries)
                progressed = True
            if not progressed:
                break

    def _flush_disk_batch(
        self,
        disk: DiskPrefix,
        storage: Sequence[KVPool | LatentKVPool],
        entries: Sequence[tuple[bytes, bytes, list[int]]],
        matched: list[list[int]],
        *,
        read_busy_s: float = 0.0,
        total_started: float | None = None,
    ) -> bool:
        """Copy prefetched disk payloads to VRAM with pinned H2D and register them."""
        started = time.perf_counter() if total_started is None else total_started
        payloads = [p for _, p, _ in entries]
        targets = [storage[0].block_tensors(rids[0]) for _, _, rids in entries]
        t_h2d = time.perf_counter()
        restored = disk.restore_batch(payloads, targets)
        h2d_busy_s = max(time.perf_counter() - t_h2d, 0.0)
        restored_bytes = 0
        for (d, payload, row_ids), _ in zip(entries[:restored], range(restored), strict=True):
            if not self._register_promoted_row(d, row_ids, matched):
                if restored_bytes > 0 and self._promote_observer is not None:
                    busy_s = max(read_busy_s + h2d_busy_s, 1e-9)
                    self._promote_observer(
                        "ssd",
                        restored_bytes,
                        busy_s,
                        max(time.perf_counter() - started, busy_s),
                    )
                return False
            self._disk_promoted_blocks += 1
            self._disk_promoted_bytes += len(payload)
            restored_bytes += len(payload)
        if restored_bytes > 0 and self._promote_observer is not None:
            busy_s = max(read_busy_s + h2d_busy_s, 1e-9)
            self._promote_observer(
                "ssd",
                restored_bytes,
                busy_s,
                max(time.perf_counter() - started, busy_s),
            )
        return restored == len(entries)

    def _prefix_block_ids(
        self, token_ids: Sequence[TokenId], salt: str | None = None
    ) -> list[list[int]]:
        if self._prefix is None:
            return []
        digests = self._prefix.digests(self._prefix.root(salt), token_ids)
        if self._sealkv is not None:
            keep = self._sealkv.resident_prefix(digests, chunk_tokens=self._seal_chunk)
            digests = digests[:keep]
        matched: list[list[int]] = []
        for digest in digests:
            ids = [
                block_id for pool in self._pools if (block_id := pool.lookup(digest)) is not None
            ]
            if len(ids) != len(self._pools):
                break
            matched.append(ids)
        return matched[: self._reusable_seal_blocks(len(matched))]

    def cached_prefix_blocks(self, token_ids: Sequence[TokenId], salt: str | None = None) -> int:
        """Number of full blocks of ``token_ids`` currently cached across every VRAM pool."""
        if self._external is not None:
            return self._external.cached_prefix_blocks(token_ids, salt)
        return len(self._prefix_block_ids(token_ids, salt))

    def cached_prefix_lookup(
        self, token_ids: Sequence[TokenId], salt: str | None = None
    ) -> PrefixLookup:
        """Read-only breakdown of where a prompt's cached prefix lives across VRAM, RAM, and SSD.

        No block is promoted or touched. At least one token is always left to compute, and hashing
        stops soon after the first block no tier holds. With SealKV or recurrent state, only blocks
        currently resident in VRAM are counted.
        """
        prefix = self._prefix
        size = self._block_size
        limit = max(len(token_ids) - 1, 0) // size
        if prefix is None or limit == 0:
            return PrefixLookup()
        if self._external is not None:
            vram_blocks = min(self._external.cached_prefix_blocks(token_ids, salt), limit)
            return PrefixLookup(vram_tokens=vram_blocks * size)
        if self._sealkv is not None or self._state_slots is not None:
            match = self.match_prefix(token_ids, salt)
            return PrefixLookup(vram_tokens=0 if match is None else match.num_tokens)
        storage = self._storage_pools
        host = self._host_store if storage is not None else None
        disk = self._disk if storage is not None else None
        prefer_disk_over_lossy_host = (
            disk is not None and host is not None and host.codec_name != "raw"
        )
        bytes_per_block = (
            sum(int(pool.group.spec.bytes_per_block()) for pool in storage)
            if storage is not None
            else 0
        )
        lookups = [pool.lookup for pool in self._pools]
        parent = prefix.root(salt)
        found = 0
        vram_blocks = 0
        ram_blocks = 0
        disk_blocks = 0
        window = 8
        while found < limit:
            stop = min(found + window, limit)
            digests = prefix.digests(
                parent, token_ids[found * size : stop * size + prefix.lookahead]
            )
            if not digests:
                break
            for digest in digests:
                if all(lookup(digest) is not None for lookup in lookups):
                    vram_blocks += 1
                else:
                    in_host = host is not None and host.has(digest)
                    in_disk = disk is not None and disk.has(digest)
                    if prefer_disk_over_lossy_host and in_disk:
                        disk_blocks += 1
                    elif in_host:
                        ram_blocks += 1
                    elif in_disk:
                        disk_blocks += 1
                    else:
                        return PrefixLookup(
                            vram_tokens=vram_blocks * size,
                            ram_tokens=ram_blocks * size,
                            disk_tokens=disk_blocks * size,
                            ram_bytes=ram_blocks * bytes_per_block,
                            disk_bytes=disk_blocks * bytes_per_block,
                        )
                found += 1
            parent = digests[-1]
            window = min(window * 2, 512)
        return PrefixLookup(
            vram_tokens=vram_blocks * size,
            ram_tokens=ram_blocks * size,
            disk_tokens=disk_blocks * size,
            ram_bytes=ram_blocks * bytes_per_block,
            disk_bytes=disk_blocks * bytes_per_block,
        )

    def cached_prefix_tokens(self, token_ids: Sequence[TokenId], salt: str | None = None) -> int:
        """Tokens a request with this prompt would not have to compute if it ran now.

        Blocks in VRAM, host RAM and on disk all count, and at least one token is always left to
        compute. Hashing stops soon after the first block no tier holds, so a prompt nothing
        shares costs a few hashes whatever its length. With SealKV or recurrent state, whose
        restores depend on more than the blocks, only what is in VRAM counts.
        """
        return self.cached_prefix_lookup(token_ids, salt).total_tokens

    def pin_prefix(self, token_ids: Sequence[TokenId], salt: str | None = None) -> int:
        """Pin every currently cached prefix block of ``token_ids`` in VRAM."""
        self.require_local_ledger("pin_prefix")
        matched = self._prefix_block_ids(token_ids, salt)
        for ids in matched:
            for pool, block_id in zip(self._pools, ids, strict=True):
                pool.pin(block_id)
        if self._sealkv is not None and self._prefix is not None and matched:
            digests = self._prefix.digests(self._prefix.root(salt), token_ids)
            self._sealkv.pin_sink(digests[: len(matched)])
        return len(matched)

    def unpin_prefix(self, token_ids: Sequence[TokenId], salt: str | None = None) -> int:
        """Release one pin from every pinned cached prefix block of ``token_ids``."""
        self.require_local_ledger("unpin_prefix")
        matched = self._prefix_block_ids(token_ids, salt)
        for ids in matched:
            for pool, block_id in zip(self._pools, ids, strict=True):
                if pool.is_pinned(block_id):
                    pool.unpin(block_id)
        if self._sealkv is not None and self._prefix is not None and matched:
            digests = self._prefix.digests(self._prefix.root(salt), token_ids)
            self._sealkv.unpin_sink(digests[: len(matched)])
        return len(matched)

    # -- changing --------------------------------------------------------------------------

    def available_chunk_tokens(
        self,
        request_id: RequestId,
        computed: int,
        prefix: PrefixMatch | None = None,
    ) -> int:
        """Maximum tokens a chunk starting at ``computed`` can allocate right now."""
        if self.has(request_id):
            held = self._table.num_blocks(request_id, 0) * self._block_size - computed
            room = max(0, held + self.free_blocks * self._block_size)
        elif prefix is not None and prefix.num_blocks > 0:
            free_room = min(
                pool.free_count
                - sum(1 for bid in (ids[:c] if c is not None else ids) if pool.is_free(bid))
                for pool, ids, c in zip(
                    self._pools, prefix.blocks, self._group_block_caps, strict=True
                )
            )
            room = max(0, free_room * self._block_size)
        else:
            room = max(0, self.free_blocks * self._block_size)
        if self._sealkv is not None:
            shared_digests = prefix.digests[: prefix.num_blocks] if prefix is not None else ()
            raw_room = self._sealkv.available_raw_tokens(
                request_id, computed, shared_digests=shared_digests
            )
            room = min(room, raw_room)
        return room

    def allocate(
        self, request_id: RequestId, num_tokens: int, prefix: PrefixMatch | None = None
    ) -> bool:
        """Make room for ``num_tokens`` more tokens of a request, in every group/slot or none."""
        self.require_local_ledger("allocate")
        require_int(num_tokens, "num_tokens")
        known = request_id in self._committed
        if prefix is not None and known:
            raise EngineError(f"request {request_id!r} already holds blocks; a prefix needs none")
        shared = prefix.num_blocks if prefix is not None else 0
        base_tokens = self._committed[request_id] if known else shared * self._block_size
        need = plan_group_allocation(
            request_id=request_id,
            known=known,
            base_tokens=base_tokens,
            num_tokens=num_tokens,
            block_size=self._block_size,
            pools=self._pools,
            table=self._table,
            group_block_caps=self._group_block_caps,
            prefix=prefix,
            state_slots=self._state_slots,
        )
        if need is None:
            return False
        reserved_sealkv: tuple[int, int] | None = None
        activated_sealkv = False
        if known and self._sealkv is not None:
            reserved_sealkv = self._sealkv.reserve_raw(
                request_id, base_tokens + num_tokens, chunk_start=base_tokens
            )
            if reserved_sealkv is None:
                return False
        if not known and self._sealkv is not None:
            if not self._sealkv.activate_scheduled(
                request_id,
                shared,
                cache=prefix is not None,
                target_tokens=base_tokens + num_tokens,
                chunk_tokens=self._seal_chunk,
            ):
                return False
            activated_sealkv = True
        new_rows: list[list[int]] = []
        touched_prefix: list[tuple[BlockPool, int]] = []
        acquired_table = False
        allocated_slot = False
        try:
            if not known:
                self._table.acquire(request_id)
                acquired_table = True
                if self._state_slots is not None:
                    if self._state_slots.allocate(request_id) is None:
                        self._table.release(request_id)
                        if activated_sealkv and self._sealkv is not None:
                            self._sealkv.suspend(request_id)
                        return False
                    allocated_slot = True
            if prefix is not None and shared:
                for pool, ids, c in zip(
                    self._pools, prefix.blocks, self._group_block_caps, strict=True
                ):
                    attach = ids[:c] if c is not None else ids
                    for bid in attach:
                        pool.touch(bid)
                        touched_prefix.append((pool, bid))
            for pool, n in zip(self._pools, need, strict=True):
                row: list[int] = []
                new_rows.append(row)
                for _ in range(n):
                    row.append(pool.allocate())
        except BaseException:
            for pool, row in zip(self._pools, new_rows, strict=True):
                pool.free_chain(row)
            for pool, bid in reversed(touched_prefix):
                pool.free(bid)
            if allocated_slot and self._state_slots is not None:
                self._state_slots.release(request_id)
            if acquired_table:
                self._table.release(request_id)
            if reserved_sealkv is not None and self._sealkv is not None:
                self._sealkv.rollback_raw(request_id, *reserved_sealkv)
            if activated_sealkv and self._sealkv is not None:
                self._sealkv.suspend(request_id)
            raise
        if not known:
            self._committed[request_id] = 0
            if prefix is not None and self._prefix is not None:
                self._lookups += 1
                self._hit_tokens += prefix.num_tokens
                initial_digests = (
                    list(prefix.digests[:shared])
                    if self._sealkv is not None and self._seal_whole_chunks
                    else list(prefix.digests)
                )
                self._chains[request_id] = _Chain(
                    parent=prefix.root, digests=initial_digests, registered=shared
                )
        if prefix is not None and shared:
            for g, (ids, c) in enumerate(zip(prefix.blocks, self._group_block_caps, strict=True)):
                attach = ids[:c] if c is not None else ids
                self._table.append(request_id, g, attach)
            self._committed[request_id] = prefix.num_tokens
        for g, row in enumerate(new_rows):
            if row:
                self._table.append(request_id, g, row)
        return True

    def commit(self, request_id: RequestId, num_tokens: int) -> None:
        """Record that ``num_tokens`` more tokens of the request are real."""
        require_int(num_tokens, "num_tokens")
        committed = self._committed[request_id] + num_tokens
        room = self._table.num_blocks(request_id, 0) * self._block_size
        if committed > room:
            raise EngineError(
                f"request {request_id!r} commits {committed} tokens but holds room for {room}"
            )
        self._committed[request_id] = committed

    def uncommit(self, request_id: RequestId, num_tokens: int) -> None:
        """Take back the last ``num_tokens`` tokens :meth:`commit` recorded; their room stays."""
        require_int(num_tokens, "num_tokens")
        committed = self._committed[request_id] - num_tokens
        if committed < 0:
            raise EngineError(f"request {request_id!r} uncommits more tokens than it committed")
        self._committed[request_id] = committed

    def cacheable_blocks(self, request_id: RequestId) -> tuple[int, int]:
        """``(registered, full)``: blocks already named, and blocks now full."""
        committed = self._committed[request_id]
        chain = self._chains.get(request_id)
        if chain is None:
            return 0, 0
        usable = max(committed - self.prefix_lookahead, 0)
        return chain.registered, usable // self._block_size

    def cache_blocks(
        self,
        request_id: RequestId,
        token_ids: Sequence[TokenId],
        *,
        snapshot: bool = False,
    ) -> int:
        """Register the request's newly full blocks so later requests can attach them."""
        chain = self._chains.get(request_id)
        if chain is None or self._prefix is None:
            return 0
        lookahead = self._prefix.lookahead
        start = chain.registered
        full = max(self._committed[request_id] - lookahead, 0) // self._block_size
        count = max(len(token_ids) - lookahead, 0) // self._block_size
        if start + count > full:
            raise EngineError(
                f"request {request_id!r}: only {full} blocks are full, cannot cache "
                f"blocks {start}..{start + count}"
            )
        if count == 0:
            return 0
        known = len(chain.digests)
        rows = self.blocks(request_id)
        full_groups = [
            (pool, ids)
            for pool, ids, cap in zip(self._pools, rows, self._group_block_caps, strict=True)
            if cap is None
        ]
        added = 0
        end = start + count
        if self._sealkv is not None:
            sink_stop = min(end, self._sealkv.spec.sink_blocks)
            target_digests = end if snapshot and end > sink_stop else sink_stop
            if known < target_digests:
                sealkv_digests = self._sealkv.block_digests(
                    request_id,
                    target_digests,
                    extra_tokens=token_ids,
                    extra_start=start * self._block_size,
                )
                if len(sealkv_digests) > known:
                    chain.digests.extend(sealkv_digests[known:])
            for index in range(start, min(sink_stop, len(chain.digests))):
                digest = chain.digests[index]
                if any(pool.lookup(digest) is not None for pool, _ in full_groups):
                    continue
                for pool, ids in full_groups:
                    pool.register(ids[index], digest)
                if self._disk is not None:
                    self._sealkv.persist_sink(self._disk, digest, tenant=chain.parent)
                added += 1
            if snapshot and end > self._sealkv.spec.sink_blocks and len(chain.digests) >= end:
                captured = self._sealkv.capture_snapshot(
                    request_id,
                    chain.digests[:end],
                    chunk_tokens=self._seal_chunk,
                    disk=self._disk,
                    tenant=chain.parent,
                )
                if captured:
                    for index in range(self._sealkv.spec.sink_blocks, end):
                        digest = chain.digests[index]
                        if any(pool.lookup(digest) is not None for pool, _ in full_groups):
                            continue
                        for pool, ids in full_groups:
                            pool.register(ids[index], digest)
                        added += 1
            chain.registered = end
            return added

        if known < start + count:
            parent = chain.digests[known - 1] if known else chain.parent
            offset = (known - start) * self._block_size
            chain.digests.extend(
                self._prefix.digests(
                    parent, token_ids[offset : count * self._block_size + lookahead]
                )
            )
        for index in range(start, end):
            digest = chain.digests[index]
            if any(pool.lookup(digest) is not None for pool, _ in full_groups):
                continue
            for pool, ids in full_groups:
                pool.register(ids[index], digest)
            if self._disk is not None and self._storage_pools is not None:
                self._disk.write(
                    digest,
                    self._storage_pools[0].block_tensors(rows[0][index]),
                    tenant=chain.parent,
                )
            added += 1
        chain.registered = end
        return added

    def free(self, request_id: RequestId) -> None:
        """Give back every block and state slot of a request, and its table row."""
        if request_id not in self._committed:
            return
        if self._sealkv is not None:
            self._sealkv.suspend(request_id)
        for group, pool in enumerate(self._pools):
            pool.free_chain(self._table.blocks(request_id, group))
        self._table.release(request_id)
        if self._state_slots is not None:
            self._state_slots.release(request_id)
        del self._committed[request_id]
        self._chains.pop(request_id, None)

    def resize(self, new_num_blocks_per_group: Sequence[int]) -> tuple[KVPool | LatentKVPool, ...]:
        """Atomically grow or compact-shrink every KV group to ``new_num_blocks_per_group``."""
        self.require_local_ledger("resize")
        if len(new_num_blocks_per_group) != len(self._pools):
            raise ValueError(
                f"{len(self._pools)} groups need {len(self._pools)} target block counts, "
                f"got {len(new_num_blocks_per_group)}"
            )
        plans = [
            plan_pool_resize(pool, target)
            for pool, target in zip(self._pools, new_num_blocks_per_group, strict=True)
        ]
        if self._storage_pools is not None and self._host_store is not None:
            offload_evicted(plans, self._storage_pools, self._host_store)
        new_pools: tuple[KVPool | LatentKVPool, ...] = ()
        if self._storage_pools is not None:
            new_pools = reallocate_storage(self._storage_pools, plans)

        for group_idx, (pool, plan) in enumerate(zip(self._pools, plans, strict=True)):
            pool.apply_resize(plan.new_num_blocks, plan.remap)
            self._table.remap_blocks(group_idx, plan.remap)
        if new_pools:
            self._storage_pools = new_pools
            self._wire_eviction_hooks()
        self.check_integrity()
        return new_pools

    # -- checking --------------------------------------------------------------------------

    def check_integrity(self) -> None:
        """Verify the books, state slots, and checkpoint store against the table."""
        if self._external is not None:
            self._external.check_integrity()
            return
        verify_cache_integrity(
            num_groups=len(self._groups),
            block_size=self._block_size,
            pools=self._pools,
            table=self._table,
            committed=self._committed,
            chains={rid: (c.registered, c.digests) for rid, c in self._chains.items()},
            state_slots=self._state_slots,
            state_checkpoints=self._state_checkpoints,
            group_block_caps=self._group_block_caps,
        )
