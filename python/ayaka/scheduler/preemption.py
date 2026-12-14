"""Preemption victim selection, swap-to-host strategies, and timeout helpers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, cast, runtime_checkable

from ayaka.core.errors import PreemptedTimeoutError
from ayaka.kvcache.prefix.base import PrefixMatch
from ayaka.scheduler.planning import grant_chunk, next_chunk
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import Tensor

    from ayaka.configs.scheduler import PreemptionPolicyName
    from ayaka.core.errors import ErrorInfo
    from ayaka.core.types import RequestId
    from ayaka.kvcache.manager import KVCacheManager
    from ayaka.kvcache.storage.pool import RecurrentStatePool
    from ayaka.scheduler.request import Request

__all__ = [
    "DropRecomputePolicy",
    "PreemptState",
    "PreemptionPolicy",
    "SwapHandle",
    "SwapToHostPolicy",
    "preempted_timeout_error",
    "select_victim",
]

type PreemptMode = Literal["drop_recompute", "swap_to_host"]


@dataclass(frozen=True, slots=True)
class SwapHandle:
    """Bookkeeping handle for a request whose KV blocks were swapped to :class:`HostKVStore`."""

    swap_id: str
    token_count: int
    block_digests: tuple[bytes, ...]
    checkpoint_digest: bytes | None = None


@dataclass(frozen=True, slots=True)
class PreemptState:
    """Outcome of evicting a running request under a :class:`PreemptionPolicy`."""

    request_id: RequestId
    preempted_at: float
    mode: PreemptMode
    swap_handle: SwapHandle | None = None


@runtime_checkable
class PreemptionPolicy(Protocol):
    """Strategy that picks a victim, evicts its KV state, and restores it on resume."""

    def select_victim(self, running: Iterable[Request]) -> Request:
        """Choose which running request to preempt."""
        ...

    def evict(self, victim: Request, kv: KVCacheManager, *, now: float) -> PreemptState:
        """Evict ``victim`` from device KV cache and return its preemption state."""
        ...

    def try_resume(
        self, victim: Request, kv: KVCacheManager, budget: int
    ) -> tuple[PrefixMatch | None, int]:
        """Try to re-acquire KV room for ``victim``; return ``(match, chunk_tokens)``."""
        ...


def select_victim(running: Iterable[Request], policy: PreemptionPolicyName) -> Request:
    """Choose which running request to preempt under KV pressure.

    ``"newest"`` picks the lowest-priority request, breaking ties by latest
    arrival (most recently admitted). ``"lowest_progress"`` picks the lowest
    priority, then fewest emitted tokens, then fewest computed tokens, then
    latest arrival.

    Raises:
        ValueError: If ``running`` is empty.
    """
    victim: Request | None = None
    if policy == "lowest_progress":
        best_progress: tuple[int, int, int, float] | None = None
        for req in running:
            key = (-req.priority, -len(req.output), -req.computed, req.arrival)
            if best_progress is None or key >= best_progress:
                best_progress = key
                victim = req
    else:
        best_newest: tuple[int, float] | None = None
        for req in running:
            key_newest = (-req.priority, req.arrival)
            if best_newest is None or key_newest >= best_newest:
                best_newest = key_newest
                victim = req
    if victim is None:
        raise ValueError("cannot select a preemption victim from an empty running set")
    return victim


def preempted_timeout_error(request: Request, elapsed: float) -> ErrorInfo:
    """Structured error when a preempted request exceeds ``preemption_timeout``."""
    return PreemptedTimeoutError(
        f"request {request.request_id!r} remained preempted for {elapsed:.2f}s"
    ).to_info()


class DropRecomputePolicy:
    """Default preemption policy: release device KV blocks and recompute on resume."""

    def __init__(self, victim_policy: PreemptionPolicyName = "newest") -> None:
        self._victim_policy: PreemptionPolicyName = victim_policy

    def select_victim(self, running: Iterable[Request]) -> Request:
        return select_victim(running, self._victim_policy)

    def evict(self, victim: Request, kv: KVCacheManager, *, now: float) -> PreemptState:
        kv.free(victim.request_id)
        return PreemptState(
            request_id=victim.request_id,
            preempted_at=now,
            mode="drop_recompute",
            swap_handle=None,
        )

    def try_resume(
        self, victim: Request, kv: KVCacheManager, budget: int
    ) -> tuple[PrefixMatch | None, int]:
        tokens = victim.prefill_tokens()
        match = (
            kv.match_and_promote_prefix(tokens, victim.cache_salt) if victim.prefix_cache else None
        )
        start = match.num_tokens if match is not None else 0
        size = grant_chunk(
            kv,
            victim,
            next_chunk(victim.prefill_target, start, budget, kv.block_size, victim.image_spans),
            match,
        )
        return match, size


class SwapToHostPolicy:
    """Opt-in preemption policy that swaps full + tail KV blocks (and hybrid state) to host RAM.

    When ``victim.computed < min_swap_tokens``, when ``kv`` has no :class:`HostKVStore` or
    storage pools, or when the host swap capacity would be exceeded, eviction falls back
    cleanly to :class:`DropRecomputePolicy`.
    """

    def __init__(
        self,
        *,
        victim_policy: PreemptionPolicyName = "newest",
        min_swap_tokens: int = 1,
        max_swap_blocks: int | None = None,
        state_pool: RecurrentStatePool | None = None,
    ) -> None:
        self._fallback = DropRecomputePolicy(victim_policy)
        self._min_swap_tokens = require_int(min_swap_tokens, "min_swap_tokens", minimum=1)
        self._max_swap_blocks = (
            require_int(max_swap_blocks, "max_swap_blocks", minimum=1)
            if max_swap_blocks is not None
            else None
        )
        self._state_pool = state_pool
        self._swapped: dict[RequestId, SwapHandle] = {}
        self._next_seq = 0

    def swap_handle(self, request_id: RequestId) -> SwapHandle | None:
        """Return the active :class:`SwapHandle` for ``request_id``, or ``None``."""
        return self._swapped.get(request_id)

    def discard(self, request_id: RequestId) -> None:
        """Drop tracked swap metadata if a preempted request finishes before resuming."""
        self._swapped.pop(request_id, None)

    def select_victim(self, running: Iterable[Request]) -> Request:
        return self._fallback.select_victim(running)

    def evict(self, victim: Request, kv: KVCacheManager, *, now: float) -> PreemptState:
        request_id = victim.request_id
        host_store = kv.host_store
        storage_pools = kv.storage_pools
        if (
            victim.computed < self._min_swap_tokens
            or not kv.has(request_id)
            or host_store is None
            or storage_pools is None
        ):
            return self._fallback.evict(victim, kv, now=now)

        block_chains = kv.blocks(request_id)
        num_blocks = len(block_chains[0]) if block_chains else 0
        swap_cap = host_store.capacity_blocks
        if self._max_swap_blocks is not None:
            swap_cap = min(swap_cap, self._max_swap_blocks)
        active_swapped = sum(len(handle.block_digests) for handle in self._swapped.values())
        if num_blocks == 0 or active_swapped + num_blocks > swap_cap:
            return self._fallback.evict(victim, kv, now=now)

        self._next_seq += 1
        swap_id = f"swap:{request_id}:{self._next_seq}"
        digests = tuple(
            hashlib.blake2b(f"{swap_id}:blk:{idx}".encode(), digest_size=16).digest()
            for idx in range(num_blocks)
        )
        for group_idx, storage_pool in enumerate(storage_pools):
            for idx, block_id in enumerate(block_chains[group_idx]):
                if not host_store.offload(group_idx, block_id, digests[idx], storage_pool):
                    return self._fallback.evict(victim, kv, now=now)

        checkpoint_digest: bytes | None = None
        if (
            kv.state_slots is not None
            and kv.state_checkpoints is not None
            and kv.state_slots.has(request_id)
        ):
            checkpoint_digest = hashlib.blake2b(
                f"{swap_id}:state".encode(), digest_size=16
            ).digest()
            if self._state_pool is not None:
                snapshot = self._state_pool.snapshot_slot(kv.state_slot(request_id))
                size_bytes = int(
                    snapshot[0].numel() * snapshot[0].element_size()
                    + snapshot[1].numel() * snapshot[1].element_size()
                )
                kv.state_checkpoints.put(checkpoint_digest, snapshot, max(1, size_bytes))
            else:
                kv.state_checkpoints.put(checkpoint_digest, b"swap_state", 10)

        kv.free(request_id)
        handle = SwapHandle(
            swap_id=swap_id,
            token_count=victim.computed,
            block_digests=digests,
            checkpoint_digest=checkpoint_digest,
        )
        self._swapped[request_id] = handle
        return PreemptState(
            request_id=request_id,
            preempted_at=now,
            mode="swap_to_host",
            swap_handle=handle,
        )

    def try_resume(
        self, victim: Request, kv: KVCacheManager, budget: int
    ) -> tuple[PrefixMatch | None, int]:
        request_id = victim.request_id
        handle = self._swapped.get(request_id)
        if handle is None:
            return self._fallback.try_resume(victim, kv, budget)

        host_store = kv.host_store
        storage_pools = kv.storage_pools
        if (
            host_store is None
            or storage_pools is None
            or not all(host_store.has(d) for d in handle.block_digests)
            or (
                handle.checkpoint_digest is not None
                and kv.state_checkpoints is not None
                and not kv.state_checkpoints.contains(handle.checkpoint_digest)
            )
        ):
            self._swapped.pop(request_id, None)
            return self._fallback.try_resume(victim, kv, budget)

        restored_tokens = min(handle.token_count, max(0, victim.prefill_target - 1))
        chunk = next_chunk(
            victim.prefill_target,
            restored_tokens,
            budget,
            kv.block_size,
            victim.image_spans,
        )
        if not kv.allocate(request_id, restored_tokens + chunk):
            return None, 0

        allocated = kv.blocks(request_id)
        for idx, digest in enumerate(handle.block_digests):
            dst_ids = [allocated[g][idx] for g in range(len(allocated))]
            if not host_store.promote(digest, dst_ids, storage_pools):
                kv.free(request_id)
                self._swapped.pop(request_id, None)
                return self._fallback.try_resume(victim, kv, budget)

        kv.commit(request_id, restored_tokens)
        if (
            handle.checkpoint_digest is not None
            and self._state_pool is not None
            and kv.state_checkpoints is not None
        ):
            snapshot = kv.state_checkpoints.get(handle.checkpoint_digest)
            if isinstance(snapshot, tuple) and len(cast("tuple[object, ...]", snapshot)) == 2:
                self._state_pool.restore_slot(
                    kv.state_slot(request_id), cast("tuple[Tensor, Tensor]", snapshot)
                )

        self._swapped.pop(request_id, None)
        match = PrefixMatch(
            num_tokens=restored_tokens,
            num_blocks=len(handle.block_digests),
            root=b"",
            digests=handle.block_digests,
            blocks=tuple(chain[: len(handle.block_digests)] for chain in allocated),
            checkpoint_digest=handle.checkpoint_digest,
        )
        return match, chunk
