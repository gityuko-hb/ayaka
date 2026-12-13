"""Internal integrity verification helper split from :mod:`ayaka.kvcache.manager`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.core.errors import EngineError
from ayaka.kvcache.storage.spec import KVGroup, LatentKVGroup, SparseIndexGroup
from ayaka.utils.math_utils import div_ceil

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ayaka.core.types import RequestId
    from ayaka.kvcache.blocks import BlockPool
    from ayaka.kvcache.prefix.base import PrefixMatch
    from ayaka.kvcache.state_slots import StateCheckpointStore, StateSlotPool
    from ayaka.kvcache.table import BlockTable

__all__ = ["plan_group_allocation", "resolve_group_block_caps", "verify_cache_integrity"]


def plan_group_allocation(
    *,
    request_id: RequestId,
    known: bool,
    base_tokens: int,
    num_tokens: int,
    block_size: int,
    pools: Sequence[BlockPool],
    table: BlockTable,
    group_block_caps: Sequence[int | None],
    prefix: PrefixMatch | None,
    state_slots: StateSlotPool | None,
) -> list[int] | None:
    """Compute per-group blocks to allocate, or ``None`` if capacity or rows cannot fit."""
    shared = prefix.num_blocks if prefix is not None else 0
    wanted = div_ceil(base_tokens + num_tokens, block_size)
    have = [
        table.num_blocks(request_id, g) if known else (min(shared, c) if c else shared)
        for g, c in enumerate(group_block_caps)
    ]
    need = [
        max(0, (min(wanted, c) if c else wanted) - h)
        for h, c in zip(have, group_block_caps, strict=True)
    ]
    if not known and (
        table.free_rows == 0 or (state_slots is not None and state_slots.free_count == 0)
    ):
        return None
    if any(h + n > table.max_blocks_per_request for h, n in zip(have, need, strict=True)):
        return None
    if prefix is not None and shared:
        for pool, ids, c, n in zip(pools, prefix.blocks, group_block_caps, need, strict=True):
            attach = ids[:c] if c is not None else ids
            if pool.free_count - sum(1 for bid in attach if pool.is_free(bid)) < n:
                return None
    elif any(p.free_count < n for p, n in zip(pools, need, strict=True)):
        return None
    return need


def resolve_group_block_caps(
    groups: Sequence[KVGroup | LatentKVGroup | SparseIndexGroup],
    block_size: int,
) -> tuple[int | None, ...]:
    """Validate group couplings / loop bindings and return per-group local window block caps."""
    count = len(groups)
    caps: list[int | None] = []
    for idx, grp in enumerate(groups):
        if isinstance(grp, KVGroup) and grp.loop_binding is not None:
            src = grp.loop_binding.source_group_index
            if not 0 <= src < count or src == idx:
                raise ValueError(
                    f"group {idx} loop_binding.source_group_index={src} must reference "
                    f"another group in 0..{count - 1}"
                )
            win = grp.loop_binding.local_sliding_window
            caps.append(div_ceil(win, block_size) if win is not None else None)
        elif isinstance(grp, SparseIndexGroup) and grp.coupled_with is not None:
            coupled = grp.coupled_with
            if not 0 <= coupled < count or coupled == idx:
                raise ValueError(
                    f"group {idx} coupled_with={coupled} must reference "
                    f"another group in 0..{count - 1}"
                )
            caps.append(None)
        else:
            caps.append(None)
    return tuple(caps)


def verify_cache_integrity(
    *,
    num_groups: int,
    block_size: int,
    pools: Sequence[BlockPool],
    table: BlockTable,
    committed: Mapping[RequestId, int],
    chains: Mapping[RequestId, tuple[int, Sequence[bytes]]],
    state_slots: StateSlotPool | None,
    state_checkpoints: StateCheckpointStore | None,
    group_block_caps: Sequence[int | None] | None = None,
) -> None:
    """Verify block pool accounting, table rows, digest chains, and hybrid state pools."""
    problems: list[str] = []
    for group, pool in enumerate(pools):
        try:
            pool.check_integrity()
        except EngineError as exc:
            problems.append(f"group {group}: {exc}")
        expected_cached = sum(
            1 for block_id in pool.free_queue() if pool.digest_of(block_id) is not None
        )
        if pool.cached_count != expected_cached:
            problems.append(
                f"group {group}: cached_count is {pool.cached_count}, expected {expected_cached}"
            )
        seen: dict[int, int] = {}
        for request_id in committed:
            chain = table.blocks(request_id, group)
            if len(set(chain)) != len(chain):
                problems.append(f"group {group}: request {request_id!r} holds a block twice")
            for block_id in chain:
                seen[block_id] = seen.get(block_id, 0) + 1
        for block_id in range(1, pool.num_blocks):
            if pool.ref_count(block_id) != seen.get(block_id, 0):
                problems.append(
                    f"group {group} block {block_id}: {pool.ref_count(block_id)} references, "
                    f"{seen.get(block_id, 0)} in the table"
                )
    caps = tuple(group_block_caps) if group_block_caps is not None else (None,) * num_groups
    for request_id, req_committed in committed.items():
        uncapped_counts = {
            table.num_blocks(request_id, g) for g in range(num_groups) if caps[g] is None
        }
        if len(uncapped_counts) > 1:
            problems.append(f"request {request_id!r} holds uneven blocks across groups")
        elif uncapped_counts and req_committed > uncapped_counts.pop() * block_size:
            problems.append(f"request {request_id!r} committed more tokens than it has room for")
        for g in range(num_groups):
            cap = caps[g]
            if cap is not None and table.num_blocks(request_id, g) > cap:
                problems.append(f"request {request_id!r} group {g} exceeds local window cap {cap}")
    for request_id, (registered, digests) in chains.items():
        if request_id not in committed:
            problems.append(f"request {request_id!r} has a digest chain but no blocks")
            continue
        uncapped_pairs = [
            (pools[g], table.blocks(request_id, g)) for g in range(num_groups) if caps[g] is None
        ]
        for index in range(min(registered, len(digests))):
            held = {pool.digest_of(ids[index]) for pool, ids in uncapped_pairs}
            if len(held) != 1:
                problems.append(
                    f"request {request_id!r} block {index} has different digests per group"
                )
            elif None not in held and held != {digests[index]}:
                problems.append(
                    f"request {request_id!r} block {index} is registered under another digest"
                )
    in_use = table.max_requests - table.free_rows
    if in_use != len(committed):
        problems.append(f"{in_use} table rows in use for {len(committed)} requests")
    if state_slots is not None:
        try:
            state_slots.check_integrity()
        except EngineError as exc:
            problems.append(str(exc))
        if state_slots.used_count != len(committed):
            problems.append(
                f"{state_slots.used_count} state slots in use for {len(committed)} requests"
            )
        for request_id in committed:
            if not state_slots.has(request_id):
                problems.append(f"request {request_id!r} holds KV without a state slot")
    if state_checkpoints is not None:
        try:
            state_checkpoints.check_integrity()
        except EngineError as exc:
            problems.append(str(exc))
    if problems:
        raise EngineError("KV cache is inconsistent: " + "; ".join(problems))
