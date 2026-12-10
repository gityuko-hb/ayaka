"""Internal integrity verification helper split from :mod:`ayaka.kvcache.manager`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.core.errors import EngineError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ayaka.core.types import RequestId
    from ayaka.kvcache.blocks import BlockPool
    from ayaka.kvcache.state_slots import StateCheckpointStore, StateSlotPool
    from ayaka.kvcache.table import BlockTable

__all__ = ["verify_cache_integrity"]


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
    for request_id, req_committed in committed.items():
        counts = {table.num_blocks(request_id, g) for g in range(num_groups)}
        if len(counts) != 1:
            problems.append(f"request {request_id!r} holds uneven blocks across groups")
        elif req_committed > counts.pop() * block_size:
            problems.append(f"request {request_id!r} committed more tokens than it has room for")
    for request_id, (registered, digests) in chains.items():
        if request_id not in committed:
            problems.append(f"request {request_id!r} has a digest chain but no blocks")
            continue
        rows = tuple(table.blocks(request_id, g) for g in range(num_groups))
        for index in range(min(registered, len(digests))):
            held = {pool.digest_of(ids[index]) for pool, ids in zip(pools, rows, strict=True)}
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
