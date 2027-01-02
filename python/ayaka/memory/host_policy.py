"""Pure host-RAM KV tier budget planning from available memory and cgroup limits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ayaka.utils.host_info import cgroup_memory, host_available_bytes
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from ayaka.configs.host_memory import HostMemoryConfig

__all__ = ["HostMemoryPlan", "plan_host_memory"]

_MIB = 1024 * 1024


@dataclass(frozen=True, slots=True)
class HostMemoryPlan:
    """Computed capacity of the optional host-RAM KV cache tier."""

    enabled: bool
    budget_bytes: int
    max_blocks: int
    keep_bytes: int
    available_ram_bytes: int | None
    cgroup_limit_bytes: int | None
    pinned: bool
    allow_pageable: bool
    local_ranks: int = 1
    cgroup_scope_key: str = ""


def plan_host_memory(
    config: HostMemoryConfig,
    *,
    bytes_per_block: int,
    available_ram_bytes: int | None = None,
    cgroup_limit_bytes: int | None = None,
    cgroup_current_bytes: int | None = None,
    cgroup_inactive_file_bytes: int = 0,
    cgroup_scope_key: str = "",
    local_ranks: int = 1,
) -> HostMemoryPlan:
    """Plan host-RAM KV tier capacity while preserving OS headroom.

    Discounts reclaimable ``inactive_file`` page cache from cgroup usage and divides the
    shared host/cgroup budget evenly across ``local_ranks`` sharing the same scope.

    Args:
        config: Host memory tier configuration.
        bytes_per_block: Total host bytes required per KV block across all groups.
        available_ram_bytes: Optional injected available host RAM (bytes) for testing.
        cgroup_limit_bytes: Optional injected container memory limit (bytes) for testing.
        cgroup_current_bytes: Optional injected container memory usage (bytes) for testing.
        cgroup_inactive_file_bytes: Reclaimable ``inactive_file`` bytes to subtract from
            ``cgroup_current_bytes`` when computing cgroup headroom.
        cgroup_scope_key: Optional cgroup scope key; probed automatically when omitted.
        local_ranks: Number of local engine ranks sharing this host/cgroup budget (>= 1).
    """
    block_bytes = require_int(bytes_per_block, "bytes_per_block", minimum=1)
    ranks = require_int(local_ranks, "local_ranks", minimum=1)
    inactive_file = require_int(cgroup_inactive_file_bytes, "cgroup_inactive_file_bytes", minimum=0)
    avail = available_ram_bytes if available_ram_bytes is not None else host_available_bytes()
    cg_limit = cgroup_limit_bytes
    cg_headroom: int | None = cg_limit
    scope_key = cgroup_scope_key
    if cg_limit is None and available_ram_bytes is None:
        cg = cgroup_memory()
        cg_limit = cg.limit_bytes
        cg_headroom = cg.headroom_bytes
        if not scope_key:
            scope_key = cg.scope_key
    elif cg_limit is not None and cgroup_current_bytes is not None:
        current = require_int(cgroup_current_bytes, "cgroup_current_bytes", minimum=0)
        working_set = max(0, current - inactive_file)
        cg_headroom = max(0, cg_limit - working_set)

    if not config.enabled:
        return HostMemoryPlan(
            enabled=False,
            budget_bytes=0,
            max_blocks=0,
            keep_bytes=0,
            available_ram_bytes=avail,
            cgroup_limit_bytes=cg_limit,
            pinned=config.pinned,
            allow_pageable=config.allow_pageable,
            local_ranks=ranks,
            cgroup_scope_key=scope_key,
        )

    candidates = [x for x in (avail, cg_headroom) if x is not None]
    effective_ram = min(candidates) if candidates else 0
    keep_bytes = int(effective_ram * config.ram_keep_fraction)
    shared_budget = max(0, effective_ram - keep_bytes)
    budget_bytes = shared_budget // ranks
    if config.max_host_kv_mb is not None:
        cap = config.max_host_kv_mb * _MIB
        budget_bytes = min(budget_bytes, cap) if effective_ram > 0 else cap
    max_blocks = budget_bytes // block_bytes
    return HostMemoryPlan(
        enabled=True,
        budget_bytes=budget_bytes,
        max_blocks=max_blocks,
        keep_bytes=keep_bytes,
        available_ram_bytes=avail,
        cgroup_limit_bytes=cg_limit,
        pinned=config.pinned,
        allow_pageable=config.allow_pageable,
        local_ranks=ranks,
        cgroup_scope_key=scope_key,
    )
