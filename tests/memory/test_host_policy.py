"""Unit tests for pure host memory tier policy planning."""

from __future__ import annotations

import pytest

from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.memory.host_policy import plan_host_memory
from ayaka.utils.host_info import CgroupMemory

pytestmark = pytest.mark.unit

_MIB = 1024 * 1024
_GIB = 1024 * _MIB


def test_disabled_host_memory_returns_zero_blocks() -> None:
    plan = plan_host_memory(
        HostMemoryConfig(enabled=False),
        bytes_per_block=4 * _MIB,
        available_ram_bytes=8 * _GIB,
    )
    assert plan.enabled is False
    assert plan.budget_bytes == 0
    assert plan.max_blocks == 0


def test_plan_host_memory_respects_keep_fraction_cgroup_and_cap() -> None:
    # 10 GiB available, 4 GiB cgroup -> min = 4 GiB, keep 25% = 1 GiB -> 3 GiB budget.
    plan = plan_host_memory(
        HostMemoryConfig(enabled=True, ram_keep_fraction=0.25),
        bytes_per_block=64 * _MIB,
        available_ram_bytes=10 * _GIB,
        cgroup_limit_bytes=4 * _GIB,
    )
    assert plan.enabled is True
    assert plan.keep_bytes == 1 * _GIB
    assert plan.budget_bytes == 3 * _GIB
    assert plan.max_blocks == (3 * _GIB) // (64 * _MIB)

    # Explicit max_host_kv_mb caps below derived RAM ceiling.
    capped = plan_host_memory(
        HostMemoryConfig(enabled=True, ram_keep_fraction=0.20, max_host_kv_mb=512),
        bytes_per_block=16 * _MIB,
        available_ram_bytes=16 * _GIB,
        cgroup_limit_bytes=16 * _GIB,
    )
    assert capped.budget_bytes == 512 * _MIB
    assert capped.max_blocks == 32


def test_plan_host_memory_discounts_inactive_file_and_splits_by_local_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Explicit cgroup usage with reclaimable inactive_file:
    # limit=10 GiB, current=6 GiB, inactive_file=2 GiB -> working_set=4 GiB -> headroom=6 GiB.
    # keep 25% of 6 GiB = 1.5 GiB -> shared budget = 4.5 GiB; split across 2 local ranks = 2.25 GiB.
    plan = plan_host_memory(
        HostMemoryConfig(enabled=True, ram_keep_fraction=0.25),
        bytes_per_block=64 * _MIB,
        available_ram_bytes=16 * _GIB,
        cgroup_limit_bytes=10 * _GIB,
        cgroup_current_bytes=6 * _GIB,
        cgroup_inactive_file_bytes=2 * _GIB,
        cgroup_scope_key="deadbeef" * 4,
        local_ranks=2,
    )
    assert plan.local_ranks == 2
    assert plan.cgroup_scope_key == "deadbeef" * 4
    expected_shared = 6 * _GIB - int(6 * _GIB * 0.25)
    assert plan.budget_bytes == expected_shared // 2
    assert plan.max_blocks == (expected_shared // 2) // (64 * _MIB)

    # Automatic cgroup probe path uses CgroupMemory.headroom_bytes and propagates scope_key.
    monkeypatch.setattr("ayaka.memory.host_policy.host_available_bytes", lambda: 32 * _GIB)
    monkeypatch.setattr(
        "ayaka.memory.host_policy.cgroup_memory",
        lambda: CgroupMemory(
            limit_bytes=8 * _GIB,
            current_bytes=4 * _GIB,
            flavour="cgroup-v2",
            inactive_file_bytes=2 * _GIB,
            scope_key="cafebabe" * 4,
        ),
    )
    probed = plan_host_memory(
        HostMemoryConfig(enabled=True, ram_keep_fraction=0.20),
        bytes_per_block=64 * _MIB,
        local_ranks=4,
    )
    # headroom = 8 - (4 - 2) = 6 GiB; keep 20% -> 4.8 GiB / 4 = 1.2 GiB.
    assert probed.cgroup_scope_key == "cafebabe" * 4
    assert probed.local_ranks == 4
    expected_probed = (6 * _GIB - int(6 * _GIB * 0.20)) // 4
    assert probed.budget_bytes == expected_probed
    assert probed.max_blocks == expected_probed // (64 * _MIB)
