"""``cached_prefix_tokens``: what a prompt would not have to compute, over every cache tier."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.types import KVLayoutKind, RequestId
from ayaka.kvcache.disk_prefix import DiskPrefix
from ayaka.kvcache.disk_store import DiskKVStore
from ayaka.kvcache.host_store import HostKVStore
from ayaka.kvcache.manager import KVCacheManager, PrefixLookup
from ayaka.kvcache.prefix.hash_cache import HashPrefixCache
from ayaka.kvcache.prefix.hashing import ChainRoot
from ayaka.kvcache.storage.pool import KVPool
from ayaka.kvcache.storage.spec import KVGroup, KVSpec
from ayaka.scheduler.scheduler import Scheduler
from ayaka.utils.dtypes import DType
from fake_runner import BLOCK_SIZE, make_kv, rid

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

pytestmark = pytest.mark.unit


def _cached(tokens: Sequence[int], *, salt: str | None = None) -> KVCacheManager:
    kv = make_kv(num_blocks=129, max_blocks=64, prefix=True)
    match = kv.match_prefix(tokens, salt)
    assert kv.allocate(rid("seed"), len(tokens), match)
    kv.commit(rid("seed"), len(tokens))
    kv.cache_blocks(rid("seed"), tokens[: len(tokens) // BLOCK_SIZE * BLOCK_SIZE])
    kv.free(rid("seed"))
    return kv


@pytest.mark.parametrize("length", [1, BLOCK_SIZE, BLOCK_SIZE + 1, 40 * BLOCK_SIZE, 163])
def test_it_agrees_with_the_match_a_request_gets(length: int) -> None:
    tokens = list(range(40 * BLOCK_SIZE + 3))
    kv = _cached(tokens)

    match = kv.match_prefix(tokens[:length], None)

    assert match is not None
    assert kv.cached_prefix_tokens(tokens[:length]) == match.num_tokens


def test_it_ends_at_the_first_block_that_differs() -> None:
    tokens = list(range(40 * BLOCK_SIZE))
    kv = _cached(tokens)
    changed = [*tokens[: 21 * BLOCK_SIZE], 999, *tokens[21 * BLOCK_SIZE + 1 :]]

    assert kv.cached_prefix_tokens(changed) == 21 * BLOCK_SIZE
    assert kv.cached_prefix_tokens(tokens, "another tenant") == 0


def test_a_cold_prompt_hashes_only_the_first_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    kv = _cached(list(range(8)))
    prefix: Any = kv._prefix  # pyright: ignore[reportPrivateUsage]
    hashed: list[int] = []
    digests = prefix.digests

    def counting(parent: bytes, tokens: Sequence[int]) -> list[bytes]:
        hashed.append(len(tokens) // BLOCK_SIZE)
        return digests(parent, tokens)

    monkeypatch.setattr(prefix, "digests", counting)

    assert kv.cached_prefix_tokens([7] * 10_000) == 0
    assert hashed == [8]


def test_without_a_prefix_cache_nothing_is_cached() -> None:
    assert make_kv().cached_prefix_tokens(list(range(64))) == 0
    assert make_kv().cached_prefix_lookup(list(range(64))) == PrefixLookup()


def test_cached_prefix_lookup_splits_vram_ram_and_disk_and_feeds_promote_observer(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    spec = KVSpec(
        num_layers=1,
        num_kv_heads=2,
        head_dim=4,
        block_size=BLOCK_SIZE,
        dtype=DType.FP32,
        layout=KVLayoutKind.NHD,
    )
    group = KVGroup(layer_ids=(0,), spec=spec)
    block_bytes = spec.bytes_per_block()
    pools = [KVPool(group, 5, device="cpu")]  # 4 usable blocks
    host = HostKVStore([group], capacity_blocks=8, pinned=False, allow_pageable=True)
    (tmp_path / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
    disk_store = DiskKVStore(tmp_path / "disk_kv", max_bytes=4 * 1024 * 1024)
    disk_prefix = DiskPrefix(disk_store, tmp_path, "test-lookup")
    kv = KVCacheManager(
        [group],
        [5],
        max_requests=4,
        max_blocks_per_request=4,
        prefix=HashPrefixCache(
            ChainRoot(model_id="tiny", dtype="fp32", codec="raw", block_size=BLOCK_SIZE)
        ),
        host_store=host,
        pools=pools,
    )
    kv.attach_disk(disk_prefix)
    scheduler = Scheduler(SchedulerConfig(slo_admission=True), kv)
    try:
        # Prompt of 3 blocks + 1 tail token -> 3 cacheable prefix blocks (4 blocks total).
        prompt = list(range(3 * BLOCK_SIZE + 1))
        m1 = kv.match_and_promote_prefix(prompt, None)
        assert m1 is not None
        assert kv.allocate(RequestId("seed"), len(prompt), m1)
        kv.commit(RequestId("seed"), len(prompt))
        kv.cache_blocks(RequestId("seed"), prompt[: 3 * BLOCK_SIZE])
        kv.free(RequestId("seed"))
        disk_prefix.flush()

        # All 3 blocks start in VRAM.
        assert kv.cached_prefix_lookup(prompt) == PrefixLookup(
            vram_tokens=3 * BLOCK_SIZE,
            ram_tokens=0,
            disk_tokens=0,
            ram_bytes=0,
            disk_bytes=0,
        )

        # Allocate 3 unrelated blocks: 1 uncached free block + evicts 2 prefix blocks -> Host RAM.
        other = [500 + i for i in range(3 * BLOCK_SIZE)]
        m2 = kv.match_prefix(other, None)
        assert m2 is not None
        assert kv.allocate(RequestId("evict"), 3 * BLOCK_SIZE, m2)
        kv.commit(RequestId("evict"), 3 * BLOCK_SIZE)
        kv.free(RequestId("evict"))
        host.flush()

        # Read-only lookup sees 1 VRAM block + 2 RAM blocks without triggering any promote.
        calls_before = kv.tier_stats().promote_calls
        lookup_ram = kv.cached_prefix_lookup(prompt)
        assert lookup_ram == PrefixLookup(
            vram_tokens=BLOCK_SIZE,
            ram_tokens=2 * BLOCK_SIZE,
            disk_tokens=0,
            ram_bytes=2 * block_bytes,
            disk_bytes=0,
        )
        assert lookup_ram.total_tokens == kv.cached_prefix_tokens(prompt)
        assert kv.tier_stats().promote_calls == calls_before

        # Promoting from Host RAM triggers the promote observer -> RAM transfer EWMA populated.
        promoted_ram = kv.match_and_promote_prefix(prompt, None)
        assert promoted_ram is not None
        assert promoted_ram.num_blocks == 3
        ram_rates = scheduler.latency.transfer_rates("ram")
        assert ram_rates.samples == 1
        assert ram_rates.wire_bps is not None
        assert ram_rates.wire_bps > 0.0
        assert ram_rates.effective_bps is not None
        assert ram_rates.wire_bps >= ram_rates.effective_bps > 0.0

        # Cold restart without Host RAM: all 3 prefix blocks live exclusively on SSD.
        kv_disk = KVCacheManager(
            [group],
            [5],
            max_requests=4,
            max_blocks_per_request=4,
            prefix=HashPrefixCache(
                ChainRoot(model_id="tiny", dtype="fp32", codec="raw", block_size=BLOCK_SIZE)
            ),
            pools=pools,
        )
        kv_disk.attach_disk(disk_prefix)
        disk_scheduler = Scheduler(SchedulerConfig(slo_admission=True), kv_disk)

        lookup_disk = kv_disk.cached_prefix_lookup(prompt)
        assert lookup_disk == PrefixLookup(
            vram_tokens=0,
            ram_tokens=0,
            disk_tokens=3 * BLOCK_SIZE,
            ram_bytes=0,
            disk_bytes=3 * block_bytes,
        )
        # Promoting from SSD populates the SSD transfer EWMA chain.
        promoted_disk = kv_disk.match_and_promote_prefix(prompt, None)
        assert promoted_disk is not None
        assert promoted_disk.num_blocks == 3
        ssd_rates = disk_scheduler.latency.transfer_rates("ssd")
        assert ssd_rates.samples == 1
        assert ssd_rates.wire_bps is not None
        assert ssd_rates.wire_bps > 0.0
        assert ssd_rates.effective_bps is not None
        assert ssd_rates.wire_bps >= ssd_rates.effective_bps > 0.0
    finally:
        disk_prefix.close()
        host.close()
