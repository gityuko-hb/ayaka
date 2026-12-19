"""Unit tests for L3 PressureGate, Quarantine, HostCodec L3Store, and Peer kSoft->kHard leases."""

from __future__ import annotations

import pytest

from ayaka.cluster.l3_store import (
    InMemoryL3Store,
    L3OpKind,
    L3PressureGate,
    L3Quarantine,
)
from ayaka.cluster.pd_mutex import InProcessPDMutex
from ayaka.cluster.peer import PeerDirectory, PeerLeaseKind
from ayaka.core.types import KVLayoutKind
from ayaka.kvcache.blocks import BlockPool
from ayaka.kvcache.storage.spec import KVSpec
from ayaka.utils.dtypes import DType

pytestmark = pytest.mark.unit


def test_l3_pressure_gate_hysteresis_and_put_starvation_cap() -> None:
    """PressureGate sheds puts at ``high``, recovers at ``<= low``, and caps ``put <= max // 2``."""
    gate = L3PressureGate(max_ops=8, high=6, low=3)
    assert gate.put_cap == 4

    # Up to 4 puts admitted (max_ops // 2); 5th put dropped without starving gets.
    for _ in range(4):
        assert gate.try_admit_put()
    assert not gate.try_admit_put()
    assert gate.dropped_puts == 1

    # Gets continue to be admitted up to high watermark -> trips hysteresis shedding.
    assert gate.try_admit_get()
    assert gate.try_admit_get()
    assert gate.is_shedding_puts

    # Dropping to 4 (> low=3) keeps shedding puts.
    gate.release(L3OpKind.PUT)
    gate.release(L3OpKind.PUT)
    assert gate.in_flight_total == 4
    assert gate.is_shedding_puts
    assert not gate.try_admit_put()

    # Dropping to 3 (<= low) clears shedding and puts resume.
    gate.release(L3OpKind.GET)
    assert gate.in_flight_total == 3
    assert not gate.is_shedding_puts
    assert gate.try_admit_put()


def test_l3_quarantine_holds_cancelled_and_failed_slots_until_dma_retires() -> None:
    """Cancelled or failed L3 ops quarantine host slots until ``retire_dma`` releases them."""
    q = L3Quarantine()
    q.quarantine_op(10, [3, 5])
    assert q.count == 2
    assert q.is_quarantined(3)
    assert q.is_quarantined(5)
    assert not q.is_quarantined(4)

    released = q.retire_dma(10)
    assert released == (3, 5)
    assert q.count == 0
    assert not q.is_quarantined(3)


def test_l3_store_host_codecs_wht_int4_fp8_quarantine_and_dedup() -> None:
    """InMemoryL3Store compresses with WhtInt4/Fp8, deduplicates via PDMutex, and quarantines."""
    torch = pytest.importorskip("torch")
    spec = KVSpec(
        num_layers=1,
        num_kv_heads=2,
        head_dim=64,
        block_size=4,
        dtype=DType.BF16,
        layout=KVLayoutKind.NHD,
    )
    mutex = InProcessPDMutex(tick_ms=10)
    store = InMemoryL3Store(
        spec,
        max_ops=8,
        pressure_high=6,
        pressure_low=2,
        negative_capacity=2,
        published_capacity=4,
        mutex=mutex,
        owner_id="node-a",
    )

    gen = torch.Generator(device="cpu")
    gen.manual_seed(123)
    k_src = torch.randn((1, 4, 2, 64), generator=gen, dtype=torch.bfloat16)
    v_src = torch.randn((1, 4, 2, 64), generator=gen, dtype=torch.bfloat16)

    d_raw = b"\x01" * 16
    d_fp8 = b"\x02" * 16
    d_wht = b"\x03" * 16

    for digest, codec_name in ((d_raw, "raw"), (d_fp8, "fp8"), (d_wht, "wht_int4")):
        op_put = store.put([digest], [0], codec=codec_name)
        assert op_put is not None
        assert store.execute_put_tensors(op_put, {0: (k_src, v_src)}, codec=codec_name, now_ms=100)
        assert store.is_published(digest)

    assert store.query([d_raw, d_fp8, d_wht, b"\xff" * 16]) == (True, True, True, False)
    assert store.is_negative(b"\xff" * 16)
    assert mutex.active_leases == 0

    # Verify compression ratios: WHT-INT4 < FP8 < Raw.
    raw_bytes = store.encoded_bytes_of(d_raw)
    fp8_bytes = store.encoded_bytes_of(d_fp8)
    wht_bytes = store.encoded_bytes_of(d_wht)
    assert raw_bytes is not None
    assert fp8_bytes is not None
    assert wht_bytes is not None
    assert wht_bytes < fp8_bytes < raw_bytes

    # Round-trip decode WHT-INT4 and verify high cosine similarity.
    k_dst = torch.empty_like(k_src)
    v_dst = torch.empty_like(v_src)
    op_get = store.get([d_wht], [1])
    assert op_get is not None
    assert store.execute_get_tensors(op_get, {1: (k_dst, v_dst)})
    cos_k = float(
        torch.nn.functional.cosine_similarity(
            k_src.float().flatten(), k_dst.float().flatten(), dim=0
        )
    )
    assert cos_k > 0.98

    # Cancel in-flight DMA op -> slot 9 quarantined until retire_dma.
    op_cancel = store.get([d_raw], [9])
    assert op_cancel is not None
    assert store.cancel(op_cancel, dma_in_flight=True)
    assert store.quarantine.is_quarantined(9)
    assert store.retire_dma(op_cancel) == (9,)
    assert not store.quarantine.is_quarantined(9)


def test_peer_directory_ksoft_to_khard_pin_unpin_and_crash_reap() -> None:
    """PeerDirectory keeps kSoft unpinned, pins BlockPool on kHard via PDMutex, and reaps on TTL."""
    mutex = InProcessPDMutex(tick_ms=10)
    peer_pool = BlockPool(5)
    b1 = peer_pool.allocate()
    digest = b"\xcd" * 16
    assert peer_pool.register(b1, digest)
    peer_pool.free(b1)
    assert peer_pool.pinned_count == 0

    directory = PeerDirectory(mutex)
    directory.register_peer("peer-0", (peer_pool,))

    # Phase 1: kSoft hint does not pin VRAM or acquire PDMutex leases.
    hint = directory.advertise("peer-0", 0, b1, digest, ttl_ms=300, now_ms=1000)
    assert hint.kind is PeerLeaseKind.SOFT
    assert peer_pool.pinned_count == 0
    assert mutex.active_leases == 0
    assert directory.lookup([digest], now_ms=1050) == (hint,)

    # Phase 2: Upgrade kSoft -> kHard pins b1 in peer_pool and acquires PDMutex BLOCK_TRANSFER_PIN.
    hard = directory.pin_hard(hint, requester_id="peer-1", ttl_ms=100, now_ms=1060)
    assert hard is not None
    assert hard.kind is PeerLeaseKind.HARD
    assert peer_pool.pinned_count == 1
    assert peer_pool.is_pinned(b1)
    assert directory.active_hard_leases == 1

    # Contention: peer-2 cannot acquire a second hard pin on the same block.
    assert directory.pin_hard(hint, requester_id="peer-2", ttl_ms=100, now_ms=1070) is None

    # Normal unpin restores pinned_count == 0.
    assert directory.unpin_hard(hard, now_ms=1090)
    assert peer_pool.pinned_count == 0
    assert directory.active_hard_leases == 0
    assert mutex.active_leases == 0

    # Crash path: peer-2 acquires kHard and disappears; reap_expired unpins after TTL.
    hard2 = directory.pin_hard(hint, requester_id="peer-2", ttl_ms=50, now_ms=1100)
    assert hard2 is not None
    assert peer_pool.pinned_count == 1
    assert directory.reap_expired(now_ms=1160) == 1
    assert peer_pool.pinned_count == 0
    assert directory.active_hard_leases == 0
    peer_pool.check_integrity()
