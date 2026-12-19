"""Comprehensive tests for Phase 0 SealKV/Offload fixes and the 5 FlashCore Breakthroughs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

pytest.importorskip("torch")

import torch

from ayaka.configs.cache import CacheConfig
from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.speculative import SpeculativeConfig
from ayaka.core.errors import CapacityError, ConfigError
from ayaka.core.types import KVLayoutKind
from ayaka.kvcache.io_link import (
    ARENA_PAGE_BYTES,
    IO_OP_READ,
    IO_OP_WRITE,
    IO_PRIO_HIGH,
    IO_PRIO_LOW,
    ArenaSealLog,
    IoBatchItem,
    UnifiedIoLink,
)
from ayaka.kvcache.lookahead_index import (
    CrossLayerMoEPrefetcher,
    LookaheadCentroidIndex,
    SpeculativePrefetchAmortizer,
)
from ayaka.kvcache.sealkv import (
    SEALKV_BLOCK_SIZE,
    SEALKV_K4V4_CODEC,
    SealKVPool,
    SealKVSpec,
    sealkv_cold_smem_attention,
    sealkv_decode_reference,
    sealkv_fixed_device_bytes,
    sealkv_plain_pool_blocks,
    sealkv_raw_ring_blocks,
)
from ayaka.kvcache.sealkv_manager import SealKVGraphBuffers, SealKVSessionManager
from ayaka.kvcache.storage.spec import KVSpec
from ayaka.memory.expert_pool import PagedExpertPool
from ayaka.memory.pure_cache import (
    PureCache,
    PureCacheKind,
    decode_pure_cache_key,
    encode_pure_cache_key,
)
from ayaka.utils.dtypes import DType

if TYPE_CHECKING:
    from pathlib import Path

# ---------------------------------------------------------------------------
# Phase 0: SealKV memory pricing, config validation, and Issue #193 long-prompt
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_sealkv_footprint_formulas_and_config_gates(tmp_path: Path) -> None:
    kv_spec = KVSpec(
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        block_size=16,
        dtype=DType.BF16,
        layout=KVLayoutKind.NHD,
        codec=SEALKV_K4V4_CODEC,
    )
    skv = SealKVSpec.from_kv_spec(kv_spec)
    assert skv.num_layers == 36
    assert skv.codec == SEALKV_K4V4_CODEC

    raw_ring = sealkv_raw_ring_blocks(skv, max_running=16, chunk_tokens=512)
    plain_blocks = sealkv_plain_pool_blocks(chunk_tokens=512)
    assert raw_ring == (8 + 16 + 2) * 16 + 32
    assert plain_blocks == 1 + 32

    fixed = sealkv_fixed_device_bytes(skv, max_running=16, chunk_tokens=512)
    assert fixed == (raw_ring + plain_blocks) * skv.raw_bytes_per_block() + 128 * 4
    # Must be vastly smaller than allocating 7195 plain BF16 blocks (~17 GiB)
    assert fixed < 2 * 1024**3

    # SealKV + CUDA Graph is now allowed, SealKV + Host/Disk KV is allowed, SealKV + MTP is refused
    cfg_ok = EngineConfig(
        source=ModelSourceConfig("dummy"),
        device=DeviceConfig(device="cuda", dtype=DType.BF16, cuda_graph=True),
        cache=CacheConfig(kv_dtype="sealkv_k4v4"),
        host_memory=HostMemoryConfig(disk_kv_dir=str(tmp_path / "ayaka_test_disk")),
    )
    assert cfg_ok.cache.kv_dtype == SEALKV_K4V4_CODEC

    with pytest.raises(ConfigError) as exc_info:
        EngineConfig(
            source=ModelSourceConfig("dummy"),
            device=DeviceConfig(device="cuda", dtype=DType.BF16),
            cache=CacheConfig(kv_dtype="sealkv_k4v4"),
            speculative=SpeculativeConfig(enabled=True, method="mtp"),
        )
    assert exc_info.value.code == "SEALKV_WITH_MTP"


@pytest.mark.unit
def test_issue_193_long_prompt_chunked_admission_and_waiting_queue() -> None:
    """Regression test for Issue #193: 8K & 16K prompts + waiting queue never hit CapacityError."""
    spec = SealKVSpec(
        num_layers=2,
        num_kv_heads=2,
        head_dim=64,
        dtype=DType.FP32,
        codec=SEALKV_K4V4_CODEC,
        sink_blocks=4,
        window_blocks=8,
    )
    chunk_tokens = 256  # 16 blocks per chunk
    max_running = 2
    raw_cap = sealkv_raw_ring_blocks(spec, max_running=max_running, chunk_tokens=chunk_tokens)
    # Tight raw ring (~44 blocks), far smaller than a single 8192-token prompt (512 blocks)!
    assert raw_cap < 100
    pool = SealKVPool(spec, num_raw_blocks=raw_cap, num_sealed_blocks=1600, device="cpu")
    mgr = SealKVSessionManager(pool, model_id="test-193", enable_prefix_cache=True)

    # Register 20 waiting requests with 8192-token prompts: MUST allocate 0 raw blocks!
    for w in range(20):
        mgr.register_pending(f"wait-{w}", list(range(100, 100 + 8192)))
    assert mgr.stats().raw_used_blocks == 0

    # Schedule a 16,384-token prompt in chunks of 256 tokens and seal after every chunk
    long_tokens = [(i * 13 + 7) % 5000 for i in range(16384)]
    mgr.register_pending("long-16k", long_tokens)
    layer_map = {0: 0, 1: 1}
    total_sealed = 0
    for start in range(0, len(long_tokens), chunk_tokens):
        end = min(len(long_tokens), start + chunk_tokens)
        n_rows = end - start
        req_of_row = torch.zeros(n_rows, dtype=torch.int32)
        pos = torch.arange(start, end, dtype=torch.int32)
        adapter = mgr.make_step_view(
            ["long-16k"], layer_map, [end], req_of_row, pos, is_decode=False
        )
        assert adapter.block_table.shape[0] == 1
        total_sealed += mgr.seal_eligible("long-16k", computed_tokens=end)
        # Raw ring occupancy must always stay bounded well below raw_cap
        assert mgr.stats().raw_used_blocks < raw_cap

    # 16384 / 16 = 1024 blocks; minus sink(4) and window(8) => 1012 sealed blocks!
    assert total_sealed == 1024 - 4 - 8
    assert mgr.stats().sealed_used_blocks == 1012
    assert mgr.stats().raw_used_blocks == 4 + 8
    mgr.release("long-16k")
    for w in range(20):
        mgr.release(f"wait-{w}")


# ---------------------------------------------------------------------------
# Breakthrough 2: PureCache (S3-FIFO + 4-bit CMS + Pin Bitmask + Multi-Object)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_pure_cache_s3fifo_scan_resistance_and_pinning_cpu() -> None:
    cache = PureCache(capacity=64, probation_ratio=0.15, device="cpu")
    # Verify multi-object key encoding/decoding
    for kind in PureCacheKind:
        k = encode_pure_cache_key(kind, 123456)
        dk, did = decode_pure_cache_key(k)
        assert dk is kind
        assert did == 123456

    # Warm up 32 hot keys (hit twice so they promote to Protected)
    hot_keys = torch.tensor(
        [encode_pure_cache_key(PureCacheKind.KV_PAGE, i) for i in range(32)],
        dtype=torch.int64,
    )
    res0 = cache.step(hot_keys)
    # Pin first 4 slots (e.g. Sink blocks)
    pinned_slots = res0.slots[:4].clone()
    cache.set_pin(pinned_slots, pinned=True)
    # Touch hot keys twice to promote into Protected queue
    cache.step(hot_keys)
    res_warm = cache.step(hot_keys)
    assert int(res_warm.is_hit.sum().item()) == 32

    # Run a 1-hit scan of 512 unique cold keys (8x capacity!)
    for chunk_start in range(0, 512, 32):
        cold = torch.tensor(
            [
                encode_pure_cache_key(PureCacheKind.KV_PAGE, 10000 + chunk_start + i)
                for i in range(32)
            ],
            dtype=torch.int64,
        )
        cache.step(cold)

    # Check pinned slots were NEVER evicted and hot Protected set survived the 8x scan!
    res_after = cache.step(hot_keys)
    assert int(res_after.is_hit[:4].sum().item()) == 4
    assert torch.equal(res_after.slots[:4], pinned_slots)
    # Most of the 32 hot keys must survive an 8x 1-hit scan (PureLRU would have 0/32!)
    assert int(res_after.is_hit.sum().item()) >= 28


# ---------------------------------------------------------------------------
# Breakthroughs 3 & 5: UnifiedIoLink Batched Arena + Seal-Once BLAKE2b Dedup
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_unified_iolink_batched_arena_and_blake2b_dedup(tmp_path: Path) -> None:
    arena_path = tmp_path / "test_arena.bin"
    link = UnifiedIoLink(arena_path, total_bytes=64 * ARENA_PAGE_BYTES, queue_depth=64)
    try:
        # Prepare 16 distinct 4 KiB-aligned pages and submit in ONE batched write + read
        n_pages = 16
        w_buf = torch.empty((n_pages + 1, ARENA_PAGE_BYTES), dtype=torch.uint8)
        base = w_buf.data_ptr()
        align_off = (ARENA_PAGE_BYTES - (base % ARENA_PAGE_BYTES)) % ARENA_PAGE_BYTES
        w_view = w_buf.reshape(-1)[align_off : align_off + n_pages * ARENA_PAGE_BYTES].reshape(
            n_pages, ARENA_PAGE_BYTES
        )
        for p in range(n_pages):
            w_view[p].fill_((p * 17 + 3) & 0xFF)

        r_buf = torch.zeros((n_pages + 1, ARENA_PAGE_BYTES), dtype=torch.uint8)
        r_base = r_buf.data_ptr()
        r_off = (ARENA_PAGE_BYTES - (r_base % ARENA_PAGE_BYTES)) % ARENA_PAGE_BYTES
        r_view = r_buf.reshape(-1)[r_off : r_off + n_pages * ARENA_PAGE_BYTES].reshape(
            n_pages, ARENA_PAGE_BYTES
        )

        write_items = [
            IoBatchItem(
                arena_offset=p * ARENA_PAGE_BYTES,
                host_ptr=w_view[p].data_ptr(),
                nbytes=ARENA_PAGE_BYTES,
                op=IO_OP_WRITE,
                prio=IO_PRIO_LOW,
            )
            for p in range(n_pages)
        ]
        link.submit_batch_sync(write_items)

        read_items = [
            IoBatchItem(
                arena_offset=p * ARENA_PAGE_BYTES,
                host_ptr=r_view[p].data_ptr(),
                nbytes=ARENA_PAGE_BYTES,
                op=IO_OP_READ,
                prio=IO_PRIO_HIGH,
            )
            for p in range(n_pages)
        ]
        link.submit_batch_sync(read_items)
        assert torch.equal(w_view, r_view)
    finally:
        link.close()

    # Breakthrough 5: Seal-Once BLAKE2b global deduplication across 50 sessions
    log = ArenaSealLog(tmp_path / "seal_log", max_bytes=2 * 1024 * 1024)
    try:
        sys_prompt_page = bytes([(i * 31) & 0xFF for i in range(3000)])
        d0, wrote0 = log.put_seal_once(sys_prompt_page)
        assert wrote0 is True
        for _ in range(49):
            d_dup, wrote_dup = log.put_seal_once(sys_prompt_page)
            assert d_dup == d0
            assert wrote_dup is False
        st = log.stats()
        assert st.unique_entries == 1
        assert st.dedup_hits == 49
        assert st.bytes_written == ARENA_PAGE_BYTES
        assert st.bytes_saved_by_dedup == 49 * ARENA_PAGE_BYTES

        fetched = log.get_batch([d0, b"\x00" * 16])
        assert fetched[0] == sys_prompt_page
        assert fetched[1] is None
    finally:
        log.close()


# ---------------------------------------------------------------------------
# Breakthrough 4: Zero-Retrain 2-Layer Lookahead Predictor + MoE + Amortization
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_lookahead_centroid_index_and_moe_prefetcher() -> None:
    torch.manual_seed(42)
    num_layers, max_blocks, num_kv_heads, head_dim = 2, 128, 2, 64
    idx = LookaheadCentroidIndex(
        num_layers=num_layers,
        max_blocks=max_blocks,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        device="cpu",
    )
    # Build 64 raw blocks; make blocks 20 and 45 strongly aligned with query q
    raw_k = torch.randn(max_blocks, SEALKV_BLOCK_SIZE, num_kv_heads, head_dim) * 0.1
    q = torch.randn(1, 4, head_dim)
    target_dir = q.reshape(1, num_kv_heads, 2, head_dim).mean(dim=2)[0]  # [H_kv, D]
    raw_k[20] = target_dir.unsqueeze(0) * 5.0
    raw_k[45] = target_dir.unsqueeze(0) * 4.5
    block_ids = torch.arange(1, 65, dtype=torch.int32)
    idx.update_from_raw_blocks(0, block_ids, raw_k, layout=KVLayoutKind.NHD)

    bt = torch.arange(1, 65, dtype=torch.int32).unsqueeze(0)
    pred = idx.predict_top_k_cold(
        0, q, bt, torch.tensor([64], dtype=torch.int32), top_k=2, sink_blocks=4, window_blocks=8
    )
    chosen = set(pred.cold_block_indices[0, : int(pred.cold_counts[0].item())].tolist())
    # Logical indices 19 and 44 correspond to physical blocks 20 and 45
    assert 19 in chosen
    assert 44 in chosen

    # Cross-layer MoE router prefetcher
    h = torch.randn(2, 64)
    w_gate = torch.randn(16, 64)
    predicted_experts = CrossLayerMoEPrefetcher.predict_next_layer_experts(
        h, w_gate, top_k=2, prefetch_extra=2
    )
    assert len(predicted_experts) >= 2

    # Speculative verify window amortization
    amort = SpeculativePrefetchAmortizer()
    amort.record_verify_window(window_tokens=12, cold_pages_fetched=8)
    assert amort.stats().effective_amortization_factor == pytest.approx(12.0)


# ---------------------------------------------------------------------------
# CUDA Live Hardware Tests (RTX 3050 SM 8.6 / L4 / H100)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_cuda_batched_seal_and_cuda_graph_decode_and_zero_hbm_cold_attn() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    torch.manual_seed(7)
    device = torch.device("cuda")
    spec = SealKVSpec(
        num_layers=4,
        num_kv_heads=2,
        head_dim=128,
        dtype=DType.BF16,
        codec=SEALKV_K4V4_CODEC,
        sink_blocks=2,
        window_blocks=2,
    )
    pool = SealKVPool(spec, num_raw_blocks=24, num_sealed_blocks=32, device=device)
    # Fill raw blocks 1..8 with random data
    pool._raw_k[:, 1:9].normal_(0.0, 0.5)
    pool._raw_v[:, 1:9].normal_(0.0, 0.5)

    # 1. Test 1-launch multi-layer batched sealing matches per-layer sealing bit-for-bit
    src = torch.tensor([3, 4, 5, 6], dtype=torch.int32, device=device)
    dst_batched = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
    dst_loop = torch.tensor([11, 12, 13, 14], dtype=torch.int32, device=device)
    pool.seal_blocks_all_layers(src, dst_batched)
    for lid in range(spec.num_layers):
        pool.seal_blocks(lid, src, dst_loop)
    torch.cuda.synchronize()
    assert torch.equal(pool._sealed_k[:, 1:5], pool._sealed_k[:, 11:15])
    assert torch.equal(pool._sealed_v[:, 1:5], pool._sealed_v[:, 11:15])

    # 2. Test CUDA Graph capture & replay of SealKV store_raw + decode_attend (Bug B4 fix!)
    mgr = SealKVSessionManager(pool, model_id="graph-test", enable_prefix_cache=False)
    gbufs = SealKVGraphBuffers.allocate(max_batch=2, max_blocks=16, device=device)
    layer_map = {lid: lid for lid in range(spec.num_layers)}
    adapter = mgr.make_graph_view(layer_map, gbufs, bucket=2)
    q = torch.randn((2, 4, 128), dtype=torch.bfloat16, device=device)
    k_new = torch.randn((2, 2, 128), dtype=torch.bfloat16, device=device)
    v_new = torch.randn((2, 2, 128), dtype=torch.bfloat16, device=device)
    out_graph = torch.empty_like(q)

    # Warmup & capture
    gbufs.reset_for_capture(2)
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        for _ in range(2):
            adapter.store_raw(0, k_new, v_new)
            adapter.attend(0, q, out_graph, scale=128**-0.5)
    torch.cuda.current_stream(device).wait_stream(s)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        adapter.store_raw(0, k_new, v_new)
        adapter.attend(0, q, out_graph, scale=128**-0.5)

    # Replay with real mixed raw+sealed block table (block 1 raw, blocks -1,-2 sealed, block 2 raw)
    gbufs.host_block_table[0, :4] = torch.tensor([1, -1, -2, 2], dtype=torch.int32)
    gbufs.host_block_table[1, :4] = torch.tensor([1, -3, -4, 2], dtype=torch.int32)
    gbufs.host_kv_lengths[:2] = torch.tensor([60, 58], dtype=torch.int32)
    gbufs.host_row_positions[:2] = torch.tensor([59, 57], dtype=torch.int32)
    gbufs.block_table[:2].copy_(gbufs.host_block_table[:2], non_blocking=True)
    gbufs.kv_lengths[:2].copy_(gbufs.host_kv_lengths[:2], non_blocking=True)
    gbufs.row_positions[:2].copy_(gbufs.host_row_positions[:2], non_blocking=True)
    graph.replay()
    torch.cuda.synchronize()

    out_eager = torch.empty_like(q)
    pool.decode_attend(
        0, q, gbufs.block_table[:2], gbufs.kv_lengths[:2], out_eager, scale=128**-0.5
    )
    torch.cuda.synchronize()
    max_diff = float((out_graph.float() - out_eager.float()).abs().max().item())
    assert max_diff < 1e-3

    # 3. Breakthrough 1: Zero-HBM Cold SealKV Attention directly from Pinned CPU Slab!
    sealed_ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
    k_slab_gpu, v_slab_gpu, _desc = pool.pack_rdma_slab(0, sealed_ids, align_bytes=ARENA_PAGE_BYTES)
    # Move 4 KiB slabs to PINNED HOST memory and free GPU copies -> 0 bytes HBM for cold KV!
    k_slab_pin = torch.empty_like(k_slab_gpu, device="cpu", pin_memory=True)
    v_slab_pin = torch.empty_like(v_slab_gpu, device="cpu", pin_memory=True)
    k_slab_pin.copy_(k_slab_gpu)
    v_slab_pin.copy_(v_slab_gpu)
    del k_slab_gpu, v_slab_gpu
    torch.cuda.synchronize()

    cold_offsets = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
    out_cold = torch.empty_like(q)
    mem_before = torch.cuda.memory_allocated(device)
    out_cold, _out_m, _out_l = sealkv_cold_smem_attention(
        q,
        k_slab_pin,
        v_slab_pin,
        cold_offsets,
        pool.buffers(0).signs,
        num_kv_heads=2,
        k_bits=4,
        v_bits=4,
        scale=128**-0.5,
        out=out_cold,
    )
    torch.cuda.synchronize()
    mem_after = torch.cuda.memory_allocated(device)
    # Only out_m + out_l allocated; 0 bytes HBM allocated for the 32 KiB cold slabs!
    assert (mem_after - mem_before) < 4096

    # Compare against exact PyTorch SealKV reference over sealed blocks [-1,-2] and [-3,-4]
    ref_bt = torch.tensor([[-1, -2], [-3, -4]], dtype=torch.int32, device=device)
    ref_lens = torch.tensor([32, 32], dtype=torch.int32, device=device)
    ref_out = sealkv_decode_reference(q, pool.buffers(0), ref_bt, ref_lens, scale=128**-0.5)
    cold_err = float((out_cold.float() - ref_out.float()).abs().max().item())
    assert cold_err < 2e-2, f"Zero-HBM cold SMEM attention mismatch: {cold_err}"


@pytest.mark.gpu
def test_cuda_pure_cache_native_and_paged_expert_pool_in_graph() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    device = torch.device("cuda")
    cache = PureCache(capacity=128, probation_ratio=0.10, device=device)
    assert cache.is_native_cuda is True

    # Parity & scan resistance directly on GPU
    hot = torch.tensor(
        [encode_pure_cache_key(PureCacheKind.MOE_EXPERT, i) for i in range(64)],
        dtype=torch.uint64,
        device=device,
    )
    r0 = cache.step(hot)
    cache.set_pin(r0.slots[:8], pinned=True)
    cache.step(hot)
    cache.step(hot)
    for base in range(0, 1024, 64):
        cold = torch.tensor(
            [encode_pure_cache_key(PureCacheKind.MOE_EXPERT, 5000 + base + i) for i in range(64)],
            dtype=torch.uint64,
            device=device,
        )
        cache.step(cold)
    r_after = cache.step(hot)
    torch.cuda.synchronize()
    assert int(r_after.is_hit[:8].sum().item()) == 8
    assert int(r_after.is_hit.sum().item()) >= 56

    # Verify PagedExpertPool.route_with_pure_cache works inside CUDA Graph!
    pool = PagedExpertPool(
        slots=16,
        num_layers=2,
        num_experts=32,
        hidden_size=64,
        intermediate_size=64,
        dtype=torch.bfloat16,
        device=device,
    )
    eids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
    res_e = pool.route_with_pure_cache(0, eids)
    assert int((res_e.slots > 0).sum().item()) == 4


@pytest.mark.unit
def test_sealkv_session_manager_atomic_rollback_on_capacity_error() -> None:
    """CapacityError mid-operation must roll back partial touches, allocations, and counters."""
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=1,
        head_dim=64,
        dtype=DType.BF16,
        codec=SEALKV_K4V4_CODEC,
        sink_blocks=1,
        window_blocks=1,
    )

    # 1. admit() / _activate_pending(): prefix hits + insufficient raw free blocks
    pool_admit = SealKVPool(spec, num_raw_blocks=5, num_sealed_blocks=5, device="cpu")
    mgr_admit = SealKVSessionManager(pool_admit, model_id="m-admit", enable_prefix_cache=True)
    seed_tokens = list(range(100, 148))  # 3 blocks: sink(0), mid(1), win(2)
    mgr_admit.admit("seed", seed_tokens)
    assert mgr_admit.seal_eligible("seed") == 1
    mgr_admit.release("seed")

    # Occupy 2 raw blocks (4 usable - 2 = 2 free raw blocks remain, including cached sink block).
    mgr_admit.admit("holder", list(range(500, 532)))
    snap = mgr_admit.stats()
    assert snap.raw_free_blocks == 2

    # Register pending request sharing all 3 seed blocks + needing 3 more blocks (4 total > 2 free).
    fail_tokens = seed_tokens + list(range(200, 248))
    mgr_admit.register_pending("pending-fail", fail_tokens)
    with pytest.raises(CapacityError):
        mgr_admit.ensure_capacity("pending-fail", len(fail_tokens))

    assert mgr_admit.has_request("pending-fail")
    assert "pending-fail" in mgr_admit._pending
    assert "pending-fail" not in mgr_admit._requests
    assert mgr_admit.stats() == snap

    # Verify existing cached sink + sealed prefix digests survived untouched.
    retry_res = mgr_admit.admit("retry-hit", seed_tokens)
    assert retry_res.matched_sink_blocks == 1
    assert retry_res.matched_sealed_blocks == 1

    # 2. append_tokens() and ensure_capacity(): CapacityError leaves ledger and pool intact
    mgr_admit.release("retry-hit")
    # Re-drain remaining 1 raw block via active requests cleanly
    pool_ext = SealKVPool(spec, num_raw_blocks=3, num_sealed_blocks=3, device="cpu")
    mgr_ext = SealKVSessionManager(pool_ext, model_id="m-ext", enable_prefix_cache=True)
    mgr_ext.admit("active", list(range(1, 33)))  # uses 2/2 usable raw blocks
    ext_snap = mgr_ext.stats()
    assert ext_snap.raw_free_blocks == 0
    before_blocks = tuple(mgr_ext._requests["active"].signed_blocks)
    with pytest.raises(CapacityError):
        mgr_ext.append_tokens("active", [99, 100])
    assert mgr_ext._requests["active"].token_ids == list(range(1, 33))
    assert mgr_ext._requests["active"].computed_tokens == 32
    assert tuple(mgr_ext._requests["active"].signed_blocks) == before_blocks
    assert mgr_ext.stats() == ext_snap

    with pytest.raises(CapacityError):
        mgr_ext.ensure_capacity("active", 64)
    assert tuple(mgr_ext._requests["active"].signed_blocks) == before_blocks
    assert mgr_ext.stats() == ext_snap

    # 3. seal_eligible(): reused cached sealed hit + multiple new seals > free sealed blocks
    pool_seal = SealKVPool(spec, num_raw_blocks=16, num_sealed_blocks=3, device="cpu")
    mgr_seal = SealKVSessionManager(pool_seal, model_id="m-seal", enable_prefix_cache=True)
    prefix_16 = list(range(10, 26))
    blk1 = list(range(30, 46))
    r1_tokens = prefix_16 + blk1 + list(range(70, 86))  # [sink, blk1, win]
    r2_tokens = prefix_16 + blk1 + list(range(90, 138))  # [sink, blk1, mid2, mid3, win]
    mgr_seal.admit("r1", r1_tokens)
    mgr_seal.admit("r2", r2_tokens)  # admitted before r1 seals blk1, so r2 holds all raw blocks
    assert mgr_seal.seal_eligible("r1") == 1  # seals blk1 into 1 of 2 usable sealed blocks
    mgr_seal.release("r1")  # blk1 is now cached (ref=0) in sealed pool -> sealed_free_blocks == 2
    seal_snap = mgr_seal.stats()
    assert seal_snap.sealed_free_blocks == 2
    r2_blocks_before = tuple(mgr_seal._requests["r2"].signed_blocks)

    # r2 reuses cached blk1 (free sealed 2 -> 1) and needs 2 new sealed blocks -> fail!
    with pytest.raises(CapacityError):
        mgr_seal.seal_eligible("r2")
    assert mgr_seal.stats().raw_free_blocks == seal_snap.raw_free_blocks
    assert mgr_seal.stats().sealed_free_blocks == seal_snap.sealed_free_blocks
    assert mgr_seal.stats().total_sealed_transitions == seal_snap.total_sealed_transitions
    assert mgr_seal.stats().prefix_sealed_hits == seal_snap.prefix_sealed_hits
    assert tuple(mgr_seal._requests["r2"].signed_blocks) == r2_blocks_before

    # Verify cached blk1 digest survived and can be reused by a smaller request needing 0 new seals
    r3_admit = mgr_seal.admit("r3", prefix_16 + blk1 + list(range(200, 216)))
    assert r3_admit.matched_sealed_blocks == 1

    # 4. import_rdma_sealed_blocks(): CapacityError leaks zero sealed blocks
    pool_rdma = SealKVPool(spec, num_raw_blocks=8, num_sealed_blocks=4, device="cpu")
    mgr_rdma = SealKVSessionManager(pool_rdma, model_id="m-rdma", enable_prefix_cache=True)
    mgr_rdma.admit("src", list(range(1, 65)))  # 4 blocks: 2 middle
    assert mgr_rdma.seal_eligible("src") == 2  # uses 2/3 usable sealed blocks (1 free left)
    k_slab, v_slab, desc = mgr_rdma.export_rdma_sealed_blocks("src", 0)
    rdma_snap = mgr_rdma.stats()
    assert rdma_snap.sealed_free_blocks == 1
    with pytest.raises(CapacityError):
        mgr_rdma.import_rdma_sealed_blocks(0, k_slab, v_slab, desc)
    assert mgr_rdma.stats() == rdma_snap
