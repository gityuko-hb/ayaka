"""Phase 2 tests: Cold SMEM Attention v2 (GQA-tiled, Reg-Prefetch, v1 & v2 codecs, in-place merge),
Sharded PureCache v2 (probe_bitmask, Ghost-Bypass UVA, CUDA Graph), and Decode out_m/out_l export.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.kvcache.sealkv import (  # noqa: E402
    SEALKV_BLOCK_SIZE,
    SEALKV_K2V2_CODEC,
    SEALKV_K4V2_CODEC,
    SEALKV_K4V4_CODEC,
    SEALKV_V2_K4V2_CODEC,
    SealKVPool,
    SealKVSpec,
    sealkv_cold_smem_attention_v2,
    sealkv_decode_reference,
)
from ayaka.memory.pinned_ring import ZeroBouncePinnedRing  # noqa: E402
from ayaka.memory.pure_cache import (  # noqa: E402
    PURE_CACHE_ADMIT_GHOST_BYPASS,
    PURE_CACHE_SLOT_UVA_BYPASS,
    PureCache,
    PureCacheKind,
    encode_pure_cache_key,
)
from ayaka.utils.dtypes import DType  # noqa: E402


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("codec", "head_dim", "num_heads", "num_kv_heads", "num_splits"),
    [
        (SEALKV_K4V2_CODEC, 256, 16, 2, 1),  # Qwen3.5 G_TILE=8
        (SEALKV_V2_K4V2_CODEC, 128, 8, 2, 1),  # Paired v2 G_TILE=4
        (SEALKV_K4V2_CODEC, 64, 9, 3, 1),  # SmolLM2 G_TILE=3
        (SEALKV_K4V4_CODEC, 128, 16, 4, 4),  # Split-KV num_splits=4 + in-place merge
        (SEALKV_K2V2_CODEC, 64, 6, 2, 1),  # Non-pow2 GQA group_size=3 -> G_TILE=1
    ],
)
def test_cold_smem_v2_uva_inplace_merge_gpu_parity(
    codec: str, head_dim: int, num_heads: int, num_kv_heads: int, num_splits: int
) -> None:
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("CUDA or native library unavailable")

    torch.manual_seed(202)
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=DType.FP32,
        codec=codec,
        sink_blocks=1,
        window_blocks=1,
    )
    pool = SealKVPool(spec, num_raw_blocks=12, num_sealed_blocks=12, device="cuda")
    pool._raw_k[0, 1:9].normal_(0.0, 0.4)
    pool._raw_v[0, 1:9].normal_(0.0, 0.4)

    # Seal blocks 2..7 (6 sealed blocks); blocks 1 and 8 stay raw (Sink + Window)
    seal_ids = torch.tensor([2, 3, 4, 5, 6, 7], dtype=torch.int32, device="cuda")
    pool.seal_blocks_all_layers(seal_ids, seal_ids)

    # Split sealed blocks: {2, 3} stay in HBM hot decode; {4, 5, 6, 7} go to UVA pinned ring!
    cold_ids = torch.tensor([4, 5, 6, 7], dtype=torch.int32, device="cuda")
    sp_gpu, desc = pool.pack_superpage_v2(0, cold_ids)
    ring = ZeroBouncePinnedRing(num_slots=8, slot_bytes=desc.superpage_bytes, register_cuda=True)
    try:
        # Copy packed SuperPageV2 blocks into slots 2, 3, 4, 5 of UVA pinned host ring
        sp_cpu = sp_gpu.cpu()
        ring_view = ring.buffer.view(8, desc.superpage_bytes)
        for i in range(4):
            ring_view[2 + i].copy_(sp_cpu[i])

        q = torch.randn((2, num_heads, head_dim), dtype=torch.float32, device="cuda")
        scale = 1.0 / math.sqrt(head_dim)

        # Full reference over all 8 blocks: [raw 1, -2, -3, -4, -5, -6, -7, raw 8]
        bt_full = torch.tensor(
            [
                [1, -2, -3, -4, -5, -6, -7, 8],
                [1, -2, -3, 0, 0, 0, 0, 8],  # Req 1 has 0 cold blocks (tests Fast-Exit!)
            ],
            dtype=torch.int32,
            device="cuda",
        )
        kv_len = torch.tensor(
            [8 * SEALKV_BLOCK_SIZE, 8 * SEALKV_BLOCK_SIZE], dtype=torch.int32, device="cuda"
        )
        ref_o = sealkv_decode_reference(q, pool.buffers(0), bt_full, kv_len, scale=scale)

        # Hot decode on HBM only: req 0 sees [1, -2, -3, 0, 0, 0, 0, 8]; req 1 sees same
        bt_hot = torch.tensor(
            [
                [1, -2, -3, 0, 0, 0, 0, 8],
                [1, -2, -3, 0, 0, 0, 0, 8],
            ],
            dtype=torch.int32,
            device="cuda",
        )
        out = torch.empty_like(q)
        hot_m = torch.empty((2, num_heads), dtype=torch.float32, device="cuda")
        hot_l = torch.empty((2, num_heads), dtype=torch.float32, device="cuda")
        pool.decode_attend(
            0,
            q,
            bt_hot,
            kv_len,
            out,
            scale=scale,
            num_splits=num_splits,
            out_m=hot_m,
            out_l=hot_l,
        )

        # In-place merge (hot_o == out!) from pinned UVA host ring!
        cold_slot_ids = torch.tensor(
            [
                [2, 3, 4, 5],
                [-1, -1, -1, -1],
            ],
            dtype=torch.int32,
            device="cuda",
        )
        cold_counts = torch.tensor([4, 0], dtype=torch.int32, device="cuda")
        merged_o, merged_m, merged_l = sealkv_cold_smem_attention_v2(
            q,
            ring_view,
            cold_slot_ids,
            cold_counts,
            pool._signs,
            num_kv_heads=num_kv_heads,
            k_bits=spec.k_bits,
            v_bits=spec.v_bits,
            scale=scale,
            codec=codec,
            hot_o=out,
            hot_m=hot_m,
            hot_l=hot_l,
            out=out,
        )
        torch.cuda.synchronize()
        assert merged_o is out
        assert torch.isfinite(merged_o).all()
        assert (merged_l > 0).all()
        assert torch.isfinite(merged_m).all()
        torch.testing.assert_close(merged_o, ref_o, atol=2e-3, rtol=2e-3)
    finally:
        ring.close()


@pytest.mark.unit
def test_pure_cache_v2_probe_and_ghost_bypass_cpu() -> None:
    cache = PureCache(capacity=16, device="cpu")
    hot_keys = torch.tensor(
        [encode_pure_cache_key(PureCacheKind.KV_PAGE, i) for i in range(1, 9)],
        dtype=torch.int64,
    )
    res_init = cache.step(hot_keys)
    assert (res_init.slots >= 0).all()

    # Probe must report 1 for resident, 0 for unseen, without mutating cache
    probe_keys = torch.tensor(
        [
            encode_pure_cache_key(PureCacheKind.KV_PAGE, 1),
            encode_pure_cache_key(PureCacheKind.KV_PAGE, 999),
        ],
        dtype=torch.int64,
    )
    mask = cache.probe_bitmask(probe_keys)
    assert mask.tolist() == [1, 0]

    # 1-hit scan under GHOST_BYPASS must return -2 (UVA bypass) and evict 0 HBM entries!
    scan_keys = torch.tensor(
        [encode_pure_cache_key(PureCacheKind.KV_PAGE, 500 + i) for i in range(32)],
        dtype=torch.int64,
    )
    res_scan1 = cache.step(scan_keys, admit_policy=PURE_CACHE_ADMIT_GHOST_BYPASS)
    assert (res_scan1.slots == PURE_CACHE_SLOT_UVA_BYPASS).all()
    assert int(res_scan1.num_evicted.item()) == 0
    # All hot keys must still be resident!
    assert cache.probe_bitmask(hot_keys).tolist() == [1] * 8

    # Second access to a scanned key is now a CMS Ghost Hit -> gets promoted into HBM!
    res_scan2 = cache.step(scan_keys[:2], admit_policy=PURE_CACHE_ADMIT_GHOST_BYPASS)
    assert (res_scan2.slots >= 0).all()


@pytest.mark.gpu
def test_pure_cache_v2_sharded_ghost_bypass_and_cuda_graph() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cache = PureCache(capacity=256, device="cuda")
    if not cache.is_native_cuda:
        pytest.skip("native PureCache unavailable")
    try:
        hot = torch.tensor(
            [encode_pure_cache_key(PureCacheKind.KV_PAGE, i) for i in range(1, 65)],
            dtype=torch.int64,
            device="cuda",
        )
        res = cache.step(hot)
        assert (res.slots >= 0).all()
        assert cache.probe_bitmask(hot).sum().item() == 64

        # 1-hit scan of 512 unseen keys with GHOST_BYPASS -> all return -2, 0 HBM evictions!
        scan = torch.tensor(
            [encode_pure_cache_key(PureCacheKind.KV_PAGE, 10000 + i) for i in range(512)],
            dtype=torch.int64,
            device="cuda",
        )
        r1 = cache.step(scan, admit_policy=PURE_CACHE_ADMIT_GHOST_BYPASS)
        torch.cuda.synchronize()
        assert (r1.slots == PURE_CACHE_SLOT_UVA_BYPASS).all()
        assert int(r1.num_evicted.item()) == 0
        assert cache.probe_bitmask(hot).sum().item() == 64

        # Second access -> CMS Ghost Hit -> promoted into sharded HBM slots in parallel!
        r2 = cache.step(scan[:64], admit_policy=PURE_CACHE_ADMIT_GHOST_BYPASS)
        torch.cuda.synchronize()
        assert (r2.slots >= 0).all()

        # Verify 100% CUDA Graph capture & replay safety over sharded PureCache v2
        g_keys = hot[:32].clone()
        g_slots = torch.empty((32,), dtype=torch.int32, device="cuda")
        g_hit = torch.empty((32,), dtype=torch.uint8, device="cuda")
        g_evk = torch.empty((32,), dtype=torch.int64, device="cuda")
        g_evs = torch.empty((32,), dtype=torch.int32, device="cuda")
        g_nev = torch.zeros((1,), dtype=torch.int32, device="cuda")
        g_mask = torch.empty((32,), dtype=torch.uint8, device="cuda")

        # Warmup
        cache.probe_bitmask(g_keys, out=g_mask)
        cache.step(
            g_keys,
            out_slots=g_slots,
            out_is_hit=g_hit,
            out_evicted_keys=g_evk,
            out_evicted_slots=g_evs,
            out_num_evicted=g_nev,
        )
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cache.probe_bitmask(g_keys, out=g_mask)
            cache.step(
                g_keys,
                admit_policy=PURE_CACHE_ADMIT_GHOST_BYPASS,
                out_slots=g_slots,
                out_is_hit=g_hit,
                out_evicted_keys=g_evk,
                out_evicted_slots=g_evs,
                out_num_evicted=g_nev,
            )
        for _ in range(100):
            graph.replay()
        torch.cuda.synchronize()
        assert g_mask.sum().item() == 32
        assert g_hit.sum().item() == 32

        # Verify periodic 4-bit CMS halving prevents permanent saturation after heavy scans
        for batch_i in range(40):
            wave = torch.tensor(
                [
                    encode_pure_cache_key(PureCacheKind.KV_PAGE, 200000 + batch_i * 1024 + j)
                    for j in range(1024)
                ],
                dtype=torch.int64,
                device="cuda",
            )
            cache.step(wave, admit_policy=PURE_CACHE_ADMIT_GHOST_BYPASS)
        fresh = torch.tensor(
            [encode_pure_cache_key(PureCacheKind.KV_PAGE, 999000 + j) for j in range(256)],
            dtype=torch.int64,
            device="cuda",
        )
        r_fresh = cache.step(fresh, admit_policy=PURE_CACHE_ADMIT_GHOST_BYPASS)
        torch.cuda.synchronize()
        # Most brand-new keys must still bypass to UVA (-2) thanks to periodic CMS decay!
        bypassed = int((r_fresh.slots == PURE_CACHE_SLOT_UVA_BYPASS).sum().item())
        assert bypassed >= 180
    finally:
        cache.close()
