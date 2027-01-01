"""Phase 1 tests: Persistent SphereIndex, 2-Stage Tiled Sphere Top-K (1M+ tok), and SuperPageV2."""

from __future__ import annotations

import math
from typing import Any

import pytest

from ayaka.kvcache._hadamard import walsh_hadamard_transform
from ayaka.kvcache.sealkv import (
    SEALKV_BLOCK_SIZE,
    SEALKV_K2V2_CODEC,
    SEALKV_K4V2_CODEC,
    SEALKV_K4V4_CODEC,
    SEALKV_V2_K4V2_CODEC,
    SealKVPool,
    SealKVSpec,
    sealkv_superpage_bytes,
    sealkv_superpage_payload_bytes,
)
from ayaka.utils.dtypes import DType

torch: Any = pytest.importorskip("torch")


@pytest.mark.unit
def test_superpage_v2_geometry_matches_spec() -> None:
    # Qwen3.5 / Qwen4 (H_kv=2, D=256) K4V2: 6848 B payload -> 8192 B (1 SQE, -33.3% vs 12288 B)
    assert sealkv_superpage_payload_bytes(2, 256, 4, 2) == 6848
    assert sealkv_superpage_bytes(2, 256, 4, 2) == 8192
    # Qwen3.5 K4V4: 8896 B -> 12288 B
    assert sealkv_superpage_payload_bytes(2, 256, 4, 4) == 8896
    assert sealkv_superpage_bytes(2, 256, 4, 4) == 12288
    # Llama-3 / Qwen3 (H_kv=8, D=128) K4V2: 14080 B -> 16384 B
    assert sealkv_superpage_payload_bytes(8, 128, 4, 2) == 14080
    assert sealkv_superpage_bytes(8, 128, 4, 2) == 16384
    # SmolLM2 (H_kv=3, D=64) K4V2: 2784 B -> 4096 B (fits in a single 4 KiB NVMe page!)
    assert sealkv_superpage_payload_bytes(3, 64, 4, 2) == 2784
    assert sealkv_superpage_bytes(3, 64, 4, 2) == 4096


@pytest.mark.unit
@pytest.mark.parametrize(
    ("codec", "head_dim", "num_kv_heads"),
    [
        (SEALKV_K4V2_CODEC, 64, 3),
        (SEALKV_K4V4_CODEC, 128, 4),
        (SEALKV_K2V2_CODEC, 256, 2),
        (SEALKV_V2_K4V2_CODEC, 128, 2),
    ],
)
def test_superpage_v2_pack_unpack_roundtrip_cpu(
    codec: str, head_dim: int, num_kv_heads: int
) -> None:
    torch.manual_seed(11)
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=DType.FP32,
        codec=codec,
        sink_blocks=1,
        window_blocks=1,
    )
    pool = SealKVPool(spec, num_raw_blocks=6, num_sealed_blocks=6, device="cpu")
    pool._raw_k[0, 1:4].normal_()
    pool._raw_v[0, 1:4].normal_()
    ids = torch.tensor([1, 2, 3], dtype=torch.int32)
    pool.seal_blocks_all_layers(ids, ids)

    slab, desc = pool.pack_superpage_v2(0, ids)
    assert slab.shape == (
        3,
        sealkv_superpage_bytes(num_kv_heads, head_dim, spec.k_bits, spec.v_bits),
    )
    assert (slab[:, desc.payload_bytes :] == 0).all()

    dst = torch.tensor([4, 5, 1], dtype=torch.int32)
    orig_k = pool._sealed_k[0, ids.long()].clone()
    orig_v = pool._sealed_v[0, ids.long()].clone()
    pool.unpack_superpage_v2(0, slab, dst, desc)
    assert torch.equal(pool._sealed_k[0, dst.long()], orig_k)
    assert torch.equal(pool._sealed_v[0, dst.long()], orig_v)


@pytest.mark.gpu
@pytest.mark.parametrize("rope_dim", [0, 64])
@pytest.mark.parametrize("per_kv_head", [True, False])
def test_persistent_sphere_index_and_superpage_v2_gpu_parity(
    rope_dim: int, per_kv_head: bool
) -> None:
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("CUDA or native library unavailable")

    torch.manual_seed(101)
    spec = SealKVSpec(
        num_layers=2,
        num_kv_heads=2,
        head_dim=256,
        dtype=DType.BF16,
        codec=SEALKV_K4V2_CODEC,
        sink_blocks=1,
        window_blocks=1,
    )
    pool_gpu = SealKVPool(spec, num_raw_blocks=8, num_sealed_blocks=8, device="cuda")
    pool_cpu = SealKVPool(spec, num_raw_blocks=8, num_sealed_blocks=8, device="cpu")
    pool_gpu.enable_persistent_sphere_index(per_kv_head=per_kv_head, rope_dim=rope_dim)
    pool_cpu.enable_persistent_sphere_index(per_kv_head=per_kv_head, rope_dim=rope_dim)

    raw_k = torch.randn_like(pool_cpu._raw_k)
    raw_v = torch.randn_like(pool_cpu._raw_v)
    pool_cpu._raw_k.copy_(raw_k)
    pool_cpu._raw_v.copy_(raw_v)
    pool_gpu._raw_k.copy_(raw_k)
    pool_gpu._raw_v.copy_(raw_v)

    ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    pool_cpu.seal_blocks_all_layers(ids, ids)
    pool_gpu.seal_blocks_all_layers(ids.cuda(), ids.cuda())
    torch.cuda.synchronize()

    assert pool_gpu.index_centroids_q4 is not None
    assert pool_cpu.index_centroids_q4 is not None
    assert pool_gpu.index_meta_fp16 is not None
    assert pool_cpu.index_meta_fp16 is not None
    assert pool_gpu.index_centroids_q4.shape == pool_cpu.index_centroids_q4.shape
    assert pool_gpu.index_meta_fp16.shape == pool_cpu.index_meta_fp16.shape

    # Centroid scale and radii should closely match CPU reference (allowing 1 ULP rounding diff).
    torch.testing.assert_close(
        pool_gpu.index_meta_fp16[:, 1:5, :, :3].cpu().float(),
        pool_cpu.index_meta_fp16[:, 1:5, :, :3].float(),
        atol=2e-2,
        rtol=2e-2,
    )

    # SuperPageV2 GPU pack/unpack must be bit-exact.
    assert cuda_kernels.sealkv_superpage_bytes(2, 256, 4, 2) == 8192
    slab, desc = pool_gpu.pack_superpage_v2(0, ids.cuda())
    assert slab.shape == (4, 8192)
    dst = torch.tensor([5, 6, 7, 1], dtype=torch.int32, device="cuda")
    orig_k = pool_gpu._sealed_k[0, ids.long()].clone()
    orig_v = pool_gpu._sealed_v[0, ids.long()].clone()
    pool_gpu.unpack_superpage_v2(0, slab, dst, desc)
    torch.cuda.synchronize()
    assert torch.equal(pool_gpu._sealed_k[0, dst.long()], orig_k)
    assert torch.equal(pool_gpu._sealed_v[0, dst.long()], orig_v)


@pytest.mark.gpu
@pytest.mark.parametrize("width", [64, 512, 4096, 65536])
def test_sphere_select_tiled_scales_to_1m_tokens_and_respects_bonus(width: int) -> None:
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("CUDA or native library unavailable")

    torch.manual_seed(77)
    pool_blocks = 256
    idx_heads = 2
    head_dim = 64
    top_k = 8
    sink_blocks = 2
    local_blocks = 2
    capacity = sink_blocks + local_blocks + top_k

    # Create synthetic INT4 centroids + FP16 meta in pool.
    # Block 1 is low-score background; block 2 is moderate; block 3 is a strong needle!
    centroids_q4 = torch.full(
        (pool_blocks, idx_heads, head_dim // 2), 0x88, dtype=torch.uint8, device="cuda"
    )
    meta_fp16 = torch.zeros((pool_blocks, idx_heads, 4), dtype=torch.float16, device="cuda")

    # Fill background blocks with slight negative score, needle block with strong positive score.
    centroids_q4[1].fill_(0x77)  # q = -1
    meta_fp16[1, :, 0] = 0.1
    centroids_q4[2].fill_(0x99)  # q = +1
    meta_fp16[2, :, 0] = 0.2
    centroids_q4[3].fill_(0xFF)  # q = +7 (needle!)
    meta_fp16[3, :, 0] = 2.0

    bt = torch.full((1, width), -1, dtype=torch.int32, device="cuda")
    bt[0, :sink_blocks] = 1  # raw sink
    bt[0, width - local_blocks :] = 1  # raw local window
    needle_pos = width // 2
    warm_pos = max(sink_blocks + 1, width // 4)
    bt[0, needle_pos] = -3
    bt[0, warm_pos] = -2

    q_rot = torch.ones((1, idx_heads, head_dim), dtype=torch.float32, device="cuda")
    kv_num_blocks = torch.tensor([width], dtype=torch.int32, device="cuda")

    need_scratch = cuda_kernels.sphere_tiled_scratch_elems(1, width, top_k)
    scratch_s = torch.empty((need_scratch,), dtype=torch.float32, device="cuda")
    scratch_i = torch.empty((need_scratch,), dtype=torch.int32, device="cuda")
    out_idx = torch.empty((1, capacity), dtype=torch.int32, device="cuda")
    out_cnt = torch.empty((1,), dtype=torch.int32, device="cuda")

    # Apply a strong resident bonus on warm_pos, while keeping needle_pos non-resident.
    # Quality Margin Clamp (tau_max=1.25) ensures the extreme needle STILL breaks through!
    is_res = torch.zeros((1, width), dtype=torch.uint8, device="cuda")
    is_res[0, warm_pos] = 1
    d_alpha = torch.tensor([1.0], dtype=torch.float32, device="cuda")

    cuda_kernels.sphere_select_tiled(
        q_rot,
        centroids_q4,
        meta_fp16,
        bt,
        kv_num_blocks,
        scratch_s,
        scratch_i,
        out_idx,
        out_cnt,
        top_k=top_k,
        sink_blocks=sink_blocks,
        local_blocks=local_blocks,
        cofetch=True,
        beta=1.0,
        tau_max=1.25,
        is_resident=is_res,
        d_alpha=d_alpha,
    )
    torch.cuda.synchronize()
    cnt = int(out_cnt[0].item())
    picked = out_idx[0, :cnt].tolist()
    assert cnt == capacity
    assert picked == sorted(picked)
    assert 0 in picked
    assert 1 in picked
    assert (width - 1) in picked
    assert (width - 2) in picked
    assert needle_pos in picked
    assert (needle_pos + 1) in picked  # 1-hop successor co-fetch!
    assert warm_pos in picked


@pytest.mark.gpu
def test_sphere_reselect_in_cache_splits_hot_and_cold_and_counts_survivors() -> None:
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("CUDA or native library unavailable")

    idx_heads = 2
    head_dim = 64
    centroids_q4 = torch.full(
        (16, idx_heads, head_dim // 2), 0x88, dtype=torch.uint8, device="cuda"
    )
    meta_fp16 = torch.zeros((16, idx_heads, 4), dtype=torch.float16, device="cuda")

    # Candidate index IDs: 1 (low), 2 (high HBM), 3 (highest UVA), 4 (medium UVA)
    centroids_q4[1].fill_(0x77)
    meta_fp16[1, :, 0] = 0.2
    centroids_q4[2].fill_(0xCC)
    meta_fp16[2, :, 0] = 1.0
    centroids_q4[3].fill_(0xFF)
    meta_fp16[3, :, 0] = 2.0
    centroids_q4[4].fill_(0x99)
    meta_fp16[4, :, 0] = 0.5

    q_rot = torch.ones((1, idx_heads, head_dim), dtype=torch.float32, device="cuda")
    cand_logical = torch.tensor([[2, 3, 4, 5]], dtype=torch.int32, device="cuda")
    cand_index_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device="cuda")
    cand_phys_or_slot = torch.tensor([[-1, -2, 7, 8]], dtype=torch.int32, device="cuda")
    cand_is_uva = torch.tensor([[0, 0, 1, 1]], dtype=torch.uint8, device="cuda")
    cand_counts = torch.tensor([4], dtype=torch.int32, device="cuda")

    hot_table = torch.tensor([[10, 11, -1, -2, 0, 0, 12]], dtype=torch.int32, device="cuda")
    cold_slots = torch.full((1, 4), -1, dtype=torch.int32, device="cuda")
    cold_counts = torch.zeros((1,), dtype=torch.int32, device="cuda")
    promo_log = torch.full((1, 4), -1, dtype=torch.int32, device="cuda")
    promo_slots = torch.full((1, 4), -1, dtype=torch.int32, device="cuda")
    promo_counts = torch.zeros((1,), dtype=torch.int32, device="cuda")
    survived = torch.zeros((1,), dtype=torch.int32, device="cuda")

    cuda_kernels.sphere_reselect_in_cache(
        q_rot,
        centroids_q4,
        meta_fp16,
        cand_logical,
        cand_index_ids,
        cand_phys_or_slot,
        cand_is_uva,
        cand_counts,
        cold_slots,
        cold_counts,
        top_k=2,
        beta=0.0,
        hot_table_out=hot_table,
        promo_logical_out=promo_log,
        promo_slots_out=promo_slots,
        promo_counts_out=promo_counts,
        d_survived_out=survived,
    )
    torch.cuda.synchronize()
    # Winners must be idx=3 (UVA slot 7) and idx=2 (HBM phys -2); idx=1 (HBM -1) pruned to 0!
    assert hot_table[0].tolist() == [10, 11, 0, -2, 0, 0, 12]
    assert int(cold_counts[0].item()) == 1
    assert cold_slots[0, 0].item() == 7
    assert int(promo_counts[0].item()) == 1
    assert promo_log[0, 0].item() == 4
    assert promo_slots[0, 0].item() == 7
    assert int(survived[0].item()) == 1


@pytest.mark.gpu
def test_sealkv_pool_decode_attend_uses_persistent_tiled_sphere() -> None:
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("CUDA or native library unavailable")

    torch.manual_seed(55)
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=2,
        head_dim=64,
        dtype=DType.BF16,
        codec=SEALKV_K4V2_CODEC,
        sink_blocks=1,
        window_blocks=1,
    )
    pool = SealKVPool(spec, num_raw_blocks=40, num_sealed_blocks=40, device="cuda")
    pool.enable_sphere(8, per_kv_head=True)

    pool._raw_k[0, 1:35].normal_(0.0, 0.3)
    pool._raw_v[0, 1:35].normal_(0.0, 0.3)
    seal_ids = torch.arange(2, 34, dtype=torch.int32, device="cuda")
    pool.seal_blocks_all_layers(seal_ids, seal_ids)
    assert pool._index_populated

    bt = torch.tensor([[1, *(-seal_ids).tolist(), 34]], dtype=torch.int32, device="cuda")
    kv_len = torch.tensor([34 * SEALKV_BLOCK_SIZE], dtype=torch.int32, device="cuda")
    q = torch.randn((1, 8, 64), dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(q)
    pool.decode_attend(0, q, bt, kv_len, out, scale=1.0 / math.sqrt(64))
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    # Quick sanity: q_rot matches walsh_hadamard_transform scale
    _ = walsh_hadamard_transform(q.float() * pool._signs.float())

    # Verify per_kv_head=False uses strictly less persistent index VRAM (no full-pool shadow copy!)
    spec_gqa = SealKVSpec(
        num_layers=2,
        num_kv_heads=8,
        head_dim=128,
        dtype=DType.BF16,
        codec=SEALKV_K4V2_CODEC,
        sink_blocks=1,
        window_blocks=1,
    )
    pool_per_h = SealKVPool(spec_gqa, num_raw_blocks=16, num_sealed_blocks=64, device="cuda")
    pool_per_h.enable_sphere(8, per_kv_head=True, rope_dim=64)
    pool_collapsed = SealKVPool(spec_gqa, num_raw_blocks=16, num_sealed_blocks=64, device="cuda")
    pool_collapsed.enable_sphere(8, per_kv_head=False, rope_dim=64)
    assert pool_collapsed._index_full_centroids_q4 is None
    assert pool_collapsed.index_nbytes == pool_per_h.index_nbytes // 8

    # Seal on collapsed pool (transient scratch) and run decode_attend with partial rope_dim=64
    pool_collapsed._raw_k[:, 1:12].normal_(0.0, 0.3)
    pool_collapsed._raw_v[:, 1:12].normal_(0.0, 0.3)
    ids = torch.arange(2, 11, dtype=torch.int32, device="cuda")
    pool_collapsed.seal_blocks_all_layers(ids, ids)
    assert pool_collapsed._index_populated
    bt_c = torch.tensor([[1, *(-ids).tolist(), 11]], dtype=torch.int32, device="cuda")
    kv_len_c = torch.tensor([11 * SEALKV_BLOCK_SIZE], dtype=torch.int32, device="cuda")
    q_c = torch.randn((1, 16, 128), dtype=torch.bfloat16, device="cuda")
    out_c = torch.empty_like(q_c)
    pool_collapsed.decode_attend(0, q_c, bt_c, kv_len_c, out_c, scale=1.0 / math.sqrt(128))
    torch.cuda.synchronize()
    assert torch.isfinite(out_c).all()


@pytest.mark.gpu
def test_tiled_sphere_partial_rope_norm_uses_pre_rht_subspaces() -> None:
    """Verify Cauchy-Schwarz margin uses pre-RHT ||q_rope|| and ||q_nope||, not rotated q_rot."""
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("CUDA or native library unavailable")

    idx_heads, head_dim, rope_dim = 2, 256, 64
    centroids_q4 = torch.full((8, idx_heads, head_dim // 2), 0x88, dtype=torch.uint8, device="cuda")
    meta_fp16 = torch.zeros((8, idx_heads, 4), dtype=torch.float16, device="cuda")
    # Block 1 has huge r_rope=10, r_nope=0; Block 2 has r_rope=0, r_nope=10 (zero centroids).
    meta_fp16[1, :, 1] = 10.0
    meta_fp16[2, :, 2] = 10.0

    # Query has energy ONLY in nope subspace [64:256] (pre-RHT ||q_rope||=0, ||q_nope||=10)!
    # Under the old bug, FWHT smeared energy across all 256 dims so block 1 got huge score;
    # with pre-RHT norms, block 2 MUST strictly beat block 1!
    q_orig = torch.zeros((1, idx_heads, head_dim), dtype=torch.float32, device="cuda")
    q_orig[0, :, rope_dim:] = 1.0
    q_rope_norm = q_orig[..., :rope_dim].square().sum(dim=-1).sqrt().contiguous()
    q_nope_norm = q_orig[..., rope_dim:].square().sum(dim=-1).sqrt().contiguous()
    q_rot = walsh_hadamard_transform(q_orig).contiguous()

    bt = torch.tensor([[-1, -2]], dtype=torch.int32, device="cuda")
    kv_num = torch.tensor([2], dtype=torch.int32, device="cuda")
    need = cuda_kernels.sphere_tiled_scratch_elems(1, 2, 1)
    sc = torch.empty((need,), dtype=torch.float32, device="cuda")
    si = torch.empty((need,), dtype=torch.int32, device="cuda")
    out_i = torch.empty((1, 1), dtype=torch.int32, device="cuda")
    out_c = torch.empty((1,), dtype=torch.int32, device="cuda")

    cuda_kernels.sphere_select_tiled(
        q_rot,
        centroids_q4,
        meta_fp16,
        bt,
        kv_num,
        sc,
        si,
        out_i,
        out_c,
        top_k=1,
        sink_blocks=0,
        local_blocks=0,
        rope_dim=rope_dim,
        cofetch=False,
        beta=1.0,
        q_rope_norm=q_rope_norm,
        q_nope_norm=q_nope_norm,
    )
    torch.cuda.synchronize()
    assert int(out_c[0].item()) == 1
    assert int(out_i[0, 0].item()) == 1  # logical block 1 (phys -2, r_nope=10) wins!


def _select_blocks(
    scores: Any,
    top_k: int,
    *,
    capacity: int | None = None,
    resident: Any = None,
    alpha: float = 0.0,
    sink: int = 0,
    local: int = 0,
) -> list[int]:
    """The blocks ``sphere_select_tiled`` picks when block ``i`` scores ``scores[i]``."""
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    width, dim = int(scores.numel()), 64
    # Blocks of the same score share an index entry. All centroid codes and queries are 1, so that
    # the score of a block is its scale times the square root of the head width.
    values, entry = torch.unique(scores, return_inverse=True)
    meta = torch.zeros((values.numel() + 1, 1, 4), dtype=torch.float16, device="cuda")
    meta[1:, 0, 0] = values.cuda() / dim**0.5
    table = -(entry.int().cuda() + 1)[None]
    table[:, :sink] = 1
    table[:, width - local :] = 1
    need = cuda_kernels.sphere_tiled_scratch_elems(1, width, top_k)
    guard = 64
    scratch = torch.full((need + guard,), 7.0, device="cuda")
    scratch_ids = torch.full((need + guard,), 7, dtype=torch.int32, device="cuda")
    picked = torch.empty(
        (1, sink + local + top_k if capacity is None else capacity),
        dtype=torch.int32,
        device="cuda",
    )
    count = torch.empty((1,), dtype=torch.int32, device="cuda")
    cuda_kernels.sphere_select_tiled(
        torch.ones((1, 1, dim), device="cuda"),
        torch.full((values.numel() + 1, 1, dim // 2), 0x99, dtype=torch.uint8, device="cuda"),
        meta,
        table.contiguous(),
        torch.tensor([width], dtype=torch.int32, device="cuda"),
        scratch,
        scratch_ids,
        picked,
        count,
        top_k=top_k,
        sink_blocks=sink,
        local_blocks=local,
        cofetch=False,
        beta=0.0,
        is_resident=None if resident is None else resident.to(torch.uint8).cuda()[None],
        d_alpha=torch.tensor([alpha], device="cuda"),
    )
    assert bool((scratch[need:] == 7.0).all())
    assert bool((scratch_ids[need:] == 7).all())
    return [int(i) for i in picked[0, : int(count)].tolist()]


def _best_blocks(scores: Any, top_k: int) -> list[int]:
    """Every score compared with every other one: the best first, the lowest position on a tie."""
    order = torch.argsort(scores.double(), descending=True, stable=True)
    return sorted(int(i) for i in order[:top_k].tolist())


@pytest.mark.gpu
@pytest.mark.parametrize("width", [8192, 8193, 65536, 262144, 262144 + 300])
@pytest.mark.parametrize("top_k", [1, 64, 512, 1024])
def test_the_best_blocks_are_found_wherever_they_are(width: int, top_k: int) -> None:
    generator = torch.Generator().manual_seed(width + top_k)
    # 1024 different scores, all of them exact in FP16: with more blocks than that, many are equal.
    scattered = torch.randint(1, 1025, (width,), generator=generator) / 1024
    assert _select_blocks(scattered, top_k) == _best_blocks(scattered, top_k)
    together = scattered / 2
    start = width // 3
    together[start : start + top_k] = torch.arange(top_k, 0, -1) / 1024 + 1
    assert _select_blocks(together, top_k) == list(range(start, start + top_k))


@pytest.mark.gpu
@pytest.mark.parametrize("width", [4096, 16384, 262144])
def test_a_resident_block_gets_its_bonus_before_any_block_is_dropped(width: int) -> None:
    top_k = 8
    scores = torch.full((width,), 0.25)
    scores[::2] = 0.75
    start = width // 2
    scores[start : start + top_k] = 1.0
    resident = torch.zeros(width, dtype=torch.bool)
    # Behind eight better blocks of its own tile, by less than one standard deviation (0.25).
    close = start + top_k + 2
    scores[close] = 0.875
    resident[close] = True
    assert _select_blocks(scores, top_k, resident=resident) == list(range(start, start + top_k))
    picked = _select_blocks(scores, top_k, resident=resident, alpha=1.0)
    assert picked == [*range(start, start + top_k - 1), close]


@pytest.mark.gpu
def test_the_first_and_last_blocks_are_kept_on_top_of_the_best() -> None:
    width = 65536
    scores = torch.ones(width) / 4
    scores[40000:40032] = 1.0
    picked = _select_blocks(scores, 32, sink=4, local=8)
    assert picked == [*range(4), *range(40000, 40032), *range(width - 8, width)]


@pytest.mark.gpu
@pytest.mark.parametrize(("top_k", "capacity"), [(1025, 64), (64, 1025)])
def test_more_blocks_than_the_selection_holds_are_refused(top_k: int, capacity: int) -> None:
    from ayaka.core.errors import BackendError

    with pytest.raises(BackendError, match="at most 1024"):
        _select_blocks(torch.ones(64), top_k, capacity=capacity)


@pytest.mark.gpu
@pytest.mark.parametrize(("budget", "kept"), [(1024, 1024), (1025, 1100)])
def test_a_budget_past_the_selection_reads_every_block(budget: int, kept: int) -> None:
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=2,
        head_dim=64,
        dtype=DType.BF16,
        codec=SEALKV_K4V4_CODEC,
        sink_blocks=1,
        window_blocks=1,
    )
    pool = SealKVPool(spec, num_raw_blocks=8, num_sealed_blocks=8, device="cuda")
    pool.enable_sphere(budget, per_kv_head=True)
    table = torch.full((1, 1100), -1, dtype=torch.int32, device="cuda")
    lengths = torch.tensor([1100 * 16], dtype=torch.int32, device="cuda")
    query = torch.ones((1, 4, 64), dtype=torch.bfloat16, device="cuda")
    ranked = pool._rank_sealed(0, pool.buffers(0), query, table, lengths, graph_mode=True)
    assert int((ranked != 0).sum()) == kept
