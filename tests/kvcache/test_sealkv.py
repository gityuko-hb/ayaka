"""Unit tests for VRAM-resident SealKV geometry, BMS determinism, prefix caching, and RDMA plans."""

from __future__ import annotations

import pytest

from ayaka.core.types import KVLayoutKind
from ayaka.kvcache.blocks import BlockPool
from ayaka.kvcache.prefix.hash_cache import HashPrefixCache
from ayaka.kvcache.prefix.hashing import (
    ChainRoot,
    chain_digests,
    root_digest,
    sealkv_block_aux,
)
from ayaka.kvcache.sealkv import (
    SEALKV_BLOCK_SIZE,
    SEALKV_K2V2_CODEC,
    SEALKV_K4V2_CODEC,
    SEALKV_K4V4_CODEC,
    SEALKV_RDMA_PAGE_ALIGN,
    SealKVPool,
    SealKVSpec,
    sealkv_block_stride_bytes,
    sealkv_decode_reference,
    sealkv_ragged_reference,
    sealkv_rdma_aligned_stride,
    sealkv_record_bytes,
    sealkv_seal_reference,
    sealkv_unseal_reference,
)
from ayaka.kvcache.sealkv_manager import SealKVSessionManager
from ayaka.kvcache.storage.spec import KVSpec
from ayaka.utils.dtypes import DType


@pytest.mark.unit
@pytest.mark.parametrize("head_dim", [64, 128, 192, 256])
@pytest.mark.parametrize("bits", [2, 4])
def test_sealkv_record_alignment_and_compression(head_dim: int, bits: int) -> None:
    rec = sealkv_record_bytes(head_dim, bits)
    assert rec % 16 == 0
    raw_head_block = SEALKV_BLOCK_SIZE * head_dim * 2  # BF16
    assert rec < raw_head_block


@pytest.mark.unit
def test_sealkv_spec_compression_ratios_and_effective_bits() -> None:
    k4v4 = SealKVSpec(
        num_layers=32, num_kv_heads=8, head_dim=128, dtype=DType.BF16, codec=SEALKV_K4V4_CODEC
    )
    k4v2 = SealKVSpec(
        num_layers=32, num_kv_heads=8, head_dim=128, dtype=DType.BF16, codec=SEALKV_K4V2_CODEC
    )
    k2v2 = SealKVSpec(
        num_layers=32, num_kv_heads=8, head_dim=128, dtype=DType.BF16, codec=SEALKV_K2V2_CODEC
    )
    assert 3.55 < k4v4.compression_ratio_sealed() < 3.65
    assert 4.60 < k4v2.compression_ratio_sealed() < 4.70
    assert 6.50 < k2v2.compression_ratio_sealed() < 6.65
    # Whole-cache bits shrink toward sealed payload bits at 64K
    assert k4v2.effective_bits_per_value(65536) < 3.60
    assert k2v2.effective_bits_per_value(65536) < 2.60
    assert k4v2.effective_bits_per_value(4096) > k4v2.effective_bits_per_value(65536)


@pytest.mark.unit
def test_prefix_cache_distinguishes_sink_and_sealed_tiers() -> None:
    # 1. Existing non-SealKV ChainRoot digests must remain invariant.
    plain_a = ChainRoot("qwen3-8b", "bf16", "raw", 16)
    plain_b = ChainRoot("qwen3-8b", "bf16", "raw", 16, sink_blocks=0, sealkv_seed=0)
    assert root_digest(plain_a, None) == root_digest(plain_b, None)

    # 2. SealKV root changes with sink_blocks, codec, and seed.
    seal_k4v2_s8 = ChainRoot(
        "qwen3-8b", "bf16", SEALKV_K4V2_CODEC, 16, sink_blocks=8, sealkv_seed=0x5A17
    )
    seal_k4v2_s4 = ChainRoot(
        "qwen3-8b", "bf16", SEALKV_K4V2_CODEC, 16, sink_blocks=4, sealkv_seed=0x5A17
    )
    seal_k4v4_s8 = ChainRoot(
        "qwen3-8b", "bf16", SEALKV_K4V4_CODEC, 16, sink_blocks=8, sealkv_seed=0x5A17
    )
    assert root_digest(seal_k4v2_s8, None) != root_digest(seal_k4v2_s4, None)
    assert root_digest(seal_k4v2_s8, None) != root_digest(seal_k4v4_s8, None)

    # 3. Per-block aux tags separate sink vs. sealed blocks cleanly.
    aux = sealkv_block_aux(12, sink_blocks=8, sealed_codec=SEALKV_K4V2_CODEC)
    assert len(aux) == 12
    assert aux[0] == aux[7]
    assert aux[8] == aux[11]
    assert aux[7] != aux[8]

    # 4. Cross-request reuse in HashPrefixCache hits both Sink and Sealed BMS middle blocks.
    prefix = HashPrefixCache(seal_k4v2_s8)
    pool = BlockPool(num_blocks=64)
    tokens_a = list(range(100, 100 + 20 * 16 + 5))  # 20 full blocks (8 sink + 12 middle) + 5 tail
    tokens_b = tokens_a[: 16 * 16] + list(range(9000, 9000 + 4 * 16 + 3))

    root = prefix.root(None)
    digests_a = prefix.digests(root, tokens_a)
    assert len(digests_a) == 20
    # Verify HashPrefixCache automatically folded sealkv_block_aux
    plain_chain = chain_digests(root, tokens_a, 16)
    assert digests_a != plain_chain

    # Register request A's 20 full blocks
    allocated = [pool.allocate() for _ in range(20)]
    for blk_id, digest in zip(allocated, digests_a, strict=True):
        pool.register(blk_id, digest)
    for blk_id in allocated:
        pool.free(blk_id)

    # Request B shares 16 full blocks (all 8 raw Sink + 8 Sealed BMS middle blocks)
    match = prefix.match((pool,), tokens_b, None)
    assert match.num_blocks == 16
    assert match.num_tokens == 16 * 16
    assert match.blocks[0] == tuple(allocated[:16])


@pytest.mark.unit
def test_kvspec_sealkv_budget_for_qwen38_27b_head_dim_256() -> None:
    """Qwen3.8-27B (16 full layers, 4 KV heads, head_dim=256) fits 128K-262K under 2.5 GiB."""
    bf16_spec = KVSpec(
        num_layers=16,
        num_kv_heads=4,
        head_dim=256,
        block_size=16,
        dtype=DType.BF16,
        layout=KVLayoutKind.NHD,
        codec="raw",
    )
    k4v2_spec = KVSpec(
        num_layers=16,
        num_kv_heads=4,
        head_dim=256,
        block_size=16,
        dtype=DType.BF16,
        layout=KVLayoutKind.NHD,
        codec=SEALKV_K4V2_CODEC,
    )
    k2v2_spec = KVSpec(
        num_layers=16,
        num_kv_heads=4,
        head_dim=256,
        block_size=16,
        dtype=DType.BF16,
        layout=KVLayoutKind.NHD,
        codec=SEALKV_K2V2_CODEC,
    )
    assert k4v2_spec.is_sealkv
    assert not bf16_spec.is_sealkv
    # 128K tokens (8192 blocks) in K4V2 must stay well under 2.0 GiB (vs 8.0 GiB BF16 / 4.0 GiB FP8)
    bytes_128k_k4v2 = 8192 * k4v2_spec.bytes_per_block()
    bytes_262k_k2v2 = 16384 * k2v2_spec.bytes_per_block()
    assert bytes_128k_k4v2 < 2.0 * (1024**3)
    assert bytes_262k_k2v2 < 2.6 * (1024**3)
    assert bf16_spec.bytes_per_block() / k4v2_spec.bytes_per_block() > 4.5
    assert bf16_spec.bytes_per_block() / k2v2_spec.bytes_per_block() > 6.3


@pytest.mark.unit
def test_sealkv_cpu_reference_determinism_bms_quality_and_rdma_slab() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(123)

    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=2,
        head_dim=128,
        dtype=DType.FP32,
        layout=KVLayoutKind.NHD,
        codec=SEALKV_K4V2_CODEC,
        sink_blocks=1,
        window_blocks=1,
    )
    pool = SealKVPool(spec, num_raw_blocks=8, num_sealed_blocks=8, device="cpu")
    buf = pool.buffers(0)

    # Inject strong shared per-channel offsets (like real LLM K/V caches in SealKV §2.2)
    channel_offset_k = torch.randn((1, 1, 2, 128)) * 4.0
    channel_offset_v = torch.randn((1, 1, 2, 128)) * 2.5
    raw_k = channel_offset_k + torch.randn((4, 16, 2, 128)) * 0.5
    raw_v = channel_offset_v + torch.randn((4, 16, 2, 128)) * 0.5

    # Populate raw blocks 1..4
    buf.raw_k[1:5].copy_(raw_k)
    buf.raw_v[1:5].copy_(raw_v)

    # Seal middle blocks (raw 2, 3 -> sealed 1, 2)
    src_ids = torch.tensor([2, 3], dtype=torch.int32)
    dst_ids = torch.tensor([1, 2], dtype=torch.int32)
    pool.seal_blocks(0, src_ids, dst_ids)

    # Bitwise determinism: sealing block 2 alone produces identical bytes
    solo = sealkv_seal_reference(raw_k[1:2], buf.signs, bits=4)
    assert torch.equal(solo[0], buf.sealed_k[1])

    # High reconstruction fidelity despite huge channel offsets (thanks to BMS!)
    rec_k = sealkv_unseal_reference(
        buf.sealed_k[1:3], buf.signs, head_dim=128, bits=4, dtype=torch.float32
    )
    cos_k = torch.nn.functional.cosine_similarity(
        raw_k[1:3].flatten(), rec_k.flatten(), dim=0
    ).item()
    assert cos_k > 0.998, f"expected high K cosine with BMS, got {cos_k}"

    # RDMA 4 KiB-aligned slab round-trip into sealed slots 5, 6
    k_slab, v_slab, desc = pool.pack_rdma_slab(0, dst_ids, align_bytes=SEALKV_RDMA_PAGE_ALIGN)
    assert desc.k_aligned_stride_bytes % SEALKV_RDMA_PAGE_ALIGN == 0
    assert desc.v_aligned_stride_bytes % SEALKV_RDMA_PAGE_ALIGN == 0
    assert desc.k_block_stride_bytes == sealkv_block_stride_bytes(2, 128, 4)
    assert desc.k_aligned_stride_bytes == sealkv_rdma_aligned_stride(
        desc.k_block_stride_bytes, SEALKV_RDMA_PAGE_ALIGN
    )
    dst_remote = torch.tensor([5, 6], dtype=torch.int32)
    pool.unpack_rdma_slab(0, k_slab, v_slab, dst_remote, desc)
    assert torch.equal(buf.sealed_k[5:7], buf.sealed_k[1:3])
    assert torch.equal(buf.sealed_v[5:7], buf.sealed_v[1:3])

    # Mixed raw (Sink=1, Window=4) + sealed (Middle=-5, -6) decode attention vs exact raw attention
    q = torch.randn((1, 4, 128), dtype=torch.float32)
    bt_mixed = torch.tensor([[1, -5, -6, 4]], dtype=torch.int32)
    bt_raw = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
    kv_len = torch.tensor([60], dtype=torch.int32)  # partial last block (12 tokens)
    out_mixed = torch.empty_like(q)
    pool.decode_attend(0, q, bt_mixed, kv_len, out_mixed, scale=128**-0.5)
    out_raw = sealkv_decode_reference(q, buf, bt_raw, kv_len, scale=128**-0.5)
    cos_attn = torch.nn.functional.cosine_similarity(
        out_raw.flatten(), out_mixed.flatten(), dim=0
    ).item()
    assert cos_attn > 0.995, f"expected near-lossless attention output, got cosine={cos_attn}"


@pytest.mark.unit
def test_sealkv_session_manager_lifecycle_prefix_reuse_and_rdma_handoff() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(77)

    spec = SealKVSpec(
        num_layers=2,
        num_kv_heads=2,
        head_dim=64,
        dtype=DType.FP32,
        codec=SEALKV_K4V2_CODEC,
        sink_blocks=2,
        window_blocks=2,
    )
    pool = SealKVPool(spec, num_raw_blocks=24, num_sealed_blocks=24, device="cpu")
    mgr = SealKVSessionManager(pool, model_id="qwen3-8b")

    # Request A: 8 full blocks (128 tokens) -> 2 sink + 4 middle + 2 window
    tokens_a = list(range(1, 129))
    admit_a = mgr.admit("req-a", tokens_a)
    assert admit_a.matched_tokens == 0
    assert admit_a.allocated_raw_blocks == 8
    assert mgr.stats().raw_used_blocks == 8
    assert mgr.stats().sealed_used_blocks == 0

    # Fill raw KV buffers for all layers
    for lid in range(spec.num_layers):
        buf = pool.buffers(lid)
        for pid in admit_a.signed_block_table:
            buf.raw_k[pid].normal_(mean=1.5, std=0.4)
            buf.raw_v[pid].normal_(mean=-0.8, std=0.4)

    # Seal middle blocks (indices 2..5): 4 raw blocks become 4 sealed blocks & raw VRAM is freed!
    sealed_count = mgr.seal_eligible("req-a")
    assert sealed_count == 4
    st = mgr.stats()
    assert st.raw_used_blocks == 4  # only 2 sink + 2 window remain in raw VRAM!
    assert st.sealed_used_blocks == 4
    assert st.total_sealed_transitions == 4

    # Request B shares first 6 blocks (2 raw Sink + 4 sealed Middle) + 2 new suffix blocks
    tokens_b = tokens_a[:96] + list(range(5000, 5032))
    admit_b = mgr.admit("req-b", tokens_b)
    assert admit_b.matched_sink_blocks == 2
    assert admit_b.matched_sealed_blocks == 4
    assert admit_b.matched_tokens == 96
    assert admit_b.allocated_raw_blocks == 2
    assert all(x > 0 for x in admit_b.signed_block_table[:2])
    assert all(x < 0 for x in admit_b.signed_block_table[2:6])
    assert all(x > 0 for x in admit_b.signed_block_table[6:8])

    # Run ragged prefill/verify attention over req-b's new suffix tokens attending directly to
    # prefix-cached raw Sink + sealed Middle blocks!
    bt, kv_len = mgr.signed_block_table_tensor(["req-b"])
    q_suffix = torch.randn((4, 4, 64), dtype=torch.float32)
    req_of_row = torch.zeros((4,), dtype=torch.int32)
    row_pos = torch.tensor([96, 97, 98, 99], dtype=torch.int32)
    out_r = torch.empty_like(q_suffix)
    pool.ragged_attend(0, q_suffix, bt, kv_len, req_of_row, row_pos, out_r, scale=64**-0.5)
    out_ref = sealkv_ragged_reference(
        q_suffix, pool.buffers(0), bt, kv_len, req_of_row, row_pos, scale=64**-0.5
    )
    assert torch.allclose(out_r, out_ref, atol=1e-5)

    # RDMA export/import of req-a's 4 sealed middle blocks into a fresh remote Decode pool
    k_slab, v_slab, desc = mgr.export_rdma_sealed_blocks("req-a", layer_id=0)
    assert len(desc.block_ids) == 4
    remote_pool = SealKVPool(spec, num_raw_blocks=16, num_sealed_blocks=16, device="cpu")
    remote_mgr = SealKVSessionManager(remote_pool, model_id="qwen3-8b")
    imported_ids = remote_mgr.import_rdma_sealed_blocks(0, k_slab, v_slab, desc)
    assert len(imported_ids) == 4
    for src_id, dst_id in zip(desc.block_ids, imported_ids, strict=True):
        assert torch.equal(
            pool.buffers(0).sealed_k[src_id], remote_pool.buffers(0).sealed_k[dst_id]
        )
        assert torch.equal(
            pool.buffers(0).sealed_v[src_id], remote_pool.buffers(0).sealed_v[dst_id]
        )

    mgr.release("req-a")
    mgr.release("req-b")
    assert mgr.stats().raw_used_blocks == 0
    assert mgr.stats().sealed_used_blocks == 0
