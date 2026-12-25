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
    SEALKV_V2_K4V2_CODEC,
    SealKVPool,
    SealKVSpec,
    _tensor_attention,
    sealkv_block_stride_bytes,
    sealkv_decode_reference,
    sealkv_ragged_reference,
    sealkv_rdma_aligned_stride,
    sealkv_record_bytes,
    sealkv_seal_reference,
    sealkv_unseal_reference,
)
from ayaka.kvcache.sealkv_manager import SealKVGraphBuffers, SealKVSessionManager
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
def test_moe_sink_does_not_splice_different_prefill_chunks() -> None:
    root = ChainRoot("moe", "fp16", SEALKV_K4V4_CODEC, 16, sink_blocks=2)
    grouped = HashPrefixCache(root, moe_chunk_tokens=32)
    parent = grouped.root("tenant")
    tokens = list(range(64))
    original = grouped.digests(parent, tokens)
    # Only the last token in the first chunk differs. Its first block must
    # also miss, otherwise the next snapshot can restore the wrong sink.
    other = tokens.copy()
    other[31] += 1
    assert grouped.digests(parent, other)[0] != original[0]
    other = tokens.copy()
    other[63] += 1
    changed = grouped.digests(parent, other)
    assert changed[:2] == original[:2]
    assert changed[2] != original[2]
    assert grouped.digests(parent, tokens[:32]) == original[:2]
    assert grouped.digests(parent, tokens[:16])[0] != original[0]
    with pytest.raises(ValueError, match="block-aligned"):
        HashPrefixCache(root, moe_chunk_tokens=17)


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
@pytest.mark.parametrize("codec", [SEALKV_K4V2_CODEC, SEALKV_V2_K4V2_CODEC])
def test_sealkv_session_manager_lifecycle_prefix_reuse_and_rdma_handoff(codec: str) -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(77)

    spec = SealKVSpec(
        num_layers=2,
        num_kv_heads=2,
        head_dim=64,
        dtype=DType.FP32,
        codec=codec,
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


@pytest.mark.unit
@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
@pytest.mark.parametrize("codec", [SEALKV_K4V4_CODEC, SEALKV_K4V2_CODEC, SEALKV_K2V2_CODEC])
@pytest.mark.parametrize("window", [None, 24])
@pytest.mark.parametrize("use_sinks", [False, True])
def test_sealkv_tensor_attention_parity_with_reference(
    layout: KVLayoutKind,
    codec: str,
    window: int | None,
    use_sinks: bool,
) -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(2026)

    num_kv_heads = 2
    num_heads = 6  # GQA (group_size = 3)
    head_dim = 64
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=DType.FP32,
        layout=layout,
        codec=codec,
        sink_blocks=1,
        window_blocks=1,
    )
    pool = SealKVPool(spec, num_raw_blocks=8, num_sealed_blocks=8, device="cpu")
    buf = pool.buffers(0)

    # Populate raw blocks 1..5 in the configured layout (block 0 stays zero padding).
    buf.raw_k[1:6].normal_(mean=0.4, std=0.6)
    buf.raw_v[1:6].normal_(mean=-0.3, std=0.5)

    # Seal raw blocks 2, 3, 5 into sealed blocks 1, 2, 3.
    pool.seal_blocks(
        0,
        torch.tensor([2, 3, 5], dtype=torch.int32),
        torch.tensor([1, 2, 3], dtype=torch.int32),
    )

    # Batch of 4 rows:
    # - row 0: mixed raw (1) + sealed (-1, -2) + partial raw (4), len=60
    # - row 1: raw (2) + sealed (-3) + partial raw (5) + trailing padding 0, len=37
    # - row 2: all-masked padding row (length=0, block_table all 0)
    # - row 3: non-zero length with all-zero block table (fully masked)
    q = torch.randn((4, num_heads, head_dim), dtype=torch.float32)
    block_table = torch.tensor(
        [
            [1, -1, -2, 4],
            [2, -3, 5, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=torch.int32,
    )
    kv_lengths = torch.tensor([60, 37, 0, 5], dtype=torch.int32)
    sinks = torch.randn((num_heads,), dtype=torch.float32) if use_sinks else None
    scale = head_dim**-0.5

    out_tensor = _tensor_attention(
        q, buf, block_table, kv_lengths, pool._tables, scale, window, sinks
    )
    out_ref = sealkv_decode_reference(
        q, buf, block_table, kv_lengths, scale=scale, window=window, sinks=sinks
    )
    assert torch.isfinite(out_tensor).all()
    assert torch.equal(out_tensor[2], torch.zeros_like(out_tensor[2]))
    assert torch.equal(out_tensor[3], torch.zeros_like(out_tensor[3]))
    assert torch.allclose(out_tensor, out_ref, atol=1e-5, rtol=1e-5)

    # Pool dispatch with graph_mode=True vs graph_mode=False matches too.
    out_graph_mode = torch.empty_like(q)
    out_eager_mode = torch.empty_like(q)
    pool.decode_attend(
        0,
        q,
        block_table,
        kv_lengths,
        out_graph_mode,
        scale=scale,
        window=window,
        sinks=sinks,
        graph_mode=True,
    )
    pool.decode_attend(
        0,
        q,
        block_table,
        kv_lengths,
        out_eager_mode,
        scale=scale,
        window=window,
        sinks=sinks,
        graph_mode=False,
    )
    assert torch.allclose(out_graph_mode, out_eager_mode, atol=1e-5, rtol=1e-5)

    # Raw-only path (has_sealed=False) also matches reference.
    bt_raw_only = torch.tensor([[1, 2, 4, 0], [0, 0, 0, 0]], dtype=torch.int32)
    lens_raw_only = torch.tensor([40, 0], dtype=torch.int32)
    out_raw_tensor = _tensor_attention(
        q[:2], buf, bt_raw_only, lens_raw_only, pool._tables, scale, window, sinks, has_sealed=False
    )
    out_raw_ref = sealkv_decode_reference(
        q[:2], buf, bt_raw_only, lens_raw_only, scale=scale, window=window, sinks=sinks
    )
    assert torch.isfinite(out_raw_tensor).all()
    assert torch.allclose(out_raw_tensor, out_raw_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
def test_sealkv_store_raw_graph_mode_and_masked_rows(layout: KVLayoutKind) -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(99)

    num_kv_heads = 2
    head_dim = 64
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=DType.BF16,
        layout=layout,
        codec=SEALKV_K4V2_CODEC,
        sink_blocks=1,
        window_blocks=1,
    )
    pool = SealKVPool(spec, num_raw_blocks=6, num_sealed_blocks=6, device="cpu")
    buf = pool.buffers(0)

    # Fill raw blocks 1..5 with sentinel values so any unintended overwrite is caught.
    buf.raw_k[1:].fill_(3.25)
    buf.raw_v[1:].fill_(-2.5)
    raw_k_before = buf.raw_k.clone()
    raw_v_before = buf.raw_v.clone()

    # Block table:
    # - req 0: [1 (raw), -2 (sealed), 4 (raw)]
    # - req 1: [0, 0, 0] (padding)
    block_table = torch.tensor([[1, -2, 4], [0, 0, 0]], dtype=torch.int32)
    req_of_row = torch.tensor([0, 0, 1, 0], dtype=torch.int32)
    # Row 0: valid raw block 1, tok_off=5
    # Row 1: sealed block -2 (blk_idx=1, tok_off=5) -> non-writable
    # Row 2: padding block 0 -> non-writable
    # Row 3: negative sentinel row_position=-1 -> non-writable
    row_positions = torch.tensor([5, 16 + 5, 0, -1], dtype=torch.int32)

    k = torch.randn((4, num_kv_heads, head_dim), dtype=torch.float32)
    v = torch.randn((4, num_kv_heads, head_dim), dtype=torch.float32)
    # Inject NaN/Inf into non-writable rows to ensure masking strips them before writing block 0.
    k[1].fill_(float("nan"))
    v[2].fill_(float("inf"))
    k[3].fill_(999.0)

    pool.store_raw(0, k, v, block_table, req_of_row, row_positions)

    # Block 0 (reserved padding block) must stay strictly all zeros with no NaNs.
    assert torch.equal(buf.raw_k[0], torch.zeros_like(buf.raw_k[0]))
    assert torch.equal(buf.raw_v[0], torch.zeros_like(buf.raw_v[0]))

    # Untouched blocks 2..5 (including block 2, matching sealed -2's magnitude) stay intact.
    assert torch.equal(buf.raw_k[2:], raw_k_before[2:])
    assert torch.equal(buf.raw_v[2:], raw_v_before[2:])

    # Verify written slot (block 1, tok_off 5) and intact sibling slots in block 1.
    expected_k0 = k[0].to(buf.raw_k.dtype)
    expected_v0 = v[0].to(buf.raw_v.dtype)
    if layout is KVLayoutKind.NHD:
        assert torch.equal(buf.raw_k[1, 5], expected_k0)
        assert torch.equal(buf.raw_v[1, 5], expected_v0)
        assert torch.equal(buf.raw_k[1, :5], raw_k_before[1, :5])
        assert torch.equal(buf.raw_k[1, 6:], raw_k_before[1, 6:])
    else:
        assert torch.equal(buf.raw_k[1, :, 5, :], expected_k0)
        assert torch.equal(buf.raw_v[1, :, 5, :], expected_v0)
        assert torch.equal(buf.raw_k[1, :, :5, :], raw_k_before[1, :, :5, :])
        assert torch.equal(buf.raw_k[1, :, 6:, :], raw_k_before[1, :, 6:, :])

    # Explicit slot_mapping (including -1 masked slots) and graph_mode step view.
    k_slot = torch.randn((2, num_kv_heads, head_dim), dtype=torch.bfloat16)
    v_slot = torch.randn((2, num_kv_heads, head_dim), dtype=torch.bfloat16)
    k_slot[1].fill_(float("nan"))
    v_slot[1].fill_(float("-inf"))
    slot_mapping = torch.tensor([3 * SEALKV_BLOCK_SIZE + 7, -1], dtype=torch.int64)
    pool.store_raw(
        0, k_slot, v_slot, block_table, req_of_row[:2], row_positions[:2], slot_mapping=slot_mapping
    )
    assert torch.equal(buf.raw_k[0], torch.zeros_like(buf.raw_k[0]))
    assert torch.equal(buf.raw_v[0], torch.zeros_like(buf.raw_v[0]))
    if layout is KVLayoutKind.NHD:
        assert torch.equal(buf.raw_k[3, 7], k_slot[0])
        assert torch.equal(buf.raw_v[3, 7], v_slot[0])
    else:
        assert torch.equal(buf.raw_k[3, :, 7, :], k_slot[0])
        assert torch.equal(buf.raw_v[3, :, 7, :], v_slot[0])

    # Graph-mode SealKVSessionManager integration: bucket=2 with 1 active req + 1 padding row.
    mgr = SealKVSessionManager(pool, model_id="store-raw-graph", enable_prefix_cache=False)
    mgr.admit("r0", list(range(1, 20)))  # 2 blocks: blk 0 (raw), blk 1 (raw), pos 19 -> tok_off 3
    gbufs = SealKVGraphBuffers.allocate(max_batch=2, max_blocks=4, device="cpu")
    adapter = mgr.make_graph_view({0: 0}, gbufs, bucket=2)
    assert adapter.graph_mode is True
    mgr.stage_graph_decode(["r0"], [20], [19], bucket=2, graph_bufs=gbufs)
    kg = torch.randn((2, num_kv_heads, head_dim), dtype=torch.bfloat16)
    vg = torch.randn((2, num_kv_heads, head_dim), dtype=torch.bfloat16)
    kg[1].fill_(float("nan"))
    vg[1].fill_(float("inf"))
    adapter.store_raw(0, kg, vg)
    assert torch.equal(buf.raw_k[0], torch.zeros_like(buf.raw_k[0]))
    assert torch.equal(buf.raw_v[0], torch.zeros_like(buf.raw_v[0]))
    tail_blk = int(gbufs.block_table[0, 1].item())
    assert tail_blk > 0
    if layout is KVLayoutKind.NHD:
        assert torch.equal(buf.raw_k[tail_blk, 3], kg[0])
        assert torch.equal(buf.raw_v[tail_blk, 3], vg[0])
    else:
        assert torch.equal(buf.raw_k[tail_blk, :, 3, :], kg[0])
        assert torch.equal(buf.raw_v[tail_blk, :, 3, :], vg[0])
    mgr.release("r0")
