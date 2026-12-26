"""GPU parity, RDMA slab, and CUDA-Graph tests for universal-SM SealKV native CUDA kernels."""

from __future__ import annotations

from typing import Any

import pytest

from ayaka.core.types import KVLayoutKind
from ayaka.kvcache.sealkv import (
    SEALKV_K2V2_CODEC,
    SEALKV_K4V2_CODEC,
    SEALKV_K4V4_CODEC,
    SEALKV_RDMA_PAGE_ALIGN,
    SEALKV_V2_K4V2_CODEC,
    SealKVPool,
    SealKVSpec,
    SealKVUnsealPlan,
    sealkv_decode_reference,
    sealkv_ragged_reference,
    sealkv_record_bytes,
    sealkv_seal_reference,
    sealkv_unseal_reference,
)
from ayaka.kvcache.sealkv_manager import SealKVSessionManager
from ayaka.utils.dtypes import DType


def _require_cuda_sealkv() -> tuple[Any, Any]:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.ops.backends.cuda import kernels

    if not kernels.is_available():
        pytest.skip("ayaka_cuda_kernels not built")
    return torch, kernels


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128, 192, 256])
@pytest.mark.parametrize("bits", [2, 4])
def test_cuda_sealkv_block_bytes_matches_python(head_dim: int, bits: int) -> None:
    _torch, kernels = _require_cuda_sealkv()
    assert kernels.sealkv_block_bytes(head_dim, bits) == sealkv_record_bytes(head_dim, bits)


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128, 192, 256])
@pytest.mark.parametrize("bits", [4, 2])
@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
def test_cuda_sealkv_seal_unseal_matches_torch_reference(
    head_dim: int, bits: int, layout: KVLayoutKind
) -> None:
    torch, _kernels = _require_cuda_sealkv()
    torch.manual_seed(17)

    codec = SEALKV_K4V4_CODEC if bits == 4 else SEALKV_K2V2_CODEC
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=4,
        head_dim=head_dim,
        dtype=DType.BF16,
        layout=layout,
        codec=codec,
    )
    pool = SealKVPool(spec, num_raw_blocks=6, num_sealed_blocks=6, device="cuda")
    buf = pool.buffers(0)

    # Strong shared channel offsets + per-token variance (realistic LLM KV)
    offset = torch.randn((1, 1, 4, head_dim), device="cuda", dtype=torch.bfloat16) * 3.5
    raw_nhd = offset + torch.randn((3, 16, 4, head_dim), device="cuda", dtype=torch.bfloat16) * 0.6
    if layout is KVLayoutKind.NHD:
        buf.raw_k[1:4].copy_(raw_nhd)
    else:
        buf.raw_k[1:4].copy_(raw_nhd.permute(0, 2, 1, 3).contiguous())

    src_ids = torch.tensor([1, 2, 3], dtype=torch.int32, device="cuda")
    dst_ids = torch.tensor([2, 4, 5], dtype=torch.int32, device="cuda")
    pool.seal_blocks(0, src_ids, dst_ids)

    # Unseal on GPU into raw blocks 4, 5 (checking first two)
    pool.unseal_blocks(0, dst_ids[:2], torch.tensor([4, 5], dtype=torch.int32, device="cuda"))
    cu_rec = buf.raw_k[4:6]
    if layout is KVLayoutKind.HND:
        cu_rec = cu_rec.permute(0, 2, 1, 3).contiguous()

    # Reference seal + unseal on GPU
    ref_sealed = sealkv_seal_reference(raw_nhd[:2], buf.signs, bits=bits)
    ref_rec = sealkv_unseal_reference(
        ref_sealed, buf.signs, head_dim=head_dim, bits=bits, dtype=torch.bfloat16
    )

    cos_ref = torch.nn.functional.cosine_similarity(
        ref_rec.float().flatten(), cu_rec.float().flatten(), dim=0
    ).item()
    cos_orig = torch.nn.functional.cosine_similarity(
        raw_nhd[:2].float().flatten(), cu_rec.float().flatten(), dim=0
    ).item()
    assert cos_ref > 0.9999, (
        f"CUDA vs ref mismatch: head_dim={head_dim}, bits={bits}, cos={cos_ref}"
    )
    min_orig = 0.996 if bits == 4 else 0.985
    assert cos_orig > min_orig, f"head_dim={head_dim}, bits={bits}, cos_orig={cos_orig}"


@pytest.mark.gpu
@pytest.mark.parametrize(
    "codec", [SEALKV_K4V4_CODEC, SEALKV_K4V2_CODEC, SEALKV_K2V2_CODEC, SEALKV_V2_K4V2_CODEC]
)
@pytest.mark.parametrize("head_dim", [64, 128, 192, 256])
@pytest.mark.parametrize("num_splits", [1, 4])
def test_cuda_sealkv_fused_decode_matches_reference(
    codec: str, head_dim: int, num_splits: int
) -> None:
    torch, _kernels = _require_cuda_sealkv()
    torch.manual_seed(99)

    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=4,
        head_dim=head_dim,
        dtype=DType.BF16,
        layout=KVLayoutKind.NHD,
        codec=codec,
        sink_blocks=2,
        window_blocks=2,
    )
    pool = SealKVPool(spec, num_raw_blocks=20, num_sealed_blocks=20, device="cuda")
    buf = pool.buffers(0)

    # Create 10 blocks of realistic KV with channel offsets
    offset_k = torch.randn((1, 1, 4, head_dim), device="cuda", dtype=torch.bfloat16) * 2.5
    offset_v = torch.randn((1, 1, 4, head_dim), device="cuda", dtype=torch.bfloat16) * 2.0
    k_data = (
        offset_k + torch.randn((10, 16, 4, head_dim), device="cuda", dtype=torch.bfloat16) * 0.5
    )
    v_data = (
        offset_v + torch.randn((10, 16, 4, head_dim), device="cuda", dtype=torch.bfloat16) * 0.5
    )
    buf.raw_k[1:11].copy_(k_data)
    buf.raw_v[1:11].copy_(v_data)

    # Seal middle blocks 3..8 into sealed physical blocks 1..6
    pool.seal_blocks(
        0,
        torch.tensor([3, 4, 5, 6, 7, 8], dtype=torch.int32, device="cuda"),
        torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32, device="cuda"),
    )

    # Batch of 3 requests: full mixed, shorter partial, and zero-length padding row
    batch, num_heads = 3, 16  # 4x GQA
    q = torch.randn((batch, num_heads, head_dim), device="cuda", dtype=torch.bfloat16)
    sinks = torch.randn((num_heads,), device="cuda", dtype=torch.float32) * 0.5
    block_table = torch.tensor(
        [
            [1, 2, -1, -2, -3, -4, -5, -6, 9, 10],  # 2 sink + 6 sealed + 2 window
            [1, 2, -1, -2, 9, 0, 0, 0, 0, 0],  # shorter mixed
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # empty padded row
        ],
        dtype=torch.int32,
        device="cuda",
    )
    kv_lengths = torch.tensor([155, 73, 0], dtype=torch.int32, device="cuda")

    out_cu = torch.empty_like(q)
    scale = head_dim**-0.5
    pool.decode_attend(
        0,
        q,
        block_table,
        kv_lengths,
        out_cu,
        scale=scale,
        sinks=sinks,
        num_splits=num_splits,
    )
    out_ref = sealkv_decode_reference(q, buf, block_table, kv_lengths, scale=scale, sinks=sinks)

    # Exact parity between fused CUDA kernel reading compressed codes and PyTorch reference
    torch.testing.assert_close(out_cu.float(), out_ref.float(), rtol=1e-2, atol=2.5e-2)
    cos_active = torch.nn.functional.cosine_similarity(
        out_cu[:2].float().flatten(), out_ref[:2].float().flatten(), dim=0
    ).item()
    assert cos_active > 0.9998, f"codec={codec}, D={head_dim}, cos={cos_active}"
    assert torch.all(out_cu[2] == 0)

    # Also verify sliding window support
    out_win_cu = torch.empty_like(q)
    pool.decode_attend(
        0, q, block_table, kv_lengths, out_win_cu, scale=scale, window=40, num_splits=num_splits
    )
    out_win_ref = sealkv_decode_reference(q, buf, block_table, kv_lengths, scale=scale, window=40)
    torch.testing.assert_close(out_win_cu.float(), out_win_ref.float(), rtol=1e-2, atol=2.5e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("codec", [SEALKV_K4V2_CODEC, SEALKV_V2_K4V2_CODEC])
def test_cuda_sealkv_rdma_slab_and_cuda_graph_replay(codec: str) -> None:
    torch, _kernels = _require_cuda_sealkv()
    torch.manual_seed(2026)

    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=8,
        head_dim=128,
        dtype=DType.BF16,
        codec=codec,
    )
    pool = SealKVPool(spec, num_raw_blocks=16, num_sealed_blocks=16, device="cuda")
    buf = pool.buffers(0)
    buf.raw_k[1:9].copy_(torch.randn((8, 16, 8, 128), device="cuda", dtype=torch.bfloat16))
    buf.raw_v[1:9].copy_(torch.randn((8, 16, 8, 128), device="cuda", dtype=torch.bfloat16))

    src = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32, device="cuda")
    dst = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32, device="cuda")
    pool.seal_blocks(0, src, dst)

    # 1. Zero-CPU 4 KiB-aligned GPU RDMA pack -> unpack round-trip
    k_slab, v_slab, desc = pool.pack_rdma_slab(0, dst, align_bytes=SEALKV_RDMA_PAGE_ALIGN)
    assert desc.k_device_ptr == k_slab.data_ptr()
    assert desc.v_device_ptr == v_slab.data_ptr()
    assert desc.k_aligned_stride_bytes % SEALKV_RDMA_PAGE_ALIGN == 0
    assert desc.v_aligned_stride_bytes % SEALKV_RDMA_PAGE_ALIGN == 0

    remote_dst = torch.tensor([9, 10, 11, 12, 13, 14], dtype=torch.int32, device="cuda")
    pool.unpack_rdma_slab(0, k_slab, v_slab, remote_dst, desc)
    assert torch.equal(buf.sealed_k[9:15], buf.sealed_k[1:7])
    assert torch.equal(buf.sealed_v[9:15], buf.sealed_v[1:7])

    # 2. Full CUDA Graph capture & replay of fused SealKV decode
    q = torch.randn((2, 32, 128), device="cuda", dtype=torch.bfloat16)
    bt = torch.tensor(
        [
            [7, -9, -10, -11, -12, -13, -14, 8],
            [7, -9, -10, 8, 0, 0, 0, 0],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    kv_len = torch.tensor([128, 60], dtype=torch.int32, device="cuda")
    out_eager = torch.empty_like(q)
    out_graph = torch.empty_like(q)
    po = torch.empty((2, 32, 4, 128), dtype=torch.float32, device="cuda")
    pm = torch.empty((2, 32, 4), dtype=torch.float32, device="cuda")
    pl = torch.empty((2, 32, 4), dtype=torch.float32, device="cuda")
    scale = 128**-0.5

    # Warmup
    pool.decode_attend(
        0,
        q,
        bt,
        kv_len,
        out_eager,
        scale=scale,
        num_splits=4,
        partial_o=po,
        partial_m=pm,
        partial_l=pl,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pool.decode_attend(
            0,
            q,
            bt,
            kv_len,
            out_graph,
            scale=scale,
            num_splits=4,
            partial_o=po,
            partial_m=pm,
            partial_l=pl,
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph, out_eager)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "codec", [SEALKV_K4V4_CODEC, SEALKV_K4V2_CODEC, SEALKV_K2V2_CODEC, SEALKV_V2_K4V2_CODEC]
)
@pytest.mark.parametrize("head_dim", [64, 128, 192, 256])
@pytest.mark.parametrize("gqa_ratio", [1, 2, 4])
def test_cuda_sealkv_ragged_attention_matches_reference(
    codec: str, head_dim: int, gqa_ratio: int
) -> None:
    torch, _kernels = _require_cuda_sealkv()
    torch.manual_seed(314)

    num_kv_heads = 2
    num_heads = num_kv_heads * gqa_ratio
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=DType.BF16,
        layout=KVLayoutKind.NHD,
        codec=codec,
        sink_blocks=1,
        window_blocks=1,
    )
    pool = SealKVPool(spec, num_raw_blocks=12, num_sealed_blocks=12, device="cuda")
    buf = pool.buffers(0)

    off_k = torch.randn((1, 1, num_kv_heads, head_dim), device="cuda", dtype=torch.bfloat16) * 2.0
    off_v = torch.randn((1, 1, num_kv_heads, head_dim), device="cuda", dtype=torch.bfloat16) * 1.5
    buf.raw_k[1:7].copy_(
        off_k
        + torch.randn((6, 16, num_kv_heads, head_dim), device="cuda", dtype=torch.bfloat16) * 0.5
    )
    buf.raw_v[1:7].copy_(
        off_v
        + torch.randn((6, 16, num_kv_heads, head_dim), device="cuda", dtype=torch.bfloat16) * 0.5
    )
    pool.seal_blocks(
        0,
        torch.tensor([2, 3, 4], dtype=torch.int32, device="cuda"),
        torch.tensor([1, 2, 3], dtype=torch.int32, device="cuda"),
    )

    # Mixed step: req 0 has 3 verify rows (pos 70..72), req 1 has 2 prefill rows (pos 45..46)
    bt = torch.tensor(
        [
            [1, -1, -2, -3, 5, 0],
            [1, -1, -2, 6, 0, 0],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    kv_lengths = torch.tensor([73, 50], dtype=torch.int32, device="cuda")
    req_of_row = torch.tensor([0, 0, 0, 1, 1], dtype=torch.int32, device="cuda")
    row_positions = torch.tensor([70, 71, 72, 45, 46], dtype=torch.int32, device="cuda")
    q = torch.randn((5, num_heads, head_dim), device="cuda", dtype=torch.bfloat16)
    sinks = torch.randn((num_heads,), device="cuda", dtype=torch.float32) * 0.4

    scale = head_dim**-0.5
    out_cu = torch.empty_like(q)
    pool.ragged_attend(
        0, q, bt, kv_lengths, req_of_row, row_positions, out_cu, scale=scale, sinks=sinks
    )
    out_ref = sealkv_ragged_reference(
        q, buf, bt, kv_lengths, req_of_row, row_positions, scale=scale, sinks=sinks
    )

    torch.testing.assert_close(out_cu.float(), out_ref.float(), rtol=1e-2, atol=2.5e-2)
    cos = torch.nn.functional.cosine_similarity(
        out_cu.float().flatten(), out_ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.9998, f"codec={codec}, D={head_dim}, G={gqa_ratio}, cos={cos}"


@pytest.mark.gpu
def test_cuda_sealkv_session_manager_end_to_end() -> None:
    torch, _kernels = _require_cuda_sealkv()
    torch.manual_seed(555)

    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=4,
        head_dim=128,
        dtype=DType.BF16,
        codec=SEALKV_K4V2_CODEC,
        sink_blocks=2,
        window_blocks=2,
    )
    pool = SealKVPool(spec, num_raw_blocks=24, num_sealed_blocks=24, device="cuda")
    mgr = SealKVSessionManager(pool, model_id="qwen3-8b")

    tokens_a = list(range(10, 10 + 160))  # 10 blocks: 2 sink + 6 middle + 2 window
    admit_a = mgr.admit("gpu-a", tokens_a)
    buf = pool.buffers(0)
    for pid in admit_a.signed_block_table:
        buf.raw_k[pid].normal_(mean=2.0, std=0.5)
        buf.raw_v[pid].normal_(mean=-1.2, std=0.5)

    assert mgr.seal_eligible("gpu-a") == 6
    assert mgr.stats().raw_used_blocks == 4
    assert mgr.stats().sealed_used_blocks == 6

    # Second request hits all 2 sink + 6 sealed blocks on GPU!
    tokens_b = tokens_a[:128] + list(range(9000, 9020))
    admit_b = mgr.admit("gpu-b", tokens_b)
    assert admit_b.matched_sink_blocks == 2
    assert admit_b.matched_sealed_blocks == 6

    bt, kv_len = mgr.signed_block_table_tensor(["gpu-a", "gpu-b"])
    q = torch.randn((2, 16, 128), device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(q)
    pool.decode_attend(0, q, bt, kv_len, out, scale=128**-0.5, num_splits=4)
    ref = sealkv_decode_reference(q, buf, bt, kv_len, scale=128**-0.5)
    assert (out.float() - ref.float()).abs().max().item() < 2.5e-2


@pytest.mark.gpu
@pytest.mark.parametrize("codec", [SEALKV_K4V4_CODEC, SEALKV_K2V2_CODEC, SEALKV_V2_K4V2_CODEC])
@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
@pytest.mark.parametrize("dtype", [DType.BF16, DType.FP16])
def test_cuda_sealkv_long_chunk_decodes_each_sealed_block_once(
    codec: str, layout: KVLayoutKind, dtype: DType, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch, kernels = _require_cuda_sealkv()
    torch.manual_seed(11)
    kv_heads, heads, dim = 2, 4, 64
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=kv_heads,
        head_dim=dim,
        dtype=dtype,
        layout=layout,
        codec=codec,
        sink_blocks=2,
        window_blocks=2,
    )
    pool = SealKVPool(spec, num_raw_blocks=90, num_sealed_blocks=24, device="cuda")
    buf = pool.buffers(0)
    for raw in (buf.raw_k, buf.raw_v):
        raw.copy_(torch.randn_like(raw) * 0.5 + 0.3)
    sources = torch.arange(1, 17, dtype=torch.int32, device="cuda")
    pool.seal_blocks(0, sources, sources)

    # Two requests: a 520-row chunk after 256 cached tokens, and a short fresh one.
    first = [1, 2, *(-i for i in range(3, 17)), *range(20, 53)]
    second = [60, 61]
    lengths, counts = (len(first) * 16 - 8, 20), (520, 20)
    width = len(first)
    table = [first, second + [0] * (width - 2)]
    i32 = {"dtype": torch.int32, "device": "cuda"}
    rows = sum(counts)
    q = torch.randn((rows, heads, dim), device="cuda", dtype=buf.raw_k.dtype)
    args = (
        torch.tensor(table, **i32),
        torch.tensor(lengths, **i32),
        torch.tensor([0] * counts[0] + [1] * counts[1], **i32),
        torch.tensor([*range(lengths[0] - counts[0], lengths[0]), *range(counts[1])], **i32),
    )
    decoded: list[int] = []
    unseal = kernels.sealkv_unseal_blocks

    def spy(*positional: Any, **named: Any) -> None:
        decoded.append(int(positional[2].numel()))
        unseal(*positional, **named)

    def fused(*_: Any, **__: Any) -> None:
        raise AssertionError("a long chunk must not decode the blocks for every row")

    monkeypatch.setattr(kernels, "sealkv_unseal_blocks", spy)
    monkeypatch.setattr(kernels, "sealkv_paged_ragged_attention", fused)
    out = torch.empty_like(q)
    pool.ragged_attend(
        0,
        q,
        *args,
        out,
        scale=dim**-0.5,
        host_rows=counts,
        host_lengths=lengths,
        unseal=SealKVUnsealPlan.of([first, second], "cuda"),
    )

    assert decoded == [14, 14]  # keys and values, each sealed block once
    reference = sealkv_ragged_reference(q, buf, *args, scale=dim**-0.5)
    torch.testing.assert_close(out.float(), reference.float(), rtol=1e-2, atol=1e-2)
