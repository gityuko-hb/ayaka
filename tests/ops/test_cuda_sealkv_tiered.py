"""GPU parity and CUDA Graph tests for SealKV Tiered native CUDA kernels."""

from __future__ import annotations

import math
import os
from typing import Any

import pytest

from ayaka.kvcache.sealkv import (
    SEALKV_K4V2_CODEC,
    SEALKV_K4V4_CODEC,
    SEALKV_V2_K4V2_CODEC,
    SealKVPool,
    SealKVSpec,
    sealkv_unseal_reference,
)
from ayaka.kvcache.sealkv_host_tier import ActiveColdSlabStore
from ayaka.kvcache.sealkv_index import (
    GroupIndexPool,
    IndexLayout,
    TieredSealKVExecutor,
    sealkv_tiered_slab_decode_reference,
)
from ayaka.kvcache.sealkv_tiered_memory import (
    SEALKV_TIERED_GROUP_BLOCKS,
    SEALKV_TIERED_GROUP_TOKENS,
)
from ayaka.ops.backends.cuda import kernels
from ayaka.ops.sealkv_tiered import (
    empty_partial,
    finalize_partial,
    merge_partials_fp32,
    partial_from_scores,
)
from ayaka.utils.dtypes import DType

torch: Any = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu


def _require_cuda_v3() -> None:
    require = os.environ.get("AYAKA_REQUIRE_GPU") == "1"
    if not torch.cuda.is_available():
        if require:
            pytest.fail("AYAKA_REQUIRE_GPU=1 but CUDA is unavailable")
        pytest.skip("CUDA unavailable")
    if not kernels.has_sealkv_tiered():
        if require:
            pytest.fail("AYAKA_REQUIRE_GPU=1 but ayaka_cuda_kernels lacks SealKV Tiered symbols")
        pytest.skip("SealKV Tiered native CUDA library not built")


@pytest.mark.parametrize("codec", [SEALKV_K4V2_CODEC, SEALKV_K4V4_CODEC, SEALKV_V2_K4V2_CODEC])
@pytest.mark.parametrize("layout", ["compact", "tail", "guard_box4"])
def test_cuda_build_group_index_matches_torch_reference(codec: str, layout: IndexLayout) -> None:
    """Verify CUDA group index builder matches PyTorch reference and preserves certified bounds."""
    _require_cuda_v3()
    torch.manual_seed(1234)
    h_kv, d = 4, 128
    num_groups = 6
    total_blks = num_groups * SEALKV_TIERED_GROUP_BLOCKS
    spec = SealKVSpec(1, h_kv, d, DType.BF16, codec=codec)
    pool = SealKVPool(spec, total_blks + 1, total_blks + 1, device="cuda")
    buf = pool.buffers(0)

    k_raw = torch.randn(total_blks, 16, h_kv, d, device="cuda", dtype=torch.bfloat16) * 0.6
    v_raw = torch.randn(total_blks, 16, h_kv, d, device="cuda", dtype=torch.bfloat16) * 0.6
    # Plant distinct outliers + partial final group (97 tokens)
    k_raw[2 * 8, 5, 1, 7] += 18.0
    v_raw[2 * 8, 5, 1, 7] += 5.0
    buf.raw_k[1 : total_blks + 1].copy_(k_raw)
    buf.raw_v[1 : total_blks + 1].copy_(v_raw)
    blk_ids = torch.arange(1, total_blks + 1, device="cuda", dtype=torch.int32)
    pool.seal_blocks(0, blk_ids, blk_ids)

    group_blks = blk_ids.reshape(num_groups, SEALKV_TIERED_GROUP_BLOCKS)
    slots = [1, 2, 3, 4, 5, 6]
    tok_counts = [128, 128, 128, 128, 128, 97]
    dca_chunks = [0, 0, 1, 1, 2, 2]

    # CUDA kernel path
    idx_cuda = GroupIndexPool(spec, max_slots=8, layout=layout, device="cuda")
    idx_cuda.build_from_sealed(
        0,
        slots,
        buf.sealed_k,
        buf.sealed_v,
        buf.signs,
        group_blks,
        tok_counts=tok_counts,
        dca_chunk_ids=dca_chunks,
    )

    # Pure PyTorch reference path on exact FP32 unsealed keys/values
    k_un = sealkv_unseal_reference(
        buf.sealed_k[1 : total_blks + 1],
        buf.signs,
        head_dim=d,
        bits=spec.k_bits,
        dtype=torch.float32,
        codec=codec,
    ).reshape(num_groups, SEALKV_TIERED_GROUP_TOKENS, h_kv, d)
    v_un = sealkv_unseal_reference(
        buf.sealed_v[1 : total_blks + 1],
        buf.signs,
        head_dim=d,
        bits=spec.v_bits,
        dtype=torch.float32,
        codec=codec,
    ).reshape(num_groups, SEALKV_TIERED_GROUP_TOKENS, h_kv, d)
    idx_ref = GroupIndexPool(spec, max_slots=8, layout=layout, device="cuda")
    idx_ref.build_from_keys_values(
        0, slots, k_un, v_un, tok_counts=tok_counts, dca_chunk_ids=dca_chunks
    )

    cand = torch.tensor([slots], device="cuda", dtype=torch.int32)
    dec_cu = idx_cuda.unpack_entries(0, cand)
    dec_ref = idx_ref.unpack_entries(0, cand)

    assert torch.equal(dec_cu["tok_counts"], dec_ref["tok_counts"])
    assert torch.equal(dec_cu["dca_chunk_id"], dec_ref["dca_chunk_id"])
    torch.testing.assert_close(dec_cu["center_k"], dec_ref["center_k"], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(dec_cu["r_k"], dec_ref["r_k"], rtol=1e-2, atol=2e-2)
    if layout in ("tail", "guard_box4"):
        torch.testing.assert_close(dec_cu["mean_v"], dec_ref["mean_v"], rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(dec_cu["r_v"], dec_ref["r_v"], rtol=1e-2, atol=2e-2)
    if layout == "guard_box4":
        # Verify IEEE conservative upper bound soundness on CUDA-built index!
        q_test = torch.randn(1, h_kv * 4, d, device="cuda", dtype=torch.bfloat16) * 0.7
        sel = idx_cuda.score_and_select(0, q_test, cand, budget=3, scale=d**-0.5)
        k_exp = k_un.repeat_interleave(4, dim=2)  # [G, 128, Hq, D]
        scores_true = torch.einsum("bhd,gthd->bhgt", q_test.float() * (d**-0.5), k_exp)
        tok_ix = torch.arange(128, device="cuda")[None, :]
        valid_tok = tok_ix < torch.tensor(tok_counts, device="cuda")[:, None]
        scores_true = torch.where(valid_tok[None, None, :, :], scores_true, float("-inf"))
        true_max = scores_true.amax(dim=-1)
        assert bool((true_max <= sel.upper + 1e-3).all().item())


@pytest.mark.parametrize("codec", [SEALKV_K4V2_CODEC, SEALKV_K4V4_CODEC, SEALKV_V2_K4V2_CODEC])
@pytest.mark.parametrize(
    ("num_heads", "num_kv_heads", "head_dim"), [(28, 4, 128), (32, 8, 128), (8, 2, 64)]
)
def test_cuda_slab_decode_partial_and_merge_match_reference(
    codec: str, num_heads: int, num_kv_heads: int, head_dim: int
) -> None:
    """Verify fused CUDA slab decode partial + merger across Qwen2.5-7B (28/4) & Qwen3-4B (32/8)."""
    _require_cuda_v3()
    torch.manual_seed(777)
    batch, num_groups = 2, 5
    scale = head_dim**-0.5
    spec = SealKVSpec(1, num_kv_heads, head_dim, DType.BF16, codec=codec)

    total_blks = batch * num_groups * SEALKV_TIERED_GROUP_BLOCKS
    pool = SealKVPool(spec, total_blks + 1, total_blks + 1, device="cuda")
    buf = pool.buffers(0)
    buf.raw_k[1 : total_blks + 1].normal_(std=0.6)
    buf.raw_v[1 : total_blks + 1].normal_(std=0.6)
    blk_ids = torch.arange(1, total_blks + 1, device="cuda", dtype=torch.int32)
    pool.seal_blocks(0, blk_ids, blk_ids)

    host = ActiveColdSlabStore(
        spec,
        max_slots=batch * num_groups + 2,
        max_stage_groups=num_groups,
        max_batch=batch,
        device="cuda",
    )
    slots = list(range(1, batch * num_groups + 1))
    host.store_groups_all_layers(
        slots, pool.sealed_k_tensor, pool.sealed_v_tensor, blk_ids.reshape(batch * num_groups, 8)
    )
    host.flush()

    # Different slot subsets per batch item and per KV head + padding slot 0!
    sel = torch.randint(
        1, batch * num_groups + 1, (batch, num_kv_heads, num_groups), dtype=torch.int32
    )
    sel[0, 0, -1] = 0  # padding group
    tok_counts = torch.full(
        (batch, num_kv_heads, num_groups), 128, dtype=torch.int32, device="cuda"
    )
    tok_counts[0, 0, -1] = 0
    tok_counts[1, -1, -1] = 73  # partial last group

    slab_k, slab_v, ev = host.stage_layer_slab(0, slab_idx=0, selected_slots=sel)
    host.wait_slab(ev)

    q = torch.randn(batch, num_heads, head_dim, device="cuda", dtype=torch.bfloat16) * 0.7

    cu_part = kernels.sealkv_tiered_slab_decode_partial(
        q,
        slab_k,
        slab_v,
        tok_counts,
        buf.signs,
        num_kv_heads=num_kv_heads,
        k_format=spec.native_format(spec.k_bits),
        v_format=spec.native_format(spec.v_bits),
        scale=scale,
    )
    ref_part = sealkv_tiered_slab_decode_reference(
        q,
        slab_k,
        slab_v,
        tok_counts,
        buf.signs,
        num_kv_heads=num_kv_heads,
        k_bits=spec.k_bits,
        v_bits=spec.v_bits,
        codec=codec,
        scale=scale,
    )

    torch.testing.assert_close(cu_part.m, ref_part.m, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(cu_part.l, ref_part.l, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(cu_part.u, ref_part.u, rtol=2e-3, atol=5e-3)

    # Verify fused merge kernel with hot + cold + empty + sinks
    hot_scores = torch.randn(batch, num_heads, 32, device="cuda")
    hot_v = torch.randn(batch, num_heads, 32, head_dim, device="cuda")
    hot_part = partial_from_scores(hot_scores, hot_v)
    empty = empty_partial(batch, num_heads, head_dim, device="cuda")
    sinks = torch.randn(num_heads, device="cuda", dtype=torch.float32) * 0.3

    out_cu = torch.empty_like(q)
    kernels.sealkv_tiered_merge_partials((hot_part, empty, cu_part), out_cu, sinks=sinks)
    out_ref = finalize_partial(
        merge_partials_fp32((hot_part, empty, ref_part), sinks=sinks), dtype=q.dtype
    )
    torch.testing.assert_close(out_cu.float(), out_ref.float(), rtol=1e-2, atol=2e-2)


def test_cuda_slab_decode_partial_is_cuda_graph_safe() -> None:
    """Verify fixed-address slab decode + merge captures and replays cleanly in a CUDA Graph."""
    _require_cuda_v3()
    torch.manual_seed(55)
    batch, h_q, h_kv, d, num_groups = 1, 28, 4, 128, 4
    scale = 1.0 / math.sqrt(d)
    spec = SealKVSpec(1, h_kv, d, DType.BF16, codec=SEALKV_K4V2_CODEC)

    total_blks = num_groups * SEALKV_TIERED_GROUP_BLOCKS
    pool = SealKVPool(spec, total_blks + 1, total_blks + 1, device="cuda")
    buf = pool.buffers(0)
    buf.raw_k[1 : total_blks + 1].normal_(std=0.5)
    buf.raw_v[1 : total_blks + 1].normal_(std=0.5)
    blk_ids = torch.arange(1, total_blks + 1, device="cuda", dtype=torch.int32)
    pool.seal_blocks(0, blk_ids, blk_ids)

    host = ActiveColdSlabStore(
        spec, max_slots=num_groups + 2, max_stage_groups=num_groups, max_batch=batch, device="cuda"
    )
    host.store_groups_all_layers(
        list(range(1, num_groups + 1)),
        pool.sealed_k_tensor,
        pool.sealed_v_tensor,
        blk_ids.reshape(num_groups, 8),
    )
    host.flush()

    sel = (
        torch.arange(1, num_groups + 1, dtype=torch.int32)
        .view(1, 1, num_groups)
        .expand(1, h_kv, num_groups)
        .contiguous()
    )
    slab_k, slab_v, ev = host.stage_layer_slab(0, slab_idx=0, selected_slots=sel)
    host.wait_slab(ev)

    q_buf = torch.randn(batch, h_q, d, device="cuda", dtype=torch.bfloat16)
    counts_buf = torch.full((batch, h_kv, num_groups), 128, device="cuda", dtype=torch.int32)
    u_buf = torch.empty((batch, h_q, d), device="cuda", dtype=torch.float32)
    m_buf = torch.empty((batch, h_q), device="cuda", dtype=torch.float32)
    l_buf = torch.empty((batch, h_q), device="cuda", dtype=torch.float32)

    # Warmup on side stream before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            kernels.sealkv_tiered_slab_decode_partial(
                q_buf,
                slab_k,
                slab_v,
                counts_buf,
                buf.signs,
                num_kv_heads=h_kv,
                k_format=4,
                v_format=2,
                scale=scale,
                out_u=u_buf,
                out_m=m_buf,
                out_l=l_buf,
            )
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernels.sealkv_tiered_slab_decode_partial(
            q_buf,
            slab_k,
            slab_v,
            counts_buf,
            buf.signs,
            num_kv_heads=h_kv,
            k_format=4,
            v_format=2,
            scale=scale,
            out_u=u_buf,
            out_m=m_buf,
            out_l=l_buf,
        )

    # Replay with NEW query values and padding count update -> must not return stale data!
    q_buf.normal_(std=0.8)
    counts_buf[0, :, -1] = 0
    graph.replay()
    torch.cuda.synchronize()

    eager = sealkv_tiered_slab_decode_reference(
        q_buf,
        slab_k,
        slab_v,
        counts_buf,
        buf.signs,
        num_kv_heads=h_kv,
        k_bits=4,
        v_bits=2,
        codec=SEALKV_K4V2_CODEC,
        scale=scale,
    )
    torch.testing.assert_close(m_buf, eager.m, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(l_buf, eager.l, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(u_buf, eager.u, rtol=2e-3, atol=5e-3)


def test_cuda_tiered_executor_end_to_end_qwen25_7b_layer_shape() -> None:
    """Run TieredSealKVExecutor end-to-end on CUDA with Qwen2.5-7B-1M shape (28 Q, 4 KV, D=128)."""
    _require_cuda_v3()
    torch.manual_seed(2026)
    h_q, h_kv, d = 28, 4, 128
    num_groups = 16
    scale = d**-0.5
    spec = SealKVSpec(1, h_kv, d, DType.BF16, codec=SEALKV_K4V2_CODEC)
    total_blks = num_groups * SEALKV_TIERED_GROUP_BLOCKS
    pool = SealKVPool(spec, total_blks + 1, total_blks + 1, device="cuda")
    buf = pool.buffers(0)
    buf.raw_k[1 : total_blks + 1].normal_(std=0.5)
    buf.raw_v[1 : total_blks + 1].normal_(std=0.5)
    buf.raw_k[1 + 5 * 8 : 1 + 6 * 8, :, 0, 0] += 16.0  # cluster in group 5, kv head 0
    buf.raw_v[1 + 5 * 8 : 1 + 6 * 8, :, 0, 0] += 4.0
    blk_ids = torch.arange(1, total_blks + 1, device="cuda", dtype=torch.int32)
    pool.seal_blocks(0, blk_ids, blk_ids)

    host = ActiveColdSlabStore(
        spec, max_slots=num_groups + 2, max_stage_groups=4, max_batch=1, device="cuda"
    )
    index = GroupIndexPool(spec, max_slots=num_groups + 2, layout="guard_box4", device="cuda")
    slots = list(range(1, num_groups + 1))
    group_blks = blk_ids.reshape(num_groups, SEALKV_TIERED_GROUP_BLOCKS)
    host.store_groups_all_layers(slots, pool.sealed_k_tensor, pool.sealed_v_tensor, group_blks)
    host.flush()
    index.build_from_sealed(0, slots, buf.sealed_k, buf.sealed_v, buf.signs, group_blks)

    q = torch.randn(1, h_q, d, device="cuda", dtype=torch.bfloat16) * 0.5
    q[0, 0] = 0.0
    q[0, 0, 0] = math.sqrt(d)
    hot_part = empty_partial(1, h_q, d, device="cuda")
    cand = torch.tensor([slots], device="cuda", dtype=torch.int32)

    executor = TieredSealKVExecutor(spec, host, index, buf.signs)
    out_full, st_full = executor.attend_layer(
        0, q, hot_part, cand, budget=4, scale=scale, mode="full"
    )
    out_cal, st_cal = executor.attend_layer(
        0,
        q,
        hot_part,
        cand,
        budget=4,
        scale=scale,
        mode="guard",
        guard_policy="calibrated",
        eps=0.05,
    )
    assert st_full.groups_read_max == num_groups
    assert torch.isfinite(out_full).all()
    assert torch.isfinite(out_cal).all()
    # Cluster head 0 must match closely with calibrated guard
    torch.testing.assert_close(out_cal[0, 0].float(), out_full[0, 0].float(), rtol=2e-2, atol=5e-2)
    assert st_cal.groups_read_max <= num_groups


def test_native_outputs_reject_incompatible_buffers() -> None:
    _require_cuda_v3()
    spec = SealKVSpec(1, 1, 64, DType.BF16, codec=SEALKV_K4V2_CODEC)
    q = torch.zeros((1, 2, 64), device="cuda")
    part = empty_partial(1, 2, 64, device="cuda")
    transposed = torch.empty((1, 64, 2), device="cuda").transpose(1, 2)
    for out in (transposed, q[..., :32], q.cpu(), torch.empty((2, 64), device="cuda")):
        with pytest.raises(ValueError, match="out"):
            kernels.sealkv_tiered_merge_partials((part,), out)
    for name, buf in (("out_u", transposed), ("out_m", part.m.half()), ("out_l", part.l.cpu())):
        with pytest.raises(ValueError, match=name):
            kernels.sealkv_tiered_slab_decode_partial(
                q,
                torch.zeros((1, 1, 1, 8 * spec.k_record_bytes), device="cuda", dtype=torch.uint8),
                torch.zeros((1, 1, 1, 8 * spec.v_record_bytes), device="cuda", dtype=torch.uint8),
                torch.tensor([[[128]]], device="cuda"),
                torch.ones(64, device="cuda"),
                num_kv_heads=1,
                k_format=4,
                v_format=2,
                scale=1.0,
                **{name: buf},
            )


def test_index_bounds_and_graph_replay() -> None:
    _require_cuda_v3()
    spec = SealKVSpec(1, 1, 64, DType.BF16, codec=SEALKV_K4V2_CODEC)
    pool = SealKVPool(spec, 9, 9, device="cuda")
    buf = pool.buffers(0)
    ids = torch.arange(1, 9, device="cuda", dtype=torch.int32)
    buf.raw_k.zero_()
    buf.raw_v.zero_()
    pool.seal_blocks(0, ids, ids)
    index = GroupIndexPool(spec, max_slots=3, device="cuda")
    slots = torch.tensor([1], device="cuda", dtype=torch.int32)
    counts = torch.tensor([115], device="cuda")
    chunks = torch.tensor([7], device="cuda")
    for dest, blocks, n, c in (
        ([0], ids, [128], [0]),
        ([3], ids, [128], [0]),
        ([1, 2], ids, [128], [0]),
        ([1], ids + 1, [128], [0]),
        ([1], ids, [129], [0]),
        ([1], ids, [65537], [0]),
        ([1], ids, [128], [0, 1]),
    ):
        with pytest.raises(ValueError, match=r"invalid group index|length must match"):
            index.build_from_sealed(
                0,
                dest,
                buf.sealed_k,
                buf.sealed_v,
                buf.signs,
                blocks.view(1, 8),
                tok_counts=n,
                dca_chunk_ids=c,
            )

    def build() -> None:
        index.build_from_sealed(
            0,
            slots,
            buf.sealed_k,
            buf.sealed_v,
            buf.signs,
            ids.view(1, 8),
            tok_counts=counts,
            dca_chunk_ids=chunks,
        )

    build()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        build()
    chunks.fill_(9)
    graph.replay()
    n_out, c_out = index.unpack_metadata(0, slots.view(1, 1))
    assert n_out.item() == 115
    assert c_out.item() == 9


@pytest.mark.parametrize("codec", [SEALKV_K4V2_CODEC, SEALKV_V2_K4V2_CODEC])
def test_one_slab_for_every_row_matches_a_slab_per_row(codec: str) -> None:
    _require_cuda_v3()
    torch.manual_seed(4)
    rows, heads, kv_heads, groups, dim = 70, 24, 8, 3, 128
    spec = SealKVSpec(1, kv_heads, dim, DType.BF16, codec=codec)
    blocks = groups * SEALKV_TIERED_GROUP_BLOCKS
    pool = SealKVPool(spec, blocks + 2, num_sealed_blocks=blocks + 2, device="cuda")
    buf = pool.buffers(0)
    buf.raw_k[1 : blocks + 1].normal_(std=0.6)
    buf.raw_v[1 : blocks + 1].normal_(std=0.6)
    ids = torch.arange(1, blocks + 1, device="cuda", dtype=torch.int32)
    pool.seal_blocks(0, ids, ids)
    # Block-major records [blocks, Hkv, rec] to the head-major slab [1, Hkv, G, 8 * rec].
    slab_k, slab_v = (
        t[1 : blocks + 1].transpose(0, 1).reshape(1, kv_heads, groups, -1).contiguous()
        for t in (buf.sealed_k, buf.sealed_v)
    )
    q = torch.randn(rows, heads, dim, device="cuda", dtype=torch.bfloat16)
    counts = torch.randint(0, 129, (rows, kv_heads, groups), device="cuda", dtype=torch.int32)
    counts[5] = 0

    def decode(k: Any, v: Any) -> Any:
        return kernels.sealkv_tiered_slab_decode_partial(
            q,
            k,
            v,
            counts,
            buf.signs,
            num_kv_heads=kv_heads,
            k_format=spec.native_format(spec.k_bits),
            v_format=spec.native_format(spec.v_bits),
            scale=0.09,
        )

    one = decode(slab_k, slab_v)
    each = decode(slab_k.expand(rows, -1, -1, -1), slab_v.expand(rows, -1, -1, -1))
    assert all(torch.equal(a, b) for a, b in zip(one, each, strict=True))
    assert float(one.l[5].sum()) == 0.0
    with pytest.raises(ValueError, match="one for all of them"):
        decode(slab_k.expand(2, -1, -1, -1), slab_v.expand(2, -1, -1, -1))


@pytest.mark.parametrize(("heads", "kv_heads"), [(28, 4), (32, 4), (32, 8)])
def test_tiered_slab_gqa_tiling_and_host_uva_parity(heads: int, kv_heads: int) -> None:
    """Large-batch GQA tiling (G_TILE=4/7/8) matches B=1 (G_TILE=1), host UVA, and CUDA Graph."""
    _require_cuda_v3()
    torch.manual_seed(11)
    rows, groups, dim = 16, 2, 128
    spec = SealKVSpec(1, kv_heads, dim, DType.BF16, codec=SEALKV_K4V2_CODEC)
    blocks = groups * SEALKV_TIERED_GROUP_BLOCKS
    pool = SealKVPool(spec, blocks + 2, num_sealed_blocks=blocks + 2, device="cuda")
    buf = pool.buffers(0)
    buf.raw_k[1 : blocks + 1].normal_(std=0.5)
    buf.raw_v[1 : blocks + 1].normal_(std=0.5)
    ids = torch.arange(1, blocks + 1, device="cuda", dtype=torch.int32)
    pool.seal_blocks(0, ids, ids)
    slab_k, slab_v = (
        t[1 : blocks + 1].transpose(0, 1).reshape(1, kv_heads, groups, -1).contiguous()
        for t in (buf.sealed_k, buf.sealed_v)
    )
    q = torch.randn(rows, heads, dim, device="cuda", dtype=torch.bfloat16) * 0.25
    counts = torch.randint(1, 129, (rows, kv_heads, groups), device="cuda", dtype=torch.int32)
    counts[0] = 0  # padding row

    def run(q_t: Any, sk: Any, sv: Any, c_t: Any) -> Any:
        return kernels.sealkv_tiered_slab_decode_partial(
            q_t,
            sk,
            sv,
            c_t,
            buf.signs,
            num_kv_heads=kv_heads,
            k_format=spec.native_format(spec.k_bits),
            v_format=spec.native_format(spec.v_bits),
            scale=dim**-0.5,
        )

    gpu_out = run(q, slab_k, slab_v, counts)
    # Verify C ABI safely avoids cp.async when given pinned host UVA slab pointers.
    import ctypes

    lib = kernels._load_library()
    assert lib is not None
    host_k = slab_k.cpu().pin_memory()
    host_v = slab_v.cpu().pin_memory()
    uva_u = torch.empty_like(gpu_out.u)
    uva_m = torch.empty_like(gpu_out.m)
    uva_l = torch.empty_like(gpu_out.l)
    rc = int(
        lib.ayaka_sealkv_tiered_slab_decode_partial(
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_void_p(host_k.data_ptr()),
            ctypes.c_void_p(host_v.data_ptr()),
            ctypes.c_void_p(counts.data_ptr()),
            ctypes.c_void_p(buf.signs.data_ptr()),
            ctypes.c_void_p(uva_u.data_ptr()),
            ctypes.c_void_p(uva_m.data_ptr()),
            ctypes.c_void_p(uva_l.data_ptr()),
            rows,
            heads,
            kv_heads,
            dim,
            groups,
            1,
            kernels._dtype_code(q),
            spec.native_format(spec.k_bits),
            spec.native_format(spec.v_bits),
            float(dim**-0.5),
            ctypes.c_void_p(kernels._current_stream_ptr(q)),
        )
    )
    assert rc == 0
    torch.testing.assert_close(gpu_out.u, uva_u, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gpu_out.m, uva_m, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gpu_out.l, uva_l, rtol=1e-4, atol=1e-4)

    # Row-by-row B=1 (G_TILE=1) must match the batched G_TILE=4/7/8 output.
    row3 = run(q[3:4], slab_k, slab_v, counts[3:4])
    torch.testing.assert_close(gpu_out.u[3:4], row3.u, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gpu_out.m[3:4], row3.m, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gpu_out.l[3:4], row3.l, rtol=1e-4, atol=1e-4)
    assert float(gpu_out.l[0].sum()) == 0.0

    # CUDA Graph replay >= 10x must match eager bit-for-bit.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out = run(q, slab_k, slab_v, counts)
    for _ in range(10):
        g.replay()
        for a, b in zip(g_out, gpu_out, strict=True):
            assert torch.equal(a, b)
