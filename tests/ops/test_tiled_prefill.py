"""Parity tests for KV-tiled online-softmax prefill and bounded-tile SealKV reference attention."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.core.types import KVLayoutKind  # noqa: E402
from ayaka.kvcache.sealkv import (  # noqa: E402
    SealKVPool,
    SealKVSpec,
    sealkv_decode_reference,
    sealkv_ragged_reference,
)
from ayaka.kvcache.storage.pool import KVPool  # noqa: E402
from ayaka.kvcache.storage.spec import KVGroup, KVSpec  # noqa: E402
from ayaka.ops.backends.torch.attention import (  # noqa: E402
    _attend_prefill_request,
    _attend_prefill_tiled,
)
from ayaka.ops.backends.torch.kvcache import nhd_view  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("window", [None, 20])
@pytest.mark.parametrize("use_sinks", [False, True])
def test_tiled_prefill_matches_dense_prefill_exactly(window: int | None, use_sinks: bool) -> None:
    """KV-tiled online-softmax prefill matches full dense SDPA across cached prefixes & sinks."""
    torch.manual_seed(17)
    block_size = 8
    length = 75
    count = 29
    heads = 8
    kv_heads = 2
    head_dim = 32
    spec = KVSpec(
        num_layers=1,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        block_size=block_size,
        dtype=DType.FP32,
        layout=KVLayoutKind.NHD,
    )
    pool = KVPool(KVGroup((0,), spec), 16, device="cpu")
    bufs = pool.buffers(0)
    bufs.k.normal_(0.0, 0.3)
    bufs.v.normal_(0.0, 0.3)
    keys, values = nhd_view(bufs.k, bufs), nhd_view(bufs.v, bufs)
    req_table = torch.tensor([10, 3, 7, 1, 14, 2, 9, 5, 11, 6], dtype=torch.int32)
    q = torch.randn((count, heads, head_dim), dtype=torch.float32) * 0.3
    sinks = torch.randn((heads,), dtype=torch.float32) * 0.2 if use_sinks else None
    scale = head_dim**-0.5

    dense_out = torch.empty_like(q)
    _attend_prefill_request(
        q,
        keys,
        values,
        bufs,
        req_table,
        length=length,
        out=dense_out,
        scale=scale,
        window=window,
        sinks=sinks,
        tile_threshold=1024,
    )

    tiled_out = torch.empty_like(q)
    _attend_prefill_tiled(
        q,
        keys,
        values,
        bufs,
        req_table,
        length=length,
        out=tiled_out,
        scale=scale,
        window=window,
        sinks=sinks,
        max_tile_bytes=16 * 1024,
    )
    torch.testing.assert_close(tiled_out, dense_out, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("codec", ["sealkv_k4v4", "sealkv_k4v2", "sealkv_k2v2"])
def test_sealkv_tiled_reference_matches_single_tile_for_decode_and_ragged(codec: str) -> None:
    """Bounded-tile SealKV decode and ragged attention match untiled execution to fp32 tolerance."""
    torch.manual_seed(23)
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=2,
        head_dim=64,
        dtype=DType.FP32,
        codec=codec,
        sink_blocks=1,
        window_blocks=1,
    )
    pool = SealKVPool(spec, num_raw_blocks=10, num_sealed_blocks=8, device="cpu")
    buf = pool.buffers(0)
    buf.raw_k.normal_(0.0, 0.25)
    buf.raw_v.normal_(0.0, 0.25)
    pool.seal_blocks(
        0, torch.tensor([2, 3, 4], dtype=torch.int32), torch.tensor([1, 2, 3], dtype=torch.int32)
    )
    bt = torch.tensor([[1, -1, -2, -3, 5]], dtype=torch.int32)
    kv_len = torch.tensor([76], dtype=torch.int32)
    scale = 64**-0.5
    sinks = torch.randn((4,), dtype=torch.float32) * 0.2

    q_dec = torch.randn((1, 4, 64), dtype=torch.float32) * 0.25
    dec_whole = sealkv_decode_reference(
        q_dec, buf, bt, kv_len, scale=scale, sinks=sinks, tile_blocks=16
    )
    dec_tiled = sealkv_decode_reference(
        q_dec, buf, bt, kv_len, scale=scale, sinks=sinks, tile_blocks=2
    )
    torch.testing.assert_close(dec_tiled, dec_whole, rtol=1e-5, atol=1e-5)

    rows = 12
    q_rag = torch.randn((rows, 4, 64), dtype=torch.float32) * 0.25
    req_of_row = torch.zeros(rows, dtype=torch.int32)
    row_pos = torch.arange(64, 64 + rows, dtype=torch.int32)
    rag_whole = sealkv_ragged_reference(
        q_rag,
        buf,
        bt,
        kv_len,
        req_of_row,
        row_pos,
        scale=scale,
        window=48,
        sinks=sinks,
        tile_blocks=16,
        q_tile_rows=32,
    )
    rag_tiled = sealkv_ragged_reference(
        q_rag,
        buf,
        bt,
        kv_len,
        req_of_row,
        row_pos,
        scale=scale,
        window=48,
        sinks=sinks,
        tile_blocks=2,
        q_tile_rows=5,
    )
    torch.testing.assert_close(rag_tiled, rag_whole, rtol=1e-5, atol=1e-5)
