# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportInvalidTypeForm=false, reportUnknownParameterType=false, reportMissingParameterType=false
# Triton DSL specializes tl.constexpr arguments at compile time.
"""Causal paged attention with one program per query head and row.

All three forward modes use the same reduction order. A program reads only
the visible prefix, including for a row inside a ragged verification window.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Any

import torch

from ayaka.ops.backends.torch import attention
from ayaka.ops.backends.torch.kvcache import nhd_view, require_buffers
from ayaka.ops.kvcache import RAW_CODEC, KVBuffers

if TYPE_CHECKING:
    from ayaka.ops.attention import AttentionMetadata

__all__ = ["PagedAttention"]

tl: Any = None


def _paged(
    q,
    keys,
    values,
    table,
    lengths,
    requests,
    positions,
    output,
    scale,
    ks,
    vs,
    qs: tl.constexpr,
    qh: tl.constexpr,
    os: tl.constexpr,
    oh: tl.constexpr,
    bs: tl.constexpr,
    ts: tl.constexpr,
    hs: tl.constexpr,
    width: tl.constexpr,
    group: tl.constexpr,
    block: tl.constexpr,
    dim: tl.constexpr,
    tile: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    request = tl.load(requests + row)
    end = tl.minimum(tl.load(lengths + request), tl.load(positions + row) + 1)
    d = tl.arange(0, dim)
    query = tl.load(q + row * qs + head * qh + d).to(tl.float32)
    acc = tl.zeros((dim,), tl.float32)
    total = 0.0
    peak = -float("inf")
    for start in range(0, end, tile):
        t = start + tl.arange(0, tile)
        valid = t < end
        page = tl.load(table + request * width + t // block, valid, 0)
        base = page.to(tl.int64) * bs + (t % block) * ts + (head // group) * hs
        offsets = base[:, None] + d[None, :]
        k = tl.load(keys + offsets, valid[:, None], 0.0).to(tl.float32)
        v = tl.load(values + offsets, valid[:, None], 0.0).to(tl.float32)
        scores = tl.sum(k * query[None, :], 1) * (scale * ks)
        scores = tl.where(valid, scores, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(scores, 0))
        adjust = tl.exp(peak - new_peak)
        weights = tl.exp(scores - new_peak)
        acc = acc * adjust + tl.sum(v * weights[:, None], 0)
        total = total * adjust + tl.sum(weights, 0)
        peak = new_peak
    tl.store(output + row * os + head * oh + d, acc * (vs / tl.where(total > 0, total, 1.0)))


@cache
def _kernel() -> Any:
    global tl
    from importlib import import_module

    triton = import_module("triton")
    tl = import_module("triton.language")
    return triton.jit(_paged)


class PagedAttention:
    """Reuse Torch's table planning and graph staging, with a fused attention read."""

    plan = staticmethod(attention.plan)
    plan_with_mirrors = staticmethod(attention.plan)
    graph_metadata = staticmethod(attention.graph_metadata)
    update_graph_metadata = staticmethod(attention.update_graph_metadata)
    verify_graph_metadata = staticmethod(attention.verify_graph_metadata)
    update_verify_graph_metadata = staticmethod(attention.update_verify_graph_metadata)

    @staticmethod
    def attend(
        q: torch.Tensor,
        buffers: KVBuffers,
        meta: AttentionMetadata,
        out: torch.Tensor,
        *,
        scale: float,
        window: int | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        table = meta.block_table
        if (
            window is not None
            or sinks is not None
            or not q.is_cuda
            or q.ndim != 3
            or not isinstance(table, torch.Tensor)
            or not table.is_contiguous()
            or q.stride(-1) != 1
            or out.stride(-1) != 1
            or out.shape != q.shape
            or meta.block_size != buffers.block_size
            or q.shape[2] != buffers.head_dim
            or q.shape[1] % buffers.num_kv_heads
            or buffers.head_dim not in (64, 128, 256)
            or q.shape[0] != meta.request_of_row.numel()
            or (buffers.codec != RAW_CODEC and torch.cuda.get_device_capability(q.device) < (8, 9))
        ):
            attention.attend(q, buffers, meta, out, scale=scale, window=window, sinks=sinks)
            return
        require_buffers("attention.attend", buffers)
        keys = nhd_view(buffers.k, buffers)
        values = nhd_view(buffers.v, buffers)
        ks, vs = (1.0, 1.0) if buffers.codec == RAW_CODEC else (buffers.k_scale, buffers.v_scale)
        with torch.cuda.device(q.device):
            _kernel()[(q.shape[0], q.shape[1])](
                q,
                keys,
                values,
                table,
                meta.kv_lengths,
                meta.request_of_row,
                meta.positions,
                out,
                scale,
                ks,
                vs,
                q.stride(0),
                q.stride(1),
                out.stride(0),
                out.stride(1),
                keys.stride(0),
                keys.stride(1),
                keys.stride(2),
                table.shape[1],
                q.shape[1] // buffers.num_kv_heads,
                meta.block_size,
                buffers.head_dim,
                32,
                num_warps=4,
            )
