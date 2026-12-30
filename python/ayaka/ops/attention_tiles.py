"""Bounded FP32 reference attention over dense, paged or noncontiguous KV positions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.torch_utils import require_torch

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from torch import Tensor

    from ayaka.configs.model import DualChunkAttentionConfig
    from ayaka.ops.kvcache import KVBuffers


_KV_TILE = 1024
_QUERY_TILE = 32


def kv_tiles(
    k: Tensor, v: Tensor, positions: Tensor | None = None
) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
    """Yield bounded KV slices and their absolute positions."""
    torch = require_torch(capability="attention")
    for start in range(0, k.shape[0], _KV_TILE):
        end = min(start + _KV_TILE, k.shape[0])
        pos = (
            torch.arange(start, end, device=k.device)
            if positions is None
            else positions[start:end].to(device=k.device)
        )
        yield k[start:end], v[start:end], pos


def paged_kv_tiles(
    buffers: KVBuffers, blocks: Tensor, length: int
) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
    """Gather and dequantize one tile at a time, including a possible partial final block."""
    from ayaka.core.types import KVLayoutKind
    from ayaka.ops.kvcache import FP8_E4M3_CODEC

    torch = require_torch(capability="attention")
    size = buffers.block_size
    step = max(1, _KV_TILE // size)
    for block in range(0, (length + size - 1) // size, step):
        start = block * size
        end = min(start + step * size, length)
        ids = blocks[block : block + (end - start + size - 1) // size].long()
        k, v = buffers.k.index_select(0, ids), buffers.v.index_select(0, ids)
        if buffers.layout is KVLayoutKind.HND:
            k, v = k.transpose(1, 2), v.transpose(1, 2)
        k, v = k.flatten(0, 1)[: end - start], v.flatten(0, 1)[: end - start]
        if buffers.codec == FP8_E4M3_CODEC:
            k, v = k.float() * buffers.k_scale, v.float() * buffers.v_scale
        yield k, v, torch.arange(start, end, device=k.device)


def attention_partial(
    q: Tensor,
    positions: Tensor,
    tiles: Iterable[tuple[Tensor, Tensor, Tensor]],
    *,
    scale: float,
    window: int | None = None,
    sinks: Tensor | None = None,
    dca: DualChunkAttentionConfig | None = None,
    q_succ: Tensor | None = None,
    q_inter: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Accumulate (weighted values, max, denominator) without repeating KV across GQA heads."""
    torch = require_torch(capability="attention")
    rows, heads, dim = q.shape
    u = torch.zeros_like(q, dtype=torch.float32)
    m = torch.full((rows, heads), -torch.inf, device=q.device, dtype=torch.float32)
    l_sum = torch.zeros_like(m)
    if sinks is not None:
        m.copy_(sinks.to(device=q.device, dtype=torch.float32))
        l_sum.fill_(1)
    pos = positions.to(device=q.device, dtype=torch.int64)
    for k_tile, v_tile, key_pos in tiles:
        k, v = k_tile.float(), v_tile.float()
        hkv = k.shape[1]
        kp = key_pos[None, :]
        for start in range(0, rows, _QUERY_TILE):
            r = slice(start, min(start + _QUERY_TILE, rows))
            rp = pos[r, None]
            valid = kp <= rp
            if window is not None and window > 0:
                valid &= kp >= rp + 1 - window
            scores = _scores(q[r], k, scale)
            if dca is not None and q_succ is not None and q_inter is not None:
                chunk = rp // dca.chunk_len
                key_chunk = kp // dca.chunk_len
                succ = (rp % dca.chunk_len < dca.local_size) & (key_chunk == chunk - 1)
                earlier = torch.where(
                    succ[:, None], _scores(q_succ[r], k, scale), _scores(q_inter[r], k, scale)
                )
                scores = torch.where((key_chunk == chunk)[:, None], scores, earlier)
            scores.masked_fill_(~valid[:, None], -torch.inf)
            maximum = torch.maximum(m[r], scores.amax(-1))
            # An entirely masked tile has zero mass, including when no earlier tile was visible.
            safe = maximum.masked_fill(maximum == -torch.inf, 0)
            alpha = (m[r] - safe).exp()
            weights = (scores - safe.unsqueeze(-1)).exp()
            weighted = torch.einsum("rhgt,thd->rhgd", weights.unflatten(1, (hkv, heads // hkv)), v)
            u[r] = alpha.unsqueeze(-1) * u[r] + weighted.reshape(-1, heads, dim)
            l_sum[r] = alpha * l_sum[r] + weights.sum(-1)
            m[r] = maximum
    return u, m, l_sum


def _scores(q: Tensor, k: Tensor, scale: float) -> Tensor:
    torch = require_torch(capability="attention")
    grouped = q.float().reshape(q.shape[0], k.shape[1], q.shape[1] // k.shape[1], q.shape[2])
    return torch.einsum("rhgd,thd->rhgt", grouped * scale, k).flatten(1, 2)
