"""Reference relative attention; implements
:class:`ayaka.ops.relative_attention.RelativeAttentionOps`.

Scores, the softmax and the weighted sum are float32. Both caches run through one online softmax,
seeded with the sink, that visits the keys in tiles: the result does not depend on the tiles beyond
rounding, and no step allocates a ``rows x context`` matrix.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, cast

import torch

from ayaka.core.errors import BackendError
from ayaka.core.types import ForwardMode
from ayaka.ops.backends.torch._checks import capturing, require_compute_dtype, require_like
from ayaka.ops.backends.torch.kvcache import dequantize_kv, nhd_view, require_buffers

if TYPE_CHECKING:
    from collections.abc import Callable

    from ayaka.ops.attention import AttentionMetadata
    from ayaka.ops.kvcache import KVBuffers
    from ayaka.ops.relative_attention import WindowSpan

__all__ = ["advance_window", "attend_paged", "attend_window", "paged_rows"]

#: Query rows of a prefill scored at a time.
_QUERY_TILE: Final = 256
#: Bytes of float32 keys and values one tile of the paged cache unpacks.
_KEY_TILE_BYTES: Final = 64 * 2**20


class _OnlineSoftmax:
    """Softmax over keys that arrive in tiles, for rows ``[R, kv_heads, group]``."""

    def __init__(self, sinks: torch.Tensor, kv_heads: int, head_dim: int) -> None:
        rows, heads = sinks.shape
        # The sink is the first key: its weight is exp(0) and its value zero.
        self._top = sinks.float().reshape(rows, kv_heads, heads // kv_heads)
        self._total = torch.ones_like(self._top)
        self._sum = self._top.new_zeros((*self._top.shape, head_dim))

    def add(self, logits: torch.Tensor, visible: torch.Tensor, values: torch.Tensor) -> None:
        """Take ``logits`` ``[R, kv_heads, group, L]`` of keys with ``values``.

        ``visible`` is ``[R, L]``; ``values`` is ``[L, kv_heads, head_dim]`` for keys the rows
        share, or ``[R, L, kv_heads, head_dim]``.
        """
        logits = logits.masked_fill(~visible[:, None, None, :], float("-inf"))
        top = torch.maximum(self._top, logits.amax(dim=-1))
        carry = torch.exp(self._top - top)
        weights = torch.exp(logits - top[..., None])
        equation = "rhgl,lhd->rhgd"
        if values.ndim == 4:
            # An entry no token wrote may hold anything, and a zero weight does not cancel a NaN.
            values = torch.where(visible[:, :, None, None], values, 0.0)
            equation = "rhgl,rlhd->rhgd"
        self._sum = self._sum * carry[..., None] + torch.einsum(equation, weights, values)
        self._total = self._total * carry + weights.sum(dim=-1)
        self._top = top

    def result(self) -> torch.Tensor:
        """``[R, heads, head_dim]``."""
        out = self._sum / self._total[..., None]
        return out.flatten(1, 2)


def attend_paged(
    q: torch.Tensor,
    rel_states: torch.Tensor,
    rel_profile: torch.Tensor,
    sinks: torch.Tensor,
    buffers: KVBuffers,
    meta: AttentionMetadata,
    out: torch.Tensor,
    *,
    scale: float,
) -> None:
    op = "relative_attention.attend_paged"
    require_buffers(op, buffers)
    kv_heads, head_dim, block_size = buffers.num_kv_heads, buffers.head_dim, buffers.block_size
    _check(op, q, rel_states, rel_profile, sinks, out, kv_heads, head_dim)
    if not isinstance(meta.block_table, torch.Tensor):
        raise BackendError(f"{op}: the step has no block table tensor", context={"op": op})
    if meta.block_size != block_size:
        raise BackendError(
            f"{op}: the step was planned for blocks of {meta.block_size} positions but the cache "
            f"has blocks of {block_size}",
            context={"op": op, "argument": "meta"},
        )
    keys, values = nhd_view(buffers.k, buffers), nhd_view(buffers.v, buffers)
    block_bytes = 2 * block_size * kv_heads * head_dim * 4

    if meta.mode in (ForwardMode.DECODE, ForwardMode.VERIFY):
        rows = q.shape[0]
        table, lengths = paged_rows(meta, meta.block_table)
        width = table.shape[1]
        if not capturing(q):
            longest = int(lengths.max()) if rows else 0
            width = min(width, -(-longest // block_size))
        step = max(1, _KEY_TILE_BYTES // max(block_bytes * rows, 1))
        bias = _bias(rel_states, rel_profile)
        softmax = _OnlineSoftmax(sinks, kv_heads, head_dim)
        for first in range(0, width, step):
            blocks = table[:, first : min(first + step, width)].long()
            tile_k, tile_v = dequantize_kv(
                keys[blocks].flatten(1, 2), values[blocks].flatten(1, 2), buffers
            )
            start = first * block_size
            position = torch.arange(start, start + tile_k.shape[1], device=q.device)
            distance = lengths[:, None] - 1 - position[None, :]
            logits = _scores(q, tile_k, scale) + _pick(bias, distance, kv_heads)
            softmax.add(logits, distance >= 0, tile_v)
        out.copy_(softmax.result())
        return

    counts, sizes = _host_ints(meta.rows_per_request), _host_ints(meta.kv_lengths)
    tile_tokens = max(1, _KEY_TILE_BYTES // block_bytes) * block_size
    first = 0
    for request, (count, length) in enumerate(zip(counts, sizes, strict=True)):
        if count and length:
            table = meta.block_table[request].long()

            def load(
                low: int, high: int, table: torch.Tensor = table
            ) -> tuple[torch.Tensor, torch.Tensor]:
                blocks = table[low // block_size : -(-high // block_size)]
                piece = slice(low % block_size, low % block_size + high - low)
                return dequantize_kv(
                    keys[blocks].flatten(0, 1)[piece], values[blocks].flatten(0, 1)[piece], buffers
                )

            rows_of = slice(first, first + count)
            _attend_rows(
                q[rows_of],
                rel_states[rows_of],
                rel_profile,
                sinks[rows_of],
                out[rows_of],
                load,
                start=length - count,
                oldest=0,
                window=None,
                tile_tokens=tile_tokens,
                kv_heads=kv_heads,
                scale=scale,
            )
        elif count:
            out[first : first + count].zero_()
        first += count


def attend_window(
    q: torch.Tensor,
    kv: torch.Tensor,
    rel_states: torch.Tensor,
    rel_profile: torch.Tensor,
    sinks: torch.Tensor,
    ring: torch.Tensor,
    out: torch.Tensor,
    *,
    scale: float,
    slots: torch.Tensor,
    positions: torch.Tensor,
    spans: tuple[WindowSpan, ...] | None,
) -> None:
    op = "relative_attention.attend_window"
    require_compute_dtype(op, "ring", ring)
    if ring.ndim != 4 or ring.shape[1] % 2:
        raise BackendError(
            f"{op}: ring must be [slots, 2 * kv_heads, entries, head_dim], got {list(ring.shape)}",
            context={"op": op, "argument": "ring"},
        )
    _, both, entries, head_dim = ring.shape
    kv_heads = both // 2
    _check(op, q, rel_states, rel_profile, sinks, out, kv_heads, head_dim)
    require_like(op, "kv", kv, (q.shape[0], both, head_dim), ring.dtype)
    window = rel_profile.shape[1]
    if window > entries:
        raise BackendError(
            f"{op}: rel_profile covers {window} distances, the ring {entries}",
            context={"op": op, "argument": "rel_profile"},
        )

    if spans is None:
        if slots.shape[0] != q.shape[0]:
            raise BackendError(
                f"{op}: a step without spans needs a slot per row, got {q.shape[0]} rows for "
                f"{slots.shape[0]} slots",
                context={"op": op, "argument": "slots"},
            )
        slot, position = slots.long(), positions.long()
        ring[slot, :, position % entries] = kv
        held = ring[slot].float().transpose(1, 2)  # [N, entries, 2 * kv_heads, head_dim]
        entry = torch.arange(entries, device=q.device)
        distance = (position[:, None] - entry[None, :]) % entries
        softmax = _OnlineSoftmax(sinks, kv_heads, head_dim)
        logits = _scores(q, held[:, :, :kv_heads], scale)
        logits = logits + _pick(_bias(rel_states, rel_profile), distance, kv_heads)
        visible = (distance <= position[:, None]) & (distance < window)
        softmax.add(logits, visible, held[:, :, kv_heads:])
        out.copy_(softmax.result())
        return

    for slot, first, count, start in spans:
        if not count:
            continue
        rows_of = slice(first, first + count)
        past = min(start, window - 1)
        kept = torch.arange(start - past, start, device=q.device) % entries
        held = torch.cat((ring[slot][:, kept].transpose(0, 1), kv[rows_of])).float()
        oldest = start - past

        def load(
            low: int, high: int, held: torch.Tensor = held, oldest: int = oldest
        ) -> tuple[torch.Tensor, torch.Tensor]:
            tile = held[low - oldest : high - oldest]
            return tile[:, :kv_heads], tile[:, kv_heads:]

        _attend_rows(
            q[rows_of],
            rel_states[rows_of],
            rel_profile,
            sinks[rows_of],
            out[rows_of],
            load,
            start=start,
            oldest=oldest,
            window=window,
            tile_tokens=window + _QUERY_TILE,
            kv_heads=kv_heads,
            scale=scale,
        )
        advance_window(ring[slot], kv[rows_of], start)


def paged_rows(meta: AttentionMetadata, table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The block row and the visible length of every query row of a decode or verify step."""
    if meta.mode is ForwardMode.DECODE:
        return table, meta.kv_lengths.long()
    request = meta.request_of_row.long()
    # A padding request has no tokens; its rows see nothing.
    visible = torch.where(meta.kv_lengths[request] > 0, meta.positions + 1, 0)
    return table[request], visible.long()


def advance_window(ring: torch.Tensor, kv: torch.Tensor, start: int) -> None:
    entries = ring.shape[1]
    kept = min(kv.shape[0], entries)
    stop = start + kv.shape[0]
    index = torch.arange(stop - kept, stop, device=ring.device) % entries
    ring[:, index] = kv[kv.shape[0] - kept :].transpose(0, 1)


def _attend_rows(
    q: torch.Tensor,
    rel_states: torch.Tensor,
    rel_profile: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    load: Callable[[int, int], tuple[torch.Tensor, torch.Tensor]],
    *,
    start: int,
    oldest: int,
    window: int | None,
    tile_tokens: int,
    kv_heads: int,
    scale: float,
) -> None:
    """The rows of one request at positions ``start ...``, over keys from ``oldest`` on."""
    for low in range(0, q.shape[0], _QUERY_TILE):
        tile = slice(low, min(low + _QUERY_TILE, q.shape[0]))
        position = torch.arange(start + tile.start, start + tile.stop, device=q.device)
        bias = _bias(rel_states[tile], rel_profile)
        softmax = _OnlineSoftmax(sinks[tile], kv_heads, q.shape[2])
        begin = oldest
        if window is not None:
            begin = max(oldest, start + tile.start - window + 1)
        for key_low in range(begin, start + tile.stop, tile_tokens):
            key_high = min(key_low + tile_tokens, start + tile.stop)
            tile_k, tile_v = load(key_low, key_high)
            distance = position[:, None] - torch.arange(key_low, key_high, device=q.device)
            visible = distance >= 0
            if window is not None:
                visible = visible & (distance < window)
            logits = _scores(q[tile], tile_k, scale) + _pick(bias, distance, kv_heads)
            softmax.add(logits, visible, tile_v)
        out[tile] = softmax.result().to(out.dtype)


def _scores(q: torch.Tensor, keys: torch.Tensor, scale: float) -> torch.Tensor:
    """``[R, kv_heads, group, L]`` products with ``keys`` ``[L, ...]`` or ``[R, L, ...]``."""
    kv_heads = keys.shape[-2]
    query = q.float().reshape(q.shape[0], kv_heads, -1, q.shape[2])
    equation = "rhgd,lhd->rhgl" if keys.ndim == 3 else "rhgd,rlhd->rhgl"
    return torch.einsum(equation, query, keys) * scale


def _bias(rel_states: torch.Tensor, rel_profile: torch.Tensor) -> torch.Tensor:
    """``[R, heads, extent + 1]``: the bias at each distance, then a zero for "too far"."""
    bias = torch.matmul(rel_states.float(), rel_profile.float())
    return torch.nn.functional.pad(bias, (0, 1))


def _pick(bias: torch.Tensor, distance: torch.Tensor, kv_heads: int) -> torch.Tensor:
    """``bias`` at ``distance`` ``[R, L]``, as ``[R, kv_heads, group, L]``."""
    rows, heads, columns = bias.shape
    # The last column is the zero; a negative distance is masked out later.
    index = distance.clamp(0, columns - 1)[:, None, :].expand(rows, heads, -1)
    return bias.gather(-1, index).reshape(rows, kv_heads, heads // kv_heads, -1)


def _host_ints(tensor: torch.Tensor) -> list[int]:
    return cast("list[int]", tensor.tolist())  # pyright: ignore[reportUnknownMemberType]


def _check(
    op: str,
    q: torch.Tensor,
    rel_states: torch.Tensor,
    rel_profile: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    kv_heads: int,
    head_dim: int,
) -> None:
    require_compute_dtype(op, "q", q)
    heads = q.shape[1] if q.ndim == 3 else 0
    if heads == 0 or heads % kv_heads or q.shape[2] != head_dim:
        raise BackendError(
            f"{op}: q must be [rows, a multiple of {kv_heads} heads, {head_dim}], "
            f"got {list(q.shape)}",
            context={"op": op, "argument": "q"},
        )
    require_like(op, "out", out, q.shape, q.dtype)
    require_like(op, "sinks", sinks, (q.shape[0], heads), sinks.dtype)
    if rel_profile.ndim != 2:
        raise BackendError(
            f"{op}: rel_profile must be [d_rel, extent], got {list(rel_profile.shape)}",
            context={"op": op, "argument": "rel_profile"},
        )
    require_like(
        op,
        "rel_states",
        rel_states,
        (q.shape[0], heads, rel_profile.shape[0]),
        rel_states.dtype,
    )
