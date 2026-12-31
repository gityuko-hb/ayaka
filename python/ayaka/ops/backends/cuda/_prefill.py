"""Shared prefill for paged, uncompressed NHD tensors."""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch.nn import functional
from torch.nn.attention import SDPBackend, sdpa_kernel

#: Scratch one request may take. The startup run measures what its largest step really used.
_MAX_SCRATCH = 256 * 1024**2

#: Rows below which a chunk stays in the paged kernel, and into which a long one is not cut.
_MIN_ROWS = 512


def decodes_at_the_end(host_rows: tuple[int, ...] | None) -> int:
    """How many requests at the end of a step have one row, after a longer one.

    A mixed step ends with the rows of decoding requests. They share no keys with their neighbours,
    so the decode kernel is the better one for them.
    """
    if host_rows is None or max(host_rows, default=0) < 2:
        return 0
    return next(count for count, rows in enumerate(reversed(host_rows)) if rows != 1)


def _rows_at_once(
    count: int, length: int, heads: int, kv_heads: int, width: int, block_size: int
) -> int:
    """How many of ``count`` query rows over ``length`` tokens fit the scratch limit together.

    Keys and values are gathered once, at 16 bits. Each row takes its query and output, and its
    line of the mask when the chunk starts from cached context: one byte an element, two more
    once SDPA made it a bias.
    """
    padded = (length + block_size - 1) // block_size * block_size
    context = 4 * kv_heads * width * padded
    mask = 0 if count == length else 3 * length
    return min(count, max(0, _MAX_SCRATCH - context) // (4 * heads * width + mask))


def fits_sdpa(
    rows: tuple[int, ...],
    lengths: tuple[int, ...],
    heads: int,
    kv_heads: int,
    width: int,
    block_size: int,
) -> bool:
    """Whether a prefill step is long enough for fused SDPA and stays within its scratch limit."""
    if max(rows, default=0) < _MIN_ROWS:
        return False
    for count, length in zip(rows, lengths, strict=True):
        fitting = _rows_at_once(count, length, heads, kv_heads, width, block_size)
        # A chunk with context can be cut; a fresh one runs whole, as is_causal needs.
        if fitting < (count if count == length else min(count, _MIN_ROWS)):
            return False
    return True


def sdpa_beats_tiles(rows: tuple[int, ...], lengths: tuple[int, ...], width: int) -> bool:
    """Whether fused SDPA is faster than the Tensor Core kernel for paged blocks.

    With cached context SDPA needs a mask, and its kernel for that takes twice as long and more.
    For fresh prompts both are within a few percent of each other up to these lengths (measured on
    an L4), and the paged kernel needs no copy of the keys and values.
    """
    return rows == lengths and min(rows, default=0) >= (4096 if width <= 64 else 8192)


def prefill_sdpa(
    q: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    block_table: torch.Tensor,
    host_rows: tuple[int, ...],
    host_lengths: tuple[int, ...],
    out: torch.Tensor,
    *,
    scale: float,
) -> None:
    """Gather one request at a time. A cached prefix shifts the causal diagonal."""
    block_size, kv_heads, width = keys.shape[1:]
    first = 0
    # The math kernel would take ``heads * rows * length`` floats, which the limit rules out.
    fused = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
    with sdpa_kernel(fused) if q.is_cuda else nullcontext():
        for req, (count, length) in enumerate(zip(host_rows, host_lengths, strict=True)):
            if count and length:
                n_blocks = (length + block_size - 1) // block_size
                blocks = block_table[req, :n_blocks].long()
                k_req = keys[blocks].flatten(0, 1)[:length].transpose(0, 1).unsqueeze(0)
                v_req = values[blocks].flatten(0, 1)[:length].transpose(0, 1).unsqueeze(0)
                fresh = count == length
                step = _rows_at_once(count, length, q.shape[1], kv_heads, width, block_size)
                step = count if fresh else max(step, 1)
                k_pos = torch.arange(length, device=q.device)[None, :]
                for start in range(0, count, step):
                    stop = min(start + step, count)
                    q_pos = length - count + torch.arange(start, stop, device=q.device)[:, None]
                    res = functional.scaled_dot_product_attention(
                        q[first + start : first + stop].transpose(0, 1).unsqueeze(0),
                        k_req,
                        v_req,
                        attn_mask=None if fresh else k_pos <= q_pos,
                        is_causal=fresh,
                        scale=scale,
                        enable_gqa=True,
                    )
                    out[first + start : first + stop] = res.squeeze(0).transpose(0, 1)
                    del res
                del k_req, v_req
            first += count
