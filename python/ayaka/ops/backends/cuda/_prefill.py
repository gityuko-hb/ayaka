"""Shared prefill for paged, uncompressed NHD tensors."""

from __future__ import annotations

import torch
from torch.nn import functional


def fits_sdpa(
    rows: tuple[int, ...], lengths: tuple[int, ...], heads: int, width: int, block_size: int
) -> bool:
    """Limit estimated scratch per request, including a math fallback with GQA expansion."""
    if max(rows, default=0) < 512:
        return False
    for count, length in zip(rows, lengths, strict=True):
        padded = (length + block_size - 1) // block_size * block_size
        # Gathered K/V, expanded inputs, output, FP32 attention and softmax, and causal mask.
        estimate = 16 * heads * width * (padded + count) + (8 * heads + 1) * count * length
        if estimate > 256 * 1024**2:
            return False
    return True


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
    block_size = keys.shape[1]
    first = 0
    for req, (count, length) in enumerate(zip(host_rows, host_lengths, strict=True)):
        if count and length:
            n_blocks = (length + block_size - 1) // block_size
            blocks = block_table[req, :n_blocks].long()
            k_req = keys[blocks].flatten(0, 1)[:length].transpose(0, 1).unsqueeze(0)
            v_req = values[blocks].flatten(0, 1)[:length].transpose(0, 1).unsqueeze(0)
            q_req = q[first : first + count].transpose(0, 1).unsqueeze(0)
            if count == length:
                res = functional.scaled_dot_product_attention(
                    q_req, k_req, v_req, is_causal=True, scale=scale, enable_gqa=True
                )
            else:
                k_pos = torch.arange(length, device=q.device)[None, :]
                q_pos = torch.arange(length - count, length, device=q.device)[:, None]
                res = functional.scaled_dot_product_attention(
                    q_req, k_req, v_req, attn_mask=(k_pos <= q_pos), scale=scale, enable_gqa=True
                )
            out[first : first + count] = res.squeeze(0).transpose(0, 1)
            del k_req, v_req, res
        first += count
