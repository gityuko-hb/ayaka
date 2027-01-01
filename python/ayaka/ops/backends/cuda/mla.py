"""Latent attention (MLA) on native kernels, implementing :class:`ayaka.ops.mla.MLAOps`.

The kernels take 16-bit queries, latents of 512 channels with rotated keys of 64, and blocks of a
multiple of 16 tokens, raw or FP8. Everything else runs the reference code on the same step
metadata.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ayaka.core.errors import BackendError
from ayaka.core.types import ForwardMode
from ayaka.ops.backends.cuda import kernels
from ayaka.ops.backends.cuda.attention import (
    CudaAttentionPlan,
    CudaDecodeGraphPlan,
    CudaRaggedGraphPlan,
)
from ayaka.ops.backends.torch import mla as reference
from ayaka.ops.backends.torch._checks import require_like
from ayaka.ops.kvcache import FP8_E4M3_CODEC

if TYPE_CHECKING:
    from ayaka.ops.attention import AttentionMetadata
    from ayaka.ops.kvcache import LatentKVBuffers

__all__ = ["attend_mla", "store_latent"]

_SIXTEEN_BITS = (torch.float16, torch.bfloat16)


def _takes(x: torch.Tensor, buffers: LatentKVBuffers) -> bool:
    """Whether the kernels have code for ``x`` and the cache it goes with."""
    fp8 = buffers.codec == FP8_E4M3_CODEC
    return x.is_cuda and x.dtype in _SIXTEEN_BITS and (fp8 or buffers.ckv.dtype == x.dtype)


def store_latent(
    ckv: torch.Tensor,
    kpe: torch.Tensor,
    buffers: LatentKVBuffers,
    meta: AttentionMetadata,
) -> None:
    op = "cuda.mla.store_latent"
    reference.require_latent_buffers(op, buffers)
    if meta.block_size != buffers.block_size:
        raise BackendError(
            f"{op}: step block_size {meta.block_size} != buffer block_size {buffers.block_size}",
            context={"op": op, "argument": "meta"},
        )
    rows = meta.slot_mapping.shape[0]
    require_like(op, "ckv", ckv, (rows, buffers.kv_lora_rank), ckv.dtype)
    require_like(op, "kpe", kpe, (rows, buffers.qk_rope_head_dim), ckv.dtype)
    if _takes(ckv, buffers) and kernels.mla_store(
        ckv.contiguous(),
        kpe.contiguous(),
        buffers.ckv,
        buffers.kpe,
        meta.slot_mapping,
        is_fp8=buffers.codec == FP8_E4M3_CODEC,
        ckv_scale=buffers.ckv_scale,
        kpe_scale=buffers.kpe_scale,
    ):
        return
    reference.store_latent(ckv, kpe, buffers, meta)


def attend_mla(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    buffers: LatentKVBuffers,
    meta: AttentionMetadata,
    out: torch.Tensor,
    *,
    scale: float,
) -> None:
    op = "cuda.mla.attend_mla"
    plan = meta.plan
    table = meta.block_table
    if not isinstance(
        plan, (CudaAttentionPlan, CudaDecodeGraphPlan, CudaRaggedGraphPlan)
    ) or not isinstance(table, torch.Tensor):
        raise BackendError(
            f"{op}: step metadata was planned by another backend",
            context={"op": op, "argument": "meta"},
        )
    if not reference.validate_mla_inputs(op, q_nope, q_pe, buffers, meta, out):
        return
    if _takes(q_nope, buffers) and kernels.mla_attention(
        q_nope.contiguous(),
        q_pe.contiguous(),
        buffers.ckv,
        buffers.kpe,
        table,
        meta.kv_lengths,
        meta.request_of_row,
        meta.positions,
        out,
        is_fp8=buffers.codec == FP8_E4M3_CODEC,
        scale=scale,
        ckv_scale=buffers.ckv_scale,
        kpe_scale=buffers.kpe_scale,
    ):
        return
    rows = lengths = None
    if meta.mode is not ForwardMode.DECODE:
        rows, lengths = (
            tuple(int(n) for n in counts.cpu().numpy())
            for counts in (meta.rows_per_request, meta.kv_lengths)
        )
    reference.attend_mla_paged(
        q_nope, q_pe, buffers, table, meta.kv_lengths, meta.mode, rows, lengths, out, scale=scale
    )
