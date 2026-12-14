"""Fused CUDA KV-cache ops implementing :class:`ayaka.ops.kvcache.KVCacheOps`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.core.errors import BackendError
from ayaka.core.types import KVLayoutKind
from ayaka.ops.backends.cuda.kernels import reshape_and_cache
from ayaka.ops.backends.torch.kvcache import (
    copy_blocks as _torch_copy_blocks,
)
from ayaka.ops.backends.torch.kvcache import (
    gather as _torch_gather,
)
from ayaka.ops.backends.torch.kvcache import (
    require_buffers,
)
from ayaka.ops.backends.torch.kvcache import (
    zero_blocks as _torch_zero_blocks,
)
from ayaka.ops.kvcache import FP8_E4M3_CODEC

if TYPE_CHECKING:
    import torch

    from ayaka.ops.attention import AttentionMetadata
    from ayaka.ops.kvcache import KVBuffers

__all__ = [
    "copy_blocks",
    "gather",
    "layout",
    "store",
    "zero_blocks",
]


def layout() -> KVLayoutKind:
    return KVLayoutKind.NHD


def store(k: torch.Tensor, v: torch.Tensor, buffers: KVBuffers, meta: AttentionMetadata) -> None:
    op = "cuda.kvcache.store"
    require_buffers(op, buffers)
    if meta.block_size != buffers.block_size:
        raise BackendError(
            f"{op}: step block_size {meta.block_size} != cache block_size {buffers.block_size}",
            context={"op": op, "argument": "meta"},
        )
    reshape_and_cache(
        k,
        v,
        buffers.k,
        buffers.v,
        meta.slot_mapping,
        layout=buffers.layout,
        is_fp8=(buffers.codec == FP8_E4M3_CODEC),
        k_scale=buffers.k_scale,
        v_scale=buffers.v_scale,
    )


def gather(
    buffers: KVBuffers, block_ids: torch.Tensor, out_k: torch.Tensor, out_v: torch.Tensor
) -> None:
    _torch_gather(buffers, block_ids, out_k, out_v)


def copy_blocks(buffers: KVBuffers, src: torch.Tensor, dst: torch.Tensor) -> None:
    _torch_copy_blocks(buffers, src, dst)


def zero_blocks(buffers: KVBuffers, block_ids: torch.Tensor) -> None:
    _torch_zero_blocks(buffers, block_ids)
