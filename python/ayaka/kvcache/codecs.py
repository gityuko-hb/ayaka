"""Host-RAM KV compression codecs: Raw, per-vector FP8, and orthonormal WHT-INT4.

All codecs implement the :class:`HostCodec` protocol and store each tensor pair in
contiguous host buffers so offloading and promoting a block stay single-DMA friendly.
Torch is imported lazily when tensors are allocated or transformed, never at module
import time.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final, Protocol, cast, runtime_checkable

from ayaka.core.types import KVLayoutKind
from ayaka.kvcache.storage.spec import KVSpec, LatentKVSpec
from ayaka.utils.torch_memory import empty_host_tensor
from ayaka.utils.torch_utils import require_torch
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "WHT_INT4_SUPPORTED_HEAD_DIMS",
    "Fp8HostCodec",
    "HostCodec",
    "RawHostCodec",
    "WhtInt4HostCodec",
    "resolve_host_codec",
]

#: Supported ``head_dim`` values for :class:`WhtInt4HostCodec`.
WHT_INT4_SUPPORTED_HEAD_DIMS: Final[frozenset[int]] = frozenset({64, 128, 192, 256, 320})

_FP8_E4M3_MAX: Final[float] = 448.0
_INT4_MAX: Final[float] = 7.0
_SCALE_BYTES: Final[int] = 4


@runtime_checkable
class HostCodec(Protocol):
    """Contract for encoding and decoding KV blocks stored in host RAM."""

    @property
    def name(self) -> str:
        """Stable codec identifier (e.g. ``"raw"``, ``"fp8"``, ``"wht_int4"``)."""
        ...

    def supports(self, spec: KVSpec | LatentKVSpec) -> bool:
        """Whether this codec can encode/decode blocks described by ``spec``."""
        ...

    def encoded_block_bytes(self, spec: KVSpec | LatentKVSpec) -> int:
        """Total host-RAM bytes required to store one encoded block for ``spec``."""
        ...

    def alloc_host_pair(
        self,
        spec: KVSpec | LatentKVSpec,
        capacity_blocks: int,
        *,
        pinned: bool,
        allow_pageable: bool,
    ) -> tuple[Tensor, Tensor, bool]:
        """Allocate ``(first_buf, second_buf, is_pinned)`` host backing buffers."""
        ...

    def encode_into(self, k_src: Tensor, v_src: Tensor, k_dst: Tensor, v_dst: Tensor) -> None:
        """Encode one block pair ``(k_src, v_src)`` into host slots ``(k_dst, v_dst)``."""
        ...

    def decode_into(self, k_src: Tensor, v_src: Tensor, k_dst: Tensor, v_dst: Tensor) -> None:
        """Decode one host block pair ``(k_src, v_src)`` into device slots ``(k_dst, v_dst)``."""
        ...


def _leading_shapes(
    spec: KVSpec | LatentKVSpec, capacity_blocks: int
) -> tuple[tuple[int, ...], int, tuple[int, ...], int]:
    """Return ``(first_leading, first_dim, second_leading, second_dim)`` for ``spec``."""
    cap = require_int(capacity_blocks, "capacity_blocks", minimum=1)
    if isinstance(spec, KVSpec):
        if spec.layout is KVLayoutKind.NHD:
            lead = (cap, spec.num_layers, spec.block_size, spec.num_kv_heads)
        else:
            lead = (cap, spec.num_layers, spec.num_kv_heads, spec.block_size)
        return lead, spec.head_dim, lead, spec.head_dim
    lead = (cap, spec.num_layers, spec.block_size)
    return lead, spec.kv_lora_rank, lead, spec.qk_rope_head_dim


class RawHostCodec:
    """Lossless raw host storage matching ``spec.storage_dtype``."""

    @property
    def name(self) -> str:
        return "raw"

    def supports(self, spec: KVSpec | LatentKVSpec) -> bool:
        return isinstance(cast("object", spec), (KVSpec, LatentKVSpec))

    def encoded_block_bytes(self, spec: KVSpec | LatentKVSpec) -> int:
        if not self.supports(spec):
            raise ValueError(f"RawHostCodec does not support {type(spec).__name__}")
        return spec.bytes_per_block()

    def alloc_host_pair(
        self,
        spec: KVSpec | LatentKVSpec,
        capacity_blocks: int,
        *,
        pinned: bool,
        allow_pageable: bool,
    ) -> tuple[Tensor, Tensor, bool]:
        if not self.supports(spec):
            raise ValueError(f"RawHostCodec does not support {type(spec).__name__}")
        lead_a, dim_a, lead_b, dim_b = _leading_shapes(spec, capacity_blocks)
        dtype = spec.storage_dtype.torch_dtype
        buf_a, pin_a = empty_host_tensor(
            (*lead_a, dim_a), dtype, pinned=pinned, allow_pageable=allow_pageable
        )
        buf_b, pin_b = empty_host_tensor(
            (*lead_b, dim_b), dtype, pinned=pinned, allow_pageable=allow_pageable
        )
        return buf_a, buf_b, (pin_a and pin_b)

    def encode_into(self, k_src: Tensor, v_src: Tensor, k_dst: Tensor, v_dst: Tensor) -> None:
        nb_k = k_src.device.type == "cuda" and k_dst.is_pinned()
        nb_v = v_src.device.type == "cuda" and v_dst.is_pinned()
        k_dst.copy_(k_src, non_blocking=nb_k)
        v_dst.copy_(v_src, non_blocking=nb_v)

    def decode_into(self, k_src: Tensor, v_src: Tensor, k_dst: Tensor, v_dst: Tensor) -> None:
        nb_k = k_dst.device.type == "cuda" and k_src.is_pinned()
        nb_v = v_dst.device.type == "cuda" and v_src.is_pinned()
        k_dst.copy_(k_src, non_blocking=nb_k)
        v_dst.copy_(v_src, non_blocking=nb_v)


class Fp8HostCodec:
    """Per-vector ``float8_e4m3fn`` + FP32 scale host codec for KV and LatentKV groups."""

    @property
    def name(self) -> str:
        return "fp8"

    def supports(self, spec: KVSpec | LatentKVSpec) -> bool:
        return isinstance(cast("object", spec), (KVSpec, LatentKVSpec))

    def encoded_block_bytes(self, spec: KVSpec | LatentKVSpec) -> int:
        if not self.supports(spec):
            raise ValueError(f"Fp8HostCodec does not support {type(spec).__name__}")
        if isinstance(spec, KVSpec):
            vectors = 2 * spec.num_layers * spec.block_size * spec.num_kv_heads
            return vectors * (spec.head_dim + _SCALE_BYTES)
        vectors = spec.num_layers * spec.block_size
        return vectors * (
            (spec.kv_lora_rank + _SCALE_BYTES) + (spec.qk_rope_head_dim + _SCALE_BYTES)
        )

    def alloc_host_pair(
        self,
        spec: KVSpec | LatentKVSpec,
        capacity_blocks: int,
        *,
        pinned: bool,
        allow_pageable: bool,
    ) -> tuple[Tensor, Tensor, bool]:
        if not self.supports(spec):
            raise ValueError(f"Fp8HostCodec does not support {type(spec).__name__}")
        torch = require_torch(capability="host_kv_codec")
        lead_a, dim_a, lead_b, dim_b = _leading_shapes(spec, capacity_blocks)
        buf_a, pin_a = empty_host_tensor(
            (*lead_a, dim_a + _SCALE_BYTES),
            torch.uint8,
            pinned=pinned,
            allow_pageable=allow_pageable,
        )
        buf_b, pin_b = empty_host_tensor(
            (*lead_b, dim_b + _SCALE_BYTES),
            torch.uint8,
            pinned=pinned,
            allow_pageable=allow_pageable,
        )
        return buf_a, buf_b, (pin_a and pin_b)

    def _encode_one(self, src: Tensor, dst: Tensor) -> None:
        torch = require_torch(capability="host_kv_codec")
        dim = int(src.shape[-1])
        x = src.to(torch.float32)
        amax = x.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(amax > 0.0, amax / _FP8_E4M3_MAX, torch.ones_like(amax))
        q = (x / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        packed = torch.empty(
            (*src.shape[:-1], dim + _SCALE_BYTES), dtype=torch.uint8, device=src.device
        )
        packed[..., :dim].copy_(q.view(torch.uint8))
        packed[..., dim:].copy_(scale.contiguous().view(torch.uint8))
        dst.copy_(packed, non_blocking=(src.device.type == "cuda" and dst.is_pinned()))

    def _decode_one(self, src: Tensor, dst: Tensor) -> None:
        torch = require_torch(capability="host_kv_codec")
        dim = int(dst.shape[-1])
        staged = src.to(dst.device, non_blocking=(dst.device.type == "cuda" and src.is_pinned()))
        q = staged[..., :dim].contiguous().view(torch.float8_e4m3fn).to(torch.float32)
        scale = staged[..., dim:].contiguous().view(torch.float32)
        dst.copy_((q * scale).to(dst.dtype))

    def encode_into(self, k_src: Tensor, v_src: Tensor, k_dst: Tensor, v_dst: Tensor) -> None:
        self._encode_one(k_src, k_dst)
        self._encode_one(v_src, v_dst)

    def decode_into(self, k_src: Tensor, v_src: Tensor, k_dst: Tensor, v_dst: Tensor) -> None:
        self._decode_one(k_src, k_dst)
        self._decode_one(v_src, v_dst)


def _wht_block_size(head_dim: int) -> int:
    """Largest power-of-two factor of ``head_dim`` (64 for 64/192/320, 128 for 128, 256 for 256)."""
    return head_dim & -head_dim


def _fwht_last_dim(x: Tensor) -> Tensor:
    """Apply an orthonormal Sylvester Walsh-Hadamard transform along the last dimension.

    For non-power-of-two supported widths (192 = 3*64, 320 = 5*64), applies a block-diagonal
    orthonormal ``H_64`` across chunks, preserving exact orthonormality ``H @ H.T == I``.
    """
    dim = int(x.shape[-1])
    block = _wht_block_size(dim)
    orig_shape = x.shape
    y = x.reshape(*orig_shape[:-1], dim // block, block)
    stride = 1
    while stride < block:
        y = y.reshape(*y.shape[:-1], block // (2 * stride), 2, stride)
        left = y[..., 0, :]
        right = y[..., 1, :]
        y = left.new_empty(y.shape)
        y[..., 0, :] = left + right
        y[..., 1, :] = left - right
        y = y.reshape(*orig_shape[:-1], dim // block, block)
        stride *= 2
    y = y * (1.0 / math.sqrt(block))
    return y.reshape(orig_shape)


def _rademacher_signs(head_dim: int, seed: int, device: object) -> Tensor:
    """Deterministic ``{+1, -1}`` Rademacher diagonal vector for randomized WHT."""
    torch = require_torch(capability="host_kv_codec")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed ^ (head_dim * 0x9E3779B1))
    bits = torch.randint(0, 2, (head_dim,), generator=gen, dtype=torch.int8)
    signs = bits.to(torch.float32) * 2.0 - 1.0
    return signs.to(device=device)


class WhtInt4HostCodec:
    """Orthonormal randomized Walsh-Hadamard + symmetric INT4 host codec for GQA/MHA ``KVSpec``.

    Packs each rotated vector into ``D // 2`` bytes of symmetric 4-bit codes in ``[-7, +7]``
    plus 4 bytes of FP32 scale (``D // 2 + 4`` bytes/vector). Explicitly rejects
    :class:`LatentKVSpec` and unsupported head dimensions.
    """

    def __init__(self, *, seed: int = 0x5A17) -> None:
        self._seed = require_int(seed, "seed", minimum=0)
        self._signs_cache: dict[tuple[int, str], Tensor] = {}

    @property
    def name(self) -> str:
        return "wht_int4"

    @property
    def seed(self) -> int:
        """Deterministic seed for the Rademacher sign diagonal."""
        return self._seed

    def supports(self, spec: KVSpec | LatentKVSpec) -> bool:
        return isinstance(spec, KVSpec) and spec.head_dim in WHT_INT4_SUPPORTED_HEAD_DIMS

    def encoded_block_bytes(self, spec: KVSpec | LatentKVSpec) -> int:
        if not isinstance(spec, KVSpec) or spec.head_dim not in WHT_INT4_SUPPORTED_HEAD_DIMS:
            raise ValueError(
                "WhtInt4HostCodec supports only KVSpec with head_dim in "
                f"{sorted(WHT_INT4_SUPPORTED_HEAD_DIMS)}"
            )
        vectors = 2 * spec.num_layers * spec.block_size * spec.num_kv_heads
        return vectors * (spec.head_dim // 2 + _SCALE_BYTES)

    def alloc_host_pair(
        self,
        spec: KVSpec | LatentKVSpec,
        capacity_blocks: int,
        *,
        pinned: bool,
        allow_pageable: bool,
    ) -> tuple[Tensor, Tensor, bool]:
        if not self.supports(spec):
            raise ValueError(
                "WhtInt4HostCodec supports only KVSpec with head_dim in "
                f"{sorted(WHT_INT4_SUPPORTED_HEAD_DIMS)}"
            )
        torch = require_torch(capability="host_kv_codec")
        lead_a, dim_a, lead_b, dim_b = _leading_shapes(spec, capacity_blocks)
        buf_a, pin_a = empty_host_tensor(
            (*lead_a, dim_a // 2 + _SCALE_BYTES),
            torch.uint8,
            pinned=pinned,
            allow_pageable=allow_pageable,
        )
        buf_b, pin_b = empty_host_tensor(
            (*lead_b, dim_b // 2 + _SCALE_BYTES),
            torch.uint8,
            pinned=pinned,
            allow_pageable=allow_pageable,
        )
        return buf_a, buf_b, (pin_a and pin_b)

    def signs_for(self, head_dim: int, device: object) -> Tensor:
        """Return cached Rademacher sign vector ``s in {-1, +1}^head_dim`` on ``device``."""
        if head_dim not in WHT_INT4_SUPPORTED_HEAD_DIMS:
            raise ValueError(
                f"head_dim={head_dim} is not in {sorted(WHT_INT4_SUPPORTED_HEAD_DIMS)}"
            )
        key = (head_dim, str(device))
        cached = self._signs_cache.get(key)
        if cached is None:
            cached = _rademacher_signs(head_dim, self._seed, device)
            self._signs_cache[key] = cached
        return cached

    def _encode_one(self, src: Tensor, dst: Tensor) -> None:
        torch = require_torch(capability="host_kv_codec")
        dim = int(src.shape[-1])
        if dim not in WHT_INT4_SUPPORTED_HEAD_DIMS:
            raise ValueError(f"WhtInt4HostCodec unsupported head_dim={dim}")
        signs = self.signs_for(dim, src.device)
        rotated = _fwht_last_dim(src.to(torch.float32) * signs)
        amax = rotated.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(amax > 0.0, amax / _INT4_MAX, torch.ones_like(amax))
        q = torch.round(rotated / scale).clamp(-_INT4_MAX, _INT4_MAX).to(torch.int8)
        u = (q + 8).to(torch.uint8)
        packed_codes = (u[..., 0::2] & 0x0F) | ((u[..., 1::2] & 0x0F) << 4)
        half = dim // 2
        packed = torch.empty(
            (*src.shape[:-1], half + _SCALE_BYTES), dtype=torch.uint8, device=src.device
        )
        packed[..., :half].copy_(packed_codes)
        packed[..., half:].copy_(scale.contiguous().view(torch.uint8))
        dst.copy_(packed, non_blocking=(src.device.type == "cuda" and dst.is_pinned()))

    def _decode_one(self, src: Tensor, dst: Tensor) -> None:
        torch = require_torch(capability="host_kv_codec")
        dim = int(dst.shape[-1])
        if dim not in WHT_INT4_SUPPORTED_HEAD_DIMS:
            raise ValueError(f"WhtInt4HostCodec unsupported head_dim={dim}")
        half = dim // 2
        staged = src.to(dst.device, non_blocking=(dst.device.type == "cuda" and src.is_pinned()))
        codes = staged[..., :half]
        lo = (codes & 0x0F).to(torch.int8) - 8
        hi = ((codes >> 4) & 0x0F).to(torch.int8) - 8
        q = torch.stack((lo, hi), dim=-1).flatten(-2).to(torch.float32)
        scale = staged[..., half:].contiguous().view(torch.float32)
        rotated = q * scale
        signs = self.signs_for(dim, dst.device)
        restored = _fwht_last_dim(rotated) * signs
        dst.copy_(restored.to(dst.dtype))

    def encode_into(self, k_src: Tensor, v_src: Tensor, k_dst: Tensor, v_dst: Tensor) -> None:
        self._encode_one(k_src, k_dst)
        self._encode_one(v_src, v_dst)

    def decode_into(self, k_src: Tensor, v_src: Tensor, k_dst: Tensor, v_dst: Tensor) -> None:
        self._decode_one(k_src, k_dst)
        self._decode_one(v_src, v_dst)


def resolve_host_codec(codec: HostCodec | str | None) -> HostCodec:
    """Resolve a codec name or instance into a :class:`HostCodec` (default ``RawHostCodec``)."""
    if codec is None:
        return RawHostCodec()
    if isinstance(codec, HostCodec):
        return codec
    if codec == "raw":
        return RawHostCodec()
    if codec == "fp8":
        return Fp8HostCodec()
    if codec == "wht_int4":
        return WhtInt4HostCodec()
    raise ValueError(f"unknown host codec {codec!r}; expected one of 'raw', 'fp8', 'wht_int4'")
