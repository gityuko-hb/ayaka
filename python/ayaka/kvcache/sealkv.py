"""Torch reference format for compressed blocks of sixteen key or value vectors.

Each head record stores low-bit residual codes, sixteen half-precision scales,
a four-bit mean vector, its half-precision scale and zero padding to 16 bytes.
Keys and values may use different residual widths.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast

from ayaka.core.types import KVLayoutKind
from ayaka.kvcache._hadamard import walsh_hadamard_transform
from ayaka.utils.dtypes import COMPUTE_DTYPES, DType
from ayaka.utils.math_utils import div_ceil
from ayaka.utils.torch_utils import require_torch
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from torch import Tensor
    from torch import dtype as torch_dtype

__all__ = [
    "SEALKV_BLOCK_SIZE",
    "SEALKV_CODECS",
    "SEALKV_DEFAULT_SEED",
    "SEALKV_K2V2_CODEC",
    "SEALKV_K4V2_CODEC",
    "SEALKV_K4V4_CODEC",
    "SEALKV_SUPPORTED_HEAD_DIMS",
    "SealKVSpec",
    "sealkv_block_stride_bytes",
    "sealkv_codec_bits",
    "sealkv_record_bytes",
    "sealkv_seal_reference",
    "sealkv_unseal_reference",
]

SEALKV_BLOCK_SIZE: Final[int] = 16

SEALKV_SUPPORTED_HEAD_DIMS: Final[frozenset[int]] = frozenset({64, 128, 192, 256})

SEALKV_K4V4_CODEC: Final[str] = "sealkv_k4v4"

SEALKV_K4V2_CODEC: Final[str] = "sealkv_k4v2"

SEALKV_K2V2_CODEC: Final[str] = "sealkv_k2v2"

SEALKV_CODECS: Final[tuple[str, ...]] = (
    SEALKV_K4V4_CODEC,
    SEALKV_K4V2_CODEC,
    SEALKV_K2V2_CODEC,
)

SEALKV_DEFAULT_SEED: Final[int] = 0x5A17

_LM4_CENTROIDS: Final[tuple[float, ...]] = (
    -2.732593,
    -2.069017,
    -1.618049,
    -1.256235,
    -0.942343,
    -0.656757,
    -0.388052,
    -0.128397,
    0.128397,
    0.388052,
    0.656757,
    0.942343,
    1.256235,
    1.618049,
    2.069017,
    2.732593,
)
_LM4_THRESHOLDS: Final[tuple[float, ...]] = (
    0.2582245,
    0.5224045,
    0.7995500,
    1.0992890,
    1.4371420,
    1.8435330,
    2.4008050,
)
_LM2_CENTROIDS: Final[tuple[float, ...]] = (-1.5104176, -0.4527800, 0.4527800, 1.5104176)
_LM2_THRESHOLD: Final[float] = 0.9815988


def sealkv_codec_bits(codec: str) -> tuple[int, int]:
    """Return ``(k_bits, v_bits)`` for a SealKV codec identifier."""
    if codec == SEALKV_K4V4_CODEC:
        return (4, 4)
    if codec == SEALKV_K4V2_CODEC:
        return (4, 2)
    if codec == SEALKV_K2V2_CODEC:
        return (2, 2)
    raise ValueError(f"unknown SealKV codec {codec!r}; expected one of {list(SEALKV_CODECS)}")


def sealkv_record_bytes(head_dim: int, bits: int) -> int:
    """Return 16-byte-aligned bytes for one sealed ``(block, kv_head)`` record."""
    if head_dim not in SEALKV_SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim={head_dim} not in {sorted(SEALKV_SUPPORTED_HEAD_DIMS)}")
    if bits not in (2, 4):
        raise ValueError(f"bits must be 2 or 4, got {bits}")
    codes_bytes = SEALKV_BLOCK_SIZE * ((head_dim * bits) // 8)
    scales_bytes = SEALKV_BLOCK_SIZE * 2
    mean_codes_bytes = head_dim // 2
    mean_scale_bytes = 2
    raw_end = codes_bytes + scales_bytes + mean_codes_bytes + mean_scale_bytes
    return (raw_end + 15) & ~15


def sealkv_block_stride_bytes(num_kv_heads: int, head_dim: int, bits: int) -> int:
    """Contiguous byte size of one physical sealed block across all KV heads of a layer."""
    require_int(num_kv_heads, "num_kv_heads", minimum=1)
    return num_kv_heads * sealkv_record_bytes(head_dim, bits)


@dataclass(frozen=True, slots=True)
class SealKVSpec:
    """Geometry and compression policy for a SealKV block layout.

    Attributes:
        num_layers: Number of transformer layers sharing this spec.
        num_kv_heads: Number of KV heads per layer.
        head_dim: Head dimension in ``{64, 128, 192, 256}``.
        dtype: Compute dtype of raw Sink and Recent-Window blocks (BF16/FP16/FP32).
        layout: Layout of the raw hot pool (``NHD`` or ``HND``).
        codec: One of ``sealkv_k4v4``, ``sealkv_k4v2``, or ``sealkv_k2v2``.
        sink_blocks: Leading full blocks kept raw (default 8 = 128 tokens).
        window_blocks: Trailing blocks kept raw before sealing (default 16 = 256 tokens).
        seed: Deterministic Rademacher sign seed for RHT.
    """

    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype: DType
    layout: KVLayoutKind = KVLayoutKind.NHD
    codec: str = SEALKV_K4V2_CODEC
    sink_blocks: int = 8
    window_blocks: int = 16
    seed: int = SEALKV_DEFAULT_SEED

    def __post_init__(self) -> None:
        require_int(self.num_layers, "num_layers", minimum=1)
        require_int(self.num_kv_heads, "num_kv_heads", minimum=1)
        if self.head_dim not in SEALKV_SUPPORTED_HEAD_DIMS:
            raise ValueError(
                f"head_dim={self.head_dim} not in {sorted(SEALKV_SUPPORTED_HEAD_DIMS)}"
            )
        if not isinstance(cast("object", self.dtype), DType) or self.dtype not in COMPUTE_DTYPES:
            raise ValueError(f"dtype must be a compute DType, got {self.dtype!r}")
        if self.layout not in (KVLayoutKind.NHD, KVLayoutKind.HND):
            raise ValueError(f"layout must be NHD or HND, got {self.layout!r}")
        sealkv_codec_bits(self.codec)
        require_int(self.sink_blocks, "sink_blocks", minimum=0)
        require_int(self.window_blocks, "window_blocks", minimum=1)
        require_int(self.seed, "seed", minimum=0)

    @property
    def block_size(self) -> int:
        return SEALKV_BLOCK_SIZE

    @property
    def k_bits(self) -> int:
        return sealkv_codec_bits(self.codec)[0]

    @property
    def v_bits(self) -> int:
        return sealkv_codec_bits(self.codec)[1]

    @property
    def k_record_bytes(self) -> int:
        return sealkv_record_bytes(self.head_dim, self.k_bits)

    @property
    def v_record_bytes(self) -> int:
        return sealkv_record_bytes(self.head_dim, self.v_bits)

    def raw_bytes_per_block(self) -> int:
        """Bytes of one raw Sink/Window block across all layers (K + V)."""
        return self.dtype.nbytes(
            2 * self.num_layers * SEALKV_BLOCK_SIZE * self.num_kv_heads * self.head_dim
        )

    def sealed_bytes_per_block(self) -> int:
        """Bytes of one sealed Middle block across all layers (K + V)."""
        per_layer = self.num_kv_heads * (self.k_record_bytes + self.v_record_bytes)
        return self.num_layers * per_layer

    def compression_ratio_sealed(self) -> float:
        """Compression ratio of sealed middle blocks vs. raw storage dtype."""
        return self.raw_bytes_per_block() / self.sealed_bytes_per_block()

    def effective_bits_per_value(self, seq_len: int) -> float:
        """Whole-cache average bits per KV scalar including raw Sink and Recent Window."""
        require_int(seq_len, "seq_len", minimum=1)
        total_blocks = div_ceil(seq_len, SEALKV_BLOCK_SIZE)
        raw_blocks = min(total_blocks, self.sink_blocks + self.window_blocks)
        sealed_blocks = max(0, total_blocks - raw_blocks)
        total_bytes = (
            raw_blocks * self.raw_bytes_per_block() + sealed_blocks * self.sealed_bytes_per_block()
        )
        total_values = (
            2
            * self.num_layers
            * total_blocks
            * SEALKV_BLOCK_SIZE
            * self.num_kv_heads
            * self.head_dim
        )
        return (total_bytes * 8.0) / total_values


def _pairwise_mean_16_torch(x: Tensor) -> Tensor:
    """Bit-exact 4-stage pairwise FP32 mean across dim=-3 (size 16)."""
    pair_sums = x[..., 0::2, :, :] + x[..., 1::2, :, :]
    quartet_sums = pair_sums[..., 0::2, :, :] + pair_sums[..., 1::2, :, :]
    octet_sums = quartet_sums[..., 0::2, :, :] + quartet_sums[..., 1::2, :, :]
    return (octet_sums[..., 0, :, :] + octet_sums[..., 1, :, :]) * (1.0 / 16.0)


def _validate_signs(signs: Tensor, blocks: Tensor, head_dim: int) -> None:
    """Check one shared vector per reference call, outside the block loop."""
    torch = require_torch(capability="sealkv")
    if signs.shape != (head_dim,) or signs.dtype != torch.float32 or signs.device != blocks.device:
        raise ValueError(
            "signs must be a float32 vector on the block device with one entry per head dimension"
        )
    if not (signs.abs() == 1).all().item():
        raise ValueError("signs must contain only -1 or +1")


def sealkv_seal_reference(
    raw_blocks: Tensor,
    signs: Tensor,
    *,
    bits: int,
) -> Tensor:
    """Torch reference implementation of SealKV block sealing.

    Args:
        raw_blocks: ``[N, 16, num_kv_heads, head_dim]`` in BF16/FP16/FP32.
        signs: ``[head_dim]`` float32 Rademacher signs in ``{-1.0, +1.0}``.
        bits: ``4`` or ``2``.

    Returns:
        Packed ``uint8`` tensor of shape ``[N, num_kv_heads, sealkv_record_bytes(D, bits)]``.
    """
    torch = require_torch(capability="sealkv")

    num_blocks, blk_size, num_kv_heads, head_dim = raw_blocks.shape
    if blk_size != SEALKV_BLOCK_SIZE:
        raise ValueError(f"SealKV requires block_size={SEALKV_BLOCK_SIZE}, got {blk_size}")
    rec_bytes = sealkv_record_bytes(head_dim, bits)
    _validate_signs(signs, raw_blocks, head_dim)
    if raw_blocks.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("raw blocks must use a floating-point compute dtype")
    device = raw_blocks.device

    rotated = walsh_hadamard_transform(raw_blocks.float() * signs.float())  # [N, 16, H, D]

    block_mean = _pairwise_mean_16_torch(rotated)  # [N, H, D]
    amax = block_mean.abs().amax(dim=-1, keepdim=True)  # [N, H, 1]
    mean_magnitude = torch.where(
        amax > 0.0, (amax / 7.0).clamp(max=65504.0), torch.zeros_like(amax)
    )
    stored_mean_scale = mean_magnitude.to(torch.float16)
    mean_scale = stored_mean_scale.float()
    inverse_mean_scale = torch.where(
        mean_scale > 0.0, 1.0 / mean_scale.clamp(min=1e-7), torch.zeros_like(mean_scale)
    )
    quantized_mean = torch.where(
        mean_scale > 0.0,
        torch.round(block_mean * inverse_mean_scale).clamp(-7.0, 7.0),
        torch.zeros_like(block_mean),
    )
    mean_codes = (quantized_mean.to(torch.int32) + 8).to(torch.uint8)  # [N, H, D]
    restored_mean = mean_scale * (mean_codes.float() - 8.0)  # [N, H, D]

    residual = rotated - restored_mean.unsqueeze(1)  # [N, 16, H, D]
    residual_rms = torch.sqrt((residual * residual).mean(dim=-1, keepdim=True))  # [N, 16, H, 1]
    scale_values = torch.where(
        residual_rms > 0.0, residual_rms.clamp(max=65504.0), torch.zeros_like(residual_rms)
    )
    stored_scales = scale_values.to(torch.float16)
    residual_scale = stored_scales.float()
    inverse_residual_scale = torch.where(
        residual_scale > 0.0, 1.0 / residual_scale.clamp(min=1e-7), torch.zeros_like(residual_scale)
    )
    normalized = residual * inverse_residual_scale  # [N, 16, H, D]

    # Transpose to [N, H, 16, D] for per-head record packing
    normalized_heads = normalized.permute(0, 2, 1, 3).contiguous()
    head_scales = stored_scales.squeeze(-1).permute(0, 2, 1).contiguous()  # [N, H, 16]

    out = torch.zeros((num_blocks, num_kv_heads, rec_bytes), dtype=torch.uint8, device=device)
    codes_len = SEALKV_BLOCK_SIZE * ((head_dim * bits) // 8)
    scales_off = codes_len
    mean_codes_off = scales_off + SEALKV_BLOCK_SIZE * 2
    mean_scale_off = mean_codes_off + (head_dim // 2)

    if bits == 4:
        absolute = normalized_heads.abs()
        magnitude = torch.zeros_like(absolute, dtype=torch.int32)
        for thresh in _LM4_THRESHOLDS:
            magnitude = magnitude + (absolute >= thresh).to(torch.int32)
        codes = torch.where(normalized_heads >= 0.0, 8 + magnitude, 7 - magnitude).to(torch.uint8)
        packed = (codes[..., 0::2] & 0x0F) | ((codes[..., 1::2] & 0x0F) << 4)
    else:
        absolute = normalized_heads.abs()
        magnitude = (absolute >= _LM2_THRESHOLD).to(torch.int32)
        codes = torch.where(normalized_heads >= 0.0, 2 + magnitude, 1 - magnitude).to(torch.uint8)
        packed = (
            (codes[..., 0::4] & 0x03)
            | ((codes[..., 1::4] & 0x03) << 2)
            | ((codes[..., 2::4] & 0x03) << 4)
            | ((codes[..., 3::4] & 0x03) << 6)
        )

    out[..., :codes_len].copy_(packed.reshape(num_blocks, num_kv_heads, codes_len))
    out[..., scales_off : scales_off + SEALKV_BLOCK_SIZE * 2].copy_(
        head_scales.view(torch.uint8).reshape(num_blocks, num_kv_heads, SEALKV_BLOCK_SIZE * 2)
    )
    packed_mean = (mean_codes[..., 0::2] & 0x0F) | ((mean_codes[..., 1::2] & 0x0F) << 4)
    out[..., mean_codes_off : mean_codes_off + head_dim // 2].copy_(packed_mean)
    out[..., mean_scale_off : mean_scale_off + 2].copy_(
        stored_mean_scale.view(torch.uint8).reshape(num_blocks, num_kv_heads, 2)
    )
    return out


def sealkv_unseal_reference(
    sealed_blocks: Tensor,
    signs: Tensor,
    *,
    head_dim: int,
    bits: int,
    dtype: torch_dtype,
) -> Tensor:
    """Torch reference implementation of SealKV block unsealing.

    Returns ``[N, 16, num_kv_heads, head_dim]`` in ``dtype``.
    """
    torch = require_torch(capability="sealkv")

    num_blocks, num_kv_heads, record_bytes = sealed_blocks.shape
    if record_bytes != sealkv_record_bytes(head_dim, bits) or sealed_blocks.dtype != torch.uint8:
        raise ValueError("expected a packed uint8 record of the configured width")
    _validate_signs(signs, sealed_blocks, head_dim)
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("output must use a floating-point compute dtype")
    device = sealed_blocks.device
    row_bytes = (head_dim * bits) // 8
    codes_len = SEALKV_BLOCK_SIZE * row_bytes
    scales_off = codes_len
    mean_codes_off = scales_off + SEALKV_BLOCK_SIZE * 2
    mean_scale_off = mean_codes_off + (head_dim // 2)

    raw_codes = sealed_blocks[..., :codes_len].reshape(
        num_blocks, num_kv_heads, SEALKV_BLOCK_SIZE, row_bytes
    )
    residual_scale = (
        sealed_blocks[..., scales_off : scales_off + SEALKV_BLOCK_SIZE * 2]
        .contiguous()
        .view(torch.float16)
        .reshape(num_blocks, num_kv_heads, SEALKV_BLOCK_SIZE, 1)
        .float()
    )
    mean_codes = sealed_blocks[..., mean_codes_off : mean_codes_off + head_dim // 2]
    mean_scale = (
        sealed_blocks[..., mean_scale_off : mean_scale_off + 2]
        .contiguous()
        .view(torch.float16)
        .reshape(num_blocks, num_kv_heads, 1)
        .float()
    )

    mu_lo = (mean_codes & 0x0F).to(torch.int32) - 8
    mu_hi = ((mean_codes >> 4) & 0x0F).to(torch.int32) - 8
    restored_mean = (
        torch.stack((mu_lo, mu_hi), dim=-1).flatten(-2).float() * mean_scale
    )  # [N, H, D]

    if bits == 4:
        centroids = torch.tensor(_LM4_CENTROIDS, dtype=torch.float32, device=device)
        lo = (raw_codes & 0x0F).long()
        hi = ((raw_codes >> 4) & 0x0F).long()
        indices = torch.stack((lo, hi), dim=-1).flatten(-2)
        residuals = centroids[indices]
    else:
        centroids = torch.tensor(_LM2_CENTROIDS, dtype=torch.float32, device=device)
        first_code = (raw_codes & 0x03).long()
        second_code = ((raw_codes >> 2) & 0x03).long()
        third_code = ((raw_codes >> 4) & 0x03).long()
        fourth_code = ((raw_codes >> 6) & 0x03).long()
        indices = torch.stack((first_code, second_code, third_code, fourth_code), dim=-1).flatten(
            -2
        )
        residuals = centroids[indices]

    rotated = residual_scale * residuals + restored_mean.unsqueeze(2)  # [N, H, 16, D]
    restored = walsh_hadamard_transform(rotated) * signs.float()
    return restored.permute(0, 2, 1, 3).contiguous().to(dtype)
