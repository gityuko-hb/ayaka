"""Universal-SM VRAM-resident SealKV codec, fused decode attention, and RDMA slab staging.

Implements low-bit (<=4-bit) KV-cache compression directly on VRAM with zero uncompressed KV
materialized in SMEM or HBM during decode:

- **Orthonormal RHT**: Warp-level Sylvester Walsh-Hadamard transform with deterministic
  Rademacher signs (``seed = 0x5A17``), preserving inner products and output linearity.
- **Deterministic Pairwise FP32 BMS**: Exact 4-stage binary reduction across ``block_size = 16``
  completed tokens in rotated space, quantized to INT4 offset-binary + FP16 scale. Because the
  mean record depends strictly on the 16 completed tokens of its block, sealed blocks are
  100% compatible with block-level prefix caching (distinguishing Sink vs. Sealed blocks via
  :func:`~ayaka.kvcache.prefix.hashing.sealkv_block_aux`).
- **Gaussian-Optimal Lloyd-Max 4-bit / 2-bit**: Per-token population ``std`` normalization
  (QK-norm independent) quantized onto optimal N(0, 1) Lloyd-Max centroids decoded via warp
  register shuffles (0 bytes SMEM LUT, universal across SM 80/86/89/90).
- **MFlashKV-style RDMA / NVMe-oF Slab Layout**: Self-contained, 16-byte-aligned per-head records
  packed on GPU into page-aligned (default 4 KiB) contiguous slabs for zero-CPU GPUDirect RDMA.

Importing this module does not import torch.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, NamedTuple, cast

from ayaka.core.types import KVLayoutKind
from ayaka.kvcache._hadamard import walsh_hadamard_transform
from ayaka.kvcache._pairs import FREE16, OCTANT32, decode_pairs, encode_pairs, pair_table
from ayaka.utils.dtypes import COMPUTE_DTYPES, DType
from ayaka.utils.math_utils import div_ceil
from ayaka.utils.torch_utils import require_torch, resolve_device
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from ayaka.kvcache.lookahead_index import LookaheadCentroidIndex
    from ayaka.kvcache.storage.pool import KVPool
    from ayaka.kvcache.storage.spec import KVGroup, KVSpec

__all__ = [
    "SEALKV_BLOCK_SIZE",
    "SEALKV_CODECS",
    "SEALKV_DEFAULT_SEED",
    "SEALKV_K2V2_CODEC",
    "SEALKV_K4V2_CODEC",
    "SEALKV_K4V4_CODEC",
    "SEALKV_RDMA_PAGE_ALIGN",
    "SEALKV_SUPERPAGE_FOOTER_BYTES",
    "SEALKV_SUPERPAGE_MAGIC",
    "SEALKV_SUPPORTED_HEAD_DIMS",
    "SEALKV_V2_K4V2_CODEC",
    "RdmaSlabDescriptor",
    "SealKVBuffers",
    "SealKVPool",
    "SealKVSpec",
    "SealKVUnsealPlan",
    "SuperPageV2Descriptor",
    "sealkv_block_stride_bytes",
    "sealkv_codec_bits",
    "sealkv_cold_smem_attention",
    "sealkv_cold_smem_attention_v2",
    "sealkv_decode_reference",
    "sealkv_fixed_device_bytes",
    "sealkv_plain_pool_blocks",
    "sealkv_ragged_reference",
    "sealkv_raw_ring_blocks",
    "sealkv_rdma_aligned_stride",
    "sealkv_record_bytes",
    "sealkv_seal_reference",
    "sealkv_superpage_bytes",
    "sealkv_superpage_payload_bytes",
    "sealkv_unseal_reference",
]

#: Fixed block size required for SealKV BMS pairwise reduction (16 tokens/block).
SEALKV_BLOCK_SIZE: Final[int] = 16

#: Head dimensions supported by the fused SealKV CUDA and reference kernels.
SEALKV_SUPPORTED_HEAD_DIMS: Final[frozenset[int]] = frozenset({64, 128, 192, 256})

#: 4-bit Key / 4-bit Value VRAM SealKV codec (~4.44 bit/val sealed, ~3.6x vs BF16).
SEALKV_K4V4_CODEC: Final[str] = "sealkv_k4v4"

#: 4-bit Key / 2-bit Value VRAM SealKV codec (~3.44 bit/val sealed, ~4.65x vs BF16).
SEALKV_K4V2_CODEC: Final[str] = "sealkv_k4v2"

#: 2-bit Key / 2-bit Value VRAM SealKV codec (~2.44 bit/val sealed, ~6.56x vs BF16).
SEALKV_K2V2_CODEC: Final[str] = "sealkv_k2v2"

#: Opt-in 2D-paired 4-bit Key / 2-bit Value VRAM SealKV codec (same record width as K4V2).
SEALKV_V2_K4V2_CODEC: Final[str] = "sealkv_v2_k4v2"

#: All supported VRAM SealKV codec identifiers.
SEALKV_CODECS: Final[tuple[str, ...]] = (
    SEALKV_K4V4_CODEC,
    SEALKV_K4V2_CODEC,
    SEALKV_K2V2_CODEC,
    SEALKV_V2_K4V2_CODEC,
)

#: Default deterministic Rademacher sign seed matching ``WhtInt4HostCodec``.
SEALKV_DEFAULT_SEED: Final[int] = 0x5A17

#: Default RDMA / NVMe-oF page alignment in bytes (4 KiB, MFlashKV-compatible).
SEALKV_RDMA_PAGE_ALIGN: Final[int] = 4096

#: FlashCore v2 SuperPageV2 tail integrity footer size in bytes.
SEALKV_SUPERPAGE_FOOTER_BYTES: Final[int] = 32

#: FlashCore v2 SuperPageV2 tail footer magic bytes ("AYSP").
SEALKV_SUPERPAGE_MAGIC: Final[bytes] = b"AYSP"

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
    if codec in (SEALKV_K4V2_CODEC, SEALKV_V2_K4V2_CODEC):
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


def sealkv_rdma_aligned_stride(
    block_stride_bytes: int, align_bytes: int = SEALKV_RDMA_PAGE_ALIGN
) -> int:
    """Round ``block_stride_bytes`` up to a multiple of ``align_bytes`` for RDMA / NVMe-oF."""
    require_int(block_stride_bytes, "block_stride_bytes", minimum=1)
    require_int(align_bytes, "align_bytes", minimum=16)
    return div_ceil(block_stride_bytes, align_bytes) * align_bytes


def sealkv_superpage_payload_bytes(
    num_kv_heads: int, head_dim: int, k_bits: int, v_bits: int
) -> int:
    """Interleaved K+V payload bytes of one SuperPageV2 block across all KV heads."""
    require_int(num_kv_heads, "num_kv_heads", minimum=1)
    return num_kv_heads * (
        sealkv_record_bytes(head_dim, k_bits) + sealkv_record_bytes(head_dim, v_bits)
    )


def sealkv_superpage_bytes(
    num_kv_heads: int,
    head_dim: int,
    k_bits: int,
    v_bits: int,
    *,
    align_bytes: int = SEALKV_RDMA_PAGE_ALIGN,
) -> int:
    """4 KiB-aligned SuperPageV2 byte size (interleaved K+V at offset 0 + 32B tail footer)."""
    payload = sealkv_superpage_payload_bytes(num_kv_heads, head_dim, k_bits, v_bits)
    return sealkv_rdma_aligned_stride(payload + SEALKV_SUPERPAGE_FOOTER_BYTES, align_bytes)


@dataclass(frozen=True, slots=True)
class SuperPageV2Descriptor:
    """Descriptor for a contiguous 4 KiB-aligned interleaved K+V SuperPageV2 slab."""

    layer_id: int
    codec: str
    k_bits: int
    v_bits: int
    block_ids: tuple[int, ...]
    k_rec_bytes: int
    v_rec_bytes: int
    payload_bytes: int
    superpage_bytes: int
    fingerprint: str


@dataclass(frozen=True, slots=True)
class SealKVSpec:
    """Geometry and compression policy for a VRAM-resident SealKV pool.

    Attributes:
        num_layers: Number of transformer layers sharing this spec.
        num_kv_heads: Number of KV heads per layer.
        head_dim: Head dimension in ``{64, 128, 192, 256}``.
        dtype: Compute dtype of raw Sink and Recent-Window blocks (BF16/FP16/FP32).
        layout: Layout of the raw hot pool (``NHD`` or ``HND``).
        codec: One of ``sealkv_k4v4``, ``sealkv_k4v2``, ``sealkv_k2v2``, or ``sealkv_v2_k4v2``.
        sink_blocks: Leading full blocks kept raw (default 8 = 128 tokens).
        window_blocks: Trailing blocks kept raw before sealing (default 16 = 256 tokens).
        seed: Deterministic Rademacher sign seed for RHT.
        rdma_align_bytes: Slab alignment for GPUDirect RDMA / NVMe-oF transfers.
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
    rdma_align_bytes: int = SEALKV_RDMA_PAGE_ALIGN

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
        require_int(self.rdma_align_bytes, "rdma_align_bytes", minimum=16)

    @classmethod
    def from_kv_spec(
        cls,
        spec: KVSpec,
        *,
        sink_blocks: int = 8,
        window_blocks: int = 16,
        seed: int = SEALKV_DEFAULT_SEED,
        rdma_align_bytes: int = SEALKV_RDMA_PAGE_ALIGN,
    ) -> SealKVSpec:
        """Build a :class:`SealKVSpec` matching the geometry and codec of a :class:`KVSpec`."""
        return cls(
            num_layers=spec.num_layers,
            num_kv_heads=spec.num_kv_heads,
            head_dim=spec.head_dim,
            dtype=spec.dtype,
            layout=spec.layout,
            codec=spec.codec,
            sink_blocks=sink_blocks,
            window_blocks=window_blocks,
            seed=seed,
            rdma_align_bytes=rdma_align_bytes,
        )

    @property
    def paired(self) -> bool:
        return self.codec == SEALKV_V2_K4V2_CODEC

    def native_format(self, bits: int) -> int:
        """The C ABI uses tags 104/102 to disambiguate equal-width payloads."""
        return bits + 100 if self.paired else bits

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


def sealkv_raw_ring_blocks(
    spec: SealKVSpec,
    max_running: int,
    chunk_tokens: int = 0,
) -> int:
    """Raw BF16/FP16 ring block capacity for active Sink, Window, and in-flight prefill chunk.

    Each running sequence retains up to ``sink_blocks + window_blocks`` raw blocks plus a
    2-block working margin; adding ``div_ceil(chunk_tokens, 16)`` guarantees any chunked
    prefill step (even for 8K-256K prompts) fits before post-chunk sealing reclaims raw blocks.
    """
    require_int(max_running, "max_running", minimum=1)
    require_int(chunk_tokens, "chunk_tokens", minimum=0)
    per_seq = spec.sink_blocks + spec.window_blocks + 2
    chunk_blocks = div_ceil(chunk_tokens, SEALKV_BLOCK_SIZE) if chunk_tokens > 0 else 0
    return max(2, per_seq * max_running + chunk_blocks)


def sealkv_plain_pool_blocks(chunk_tokens: int) -> int:
    """Minimal plain KVPool block count needed for startup dummy prefill measurement."""
    require_int(chunk_tokens, "chunk_tokens", minimum=1)
    return max(2, 1 + div_ceil(chunk_tokens, SEALKV_BLOCK_SIZE))


def sealkv_fixed_device_bytes(
    spec: SealKVSpec,
    *,
    max_running: int,
    chunk_tokens: int,
) -> int:
    """Fixed VRAM footprint of SealKV besides the variable sealed block pool.

    Counts: (1) the raw Sink/Window/chunk ring in ``SealKVPool``, (2) the minimal plain
    ``KVPool`` used during startup measurement, and (3) the Rademacher sign buffer.
    """
    raw_blocks = sealkv_raw_ring_blocks(spec, max_running, chunk_tokens)
    plain_blocks = sealkv_plain_pool_blocks(chunk_tokens)
    signs_bytes = spec.head_dim * 4
    return (raw_blocks + plain_blocks) * spec.raw_bytes_per_block() + signs_bytes


class SealKVUnsealPlan(NamedTuple):
    """Where each block of a prefill step lies when its sealed blocks are decoded into scratch.

    Attributes:
        table: ``[requests, blocks]`` scratch block of each logical block.
        raw: The raw block to copy to each scratch block; any block for a sealed one.
        source: The sealed blocks to decode.
        target: The scratch block of each of them.
    """

    table: Tensor
    raw: Tensor
    source: Tensor
    target: Tensor

    @classmethod
    def of(cls, rows: Sequence[Sequence[int]], device: Any) -> SealKVUnsealPlan:
        """The plan for the signed block ids of each request."""
        torch = require_torch(capability="sealkv")
        flat = [block for row in rows for block in row]
        width = max((len(row) for row in rows), default=1)
        table: list[list[int]] = []
        first = 0
        for row in rows:
            table.append([*range(first, first + len(row)), *[0] * (width - len(row))])
            first += len(row)
        sealed = [index for index, block in enumerate(flat) if block < 0]
        i32 = {"dtype": torch.int32, "device": device}
        return cls(
            table=torch.tensor(table, **i32),
            raw=torch.tensor([max(block, 0) for block in flat], device=device),
            source=torch.tensor([-flat[index] for index in sealed], **i32),
            target=torch.tensor(sealed, **i32),
        )

    def fits(self, raw: Tensor) -> bool:
        """Whether decoded keys and values stay within the scratch of one dense prefill."""
        block = raw[0].numel() * raw.element_size()
        return 2 * int(self.raw.numel()) * block <= 256 * 1024**2


class SealKVBuffers(NamedTuple):
    """Per-layer dual-tier VRAM buffers for fused SealKV attention and sealing."""

    raw_k: Tensor
    raw_v: Tensor
    sealed_k: Tensor
    sealed_v: Tensor
    signs: Tensor
    layout: KVLayoutKind
    codec: str
    k_bits: int
    v_bits: int
    sink_blocks: int
    window_blocks: int


@dataclass(frozen=True, slots=True)
class RdmaSlabDescriptor:
    """Self-contained GPUDirect RDMA / NVMe-oF slab metadata for zero-CPU block transfer.

    Exposes raw device addresses, block IDs, and aligned strides suitable for UCX/NIXL one-sided
    RDMA PUT/GET or MFlashKV-style direct block I/O without re-encoding on the network path.
    """

    layer_id: int
    codec: str
    k_bits: int
    v_bits: int
    block_ids: tuple[int, ...]
    k_device_ptr: int
    v_device_ptr: int
    k_block_stride_bytes: int
    v_block_stride_bytes: int
    k_aligned_stride_bytes: int
    v_aligned_stride_bytes: int
    k_total_bytes: int
    v_total_bytes: int
    align_bytes: int
    is_sealed: bool = True
    fingerprint: str = ""


def _rademacher_signs(head_dim: int, seed: int, device: Any) -> Tensor:
    """Deterministic ``{+1, -1}`` Rademacher sign vector matching ``WhtInt4HostCodec``."""
    torch = require_torch(capability="sealkv")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed ^ (head_dim * 0x9E3779B1))
    bits = torch.randint(0, 2, (head_dim,), generator=gen, dtype=torch.int8)
    signs = bits.to(torch.float32) * 2.0 - 1.0
    return signs.to(device=device)


def _pairwise_mean_16_torch(x: Tensor) -> Tensor:
    """Bit-exact 4-stage pairwise FP32 mean across dim=-3 (size 16)."""
    pair_sums = x[..., 0::2, :, :] + x[..., 1::2, :, :]
    quartet_sums = pair_sums[..., 0::2, :, :] + pair_sums[..., 1::2, :, :]
    octet_sums = quartet_sums[..., 0::2, :, :] + quartet_sums[..., 1::2, :, :]
    return (octet_sums[..., 0, :, :] + octet_sums[..., 1, :, :]) * (1.0 / 16.0)


def _seal_rms(residual: Tensor) -> Tensor:
    """Reduce in seal warp order before rounding at FP16 midpoints.

    Each lane visits its consecutive channels in each Hadamard chunk.
    D=192 has three 64-wide chunks. The XOR tree pairs lanes at distances
    16, 8, 4, 2, 1, so only the lower half is needed at each step.
    """
    dim = residual.shape[-1]
    width = dim & -dim
    lanes = residual.reshape(*residual.shape[:-1], dim // width, 32, width // 32)
    channels = lanes.transpose(-3, -2).flatten(-2).square().unbind(-1)
    total = channels[0]
    for channel in channels[1:]:
        total = total + channel
    for stride in (16, 8, 4, 2, 1):
        total = total[..., :stride] + total[..., stride:]
    return (total * (1.0 / dim)).sqrt()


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
    codec: str = SEALKV_K4V2_CODEC,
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
    residual_rms = _seal_rms(residual)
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

    sealkv_codec_bits(codec)
    if codec == SEALKV_V2_K4V2_CODEC:
        table = torch.tensor(pair_table(bits), device=device, dtype=torch.float32)
        packed = encode_pairs(normalized_heads, bits, table)
    elif bits == 4:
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
    dtype: Any,
    codec: str = SEALKV_K4V2_CODEC,
) -> Tensor:
    """Torch reference implementation of SealKV block unsealing.

    Returns ``[N, 16, num_kv_heads, head_dim]`` in ``dtype``.
    """
    torch = require_torch(capability="sealkv")

    record_bytes = sealed_blocks.shape[2]
    if record_bytes != sealkv_record_bytes(head_dim, bits) or sealed_blocks.dtype != torch.uint8:
        raise ValueError("expected a packed uint8 record of the configured width")
    _validate_signs(signs, sealed_blocks, head_dim)
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("output must use a floating-point compute dtype")
    sealkv_codec_bits(codec)
    table = (
        pair_table(bits)
        if codec == SEALKV_V2_K4V2_CODEC
        else (_LM4_CENTROIDS if bits == 4 else _LM2_CENTROIDS)
    )
    centroids = torch.tensor(table, dtype=torch.float32, device=sealed_blocks.device)
    return _unpack_records(sealed_blocks, signs, head_dim, bits, centroids).to(dtype)


def _unpack_records(
    sealed_blocks: Tensor, signs: Tensor, head_dim: int, bits: int, centroids: Tensor
) -> Tensor:
    """Unpack trusted pool records using constants already resident on the device."""
    torch = require_torch(capability="sealkv")
    num_blocks, num_kv_heads, _ = sealed_blocks.shape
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

    if centroids.ndim == 2:
        residuals = decode_pairs(raw_codes, bits, centroids)
    elif bits == 4:
        lo = (raw_codes & 0x0F).long()
        hi = ((raw_codes >> 4) & 0x0F).long()
        indices = torch.stack((lo, hi), dim=-1).flatten(-2)
        residuals = centroids[indices]
    else:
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
    return restored.permute(0, 2, 1, 3).contiguous()


def _gather_sealkv_tile(
    buffers: SealKVBuffers,
    entries: Sequence[int],
    head_dim: int,
    device: Any,
) -> tuple[Tensor, Tensor]:
    """Gather and unseal a bounded tile of signed raw/sealed blocks into ``[T, H_kv, D]`` fp32."""
    torch = require_torch(capability="sealkv")
    num_blocks = len(entries)
    num_kv_heads = int(buffers.sealed_k.shape[1])
    k_tile = torch.zeros(
        (num_blocks, SEALKV_BLOCK_SIZE, num_kv_heads, head_dim),
        dtype=torch.float32,
        device=device,
    )
    v_tile = torch.zeros_like(k_tile)

    raw_dst: list[int] = []
    raw_src: list[int] = []
    sealed_dst: list[int] = []
    sealed_src: list[int] = []
    for idx, entry in enumerate(entries):
        if entry > 0:
            raw_dst.append(idx)
            raw_src.append(entry)
        elif entry < 0:
            sealed_dst.append(idx)
            sealed_src.append(-entry)

    if raw_src:
        src_idx = torch.tensor(raw_src, dtype=torch.long, device=device)
        dst_idx = torch.tensor(raw_dst, dtype=torch.long, device=device)
        rk = buffers.raw_k.index_select(0, src_idx)
        rv = buffers.raw_v.index_select(0, src_idx)
        if buffers.layout is KVLayoutKind.HND:
            rk = rk.permute(0, 2, 1, 3)
            rv = rv.permute(0, 2, 1, 3)
        k_tile.index_copy_(0, dst_idx, rk.float())
        v_tile.index_copy_(0, dst_idx, rv.float())

    if sealed_src:
        src_idx = torch.tensor(sealed_src, dtype=torch.long, device=device)
        dst_idx = torch.tensor(sealed_dst, dtype=torch.long, device=device)
        sk = sealkv_unseal_reference(
            buffers.sealed_k.index_select(0, src_idx),
            buffers.signs,
            head_dim=head_dim,
            bits=buffers.k_bits,
            codec=buffers.codec,
            dtype=torch.float32,
        )
        sv = sealkv_unseal_reference(
            buffers.sealed_v.index_select(0, src_idx),
            buffers.signs,
            head_dim=head_dim,
            bits=buffers.v_bits,
            codec=buffers.codec,
            dtype=torch.float32,
        )
        k_tile.index_copy_(0, dst_idx, sk)
        v_tile.index_copy_(0, dst_idx, sv)

    return k_tile.reshape(-1, num_kv_heads, head_dim), v_tile.reshape(-1, num_kv_heads, head_dim)


def _to_int_list(tensor: Tensor) -> list[int]:
    return cast("list[int]", cast("Any", tensor.detach().cpu()).tolist())


def _to_int_table(tensor: Tensor) -> list[list[int]]:
    return cast("list[list[int]]", cast("Any", tensor.detach().cpu()).tolist())


def sealkv_decode_reference(
    q: Tensor,
    buffers: SealKVBuffers,
    block_table: Tensor,
    kv_lengths: Tensor,
    *,
    scale: float,
    window: int | None = None,
    sinks: Tensor | None = None,
    tile_blocks: int = 64,
) -> Tensor:
    """Bounded-memory exact decode attention reference over mixed Raw + Sealed VRAM blocks.

    Processes KV history in tiles of ``tile_blocks`` (default 64 blocks = 1,024 tokens) using
    online softmax so compressed history is never fully materialized in FP32/BF16.
    """
    torch = require_torch(capability="sealkv")
    batch, num_heads, head_dim = q.shape
    num_kv_heads = int(buffers.sealed_k.shape[1])
    group_size = num_heads // num_kv_heads
    device = q.device
    out = torch.zeros_like(q)
    bt_cpu = _to_int_table(block_table)
    lens_cpu = _to_int_list(kv_lengths)
    sink_logits = sinks.float().reshape(num_kv_heads, group_size) if sinks is not None else None

    for b in range(batch):
        kv_len = int(lens_cpu[b])
        if kv_len <= 0:
            continue
        win_start = max(0, kv_len - window) if (window is not None and window > 0) else 0
        first_blk = win_start // SEALKV_BLOCK_SIZE
        last_blk = (kv_len - 1) // SEALKV_BLOCK_SIZE
        q_b = q[b].float().reshape(num_kv_heads, group_size, head_dim) * scale

        running_max = torch.full(
            (num_kv_heads, group_size), float("-inf"), dtype=torch.float32, device=device
        )
        running_sum = torch.zeros((num_kv_heads, group_size), dtype=torch.float32, device=device)
        acc = torch.zeros((num_kv_heads, group_size, head_dim), dtype=torch.float32, device=device)

        row_blocks = bt_cpu[b]
        for blk_lo in range(first_blk, last_blk + 1, max(1, tile_blocks)):
            blk_hi = min(blk_lo + max(1, tile_blocks), last_blk + 1)
            entries = [int(row_blocks[i]) for i in range(blk_lo, blk_hi)]
            if not any(entries):
                continue
            k_tile, v_tile = _gather_sealkv_tile(buffers, entries, head_dim, device)
            tok_lo = blk_lo * SEALKV_BLOCK_SIZE
            tok_hi = min(blk_hi * SEALKV_BLOCK_SIZE, kv_len)
            tile_len = tok_hi - tok_lo
            k_tile = k_tile[:tile_len]
            v_tile = v_tile[:tile_len]
            pos = torch.arange(tok_lo, tok_hi, device=device)
            valid_blk = torch.tensor(
                [e != 0 for e in entries], dtype=torch.bool, device=device
            ).repeat_interleave(SEALKV_BLOCK_SIZE)[:tile_len]
            visible = valid_blk & (pos >= win_start) & (pos < kv_len)
            scores = torch.einsum("kgd,tkd->kgt", q_b, k_tile)
            scores = scores.masked_fill(~visible[None, None, :], float("-inf"))
            tile_max = scores.amax(dim=-1)
            new_max = torch.maximum(running_max, tile_max)
            shift = torch.where(torch.isfinite(new_max), new_max, 0.0)
            correction = torch.where(
                torch.isfinite(running_max), torch.exp(running_max - shift), 0.0
            )
            weights = torch.where(visible[None, None, :], torch.exp(scores - shift[..., None]), 0.0)
            acc = acc * correction[..., None] + torch.einsum("kgt,tkd->kgd", weights, v_tile)
            running_sum = running_sum * correction + weights.sum(dim=-1)
            running_max = new_max

        if sink_logits is not None:
            final_max = torch.maximum(running_max, sink_logits)
            shift = torch.where(torch.isfinite(final_max), final_max, 0.0)
            correction = torch.where(
                torch.isfinite(running_max), torch.exp(running_max - shift), 0.0
            )
            acc = acc * correction[..., None]
            running_sum = running_sum * correction + torch.exp(sink_logits - shift)

        seen = running_sum > 0
        normed = torch.where(
            seen[..., None], acc / torch.where(seen, running_sum, 1.0)[..., None], 0.0
        )
        out[b] = normed.reshape(num_heads, head_dim).to(q.dtype)
    return out


def sealkv_ragged_reference(
    q: Tensor,
    buffers: SealKVBuffers,
    block_table: Tensor,
    kv_lengths: Tensor,
    request_of_row: Tensor,
    row_positions: Tensor,
    *,
    scale: float,
    window: int | None = None,
    sinks: Tensor | None = None,
    tile_blocks: int = 64,
    q_tile_rows: int = 256,
) -> Tensor:
    """Bounded-memory exact ragged attention over mixed Raw + Sealed VRAM blocks.

    Groups rows by request and unseals each KV tile ONCE per request chunk, maintaining online
    softmax accumulators so neither the full compressed history nor a full ``T x T`` matrix is
    ever materialized during 128K-1M prefills.
    """
    torch = require_torch(capability="sealkv")
    total_rows, num_heads, head_dim = q.shape
    num_kv_heads = int(buffers.sealed_k.shape[1])
    group_size = num_heads // num_kv_heads
    device = q.device
    out = torch.zeros_like(q)
    if total_rows == 0:
        return out

    req_ids_cpu = _to_int_list(request_of_row)
    pos_cpu = _to_int_list(row_positions)
    lens_cpu = _to_int_list(kv_lengths)
    bt_cpu = _to_int_table(block_table)
    sink_logits = sinks.float().reshape(num_kv_heads, group_size, 1) if sinks is not None else None

    rows_by_req: dict[int, list[int]] = {}
    for row_idx, req in enumerate(req_ids_cpu):
        rows_by_req.setdefault(int(req), []).append(row_idx)

    for req, row_indices in rows_by_req.items():
        kv_len = int(lens_cpu[req])
        if kv_len <= 0:
            continue
        row_blocks = bt_cpu[req]
        max_blks = len(row_blocks)
        for q_start in range(0, len(row_indices), max(1, q_tile_rows)):
            chunk_rows = row_indices[q_start : q_start + max(1, q_tile_rows)]
            q_len = len(chunk_rows)
            row_idx_t = torch.tensor(chunk_rows, dtype=torch.long, device=device)
            q_pos_vals = [int(pos_cpu[r]) for r in chunk_rows]
            causal_ends = [min(kv_len, p + 1) for p in q_pos_vals]
            max_causal = max(causal_ends)
            if max_causal <= 0:
                continue
            min_win = (
                min(max(0, ce - window) for ce in causal_ends)
                if (window is not None and window > 0)
                else 0
            )
            first_blk = min_win // SEALKV_BLOCK_SIZE
            last_blk = min(max_blks - 1, (max_causal - 1) // SEALKV_BLOCK_SIZE)
            q_chunk = (
                q.index_select(0, row_idx_t)
                .float()
                .reshape(q_len, num_kv_heads, group_size, head_dim)
                .permute(1, 2, 0, 3)
                * scale
            )
            causal_end_t = torch.tensor(causal_ends, dtype=torch.long, device=device)[:, None]

            running_max = torch.full(
                (num_kv_heads, group_size, q_len), float("-inf"), dtype=torch.float32, device=device
            )
            running_sum = torch.zeros(
                (num_kv_heads, group_size, q_len), dtype=torch.float32, device=device
            )
            acc = torch.zeros(
                (num_kv_heads, group_size, q_len, head_dim), dtype=torch.float32, device=device
            )

            for blk_lo in range(first_blk, last_blk + 1, max(1, tile_blocks)):
                blk_hi = min(blk_lo + max(1, tile_blocks), last_blk + 1)
                entries = [int(row_blocks[i]) for i in range(blk_lo, blk_hi)]
                if not any(entries):
                    continue
                k_tile, v_tile = _gather_sealkv_tile(buffers, entries, head_dim, device)
                tok_lo = blk_lo * SEALKV_BLOCK_SIZE
                tok_hi = min(blk_hi * SEALKV_BLOCK_SIZE, max_causal)
                tile_len = tok_hi - tok_lo
                if tile_len <= 0:
                    continue
                k_tile = k_tile[:tile_len]
                v_tile = v_tile[:tile_len]
                k_pos = torch.arange(tok_lo, tok_hi, device=device)[None, :]
                valid_blk = torch.tensor(
                    [e != 0 for e in entries], dtype=torch.bool, device=device
                ).repeat_interleave(SEALKV_BLOCK_SIZE)[:tile_len][None, :]
                visible = valid_blk & (k_pos < causal_end_t)
                if window is not None and window > 0:
                    visible = visible & (k_pos >= (causal_end_t - window))
                scores = torch.einsum("kgqd,tkd->kgqt", q_chunk, k_tile)
                scores = scores.masked_fill(~visible[None, None, :, :], float("-inf"))
                tile_max = scores.amax(dim=-1)
                new_max = torch.maximum(running_max, tile_max)
                shift = torch.where(torch.isfinite(new_max), new_max, 0.0)
                correction = torch.where(
                    torch.isfinite(running_max), torch.exp(running_max - shift), 0.0
                )
                weights = torch.where(
                    visible[None, None, :, :], torch.exp(scores - shift[..., None]), 0.0
                )
                acc = acc * correction[..., None] + torch.einsum("kgqt,tkd->kgqd", weights, v_tile)
                running_sum = running_sum * correction + weights.sum(dim=-1)
                running_max = new_max

            if sink_logits is not None:
                final_max = torch.maximum(running_max, sink_logits)
                shift = torch.where(torch.isfinite(final_max), final_max, 0.0)
                correction = torch.where(
                    torch.isfinite(running_max), torch.exp(running_max - shift), 0.0
                )
                acc = acc * correction[..., None]
                running_sum = running_sum * correction + torch.exp(sink_logits - shift)

            seen = running_sum > 0
            normed = torch.where(
                seen[..., None], acc / torch.where(seen, running_sum, 1.0)[..., None], 0.0
            )
            out.index_copy_(
                0,
                row_idx_t,
                normed.permute(2, 0, 1, 3).reshape(q_len, num_heads, head_dim).to(q.dtype),
            )
    return out


def _tensor_attention(
    q: Tensor,
    buf: SealKVBuffers,
    block_table: Tensor,
    lengths: Tensor,
    tables: dict[int, Tensor],
    scale: float,
    window: int | None,
    sinks: Tensor | None,
    *,
    row_positions: Tensor | None = None,
    has_sealed: bool = True,
) -> Tensor:
    """Fixed-shape decode or one contiguous ragged segment. Gather each KV block once."""
    torch = require_torch(capability="sealkv")
    batch = block_table.shape[0]
    heads, dim = q.shape[-2:]
    kv_heads = buf.sealed_k.shape[1]
    ids = block_table.flatten().long()
    positions = torch.arange(block_table.shape[1] * SEALKV_BLOCK_SIZE, device=q.device)
    valid = (block_table != 0).repeat_interleave(SEALKV_BLOCK_SIZE, dim=1)
    valid &= positions < lengths[:, None]
    mask = valid[:, None, :]
    ends = lengths[:, None]
    if row_positions is not None:
        ends = torch.minimum(ends, row_positions.reshape(batch, -1) + 1)
        mask = mask & (positions < ends[..., None])
    if window is not None and window > 0:
        mask = mask & (positions >= ends[..., None] - window)

    def gather(raw: Tensor, sealed: Tensor, bits: int) -> Tensor:
        plain = raw.index_select(0, ids.clamp_min(0))
        if buf.layout is KVLayoutKind.HND:
            plain = plain.transpose(1, 2)
        merged = plain.float()
        if has_sealed:
            packed = sealed.index_select(0, (-ids).clamp_min(0))
            restored = _unpack_records(packed, buf.signs, dim, bits, tables[bits])
            merged = torch.where((ids < 0)[:, None, None, None], restored, merged)
        rows = merged.reshape(batch, -1, kv_heads, dim)
        return rows.masked_fill_(~valid[:, :, None, None], 0.0)

    keys = gather(buf.raw_k, buf.sealed_k, buf.k_bits)
    values = gather(buf.raw_v, buf.sealed_v, buf.v_bits)
    queries = q.float().reshape(batch, -1, kv_heads, heads // kv_heads, dim) * scale
    scores = torch.einsum("brhgd,bthd->brhgt", queries, keys).flatten(2, 3)
    scores.masked_fill_(~mask[:, :, None, :], -torch.inf)
    if sinks is not None:
        extra = sinks.float().reshape(1, 1, heads, 1).expand(batch, queries.shape[1], -1, -1)
        scores = torch.cat((scores, extra), -1)
    probs = scores.softmax(-1)[..., : positions.numel()].masked_fill(~mask[:, :, None, :], 0.0)
    grouped = probs.reshape(batch, -1, kv_heads, heads // kv_heads, positions.numel())
    return torch.einsum("brhgt,bthd->brhgd", grouped, values).reshape_as(q).to(q.dtype)


class SealKVPool:
    """Dual-tier VRAM pool holding hot Raw (Sink/Window) and cold Sealed (BMS+RHT) blocks.

    Block 0 in both pools is the zero-filled padding block. Logical requests reference physical
    blocks via a signed ``int32`` block table: ``entry > 0`` addresses ``raw_k/raw_v[entry]``,
    ``entry < 0`` addresses ``sealed_k/sealed_v[-entry]``, and ``entry == 0`` is padding.
    """

    def __init__(
        self,
        spec: SealKVSpec,
        num_raw_blocks: int,
        num_sealed_blocks: int,
        *,
        device: Any = None,
    ) -> None:
        require_int(num_raw_blocks, "num_raw_blocks", minimum=2)
        require_int(num_sealed_blocks, "num_sealed_blocks", minimum=2)
        torch = require_torch(capability="sealkv")

        resolved = resolve_device(device, capability="sealkv")
        self._spec = spec
        self._num_raw_blocks = num_raw_blocks
        self._num_sealed_blocks = num_sealed_blocks
        self._split_counters: dict[tuple[int, int, int], Tensor] = {}
        self._sphere_blocks = 0

        raw_dtype = spec.dtype.torch_dtype
        if spec.layout is KVLayoutKind.NHD:
            raw_shape = (
                spec.num_layers,
                num_raw_blocks,
                SEALKV_BLOCK_SIZE,
                spec.num_kv_heads,
                spec.head_dim,
            )
        else:
            raw_shape = (
                spec.num_layers,
                num_raw_blocks,
                spec.num_kv_heads,
                SEALKV_BLOCK_SIZE,
                spec.head_dim,
            )

        self._raw_k: Tensor = torch.zeros(raw_shape, dtype=raw_dtype, device=resolved)
        self._raw_v: Tensor = torch.zeros(raw_shape, dtype=raw_dtype, device=resolved)
        self._sealed_k: Tensor = torch.zeros(
            (spec.num_layers, num_sealed_blocks, spec.num_kv_heads, spec.k_record_bytes),
            dtype=torch.uint8,
            device=resolved,
        )
        self._sealed_v: Tensor = torch.zeros(
            (spec.num_layers, num_sealed_blocks, spec.num_kv_heads, spec.v_record_bytes),
            dtype=torch.uint8,
            device=resolved,
        )
        signs = _rademacher_signs(spec.head_dim, spec.seed, "cpu")
        self._signs: Tensor = signs.to(resolved).contiguous()
        # Hash the actual signs, table order, layout and interpretation of every bit.
        identity = (
            spec.codec,
            spec.layout.value,
            spec.num_layers,
            spec.num_kv_heads,
            spec.head_dim,
            spec.dtype.label,
            spec.seed,
            tuple(int(x.item()) for x in signs.unbind()),
            "rht",
            "bms16-pairwise",
            "rms-f16",
            "angles=none",
            "vo=unfolded",
            ("index5-signxy-swap", OCTANT32, FREE16)
            if spec.paired
            else (_LM4_CENTROIDS, _LM2_CENTROIDS),
        )
        self.fingerprint = hashlib.blake2b(repr(identity).encode(), digest_size=16).hexdigest()
        self._tables: dict[int, Tensor] = {
            bits: torch.tensor(
                pair_table(bits)
                if spec.paired
                else (_LM4_CENTROIDS if bits == 4 else _LM2_CENTROIDS),
                device=resolved,
                dtype=torch.float32,
            )
            for bits in {spec.k_bits, spec.v_bits}
        }
        self._centroid_index: LookaheadCentroidIndex | None = None
        # FlashCore v2: Persistent SphereIndex (INT4 centroids + FP16 [m_hat, r_rope, r_nope, 0])
        self._index_centroids_q4: Tensor | None = None
        self._index_meta_fp16: Tensor | None = None
        self._index_full_centroids_q4: Tensor | None = None
        self._index_full_meta_fp16: Tensor | None = None
        self._index_per_kv_head: bool = True
        self._index_rope_dim: int = 0
        self._index_populated: bool = False
        self._tiled_scratch_scores: Tensor | None = None
        self._tiled_scratch_indices: Tensor | None = None

    def enable_persistent_sphere_index(
        self,
        *,
        per_kv_head: bool | None = None,
        rope_dim: int = 0,
        max_index_blocks: int | None = None,
    ) -> None:
        """Allocate persistent VRAM SphereIndex tensors populated once at seal time."""
        torch = require_torch(capability="sealkv")
        if per_kv_head is None:
            per_kv_head = self._spec.num_kv_heads <= 4
        self._index_per_kv_head = bool(per_kv_head)
        self._index_rope_dim = require_int(rope_dim, "rope_dim", minimum=0)
        cap_blocks = (
            require_int(max_index_blocks, "max_index_blocks", minimum=self._num_sealed_blocks)
            if max_index_blocks is not None
            else self._num_sealed_blocks
        )
        dev = self._raw_k.device
        idx_heads = self._spec.num_kv_heads if self._index_per_kv_head else 1
        self._index_centroids_q4 = torch.zeros(
            (self._spec.num_layers, cap_blocks, idx_heads, self._spec.head_dim // 2),
            dtype=torch.uint8,
            device=dev,
        )
        self._index_meta_fp16 = torch.zeros(
            (self._spec.num_layers, cap_blocks, idx_heads, 4),
            dtype=torch.float16,
            device=dev,
        )
        # Never allocate permanent full-pool per-head buffers when per_kv_head=False;
        # seal_blocks_all_layers uses a tiny transient batch scratch sized to len(dst32).
        self._index_full_centroids_q4 = None
        self._index_full_meta_fp16 = None

    @property
    def num_index_blocks(self) -> int:
        """Capacity of the persistent SphereIndex (may exceed HBM ``num_sealed_blocks``)."""
        if self._index_centroids_q4 is None:
            return self._num_sealed_blocks
        return int(self._index_centroids_q4.shape[1])

    @property
    def index_nbytes(self) -> int:
        """VRAM bytes held by the Persistent SphereIndex tensors."""
        total = 0
        if self._index_centroids_q4 is not None:
            total += int(self._index_centroids_q4.nbytes)
        if self._index_meta_fp16 is not None:
            total += int(self._index_meta_fp16.nbytes)
        return total

    @property
    def has_persistent_sphere_index(self) -> bool:
        return self._index_centroids_q4 is not None and self._index_meta_fp16 is not None

    @property
    def index_centroids_q4(self) -> Tensor | None:
        return self._index_centroids_q4

    @property
    def index_meta_fp16(self) -> Tensor | None:
        return self._index_meta_fp16

    @property
    def index_per_kv_head(self) -> bool:
        return self._index_per_kv_head

    @property
    def index_rope_dim(self) -> int:
        return self._index_rope_dim

    def _update_persistent_index_cpu(
        self,
        layer_id: int,
        raw_k_sel: Tensor,
        dst_ids: Tensor,
    ) -> None:
        """Exact CPU/PyTorch reference builder for persistent SphereIndex."""
        if self._index_centroids_q4 is None or self._index_meta_fp16 is None:
            return
        torch = require_torch(capability="sealkv")
        # raw_k_sel: [N, 16, H_kv, D]
        k_f32 = raw_k_sel.float()
        signs = self._signs.float()
        k_rot = walsh_hadamard_transform(k_f32 * signs)
        mu = k_rot.mean(dim=1)  # [N, H_kv, D]
        amax = mu.abs().amax(dim=-1, keepdim=True)
        m_hat = (amax / 7.0).clamp(max=65504.0).half().float()  # [N, H_kv, 1]
        inv_m = torch.where(m_hat > 0, 1.0 / m_hat.clamp(min=1e-7), torch.zeros_like(m_hat))
        q_i4 = (mu * inv_m).round().clamp(-7.0, 7.0).to(torch.int32) + 8  # [N, H_kv, D] in 0..15
        mu_hat = (q_i4.float() - 8.0) * m_hat
        if 0 < self._index_rope_dim < self._spec.head_dim:
            mu_orig = walsh_hadamard_transform(mu_hat) * signs
            diff = k_f32 - mu_orig.unsqueeze(1)
            r_rope = diff[..., : self._index_rope_dim].square().sum(dim=-1).sqrt().amax(dim=1)
            r_nope = diff[..., self._index_rope_dim :].square().sum(dim=-1).sqrt().amax(dim=1)
        else:
            diff_rot = k_rot - mu_hat.unsqueeze(1)
            r_rope = diff_rot.square().sum(dim=-1).sqrt().amax(dim=1)
            r_nope = torch.zeros_like(r_rope)

        if not self._index_per_kv_head and self._spec.num_kv_heads > 1:
            mu_avg = mu_hat.mean(dim=1, keepdim=True)
            amax_a = mu_avg.abs().amax(dim=-1, keepdim=True)
            m_hat = (amax_a / 7.0).clamp(max=65504.0).half().float()
            inv_m = torch.where(m_hat > 0, 1.0 / m_hat.clamp(min=1e-7), torch.zeros_like(m_hat))
            q_i4 = (mu_avg * inv_m).round().clamp(-7.0, 7.0).to(torch.int32) + 8
            r_rope = r_rope.amax(dim=1, keepdim=True)
            r_nope = r_nope.amax(dim=1, keepdim=True)

        lo = q_i4[..., 0::2].to(torch.uint8)
        hi = q_i4[..., 1::2].to(torch.uint8)
        packed = (lo | (hi << 4)).contiguous()

        def _round_up_f16(x: Tensor) -> Tensor:
            h = x.clamp(min=0.0, max=65504.0).half()
            return torch.where(
                h.float() < x,
                torch.nextafter(h, torch.full_like(h, float("inf"))),
                h,
            )

        meta = torch.stack(
            (
                m_hat.squeeze(-1).half(),
                _round_up_f16(r_rope),
                _round_up_f16(r_nope),
                torch.zeros_like(r_rope, dtype=torch.float16),
            ),
            dim=-1,
        )
        self._index_centroids_q4[layer_id, dst_ids] = packed.to(self._index_centroids_q4.device)
        self._index_meta_fp16[layer_id, dst_ids] = meta.to(self._index_meta_fp16.device)
        self._index_populated = True

    @property
    def centroid_index(self) -> LookaheadCentroidIndex | None:
        """Optional GPU-resident INT8 centroid index updated automatically on block sealing."""
        return self._centroid_index

    def attach_centroid_index(self, index: LookaheadCentroidIndex | None) -> None:
        """Attach a :class:`LookaheadCentroidIndex` populated once when raw blocks are sealed."""
        self._centroid_index = index

    @property
    def spec(self) -> SealKVSpec:
        return self._spec

    @property
    def device(self) -> Any:
        return self._raw_k.device

    @property
    def num_raw_blocks(self) -> int:
        return self._num_raw_blocks

    @property
    def num_sealed_blocks(self) -> int:
        return self._num_sealed_blocks

    @property
    def nbytes(self) -> int:
        return int(
            self._raw_k.nbytes
            + self._raw_v.nbytes
            + self._sealed_k.nbytes
            + self._sealed_v.nbytes
            + self._signs.nbytes
        )

    @property
    def sealed_k_tensor(self) -> Tensor:
        """Underlying ``[num_layers, num_sealed_blocks, num_kv_heads, k_record_bytes]`` tensor."""
        return self._sealed_k

    @property
    def sealed_v_tensor(self) -> Tensor:
        """Underlying ``[num_layers, num_sealed_blocks, num_kv_heads, v_record_bytes]`` tensor."""
        return self._sealed_v

    @property
    def signs_tensor(self) -> Tensor:
        """Shared deterministic ``[head_dim]`` FP32 Rademacher sign vector on pool device."""
        return self._signs

    def pin_sink_in_l2(self, *, hit_ratio: float = 0.75) -> bool:
        """Pin hot raw Sink/Window ring slice into GPU L2 persisting cache lines (Wave P1)."""
        if self._raw_k.device.type != "cuda":
            return False
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        if not cuda_kernels.is_available():
            return False
        return cuda_kernels.set_l2_persist_window(self._raw_k, hit_ratio=hit_ratio)

    def raw_pool_view(self, group: KVGroup) -> KVPool:
        """Share the physical ring with host transfers without allocating another KV pool."""
        from dataclasses import replace

        from ayaka.kvcache.storage.pool import KVPool
        from ayaka.ops.kvcache import RAW_CODEC

        raw = replace(group, spec=replace(group.spec, codec=RAW_CODEC))
        return KVPool(
            raw, self.num_raw_blocks, device=self._raw_k.device, backing=(self._raw_k, self._raw_v)
        )

    def raw_block_tensors(self, block_id: int) -> tuple[Tensor, Tensor]:
        """K and V across all layers of a physical raw block."""
        return self._raw_k[:, block_id], self._raw_v[:, block_id]

    def sealed_block_tensors(self, block_id: int) -> tuple[Tensor, Tensor]:
        """Packed uint8 K and V across all layers of a physical sealed block."""
        return self._sealed_k[:, block_id], self._sealed_v[:, block_id]

    def buffers(self, layer_id: int) -> SealKVBuffers:
        """Return per-layer raw + sealed VRAM buffer views."""
        return SealKVBuffers(
            raw_k=self._raw_k[layer_id],
            raw_v=self._raw_v[layer_id],
            sealed_k=self._sealed_k[layer_id],
            sealed_v=self._sealed_v[layer_id],
            signs=self._signs,
            layout=self._spec.layout,
            codec=self._spec.codec,
            k_bits=self._spec.k_bits,
            v_bits=self._spec.v_bits,
            sink_blocks=self._spec.sink_blocks,
            window_blocks=self._spec.window_blocks,
        )

    def store_raw(
        self,
        layer_id: int,
        k: Tensor,
        v: Tensor,
        block_table: Tensor,
        request_of_row: Tensor,
        row_positions: Tensor,
        *,
        slot_mapping: Tensor | None = None,
    ) -> None:
        """Write query rows ``k, v`` into positive raw blocks (zero-sync, CUDA-Graph-safe)."""
        buf = self.buffers(layer_id)
        torch = require_torch(capability="sealkv")
        if buf.raw_k.device.type == "cuda":
            from ayaka.ops.backends.cuda import kernels as cuda_kernels

            if cuda_kernels.is_available():
                if slot_mapping is None:
                    req_idx = request_of_row.long()
                    pos = row_positions.long()
                    safe_pos = pos.clamp_min(0)
                    blk_idx = safe_pos // SEALKV_BLOCK_SIZE
                    tok_off = safe_pos % SEALKV_BLOCK_SIZE
                    phys = block_table[req_idx, blk_idx].long()
                    resolved_slots = torch.where(
                        (pos >= 0) & (phys > 0), phys * SEALKV_BLOCK_SIZE + tok_off, -1
                    ).contiguous()
                else:
                    resolved_slots = slot_mapping
                k_in = k.to(buf.raw_k.dtype) if k.dtype != buf.raw_k.dtype else k
                v_in = v.to(buf.raw_v.dtype) if v.dtype != buf.raw_v.dtype else v
                cuda_kernels.reshape_and_cache(
                    k_in.contiguous(),
                    v_in.contiguous(),
                    buf.raw_k,
                    buf.raw_v,
                    resolved_slots,
                    layout=buf.layout,
                    is_fp8=False,
                )
                return
        # Avoid .item() and dynamically sized boolean indexing during CUDA capture.
        # Non-writable rows target the reserved zero block and only ever write zero.
        if slot_mapping is not None:
            slots = slot_mapping.long()
            mask = slots >= 0
            safe_slots = slots.clamp_min(0)
            p = safe_slots // SEALKV_BLOCK_SIZE
            o = safe_slots % SEALKV_BLOCK_SIZE
        else:
            req_idx = request_of_row.long()
            pos = row_positions.long()
            safe_pos = pos.clamp_min(0)
            blk_idx = safe_pos // SEALKV_BLOCK_SIZE
            tok_off = safe_pos % SEALKV_BLOCK_SIZE
            phys = block_table[req_idx, blk_idx].long()
            mask = (pos >= 0) & (phys > 0)
            p = torch.where(mask, phys, 0)
            o = torch.where(mask, tok_off, 0)
        km = k.to(buf.raw_k.dtype).masked_fill(~mask[:, None, None], 0.0)
        vm = v.to(buf.raw_v.dtype).masked_fill(~mask[:, None, None], 0.0)
        if buf.layout is KVLayoutKind.NHD:
            buf.raw_k[p, o] = km
            buf.raw_v[p, o] = vm
        else:
            # HND: [num_blocks, num_kv_heads, block_size, head_dim]
            buf.raw_k[p, :, o, :] = km
            buf.raw_v[p, :, o, :] = vm

    def seal_blocks_all_layers(
        self,
        src_raw_block_ids: Tensor,
        dst_sealed_block_ids: Tensor,
        *,
        index_dst_ids: Tensor | None = None,
    ) -> None:
        """Seal completed raw blocks across all layers (single batched CUDA launch)."""
        if self._raw_k.device.type == "cuda":
            from ayaka.ops.backends.cuda import kernels as cuda_kernels

            if cuda_kernels.is_available() and (
                not self._spec.paired or cuda_kernels.has_sealkv_pairs()
            ):
                torch = require_torch(capability="sealkv")
                src32 = src_raw_block_ids.to(
                    device=self._raw_k.device, dtype=torch.int32
                ).contiguous()
                dst32 = dst_sealed_block_ids.to(
                    device=self._raw_k.device, dtype=torch.int32
                ).contiguous()
                idx_dst32 = (
                    index_dst_ids.to(device=self._raw_k.device, dtype=torch.int32).contiguous()
                    if index_dst_ids is not None
                    else dst32
                )
                if self._index_centroids_q4 is not None and self._index_meta_fp16 is not None:
                    need_collapse = not self._index_per_kv_head and self._spec.num_kv_heads > 1
                    if need_collapse:
                        n_seal = int(dst32.numel())
                        tmp_c = torch.empty(
                            (
                                self._spec.num_layers,
                                n_seal,
                                self._spec.num_kv_heads,
                                self._spec.head_dim // 2,
                            ),
                            dtype=torch.uint8,
                            device=self._raw_k.device,
                        )
                        tmp_m = torch.empty(
                            (self._spec.num_layers, n_seal, self._spec.num_kv_heads, 4),
                            dtype=torch.float16,
                            device=self._raw_k.device,
                        )
                        item_ids = torch.arange(
                            n_seal, dtype=torch.int32, device=self._raw_k.device
                        )
                        ok_k = cuda_kernels.sealkv_seal_blocks_batched_indexed(
                            self._raw_k,
                            self._signs,
                            src32,
                            dst32,
                            self._sealed_k,
                            tmp_c,
                            tmp_m,
                            layout=self._spec.layout,
                            bits=self._spec.native_format(self._spec.k_bits),
                            rope_dim=self._index_rope_dim,
                            index_dst_ids=item_ids,
                        )
                        if ok_k:
                            cuda_kernels.sphere_index_collapse_heads(
                                tmp_c,
                                tmp_m,
                                idx_dst32,
                                self._index_centroids_q4,
                                self._index_meta_fp16,
                                src_uses_item_index=True,
                            )
                    else:
                        ok_k = cuda_kernels.sealkv_seal_blocks_batched_indexed(
                            self._raw_k,
                            self._signs,
                            src32,
                            dst32,
                            self._sealed_k,
                            self._index_centroids_q4,
                            self._index_meta_fp16,
                            layout=self._spec.layout,
                            bits=self._spec.native_format(self._spec.k_bits),
                            rope_dim=self._index_rope_dim,
                            index_dst_ids=idx_dst32 if index_dst_ids is not None else None,
                        )
                    if ok_k:
                        self._index_populated = True
                else:
                    ok_k = cuda_kernels.sealkv_seal_blocks_batched(
                        self._raw_k,
                        self._signs,
                        src32,
                        dst32,
                        self._sealed_k,
                        layout=self._spec.layout,
                        bits=self._spec.native_format(self._spec.k_bits),
                    )
                ok_v = cuda_kernels.sealkv_seal_blocks_batched(
                    self._raw_v,
                    self._signs,
                    src32,
                    dst32,
                    self._sealed_v,
                    layout=self._spec.layout,
                    bits=self._spec.native_format(self._spec.v_bits),
                )
                if ok_k and ok_v:
                    if self._centroid_index is not None:
                        for layer_id in range(self._spec.num_layers):
                            self._centroid_index.update_from_raw_blocks(
                                layer_id,
                                src_raw_block_ids,
                                self._raw_k[layer_id],
                                layout=self._spec.layout,
                                dst_block_ids=dst_sealed_block_ids,
                            )
                    return
        for layer_id in range(self._spec.num_layers):
            self.seal_blocks(layer_id, src_raw_block_ids, dst_sealed_block_ids)

    def seal_blocks(
        self,
        layer_id: int,
        src_raw_block_ids: Tensor,
        dst_sealed_block_ids: Tensor,
    ) -> None:
        """Seal completed raw blocks into compressed VRAM sealed blocks (CUDA or PyTorch)."""
        buf = self.buffers(layer_id)
        if buf.raw_k.device.type == "cuda":
            from ayaka.ops.backends.cuda import kernels as cuda_kernels

            if cuda_kernels.is_available() and (
                not self._spec.paired or cuda_kernels.has_sealkv_pairs()
            ):
                src32 = src_raw_block_ids.to(device=buf.raw_k.device, dtype=src_raw_block_ids.dtype)
                dst32 = dst_sealed_block_ids.to(
                    device=buf.raw_k.device, dtype=dst_sealed_block_ids.dtype
                )
                torch = require_torch(capability="sealkv")
                src32 = src32.to(torch.int32).contiguous()
                dst32 = dst32.to(torch.int32).contiguous()
                cuda_kernels.sealkv_seal_blocks(
                    buf.raw_k,
                    buf.signs,
                    src32,
                    dst32,
                    buf.sealed_k,
                    layout=buf.layout,
                    bits=self._spec.native_format(buf.k_bits),
                )
                cuda_kernels.sealkv_seal_blocks(
                    buf.raw_v,
                    buf.signs,
                    src32,
                    dst32,
                    buf.sealed_v,
                    layout=buf.layout,
                    bits=self._spec.native_format(buf.v_bits),
                )
                if self._centroid_index is not None:
                    self._centroid_index.update_from_raw_blocks(
                        layer_id,
                        src_raw_block_ids,
                        buf.raw_k,
                        layout=buf.layout,
                        dst_block_ids=dst_sealed_block_ids,
                    )
                return

        src_ids = src_raw_block_ids.long()
        dst_ids = dst_sealed_block_ids.long()
        raw_k_sel = buf.raw_k[src_ids]
        raw_v_sel = buf.raw_v[src_ids]
        if buf.layout is KVLayoutKind.HND:
            raw_k_sel = raw_k_sel.permute(0, 2, 1, 3).contiguous()
            raw_v_sel = raw_v_sel.permute(0, 2, 1, 3).contiguous()
        buf.sealed_k[dst_ids] = sealkv_seal_reference(
            raw_k_sel, buf.signs, bits=buf.k_bits, codec=buf.codec
        )
        buf.sealed_v[dst_ids] = sealkv_seal_reference(
            raw_v_sel, buf.signs, bits=buf.v_bits, codec=buf.codec
        )
        if self._index_centroids_q4 is not None:
            self._update_persistent_index_cpu(layer_id, raw_k_sel, dst_ids)
        if self._centroid_index is not None:
            self._centroid_index.update_from_raw_blocks(
                layer_id,
                src_raw_block_ids,
                buf.raw_k,
                layout=buf.layout,
                dst_block_ids=dst_sealed_block_ids,
            )

    def unseal_blocks(
        self,
        layer_id: int,
        src_sealed_block_ids: Tensor,
        dst_raw_block_ids: Tensor,
    ) -> None:
        """Reconstruct raw blocks from compressed VRAM sealed blocks (CUDA or PyTorch)."""
        buf = self.buffers(layer_id)
        if buf.raw_k.device.type == "cuda":
            from ayaka.ops.backends.cuda import kernels as cuda_kernels

            if cuda_kernels.is_available() and (
                not self._spec.paired or cuda_kernels.has_sealkv_pairs()
            ):
                torch = require_torch(capability="sealkv")
                src32 = src_sealed_block_ids.to(
                    device=buf.raw_k.device, dtype=torch.int32
                ).contiguous()
                dst32 = dst_raw_block_ids.to(
                    device=buf.raw_k.device, dtype=torch.int32
                ).contiguous()
                cuda_kernels.sealkv_unseal_blocks(
                    buf.sealed_k,
                    buf.signs,
                    src32,
                    dst32,
                    buf.raw_k,
                    layout=buf.layout,
                    bits=self._spec.native_format(buf.k_bits),
                )
                cuda_kernels.sealkv_unseal_blocks(
                    buf.sealed_v,
                    buf.signs,
                    src32,
                    dst32,
                    buf.raw_v,
                    layout=buf.layout,
                    bits=self._spec.native_format(buf.v_bits),
                )
                return

        src_ids = src_sealed_block_ids.long()
        dst_ids = dst_raw_block_ids.long()
        rec_k = sealkv_unseal_reference(
            buf.sealed_k[src_ids],
            buf.signs,
            head_dim=self._spec.head_dim,
            bits=buf.k_bits,
            codec=buf.codec,
            dtype=buf.raw_k.dtype,
        )
        rec_v = sealkv_unseal_reference(
            buf.sealed_v[src_ids],
            buf.signs,
            head_dim=self._spec.head_dim,
            bits=buf.v_bits,
            codec=buf.codec,
            dtype=buf.raw_v.dtype,
        )
        if buf.layout is KVLayoutKind.HND:
            rec_k = rec_k.permute(0, 2, 1, 3).contiguous()
            rec_v = rec_v.permute(0, 2, 1, 3).contiguous()
        buf.raw_k[dst_ids] = rec_k
        buf.raw_v[dst_ids] = rec_v

    def unseal_scratch(self, blocks: int) -> tuple[Tensor, Tensor]:
        """FP32 ``[blocks + 1, 16, Hkv, D]`` key and value buffers of :meth:`unseal_to_scratch`."""
        torch = require_torch(capability="sealkv")
        shape = (blocks + 1, SEALKV_BLOCK_SIZE, self._spec.num_kv_heads, self._spec.head_dim)
        device = self.signs_tensor.device
        return (
            torch.empty(shape, dtype=torch.float32, device=device),
            torch.empty(shape, dtype=torch.float32, device=device),
        )

    def unseal_to_scratch(
        self, layer_id: int, sealed_ids: Tensor, scratch: tuple[Tensor, Tensor]
    ) -> tuple[Tensor, Tensor]:
        """Decode sealed blocks to FP32 ``[blocks, 16, Hkv, D]`` views of ``scratch``.

        The raw cache keeps the compute dtype, so :meth:`unseal_blocks` rounds; this does not. The
        next call with the same scratch overwrites the result.
        """
        torch = require_torch(capability="sealkv")
        buf = self.buffers(layer_id)
        count = int(sealed_ids.shape[0])
        fused = False
        if buf.sealed_k.device.type == "cuda":
            from ayaka.ops.backends.cuda import kernels as cuda_kernels

            fused = cuda_kernels.is_available() and (
                not self._spec.paired or cuda_kernels.has_sealkv_pairs()
            )
            if fused:
                source = sealed_ids.to(torch.int32).contiguous()
                # The kernel treats block 0 as padding, so the scratch starts at block 1.
                target = torch.arange(1, count + 1, dtype=torch.int32, device=source.device)
                for sealed, out, bits in (
                    (buf.sealed_k, scratch[0], buf.k_bits),
                    (buf.sealed_v, scratch[1], buf.v_bits),
                ):
                    cuda_kernels.sealkv_unseal_blocks(
                        sealed,
                        buf.signs,
                        source,
                        target,
                        out,
                        layout=KVLayoutKind.NHD,
                        bits=self._spec.native_format(bits),
                    )
        if not fused:
            for sealed, out, bits in (
                (buf.sealed_k, scratch[0], buf.k_bits),
                (buf.sealed_v, scratch[1], buf.v_bits),
            ):
                out[1 : count + 1] = sealkv_unseal_reference(
                    sealed.index_select(0, sealed_ids.long()),
                    buf.signs,
                    head_dim=self._spec.head_dim,
                    bits=bits,
                    dtype=torch.float32,
                    codec=buf.codec,
                )
        return scratch[0][1 : count + 1], scratch[1][1 : count + 1]

    def enable_sphere(
        self,
        blocks: int,
        *,
        per_kv_head: bool | None = None,
        rope_dim: int = 0,
    ) -> None:
        """Opt in before graph capture. Keep raw sink and window pages unconditionally."""
        self._sphere_blocks = require_int(blocks, "sphere_blocks", minimum=0)
        if self._sphere_blocks > 0 and not self.has_persistent_sphere_index:
            self.enable_persistent_sphere_index(per_kv_head=per_kv_head, rope_dim=rope_dim)

    def _rank_sealed(
        self,
        layer_id: int,
        buf: SealKVBuffers,
        q: Tensor,
        table: Tensor,
        lengths: Tensor,
        owners: Tensor | None = None,
        *,
        graph_mode: bool = False,
    ) -> Tensor:
        """Select logical sealed pages per query via Persistent SphereIndex + Tiled Top-K.

        Eliminates per-token sealed_k decompression and the 48 KiB SMEM / 4K token ceiling,
        scaling seamlessly to 1M-4M+ tokens. Always keeps raw Sink/Window pages intact.
        """
        from ayaka.ops.backends.cuda import kernels

        torch = require_torch(capability="sealkv")
        rows, num_heads, dim = q.shape
        batch, width = table.shape
        cap = self._sphere_blocks
        if not cap or width <= cap or not rows:
            return table if owners is None else table.index_select(0, owners)

        # Fast path: Persistent SphereIndex + 2-Stage Tiled Streaming Top-K (scales to 1M+ tokens!)
        # In graph_mode (CUDA Graph capture during startup_run), capture this path unconditionally
        # so replays immediately use Persistent SphereIndex once real blocks are sealed.
        if (
            self._index_centroids_q4 is not None
            and self._index_meta_fp16 is not None
            and (self._index_populated or graph_mode)
            and kernels.has_tiled_sphere()
        ):
            if (
                cap > kernels.SPHERE_MAX_SELECTED
            ):  # read every block instead of fewer than asked for
                return table if owners is None else table.index_select(0, owners)
            idx_heads = int(self._index_centroids_q4.shape[2])
            q_f = q.float()
            if idx_heads == 1:
                q_grp = q_f.mean(dim=1, keepdim=True)  # [rows, 1, D]
            else:
                group_size = num_heads // idx_heads
                q_grp = q_f.reshape(rows, idx_heads, group_size, dim).mean(dim=2)
            # Compute exact pre-RHT subspace norms when partial RoPE is active.
            if 0 < self._index_rope_dim < dim:
                q_rope_norm = (
                    q_grp[..., : self._index_rope_dim].square().sum(dim=-1).sqrt().contiguous()
                )
                q_nope_norm = (
                    q_grp[..., self._index_rope_dim :].square().sum(dim=-1).sqrt().contiguous()
                )
            else:
                q_rope_norm = None
                q_nope_norm = None
            q_rot = walsh_hadamard_transform(q_grp * buf.signs.float()).contiguous()
            bt_eff = table if owners is None else table.index_select(0, owners)
            nblocks = ((lengths + 15) // 16).clamp(0, width).to(torch.int32).contiguous()
            need_scratch = kernels.sphere_tiled_scratch_elems(rows, width, cap)
            sc_buf = self._tiled_scratch_scores
            idx_buf = self._tiled_scratch_indices
            if (
                sc_buf is None
                or idx_buf is None
                or int(sc_buf.numel()) < need_scratch
                or sc_buf.device != q.device
            ):
                sc_buf = torch.empty((need_scratch,), dtype=torch.float32, device=q.device)
                idx_buf = torch.empty((need_scratch,), dtype=torch.int32, device=q.device)
                self._tiled_scratch_scores = sc_buf
                self._tiled_scratch_indices = idx_buf
            selected = bt_eff.new_empty((rows, cap))
            counts = bt_eff.new_empty((rows,))
            kernels.sphere_select_tiled(
                q_rot,
                self._index_centroids_q4[layer_id],
                self._index_meta_fp16[layer_id],
                bt_eff,
                nblocks,
                sc_buf[:need_scratch],
                idx_buf[:need_scratch],
                selected,
                counts,
                top_k=cap,
                sink_blocks=0,
                local_blocks=0,
                rope_dim=self._index_rope_dim,
                cofetch=True,
                beta=1.0,
                q_rope_norm=q_rope_norm,
                q_nope_norm=q_nope_norm,
            )
            mask = torch.zeros((rows, width + 1), device=q.device, dtype=torch.bool)
            mask.scatter_(1, selected.long() + 1, True)
            return torch.where(mask[:, 1:] | (bt_eff >= 0) | (counts[:, None] < 0), bt_eff, 0)

        # Fallback for callers that populated sealed_k directly without seal_blocks().
        if (
            width * 5 > 49152
            or batch * width * self._spec.num_kv_heads * dim * 16 > 2**21
            or rows * width > 2**22
            or not kernels.has_signed_sphere()
        ):
            return table if owners is None else table.index_select(0, owners)
        flat = table.reshape(-1)
        records = buf.sealed_k.index_select(0, (-flat).clamp_min(0))
        keys = _unpack_records(records, buf.signs, dim, buf.k_bits, self._tables[buf.k_bits]).mean(
            2
        )
        rotated = walsh_hadamard_transform(keys.mean(1) * buf.signs)
        scale = rotated.abs().amax(-1, keepdim=True) / 7
        scale = torch.where(scale > 0, scale, 1.0)
        center = (
            walsh_hadamard_transform((rotated / scale).round().clamp(-7, 7) * scale) * buf.signs
        )
        radius = (keys - center[:, None]).square().sum(-1).amax(1).sqrt()
        half = radius.half()
        upper = torch.where(
            half.float() < radius, torch.nextafter(half, torch.full_like(half, float("inf"))), half
        )
        radii = torch.stack((torch.zeros_like(upper), upper), dim=-1)
        ids = -torch.arange(1, flat.numel() + 1, dtype=torch.int32, device=q.device).reshape_as(
            table
        )
        ids = torch.where(table < 0, ids, 0)
        if owners is not None:
            ids = ids.index_select(0, owners)
            table = table.index_select(0, owners)
        padded = torch.cat((center.new_zeros((1, dim)), center))
        margins = torch.cat((radii.new_zeros((1, 2)), radii))
        selected = table.new_empty((rows, cap))
        counts = table.new_empty(rows)
        nblocks = ((lengths + 15) // 16).clamp(0, width).int()
        kernels.sphere_topk_cofetch(
            q.float().mean(1),
            padded,
            ids,
            nblocks,
            selected,
            counts,
            top_k=cap,
            sink_blocks=0,
            local_blocks=0,
            sealed_centroids=padded,
            sealed_radii=margins,
        )
        mask = torch.zeros((rows, width + 1), device=q.device, dtype=torch.bool)
        mask.scatter_(1, selected.long() + 1, True)
        return torch.where(mask[:, 1:] | (table >= 0) | (counts[:, None] < 0), table, 0)

    def decode_attend(
        self,
        layer_id: int,
        q: Tensor,
        block_table: Tensor,
        kv_lengths: Tensor,
        out: Tensor,
        *,
        scale: float,
        window: int | None = None,
        sinks: Tensor | None = None,
        num_splits: int = 1,
        partial_o: Tensor | None = None,
        partial_m: Tensor | None = None,
        partial_l: Tensor | None = None,
        out_m: Tensor | None = None,
        out_l: Tensor | None = None,
        graph_mode: bool = False,
    ) -> None:
        """Run fused decode attention reading compressed sealed blocks directly on VRAM."""
        buf = self.buffers(layer_id)
        if q.device.type == "cuda":
            from ayaka.ops.backends.cuda import kernels as cuda_kernels

            if cuda_kernels.is_available() and (
                not self._spec.paired or cuda_kernels.has_sealkv_pairs()
            ):
                torch = require_torch(capability="sealkv")
                q_c = q.contiguous()
                bt = block_table.to(torch.int32).contiguous()
                lens = kv_lengths.to(torch.int32).contiguous()
                sinks_f32 = (
                    sinks.float().contiguous()
                    if sinks is not None and sinks.dtype != torch.float32
                    else (sinks.contiguous() if sinks is not None else None)
                )
                if self._sphere_blocks:
                    bt = self._rank_sealed(layer_id, buf, q_c, bt, lens, graph_mode=graph_mode)
                po, pm, pl = partial_o, partial_m, partial_l
                cnt: Tensor | None = None
                if num_splits > 1:
                    batch, heads, dim = int(q_c.shape[0]), int(q_c.shape[1]), int(q_c.shape[2])
                    if po is None or pm is None or pl is None:
                        po = torch.empty(
                            (batch, heads, num_splits, dim), dtype=torch.float32, device=q_c.device
                        )
                        pm = torch.empty(
                            (batch, heads, num_splits), dtype=torch.float32, device=q_c.device
                        )
                        pl = torch.empty(
                            (batch, heads, num_splits), dtype=torch.float32, device=q_c.device
                        )
                    cnt_key = (int(q_c.device.index or 0), batch, heads)
                    cnt = self._split_counters.get(cnt_key)
                    if cnt is None and not torch.cuda.is_current_stream_capturing():
                        fresh_cnt = torch.zeros(
                            (batch * heads,), dtype=torch.int32, device=q_c.device
                        )
                        self._split_counters[cnt_key] = fresh_cnt
                        cnt = fresh_cnt
                cuda_kernels.sealkv_paged_decode_splitkv(
                    q_c,
                    buf.raw_k,
                    buf.raw_v,
                    buf.sealed_k,
                    buf.sealed_v,
                    buf.signs,
                    bt,
                    lens,
                    out,
                    raw_layout=buf.layout,
                    k_bits=self._spec.native_format(buf.k_bits),
                    v_bits=self._spec.native_format(buf.v_bits),
                    scale=scale,
                    window=window,
                    sinks=sinks_f32,
                    num_splits=num_splits,
                    partial_o=po,
                    partial_m=pm,
                    partial_l=pl,
                    out_m=out_m,
                    out_l=out_l,
                    counters=cnt,
                )
                return

        if graph_mode:
            out.copy_(
                _tensor_attention(
                    q, buf, block_table, kv_lengths, self._tables, scale, window, sinks
                )
            )
            return

        ref = sealkv_decode_reference(
            q, buf, block_table, kv_lengths, scale=scale, window=window, sinks=sinks
        )
        out.copy_(ref)

    def ragged_attend(
        self,
        layer_id: int,
        q: Tensor,
        block_table: Tensor,
        kv_lengths: Tensor,
        request_of_row: Tensor,
        row_positions: Tensor,
        out: Tensor,
        *,
        scale: float,
        window: int | None = None,
        sinks: Tensor | None = None,
        has_sealed: bool = True,
        host_rows: tuple[int, ...] | None = None,
        host_lengths: tuple[int, ...] | None = None,
        unseal: SealKVUnsealPlan | None = None,
    ) -> None:
        """Run fused ragged PREFILL/VERIFY/MIXED attention directly over mixed Raw + Sealed VRAM.

        The fused kernel decodes a sealed block again for every few rows. A long chunk has
        hundreds of rows over the same blocks, so with ``unseal`` the blocks are decoded once
        into scratch and a kernel for raw blocks runs over them. The requests of a mixed step that
        only decode are not in ``unseal``: they are at the end and go to :meth:`decode_attend`.
        """
        buf = self.buffers(layer_id)
        if q.device.type == "cuda":
            from ayaka.ops.backends.cuda import kernels as cuda_kernels
            from ayaka.ops.backends.cuda._prefill import (
                decodes_at_the_end,
                fits_sdpa,
                prefill_sdpa,
                sdpa_beats_tiles,
            )

            if cuda_kernels.is_available() and (
                not self._spec.paired or cuda_kernels.has_sealkv_pairs()
            ):
                torch = require_torch(capability="sealkv")
                q_c = q.contiguous()
                bt = block_table.to(torch.int32).contiguous()
                lens = kv_lengths.to(torch.int32).contiguous()
                req_row = request_of_row.to(torch.int32).contiguous()
                pos = row_positions.to(torch.int32).contiguous()
                sinks_f32 = (
                    sinks.float().contiguous()
                    if sinks is not None and sinks.dtype != torch.float32
                    else (sinks.contiguous() if sinks is not None else None)
                )
                if decodes := decodes_at_the_end(host_rows):
                    rows = int(q_c.shape[0]) - decodes
                    self.decode_attend(
                        layer_id,
                        q_c[rows:],
                        bt[-decodes:],
                        lens[-decodes:],
                        out[rows:],
                        scale=scale,
                        window=window,
                        sinks=sinks,
                    )
                    q_c, out = q_c[:rows], out[:rows]
                    req_row, pos = req_row[:rows], pos[:rows]
                    bt, lens = bt[:-decodes], lens[:-decodes]
                    host_rows = host_rows[:-decodes] if host_rows else None
                    host_lengths = host_lengths[:-decodes] if host_lengths else None
                nhd = buf.layout is KVLayoutKind.NHD
                raw_k = buf.raw_k if nhd else buf.raw_k.permute(0, 2, 1, 3)
                raw_v = buf.raw_v if nhd else buf.raw_v.permute(0, 2, 1, 3)
                plain = q_c.dtype in (torch.float16, torch.bfloat16) and q_c.dtype == raw_k.dtype
                dense: tuple[tuple[int, ...], tuple[int, ...]] | None = None
                if (
                    plain
                    and sinks_f32 is None
                    and window is None
                    and host_rows is not None
                    and host_lengths is not None
                    and fits_sdpa(
                        host_rows,
                        host_lengths,
                        q_c.shape[1],
                        raw_k.shape[2],
                        q_c.shape[2],
                        SEALKV_BLOCK_SIZE,
                    )
                ):
                    dense = host_rows, host_lengths
                tiles = plain and cuda_kernels.has_ragged_tiles()
                if has_sealed and unseal is not None and unseal.fits(raw_k) and (tiles or dense):
                    raw_k = raw_k.index_select(0, unseal.raw)
                    raw_v = raw_v.index_select(0, unseal.raw)
                    for sealed, target, bits in (
                        (buf.sealed_k, raw_k, buf.k_bits),
                        (buf.sealed_v, raw_v, buf.v_bits),
                    ):
                        cuda_kernels.sealkv_unseal_blocks(
                            sealed,
                            buf.signs,
                            unseal.source,
                            unseal.target,
                            target,
                            layout=KVLayoutKind.NHD,
                            bits=self._spec.native_format(bits),
                        )
                    if dense is not None and not tiles:
                        prefill_sdpa(q_c, raw_k, raw_v, unseal.table, *dense, out, scale=scale)
                        return
                    cuda_kernels.paged_ragged_attention(
                        q_c,
                        raw_k,
                        raw_v,
                        unseal.table,
                        lens,
                        req_row,
                        pos,
                        out,
                        block_size=SEALKV_BLOCK_SIZE,
                        layout=KVLayoutKind.NHD,
                        is_fp8=False,
                        scale=scale,
                        window=window,
                        sinks=sinks_f32,
                    )
                    return
                if (
                    dense is not None
                    and not has_sealed
                    and (not tiles or sdpa_beats_tiles(*dense, q_c.shape[2]))
                ):
                    prefill_sdpa(q_c, raw_k, raw_v, bt, *dense, out, scale=scale)
                    return
                if not has_sealed:
                    # Fresh prefill has zero sealed blocks: bypass WHT overhead completely.
                    cuda_kernels.paged_ragged_attention(
                        q_c,
                        buf.raw_k,
                        buf.raw_v,
                        bt,
                        lens,
                        req_row,
                        pos,
                        out,
                        block_size=SEALKV_BLOCK_SIZE,
                        layout=buf.layout,
                        is_fp8=False,
                        scale=scale,
                        k_scale=1.0,
                        v_scale=1.0,
                        window=window,
                        sinks=sinks_f32,
                    )
                    return
                ranked = bool(
                    self._sphere_blocks
                    and bt.size(1) > self._sphere_blocks
                    and q_c.size(0) <= bt.size(0) * 8
                    and q_c.size(0) * bt.size(1) <= 2**22
                )
                if ranked:
                    lens = torch.minimum(lens.index_select(0, req_row), pos + 1)
                    bt = self._rank_sealed(layer_id, buf, q_c, bt, lens, req_row)
                    req_row = torch.arange(q_c.size(0), device=q_c.device, dtype=torch.int32)
                cuda_kernels.sealkv_paged_ragged_attention(
                    q_c,
                    buf.raw_k,
                    buf.raw_v,
                    buf.sealed_k,
                    buf.sealed_v,
                    buf.signs,
                    bt,
                    lens,
                    req_row,
                    pos,
                    out,
                    raw_layout=buf.layout,
                    k_bits=self._spec.native_format(buf.k_bits),
                    v_bits=self._spec.native_format(buf.v_bits),
                    scale=scale,
                    window=window,
                    sinks=sinks_f32,
                    shared_blocks=not ranked,
                )
                return

        ref = sealkv_ragged_reference(
            q,
            buf,
            block_table,
            kv_lengths,
            request_of_row,
            row_positions,
            scale=scale,
            window=window,
            sinks=sinks,
        )
        out.copy_(ref)

    def _slab_ids(self, ids: Tensor, *, destination: bool) -> tuple[int, ...]:
        """Validate physical IDs at the host descriptor boundary, before any native gather."""
        torch = require_torch(capability="sealkv")
        if ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected a vector of integer slab IDs")
        physical = ids.detach().cpu()
        values = tuple(int(physical[i].item()) for i in range(physical.numel()))
        if any(i <= 0 or i >= self._num_sealed_blocks for i in values):
            raise ValueError("invalid physical slab ID")
        if destination and len(set(values)) != len(values):
            raise ValueError("duplicate slab destination ID")
        return values

    def pack_rdma_slab(
        self,
        layer_id: int,
        sealed_block_ids: Tensor,
        *,
        align_bytes: int | None = None,
    ) -> tuple[Tensor, Tensor, RdmaSlabDescriptor]:
        """Gather non-contiguous sealed VRAM blocks into page-aligned RDMA/NVMe-oF slabs."""
        torch = require_torch(capability="sealkv")
        buf = self.buffers(layer_id)
        align = self._spec.rdma_align_bytes if align_bytes is None else align_bytes
        k_stride = sealkv_block_stride_bytes(
            self._spec.num_kv_heads, self._spec.head_dim, self._spec.k_bits
        )
        v_stride = sealkv_block_stride_bytes(
            self._spec.num_kv_heads, self._spec.head_dim, self._spec.v_bits
        )
        k_aligned = sealkv_rdma_aligned_stride(k_stride, align)
        v_aligned = sealkv_rdma_aligned_stride(v_stride, align)

        ids_tuple = self._slab_ids(sealed_block_ids, destination=False)
        num_blks = len(ids_tuple)
        k_slab = torch.zeros((num_blks, k_aligned), dtype=torch.uint8, device=buf.sealed_k.device)
        v_slab = torch.zeros((num_blks, v_aligned), dtype=torch.uint8, device=buf.sealed_v.device)

        if num_blks > 0:
            if buf.sealed_k.device.type == "cuda":
                from ayaka.ops.backends.cuda import kernels as cuda_kernels

                if cuda_kernels.is_available():
                    ids32 = sealed_block_ids.to(
                        device=buf.sealed_k.device, dtype=torch.int32
                    ).contiguous()
                    cuda_kernels.sealkv_rdma_pack_blocks(
                        buf.sealed_k,
                        ids32,
                        k_slab,
                        block_stride_bytes=k_stride,
                        aligned_stride_bytes=k_aligned,
                    )
                    cuda_kernels.sealkv_rdma_pack_blocks(
                        buf.sealed_v,
                        ids32,
                        v_slab,
                        block_stride_bytes=v_stride,
                        aligned_stride_bytes=v_aligned,
                    )
                else:
                    ids_long = sealed_block_ids.long()
                    k_slab[:, :k_stride].copy_(buf.sealed_k[ids_long].reshape(num_blks, k_stride))
                    v_slab[:, :v_stride].copy_(buf.sealed_v[ids_long].reshape(num_blks, v_stride))
            else:
                ids_long = sealed_block_ids.long()
                k_slab[:, :k_stride].copy_(buf.sealed_k[ids_long].reshape(num_blks, k_stride))
                v_slab[:, :v_stride].copy_(buf.sealed_v[ids_long].reshape(num_blks, v_stride))

        desc = RdmaSlabDescriptor(
            layer_id=layer_id,
            codec=self._spec.codec,
            k_bits=self._spec.k_bits,
            v_bits=self._spec.v_bits,
            block_ids=ids_tuple,
            k_device_ptr=int(k_slab.data_ptr()),
            v_device_ptr=int(v_slab.data_ptr()),
            k_block_stride_bytes=k_stride,
            v_block_stride_bytes=v_stride,
            k_aligned_stride_bytes=k_aligned,
            v_aligned_stride_bytes=v_aligned,
            k_total_bytes=int(k_slab.nbytes),
            v_total_bytes=int(v_slab.nbytes),
            align_bytes=align,
            is_sealed=True,
            fingerprint=self.fingerprint,
        )
        return k_slab, v_slab, desc

    def unpack_rdma_slab(
        self,
        layer_id: int,
        k_slab: Tensor,
        v_slab: Tensor,
        dst_sealed_block_ids: Tensor,
        descriptor: RdmaSlabDescriptor,
    ) -> None:
        """Scatter page-aligned RDMA/NVMe-oF slabs directly into paged sealed VRAM blocks."""
        buf = self.buffers(layer_id)
        num_blks = len(self._slab_ids(dst_sealed_block_ids, destination=True))
        if descriptor.codec != self._spec.codec:
            raise ValueError(
                f"RDMA slab codec {descriptor.codec!r} does not match "
                f"pool codec {self._spec.codec!r}"
            )
        torch = require_torch(capability="sealkv")
        if (
            descriptor.fingerprint != self.fingerprint
            or descriptor.layer_id != layer_id
            or not descriptor.is_sealed
            or len(descriptor.block_ids) != num_blks
            or any(i <= 0 for i in descriptor.block_ids)
            or (descriptor.k_bits, descriptor.v_bits) != (buf.k_bits, buf.v_bits)
        ):
            raise ValueError("incompatible SealKV slab descriptor")
        for slab, width, stride, aligned, total in (
            (
                k_slab,
                self._spec.k_record_bytes,
                descriptor.k_block_stride_bytes,
                descriptor.k_aligned_stride_bytes,
                descriptor.k_total_bytes,
            ),
            (
                v_slab,
                self._spec.v_record_bytes,
                descriptor.v_block_stride_bytes,
                descriptor.v_aligned_stride_bytes,
                descriptor.v_total_bytes,
            ),
        ):
            if (
                stride != width * self._spec.num_kv_heads
                or aligned != sealkv_rdma_aligned_stride(stride, descriptor.align_bytes)
                or slab.shape != (num_blks, aligned)
                or slab.nbytes != total
                or slab.dtype != torch.uint8
                or slab.device != buf.sealed_k.device
                or not slab.is_contiguous()
            ):
                raise ValueError("invalid SealKV slab geometry")
        if num_blks == 0:
            return
        if buf.sealed_k.device.type == "cuda":
            from ayaka.ops.backends.cuda import kernels as cuda_kernels

            if cuda_kernels.is_available():
                torch = require_torch(capability="sealkv")
                ids32 = dst_sealed_block_ids.to(
                    device=buf.sealed_k.device, dtype=torch.int32
                ).contiguous()
                cuda_kernels.sealkv_rdma_unpack_blocks(
                    k_slab.contiguous(),
                    ids32,
                    buf.sealed_k,
                    block_stride_bytes=descriptor.k_block_stride_bytes,
                    aligned_stride_bytes=descriptor.k_aligned_stride_bytes,
                )
                cuda_kernels.sealkv_rdma_unpack_blocks(
                    v_slab.contiguous(),
                    ids32,
                    buf.sealed_v,
                    block_stride_bytes=descriptor.v_block_stride_bytes,
                    aligned_stride_bytes=descriptor.v_aligned_stride_bytes,
                )
                return

        ids_long = dst_sealed_block_ids.long()
        k_stride = descriptor.k_block_stride_bytes
        v_stride = descriptor.v_block_stride_bytes
        buf.sealed_k[ids_long] = k_slab[:, :k_stride].reshape(
            num_blks, self._spec.num_kv_heads, self._spec.k_record_bytes
        )
        buf.sealed_v[ids_long] = v_slab[:, :v_stride].reshape(
            num_blks, self._spec.num_kv_heads, self._spec.v_record_bytes
        )

    def pack_superpage_v2(
        self,
        layer_id: int,
        sealed_block_ids: Tensor,
        *,
        out_slab: Tensor | None = None,
    ) -> tuple[Tensor, SuperPageV2Descriptor]:
        """Pack sealed K+V blocks interleaved per KV head into 4 KiB-aligned SuperPageV2 slabs."""
        torch = require_torch(capability="sealkv")
        buf = self.buffers(layer_id)
        k_rec = self._spec.k_record_bytes
        v_rec = self._spec.v_record_bytes
        payload = sealkv_superpage_payload_bytes(
            self._spec.num_kv_heads, self._spec.head_dim, self._spec.k_bits, self._spec.v_bits
        )
        sp_bytes = sealkv_superpage_bytes(
            self._spec.num_kv_heads, self._spec.head_dim, self._spec.k_bits, self._spec.v_bits
        )
        ids_tuple = self._slab_ids(sealed_block_ids, destination=False)
        num_blks = len(ids_tuple)
        slab = (
            out_slab
            if out_slab is not None
            else torch.zeros((num_blks, sp_bytes), dtype=torch.uint8, device=buf.sealed_k.device)
        )
        if num_blks > 0:
            used_cuda = False
            if buf.sealed_k.device.type == "cuda":
                from ayaka.ops.backends.cuda import kernels as cuda_kernels

                if cuda_kernels.is_available() and cuda_kernels.has_tiled_sphere():
                    ids32 = sealed_block_ids.to(
                        device=buf.sealed_k.device, dtype=torch.int32
                    ).contiguous()
                    cuda_kernels.sealkv_superpage_pack(
                        buf.sealed_k,
                        buf.sealed_v,
                        ids32,
                        slab,
                        num_kv_heads=self._spec.num_kv_heads,
                        k_rec_bytes=k_rec,
                        v_rec_bytes=v_rec,
                        superpage_bytes=sp_bytes,
                    )
                    used_cuda = True
            if not used_cuda:
                ids_long = sealed_block_ids.long()
                k_sel = buf.sealed_k[ids_long]  # [N, H_kv, k_rec]
                v_sel = buf.sealed_v[ids_long]  # [N, H_kv, v_rec]
                interleaved = torch.cat((k_sel, v_sel), dim=-1).reshape(num_blks, payload)
                slab[:, :payload].copy_(interleaved)
                if sp_bytes > payload:
                    slab[:, payload:].zero_()

        desc = SuperPageV2Descriptor(
            layer_id=layer_id,
            codec=self._spec.codec,
            k_bits=self._spec.k_bits,
            v_bits=self._spec.v_bits,
            block_ids=ids_tuple,
            k_rec_bytes=k_rec,
            v_rec_bytes=v_rec,
            payload_bytes=payload,
            superpage_bytes=sp_bytes,
            fingerprint=self.fingerprint,
        )
        return slab, desc

    def unpack_superpage_v2(
        self,
        layer_id: int,
        superpage_slab: Tensor,
        dst_sealed_block_ids: Tensor,
        descriptor: SuperPageV2Descriptor,
    ) -> None:
        """Unpack interleaved K+V SuperPageV2 slabs directly into paged sealed VRAM blocks."""
        buf = self.buffers(layer_id)
        num_blks = len(self._slab_ids(dst_sealed_block_ids, destination=True))
        if (
            descriptor.codec != self._spec.codec
            or descriptor.fingerprint != self.fingerprint
            or descriptor.layer_id != layer_id
            or len(descriptor.block_ids) != num_blks
        ):
            raise ValueError("incompatible SealKV SuperPageV2 descriptor")
        if num_blks == 0:
            return
        if buf.sealed_k.device.type == "cuda":
            from ayaka.ops.backends.cuda import kernels as cuda_kernels

            if cuda_kernels.is_available() and cuda_kernels.has_tiled_sphere():
                torch = require_torch(capability="sealkv")
                ids32 = dst_sealed_block_ids.to(
                    device=buf.sealed_k.device, dtype=torch.int32
                ).contiguous()
                cuda_kernels.sealkv_superpage_unpack(
                    superpage_slab.contiguous(),
                    ids32,
                    buf.sealed_k,
                    buf.sealed_v,
                    num_kv_heads=self._spec.num_kv_heads,
                    k_rec_bytes=descriptor.k_rec_bytes,
                    v_rec_bytes=descriptor.v_rec_bytes,
                    superpage_bytes=descriptor.superpage_bytes,
                )
                return
        ids_long = dst_sealed_block_ids.long()
        kv_stride = descriptor.k_rec_bytes + descriptor.v_rec_bytes
        views = superpage_slab[:, : descriptor.payload_bytes].reshape(
            num_blks, self._spec.num_kv_heads, kv_stride
        )
        buf.sealed_k[ids_long] = views[:, :, : descriptor.k_rec_bytes]
        buf.sealed_v[ids_long] = views[:, :, descriptor.k_rec_bytes :]


def sealkv_cold_smem_attention(
    q: Tensor,
    cold_k_slab: Tensor,
    cold_v_slab: Tensor,
    cold_offsets: Tensor,
    signs: Tensor,
    *,
    num_kv_heads: int,
    k_bits: int,
    v_bits: int,
    scale: float,
    hot_o: Tensor | None = None,
    hot_m: Tensor | None = None,
    hot_l: Tensor | None = None,
    out: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Breakthrough 1: Zero-HBM Compute-in-Finish Cold SealKV Attention directly in SMEM.

    ``cold_k_slab`` and ``cold_v_slab`` may reside in pinned host memory (zero-copy UVA) or
    on GPU, each shaped ``[total_cold_blocks, aligned_stride_bytes]`` (uint8). Returns
    ``(out, out_m, out_l)`` without allocating any GPU HBM for the cold KV blocks.
    """
    import ctypes

    from ayaka.utils.native_lib import load_native_kernels

    torch = require_torch(capability="sealkv")
    batch, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    out_t = out if out is not None else torch.empty_like(q)
    out_m = torch.empty((batch, num_heads), dtype=torch.float32, device=q.device)
    out_l = torch.empty((batch, num_heads), dtype=torch.float32, device=q.device)
    k_stride = int(cold_k_slab.shape[-1])
    v_stride = int(cold_v_slab.shape[-1])

    if q.device.type == "cuda":
        lib = load_native_kernels()
        if lib is not None and hasattr(lib, "ayaka_sealkv_cold_smem_attention"):
            vp = ctypes.c_void_p
            i32 = ctypes.c_int32
            f32 = ctypes.c_float
            fn = lib.ayaka_sealkv_cold_smem_attention
            fn.argtypes = [
                vp,
                vp,
                vp,
                vp,
                vp,
                vp,
                vp,
                vp,
                vp,
                vp,
                vp,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                f32,
                vp,
            ]
            fn.restype = i32
            dtype_map = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}
            q_c = q.contiguous()
            off_c = cold_offsets.to(device=q.device, dtype=torch.int32).contiguous()
            signs_c = signs.to(device=q.device, dtype=torch.float32).contiguous()
            ho_ptr = hot_o.contiguous().data_ptr() if hot_o is not None else 0
            hm_ptr = hot_m.contiguous().data_ptr() if hot_m is not None else 0
            hl_ptr = hot_l.contiguous().data_ptr() if hot_l is not None else 0
            stream_ptr = int(torch.cuda.current_stream(q.device).cuda_stream)
            rc = int(
                fn(
                    vp(q_c.data_ptr()),
                    vp(cold_k_slab.contiguous().data_ptr()),
                    vp(cold_v_slab.contiguous().data_ptr()),
                    vp(off_c.data_ptr()),
                    vp(signs_c.data_ptr()),
                    vp(ho_ptr),
                    vp(hm_ptr),
                    vp(hl_ptr),
                    vp(out_t.data_ptr()),
                    vp(out_m.data_ptr()),
                    vp(out_l.data_ptr()),
                    batch,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    k_stride,
                    v_stride,
                    k_bits,
                    v_bits,
                    dtype_map[q_c.dtype],
                    f32(scale),
                    vp(stream_ptr),
                )
            )
            if rc != 0:
                raise RuntimeError(f"ayaka_sealkv_cold_smem_attention failed with status {rc}")
            return out_t, out_m, out_l

    # Exact PyTorch fallback for CPU / uncompiled environments
    k_rec_bytes = sealkv_record_bytes(head_dim, k_bits)
    v_rec_bytes = sealkv_record_bytes(head_dim, v_bits)
    group_size = num_heads // num_kv_heads
    off_cpu = cold_offsets.detach().cpu()
    offsets = [int(off_cpu[i].item()) for i in range(int(off_cpu.numel()))]
    signs_cpu = signs.detach().cpu().float()
    for b in range(batch):
        lo, hi = offsets[b], offsets[b + 1]
        if hi <= lo:
            if hot_o is not None and hot_m is not None and hot_l is not None:
                out_t[b].copy_(hot_o[b].to(out_t.dtype))
                out_m[b].copy_(hot_m[b])
                out_l[b].copy_(hot_l[b])
            else:
                out_t[b].zero_()
                out_m[b].fill_(float("-inf"))
                out_l[b].zero_()
            continue
        k_slice = (
            cold_k_slab[lo:hi, : num_kv_heads * k_rec_bytes]
            .detach()
            .cpu()
            .reshape(hi - lo, num_kv_heads, k_rec_bytes)
        )
        v_slice = (
            cold_v_slab[lo:hi, : num_kv_heads * v_rec_bytes]
            .detach()
            .cpu()
            .reshape(hi - lo, num_kv_heads, v_rec_bytes)
        )
        k_un = sealkv_unseal_reference(
            k_slice, signs_cpu, head_dim=head_dim, bits=k_bits, dtype=torch.float32
        ).reshape(-1, num_kv_heads, head_dim)
        v_un = sealkv_unseal_reference(
            v_slice, signs_cpu, head_dim=head_dim, bits=v_bits, dtype=torch.float32
        ).reshape(-1, num_kv_heads, head_dim)
        k_exp = k_un.repeat_interleave(group_size, dim=1)
        v_exp = v_un.repeat_interleave(group_size, dim=1)
        qb = q[b].detach().cpu().float() * scale
        scores = torch.einsum("hd,thd->ht", qb, k_exp)
        m_c = scores.max(dim=-1).values
        p_c = torch.exp(scores - m_c.unsqueeze(-1))
        l_c = p_c.sum(dim=-1)
        o_c = torch.einsum("ht,thd->hd", p_c, v_exp)
        if hot_o is not None and hot_m is not None and hot_l is not None:
            hm = hot_m[b].detach().cpu().float()
            hl = hot_l[b].detach().cpu().float()
            ho = hot_o[b].detach().cpu().float()
            m_tot = torch.maximum(hm, m_c)
            wh = torch.where(hl > 0, torch.exp(hm - m_tot), torch.zeros_like(hm))
            wc = torch.where(l_c > 0, torch.exp(m_c - m_tot), torch.zeros_like(l_c))
            l_tot = hl * wh + l_c * wc
            merged = (ho * (hl * wh).unsqueeze(-1) + o_c * wc.unsqueeze(-1)) / l_tot.clamp(
                min=1e-12
            ).unsqueeze(-1)
            out_t[b].copy_(merged.to(device=q.device, dtype=out_t.dtype))
            out_m[b].copy_(m_tot.to(q.device))
            out_l[b].copy_(l_tot.to(q.device))
        else:
            out_t[b].copy_(
                (o_c / l_c.clamp(min=1e-12).unsqueeze(-1)).to(device=q.device, dtype=out_t.dtype)
            )
            out_m[b].copy_(m_c.to(q.device))
            out_l[b].copy_(l_c.to(q.device))
    return out_t, out_m, out_l


def sealkv_cold_smem_attention_v2(
    q: Tensor,
    cold_superpage_slab: Tensor,
    cold_slot_ids: Tensor,
    cold_counts: Tensor,
    signs: Tensor,
    *,
    num_kv_heads: int,
    k_bits: int,
    v_bits: int,
    scale: float,
    codec: str = SEALKV_K4V2_CODEC,
    hot_o: Tensor | None = None,
    hot_m: Tensor | None = None,
    hot_l: Tensor | None = None,
    out: Tensor | None = None,
    out_m: Tensor | None = None,
    out_l: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """FlashCore v2 GQA-tiled, register-prefetched Cold UVA SuperPageV2 attention + merge."""
    torch = require_torch(capability="sealkv")
    batch, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    out_t = out if out is not None else torch.empty_like(q)
    out_m_t = (
        out_m
        if out_m is not None
        else torch.empty((batch, num_heads), dtype=torch.float32, device=q.device)
    )
    out_l_t = (
        out_l
        if out_l is not None
        else torch.empty((batch, num_heads), dtype=torch.float32, device=q.device)
    )
    sp_bytes = int(cold_superpage_slab.shape[-1])
    paired = codec == SEALKV_V2_K4V2_CODEC
    k_fmt = k_bits + 100 if paired else k_bits
    v_fmt = v_bits + 100 if paired else v_bits

    if q.device.type == "cuda":
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        if cuda_kernels.is_available() and cuda_kernels.has_tiled_sphere():
            cuda_kernels.sealkv_cold_smem_attention_v2(
                q.contiguous(),
                cold_superpage_slab.contiguous(),
                cold_slot_ids.to(device=q.device, dtype=torch.int32).contiguous(),
                cold_counts.to(device=q.device, dtype=torch.int32).contiguous(),
                signs.to(device=q.device, dtype=torch.float32).contiguous(),
                out_t,
                num_kv_heads=num_kv_heads,
                superpage_bytes=sp_bytes,
                k_format=k_fmt,
                v_format=v_fmt,
                scale=scale,
                hot_o=hot_o.contiguous() if hot_o is not None else None,
                hot_m=hot_m.contiguous() if hot_m is not None else None,
                hot_l=hot_l.contiguous() if hot_l is not None else None,
                out_m=out_m_t,
                out_l=out_l_t,
            )
            return out_t, out_m_t, out_l_t

    # Exact PyTorch CPU fallback
    k_rec = sealkv_record_bytes(head_dim, k_bits)
    v_rec = sealkv_record_bytes(head_dim, v_bits)
    kv_stride = k_rec + v_rec
    payload = num_kv_heads * kv_stride
    group_size = num_heads // num_kv_heads
    slots_cpu = cold_slot_ids.detach().cpu()
    counts_cpu = cold_counts.detach().cpu()
    slab_cpu = cold_superpage_slab.detach().cpu()
    signs_cpu = signs.detach().cpu().float()
    for b in range(batch):
        n_cold = int(counts_cpu[b].item())
        valid_slots = [
            int(slots_cpu[b, i].item())
            for i in range(min(n_cold, int(slots_cpu.shape[1])))
            if int(slots_cpu[b, i].item()) >= 0
        ]
        if not valid_slots:
            if hot_o is not None and hot_m is not None and hot_l is not None:
                if hot_o is not out_t:
                    out_t[b].copy_(hot_o[b].to(out_t.dtype))
                out_m_t[b].copy_(hot_m[b])
                out_l_t[b].copy_(hot_l[b])
            else:
                out_t[b].zero_()
                out_m_t[b].fill_(float("-inf"))
                out_l_t[b].zero_()
            continue
        sp_views = slab_cpu[valid_slots, :payload].reshape(
            len(valid_slots), num_kv_heads, kv_stride
        )
        k_slice = sp_views[:, :, :k_rec].contiguous()
        v_slice = sp_views[:, :, k_rec:].contiguous()
        k_un = sealkv_unseal_reference(
            k_slice, signs_cpu, head_dim=head_dim, bits=k_bits, codec=codec, dtype=torch.float32
        ).reshape(-1, num_kv_heads, head_dim)
        v_un = sealkv_unseal_reference(
            v_slice, signs_cpu, head_dim=head_dim, bits=v_bits, codec=codec, dtype=torch.float32
        ).reshape(-1, num_kv_heads, head_dim)
        k_exp = k_un.repeat_interleave(group_size, dim=1)
        v_exp = v_un.repeat_interleave(group_size, dim=1)
        qb = q[b].detach().cpu().float() * scale
        scores = torch.einsum("hd,thd->ht", qb, k_exp)
        m_c = scores.max(dim=-1).values
        p_c = torch.exp(scores - m_c.unsqueeze(-1))
        l_c = p_c.sum(dim=-1)
        o_c = torch.einsum("ht,thd->hd", p_c, v_exp)
        if hot_o is not None and hot_m is not None and hot_l is not None:
            hm = hot_m[b].detach().cpu().float()
            hl = hot_l[b].detach().cpu().float()
            ho = hot_o[b].detach().cpu().float()
            m_tot = torch.maximum(hm, m_c)
            wh = torch.where(hl > 0, torch.exp(hm - m_tot), torch.zeros_like(hm))
            wc = torch.where(l_c > 0, torch.exp(m_c - m_tot), torch.zeros_like(l_c))
            l_tot = hl * wh + l_c * wc
            merged = (ho * (hl * wh).unsqueeze(-1) + o_c * wc.unsqueeze(-1)) / l_tot.clamp(
                min=1e-12
            ).unsqueeze(-1)
            out_t[b].copy_(merged.to(device=q.device, dtype=out_t.dtype))
            out_m_t[b].copy_(m_tot.to(q.device))
            out_l_t[b].copy_(l_tot.to(q.device))
        else:
            out_t[b].copy_(
                (o_c / l_c.clamp(min=1e-12).unsqueeze(-1)).to(device=q.device, dtype=out_t.dtype)
            )
            out_m_t[b].copy_(m_c.to(q.device))
            out_l_t[b].copy_(l_c.to(q.device))
    return out_t, out_m_t, out_l_t
