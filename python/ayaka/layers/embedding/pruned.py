"""Universal multi-precision exact pruned output head (bit-planar 1+1+1+1 progressive cascade).

Supports all 9 ``ExpertWeightFormat`` head encodings (``FP32``, ``BF16``, ``FP16``,
``FP8_BLOCK128``, ``FP8_CHANNEL``, ``INT4_G128_SYM``, ``INT4_G128_ASYM``, ``MXFP4_BLK32``,
``NVFP4_BLK16``), batched decode ``B = 1..4``, greedy ``argmax``, exact ``topk``
(``1 <= k <= 64``), exact ``min_p`` pruning, and native ``llguidance`` token bitmask
filtering with bit-exact smallest-ID tie-breaking matching the dense native head.

For each row ``w`` of the head, centered around mean ``mu`` and deflated by rank-``_RANK``
orthonormal directions ``P``::

    w = mu + (coords_i8 * coord_scale) @ P + residual

When ``dim >= 256`` and ``dim % 256 == 0``, the residual is rotated by a deterministic
orthogonal 2-Stage Strided Block-RHT (``H_256 x 2``) that flattens heavy-tailed activation
and weight outliers, then quantized into 4 bit-planes (``plane0`` = MSB .. ``plane3`` = LSB)
sharing one unified lane-swizzled ``[tiles16, dim // 256, 32, 4]`` layout across Ampere,
Ada, Hopper (``mma.b1.xor.popc``), and Blackwell (``mma.s8``):

- Tier-0 exact seed evaluates up to 512 hot vocabulary rows before Pass 1 to establish a
  sharp initial threshold ``tau_0``.
- Pass 1 scans ``plane0`` + ``coords_i8`` + ``meta1`` ONCE for all ``B = 1..4`` rows using
  1-MMA ``q_int8`` for ``dim < 4096`` (half the MMA instructions of 16-bit Pass 1) and
  adaptive ``q_int16`` for ``dim >= 4096`` (eliminating Stage-4 ``plane0``/``plane1`` re-reads).
- Passes 2, 3, and 4 progressively refine surviving rows (``q_int8`` on Stage 2 when Pass 1
  used ``q_int8`` else ``q_int16``, ``q_int16`` on Stage 3 with Stage-3 re-seed, and pure
  ``q_int16`` on Stage 4).
- Pass 5 verifies surviving rows with vectorized ``uint4`` warp-per-row native dot products
  (matching ``ayaka_linear_f32`` reduction order bit-for-bit in FP32).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast

import torch
from torch import nn

from ayaka.core.errors import BackendError
from ayaka.memory.expert_format import ExpertWeightFormat
from ayaka.ops.sampling import DrawStream

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ayaka.ops.sampling import SamplingOps
    from ayaka.sampling.batch import SamplingBatch

__all__ = ["PrunedHead", "PrunedHeadDescriptor"]

#: Directions kept in INT8 per-row scaled coordinates beside the 4 bit-planes.
_RANK: Final = 64
#: Elements unpacked to float32 at a time while building the index.
_CHUNK_ELEMENTS: Final = 2**22
#: Candidate uniform 4-bit step multiples tried per row (in units of residual RMS).
_STEPS: Final = (0.28, 0.30, 0.32, 0.34, 0.37, 0.41)
#: Covers float32 sum rounding relative to the norms that are multiplied.
_SUM_SLACK: Final = 2.0**-12
#: Covers norm rounding computed during index construction.
_NORM_SLACK: Final = 1.0 + 2.0**-10
#: Maximum hot vocabulary rows pre-evaluated in Tier-0 before Pass 1.
_MAX_TIER0: Final = 512
#: Deterministic Rademacher sign seeds matching ``csrc/ops/pruned_head.cu`` bit-for-bit.
_RHT_SEED1: Final = 0x13579BDF
_RHT_SEED2: Final = 0x2468ACE1

_FLOAT_DTYPE_TO_FORMAT: Final[dict[torch.dtype, ExpertWeightFormat]] = {
    torch.float32: ExpertWeightFormat.FP32,
    torch.bfloat16: ExpertWeightFormat.BF16,
    torch.float16: ExpertWeightFormat.FP16,
}


@dataclass(frozen=True, slots=True)
class PrunedHeadDescriptor:
    """Self-contained description of an output head weight that :class:`PrunedHead` can index."""

    weight: torch.Tensor
    weight_format: ExpertWeightFormat | None = None
    scales: torch.Tensor | None = None
    zeros: torch.Tensor | None = None
    group_size: int = 0
    zp_offset: int = 0
    global_scale: float = 1.0
    logit_softcap: float | None = None

    def resolved_shape(self) -> tuple[int, int]:
        """Return ``(vocab_size, hidden_size)`` of the described head."""
        _, vocab, dim, _ = _infer_head_shape_and_format(
            self.weight,
            weight_format=self.weight_format,
            scales=self.scales,
            zeros=self.zeros,
            group_size=self.group_size,
        )
        return vocab, dim


def _align16(n: int) -> int:
    return (n + 15) & ~15


def _rht_signs(dim: int, seed: int, device: torch.device) -> torch.Tensor:
    """Deterministic ±1 Rademacher sign vector matching ``rht_sign()`` in CUDA bit-for-bit."""
    k = torch.arange(dim, dtype=torch.int64, device=device)
    h = ((k * 0x9E3779B1) & 0xFFFFFFFF) ^ seed
    h = h ^ (h >> 16)
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h = h ^ (h >> 13)
    return torch.where((h & 1) != 0, -1.0, 1.0).to(torch.float32)


def _fwht_256(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal 256-point Walsh-Hadamard transform on the last dim (matches ``fwht_256``)."""
    lead = x.shape[:-1]
    y = x
    for shift in range(8):
        stride = 1 << shift
        y = y.reshape(*lead, 256 // (2 * stride), 2, stride)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*lead, 256)
    return y * 0.0625


def _apply_rht_rows(rows: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Apply the orthogonal 2-Stage Strided Block-RHT (``H_256 x 2``) to ``[N, dim]`` float32."""
    n_rows, dim = int(rows.shape[0]), int(rows.shape[1])
    n_blks = dim // 256
    if n_blks == 1:
        return _fwht_256(rows * s1)
    y = _fwht_256((rows * s1).reshape(n_rows, n_blks, 256))
    y = y.transpose(1, 2).reshape(n_rows, dim)
    return _fwht_256((y * s2).reshape(n_rows, n_blks, 256)).reshape(n_rows, dim)


def _infer_head_shape_and_format(
    weight: torch.Tensor,
    *,
    weight_format: ExpertWeightFormat | None,
    scales: torch.Tensor | None,
    zeros: torch.Tensor | None,
    group_size: int,
) -> tuple[ExpertWeightFormat, int, int, int]:
    """Return ``(format, vocab, hidden_dim, resolved_group_size)`` or raise ``ValueError``."""
    if weight.ndim != 2 or weight.shape[0] <= 0:
        raise ValueError(f"pruned head weight must be 2D with vocab > 0, got {list(weight.shape)}")
    vocab = int(weight.shape[0])
    if weight_format is None:
        inferred = _FLOAT_DTYPE_TO_FORMAT.get(weight.dtype)
        if inferred is None:
            raise ValueError(
                f"pruned head requires explicit weight_format for non-float dtype {weight.dtype}"
            )
        weight_format = inferred

    if weight_format.is_float:
        expected_dtype = {
            ExpertWeightFormat.FP32: torch.float32,
            ExpertWeightFormat.BF16: torch.bfloat16,
            ExpertWeightFormat.FP16: torch.float16,
        }[weight_format]
        if weight.dtype != expected_dtype:
            raise ValueError(
                f"format {weight_format.name} expects dtype {expected_dtype}, got {weight.dtype}"
            )
        return weight_format, vocab, int(weight.shape[1]), 0

    if scales is None:
        raise ValueError(f"format {weight_format.name} requires scales tensor")

    if weight_format in (ExpertWeightFormat.FP8_BLOCK128, ExpertWeightFormat.FP8_CHANNEL):
        if weight.dtype != torch.float8_e4m3fn:
            raise ValueError(f"{weight_format.name} expects float8_e4m3fn, got {weight.dtype}")
        dim = int(weight.shape[1])
        return (
            weight_format,
            vocab,
            dim,
            128 if weight_format is ExpertWeightFormat.FP8_BLOCK128 else 0,
        )

    if weight_format in (ExpertWeightFormat.INT4_G128_SYM, ExpertWeightFormat.INT4_G128_ASYM):
        if weight.dtype != torch.int32:
            raise ValueError(f"{weight_format.name} expects packed_k int32, got {weight.dtype}")
        if weight_format is ExpertWeightFormat.INT4_G128_ASYM and zeros is None:
            raise ValueError("INT4_G128_ASYM pruned head requires uint8 zeros tensor")
        dim = int(weight.shape[1]) * 8
        g = group_size if group_size > 0 else 128
        if g <= 0 or dim % g != 0:
            raise ValueError(f"INT4 pruned head dim {dim} must be divisible by group_size {g}")
        return weight_format, vocab, dim, g

    if weight_format in (ExpertWeightFormat.MXFP4_BLK32, ExpertWeightFormat.NVFP4_BLK16):
        if weight.dtype != torch.uint8:
            raise ValueError(f"{weight_format.name} expects uint8 blocks, got {weight.dtype}")
        dim = int(weight.shape[1]) * 2
        g = 32 if weight_format is ExpertWeightFormat.MXFP4_BLK32 else 16
        return weight_format, vocab, dim, g

    raise ValueError(f"unsupported pruned head format {weight_format!r}")


def _can_tile_planes(device: torch.device, dim: int, *, allow_blackwell: bool) -> bool:
    if device.type != "cuda" or dim % 256 != 0:
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 8 if allow_blackwell else (8 <= major < 10)


def _pack_bitplane(bits: torch.Tensor) -> torch.Tensor:
    """Pack boolean/uint8 ``[N, D]`` (``D % 32 == 0``) into ``[N, D // 32]`` uint32."""
    n_rows, dim = int(bits.shape[0]), int(bits.shape[1])
    b = bits.reshape(n_rows, dim // 32, 32).to(torch.int64)
    shifts = torch.arange(32, dtype=torch.int64, device=bits.device)
    packed_i64 = (b << shifts).sum(dim=-1)
    return packed_i64.to(torch.uint32).contiguous()


def _swizzle_plane(plane: torch.Tensor, vocab: int, dim: int) -> torch.Tensor:
    """Lane-swizzle ``[vocab, dim // 32]`` uint32 into ``[tiles16, dim // 256, 32, 4]``."""
    words = dim // 32
    tiles16 = (vocab + 15) // 16
    pad_rows = tiles16 * 16 - vocab
    padded = (
        torch.cat(
            (plane, torch.zeros((pad_rows, words), dtype=torch.uint32, device=plane.device)),
            dim=0,
        )
        if pad_rows > 0
        else plane
    )
    return (
        padded.reshape(tiles16, 2, 8, dim // 256, 2, 4)
        .permute(0, 3, 2, 5, 4, 1)
        .reshape(tiles16, dim // 256, 32, 4)
        .contiguous()
    )


class PrunedHead(nn.Module):
    """Universal bit-exact pruned output head for ``argmax``, ``topk`` (``<= 64``), and ``min_p``.

    Args:
        weight: Native head weights on a CUDA device. Kept by reference, never copied.
            - Float formats: ``[vocab, hidden]`` in ``FP32``, ``BF16``, or ``FP16``.
            - FP8 formats: ``[vocab, hidden]`` ``float8_e4m3fn`` with ``scales``.
            - INT4 formats: ``[vocab, hidden // 8]`` ``int32`` (``packed_k``) with ``scales``
              (and uint8 ``zeros`` for asymmetric).
            - MXFP4 / NVFP4: ``[vocab, hidden // 2]`` ``uint8`` with uint8 ``scales``.
        weight_format: Explicit :class:`ExpertWeightFormat`; inferred from ``weight.dtype`` for
            unquantized float weights.
        scales: Per-block / per-channel / per-group scale tensor (required for quantized heads).
        zeros: Per-group uint8 zero-point tensor (required for ``INT4_G128_ASYM``).
        group_size: Quantization group size for INT4 (default ``128``).
        zp_offset: Zero-point offset for asymmetric INT4 (``0`` or ``1``).
        global_scale: Tensor global scale for ``NVFP4_BLK16`` (default ``1.0``).
        logit_softcap: Optional positive ``C`` for ``C * tanh(z / C)``.
        use_rht: Enable 2-Stage Strided Block-RHT when ``dim >= 256`` and ``dim % 256 == 0``
            (default ``True`` when the v3 kernel is built).
        max_batch: Initial scratch capacity in batch rows (``1..4``; auto-grows outside graphs
            via :meth:`ensure_batch`).
    """

    plane0: torch.Tensor
    plane1: torch.Tensor
    plane2: torch.Tensor
    plane3: torch.Tensor
    coords: torch.Tensor
    meta1: torch.Tensor
    meta234: torch.Tensor
    basis: torch.Tensor
    mean: torch.Tensor
    tier0_rows: torch.Tensor
    work: torch.Tensor
    state: torch.Tensor

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        weight_format: ExpertWeightFormat | None = None,
        scales: torch.Tensor | None = None,
        zeros: torch.Tensor | None = None,
        group_size: int = 0,
        zp_offset: int = 0,
        global_scale: float = 1.0,
        logit_softcap: float | None = None,
        use_rht: bool | None = None,
        max_batch: int = 1,
    ) -> None:
        super().__init__()
        if logit_softcap is not None and (not math.isfinite(logit_softcap) or logit_softcap <= 0.0):
            raise ValueError(f"logit_softcap must be finite and positive, got {logit_softcap}")
        if not (weight.is_cuda and weight.is_contiguous()):
            raise ValueError(
                "a pruned head needs a contiguous weight on a CUDA device, with a width of at "
                f"least {_RANK} that is a multiple of 32; "
                f"got {weight.dtype} {list(weight.shape)} on {weight.device}"
            )
        wfmt, vocab, dim, resolved_g = _infer_head_shape_and_format(
            weight,
            weight_format=weight_format,
            scales=scales,
            zeros=zeros,
            group_size=group_size,
        )
        if dim < _RANK or dim % 32 != 0:
            raise ValueError(f"pruned head width must be >= {_RANK} and divisible by 32; got {dim}")
        if scales is not None and (not scales.is_cuda or not scales.is_contiguous()):
            scales = scales.to(weight.device).contiguous()
        if zeros is not None and (not zeros.is_cuda or not zeros.is_contiguous()):
            zeros = zeros.to(weight.device).contiguous()

        from ayaka.ops.backends.cuda import kernels

        if not kernels.has_pruned_head():
            raise BackendError("the native CUDA kernels were built without pruned_head")
        if max_batch < 1 or max_batch > kernels.PRUNED_HEAD_MAX_BATCH:
            raise ValueError(f"max_batch out of supported range: {max_batch}")

        # Keep native head references outside nn.Module parameter tree so state_dict() stays empty.
        self._head: tuple[torch.Tensor, ...] = (weight,)
        self._scales: tuple[torch.Tensor, ...] = () if scales is None else (scales,)
        self._zeros: tuple[torch.Tensor, ...] = () if zeros is None else (zeros,)
        self.weight_format = wfmt
        self.vocab_size = vocab
        self.hidden_size = dim
        self.group_size = resolved_g
        self.zp_offset = int(zp_offset)
        self.global_scale = float(global_scale)
        self.logit_softcap: float | None = None if logit_softcap is None else float(logit_softcap)
        self._use_rht = (
            bool(use_rht if use_rht is not None else True) and dim >= 256 and dim % 256 == 0
        )
        self._planes_tiled = _can_tile_planes(weight.device, dim, allow_blackwell=True)
        self._max_batch = max_batch
        # Lazy sampling scratch (kept out of buffers() so index_bytes() matches buffer footprint).
        self._sample_cap: int = 0
        self._sample_ids: torch.Tensor | None = None
        self._sample_vals: torch.Tensor | None = None
        self._sample_u: torch.Tensor | None = None
        self._sample_pos: torch.Tensor | None = None
        self._minp_ids: torch.Tensor | None = None
        self._minp_vals: torch.Tensor | None = None
        self._minp_zeros_k: torch.Tensor | None = None
        self._minp_ones_p: torch.Tensor | None = None

        words = dim // 32
        dev = weight.device
        rht_s1 = _rht_signs(dim, _RHT_SEED1, dev) if self._use_rht else None
        rht_s2 = _rht_signs(dim, _RHT_SEED2, dev) if self._use_rht else None

        with torch.inference_mode(False), torch.no_grad():
            mean = self._mean_row()
            basis = self._directions(mean, _RANK)
            p0_raw = torch.empty((vocab, words), dtype=torch.uint32, device=dev)
            p1_raw = torch.empty((vocab, words), dtype=torch.uint32, device=dev)
            p2_raw = torch.empty((vocab, words), dtype=torch.uint32, device=dev)
            p3_raw = torch.empty((vocab, words), dtype=torch.uint32, device=dev)
            row_norms = torch.empty(vocab, dtype=torch.float32, device=dev)

            work_bytes = kernels.pruned_head_work_bytes(vocab, dim, _RANK, max_batch)
            state_ints = (max_batch * kernels.PRUNED_HEAD_ROW_STATE_BYTES) // 4
            tables: dict[str, torch.Tensor] = {
                "coords": torch.empty((vocab, _RANK), dtype=torch.int8, device=dev),
                "meta1": torch.zeros((vocab, 4), dtype=torch.float32, device=dev),
                "meta234": torch.zeros((vocab, 8), dtype=torch.float32, device=dev),
                "basis": basis,
                "mean": mean,
                "work": torch.zeros(work_bytes, dtype=torch.uint8, device=dev),
                "state": torch.zeros(state_ints, dtype=torch.int32, device=dev),
            }
            for name, table in tables.items():
                self.register_buffer(name, table, persistent=False)

            for start, chunk in self._chunks():
                self._index(start, chunk, p0_raw, p1_raw, p2_raw, p3_raw, row_norms, rht_s1, rht_s2)

            tier0 = self._build_tier0_rows(row_norms)
            self.register_buffer("tier0_rows", tier0, persistent=False)

            if self._planes_tiled:
                p0_final = _swizzle_plane(p0_raw, vocab, dim)
                p1_final = _swizzle_plane(p1_raw, vocab, dim)
                p2_final = _swizzle_plane(p2_raw, vocab, dim)
                p3_final = _swizzle_plane(p3_raw, vocab, dim)
            else:
                p0_final, p1_final, p2_final, p3_final = p0_raw, p1_raw, p2_raw, p3_raw
            self.register_buffer("plane0", p0_final, persistent=False)
            self.register_buffer("plane1", p1_final, persistent=False)
            self.register_buffer("plane2", p2_final, persistent=False)
            self.register_buffer("plane3", p3_final, persistent=False)

    @classmethod
    def from_descriptor(cls, descriptor: PrunedHeadDescriptor, *, max_batch: int = 1) -> PrunedHead:
        """Construct a :class:`PrunedHead` from a :class:`PrunedHeadDescriptor`."""
        return cls(
            descriptor.weight,
            weight_format=descriptor.weight_format,
            scales=descriptor.scales,
            zeros=descriptor.zeros,
            group_size=descriptor.group_size,
            zp_offset=descriptor.zp_offset,
            global_scale=descriptor.global_scale,
            logit_softcap=descriptor.logit_softcap,
            max_batch=max_batch,
        )

    @staticmethod
    def supports(
        weight: torch.Tensor,
        *,
        weight_format: ExpertWeightFormat | None = None,
        group_size: int = 0,
    ) -> bool:
        """Whether a head weight of this format, dtype, and shape can be indexed."""
        if weight.ndim != 2 or weight.shape[0] <= 0:
            return False
        if weight_format is None:
            wfmt = _FLOAT_DTYPE_TO_FORMAT.get(weight.dtype)
            if wfmt is None:
                return False
            dim = int(weight.shape[1])
            return dim >= _RANK and dim % 32 == 0
        if weight_format.is_float:
            expected = {
                ExpertWeightFormat.FP32: torch.float32,
                ExpertWeightFormat.BF16: torch.bfloat16,
                ExpertWeightFormat.FP16: torch.float16,
            }[weight_format]
            dim = int(weight.shape[1])
            return weight.dtype == expected and dim >= _RANK and dim % 32 == 0
        if weight_format in (ExpertWeightFormat.FP8_BLOCK128, ExpertWeightFormat.FP8_CHANNEL):
            dim = int(weight.shape[1])
            return weight.dtype == torch.float8_e4m3fn and dim >= _RANK and dim % 32 == 0
        if weight_format in (ExpertWeightFormat.INT4_G128_SYM, ExpertWeightFormat.INT4_G128_ASYM):
            dim = int(weight.shape[1]) * 8
            g = group_size if group_size > 0 else 128
            return weight.dtype == torch.int32 and dim >= _RANK and dim % 32 == 0 and dim % g == 0
        if weight_format in (ExpertWeightFormat.MXFP4_BLK32, ExpertWeightFormat.NVFP4_BLK16):
            dim = int(weight.shape[1]) * 2
            return weight.dtype == torch.uint8 and dim >= _RANK and dim % 32 == 0
        return False

    @staticmethod
    def supports_descriptor(descriptor: PrunedHeadDescriptor) -> bool:
        """Whether ``descriptor`` describes an output head that :class:`PrunedHead` can index."""
        if descriptor.logit_softcap is not None and (
            not math.isfinite(descriptor.logit_softcap) or descriptor.logit_softcap <= 0.0
        ):
            return False
        if not PrunedHead.supports(
            descriptor.weight,
            weight_format=descriptor.weight_format,
            group_size=descriptor.group_size,
        ):
            return False
        fmt = descriptor.weight_format
        if fmt is not None and not fmt.is_float and descriptor.scales is None:
            return False
        return not (fmt is ExpertWeightFormat.INT4_G128_ASYM and descriptor.zeros is None)

    @staticmethod
    def index_bytes(vocab_size: int, hidden_size: int, *, max_batch: int = 1) -> int:
        """Exact device bytes of the bit-planar index + scratch buffers."""
        words = hidden_size // 32
        p_rows = ((vocab_size + 15) // 16) * 16 if hidden_size % 256 == 0 else vocab_size
        planes = 4 * p_rows * words * 4
        coords = vocab_size * _RANK
        metas = vocab_size * (4 + 8) * 4
        basis_mean = 4 * hidden_size * (_RANK + 1)
        tier0 = min(vocab_size, _MAX_TIER0) * 4
        scan_blocks = (vocab_size + 63) // 64
        b = max_batch
        work = 0
        for sz in (
            b * hidden_size * 4,
            b * hidden_size * 4,
            b * _RANK * 4,
            b * 8 * words * 4,
            b * 8 * words * 4,
            b * 8 * words * 4,
            b * hidden_size,
            b * hidden_size,
            b * hidden_size,
            b * vocab_size * 4,
            b * vocab_size * 4,
            b * vocab_size * 4,
            b * vocab_size * 4,
            b * vocab_size * 4,
            b * scan_blocks * 4,
            b * scan_blocks * 4,
            b * _MAX_TIER0 * 8,
            b * _MAX_TIER0 * 4,
            b * 128 * 8,
            b * vocab_size * 4,
            b * vocab_size * 4,
            b * vocab_size * 8,
            b * ((vocab_size + 31) // 32) * 4,
        ):
            work = _align16(work + sz)
        return planes + coords + metas + basis_mean + tier0 + work + b * 1024

    @property
    def max_batch(self) -> int:
        """Current scratch capacity in batch rows."""
        return self._max_batch

    @property
    def use_rht(self) -> bool:
        """Whether this index uses the 2-Stage Strided Block-RHT rotation."""
        return self._use_rht

    @property
    def rows_read(self) -> int:
        """Rows read in full during Pass 5 of row 0 in the last call."""
        return int(self.state[5].item())

    def rows_read_batch(self, batch: int) -> list[int]:
        """Per-row Pass-5 exact rows read from the last batched call."""
        stride = 256  # PRUNED_HEAD_ROW_STATE_BYTES // 4
        return [int(self.state[b * stride + 5].item()) for b in range(batch)]

    def ensure_batch(self, max_batch: int, *, sampling: bool = False) -> None:
        """Ensure scratch/state buffers hold ``max_batch`` rows (call outside CUDA graphs)."""
        from ayaka.ops.backends.cuda import kernels

        if max_batch < 1 or max_batch > kernels.PRUNED_HEAD_MAX_BATCH:
            raise ValueError(
                f"PrunedHead supports batch in [1, {kernels.PRUNED_HEAD_MAX_BATCH}], "
                f"got {max_batch}"
            )
        dev = self._head[0].device
        if max_batch > self._max_batch:
            work_bytes = kernels.pruned_head_work_bytes(
                self.vocab_size, self.hidden_size, _RANK, max_batch
            )
            state_ints = (max_batch * kernels.PRUNED_HEAD_ROW_STATE_BYTES) // 4
            self.register_buffer(
                "work", torch.zeros(work_bytes, dtype=torch.uint8, device=dev), persistent=False
            )
            self.register_buffer(
                "state", torch.zeros(state_ints, dtype=torch.int32, device=dev), persistent=False
            )
            self._max_batch = max_batch
        if sampling and max_batch > self._sample_cap:
            self._ensure_sample_scratch(max_batch)

    def _ensure_sample_scratch(
        self, batch: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from ayaka.ops.backends.cuda import kernels

        if (
            self._sample_ids is None
            or self._sample_vals is None
            or self._sample_u is None
            or self._sample_pos is None
            or batch > self._sample_cap
        ):
            dev = self._head[0].device
            k_cap = min(kernels.PRUNED_HEAD_MAX_TOPK, self.vocab_size)
            self._sample_ids = torch.empty((batch, k_cap), dtype=torch.int64, device=dev)
            self._sample_vals = torch.empty((batch, k_cap), dtype=torch.float32, device=dev)
            self._sample_u = torch.empty(batch, dtype=torch.float32, device=dev)
            self._sample_pos = torch.empty(batch, dtype=torch.int64, device=dev)
            self._sample_cap = batch
        return self._sample_ids, self._sample_vals, self._sample_u, self._sample_pos

    def _ensure_minp_scratch(
        self, batch: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from ayaka.ops.backends.cuda import kernels

        if (
            self._minp_ids is None
            or self._minp_vals is None
            or self._minp_zeros_k is None
            or self._minp_ones_p is None
            or int(self._minp_ids.shape[0]) < batch
        ):
            dev = self._head[0].device
            width = min(kernels.PRUNED_HEAD_MINP_MAX_CANDS, self.vocab_size)
            self._minp_ids = torch.empty((batch, width), dtype=torch.int64, device=dev)
            self._minp_vals = torch.empty((batch, width), dtype=torch.float32, device=dev)
            self._minp_zeros_k = torch.zeros(batch, dtype=torch.int32, device=dev)
            self._minp_ones_p = torch.ones(batch, dtype=torch.float32, device=dev)
        return self._minp_ids, self._minp_vals, self._minp_zeros_k, self._minp_ones_p

    def _build_tier0_rows(self, row_norms: torch.Tensor) -> torch.Tensor:
        """Select up to 512 hot vocabulary rows: first 256 low IDs + top-norm remaining rows."""
        dev = row_norms.device
        vocab = self.vocab_size
        if vocab <= _MAX_TIER0:
            return torch.arange(vocab, dtype=torch.int32, device=dev)
        low_count = _MAX_TIER0 // 2
        low_ids = torch.arange(low_count, dtype=torch.int32, device=dev)
        rem_norms = row_norms[low_count:]
        top_rem = torch.topk(rem_norms, _MAX_TIER0 - low_count, largest=True, sorted=False).indices
        hi_ids = (top_rem + low_count).to(torch.int32)
        return torch.cat((low_ids, hi_ids), dim=0).contiguous()

    def _dequant_chunk(self, start: int, end: int) -> torch.Tensor:
        """Unpack rows ``[start, end)`` of the native head into float32 ``[rows, hidden]``."""
        w = self._head[0]
        fmt = self.weight_format
        if fmt.is_float:
            return w[start:end].float()
        s = self._scales[0]
        if fmt is ExpertWeightFormat.FP8_BLOCK128:
            sub = w[start:end].float()
            row_blks = torch.arange(start, end, device=w.device) // 128
            sc = s[row_blks].float().repeat_interleave(128, dim=1)[:, : self.hidden_size]
            return sub * sc
        if fmt is ExpertWeightFormat.FP8_CHANNEL:
            return w[start:end].float() * s[start:end].float().reshape(-1, 1)
        if fmt in (ExpertWeightFormat.INT4_G128_SYM, ExpertWeightFormat.INT4_G128_ASYM):
            qw = w[start:end]
            shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=w.device)
            unpacked = ((qw.unsqueeze(-1) >> shifts) & 0xF).reshape(end - start, -1).float()
            sc = s[start:end].float().repeat_interleave(self.group_size, dim=1)
            if fmt is ExpertWeightFormat.INT4_G128_SYM:
                zp: float | torch.Tensor = 8.0
            else:
                z = self._zeros[0][start:end].float() + float(self.zp_offset)
                zp = z.repeat_interleave(self.group_size, dim=1)
            return (unpacked - zp) * sc
        e2m1 = torch.tensor(
            (
                0.0,
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                4.0,
                6.0,
                -0.0,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -3.0,
                -4.0,
                -6.0,
            ),
            dtype=torch.float32,
            device=w.device,
        )
        raw = w[start:end]
        lo = e2m1[(raw & 0x0F).to(torch.int64)]
        hi = e2m1[(raw >> 4).to(torch.int64)]
        vals = torch.stack((lo, hi), dim=-1).reshape(end - start, -1)
        if fmt is ExpertWeightFormat.MXFP4_BLK32:
            sc_u8 = s[start:end].to(torch.int32)
            sc_f = torch.ldexp(torch.ones_like(sc_u8, dtype=torch.float32), sc_u8 - 127)
            return vals * sc_f.repeat_interleave(32, dim=1)
        sc_raw = s[start:end]
        fp8_s = sc_raw.view(torch.float8_e4m3fn) if sc_raw.dtype == torch.uint8 else sc_raw
        sc_f = torch.nan_to_num(fp8_s.to(torch.float32), nan=0.0).repeat_interleave(16, dim=1)
        return vals * sc_f * self.global_scale

    def _chunks(self) -> Iterator[tuple[int, torch.Tensor]]:
        count = max(1, _CHUNK_ELEMENTS // self.hidden_size)
        for start in range(0, self.vocab_size, count):
            end = min(self.vocab_size, start + count)
            yield start, self._dequant_chunk(start, end)

    def _mean_row(self) -> torch.Tensor:
        dev = self._head[0].device
        total = torch.zeros(self.hidden_size, dtype=torch.float64, device=dev)
        for _, chunk in self._chunks():
            total += chunk.sum(0, dtype=torch.float64)
        return (total / self.vocab_size).float()

    def _directions(self, mean: torch.Tensor, rank: int) -> torch.Tensor:
        dev = self._head[0].device
        dim = self.hidden_size
        spread = torch.zeros((dim, dim), dtype=torch.float32, device=dev)
        for _, chunk in self._chunks():
            centred = chunk - mean
            spread += centred.transpose(0, 1) @ centred
        linalg: Any = torch.linalg
        generator = torch.Generator(device=dev).manual_seed(0)
        width = min(dim, rank + 32)
        guess = torch.randn((dim, width), generator=generator, device=dev)
        for _ in range(12):
            guess = cast("torch.Tensor", linalg.qr(spread @ guess).Q)
        small = guess.transpose(0, 1) @ spread @ guess
        vectors = cast("torch.Tensor", linalg.eigh(small).eigenvectors)[:, -rank:]
        return (guess @ vectors).transpose(0, 1).contiguous()

    def _index(
        self,
        start: int,
        chunk: torch.Tensor,
        p0_raw: torch.Tensor,
        p1_raw: torch.Tensor,
        p2_raw: torch.Tensor,
        p3_raw: torch.Tensor,
        row_norms: torch.Tensor,
        rht_s1: torch.Tensor | None,
        rht_s2: torch.Tensor | None,
    ) -> None:
        """Build 4 bit-planes, int8 coords, and rigorous per-stage bounds for ``[start, end)``."""
        end = start + int(chunk.shape[0])
        dim = self.hidden_size
        chunk_norms = _norms(chunk)
        row_norms[start:end] = chunk_norms[:, 0]
        centred = chunk - self.mean
        directions = self.basis.transpose(0, 1)

        coords_f = centred @ directions
        c_max = coords_f.abs().amax(dim=1, keepdim=True)
        c_scale = torch.where(c_max > 0, c_max / 127.0, torch.ones_like(c_max))
        coords_i8 = (coords_f / c_scale).round().clamp(-127.0, 127.0).to(torch.int8)
        coords_q = coords_i8.float() * c_scale
        residual_raw = centred - coords_q @ self.basis
        # Rigorous per-row slack in original coordinates (residual inside P + FP32 sum slack).
        slack = _NORM_SLACK * _norms(residual_raw @ directions)[:, 0]
        slack = slack + _SUM_SLACK * (chunk_norms + _norms(self.mean))[:, 0]

        # Rotate residual by the orthogonal 2-Stage Block-RHT to crush outliers before 4-bit quant.
        if rht_s1 is not None and rht_s2 is not None:
            residual = _apply_rht_rows(residual_raw, rht_s1, rht_s2)
        else:
            residual = residual_raw
        rad0 = _norms(residual)[:, 0]

        # Optimal 4-bit uniform quantization per row.
        scale = residual.square().mean(1, keepdim=True).sqrt().clamp_min(1e-30)
        best = torch.full_like(scale, torch.inf)
        step4 = torch.zeros_like(scale)
        codes = torch.zeros_like(residual, dtype=torch.uint8)
        for multiple in _STEPS:
            candidate = (residual / (scale * multiple) + 8.0).floor_().clamp_(0.0, 15.0)
            levels = candidate - 7.5
            fitted = (residual * levels).sum(1, keepdim=True) / levels.square().sum(1, keepdim=True)
            error = _norms(residual - fitted * levels)
            better = error < best
            best = torch.where(better, error, best)
            step4 = torch.where(better, fitted, step4)
            codes = torch.where(better, candidate.to(torch.uint8), codes)

        bit3 = (codes >> 3) & 1
        bit2 = (codes >> 2) & 1
        bit1 = (codes >> 1) & 1
        bit0 = codes & 1
        p0_raw[start:end] = _pack_bitplane(bit3)
        p1_raw[start:end] = _pack_bitplane(bit2)
        p2_raw[start:end] = _pack_bitplane(bit1)
        p3_raw[start:end] = _pack_bitplane(bit0)
        self.coords[start:end] = coords_i8

        u3 = bit3.float() * 2.0 - 1.0
        u2 = bit2.float() * 2.0 - 1.0
        u1 = bit1.float() * 2.0 - 1.0

        # Stage 1 (1-bit plane0): optimal step s1 and exact orthogonal radius rad1.
        s1 = (residual * u3).sum(1, keepdim=True) / float(dim)
        rad1 = _norms(residual - s1 * u3)[:, 0]

        # Stage 2 (2-bit plane0 + plane1): optimal 2x2 OLS (a2, b2) and exact radius rad2.
        g01 = (u3 * u2).sum(1)
        r0 = (residual * u3).sum(1)
        r1 = (residual * u2).sum(1)
        det = float(dim) * float(dim) - g01 * g01
        valid_det = det > 1e-6
        safe_det = torch.where(valid_det, det, torch.ones_like(det))
        a2 = torch.where(valid_det, (float(dim) * r0 - g01 * r1) / safe_det, s1[:, 0]).unsqueeze(1)
        b2 = torch.where(
            valid_det, (float(dim) * r1 - g01 * r0) / safe_det, torch.zeros_like(r1)
        ).unsqueeze(1)
        rad2 = _norms(residual - (a2 * u3 + b2 * u2))[:, 0]

        # Stage 3 (3-bit top-3 planes): uniform levels 4*u3 + 2*u2 + u1 -> optimal s3 & rad3.
        lev3 = 4.0 * u3 + 2.0 * u2 + u1
        s3 = (residual * lev3).sum(1, keepdim=True) / lev3.square().sum(1, keepdim=True)
        rad3 = _norms(residual - s3 * lev3)[:, 0]

        m1 = self.meta1[start:end]
        m1[:, 0] = c_scale[:, 0]
        m1[:, 1] = s1[:, 0]
        # Kernel computes rad0 from sqrt(rad1^2 + dim * s1^2) and multiplies by exact ||q - q_hat||.
        m1[:, 2] = _NORM_SLACK * rad1
        m1[:, 3] = slack

        m2 = self.meta234[start:end]
        m2[:, 0] = a2[:, 0]
        m2[:, 1] = b2[:, 0]
        m2[:, 2] = _NORM_SLACK * rad2
        m2[:, 3] = s3[:, 0]
        m2[:, 4] = _NORM_SLACK * rad3
        m2[:, 5] = step4[:, 0]
        m2[:, 6] = _NORM_SLACK * best[:, 0]
        m2[:, 7] = _NORM_SLACK * rad0

    def argmax(
        self,
        hidden: torch.Tensor,
        out: torch.Tensor,
        *,
        bitmask: torch.Tensor | None = None,
        force_s8: bool = False,
    ) -> None:
        """Write greedy token(s) of ``hidden`` (``[B, hidden]``, ``B <= 4``) to ``out`` (``[B]``).

        CUDA-Graph-safe when :meth:`ensure_batch` has already prepared ``B`` (zero host sync).
        """
        self.topk(hidden, 1, out, bitmask=bitmask, force_s8=force_s8)

    def topk(
        self,
        hidden: torch.Tensor,
        k: int,
        out_ids: torch.Tensor,
        out_vals: torch.Tensor | None = None,
        *,
        bitmask: torch.Tensor | None = None,
        force_s8: bool = False,
    ) -> None:
        """Write exact top-``k`` (``1 <= k <= 64``) token IDs (and optional logits) of ``hidden``.

        Supports ``B = 1..4`` rows (``hidden`` shape ``[B, hidden]``), optional ``logit_softcap``,
        and optional ``llguidance`` ``bitmask`` (``[B, ceil(vocab / 32)]`` int32/uint32).
        CUDA-Graph-safe once :meth:`ensure_batch` covers ``B``.
        """
        from ayaka.ops.backends.cuda import kernels

        batch = int(hidden.shape[0]) if hidden.ndim == 2 else 1
        if batch > self._max_batch:
            self.ensure_batch(batch)
        h_in = hidden if hidden.is_contiguous() else hidden.contiguous()
        mask_in = (
            None
            if bitmask is None
            else (bitmask if bitmask.is_contiguous() else bitmask.contiguous())
        )
        kernels.pruned_head(
            h_in,
            self._head[0],
            head_scales=self._scales[0] if self._scales else None,
            head_zeros=self._zeros[0] if self._zeros else None,
            plane0=self.plane0,
            plane1=self.plane1,
            plane2=self.plane2,
            plane3=self.plane3,
            coords=self.coords,
            meta1=self.meta1,
            meta234=self.meta234,
            basis=self.basis,
            mean=self.mean,
            tier0_rows=self.tier0_rows,
            token_bitmask=mask_in,
            work=self.work,
            state=self.state,
            out_ids=out_ids,
            out_vals=out_vals,
            batch=batch,
            vocab=self.vocab_size,
            dim=self.hidden_size,
            rank=_RANK,
            top_k=k,
            out_width=k,
            weight_format=int(self.weight_format),
            group_size=self.group_size,
            zp_offset=self.zp_offset,
            global_scale=self.global_scale,
            planes_tiled=self._planes_tiled,
            use_rht=self._use_rht,
            force_s8=force_s8,
            logit_softcap=self.logit_softcap or 0.0,
        )

    def sample_topk(
        self,
        hidden: torch.Tensor,
        batch: SamplingBatch,
        out: torch.Tensor,
        *,
        sampling_ops: SamplingOps,
        bitmask: torch.Tensor | None = None,
        k: int = 64,
        force_s8: bool = False,
    ) -> None:
        """Exact canonical Philox-4x32-10 sampling for steps with ``top_k <= 64`` (or greedy).

        Produces bit-exact tokens matching dense ``compute_logits`` + ``Sampler.sample`` for
        every row whose sampling config is greedy or has ``1 <= top_k <= k <= 64`` (with any
        ``temperature``, ``top_p``, ``min_p``, and optional ``bitmask``). CUDA-Graph-safe once
        :meth:`ensure_batch(B, sampling=True)` has been called outside capture.
        """
        from ayaka.ops.backends.cuda import kernels

        rows = int(hidden.shape[0])
        k_eff = min(k, kernels.PRUNED_HEAD_MAX_TOPK, self.vocab_size)
        if rows > self._max_batch:
            self.ensure_batch(rows, sampling=True)
        s_ids, s_vals, s_u, s_pos = self._ensure_sample_scratch(rows)

        ids = s_ids[:rows] if int(s_ids.shape[1]) == k_eff else s_ids[:rows, :k_eff].contiguous()
        vals = (
            s_vals[:rows] if int(s_vals.shape[1]) == k_eff else s_vals[:rows, :k_eff].contiguous()
        )
        u = s_u[:rows]
        pos = s_pos[:rows]

        self.topk(hidden, k_eff, ids, vals, bitmask=bitmask, force_s8=force_s8)
        # Sort the k_eff <= 64 pairs by vocab_id ascending so any canonical tie-break on
        # column index inside sampling_ops.sample matches full-vocab canonical vocab_id order.
        perm_ids, order = torch.sort(ids, dim=-1)
        perm_vals = torch.gather(vals, 1, order)
        sampling_ops.uniform(
            batch.seeds, batch.positions, batch.sequences, u, stream=DrawStream.PICK
        )
        sampling_ops.sample(
            perm_vals,
            batch.temperature,
            batch.top_k,
            batch.top_p,
            batch.min_p,
            u,
            pos,
        )
        out.copy_(torch.gather(perm_ids, 1, pos.unsqueeze(1)).squeeze(1))

    def sample_minp(
        self,
        hidden: torch.Tensor,
        batch: SamplingBatch,
        out: torch.Tensor,
        *,
        sampling_ops: SamplingOps,
        bitmask: torch.Tensor | None = None,
        force_s8: bool = False,
    ) -> bool:
        """Exact canonical sampling for ``top_k == 0, top_p >= 1.0, min_p > 0`` rows.

        Returns ``True`` if every row fit within the ``512``-candidate fast path (``out`` is
        populated bit-exact with dense sampling), or ``False`` if any row overflowed so the
        caller should run the dense logits + canonical histogram sampler instead.
        """
        from ayaka.ops.backends.cuda import kernels

        rows = int(hidden.shape[0])
        if rows > kernels.PRUNED_HEAD_MAX_BATCH:
            return False
        if rows > self._max_batch:
            self.ensure_batch(rows, sampling=True)
        _, _, s_u, s_pos = self._ensure_sample_scratch(rows)
        m_ids, m_vals, m_zeros_k, m_ones_p = self._ensure_minp_scratch(rows)

        width = int(m_ids.shape[1])
        ids = m_ids[:rows]
        vals = m_vals[:rows]
        h_in = hidden if hidden.is_contiguous() else hidden.contiguous()
        mask_in = (
            None
            if bitmask is None
            else (bitmask if bitmask.is_contiguous() else bitmask.contiguous())
        )
        temp_in = (
            batch.temperature
            if batch.temperature.is_contiguous()
            else batch.temperature.contiguous()
        )
        minp_in = batch.min_p if batch.min_p.is_contiguous() else batch.min_p.contiguous()

        kernels.pruned_head(
            h_in,
            self._head[0],
            head_scales=self._scales[0] if self._scales else None,
            head_zeros=self._zeros[0] if self._zeros else None,
            plane0=self.plane0,
            plane1=self.plane1,
            plane2=self.plane2,
            plane3=self.plane3,
            coords=self.coords,
            meta1=self.meta1,
            meta234=self.meta234,
            basis=self.basis,
            mean=self.mean,
            tier0_rows=self.tier0_rows,
            token_bitmask=mask_in,
            temperature=temp_in,
            min_p=minp_in,
            work=self.work,
            state=self.state,
            out_ids=ids,
            out_vals=vals,
            batch=rows,
            vocab=self.vocab_size,
            dim=self.hidden_size,
            rank=_RANK,
            top_k=0,
            out_width=width,
            weight_format=int(self.weight_format),
            group_size=self.group_size,
            zp_offset=self.zp_offset,
            global_scale=self.global_scale,
            planes_tiled=self._planes_tiled,
            use_rht=self._use_rht,
            force_s8=force_s8,
            logit_softcap=self.logit_softcap or 0.0,
        )
        stride = kernels.PRUNED_HEAD_ROW_STATE_BYTES // 4
        if bool((self.state.view(-1, stride)[:rows, 13] != 0).any().item()):
            return False

        u = s_u[:rows]
        pos = s_pos[:rows]
        perm_ids, order = torch.sort(ids, dim=-1)
        perm_vals = torch.gather(vals, 1, order)
        sampling_ops.uniform(
            batch.seeds, batch.positions, batch.sequences, u, stream=DrawStream.PICK
        )
        sampling_ops.sample(
            perm_vals,
            temp_in,
            m_zeros_k[:rows],
            m_ones_p[:rows],
            minp_in,
            u,
            pos,
        )
        out.copy_(torch.gather(perm_ids, 1, pos.unsqueeze(1)).squeeze(1))
        return True


def _norms(rows: torch.Tensor) -> torch.Tensor:
    """Euclidean norm of each row as a column vector."""
    return rows.square().sum(-1, keepdim=True).sqrt()
