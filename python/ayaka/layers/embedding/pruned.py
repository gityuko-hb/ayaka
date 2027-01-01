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

import hashlib
import json
import logging
import math
import os
import struct
import weakref
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import torch
from torch import nn

from ayaka.core.errors import BackendError
from ayaka.memory.expert_format import ExpertWeightFormat
from ayaka.ops.sampling import DrawStream

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from ayaka.ops.sampling import SamplingOps
    from ayaka.sampling.batch import SamplingBatch

__all__ = ["PrunedHead", "PrunedHeadDescriptor"]

logger = logging.getLogger(__name__)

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
#: Smaller Tier-0 count for Zero-VRAM Host-UVA heads to keep PCIe reads <= 640 KB/step.
_MAX_TIER0_HOST: Final = 64
#: Deterministic Rademacher sign seeds matching ``csrc/ops/pruned_head.cu`` bit-for-bit.
_RHT_SEED1: Final = 0x13579BDF
_RHT_SEED2: Final = 0x2468ACE1
#: Default L2-hot vocabulary tile size for Regime 3 (multiple of 128 for FP8_BLOCK128).
_DEFAULT_TILE_VOCAB: Final = 16384
#: Streaming Randomized Subspace Sketch hyperparameters (O(H * 96) VRAM even at H=16,384).
_SKETCH_OVERSAMPLE: Final = 32
_SKETCH_ITERS: Final = 4
#: Persistent disk cache format header (zero-pickle raw contiguous tensor payload).
_CACHE_MAGIC: Final = b"AYKAPH04"
_CACHE_VERSION: Final = 4
_CACHE_BUFFERS: Final = (
    "plane0",
    "plane1",
    "plane2",
    "plane3",
    "coords",
    "meta1",
    "meta234",
    "basis",
    "mean",
    "tier0_rows",
)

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
        device: torch.device | str | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        if logit_softcap is not None and (not math.isfinite(logit_softcap) or logit_softcap <= 0.0):
            raise ValueError(f"logit_softcap must be finite and positive, got {logit_softcap}")
        if weight.is_cuda:
            if not weight.is_contiguous():
                raise ValueError(
                    "a pruned head needs a contiguous weight on a CUDA device, with a width of at "
                    f"least {_RANK} that is a multiple of 32; "
                    f"got {weight.dtype} {list(weight.shape)} on {weight.device}"
                )
            target_dev = weight.device
        elif weight.device.type == "cpu" and device is not None:
            resolved_dev = torch.device(device)
            if resolved_dev.type != "cuda" or not weight.is_contiguous():
                raise ValueError(
                    "a Host-UVA pruned head requires a contiguous CPU weight and a CUDA target "
                    f"device; got {weight.dtype} {list(weight.shape)} on {weight.device} -> "
                    f"{resolved_dev}"
                )
            target_dev = resolved_dev
        else:
            raise ValueError(
                "a pruned head needs a contiguous weight on a CUDA device (or a contiguous CPU "
                "weight with device='cuda' for Host-UVA), with a width of at least "
                f"{_RANK} that is a multiple of 32; "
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
        if scales is not None:
            if weight.is_cuda and (not scales.is_cuda or not scales.is_contiguous()):
                scales = scales.to(target_dev).contiguous()
            elif not scales.is_contiguous():
                scales = scales.contiguous()
        if zeros is not None:
            if weight.is_cuda and (not zeros.is_cuda or not zeros.is_contiguous()):
                zeros = zeros.to(target_dev).contiguous()
            elif not zeros.is_contiguous():
                zeros = zeros.contiguous()

        from ayaka.ops.backends.cuda import kernels

        if not kernels.has_pruned_head():
            raise BackendError("the native CUDA kernels were built without pruned_head")
        if max_batch < 1 or max_batch > kernels.PRUNED_HEAD_MAX_BATCH:
            raise ValueError(f"max_batch out of supported range: {max_batch}")

        self._device: torch.device = target_dev
        self._head: tuple[torch.Tensor, ...] = ()
        self._scales: tuple[torch.Tensor, ...] = ()
        self._zeros: tuple[torch.Tensor, ...] = ()
        self._host_resident: bool = False
        self._head_dev_ptr: int | None = None
        self._scales_dev_ptr: int | None = None
        self._zeros_dev_ptr: int | None = None
        self._bind_head_tensors(weight, scales, zeros)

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
        self._planes_tiled = _can_tile_planes(target_dev, dim, allow_blackwell=True)
        self._max_batch = max_batch
        self.loaded_from_cache: bool = False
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
        # Lazy Regime 2 (W4A8 high-batch) & Regime 3 (Vocab-Tiled) scratch — kept out of
        # buffers() so index_bytes() and B=1..4 VRAM footprint remain unchanged.
        self._batched_cap: int = 0
        self._batched_work: torch.Tensor | None = None
        self._batched_state: torch.Tensor | None = None
        self._batched_overflow: torch.Tensor | None = None
        self._vt_cap: int = 0
        self._vt_k: int = 0
        self._vt_keys: torch.Tensor | None = None
        self._vt_tile_rows: int = 0
        self._vt_tile_vocab: int = 0
        self._vt_tile_dtype: torch.dtype | None = None
        self._vt_tile_buf: torch.Tensor | None = None

        dev = target_dev
        work_bytes = kernels.pruned_head_work_bytes(vocab, dim, _RANK, max_batch)
        state_ints = (max_batch * kernels.PRUNED_HEAD_ROW_STATE_BYTES) // 4
        self.register_buffer(
            "work", torch.zeros(work_bytes, dtype=torch.uint8, device=dev), persistent=False
        )
        self.register_buffer(
            "state", torch.zeros(state_ints, dtype=torch.int32, device=dev), persistent=False
        )

        cache_path: Path | None = None
        if cache_dir is not None:
            cache_path = Path(cache_dir) / f"{self.cache_key()}.ayaka_ph"
            if self._try_load_cache(cache_path):
                self.loaded_from_cache = True
                return

        words = dim // 32
        use_cuda_builder = kernels.has_pruned_head_builder() and dim <= 16384

        with torch.inference_mode(False), torch.no_grad():
            mean = self._mean_row()
            basis = self._directions(mean, _RANK)
            row_norms = torch.empty(vocab, dtype=torch.float32, device=dev)

            self.register_buffer(
                "coords",
                torch.empty((vocab, _RANK), dtype=torch.int8, device=dev),
                persistent=False,
            )
            self.register_buffer(
                "meta1", torch.zeros((vocab, 4), dtype=torch.float32, device=dev), persistent=False
            )
            self.register_buffer(
                "meta234",
                torch.zeros((vocab, 8), dtype=torch.float32, device=dev),
                persistent=False,
            )
            self.register_buffer("basis", basis, persistent=False)
            self.register_buffer("mean", mean, persistent=False)

            if use_cuda_builder:
                if self._planes_tiled:
                    tiles16 = (vocab + 15) // 16
                    p_shape: tuple[int, ...] = (tiles16, dim // 256, 32, 4)
                    # Zero-init guarantees padded tail rows [vocab, tiles16*16) stay 0 without a
                    # duplicate 254-635 MB swizzle allocation.
                    p0 = torch.zeros(p_shape, dtype=torch.uint32, device=dev)
                    p1 = torch.zeros(p_shape, dtype=torch.uint32, device=dev)
                    p2 = torch.zeros(p_shape, dtype=torch.uint32, device=dev)
                    p3 = torch.zeros(p_shape, dtype=torch.uint32, device=dev)
                else:
                    p_shape = (vocab, words)
                    p0 = torch.empty(p_shape, dtype=torch.uint32, device=dev)
                    p1 = torch.empty(p_shape, dtype=torch.uint32, device=dev)
                    p2 = torch.empty(p_shape, dtype=torch.uint32, device=dev)
                    p3 = torch.empty(p_shape, dtype=torch.uint32, device=dev)
                self.register_buffer("plane0", p0, persistent=False)
                self.register_buffer("plane1", p1, persistent=False)
                self.register_buffer("plane2", p2, persistent=False)
                self.register_buffer("plane3", p3, persistent=False)
                for start, chunk in self._chunks():
                    self._index_cuda(start, chunk, row_norms)
            else:
                rht_s1 = _rht_signs(dim, _RHT_SEED1, dev) if self._use_rht else None
                rht_s2 = _rht_signs(dim, _RHT_SEED2, dev) if self._use_rht else None
                p0_raw = torch.empty((vocab, words), dtype=torch.uint32, device=dev)
                p1_raw = torch.empty((vocab, words), dtype=torch.uint32, device=dev)
                p2_raw = torch.empty((vocab, words), dtype=torch.uint32, device=dev)
                p3_raw = torch.empty((vocab, words), dtype=torch.uint32, device=dev)
                for start, chunk in self._chunks():
                    self._index(
                        start, chunk, p0_raw, p1_raw, p2_raw, p3_raw, row_norms, rht_s1, rht_s2
                    )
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

            tier0 = self._build_tier0_rows(row_norms)
            self.register_buffer("tier0_rows", tier0, persistent=False)

        if cache_path is not None:
            try:
                self.save_cache(cache_path)
            except OSError as exc:
                logger.warning("cannot save pruned_head cache to %s: %s", cache_path, exc)

    def _bind_head_tensors(
        self,
        weight: torch.Tensor,
        scales: torch.Tensor | None,
        zeros: torch.Tensor | None,
    ) -> None:
        """Bind native head tensors, registering CPU tensors for zero-copy CUDA UVA reads."""
        from ayaka.ops.backends.cuda import kernels

        def _uva_ptr(tensor: torch.Tensor | None) -> int | None:
            if tensor is None or tensor.is_cuda:
                return None
            dev_ptr, registered = kernels.host_register_uva(tensor)
            if registered:
                host_ptr = int(tensor.data_ptr())
                weakref.finalize(tensor, kernels.host_unregister_uva, host_ptr).atexit = False
            return dev_ptr

        self._head = (weight,)
        self._scales = () if scales is None else (scales,)
        self._zeros = () if zeros is None else (zeros,)
        self._host_resident = not weight.is_cuda
        self._head_dev_ptr = _uva_ptr(weight)
        self._scales_dev_ptr = _uva_ptr(scales)
        self._zeros_dev_ptr = _uva_ptr(zeros)

    @classmethod
    def from_descriptor(
        cls,
        descriptor: PrunedHeadDescriptor,
        *,
        max_batch: int = 1,
        device: torch.device | str | None = None,
        cache_dir: str | Path | None = None,
    ) -> PrunedHead:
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
            device=device,
            cache_dir=cache_dir,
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
    def host_resident(self) -> bool:
        """Whether the raw Stage-5 head weight lives in pinned Host-UVA RAM (0 head VRAM)."""
        return self._host_resident

    @property
    def head_weight(self) -> torch.Tensor:
        """Native head weight tensor (on GPU or pinned Host-UVA RAM)."""
        return self._head[0]

    @property
    def head_scales(self) -> torch.Tensor | None:
        """Native quantization scales tensor, or ``None`` for unquantized float heads."""
        return self._scales[0] if self._scales else None

    @property
    def head_zeros(self) -> torch.Tensor | None:
        """Native quantization zero-point tensor, or ``None`` when unused."""
        return self._zeros[0] if self._zeros else None

    def offload_head_to_host(self) -> int:
        """Move GPU-resident head weights into pinned Host-UVA RAM, freeing VRAM for KV/experts.

        Returns the exact number of GPU weight bytes freed (0 if already host-resident).
        """
        if self._host_resident:
            return 0
        freed = 0

        def _to_pinned(t: torch.Tensor) -> torch.Tensor:
            nonlocal freed
            freed += int(t.nbytes)
            dst = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)
            dst.copy_(t, non_blocking=False)
            return dst

        host_w = _to_pinned(self._head[0])
        host_s = _to_pinned(self._scales[0]) if self._scales else None
        host_z = _to_pinned(self._zeros[0]) if self._zeros else None
        self._bind_head_tensors(host_w, host_s, host_z)
        if int(self.tier0_rows.numel()) > _MAX_TIER0_HOST:
            self.register_buffer(
                "tier0_rows",
                self.tier0_rows[:_MAX_TIER0_HOST].contiguous(),
                persistent=False,
            )
        return freed

    def cache_key(self) -> str:
        """Deterministic SHA-256 fingerprint of the head weights and index layout."""
        h = hashlib.sha256()
        meta = {
            "v": _CACHE_VERSION,
            "vocab": self.vocab_size,
            "dim": self.hidden_size,
            "fmt": self.weight_format.name,
            "dtype": str(self._head[0].dtype),
            "g": self.group_size,
            "zp": self.zp_offset,
            "gs": self.global_scale,
            "rht": self._use_rht,
            "tiled": self._planes_tiled,
            "host": self._host_resident,
        }
        h.update(json.dumps(meta, sort_keys=True).encode("utf-8"))
        w = self._head[0]
        n = int(w.shape[0])
        sample_rows = sorted({min(n - 1, (i * n) // 16) for i in range(16)} | {0, n - 1})
        for r in sample_rows:
            row_cpu = w[r].detach().cpu().contiguous().view(torch.uint8)
            h.update(row_cpu.numpy().tobytes())
        for extra in (*self._scales, *self._zeros):
            en = int(extra.shape[0])
            for r in sorted({0, en // 2, en - 1}):
                ec = extra[r].detach().cpu().contiguous().view(torch.uint8)
                h.update(ec.numpy().tobytes())
        return h.hexdigest()[:32]

    def save_cache(self, path: str | Path) -> None:
        """Persist the 4-bit index buffers to ``path`` using a zero-pickle binary format."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        names = [n for n in _CACHE_BUFFERS if hasattr(self, n)]
        entries: list[dict[str, Any]] = []
        blobs: list[bytes] = []
        for name in names:
            buf = cast("torch.Tensor", getattr(self, name)).detach().cpu().contiguous()
            raw = buf.view(torch.uint8).numpy().tobytes()
            entries.append(
                {
                    "name": name,
                    "dtype": str(buf.dtype).removeprefix("torch."),
                    "shape": list(buf.shape),
                    "nbytes": len(raw),
                }
            )
            blobs.append(raw)
        header = json.dumps({"version": _CACHE_VERSION, "tensors": entries}).encode("utf-8")
        tmp = dst.with_suffix(f".tmp.{os.getpid()}")
        try:
            with tmp.open("wb") as fh:
                fh.write(_CACHE_MAGIC)
                fh.write(struct.pack("<I", len(header)))
                fh.write(header)
                for blob in blobs:
                    fh.write(blob)
            tmp.replace(dst)
        except OSError:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise

    def _try_load_cache(self, path: Path) -> bool:
        """Load cached 4-bit index buffers from ``path`` into ``self._device`` if valid."""
        if not path.is_file():
            return False
        try:
            with path.open("rb") as fh:
                if fh.read(len(_CACHE_MAGIC)) != _CACHE_MAGIC:
                    return False
                hdr_len_bytes = fh.read(4)
                if len(hdr_len_bytes) != 4:
                    return False
                (hdr_len,) = struct.unpack("<I", hdr_len_bytes)
                meta = json.loads(fh.read(hdr_len).decode("utf-8"))
                if meta.get("version") != _CACHE_VERSION:
                    return False
                entries = meta.get("tensors", [])
                total_bytes = sum(int(e["nbytes"]) for e in entries)
                pinned = torch.empty(total_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
                mv = memoryview(pinned.numpy())
                got = fh.readinto(mv)
                if got != total_bytes:
                    return False
            off = 0
            for entry in entries:
                name = str(entry["name"])
                dtype = cast("torch.dtype", getattr(torch, str(entry["dtype"])))
                shape = tuple(int(s) for s in entry["shape"])
                nb = int(entry["nbytes"])
                cpu_view = pinned[off : off + nb].view(dtype).view(shape)
                gpu_buf = torch.empty(shape, dtype=dtype, device=self._device)
                gpu_buf.copy_(cpu_view, non_blocking=True)
                self.register_buffer(name, gpu_buf, persistent=False)
                off += nb
            torch.cuda.current_stream(self._device).synchronize()
            return hasattr(self, "plane0") and hasattr(self, "meta1") and hasattr(self, "basis")
        except (OSError, ValueError, KeyError, RuntimeError):
            return False

    @staticmethod
    def sync_tp_thresholds(peer_taus: Sequence[torch.Tensor], out_tau: torch.Tensor) -> None:
        """Sync 4-byte/row FP32 pruning thresholds across TP shards via 1-shot max all-reduce."""
        from ayaka.ops.backends.cuda import kernels

        if len(peer_taus) in (2, 4, 8) and out_tau.is_cuda and kernels.is_available():
            kernels.symm_allreduce_max_f32(peer_taus, out_tau)
            return
        out_tau.copy_(peer_taus[0])
        for peer in peer_taus[1:]:
            torch.maximum(out_tau, peer, out=out_tau)

    @staticmethod
    def tp_merge_sharded_argmax(
        shard_ids: Sequence[torch.Tensor],
        shard_vals: Sequence[torch.Tensor],
        vocab_offsets: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Merge per-rank exact argmax ``(local_id, val)`` across TP vocab shards.

        Breaks equal-logit ties by smallest global token ID, matching an unsharded dense head.
        """
        global_ids = torch.stack(
            [ids + int(off) for ids, off in zip(shard_ids, vocab_offsets, strict=True)], dim=0
        )
        vals = torch.stack(list(shard_vals), dim=0)
        best_val = vals.amax(dim=0)
        is_best = vals == best_val.unsqueeze(0)
        sentinel = torch.iinfo(torch.int64).max
        masked_ids = torch.where(is_best, global_ids, torch.full_like(global_ids, sentinel))
        best_id = masked_ids.amin(dim=0)
        return best_id, best_val

    @property
    def rows_read(self) -> int:
        """Rows read in full during Pass 5 of row 0 in the last call."""
        return int(self.state[5].item())

    @property
    def unique_vocab_read(self) -> int:
        """Unique vocabulary rows read across the entire batch in the last Regime-2 call."""
        if self._batched_state is None:
            return 0
        return int(self._batched_state[15].item())

    def batched_crossover_batch(self, *, top_k: int = 1) -> int:
        """Maximum batch size routed to Regime 2 (W4A8 + Row-Grouped) before Regime 3."""
        fmt = self.weight_format
        if not self._planes_tiled:
            return 32 if fmt.is_float else 8
        if fmt is ExpertWeightFormat.FP32:
            return 512
        if fmt.is_float:
            # BF16/FP16: W4A8 beats Dense+PR1 & Vocab-Tiled through B=512 for argmax/min_p;
            # for top_k > 1, L2-hot Vocab-Tiled wins above B=64 with zero [B, V] HBM!
            return 512 if top_k <= 1 else 64
        if fmt in (ExpertWeightFormat.FP8_BLOCK128, ExpertWeightFormat.FP8_CHANNEL):
            return 128 if top_k <= 1 else 32
        return 16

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
        dev = self._device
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
            dev = self._device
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
            dev = self._device
            width = min(kernels.PRUNED_HEAD_MINP_MAX_CANDS, self.vocab_size)
            self._minp_ids = torch.empty((batch, width), dtype=torch.int64, device=dev)
            self._minp_vals = torch.empty((batch, width), dtype=torch.float32, device=dev)
            self._minp_zeros_k = torch.zeros(batch, dtype=torch.int32, device=dev)
            self._minp_ones_p = torch.ones(batch, dtype=torch.float32, device=dev)
        return self._minp_ids, self._minp_vals, self._minp_zeros_k, self._minp_ones_p

    def _ensure_batched_scratch(
        self, batch: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from ayaka.ops.backends.cuda import kernels

        if (
            self._batched_work is None
            or self._batched_state is None
            or self._batched_overflow is None
            or batch > self._batched_cap
        ):
            dev = self._device
            work_bytes = kernels.pruned_head_batched_work_bytes(
                self.vocab_size, self.hidden_size, _RANK, batch
            )
            state_ints = (batch * kernels.PRUNED_HEAD_BATCHED_ROW_STATE_BYTES) // 4
            # Zero-initialized once: vocab_deg/vocab_cur sit at fixed vocab-only offsets and
            # self-reset to 0 at the end of every launch.
            self._batched_work = torch.zeros(work_bytes, dtype=torch.uint8, device=dev)
            self._batched_state = torch.zeros(state_ints, dtype=torch.int32, device=dev)
            self._batched_overflow = torch.zeros(batch, dtype=torch.uint8, device=dev)
            self._batched_cap = batch
        return self._batched_work, self._batched_state, self._batched_overflow

    def _resolved_tile_vocab(self, tile_vocab: int, batch: int = 1) -> int:
        if self.vocab_size <= 128:
            return self.vocab_size
        del batch
        aligned = max(128, (min(tile_vocab, self.vocab_size) // 128) * 128)
        return min(aligned, self.vocab_size)

    def _ensure_vt_scratch(
        self,
        batch: int,
        k: int,
        tile_vocab: int,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self._device
        if self._vt_keys is None or batch > self._vt_cap or k > self._vt_k:
            new_b = max(batch, self._vt_cap)
            new_k = max(k, self._vt_k)
            self._vt_keys = torch.zeros((new_b, new_k), dtype=torch.int64, device=dev)
            self._vt_cap = new_b
            self._vt_k = new_k
        if (
            self._vt_tile_buf is None
            or batch > self._vt_tile_rows
            or tile_vocab > self._vt_tile_vocab
            or dtype != self._vt_tile_dtype
        ):
            new_r = max(batch, self._vt_tile_rows)
            new_v = max(tile_vocab, self._vt_tile_vocab)
            self._vt_tile_buf = torch.empty((new_r, new_v), dtype=dtype, device=dev)
            self._vt_tile_rows = new_r
            self._vt_tile_vocab = new_v
            self._vt_tile_dtype = dtype
        return self._vt_keys, self._vt_tile_buf

    def ensure_vocab_tiled(
        self,
        max_batch: int,
        *,
        k: int = 64,
        tile_vocab: int = _DEFAULT_TILE_VOCAB,
        dtype: torch.dtype | None = None,
        sampling: bool = False,
    ) -> None:
        """Pre-allocate Regime 3 Vocab-Tiled buffers so graph capture runs with zero allocations."""
        from ayaka.ops.backends.cuda import kernels

        k_eff = min(max(1, k), kernels.PRUNED_HEAD_MAX_TOPK, self.vocab_size)
        tile_v = self._resolved_tile_vocab(tile_vocab, max_batch)
        resolved_dtype = (
            dtype
            if dtype is not None
            else (self._head[0].dtype if self.weight_format.is_float else torch.bfloat16)
        )
        self._ensure_vt_scratch(max_batch, k_eff, tile_v, resolved_dtype)
        if sampling and max_batch > self._sample_cap:
            self._ensure_sample_scratch(max_batch)

    def _compute_tile_logits(
        self,
        hidden: torch.Tensor,
        start: int,
        end: int,
        out_tile: torch.Tensor,
    ) -> None:
        """Compute exact logits ``hidden @ W[start:end]^T`` into ``out_tile`` for all 9 formats."""
        from ayaka.ops.backends.cuda import kernels

        w = self._head[0]
        fmt = self.weight_format
        batch = int(hidden.shape[0])
        dev = hidden.device
        w_slice = w[start:end]
        if w_slice.device != dev:
            w_slice = w_slice.to(dev, non_blocking=True)

        if fmt is ExpertWeightFormat.FP32:
            linear_f32: Any = getattr(kernels, "linear_f32", None)
            if (
                hidden.dtype == torch.float32
                and out_tile.dtype == torch.float32
                and callable(linear_f32)
                and linear_f32(hidden, w_slice, None, out_tile)
            ):
                return
            torch.mm(hidden.to(out_tile.dtype), w_slice.to(out_tile.dtype).t(), out=out_tile)
            return

        if fmt.is_float:
            if hidden.dtype == out_tile.dtype and w_slice.dtype == out_tile.dtype:
                torch.mm(hidden, w_slice.t(), out=out_tile)
            else:
                torch.mm(hidden.to(out_tile.dtype), w_slice.to(out_tile.dtype).t(), out=out_tile)
            return

        if (
            out_tile.dtype == hidden.dtype
            and hidden.dtype in (torch.bfloat16, torch.float16)
            and self._scales
        ):
            s = self._scales[0]

            def _dev_slice(t: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
                part = t[lo:hi]
                return part if part.device == dev else part.to(dev, non_blocking=True)

            if (
                fmt is ExpertWeightFormat.FP8_BLOCK128
                and (start % 128) == 0
                and (self.hidden_size % 128) == 0
            ):
                sc_slice = _dev_slice(s, start // 128, (end + 127) // 128)
                ok = (
                    kernels.fp8_block128_gemv(hidden, w_slice, sc_slice, None, out_tile)
                    if batch <= 4
                    else kernels.fp8_block128_gemm(hidden, w_slice, sc_slice, None, out_tile)
                )
                if ok:
                    return
            elif fmt is ExpertWeightFormat.FP8_CHANNEL and batch <= 4:
                if kernels.fp8_channel_gemv(
                    hidden, w_slice, _dev_slice(s, start, end), None, out_tile
                ):
                    return
            elif fmt in (ExpertWeightFormat.INT4_G128_SYM, ExpertWeightFormat.INT4_G128_ASYM):
                z_slice = _dev_slice(self._zeros[0], start, end) if self._zeros else None
                sc_slice = _dev_slice(s, start, end)
                is_sym = fmt is ExpertWeightFormat.INT4_G128_SYM
                ok = (
                    kernels.int4_gemv(
                        hidden,
                        w_slice,
                        sc_slice,
                        z_slice,
                        None,
                        out_tile,
                        group_size=self.group_size,
                        packing="packed_k",
                        symmetric=is_sym,
                        zp_offset=self.zp_offset,
                    )
                    if batch <= 4
                    else kernels.int4_gemm(
                        hidden,
                        w_slice,
                        sc_slice,
                        z_slice,
                        None,
                        out_tile,
                        group_size=self.group_size,
                        packing="packed_k",
                        symmetric=is_sym,
                        zp_offset=self.zp_offset,
                    )
                )
                if ok:
                    return
            elif fmt is ExpertWeightFormat.MXFP4_BLK32:
                if kernels.mxfp4_gemm(hidden, w_slice, _dev_slice(s, start, end), out_tile):
                    return
            elif fmt is ExpertWeightFormat.NVFP4_BLK16 and kernels.nvfp4_gemm(
                hidden, w_slice, _dev_slice(s, start, end), self.global_scale, None, out_tile
            ):
                return

        w_dq = self._dequant_chunk(start, end).to(out_tile.dtype)
        torch.mm(hidden.to(out_tile.dtype), w_dq.t(), out=out_tile)

    def _build_tier0_rows(self, row_norms: torch.Tensor) -> torch.Tensor:
        """Select hot vocabulary rows: first half low IDs + top-norm remaining rows."""
        dev = row_norms.device
        vocab = self.vocab_size
        limit = _MAX_TIER0_HOST if self._host_resident else _MAX_TIER0
        if vocab <= limit:
            return torch.arange(vocab, dtype=torch.int32, device=dev)
        low_count = limit // 2
        low_ids = torch.arange(low_count, dtype=torch.int32, device=dev)
        rem_norms = row_norms[low_count:]
        top_rem = torch.topk(rem_norms, limit - low_count, largest=True, sorted=False).indices
        hi_ids = (top_rem + low_count).to(torch.int32)
        return torch.cat((low_ids, hi_ids), dim=0).contiguous()

    def _dequant_chunk(self, start: int, end: int) -> torch.Tensor:
        """Unpack rows ``[start, end)`` of the native head into float32 on ``self._device``."""
        w = self._head[0]
        dev = self._device
        fmt = self.weight_format
        w_sub = w[start:end]
        if w_sub.device != dev:
            w_sub = w_sub.to(dev, non_blocking=True)
        if fmt.is_float:
            return w_sub.float()
        s = self._scales[0]

        def _sc_sub(lo: int, hi: int) -> torch.Tensor:
            part = s[lo:hi]
            return part if part.device == dev else part.to(dev, non_blocking=True)

        if fmt is ExpertWeightFormat.FP8_BLOCK128:
            sub = w_sub.float()
            blk_lo = start // 128
            blk_hi = (end + 127) // 128
            s_gpu = _sc_sub(blk_lo, blk_hi).float()
            row_blks = (torch.arange(start, end, device=dev) // 128) - blk_lo
            sc = s_gpu[row_blks].repeat_interleave(128, dim=1)[:, : self.hidden_size]
            return sub * sc
        if fmt is ExpertWeightFormat.FP8_CHANNEL:
            return w_sub.float() * _sc_sub(start, end).float().reshape(-1, 1)
        if fmt in (ExpertWeightFormat.INT4_G128_SYM, ExpertWeightFormat.INT4_G128_ASYM):
            shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=dev)
            unpacked = ((w_sub.unsqueeze(-1) >> shifts) & 0xF).reshape(end - start, -1).float()
            sc = _sc_sub(start, end).float().repeat_interleave(self.group_size, dim=1)
            if fmt is ExpertWeightFormat.INT4_G128_SYM:
                zp: float | torch.Tensor = 8.0
            else:
                z_raw = self._zeros[0][start:end]
                if z_raw.device != dev:
                    z_raw = z_raw.to(dev, non_blocking=True)
                z = z_raw.float() + float(self.zp_offset)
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
            device=dev,
        )
        lo = e2m1[(w_sub & 0x0F).to(torch.int64)]
        hi = e2m1[(w_sub >> 4).to(torch.int64)]
        vals = torch.stack((lo, hi), dim=-1).reshape(end - start, -1)
        if fmt is ExpertWeightFormat.MXFP4_BLK32:
            sc_u8 = _sc_sub(start, end).to(torch.int32)
            sc_f = torch.ldexp(torch.ones_like(sc_u8, dtype=torch.float32), sc_u8 - 127)
            return vals * sc_f.repeat_interleave(32, dim=1)
        sc_raw = _sc_sub(start, end)
        fp8_s = sc_raw.view(torch.float8_e4m3fn) if sc_raw.dtype == torch.uint8 else sc_raw
        sc_f = torch.nan_to_num(fp8_s.to(torch.float32), nan=0.0).repeat_interleave(16, dim=1)
        return vals * sc_f * self.global_scale

    def _chunks(self) -> Iterator[tuple[int, torch.Tensor]]:
        count = max(1, _CHUNK_ELEMENTS // self.hidden_size)
        for start in range(0, self.vocab_size, count):
            end = min(self.vocab_size, start + count)
            yield start, self._dequant_chunk(start, end)

    def _mean_row(self) -> torch.Tensor:
        dev = self._device
        total = torch.zeros(self.hidden_size, dtype=torch.float64, device=dev)
        for _, chunk in self._chunks():
            total += chunk.sum(0, dtype=torch.float64)
        return (total / self.vocab_size).float()

    def _directions(self, mean: torch.Tensor, rank: int) -> torch.Tensor:
        """Streaming Randomized Subspace Sketch for top-``rank`` principal directions.

        Replaces the O(H^2) Gram matrix (1 GiB at H=16,384) with O(H * (rank + 32)) memory
        (< 6 MB at H=16,384) and O(V * H * 96) work via chunked subspace iteration.
        """
        dev = self._device
        dim = self.hidden_size
        linalg: Any = torch.linalg
        generator = torch.Generator(device=dev).manual_seed(0)
        width = min(dim, rank + _SKETCH_OVERSAMPLE)
        q = torch.randn((dim, width), generator=generator, device=dev, dtype=torch.float32)
        q = cast("torch.Tensor", linalg.qr(q).Q)

        for _ in range(_SKETCH_ITERS):
            z = torch.zeros((dim, width), dtype=torch.float32, device=dev)
            for _, chunk in self._chunks():
                centred = chunk - mean
                z.addmm_(centred.transpose(0, 1), centred @ q)
            q = cast("torch.Tensor", linalg.qr(z).Q)

        small = torch.zeros((width, width), dtype=torch.float32, device=dev)
        for _, chunk in self._chunks():
            proj = (chunk - mean) @ q
            small.addmm_(proj.transpose(0, 1), proj)
        vectors = cast("torch.Tensor", linalg.eigh(small).eigenvectors)[:, -rank:]
        return (q @ vectors).transpose(0, 1).contiguous()

    def _index_cuda(self, start: int, chunk: torch.Tensor, row_norms: torch.Tensor) -> None:
        """Fused CUDA builder path for chunk ``[start, end)`` (zero duplicate swizzle VRAM)."""
        from ayaka.ops.backends.cuda import kernels

        end = start + int(chunk.shape[0])
        chunk_norms = _norms(chunk)
        row_norms[start:end] = chunk_norms[:, 0]
        centred = chunk - self.mean
        directions = self.basis.transpose(0, 1)

        coords_f = centred @ directions
        c_max = coords_f.abs().amax(dim=1, keepdim=True)
        c_scale = torch.where(c_max > 0, c_max / 127.0, torch.ones_like(c_max))
        coords_i8 = (coords_f / c_scale).round().clamp(-127.0, 127.0).to(torch.int8)
        coords_q = coords_i8.float() * c_scale
        residual_raw = (centred - coords_q @ self.basis).contiguous()
        slack = _NORM_SLACK * _norms(residual_raw @ directions)[:, 0]
        slack = (slack + _SUM_SLACK * (chunk_norms + _norms(self.mean))[:, 0]).contiguous()
        c_scale_flat = c_scale[:, 0].contiguous()

        self.coords[start:end] = coords_i8
        kernels.pruned_head_build_chunk(
            residual_raw,
            c_scale_flat,
            slack,
            plane0=self.plane0,
            plane1=self.plane1,
            plane2=self.plane2,
            plane3=self.plane3,
            meta1=self.meta1,
            meta234=self.meta234,
            row_offset=start,
            vocab=self.vocab_size,
            dim=self.hidden_size,
            use_rht=self._use_rht,
            planes_tiled=self._planes_tiled,
            norm_slack=_NORM_SLACK,
        )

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
        """Write greedy token(s) of ``hidden`` (``[B, hidden]``, any ``B >= 1``) to ``out``.

        Automatically selects Regime 1 (``B <= 4``), Regime 2 W4A8 + Row-Grouped Stage 5
        (``5 <= B <= crossover``), or Regime 3 Vocab-Tiled L2-hot merge (``B > crossover``).
        CUDA-Graph-safe for ``B <= 4`` once :meth:`ensure_batch` covers ``B``.
        """
        from ayaka.ops.backends.cuda import kernels

        batch = int(hidden.shape[0]) if hidden.ndim == 2 else 1
        if batch <= 4:
            self.topk(hidden, 1, out, bitmask=bitmask, force_s8=force_s8)
            return
        if (
            not force_s8
            and batch <= self.batched_crossover_batch(top_k=1)
            and kernels.has_pruned_head_batched()
        ):
            self.batched_argmax(hidden, out, bitmask=bitmask)
            return
        self.vocab_tiled_argmax(hidden, out, bitmask=bitmask)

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

        Supports any batch size ``B >= 1`` across all 3 full-spectrum regimes, optional
        ``logit_softcap``, and optional ``llguidance`` ``bitmask`` (``[B, ceil(vocab / 32)]``).
        CUDA-Graph-safe for ``B <= 4`` once :meth:`ensure_batch` covers ``B``.
        """
        from ayaka.ops.backends.cuda import kernels

        batch = int(hidden.shape[0]) if hidden.ndim == 2 else 1
        if batch > 4:
            if (
                not force_s8
                and batch <= self.batched_crossover_batch(top_k=k)
                and kernels.has_pruned_head_batched()
            ):
                self.batched_topk(hidden, k, out_ids, out_vals, bitmask=bitmask)
                return
            self.vocab_tiled_topk(hidden, k, out_ids, out_vals, bitmask=bitmask)
            return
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
            head_dev_ptr=self._head_dev_ptr,
            head_scales_dev_ptr=self._scales_dev_ptr,
            head_zeros_dev_ptr=self._zeros_dev_ptr,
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
        if rows > 4:
            if (
                not force_s8
                and rows <= self.batched_crossover_batch(top_k=k)
                and kernels.has_pruned_head_batched()
            ):
                self.batched_sample_topk(
                    hidden, batch, out, sampling_ops=sampling_ops, bitmask=bitmask, k=k
                )
                return
            self.vocab_tiled_sample_topk(
                hidden, batch, out, sampling_ops=sampling_ops, bitmask=bitmask, k=k
            )
            return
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
        fallback: bool = False,
    ) -> bool:
        """Exact canonical sampling for ``top_k == 0, top_p >= 1.0, min_p > 0`` rows.

        When ``fallback=False`` (default), returns ``True`` if every row fit within the
        ``512``-candidate fast path or ``False`` if any row overflowed. When ``fallback=True``,
        overflow rows (and ``B > crossover`` batches) are automatically completed via
        :meth:`dense_chunked_sample` so the call always populates ``out`` bit-exact and
        returns ``True``.
        """
        from ayaka.ops.backends.cuda import kernels

        rows = int(hidden.shape[0])
        if rows > kernels.PRUNED_HEAD_MAX_BATCH:
            if (
                not force_s8
                and rows <= self.batched_crossover_batch(top_k=0)
                and kernels.has_pruned_head_batched()
            ):
                ov = self.batched_sample_minp(
                    hidden,
                    batch,
                    out,
                    sampling_ops=sampling_ops,
                    bitmask=bitmask,
                    allow_fallback=fallback,
                )
                return fallback or ov == 0
            if fallback:
                self.dense_chunked_sample(
                    hidden, batch, out, sampling_ops=sampling_ops, bitmask=bitmask
                )
                return True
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
            head_dev_ptr=self._head_dev_ptr,
            head_scales_dev_ptr=self._scales_dev_ptr,
            head_zeros_dev_ptr=self._zeros_dev_ptr,
        )
        stride = kernels.PRUNED_HEAD_ROW_STATE_BYTES // 4
        if bool((self.state.view(-1, stride)[:rows, 13] != 0).any().item()):
            if fallback:
                self.dense_chunked_sample(
                    h_in, batch, out, sampling_ops=sampling_ops, bitmask=mask_in
                )
                return True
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

    # ------------------------------------------------------------------
    # Regime 2 (B = 5..512+): Single-Pass Fused W4A8 + Row-Grouped Stage 5
    # ------------------------------------------------------------------

    def batched_argmax(
        self,
        hidden: torch.Tensor,
        out: torch.Tensor,
        *,
        bitmask: torch.Tensor | None = None,
    ) -> int:
        """Regime-2 exact greedy argmax with Per-Row Overflow Valve; returns overflow count."""
        return self.batched_topk(hidden, 1, out, bitmask=bitmask)

    def batched_topk(
        self,
        hidden: torch.Tensor,
        k: int,
        out_ids: torch.Tensor,
        out_vals: torch.Tensor | None = None,
        *,
        bitmask: torch.Tensor | None = None,
    ) -> int:
        """Regime-2 exact ``top_k <= 64`` (Single-Pass W4A8 + Inverted Row-Grouped Stage 5).

        Any row whose survivors exceed ``PRUNED_HEAD_BATCHED_SURV_CAP`` sets its overflow bit
        and is completed via :meth:`vocab_tiled_topk` (0 ``[B, V]`` allocation). Returns the
        number of overflow rows completed via Regime 3.
        """
        from ayaka.ops.backends.cuda import kernels

        if not kernels.has_pruned_head_batched():
            raise BackendError("ayaka_cuda_kernels was built without ayaka_pruned_head_batched")
        h_in = (
            hidden
            if (hidden.ndim == 2 and hidden.is_contiguous())
            else hidden.reshape(-1, self.hidden_size).contiguous()
        )
        batch = int(h_in.shape[0])
        mask_in = (
            None
            if bitmask is None
            else (bitmask if bitmask.is_contiguous() else bitmask.contiguous())
        )
        work, state, overflow = self._ensure_batched_scratch(batch)
        tier0 = self.tier0_rows
        kernels.pruned_head_batched(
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
            tier0_rows=tier0,
            token_bitmask=mask_in,
            work=work,
            state=state,
            overflow_flags=overflow,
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
            logit_softcap=self.logit_softcap or 0.0,
            head_dev_ptr=self._head_dev_ptr,
            head_scales_dev_ptr=self._scales_dev_ptr,
            head_zeros_dev_ptr=self._zeros_dev_ptr,
        )
        ov_flags = overflow[:batch]
        if not bool((ov_flags != 0).any().item()):
            return 0
        ov_idx = (ov_flags != 0).nonzero(as_tuple=False).flatten()
        ov_n = int(ov_idx.numel())
        ov_h = h_in.index_select(0, ov_idx)
        ov_mask = None if mask_in is None else mask_in.index_select(0, ov_idx)
        v3_ov_limit = (
            32
            if self._host_resident
            else (16 if self.logit_softcap is not None else (4 if self.hidden_size >= 4096 else 8))
        )
        if k == 1 and out_vals is None and out_ids.ndim == 1:
            ov_out = torch.empty(ov_n, dtype=torch.int64, device=h_in.device)
            if ov_n <= v3_ov_limit:
                step = kernels.PRUNED_HEAD_MAX_BATCH
                for s0 in range(0, ov_n, step):
                    s1 = min(ov_n, s0 + step)
                    self.argmax(
                        ov_h[s0:s1],
                        ov_out[s0:s1],
                        bitmask=None if ov_mask is None else ov_mask[s0:s1],
                    )
            else:
                self.vocab_tiled_argmax(ov_h, ov_out, bitmask=ov_mask)
            out_ids.index_copy_(0, ov_idx, ov_out)
        else:
            ov_ids = torch.empty((ov_n, k), dtype=torch.int64, device=h_in.device)
            ov_vals = (
                torch.empty((ov_n, k), dtype=torch.float32, device=h_in.device)
                if out_vals is not None
                else None
            )
            if ov_n <= v3_ov_limit:
                step = kernels.PRUNED_HEAD_MAX_BATCH
                for s0 in range(0, ov_n, step):
                    s1 = min(ov_n, s0 + step)
                    self.topk(
                        ov_h[s0:s1],
                        k,
                        ov_ids[s0:s1],
                        None if ov_vals is None else ov_vals[s0:s1],
                        bitmask=None if ov_mask is None else ov_mask[s0:s1],
                    )
            else:
                self.vocab_tiled_topk(ov_h, k, ov_ids, ov_vals, bitmask=ov_mask)
            if out_ids.ndim == 1 and k == 1:
                out_ids.index_copy_(0, ov_idx, ov_ids.squeeze(1))
            else:
                out_ids.view(batch, k).index_copy_(0, ov_idx, ov_ids)
            if out_vals is not None and ov_vals is not None:
                if out_vals.ndim == 1 and k == 1:
                    out_vals.index_copy_(0, ov_idx, ov_vals.squeeze(1))
                else:
                    out_vals.view(batch, k).index_copy_(0, ov_idx, ov_vals)
        return ov_n

    def batched_sample_topk(
        self,
        hidden: torch.Tensor,
        batch: SamplingBatch,
        out: torch.Tensor,
        *,
        sampling_ops: SamplingOps,
        bitmask: torch.Tensor | None = None,
        k: int = 64,
    ) -> int:
        """Regime-2 exact canonical Philox-4x32-10 sampling for ``top_k <= 64`` (or greedy)."""
        from ayaka.ops.backends.cuda import kernels

        rows = int(hidden.shape[0])
        k_eff = min(k, kernels.PRUNED_HEAD_MAX_TOPK, self.vocab_size)
        s_ids, s_vals, s_u, s_pos = self._ensure_sample_scratch(rows)
        ids = s_ids[:rows] if int(s_ids.shape[1]) == k_eff else s_ids[:rows, :k_eff].contiguous()
        vals = (
            s_vals[:rows] if int(s_vals.shape[1]) == k_eff else s_vals[:rows, :k_eff].contiguous()
        )
        u = s_u[:rows]
        pos = s_pos[:rows]

        ov = self.batched_topk(hidden, k_eff, ids, vals, bitmask=bitmask)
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
        return ov

    def batched_sample_minp(
        self,
        hidden: torch.Tensor,
        batch: SamplingBatch,
        out: torch.Tensor,
        *,
        sampling_ops: SamplingOps,
        bitmask: torch.Tensor | None = None,
        allow_fallback: bool = True,
    ) -> int:
        """Regime-2 exact canonical sampling for ``top_k == 0, top_p >= 1.0, min_p > 0``.

        When ``allow_fallback=True``, only overflow rows are completed via
        :meth:`dense_chunked_sample`. Returns the number of overflow rows.
        """
        from ayaka.ops.backends.cuda import kernels

        if not kernels.has_pruned_head_batched():
            raise BackendError("ayaka_cuda_kernels was built without ayaka_pruned_head_batched")
        h_in = hidden if hidden.is_contiguous() else hidden.contiguous()
        rows = int(h_in.shape[0])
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

        work, state, overflow = self._ensure_batched_scratch(rows)
        _, _, s_u, s_pos = self._ensure_sample_scratch(rows)
        m_ids, m_vals, m_zeros_k, m_ones_p = self._ensure_minp_scratch(rows)
        width = int(m_ids.shape[1])
        ids = m_ids[:rows]
        vals = m_vals[:rows]
        tier0 = self.tier0_rows

        kernels.pruned_head_batched(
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
            tier0_rows=tier0,
            token_bitmask=mask_in,
            temperature=temp_in,
            min_p=minp_in,
            work=work,
            state=state,
            overflow_flags=overflow,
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
            logit_softcap=self.logit_softcap or 0.0,
            head_dev_ptr=self._head_dev_ptr,
            head_scales_dev_ptr=self._scales_dev_ptr,
            head_zeros_dev_ptr=self._zeros_dev_ptr,
        )

        ov_mask = overflow[:rows] != 0
        if not bool(ov_mask.any().item()):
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
            return 0

        ov_idx = ov_mask.nonzero(as_tuple=False).flatten()
        ov_n = int(ov_idx.numel())
        if not allow_fallback:
            return ov_n

        ok_idx = (~ov_mask).nonzero(as_tuple=False).flatten()
        ok_n = int(ok_idx.numel())
        if ok_n > 0:
            ok_ids = ids.index_select(0, ok_idx)
            ok_vals = vals.index_select(0, ok_idx)
            ok_sb = _index_sampling_batch(batch, ok_idx)
            perm_ids, order = torch.sort(ok_ids, dim=-1)
            perm_vals = torch.gather(ok_vals, 1, order)
            ok_u = s_u[:ok_n]
            ok_pos = s_pos[:ok_n]
            sampling_ops.uniform(
                ok_sb.seeds, ok_sb.positions, ok_sb.sequences, ok_u, stream=DrawStream.PICK
            )
            sampling_ops.sample(
                perm_vals,
                ok_sb.temperature,
                m_zeros_k[:ok_n],
                m_ones_p[:ok_n],
                ok_sb.min_p,
                ok_u,
                ok_pos,
            )
            out.index_copy_(0, ok_idx, torch.gather(perm_ids, 1, ok_pos.unsqueeze(1)).squeeze(1))

        ov_sb = _index_sampling_batch(batch, ov_idx)
        ov_out = torch.empty(ov_n, dtype=torch.int64, device=h_in.device)
        ov_mask_t = None if mask_in is None else mask_in.index_select(0, ov_idx)
        ov_h = h_in.index_select(0, ov_idx)
        v3_ov_limit = (
            32
            if self._host_resident
            else (16 if self.logit_softcap is not None else (4 if self.hidden_size >= 4096 else 8))
        )
        if ov_n <= v3_ov_limit:
            step = kernels.PRUNED_HEAD_MAX_BATCH
            for s0 in range(0, ov_n, step):
                s1 = min(ov_n, s0 + step)
                sub_idx = torch.arange(s0, s1, dtype=torch.int64, device=h_in.device)
                self.sample_minp(
                    ov_h[s0:s1],
                    _index_sampling_batch(ov_sb, sub_idx),
                    ov_out[s0:s1],
                    sampling_ops=sampling_ops,
                    bitmask=None if ov_mask_t is None else ov_mask_t[s0:s1],
                    fallback=True,
                )
        else:
            self.dense_chunked_sample(
                ov_h,
                ov_sb,
                ov_out,
                sampling_ops=sampling_ops,
                bitmask=ov_mask_t,
            )
        out.index_copy_(0, ov_idx, ov_out)
        return ov_n

    # ------------------------------------------------------------------
    # Regime 3 (Zero-[B, V]-HBM): L2-Hot Vocab-Tiled Merge & Chunked PR 1
    # ------------------------------------------------------------------

    def vocab_tiled_argmax(
        self,
        hidden: torch.Tensor,
        out: torch.Tensor,
        *,
        bitmask: torch.Tensor | None = None,
        tile_vocab: int = _DEFAULT_TILE_VOCAB,
    ) -> None:
        """Regime-3 1-pass L2-hot Vocab-Tiled exact argmax (0 ``[B, V]`` HBM, CUDA-Graph-safe)."""
        from ayaka.ops.backends.cuda import kernels

        if not kernels.has_vocab_tiled_head():
            raise BackendError("ayaka_cuda_kernels was built without vocab_tiled_head")
        h_in = (
            hidden
            if (hidden.ndim == 2 and hidden.is_contiguous())
            else hidden.reshape(-1, self.hidden_size).contiguous()
        )
        batch = int(h_in.shape[0])
        mask_in = (
            None
            if bitmask is None
            else (bitmask if bitmask.is_contiguous() else bitmask.contiguous())
        )
        tile_v = self._resolved_tile_vocab(tile_vocab, batch)
        tile_dtype = torch.float32 if self.logit_softcap is not None else h_in.dtype
        keys_buf, tile_buf = self._ensure_vt_scratch(batch, 1, tile_v, tile_dtype)
        keys = keys_buf.view(-1)[:batch]
        softcap = self.logit_softcap or 0.0

        for start in range(0, self.vocab_size, tile_v):
            end = min(self.vocab_size, start + tile_v)
            cur_v = end - start
            tile_out = tile_buf.view(-1)[: batch * cur_v].view(batch, cur_v)
            self._compute_tile_logits(h_in, start, end, tile_out)
            is_last = end >= self.vocab_size
            kernels.vocab_tiled_merge_argmax(
                tile_out,
                running_keys=keys,
                out_ids=out if is_last else None,
                vocab_offset=start,
                total_vocab=self.vocab_size,
                token_bitmask=mask_in,
                logit_softcap=softcap,
                is_last_tile=is_last,
            )

    def vocab_tiled_topk(
        self,
        hidden: torch.Tensor,
        k: int,
        out_ids: torch.Tensor,
        out_vals: torch.Tensor | None = None,
        *,
        bitmask: torch.Tensor | None = None,
        tile_vocab: int = _DEFAULT_TILE_VOCAB,
    ) -> None:
        """Regime-3 1-pass L2-hot Vocab-Tiled exact ``top_k <= 64`` (0 ``[B, V]`` HBM)."""
        from ayaka.ops.backends.cuda import kernels

        if not kernels.has_vocab_tiled_head():
            raise BackendError("ayaka_cuda_kernels was built without vocab_tiled_head")
        h_in = (
            hidden
            if (hidden.ndim == 2 and hidden.is_contiguous())
            else hidden.reshape(-1, self.hidden_size).contiguous()
        )
        batch = int(h_in.shape[0])
        mask_in = (
            None
            if bitmask is None
            else (bitmask if bitmask.is_contiguous() else bitmask.contiguous())
        )
        tile_v = self._resolved_tile_vocab(tile_vocab, batch)
        tile_dtype = torch.float32 if self.logit_softcap is not None else h_in.dtype
        keys_buf, tile_buf = self._ensure_vt_scratch(batch, k, tile_v, tile_dtype)
        keys = keys_buf.view(-1)[: batch * k].view(batch, k)
        softcap = self.logit_softcap or 0.0

        for start in range(0, self.vocab_size, tile_v):
            end = min(self.vocab_size, start + tile_v)
            cur_v = end - start
            tile_out = tile_buf.view(-1)[: batch * cur_v].view(batch, cur_v)
            self._compute_tile_logits(h_in, start, end, tile_out)
            is_last = end >= self.vocab_size
            kernels.vocab_tiled_merge_topk(
                tile_out,
                running_keys=keys,
                out_ids=out_ids if is_last else None,
                out_vals=out_vals if is_last else None,
                vocab_offset=start,
                total_vocab=self.vocab_size,
                top_k=k,
                token_bitmask=mask_in,
                logit_softcap=softcap,
                is_last_tile=is_last,
            )

    def vocab_tiled_sample_topk(
        self,
        hidden: torch.Tensor,
        batch: SamplingBatch,
        out: torch.Tensor,
        *,
        sampling_ops: SamplingOps,
        bitmask: torch.Tensor | None = None,
        k: int = 64,
        tile_vocab: int = _DEFAULT_TILE_VOCAB,
    ) -> None:
        """Regime-3 exact canonical Philox-4x32-10 sampling for ``top_k <= 64`` (graph-safe)."""
        from ayaka.ops.backends.cuda import kernels

        rows = int(hidden.shape[0])
        k_eff = min(k, kernels.PRUNED_HEAD_MAX_TOPK, self.vocab_size)
        s_ids, s_vals, s_u, s_pos = self._ensure_sample_scratch(rows)
        ids = s_ids[:rows] if int(s_ids.shape[1]) == k_eff else s_ids[:rows, :k_eff].contiguous()
        vals = (
            s_vals[:rows] if int(s_vals.shape[1]) == k_eff else s_vals[:rows, :k_eff].contiguous()
        )
        u = s_u[:rows]
        pos = s_pos[:rows]

        self.vocab_tiled_topk(hidden, k_eff, ids, vals, bitmask=bitmask, tile_vocab=tile_vocab)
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

    def dense_chunked_sample(
        self,
        hidden: torch.Tensor,
        batch: SamplingBatch,
        out: torch.Tensor,
        *,
        sampling_ops: SamplingOps,
        bitmask: torch.Tensor | None = None,
        max_chunk_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        """Exact canonical PR 1 histogram sampling in bounded-VRAM batch chunks."""
        h_in = hidden if hidden.is_contiguous() else hidden.contiguous()
        rows = int(h_in.shape[0])
        if rows == 0:
            return
        elem_bytes = (
            4 if (bitmask is not None or self.logit_softcap is not None) else h_in.element_size()
        )
        chunk_rows = max(1, min(rows, max_chunk_bytes // max(1, self.vocab_size * elem_bytes)))
        out_dtype = torch.float32 if self.logit_softcap is not None else h_in.dtype
        chunk_buf = torch.empty((chunk_rows, self.vocab_size), dtype=out_dtype, device=h_in.device)
        u_buf = torch.empty(chunk_rows, dtype=torch.float32, device=h_in.device)

        for start in range(0, rows, chunk_rows):
            end = min(rows, start + chunk_rows)
            n = end - start
            logits = chunk_buf[:n]
            self._compute_tile_logits(h_in[start:end], 0, self.vocab_size, logits)
            x = logits
            if self.logit_softcap is not None:
                c = self.logit_softcap
                x = (torch.tanh(x.to(torch.float64) / c) * c).to(torch.float32)
            if bitmask is not None:
                if x.dtype != torch.float32 or x is logits:
                    x = x.to(torch.float32, copy=True)
                sampling_ops.apply_token_bitmask(x, bitmask[start:end])
            if batch.all_greedy:
                sampling_ops.argmax(x, out[start:end])
            else:
                part = _slice_sampling_batch(batch, slice(start, end))
                u = u_buf[:n]
                sampling_ops.uniform(
                    part.seeds, part.positions, part.sequences, u, stream=DrawStream.PICK
                )
                sampling_ops.sample(
                    x,
                    part.temperature,
                    part.top_k,
                    part.top_p,
                    part.min_p,
                    u,
                    out[start:end],
                )


def _slice_sampling_batch(batch: SamplingBatch, rows: slice) -> SamplingBatch:
    return replace(
        batch,
        seeds=batch.seeds[rows],
        positions=batch.positions[rows],
        sequences=batch.sequences[rows],
        temperature=batch.temperature[rows],
        top_k=batch.top_k[rows],
        top_p=batch.top_p[rows],
        min_p=batch.min_p[rows],
    )


def _index_sampling_batch(batch: SamplingBatch, idx: torch.Tensor) -> SamplingBatch:
    return replace(
        batch,
        seeds=batch.seeds.index_select(0, idx),
        positions=batch.positions.index_select(0, idx),
        sequences=batch.sequences.index_select(0, idx),
        temperature=batch.temperature.index_select(0, idx),
        top_k=batch.top_k.index_select(0, idx),
        top_p=batch.top_p.index_select(0, idx),
        min_p=batch.min_p.index_select(0, idx),
    )


def _norms(rows: torch.Tensor) -> torch.Tensor:
    """Euclidean norm of each row as a column vector."""
    return rows.square().sum(-1, keepdim=True).sqrt()
