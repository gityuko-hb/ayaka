"""Universal multi-precision exact pruned output head (bit-planar 1+1+1+1 progressive cascade).

Supports all 9 ``ExpertWeightFormat`` head encodings (``FP32``, ``BF16``, ``FP16``,
``FP8_BLOCK128``, ``FP8_CHANNEL``, ``INT4_G128_SYM``, ``INT4_G128_ASYM``, ``MXFP4_BLK32``,
``NVFP4_BLK16``) and both greedy ``argmax`` and exact ``topk`` (``1 <= k <= 64``) with
bit-exact smallest-ID tie-breaking matching the dense native head.

For each row ``w`` of the head, centered around mean ``mu`` and deflated by rank-``_RANK``
orthonormal directions ``P``::

    w = mu + (coords_i8 * coord_scale) @ P + residual

The residual is quantized into 4 bit-planes (``plane0`` = sign/MSB .. ``plane3`` = LSB):
- Pass 1 scans ONLY ``plane0`` (1 bit/elem = 63.6 MB for 248,320 x 2,048) + ``coords_i8``
  (15.9 MB) + ``meta1`` (4.0 MB) = 83.5 MB using Ampere/Ada/Hopper ``mma.b1.xor.popc``.
- Passes 2, 3, and 4 progressively read ``plane1``, ``plane2``, and ``plane3`` ONLY for rows
  whose Cauchy-Schwarz upper bound still reaches the ``k``-th exact seed logit.
- Pass 5 evaluates the exact native format dot product ONLY for the surviving rows.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Final, cast

import torch
from torch import nn

from ayaka.core.errors import BackendError
from ayaka.memory.expert_format import ExpertWeightFormat

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["PrunedHead"]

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
#: Exact upper bound factor for ||q - q_int16|| / ||q|| <= sqrt(dim) / 65534 (with slack).
_Q16_ERR_SLACK: Final = 1.01

_FLOAT_DTYPE_TO_FORMAT: Final[dict[torch.dtype, ExpertWeightFormat]] = {
    torch.float32: ExpertWeightFormat.FP32,
    torch.bfloat16: ExpertWeightFormat.BF16,
    torch.float16: ExpertWeightFormat.FP16,
}


def _align16(n: int) -> int:
    return (n + 15) & ~15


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


def _can_tile_plane0(device: torch.device, dim: int) -> bool:
    if device.type != "cuda" or dim % 256 != 0:
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return 8 <= major < 10


def _pack_bitplane(bits: torch.Tensor) -> torch.Tensor:
    """Pack boolean/uint8 ``[N, D]`` (``D % 32 == 0``) into ``[N, D // 32]`` uint32."""
    n_rows, dim = int(bits.shape[0]), int(bits.shape[1])
    b = bits.reshape(n_rows, dim // 32, 32).to(torch.int64)
    shifts = torch.arange(32, dtype=torch.int64, device=bits.device)
    packed_i64 = (b << shifts).sum(dim=-1)
    return packed_i64.to(torch.uint32).contiguous()


class PrunedHead(nn.Module):
    """Universal bit-exact pruned output head for greedy ``argmax`` and exact ``topk`` (``<= 64``).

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

        if not kernels.has_pruned_head_v2():
            raise BackendError("the native CUDA kernels were built without pruned_head v2")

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
        self._plane0_tiled = _can_tile_plane0(weight.device, dim)
        words = dim // 32

        with torch.inference_mode(False), torch.no_grad():
            mean = self._mean_row()
            basis = self._directions(mean, _RANK)
            p0_raw = torch.empty((vocab, words), dtype=torch.uint32, device=weight.device)
            p1_raw = torch.empty((vocab, words), dtype=torch.uint32, device=weight.device)
            p2_raw = torch.empty((vocab, words), dtype=torch.uint32, device=weight.device)
            tables: dict[str, torch.Tensor] = {
                "plane3": torch.empty((vocab, words), dtype=torch.uint32, device=weight.device),
                "coords": torch.empty((vocab, _RANK), dtype=torch.int8, device=weight.device),
                "meta1": torch.zeros((vocab, 4), dtype=torch.float32, device=weight.device),
                "meta234": torch.zeros((vocab, 8), dtype=torch.float32, device=weight.device),
                "basis": basis,
                "mean": mean,
                "work": torch.zeros(
                    kernels.pruned_head_work_bytes_v2(vocab, dim, _RANK),
                    dtype=torch.uint8,
                    device=weight.device,
                ),
                "state": torch.zeros(
                    kernels.PRUNED_HEAD_V2_STATE_BYTES // 4,
                    dtype=torch.int32,
                    device=weight.device,
                ),
            }
            for name, table in tables.items():
                self.register_buffer(name, table, persistent=False)

            for start, chunk in self._chunks():
                self._index(start, chunk, p0_raw, p1_raw, p2_raw)

            if self._plane0_tiled:
                tiles16 = (vocab + 15) // 16
                pad_rows = tiles16 * 16 - vocab

                def _swizzle(plane: torch.Tensor) -> torch.Tensor:
                    padded = (
                        torch.cat(
                            (
                                plane,
                                torch.zeros(
                                    (pad_rows, words), dtype=torch.uint32, device=weight.device
                                ),
                            ),
                            dim=0,
                        )
                        if pad_rows > 0
                        else plane
                    )
                    # Lane-swizzled [tiles16, dim/256, 32, 4] uint32 for coalesced uint4 mma.b1
                    return (
                        padded.reshape(tiles16, 2, 8, dim // 256, 2, 4)
                        .permute(0, 3, 2, 5, 4, 1)
                        .reshape(tiles16, dim // 256, 32, 4)
                        .contiguous()
                    )

                p0_final = _swizzle(p0_raw)
                p1_final = _swizzle(p1_raw)
                p2_final = _swizzle(p2_raw)
            else:
                p0_final, p1_final, p2_final = p0_raw, p1_raw, p2_raw
            self.register_buffer("plane0", p0_final, persistent=False)
            self.register_buffer("plane1", p1_final, persistent=False)
            self.register_buffer("plane2", p2_final, persistent=False)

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
    def index_bytes(vocab_size: int, hidden_size: int) -> int:
        """Exact device bytes of the v2 bit-planar index + scratch buffers."""
        words = hidden_size // 32
        p_rows = ((vocab_size + 15) // 16) * 16 if hidden_size % 256 == 0 else vocab_size
        planes = (3 * p_rows + vocab_size) * words * 4
        coords = vocab_size * _RANK
        metas = vocab_size * (4 + 8) * 4
        basis_mean = 4 * hidden_size * (_RANK + 1)
        scan_blocks = (vocab_size + 63) // 64
        work = 0
        for sz in (
            hidden_size * 4,
            _RANK * 4,
            8 * words * 4,
            8 * words * 4,
            vocab_size * 4,
            vocab_size * 4,
            vocab_size * 4,
            vocab_size * 4,
            vocab_size * 4,
            scan_blocks * 4,
            scan_blocks * 4,
            128 * 8,
            128 * 4,
            vocab_size * 4,
            vocab_size * 4,
            vocab_size * 8,
            ((vocab_size + 31) // 32) * 4,
            16 * 4 * 4,
        ):
            work = _align16(work + sz)
        return planes + coords + metas + basis_mean + work + 640

    @property
    def rows_read(self) -> int:
        """Rows read in full during Pass 5 of the last :meth:`argmax` / :meth:`topk`."""
        return int(self.state[5].item())

    def _dequant_chunk(self, start: int, end: int) -> torch.Tensor:
        """Unpack rows ``[start, end)`` of the native head into float32 ``[rows, hidden]``."""
        w = self._head[0]
        fmt = self.weight_format
        if fmt.is_float:
            return w[start:end].float()
        s = self._scales[0]
        if fmt is ExpertWeightFormat.FP8_BLOCK128:
            sub = w[start:end].float()
            # Handle arbitrary row boundaries cleanly by gathering row_idx // 128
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
        # NVFP4_BLK16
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
    ) -> None:
        """Build 4 bit-planes, int8 coords, and rigorous per-stage bounds for ``[start, end)``."""
        end = start + int(chunk.shape[0])
        dim = self.hidden_size
        centred = chunk - self.mean
        directions = self.basis.transpose(0, 1)

        # Quantize rank-64 coordinates to int8 per row (half the HBM traffic of FP16 coords).
        coords_f = centred @ directions
        c_max = coords_f.abs().amax(dim=1, keepdim=True)
        c_scale = torch.where(c_max > 0, c_max / 127.0, torch.ones_like(c_max))
        coords_i8 = (coords_f / c_scale).round().clamp(-127.0, 127.0).to(torch.int8)
        coords_q = coords_i8.float() * c_scale
        residual = centred - coords_q @ self.basis
        rad0 = _norms(residual)[:, 0]

        # Optimal 4-bit uniform quantization per row (identical accuracy to v1).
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

        # Extract the 4 bit-planes (b3=MSB/sign, b2, b1, b0=LSB).
        bit3 = (codes >> 3) & 1
        bit2 = (codes >> 2) & 1
        bit1 = (codes >> 1) & 1
        bit0 = codes & 1
        p0_raw[start:end] = _pack_bitplane(bit3)
        p1_raw[start:end] = _pack_bitplane(bit2)
        p2_raw[start:end] = _pack_bitplane(bit1)
        self.plane3[start:end] = _pack_bitplane(bit0)
        self.coords[start:end] = coords_i8

        u3 = bit3.float() * 2.0 - 1.0
        u2 = bit2.float() * 2.0 - 1.0
        u1 = bit1.float() * 2.0 - 1.0

        # Stage 1 (1-bit plane0): optimal step s1 and exact radius rad1.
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

        # Rigorous per-row slack (residual inside P + FP32 sum slack) & q_int16 error bound.
        slack = _NORM_SLACK * _norms(residual @ directions)[:, 0]
        slack = slack + _SUM_SLACK * (_norms(chunk) + _norms(self.mean))[:, 0]
        q16_ratio = _Q16_ERR_SLACK * (math.sqrt(dim) / 65534.0)

        m1 = self.meta1[start:end]
        m1[:, 0] = c_scale[:, 0]
        m1[:, 1] = s1[:, 0]
        # Pass 1 folds ||r_v|| * ||q - q_hat|| <= q16_ratio * rad0 * ||q|| directly into rad1_eff.
        m1[:, 2] = _NORM_SLACK * (rad1 + q16_ratio * rad0)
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

    def argmax(self, hidden: torch.Tensor, out: torch.Tensor) -> None:
        """Write the greedy token of ``hidden`` (``[1, hidden]``) to ``out`` (``[1]`` int64).

        CUDA-Graph-safe (launches kernels only, zero host sync).
        """
        self.topk(hidden, 1, out)

    def topk(
        self,
        hidden: torch.Tensor,
        k: int,
        out_ids: torch.Tensor,
        out_vals: torch.Tensor | None = None,
    ) -> None:
        """Write exact top-``k`` (``1 <= k <= 64``) token IDs (and optional logits) of ``hidden``.

        Matches dense ``linear(hidden, head)`` (and optional ``C * tanh(z / C)`` when
        ``logit_softcap`` is set, exploiting strict monotonicity to preserve exact ordering)
        followed by descending sort with smallest-ID tie-breaking. CUDA-Graph-safe.
        """
        from ayaka.ops.backends.cuda import kernels

        kernels.pruned_head_topk_v2(
            hidden,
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
            work=self.work,
            state=self.state,
            out_ids=out_ids,
            out_vals=out_vals,
            vocab=self.vocab_size,
            dim=self.hidden_size,
            rank=_RANK,
            top_k=k,
            weight_format=int(self.weight_format),
            group_size=self.group_size,
            zp_offset=self.zp_offset,
            global_scale=self.global_scale,
            plane0_tiled=self._plane0_tiled,
        )
        if out_vals is not None and self.logit_softcap is not None:
            out_vals.div_(self.logit_softcap).tanh_().mul_(self.logit_softcap)


def _norms(rows: torch.Tensor) -> torch.Tensor:
    """Euclidean norm of each row as a column vector."""
    return rows.square().sum(-1, keepdim=True).sqrt()
