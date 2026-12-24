"""3-bit LUT-3 (W3A16) group-quantized weight-only linear method.

Packs 32 consecutive 3-bit unsigned codebook indices ``q[0..31] in [0..7]`` into
3 ``int32`` words (96 bits = exact 3.00 bits/weight), paired with per-group scales
and an 8-entry float32 codebook (defaulting to Gaussian-optimal Lloyd-Max 3-bit
centroids). Works on both CPU (pure PyTorch reference) and CUDA (fused warp-tiled
``ayaka_lut3_linear`` kernel in ``csrc/gemm/lut3_gemm.cu``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import torch
from torch import nn

from ayaka.core.errors import ModelLoadError
from ayaka.layers.quantization.rht import RHT_DEFAULT_SEED, block_rht, block_rht_inverse
from ayaka.utils.dtypes import DType
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ayaka.ops.linear import LinearOps, W4Packing
    from ayaka.weights.quant import QuantFormat

__all__ = [
    "LLOYD_MAX_3BIT_LUT",
    "LUT3_BLOCK_ELEMS",
    "LUT3_WORDS_PER_BLOCK",
    "UNIFORM_SYM_3BIT_LUT",
    "Lut3Method",
    "dequantize_lut3_weights",
    "pack_lut3_weights",
    "quantize_lut3_weights",
    "unpack_lut3_weights",
]

#: Weights packed per 3-word 96-bit block (32 * 3 bits = 96 bits = 3 int32 words).
LUT3_BLOCK_ELEMS: Final[int] = 32
LUT3_WORDS_PER_BLOCK: Final[int] = 3

#: Gaussian-optimal N(0, 1) Lloyd-Max 3-bit centroids (8 levels).
LLOYD_MAX_3BIT_LUT: Final[tuple[float, ...]] = (
    -2.1519928,
    -1.3439093,
    -0.7560052,
    -0.2450942,
    0.2450942,
    0.7560052,
    1.3439093,
    2.1519928,
)

#: Uniform symmetric 3-bit centroids (8 levels).
UNIFORM_SYM_3BIT_LUT: Final[tuple[float, ...]] = (
    -3.5,
    -2.5,
    -1.5,
    -0.5,
    0.5,
    1.5,
    2.5,
    3.5,
)


def pack_lut3_weights(indices: torch.Tensor) -> torch.Tensor:
    """Pack ``[N, K]`` integer indices in ``[0..7]`` into ``[N, (K // 32) * 3]`` int32 words."""
    if indices.ndim != 2 or indices.shape[1] % LUT3_BLOCK_ELEMS != 0:
        raise ValueError(
            f"indices must be 2D [N, K] with K divisible by {LUT3_BLOCK_ELEMS}, "
            f"got {list(indices.shape)}"
        )
    if indices.dtype not in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        raise ValueError("indices must be integers")
    if ((indices < 0) | (indices > 7)).any().item():
        raise ValueError("indices must be in the range 0 to 7")
    out_features, in_features = indices.shape
    num_blocks = in_features // LUT3_BLOCK_ELEMS
    codes = indices.to(torch.int64).reshape(out_features, num_blocks, LUT3_BLOCK_ELEMS) & 0x7

    first_word = torch.zeros((out_features, num_blocks), dtype=torch.int64, device=indices.device)
    second_word = torch.zeros_like(first_word)
    third_word = torch.zeros_like(first_word)

    for i in range(LUT3_BLOCK_ELEMS):
        bit_position = 3 * i
        word_index = bit_position >> 5
        shift = bit_position & 31
        code = codes[:, :, i]
        if word_index == 0:
            first_word |= (code << shift) & 0xFFFFFFFF
            if shift > 29:
                second_word |= code >> (32 - shift)
        elif word_index == 1:
            second_word |= (code << shift) & 0xFFFFFFFF
            if shift > 29:
                third_word |= code >> (32 - shift)
        else:
            third_word |= (code << shift) & 0xFFFFFFFF

    packed = torch.stack((first_word, second_word, third_word), dim=-1).reshape(
        out_features, num_blocks * LUT3_WORDS_PER_BLOCK
    )
    return packed.to(torch.int32)


def unpack_lut3_weights(qweight: torch.Tensor) -> torch.Tensor:
    """Unpack ``[N, (K // 32) * 3]`` int32 words into ``[N, K]`` int64 indices in ``[0..7]``."""
    if qweight.ndim != 2 or qweight.shape[1] % LUT3_WORDS_PER_BLOCK != 0:
        raise ValueError(f"qweight must be 2D [N, 3*blocks], got {list(qweight.shape)}")
    if qweight.dtype != torch.int32:
        raise ValueError("packed weights must be int32")
    out_features = qweight.shape[0]
    num_blocks = qweight.shape[1] // LUT3_WORDS_PER_BLOCK
    words = qweight.to(torch.int64).reshape(out_features, num_blocks, LUT3_WORDS_PER_BLOCK)
    words = words & 0xFFFFFFFF
    first_word, second_word, third_word = words[:, :, 0], words[:, :, 1], words[:, :, 2]

    out = torch.empty(
        (out_features, num_blocks, LUT3_BLOCK_ELEMS), dtype=torch.int64, device=qweight.device
    )
    for i in range(LUT3_BLOCK_ELEMS):
        bit_position = 3 * i
        word_index = bit_position >> 5
        shift = bit_position & 31
        if word_index == 0:
            code = (first_word >> shift) & 0x7
            if shift > 29:
                code |= (second_word << (32 - shift)) & 0x7
        elif word_index == 1:
            code = (second_word >> shift) & 0x7
            if shift > 29:
                code |= (third_word << (32 - shift)) & 0x7
        else:
            code = (third_word >> shift) & 0x7
        out[:, :, i] = code
    return out.reshape(out_features, num_blocks * LUT3_BLOCK_ELEMS)


def quantize_lut3_weights(
    weight: torch.Tensor,
    *,
    group_size: int = 128,
    lut: Sequence[float] = LLOYD_MAX_3BIT_LUT,
    rht_block_size: int | None = None,
    rht_seed: int = RHT_DEFAULT_SEED,
    refine_iters: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a ``[N, K]`` floating weight matrix into ``(qweight, scales, lut_tensor)``.

    When ``rht_block_size`` is set (e.g. ``128``), first applies the orthonormal Block-RHT
    ``W @ Q_b`` to spread heavy-tailed outliers into a Gaussian ``N(0, sigma^2)`` distribution
    matching ``LLOYD_MAX_3BIT_LUT`` and defaults ``refine_iters`` to ``2`` steps of alternating
    centroid assignment and closed-form least-squares scale optimization
    ``sigma* = sum(w * c_q) / sum(c_q^2)``. When ``rht_block_size`` is ``None`` and
    ``refine_iters`` is omitted, preserves exact RMS group scales (``refine_iters=0``).
    """
    iters = (2 if rht_block_size is not None else 0) if refine_iters is None else refine_iters
    require_int(group_size, "group_size", minimum=1)
    require_int(iters, "refine_iters", minimum=0)
    if not weight.is_floating_point() or not torch.isfinite(weight).all().item():
        raise ValueError("expected finite floating point weights")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D [N, K], got {list(weight.shape)}")
    out_features, in_features = weight.shape
    if not in_features or in_features % group_size != 0 or group_size % LUT3_BLOCK_ELEMS != 0:
        raise ValueError(
            f"in_features ({in_features}) must be divisible by group_size ({group_size}) "
            f"and group_size must be a multiple of {LUT3_BLOCK_ELEMS}"
        )
    if rht_block_size is not None and group_size % rht_block_size != 0:
        raise ValueError(f"rht_block_size ({rht_block_size}) must divide group_size ({group_size})")
    codebook = torch.tensor(list(lut), dtype=torch.float32, device=weight.device)
    if codebook.shape != (8,) or not torch.isfinite(codebook).all().item():
        raise ValueError(f"lut must have exactly 8 entries, got {list(codebook.shape)}")

    num_groups = in_features // group_size
    dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    work = weight.to(dtype)
    if rht_block_size is not None:
        work = block_rht(work, block_size=rht_block_size, seed=rht_seed)
    codebook_w = codebook.to(dtype)
    grouped = work.reshape(out_features, num_groups, group_size)
    peak = grouped.abs().amax(dim=-1, keepdim=True)
    scaled = grouped / torch.where(peak == 0, torch.ones_like(peak), peak)
    rms = scaled.square().mean(dim=-1, keepdim=True).sqrt()
    scale_f = peak * rms

    def _assign_indices(cur_scale: torch.Tensor) -> torch.Tensor:
        denom = torch.where(cur_scale == 0, torch.ones_like(cur_scale), cur_scale)
        normed = (grouped / denom).flatten()
        out_idx = torch.empty_like(normed, dtype=torch.int64)
        for start in range(0, normed.numel(), 65536):
            part = normed[start : start + 65536]
            out_idx[start : start + 65536] = (part[:, None] - codebook_w).abs().argmin(dim=-1)
        return out_idx.reshape(out_features, num_groups, group_size)

    indices = _assign_indices(scale_f)
    for _ in range(iters):
        c_vals = codebook_w[indices]
        denom_c = c_vals.square().sum(dim=-1, keepdim=True)
        ls_scale = torch.where(
            denom_c > 0, (grouped * c_vals).sum(dim=-1, keepdim=True) / denom_c, scale_f
        ).clamp_min(0.0)
        scale_f = torch.where(peak == 0, torch.zeros_like(scale_f), ls_scale)
        indices = _assign_indices(scale_f)

    scales = scale_f.squeeze(-1).to(weight.dtype)
    if ((scales == 0) & (peak.squeeze(-1) != 0)).any().item() or not torch.isfinite(
        scales
    ).all().item():
        raise ValueError("group RMS is not representable in the weight dtype")
    qweight = pack_lut3_weights(indices.reshape(out_features, in_features))
    return qweight, scales, codebook


def dequantize_lut3_weights(
    packed: torch.Tensor,
    scales: torch.Tensor,
    codebook: torch.Tensor,
    *,
    rht_block_size: int | None = None,
    rht_seed: int = RHT_DEFAULT_SEED,
) -> torch.Tensor:
    """Rebuild a dense matrix for reference projections using one scale per group."""
    indices = unpack_lut3_weights(packed)
    rows, width = indices.shape
    if codebook.shape != (8,) or not codebook.is_floating_point():
        raise ValueError("expected eight floating point codebook entries")
    if scales.ndim != 2 or scales.shape[0] != rows or not scales.is_floating_point():
        raise ValueError("invalid scale shape or dtype")
    groups = scales.shape[1]
    if not groups or not width or width % (groups * LUT3_BLOCK_ELEMS):
        raise ValueError("each group must contain whole packed blocks")
    if not torch.isfinite(codebook).all().item() or not torch.isfinite(scales).all().item():
        raise ValueError("expected finite codebook and scales")
    dtype = torch.float64 if scales.dtype == torch.float64 else torch.float32
    values = codebook.to(dtype)[indices].reshape(rows, groups, width // groups)
    dense_work = (values * scales.to(dtype).unsqueeze(-1)).reshape(rows, width)
    if rht_block_size is not None:
        dense_work = block_rht_inverse(dense_work, block_size=rht_block_size, seed=rht_seed)
    dense = dense_work.to(scales.dtype)
    if not torch.isfinite(dense).all().item():
        raise ValueError("dequantized weights exceed the output dtype")
    return dense


class Lut3Method:
    """3-bit LUT-3 (and Block-RHT LUT-3) group-quantized linear weights (3.0 bpw + scales)."""

    def __init__(self, recipe: QuantFormat) -> None:
        if recipe.weight_dtype is not DType.INT3 or recipe.group_size is None:
            raise ValueError(f"Lut3Method requires an int3 group recipe, got {recipe.name}")
        if recipe.group_size % LUT3_BLOCK_ELEMS != 0:
            raise ValueError(
                f"Lut3Method group_size must be a multiple of {LUT3_BLOCK_ELEMS}, "
                f"got {recipe.group_size}"
            )
        self._format = recipe
        self.group_size: int = recipe.group_size
        self.rht_block_size: int | None = recipe.rht_block_size
        self.rht_seed: int = recipe.rht_seed

    @property
    def format(self) -> QuantFormat:
        """The LUT-3 checkpoint recipe."""
        return self._format

    def create(
        self,
        in_features: int,
        out_features: int,
        *,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ) -> tuple[nn.Parameter, nn.Parameter]:
        if in_features % self.group_size != 0:
            raise ModelLoadError(
                f"lut3 linear in_features ({in_features}) is not divisible by "
                f"group_size ({self.group_size})"
            )
        words_per_row = (in_features // LUT3_BLOCK_ELEMS) * LUT3_WORDS_PER_BLOCK
        num_groups = in_features // self.group_size
        qweight = nn.Parameter(
            torch.empty((out_features, words_per_row), dtype=torch.int32, device=device),
            requires_grad=False,
        )
        scales = nn.Parameter(
            torch.empty((out_features, num_groups), dtype=dtype, device=device),
            requires_grad=False,
        )
        return qweight, scales

    def create_extra(
        self,
        in_features: int,
        out_features: int,
        *,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ) -> Mapping[str, nn.Parameter]:
        del in_features, out_features, dtype
        # Store the 8-entry float32 codebook in weight_zero_point (no extra Linear attrs).
        lut = nn.Parameter(
            torch.tensor(LLOYD_MAX_3BIT_LUT, dtype=torch.float32, device=device),
            requires_grad=False,
        )
        return {"weight_zero_point": lut}

    def stored_shape(self, parameter: str, rows: int, in_features: int) -> tuple[int, ...]:
        if parameter == "weight":
            return (rows, (in_features // LUT3_BLOCK_ELEMS) * LUT3_WORDS_PER_BLOCK)
        if parameter == "weight_scale":
            return (rows, in_features // self.group_size)
        if parameter == "weight_zero_point":
            return (8,)
        return (rows,)

    def part_dim(self, parameter: str) -> int:
        del parameter
        return 0

    def part_rows(self, parameter: str, rows: Sequence[int]) -> tuple[int, ...]:
        if parameter == "weight_zero_point":
            raise ModelLoadError("lut3 codebook is shared across fused parts, not row-sliced")
        return tuple(rows)

    def stored_dtype(self, parameter: str, compute: DType) -> DType:
        if parameter == "weight":
            return DType.INT32
        if parameter == "weight_zero_point":
            return DType.FP32
        return compute

    def fill(self, parameter: str, target: torch.Tensor, tensor: torch.Tensor) -> None:
        del parameter
        target.copy_(tensor.to(dtype=target.dtype))

    def apply(
        self,
        ops: LinearOps,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor | None,
        bias: torch.Tensor | None,
        out: torch.Tensor,
        *,
        zero_point: torch.Tensor | None = None,
        input_scale: torch.Tensor | None = None,
        packing: W4Packing | None = None,
    ) -> None:
        del input_scale, packing
        if scale is None:
            raise ModelLoadError("lut3 linear layer is missing weight_scale")
        lut = zero_point
        if lut is None:
            lut = torch.tensor(LLOYD_MAX_3BIT_LUT, dtype=torch.float32, device=x.device)
        x_in = (
            block_rht(x, block_size=self.rht_block_size, seed=self.rht_seed)
            if self.rht_block_size is not None
            else x
        )
        ops.lut3_linear(
            x_in,
            weight,
            scale,
            lut,
            bias,
            out,
            group_size=self.group_size,
        )
