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
from ayaka.utils.dtypes import DType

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
    out_features, in_features = indices.shape
    num_blocks = in_features // LUT3_BLOCK_ELEMS
    q = indices.to(torch.int64).reshape(out_features, num_blocks, LUT3_BLOCK_ELEMS) & 0x7

    w0 = torch.zeros((out_features, num_blocks), dtype=torch.int64, device=indices.device)
    w1 = torch.zeros_like(w0)
    w2 = torch.zeros_like(w0)

    for i in range(LUT3_BLOCK_ELEMS):
        bit_pos = 3 * i
        word_idx = bit_pos >> 5
        shift = bit_pos & 31
        val = q[:, :, i]
        if word_idx == 0:
            w0 |= (val << shift) & 0xFFFFFFFF
            if shift > 29:
                w1 |= val >> (32 - shift)
        elif word_idx == 1:
            w1 |= (val << shift) & 0xFFFFFFFF
            if shift > 29:
                w2 |= val >> (32 - shift)
        else:
            w2 |= (val << shift) & 0xFFFFFFFF

    packed = torch.stack((w0, w1, w2), dim=-1).reshape(
        out_features, num_blocks * LUT3_WORDS_PER_BLOCK
    )
    return packed.to(torch.int32)


def unpack_lut3_weights(qweight: torch.Tensor) -> torch.Tensor:
    """Unpack ``[N, (K // 32) * 3]`` int32 words into ``[N, K]`` int64 indices in ``[0..7]``."""
    if qweight.ndim != 2 or qweight.shape[1] % LUT3_WORDS_PER_BLOCK != 0:
        raise ValueError(
            f"qweight must be 2D [N, 3*blocks], got {list(qweight.shape)}"
        )
    out_features = qweight.shape[0]
    num_blocks = qweight.shape[1] // LUT3_WORDS_PER_BLOCK
    words = qweight.to(torch.int64).reshape(out_features, num_blocks, LUT3_WORDS_PER_BLOCK)
    words = words & 0xFFFFFFFF
    w0, w1, w2 = words[:, :, 0], words[:, :, 1], words[:, :, 2]

    out = torch.empty(
        (out_features, num_blocks, LUT3_BLOCK_ELEMS), dtype=torch.int64, device=qweight.device
    )
    for i in range(LUT3_BLOCK_ELEMS):
        bit_pos = 3 * i
        word_idx = bit_pos >> 5
        shift = bit_pos & 31
        if word_idx == 0:
            val = (w0 >> shift) & 0x7
            if shift > 29:
                val |= (w1 << (32 - shift)) & 0x7
        elif word_idx == 1:
            val = (w1 >> shift) & 0x7
            if shift > 29:
                val |= (w2 << (32 - shift)) & 0x7
        else:
            val = (w2 >> shift) & 0x7
        out[:, :, i] = val
    return out.reshape(out_features, num_blocks * LUT3_BLOCK_ELEMS)


def quantize_lut3_weights(
    weight: torch.Tensor,
    *,
    group_size: int = 128,
    lut: Sequence[float] = LLOYD_MAX_3BIT_LUT,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a ``[N, K]`` floating weight matrix into ``(qweight, scales, lut_tensor)``.

    Normalizes each ``group_size`` group by its RMS standard deviation (matching the
    Gaussian Lloyd-Max codebook) and assigns each weight to its nearest codebook entry.
    """
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D [N, K], got {list(weight.shape)}")
    out_features, in_features = weight.shape
    if in_features % group_size != 0 or group_size % LUT3_BLOCK_ELEMS != 0:
        raise ValueError(
            f"in_features ({in_features}) must be divisible by group_size ({group_size}) "
            f"and group_size must be a multiple of {LUT3_BLOCK_ELEMS}"
        )
    lut_t = torch.tensor(list(lut), dtype=torch.float32, device=weight.device)
    if lut_t.shape != (8,):
        raise ValueError(f"lut must have exactly 8 entries, got {list(lut_t.shape)}")

    num_groups = in_features // group_size
    w_f = weight.float().reshape(out_features, num_groups, group_size)
    # Use population RMS scale so N(0, 1) Lloyd-Max centroids match weight dispersion.
    rms = torch.sqrt((w_f * w_f).mean(dim=-1, keepdim=True).clamp(min=1e-12))
    normalized = w_f / rms
    # Nearest centroid search over 8 LUT levels
    dists = (normalized.unsqueeze(-1) - lut_t.view(1, 1, 1, 8)).abs()
    indices = dists.argmin(dim=-1).reshape(out_features, in_features)
    qweight = pack_lut3_weights(indices)
    scales = rms.squeeze(-1).to(weight.dtype)
    return qweight, scales, lut_t


class Lut3Method:
    """3-bit LUT-3 group-quantized linear weights (3.0 bpw payload + per-group scales)."""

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
        ops.lut3_linear(
            x,
            weight,
            scale,
            lut,
            bias,
            out,
            group_size=self.group_size,
        )
