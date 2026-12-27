"""Unified multi-precision weight format & expert slab layout contract (L2).

Matches ``AyakaWeightFormat`` and ``AyakaExpertLayoutV2`` in ``csrc/include/ayaka_kernels.h``
byte-for-byte so ``WeightStore``, ``PagedExpertPool``, GPU indexed MoE kernels, and CPU
``HostExperts`` share a single self-describing format contract without ``bool fp8`` branching.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol

from ayaka.memory.placement import SLICE_ALIGNMENT
from ayaka.utils.dtypes import DType

if TYPE_CHECKING:
    import torch


class _QuantRecipe(Protocol):
    """Structural contract matching ``QuantFormat`` without importing L3 ``ayaka.weights``."""

    @property
    def name(self) -> str: ...
    @property
    def producer(self) -> str: ...
    @property
    def weight_dtype(self) -> DType: ...
    @property
    def scale_layout(self) -> str: ...
    @property
    def block(self) -> tuple[int, int] | None: ...
    @property
    def is_w4a16(self) -> bool: ...
    @property
    def group_size(self) -> int | None: ...
    @property
    def symmetric(self) -> bool: ...
    @property
    def zero_point_name(self) -> str | None: ...
    @property
    def zp_offset(self) -> int: ...


__all__ = [
    "ExpertSlabLayout",
    "ExpertWeightFormat",
    "compute_expert_slab_layout",
    "expert_weight_format_from_dtype",
    "expert_weight_format_from_quant",
]

_DTYPE_CODE_MAP: Final[dict[DType, int]] = {
    DType.BF16: 0,
    DType.FP16: 1,
    DType.FP32: 2,
}


class ExpertWeightFormat(enum.IntEnum):
    """Unified weight format enum matching ``AyakaWeightFormat`` in ``ayaka_kernels.h``."""

    FP32 = 0
    BF16 = 1
    FP16 = 2
    FP8_BLOCK128 = 3
    FP8_CHANNEL = 4
    INT4_G128_SYM = 5
    INT4_G128_ASYM = 6
    MXFP4_BLK32 = 7
    NVFP4_BLK16 = 8

    @property
    def is_float(self) -> bool:
        """Whether weights are unquantized floating-point values (FP32/BF16/FP16)."""
        return self in (
            ExpertWeightFormat.FP32,
            ExpertWeightFormat.BF16,
            ExpertWeightFormat.FP16,
        )

    @property
    def has_scales(self) -> bool:
        """Whether each expert slab carries per-block/channel/group scale tensors."""
        return not self.is_float

    @property
    def has_zeros(self) -> bool:
        """Whether each expert slab carries asymmetric zero-point tensors."""
        return self is ExpertWeightFormat.INT4_G128_ASYM

    @property
    def default_group_size(self) -> int:
        """Default scale granularity (0 for unquantized or per-channel)."""
        if self is ExpertWeightFormat.FP8_BLOCK128:
            return 128
        if self in (ExpertWeightFormat.INT4_G128_SYM, ExpertWeightFormat.INT4_G128_ASYM):
            return 128
        if self is ExpertWeightFormat.MXFP4_BLK32:
            return 32
        if self is ExpertWeightFormat.NVFP4_BLK16:
            return 16
        return 0


@dataclass(frozen=True, slots=True)
class ExpertSlabLayout:
    """Byte offsets and metadata for one contiguous expert slab (matches ``AyakaExpertLayoutV2``).

    Slice order inside a single expert slab (every slice aligned to ``SLICE_ALIGNMENT = 16``):
    0. ``gate_up`` weight (offset ``gate_up_at == 0``)
    1. ``down`` weight (offset ``down_at``)
    2. ``gate_up_scale`` (offset ``gate_up_scale_at``, or ``-1`` if unused)
    3. ``down_scale`` (offset ``down_scale_at``, or ``-1`` if unused)
    4. ``gate_up_zp`` (offset ``gate_up_zp_at``, or ``-1`` if unused)
    5. ``down_zp`` (offset ``down_zp_at``, or ``-1`` if unused)
    """

    format: ExpertWeightFormat
    compute_dtype: DType
    hidden: int
    inner: int
    group_size: int
    zp_offset: int
    slab_bytes: int
    gate_up_at: int
    down_at: int
    gate_up_scale_at: int = -1
    down_scale_at: int = -1
    gate_up_zp_at: int = -1
    down_zp_at: int = -1
    gate_up_global_scale: float = 1.0
    down_global_scale: float = 1.0

    @property
    def compute_dtype_code(self) -> int:
        """``AyakaDType`` integer code: 0=BF16, 1=FP16, 2=FP32."""
        code = _DTYPE_CODE_MAP.get(self.compute_dtype)
        if code is None:
            raise ValueError(f"unsupported expert compute dtype {self.compute_dtype.label!r}")
        return code

    def legacy_offsets(self) -> tuple[int, int, int, int]:
        """Legacy 4-tuple ``(gate_up_at, down_at, gate_up_scale_at, down_scale_at)``."""
        return (
            self.gate_up_at,
            self.down_at,
            max(self.gate_up_scale_at, 0),
            max(self.down_scale_at, 0),
        )


def _align16(nbytes: int) -> int:
    return (nbytes + SLICE_ALIGNMENT - 1) & ~(SLICE_ALIGNMENT - 1)


def _compute_elem_bytes(dtype: DType) -> int:
    if dtype is DType.FP32:
        return 4
    if dtype in (DType.BF16, DType.FP16):
        return 2
    raise ValueError(f"unsupported compute dtype for expert slab: {dtype.label!r}")


def expert_weight_format_from_dtype(dtype: DType | torch.dtype) -> ExpertWeightFormat:
    """Map an unquantized float dtype to its :class:`ExpertWeightFormat`."""
    if isinstance(dtype, DType):
        dt = dtype
    else:
        name = str(dtype).removeprefix("torch.")
        dt = DType.by_torch_name(name)
    if dt is DType.FP32:
        return ExpertWeightFormat.FP32
    if dt is DType.BF16:
        return ExpertWeightFormat.BF16
    if dt is DType.FP16:
        return ExpertWeightFormat.FP16
    raise ValueError(f"unsupported unquantized expert dtype {dt.label!r}")


def expert_weight_format_from_quant(
    quant: _QuantRecipe | None,
    compute_dtype: DType | torch.dtype,
) -> tuple[ExpertWeightFormat, int, int]:
    """Return ``(format, group_size, zp_offset)`` for ``quant`` (or ``None`` for dense floats)."""
    if quant is None:
        return expert_weight_format_from_dtype(compute_dtype), 0, 0
    if quant.weight_dtype is DType.FP8_E4M3:
        if quant.block == (128, 128):
            return ExpertWeightFormat.FP8_BLOCK128, 128, 0
        if quant.scale_layout in ("channel", "tensor"):
            return ExpertWeightFormat.FP8_CHANNEL, 0, 0
        raise ValueError(f"unsupported FP8 expert recipe {quant.name!r}")
    if quant.is_w4a16:
        group = quant.group_size or 128
        fmt = (
            ExpertWeightFormat.INT4_G128_SYM
            if quant.symmetric or quant.zero_point_name is None
            else ExpertWeightFormat.INT4_G128_ASYM
        )
        return fmt, group, quant.zp_offset
    if quant.producer == "mxfp4":
        return ExpertWeightFormat.MXFP4_BLK32, 32, 0
    if quant.producer == "nvfp4":
        return ExpertWeightFormat.NVFP4_BLK16, 16, 0
    raise ValueError(f"unsupported expert quantization format {quant.name!r}")


def compute_expert_slab_layout(
    hidden_size: int,
    intermediate_size: int,
    weight_format: ExpertWeightFormat,
    compute_dtype: DType,
    *,
    group_size: int | None = None,
    zp_offset: int = 0,
    gate_up_global_scale: float = 1.0,
    down_global_scale: float = 1.0,
) -> ExpertSlabLayout:
    """Compute exact 16-byte-aligned slice offsets matching ``WeightUnit.offsets``."""
    if hidden_size <= 0 or intermediate_size <= 0:
        raise ValueError("hidden_size and intermediate_size must be positive")
    comp_bytes = _compute_elem_bytes(compute_dtype)
    resolved_group = weight_format.default_group_size if group_size is None else group_size

    off_gu = 0
    off_gus = -1
    off_dns = -1
    off_guz = -1
    off_dnz = -1

    if weight_format.is_float:
        w_bytes = 4 if weight_format is ExpertWeightFormat.FP32 else 2
        gu_bytes = 2 * intermediate_size * hidden_size * w_bytes
        dn_bytes = hidden_size * intermediate_size * w_bytes
        off_dn = _align16(gu_bytes)
        slab_bytes = _align16(off_dn + dn_bytes)
    elif weight_format is ExpertWeightFormat.FP8_BLOCK128:
        if hidden_size % 128 or intermediate_size % 128:
            raise ValueError("FP8_BLOCK128 expert slab requires 128-aligned hidden/intermediate")
        gu_bytes = 2 * intermediate_size * hidden_size
        dn_bytes = hidden_size * intermediate_size
        gus_bytes = ((2 * intermediate_size) // 128) * (hidden_size // 128) * 4
        dns_bytes = (hidden_size // 128) * (intermediate_size // 128) * 4
        off_dn = _align16(gu_bytes)
        off_gus = _align16(off_dn + dn_bytes)
        off_dns = _align16(off_gus + gus_bytes)
        slab_bytes = _align16(off_dns + dns_bytes)
    elif weight_format is ExpertWeightFormat.FP8_CHANNEL:
        if hidden_size % 16 or intermediate_size % 16:
            raise ValueError("FP8_CHANNEL expert slab requires 16-aligned hidden/intermediate")
        gu_bytes = 2 * intermediate_size * hidden_size
        dn_bytes = hidden_size * intermediate_size
        gus_bytes = 2 * intermediate_size * 4
        dns_bytes = hidden_size * 4
        off_dn = _align16(gu_bytes)
        off_gus = _align16(off_dn + dn_bytes)
        off_dns = _align16(off_gus + gus_bytes)
        slab_bytes = _align16(off_dns + dns_bytes)
    elif weight_format in (ExpertWeightFormat.INT4_G128_SYM, ExpertWeightFormat.INT4_G128_ASYM):
        if (
            resolved_group <= 0
            or resolved_group % 32 != 0
            or hidden_size % resolved_group != 0
            or intermediate_size % resolved_group != 0
        ):
            raise ValueError(
                f"INT4 expert slab requires hidden ({hidden_size}) and intermediate "
                f"({intermediate_size}) divisible by 32-aligned group_size ({resolved_group})"
            )
        gu_bytes = 2 * intermediate_size * (hidden_size // 2)
        dn_bytes = hidden_size * (intermediate_size // 2)
        gus_bytes = 2 * intermediate_size * (hidden_size // resolved_group) * comp_bytes
        dns_bytes = hidden_size * (intermediate_size // resolved_group) * comp_bytes
        off_dn = _align16(gu_bytes)
        off_gus = _align16(off_dn + dn_bytes)
        off_dns = _align16(off_gus + gus_bytes)
        if weight_format is ExpertWeightFormat.INT4_G128_ASYM:
            guz_bytes = 2 * intermediate_size * (hidden_size // resolved_group)
            dnz_bytes = hidden_size * (intermediate_size // resolved_group)
            off_guz = _align16(off_dns + dns_bytes)
            off_dnz = _align16(off_guz + guz_bytes)
            slab_bytes = _align16(off_dnz + dnz_bytes)
        else:
            slab_bytes = _align16(off_dns + dns_bytes)
    elif weight_format is ExpertWeightFormat.MXFP4_BLK32:
        if hidden_size % 32 or intermediate_size % 32:
            raise ValueError("MXFP4_BLK32 expert slab requires 32-aligned hidden/intermediate")
        gu_bytes = 2 * intermediate_size * (hidden_size // 2)
        dn_bytes = hidden_size * (intermediate_size // 2)
        gus_bytes = 2 * intermediate_size * (hidden_size // 32)
        dns_bytes = hidden_size * (intermediate_size // 32)
        off_dn = _align16(gu_bytes)
        off_gus = _align16(off_dn + dn_bytes)
        off_dns = _align16(off_gus + gus_bytes)
        slab_bytes = _align16(off_dns + dns_bytes)
    elif weight_format is ExpertWeightFormat.NVFP4_BLK16:
        if hidden_size % 32 or intermediate_size % 32:
            raise ValueError("NVFP4_BLK16 expert slab requires 32-aligned hidden/intermediate")
        gu_bytes = 2 * intermediate_size * (hidden_size // 2)
        dn_bytes = hidden_size * (intermediate_size // 2)
        gus_bytes = 2 * intermediate_size * (hidden_size // 16)
        dns_bytes = hidden_size * (intermediate_size // 16)
        off_dn = _align16(gu_bytes)
        off_gus = _align16(off_dn + dn_bytes)
        off_dns = _align16(off_gus + gus_bytes)
        slab_bytes = _align16(off_dns + dns_bytes)
    else:
        raise ValueError(f"unsupported expert weight format {weight_format!r}")

    return ExpertSlabLayout(
        format=weight_format,
        compute_dtype=compute_dtype,
        hidden=hidden_size,
        inner=intermediate_size,
        group_size=resolved_group,
        zp_offset=zp_offset,
        slab_bytes=slab_bytes,
        gate_up_at=off_gu,
        down_at=off_dn,
        gate_up_scale_at=off_gus,
        down_scale_at=off_dns,
        gate_up_zp_at=off_guz,
        down_zp_at=off_dnz,
        gate_up_global_scale=float(gate_up_global_scale),
        down_global_scale=float(down_global_scale),
    )
