"""4-bit group-quantized integer weights with 16-bit activations (AWQ, GPTQ, compressed-tensors).

Weights stay packed 8-per-int32 on the device. At startup (outside CUDA graph capture),
:func:`repack_w4a16_tensors` converts AWQ or ``packed_k`` weights into the canonical
coalesced-N ``"marlin"`` layout ``[K // 8, N]`` (with ``scales [K // G, N]`` and sequential
``qzeros [K // G, N // 8]``) in-place with zero net device-memory change, so ``ayaka plan``
matches the actual startup weight footprint to the exact byte.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, cast

import torch
from torch import nn

from ayaka.core.errors import ModelLoadError
from ayaka.utils.dtypes import DType

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ayaka.ops.linear import LinearOps, W4Packing
    from ayaka.weights.quant import QuantFormat

__all__ = ["W4A16Method", "repack_w4a16_tensors"]

_SCALE = "weight_scale"
_ZP = "weight_zero_point"
_AWQ_SHIFTS: Final[tuple[int, ...]] = (0, 16, 4, 20, 8, 24, 12, 28)
_SEQ_SHIFTS: Final[tuple[int, ...]] = (0, 4, 8, 12, 16, 20, 24, 28)


def _unpack_n_awq(packed: torch.Tensor) -> torch.Tensor:
    out = torch.empty(
        (packed.shape[0], packed.shape[1] * 8), dtype=torch.uint8, device=packed.device
    )
    for j, shift in enumerate(_AWQ_SHIFTS):
        out[:, j::8] = ((packed >> shift) & 0xF).to(torch.uint8)
    return out


def _pack_k_seq(u4_kn: torch.Tensor) -> torch.Tensor:
    rows, cols = int(u4_kn.shape[0]), int(u4_kn.shape[1])
    out = torch.zeros((rows // 8, cols), dtype=torch.int32, device=u4_kn.device)
    for j, shift in enumerate(_SEQ_SHIFTS):
        out |= (u4_kn[j::8].to(torch.int32) & 0xF) << shift
    return out.contiguous()


def _pack_n_seq(u4_gn: torch.Tensor) -> torch.Tensor:
    groups, cols = int(u4_gn.shape[0]), int(u4_gn.shape[1])
    out = torch.zeros((groups, cols // 8), dtype=torch.int32, device=u4_gn.device)
    for j, shift in enumerate(_SEQ_SHIFTS):
        out |= (u4_gn[:, j::8].to(torch.int32) & 0xF) << shift
    return out.contiguous()


def repack_w4a16_tensors(
    weight: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor | None,
    *,
    packing: W4Packing,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Convert AWQ, GPTQ or ``packed_k`` tensors into canonical coalesced-N ``"marlin"`` layout.

    Returns ``(qweight [K // 8, N] int32, scales [K // G, N], qzeros [K // G, N // 8] | None)``
    with the exact same total byte size as the input tensors.
    """
    if packing == "awq":
        # AWQ: weight [K, N // 8] -> [K // 8, N]; qzeros [G, N // 8] interleaved -> sequential.
        w_u4 = _unpack_n_awq(weight)
        new_w = _pack_k_seq(w_u4)
        new_s = scale.contiguous()
        new_z = None if zero_point is None else _pack_n_seq(_unpack_n_awq(zero_point))
        return new_w, new_s, new_z

    if packing in ("gptq", "marlin"):
        # GPTQ is already [K // 8, N] sequential along K with [G, N] scales and [G, N // 8] qzeros.
        return (
            weight.contiguous(),
            scale.contiguous(),
            None if zero_point is None else zero_point.contiguous(),
        )

    # packed_k: weight [N, K // 8] -> [K // 8, N], scales [N, G] -> [G, N]
    new_w = weight.t().contiguous()
    new_s = scale.t().contiguous()
    if zero_point is None:
        new_z = None
    elif zero_point.dtype == torch.int32 and zero_point.shape[-1] * 8 == scale.shape[-1]:
        shifts = torch.tensor(_SEQ_SHIFTS, dtype=torch.int32, device=zero_point.device)
        z_ng = ((zero_point.unsqueeze(-1) >> shifts) & 0xF).reshape(
            zero_point.shape[0], zero_point.shape[1] * 8
        )
        new_z = _pack_n_seq(z_ng.t().contiguous())
    else:
        new_z = _pack_n_seq(zero_point.t().contiguous())
    return new_w, new_s, new_z


class W4A16Method:
    """The :class:`~ayaka.layers.quantization.method.QuantMethod` of 4-bit integer weights."""

    def __init__(self, format: QuantFormat) -> None:  # noqa: A002  # the record's name
        if format.group_size is None or format.packing is None:
            raise ModelLoadError(
                f"W4A16 format {format.name!r} requires group_size and packing",
                context={"quantization": format.name},
            )
        self._format = format
        self._group_size = format.group_size
        self._packing: W4Packing = cast("W4Packing", format.packing)
        self._symmetric = format.symmetric
        self._zp_offset = format.zp_offset

    @property
    def format(self) -> QuantFormat | None:
        """The checkpoint recipe given at construction."""
        return self._format

    @property
    def packing(self) -> W4Packing:
        """Checkpoint storage packing (``"awq"``, ``"gptq"`` or ``"packed_k"``)."""
        return self._packing

    def create(
        self,
        in_features: int,
        out_features: int,
        *,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ) -> tuple[nn.Parameter, nn.Parameter | None]:
        """Packed ``int32`` weight and compute-dtype group ``weight_scale``."""
        self._check_dims(in_features, out_features)
        w_shape = self.stored_shape("weight", out_features, in_features)
        s_shape = self.stored_shape(_SCALE, out_features, in_features)
        weight = nn.Parameter(
            torch.empty(w_shape, dtype=torch.int32, device=device), requires_grad=False
        )
        scale = nn.Parameter(torch.empty(s_shape, dtype=dtype, device=device), requires_grad=False)
        return weight, scale

    def create_extra(
        self,
        in_features: int,
        out_features: int,
        *,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ) -> Mapping[str, nn.Parameter]:
        """Packed ``int32`` ``weight_zero_point`` for asymmetric W4A16 checkpoints."""
        del dtype
        if self._symmetric:
            return {}
        z_shape = self.stored_shape(_ZP, out_features, in_features)
        return {
            _ZP: nn.Parameter(
                torch.empty(z_shape, dtype=torch.int32, device=device), requires_grad=False
            )
        }

    def stored_shape(self, parameter: str, rows: int, in_features: int) -> tuple[int, ...]:
        """The shape the checkpoint stores for ``rows`` output features of ``parameter``."""
        if parameter == "bias":
            return (rows,)
        num_groups = in_features // self._group_size
        if self._packing == "awq":
            if parameter == "weight":
                return (in_features, rows // 8)
            if parameter == _SCALE:
                return (num_groups, rows)
            if parameter == _ZP:
                return (num_groups, rows // 8)
        elif self._packing == "gptq":
            if parameter == "weight":
                return (in_features // 8, rows)
            if parameter == _SCALE:
                return (num_groups, rows)
            if parameter == _ZP:
                return (num_groups, rows // 8)
        else:  # packed_k
            if parameter == "weight":
                return (rows, in_features // 8)
            if parameter == _SCALE:
                return (rows, num_groups)
            if parameter == _ZP:
                return (rows, num_groups // 8)
        raise ModelLoadError(f"unknown W4A16 parameter {parameter!r}")

    def part_dim(self, parameter: str) -> int:
        """Axis along which fused parts (q/k/v, gate/up) are concatenated."""
        if parameter == "bias":
            return 0
        return 1 if self._packing in ("awq", "gptq") else 0

    def part_rows(self, parameter: str, rows: Sequence[int]) -> tuple[int, ...]:
        """Slice widths along :meth:`part_dim` for fused parts of ``rows`` output features."""
        if (self._packing == "awq" and parameter in ("weight", _ZP)) or (
            self._packing == "gptq" and parameter == _ZP
        ):
            uneven = [count for count in rows if count % 8]
            if uneven:
                raise ModelLoadError(
                    f"cannot fuse W4A16 parts of {list(rows)} output rows: {uneven[0]} is not a "
                    "multiple of 8",
                    context={"rows": list(rows), "packing": self._packing},
                )
            return tuple(count // 8 for count in rows)
        return tuple(rows)

    def stored_dtype(self, parameter: str, compute: DType) -> DType:
        """``int32`` for packed weights and zero points; compute dtype for scales and biases."""
        if parameter in ("weight", _ZP):
            return DType.INT32
        return compute

    def fill(self, parameter: str, target: torch.Tensor, tensor: torch.Tensor) -> None:
        """Copy a stored checkpoint tensor into its target slice."""
        del parameter
        target.copy_(tensor)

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
        """``ops.w4a16_linear`` using either the repacked or stored layout."""
        del input_scale
        if scale is None:
            raise ModelLoadError("a W4A16 linear layer has no weight_scale")
        ops.w4a16_linear(
            x,
            weight,
            scale,
            zero_point,
            bias,
            out,
            group_size=self._group_size,
            packing=packing or self._packing,
            symmetric=self._symmetric,
            zp_offset=self._zp_offset,
        )

    def _check_dims(self, in_features: int, out_features: int) -> None:
        if in_features % self._group_size != 0:
            raise ModelLoadError(
                f"W4A16 in_features ({in_features}) must be a multiple of group_size "
                f"({self._group_size})",
                context={"in_features": in_features, "group_size": self._group_size},
            )
        if in_features % 8 != 0 or out_features % 8 != 0:
            raise ModelLoadError(
                f"W4A16 dimensions ({out_features}, {in_features}) must be multiples of 8",
                context={"out_features": out_features, "in_features": in_features},
            )
        num_groups = in_features // self._group_size
        if self._packing == "packed_k" and not self._symmetric and num_groups % 8 != 0:
            raise ModelLoadError(
                f"asymmetric packed_k num_groups ({num_groups}) must be a multiple of 8",
                context={"num_groups": num_groups, "group_size": self._group_size},
            )
