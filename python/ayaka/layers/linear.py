"""The affine projection layer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from ayaka.layers.quantization.method import UNQUANTIZED

if TYPE_CHECKING:
    from ayaka.layers.quantization.method import QuantMethod
    from ayaka.ops.backend import OpsBackend
    from ayaka.ops.linear import W4Packing

__all__ = ["Linear"]


class Linear(nn.Module):
    """``y = x @ weight.T + bias`` over the last dimension, computed by the backend's linear op.

    The parameters are named and shaped like those of :class:`torch.nn.Linear`
    (``weight`` is ``[out_features, in_features]``). They are allocated
    uninitialised and hold no gradient: a loader writes the real values.

    The layer's :class:`~ayaka.layers.quantization.method.QuantMethod` decides the
    dtype of ``weight``, whether there is a ``weight_scale``, and which op multiplies:
    the layer itself has no branch on the format. The bias is always in the compute dtype.

    Args:
        in_features: Width of the input.
        out_features: Width of the output.
        bias: Whether the layer has a bias.
        ops: The backend whose ``linear`` op does the work.
        dtype: Compute dtype of the parameters; the input must have it too.
        device: Where the parameters live.
        quant: How the weight is stored and multiplied; ``None`` keeps it in ``dtype``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        ops: OpsBackend,
        dtype: torch.dtype,
        device: torch.device | str | None = None,
        quant: QuantMethod | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.method: QuantMethod = quant or UNQUANTIZED
        weight, scale = self.method.create(in_features, out_features, dtype=dtype, device=device)
        self.weight = weight
        self.weight_scale: nn.Parameter | None
        self.register_parameter("weight_scale", scale)
        extra = self.method.create_extra(in_features, out_features, dtype=dtype, device=device)
        self.weight_zero_point: nn.Parameter | None
        self.register_parameter("weight_zero_point", extra.get("weight_zero_point"))
        self.input_scale: nn.Parameter | None
        self.register_parameter("input_scale", extra.get("input_scale"))
        self.bias: nn.Parameter | None = (
            nn.Parameter(torch.empty(out_features, dtype=dtype, device=device), requires_grad=False)
            if bias
            else None
        )
        self._ops = ops.linear
        self._runtime_packing: W4Packing | None = None

    def finalize_weights(self) -> None:
        """Repack quantized weights into the fast GPU layout at startup, outside CUDA graphs."""
        from ayaka.layers.quantization.w4a16 import W4A16Method, repack_w4a16_tensors

        if not isinstance(self.method, W4A16Method) or self.weight_scale is None:
            return
        if not self.weight.is_cuda or self._runtime_packing == "marlin":
            return
        new_w, new_s, new_z = repack_w4a16_tensors(
            self.weight.data,
            self.weight_scale.data,
            None if self.weight_zero_point is None else self.weight_zero_point.data,
            packing=self.method.packing,
        )
        self.weight = nn.Parameter(new_w, requires_grad=False)
        self.weight_scale = nn.Parameter(new_s, requires_grad=False)
        if new_z is not None:
            self.weight_zero_point = nn.Parameter(new_z, requires_grad=False)
        self._runtime_packing = "marlin"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``x`` of shape ``[..., in_features]`` to ``[..., out_features]``."""
        out = x.new_empty((*x.shape[:-1], self.out_features))
        self.method.apply(
            self._ops,
            x,
            self.weight,
            self.weight_scale,
            self.bias,
            out,
            zero_point=self.weight_zero_point,
            input_scale=self.input_scale,
            packing=self._runtime_packing,
        )
        return out
