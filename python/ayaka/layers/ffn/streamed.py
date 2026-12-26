"""A gated MLP whose weights are copied to the device for each step that uses it."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from torch import nn
from torch.func import functional_call

if TYPE_CHECKING:
    import torch

    from ayaka.layers.ffn.dense import GatedMLP
    from ayaka.memory.staging import BlockStager

__all__ = ["StreamedGatedMLP"]


class StreamedGatedMLP(nn.Module):
    """Runs ``mlp`` itself on weights that a :class:`~ayaka.memory.staging.BlockStager` lends it.

    The product, the activation and their order are those of the layer it wraps, so the result
    equals the resident layer's bit for bit. The parameters of ``mlp`` stay on the meta device:
    the weight store owns the values.

    Args:
        mlp: The layer to run.
        stager: Copies its weights to the device.
        position: Which of the stager's units they are.
    """

    def __init__(self, mlp: GatedMLP, stager: BlockStager, position: int) -> None:
        super().__init__()
        self.mlp = mlp
        self._stager = stager
        self._position = position

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``[..., hidden_size]`` to ``[..., hidden_size]``."""
        gate_up, down = self._stager.fetch(self._position)
        weights = {"gate_up_proj.weight": gate_up, "down_proj.weight": down}
        out = cast("torch.Tensor", functional_call(self.mlp, weights, (x,)))
        self._stager.release(self._position)
        return out
