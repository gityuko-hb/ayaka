"""A gated MLP whose weights are copied to the device for each step that uses it."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from torch import nn
from torch.func import functional_call

from ayaka.utils.validation import require_int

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

    A step of few rows can instead run the same layer on the CPU, where the weights already are:
    only the rows then cross to the host and back. The CPU's kernels round differently, so this is
    off unless ``host_rows`` asks for it.

    Args:
        mlp: The layer to run.
        stager: Copies its weights to the device.
        position: Which of the stager's units they are.
        host_weights: The matrices in host RAM, when the RAM owns them.
        host_rows: Most rows of a step that runs on the CPU.
    """

    def __init__(
        self,
        mlp: GatedMLP,
        stager: BlockStager,
        position: int,
        *,
        host_weights: tuple[torch.Tensor, ...] | None = None,
        host_rows: int = 0,
    ) -> None:
        super().__init__()
        self.mlp = mlp
        self.host_rows = require_int(host_rows, "host_rows", minimum=0)
        self._stager = stager
        self._position = position
        self.host_weights = host_weights
        self.host_steps = 0

    def _run(self, x: torch.Tensor, weights: tuple[torch.Tensor, ...]) -> torch.Tensor:
        if len(weights) == 4:
            gate_up, gate_up_scale, down, down_scale = weights
            named = {
                "gate_up_proj.weight": gate_up,
                "gate_up_proj.weight_scale": gate_up_scale,
                "down_proj.weight": down,
                "down_proj.weight_scale": down_scale,
            }
        else:
            gate_up, down = weights
            named = {"gate_up_proj.weight": gate_up, "down_proj.weight": down}
        return cast("torch.Tensor", functional_call(self.mlp, named, (x,)))

    def run_on_host(self, x: torch.Tensor) -> torch.Tensor:
        """The layer on the CPU; ``x`` and the result are on the device."""
        if self.host_weights is None:
            raise RuntimeError("the host RAM does not own the weights of this layer")
        self.host_steps += 1
        return self._run(x.cpu(), self.host_weights).to(x.device, non_blocking=True)

    def run_on_device(self, x: torch.Tensor) -> torch.Tensor:
        """The layer on the device, with its weights copied there unless they still are."""
        out = self._run(x, self._stager.fetch(self._position))
        self._stager.release(self._position)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``[..., hidden_size]`` to ``[..., hidden_size]``."""
        rows = x.numel() // x.shape[-1]
        if rows <= self.host_rows and self.host_weights is not None:
            return self.run_on_host(x)
        return self.run_on_device(x)
