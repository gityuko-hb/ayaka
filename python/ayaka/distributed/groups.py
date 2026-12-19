"""Blocking collectives on caller-managed Torch process groups."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    import torch.distributed as dist

__all__ = ["TorchProcessGroup"]


class TorchProcessGroup:
    """All ranks must enter the same operations with matching shapes and dtypes."""

    def __init__(self, group: dist.ProcessGroup | None = None) -> None:
        import torch.distributed as distributed

        if not distributed.is_initialized():
            raise RuntimeError("initialize the Torch process group before use")
        self._group = group
        self.rank = distributed.get_rank(group)
        self.world_size = distributed.get_world_size(group)
        if self.rank < 0 or self.world_size < 1:
            raise ValueError("this rank must belong to the process group")

    def all_reduce_sum(self, tensor: torch.Tensor) -> torch.Tensor:
        """Return the rank sum without modifying the input storage."""
        import torch
        import torch.distributed as distributed

        result = tensor.clone(memory_format=torch.contiguous_format)
        distributed.all_reduce(result, group=self._group)
        return result

    def all_gather(self, tensor: torch.Tensor, *, dim: int = -1) -> torch.Tensor:
        """Concatenate equally shaped tensors in process-group rank order."""
        import torch
        import torch.distributed as distributed

        if not -tensor.ndim <= dim < tensor.ndim:
            raise ValueError("invalid gather dimension")
        source = tensor.contiguous()
        parts = [torch.empty_like(source) for _ in range(self.world_size)]
        distributed.all_gather(parts, source, group=self._group)
        return torch.cat(parts, dim=dim)
