"""Layer-2 collective communication contract for Tensor, Pipeline, and Expert Parallelism.

Lives in ``ayaka.ops`` (L2) so ``ayaka.layers`` and ``ayaka.moe`` (L4) can invoke
collectives cleanly without importing ``ayaka.distributed`` (L6), preserving strict
acyclic layering and zero-cost single-device defaults.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import Tensor

__all__ = ["CollectiveOps", "SingleDeviceCollectives"]


@runtime_checkable
class CollectiveOps(Protocol):
    """Minimal collective primitives used by sharded layers, MoE routers, and PP stages."""

    @property
    def world_size(self) -> int: ...

    @property
    def rank(self) -> int: ...

    def all_reduce_sum(self, tensor: Tensor) -> Tensor:
        """Sum ``tensor`` across all ranks in this group and return the reduced tensor."""
        ...

    def all_gather(self, tensor: Tensor, *, dim: int = -1) -> Tensor:
        """Gather ``tensor`` across all ranks along ``dim``."""
        ...

    def all_to_all(self, chunks: Sequence[Tensor]) -> list[Tensor]:
        """Exchange ``chunks[dst_rank]`` with every rank in this group."""
        ...

    def send(self, tensor: Tensor, dst: int) -> None:
        """Send ``tensor`` to peer ``dst``."""
        ...

    def recv(self, src: int, *, like: Tensor) -> Tensor:
        """Receive a tensor matching ``like`` from peer ``src``."""
        ...

    def exchange(self, tensor: Tensor, *, dst: int, src: int) -> Callable[[], Tensor]:
        """Start to send ``tensor`` to ``dst`` and to receive one like it from ``src``.

        Every rank of a ring can do that at the same time, where ``send`` before ``recv`` would wait
        for each other. The function it returns waits for the tensor; ``tensor`` must not change
        before.
        """
        ...

    def barrier(self) -> None:
        """Synchronize all ranks in this group."""
        ...


class SingleDeviceCollectives:
    """Zero-overhead single-device no-op implementation of :class:`CollectiveOps`."""

    @property
    def world_size(self) -> int:
        return 1

    @property
    def rank(self) -> int:
        return 0

    def all_reduce_sum(self, tensor: Tensor) -> Tensor:
        return tensor

    def all_gather(self, tensor: Tensor, *, dim: int = -1) -> Tensor:
        return tensor

    def all_to_all(self, chunks: Sequence[Tensor]) -> list[Tensor]:
        return list(chunks)

    def send(self, tensor: Tensor, dst: int) -> None:
        return None

    def recv(self, src: int, *, like: Tensor) -> Tensor:
        return like

    def exchange(self, tensor: Tensor, *, dst: int, src: int) -> Callable[[], Tensor]:
        return lambda: tensor

    def barrier(self) -> None:
        return None
