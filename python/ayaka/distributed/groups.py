"""Orthogonal TP/PP/EP/DP topology and ProcessGroup implementations (Torch + Emulated)."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import Tensor

__all__ = [
    "EmulatedFabric",
    "EmulatedProcessGroup",
    "ParallelTopology",
    "RankCoords",
    "TorchProcessGroup",
]


@dataclass(frozen=True, slots=True)
class RankCoords:
    """Orthogonal 4D parallelism coordinates of one global worker rank."""

    global_rank: int
    tp_rank: int
    ep_rank: int
    pp_rank: int
    dp_rank: int


@dataclass(frozen=True, slots=True)
class ParallelTopology:
    """Computes orthogonal TP, EP, PP, and DP rank coordinates and peer rank groups."""

    tp_size: int = 1
    pp_size: int = 1
    dp_size: int = 1
    ep_size: int = 1

    def __post_init__(self) -> None:
        require_int(self.tp_size, "tp_size", minimum=1)
        require_int(self.pp_size, "pp_size", minimum=1)
        require_int(self.dp_size, "dp_size", minimum=1)
        require_int(self.ep_size, "ep_size", minimum=1)
        if self.ep_size > self.tp_size * self.dp_size:
            raise ValueError("ep_size cannot exceed tp_size * dp_size")

    @property
    def world_size(self) -> int:
        return self.tp_size * self.pp_size * self.dp_size

    def coords_of(self, global_rank: int) -> RankCoords:
        if not 0 <= global_rank < self.world_size:
            raise ValueError(f"global_rank {global_rank} out of range [0, {self.world_size})")
        tp_rank = global_rank % self.tp_size
        rem = global_rank // self.tp_size
        dp_rank = rem % self.dp_size
        pp_rank = rem // self.dp_size
        ep_rank = (dp_rank * self.tp_size + tp_rank) % self.ep_size
        return RankCoords(
            global_rank=global_rank,
            tp_rank=tp_rank,
            ep_rank=ep_rank,
            pp_rank=pp_rank,
            dp_rank=dp_rank,
        )

    def tp_peers(self, global_rank: int) -> tuple[int, ...]:
        c = self.coords_of(global_rank)
        base = (c.pp_rank * self.dp_size + c.dp_rank) * self.tp_size
        return tuple(base + r for r in range(self.tp_size))

    def pp_peers(self, global_rank: int) -> tuple[int, ...]:
        c = self.coords_of(global_rank)
        stride = self.dp_size * self.tp_size
        offset = c.dp_rank * self.tp_size + c.tp_rank
        return tuple(p * stride + offset for p in range(self.pp_size))


class EmulatedFabric:
    """In-process multi-rank collective fabric for 1-GPU / CPU verification of TP, PP, and EP.

    Allows ``N`` worker threads (sharing 1 CUDA GPU or CPU) to execute exact synchronous
    ``all_reduce_sum``, ``all_gather``, ``all_to_all``, ``send``/``recv``, and ``barrier``
    semantics, proving mathematical parity between ``TP=1`` and ``TP=2/4``, ``PP=2``, ``EP=2``.
    """

    def __init__(self, world_size: int) -> None:
        self._world_size = require_int(world_size, "world_size", minimum=1)
        self._lock = threading.Lock()
        self._barrier = threading.Barrier(self._world_size)
        self._slot_tensors: list[Tensor | None] = [None] * self._world_size
        self._a2a_slots: list[list[Tensor] | None] = [None] * self._world_size
        self._p2p: dict[tuple[int, int], queue.Queue[Tensor]] = {}

    @property
    def world_size(self) -> int:
        return self._world_size

    def group(self, rank: int) -> EmulatedProcessGroup:
        if not 0 <= rank < self._world_size:
            raise ValueError(f"rank {rank} out of range [0, {self._world_size})")
        return EmulatedProcessGroup(self, rank)

    def _p2p_queue(self, src: int, dst: int) -> queue.Queue[Tensor]:
        with self._lock:
            q = self._p2p.get((src, dst))
            if q is None:
                new_q: queue.Queue[Tensor] = queue.Queue()
                self._p2p[(src, dst)] = new_q
                return new_q
            return q

    def all_reduce_sum(self, rank: int, tensor: Tensor) -> Tensor:
        self._slot_tensors[rank] = tensor.detach().clone()
        self._barrier.wait()
        acc = torch.zeros_like(tensor, dtype=torch.float32)
        for r in range(self._world_size):
            item = self._slot_tensors[r]
            if item is None:
                raise RuntimeError(f"missing all_reduce tensor from rank {r}")
            acc.add_(item.to(device=tensor.device, dtype=torch.float32))
        self._barrier.wait()
        return acc.to(dtype=tensor.dtype)

    def all_gather(self, rank: int, tensor: Tensor, *, dim: int = -1) -> Tensor:
        self._slot_tensors[rank] = tensor.detach().clone()
        self._barrier.wait()
        parts: list[Tensor] = []
        for r in range(self._world_size):
            item = self._slot_tensors[r]
            if item is None:
                raise RuntimeError(f"missing all_gather tensor from rank {r}")
            parts.append(item.to(device=tensor.device))
        gathered = torch.cat(parts, dim=dim)
        self._barrier.wait()
        return gathered

    def all_to_all(self, rank: int, chunks: Sequence[Tensor]) -> list[Tensor]:
        if len(chunks) != self._world_size:
            raise ValueError(f"all_to_all expected {self._world_size} chunks, got {len(chunks)}")
        self._a2a_slots[rank] = [c.detach().clone() for c in chunks]
        self._barrier.wait()
        received: list[Tensor] = []
        for src_rank in range(self._world_size):
            src_chunks = self._a2a_slots[src_rank]
            if src_chunks is None:
                raise RuntimeError(f"missing all_to_all chunks from rank {src_rank}")
            received.append(src_chunks[rank].clone())
        self._barrier.wait()
        return received

    def send(self, src: int, dst: int, tensor: Tensor) -> None:
        self._p2p_queue(src, dst).put(tensor.detach().clone())

    def recv(self, src: int, dst: int, *, like: Tensor) -> Tensor:
        item = self._p2p_queue(src, dst).get(timeout=10.0)
        return item.to(device=like.device, dtype=like.dtype)

    def barrier(self) -> None:
        self._barrier.wait()


class EmulatedProcessGroup:
    """Rank-bound view onto an :class:`EmulatedFabric` implementing :class:`CollectiveOps`."""

    def __init__(self, fabric: EmulatedFabric, rank: int) -> None:
        self._fabric = fabric
        self._rank = rank

    @property
    def world_size(self) -> int:
        return self._fabric.world_size

    @property
    def rank(self) -> int:
        return self._rank

    def all_reduce_sum(self, tensor: Tensor) -> Tensor:
        return self._fabric.all_reduce_sum(self._rank, tensor)

    def all_gather(self, tensor: Tensor, *, dim: int = -1) -> Tensor:
        return self._fabric.all_gather(self._rank, tensor, dim=dim)

    def all_to_all(self, chunks: Sequence[Tensor]) -> list[Tensor]:
        return self._fabric.all_to_all(self._rank, chunks)

    def send(self, tensor: Tensor, dst: int) -> None:
        self._fabric.send(self._rank, dst, tensor)

    def recv(self, src: int, *, like: Tensor) -> Tensor:
        return self._fabric.recv(src, self._rank, like=like)

    def exchange(self, tensor: Tensor, *, dst: int, src: int) -> Callable[[], Tensor]:
        self._fabric.send(self._rank, dst, tensor)
        return lambda: self._fabric.recv(src, self._rank, like=tensor)

    def barrier(self) -> None:
        self._fabric.barrier()


class TorchProcessGroup:
    """Production ``torch.distributed`` wrapper (NCCL on Linux CUDA / Gloo fallback)."""

    def __init__(self, group: Any = None) -> None:
        import torch.distributed as dist

        if not dist.is_initialized():
            raise RuntimeError(
                "torch.distributed process group must be initialized before creating "
                "TorchProcessGroup"
            )
        self._dist = dist
        self._group = group
        self._world_size = int(dist.get_world_size(group))
        self._rank = int(dist.get_rank(group))
        if self._rank < 0 or self._world_size < 1:
            raise ValueError("this rank must belong to the process group")

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def rank(self) -> int:
        return self._rank

    def all_reduce_sum(self, tensor: Tensor) -> Tensor:
        out = tensor.clone(memory_format=torch.contiguous_format)
        self._dist.all_reduce(out, op=self._dist.ReduceOp.SUM, group=self._group)
        return out

    def all_gather(self, tensor: Tensor, *, dim: int = -1) -> Tensor:
        if not -tensor.ndim <= dim < tensor.ndim:
            raise ValueError("invalid gather dimension")
        source = tensor.contiguous()
        bufs = [torch.empty_like(source) for _ in range(self._world_size)]
        self._dist.all_gather(bufs, source, group=self._group)
        return torch.cat(bufs, dim=dim)

    def all_to_all(self, chunks: Sequence[Tensor]) -> list[Tensor]:
        outs = [torch.empty_like(c) for c in chunks]
        self._dist.all_to_all(outs, [c.contiguous() for c in chunks], group=self._group)
        return outs

    def send(self, tensor: Tensor, dst: int) -> None:
        self._dist.send(tensor.contiguous(), group_dst=dst, group=self._group)

    def recv(self, src: int, *, like: Tensor) -> Tensor:
        buf = torch.empty_like(like)
        self._dist.recv(buf, group_src=src, group=self._group)
        return buf

    def exchange(self, tensor: Tensor, *, dst: int, src: int) -> Callable[[], Tensor]:
        dist = self._dist
        buf = torch.empty_like(tensor, memory_format=torch.contiguous_format)
        works = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, tensor.contiguous(), group=self._group, group_peer=dst),
                dist.P2POp(dist.irecv, buf, group=self._group, group_peer=src),
            ]
        )

        def arrived() -> Tensor:
            for work in works:
                work.wait()
            return buf

        return arrived

    def barrier(self) -> None:
        self._dist.barrier(group=self._group)
