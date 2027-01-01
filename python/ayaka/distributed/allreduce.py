"""CUDA-Graph-safe Symmetric IPC 1-Shot AllReduce with automatic ProcessGroup fallback."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.ops.backends.cuda import kernels as cuda_kernels

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from ayaka.ops.collectives import CollectiveOps

__all__ = ["SymmetricAllReduce"]

#: Maximum tensor byte size routed to low-latency 1-shot symmetric all-reduce (256 KB).
_SYMM_THRESHOLD_BYTES = 256 * 1024


class SymmetricAllReduce:
    """Dispatches small decode all-reduces to 1-shot CUDA symmetric kernel, large ones to fallback.

    For ``world_size in {2, 4, 8}`` with registered symmetric peer device pointers and
    ``tensor.nbytes <= threshold_bytes``, runs ``ayaka_symm_allreduce_1shot`` in ONE
    CUDA-Graph-capturable launch. Otherwise delegates cleanly to ``fallback_group``.
    """

    def __init__(
        self,
        *,
        fallback_group: CollectiveOps,
        peer_buffers: Sequence[Tensor] | None = None,
        threshold_bytes: int = _SYMM_THRESHOLD_BYTES,
    ) -> None:
        self._fallback = fallback_group
        self._peers = tuple(peer_buffers) if peer_buffers is not None else ()
        self._threshold_bytes = int(threshold_bytes)

    @property
    def can_use_fast_path(self) -> bool:
        return (
            len(self._peers) in (2, 4, 8)
            and all(p.device.type == "cuda" for p in self._peers)
            and cuda_kernels.is_available()
        )

    def reduce_peers_into(self, peer_tensors: Sequence[Tensor], out: Tensor) -> Tensor:
        """Sum ``peer_tensors`` into ``out`` via 1-shot CUDA kernel when eligible."""
        nbytes = int(out.numel() * out.element_size())
        if (
            out.device.type == "cuda"
            and len(peer_tensors) in (2, 4, 8)
            and nbytes <= self._threshold_bytes
            and cuda_kernels.is_available()
        ):
            cuda_kernels.symm_allreduce_1shot(peer_tensors, out)
            return out
        # Fallback sum
        out.copy_(peer_tensors[0])
        for peer in peer_tensors[1:]:
            out.add_(peer)
        return out

    def all_reduce_sum(self, tensor: Tensor, *, out: Tensor | None = None) -> Tensor:
        """All-reduce ``tensor`` across the TP group using symmetric fast-path or fallback."""
        nbytes = int(tensor.numel() * tensor.element_size())
        if (
            self.can_use_fast_path
            and tensor.device.type == "cuda"
            and nbytes <= self._threshold_bytes
        ):
            rank = self._fallback.rank
            self._peers[rank][: tensor.numel()].copy_(tensor.reshape(-1))
            self._fallback.barrier()
            target = out if out is not None else tensor.clone()
            views = [p[: tensor.numel()].view_as(tensor) for p in self._peers]
            cuda_kernels.symm_allreduce_1shot(views, target)
            self._fallback.barrier()
            return target
        reduced = self._fallback.all_reduce_sum(tensor)
        if out is not None:
            out.copy_(reduced)
            return out
        return reduced

    def reduce_max_peers_into(self, peer_tensors: Sequence[Tensor], out: Tensor) -> Tensor:
        """Element-wise FP32 max across ``peer_tensors`` via 1-shot CUDA kernel when eligible."""
        nbytes = int(out.numel() * out.element_size())
        if (
            out.device.type == "cuda"
            and len(peer_tensors) in (2, 4, 8)
            and nbytes <= self._threshold_bytes
            and cuda_kernels.is_available()
        ):
            cuda_kernels.symm_allreduce_max_f32(peer_tensors, out)
            return out
        import torch

        out.copy_(peer_tensors[0])
        for peer in peer_tensors[1:]:
            torch.maximum(out, peer, out=out)
        return out

    def all_reduce_max_f32(self, tensor: Tensor, *, out: Tensor | None = None) -> Tensor:
        """All-reduce FP32 element-wise max (e.g. 4-byte/row PrunedHead threshold ``tau``)."""
        nbytes = int(tensor.numel() * tensor.element_size())
        if (
            self.can_use_fast_path
            and tensor.device.type == "cuda"
            and nbytes <= self._threshold_bytes
        ):
            rank = self._fallback.rank
            self._peers[rank][: tensor.numel()].copy_(tensor.reshape(-1))
            self._fallback.barrier()
            target = out if out is not None else tensor.clone()
            views = [p[: tensor.numel()].view_as(tensor) for p in self._peers]
            cuda_kernels.symm_allreduce_max_f32(views, target)
            self._fallback.barrier()
            return target
        gathered = self._fallback.all_gather(tensor.unsqueeze(0), dim=0)
        reduced = gathered.amax(dim=0)
        if out is not None:
            out.copy_(reduced)
            return out
        return reduced
