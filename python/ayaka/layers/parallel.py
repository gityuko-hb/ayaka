"""Tensor-parallel and expert-parallel layers (L4) depending only on L2 ``CollectiveOps``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional

from ayaka.ops.collectives import CollectiveOps, SingleDeviceCollectives
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "ColumnParallelLinear",
    "ExpertParallelRouter",
    "RowParallelLinear",
    "ShardedGQAHeadPartition",
    "partition_gqa_heads",
]


@dataclass(frozen=True, slots=True)
class ShardedGQAHeadPartition:
    """Per-rank query and KV head slices for tensor-parallel GQA/MHA attention."""

    tp_size: int
    tp_rank: int
    num_q_heads: int
    num_kv_heads: int
    local_q_heads: int
    local_kv_heads: int
    q_head_start: int
    kv_head_start: int
    kv_replicated: bool


def partition_gqa_heads(
    num_q_heads: int, num_kv_heads: int, *, tp_size: int, tp_rank: int
) -> ShardedGQAHeadPartition:
    """Compute exact per-rank Q/KV head partition, replicating KV heads when ``H_kv < tp_size``."""
    hq = require_int(num_q_heads, "num_q_heads", minimum=1)
    hkv = require_int(num_kv_heads, "num_kv_heads", minimum=1)
    tp = require_int(tp_size, "tp_size", minimum=1)
    rank = require_int(tp_rank, "tp_rank", minimum=0)
    if rank >= tp:
        raise ValueError(f"tp_rank ({rank}) must be < tp_size ({tp})")
    if hq % tp != 0:
        raise ValueError(f"num_q_heads ({hq}) must be divisible by tp_size ({tp})")
    local_q = hq // tp
    q_start = rank * local_q
    if hkv >= tp:
        if hkv % tp != 0:
            raise ValueError(f"num_kv_heads ({hkv}) must be divisible by tp_size ({tp})")
        local_kv = hkv // tp
        return ShardedGQAHeadPartition(
            tp_size=tp,
            tp_rank=rank,
            num_q_heads=hq,
            num_kv_heads=hkv,
            local_q_heads=local_q,
            local_kv_heads=local_kv,
            q_head_start=q_start,
            kv_head_start=rank * local_kv,
            kv_replicated=False,
        )
    # Fewer KV heads than TP ranks: replicate each KV head evenly across tp_size // hkv ranks.
    if tp % hkv != 0:
        raise ValueError(f"tp_size ({tp}) must be divisible by num_kv_heads ({hkv})")
    reps = tp // hkv
    return ShardedGQAHeadPartition(
        tp_size=tp,
        tp_rank=rank,
        num_q_heads=hq,
        num_kv_heads=hkv,
        local_q_heads=local_q,
        local_kv_heads=1,
        q_head_start=q_start,
        kv_head_start=rank // reps,
        kv_replicated=True,
    )


class ColumnParallelLinear(nn.Module):
    """Linear layer sharded along ``out_features`` across ``tp_size`` (0 comms on forward)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        collectives: CollectiveOps | None = None,
        bias: bool = False,
        gather_output: bool = False,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self._collectives: CollectiveOps = collectives or SingleDeviceCollectives()
        tp = self._collectives.world_size
        if out_features % tp != 0:
            raise ValueError(f"out_features ({out_features}) not divisible by tp_size ({tp})")
        self.in_features = in_features
        self.out_features = out_features
        self.local_out_features = out_features // tp
        self.gather_output = gather_output
        self.weight = nn.Parameter(
            torch.empty((self.local_out_features, in_features), dtype=dtype, device=device),
            requires_grad=False,
        )
        self.bias = (
            nn.Parameter(
                torch.zeros((self.local_out_features,), dtype=dtype, device=device),
                requires_grad=False,
            )
            if bias
            else None
        )

    def load_sharded_weight(self, full_weight: Tensor, full_bias: Tensor | None = None) -> None:
        rank = self._collectives.rank
        start = rank * self.local_out_features
        end = start + self.local_out_features
        with torch.no_grad():
            self.weight.copy_(full_weight[start:end].to(self.weight.device, self.weight.dtype))
            if self.bias is not None and full_bias is not None:
                self.bias.copy_(full_bias[start:end].to(self.bias.device, self.bias.dtype))

    def forward(self, x: Tensor) -> Tensor:
        out = functional.linear(x, self.weight, self.bias)
        if self.gather_output and self._collectives.world_size > 1:
            return self._collectives.all_gather(out, dim=-1)
        return out


class RowParallelLinear(nn.Module):
    """Linear layer sharded along ``in_features`` with a single ``all_reduce_sum`` on forward."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        collectives: CollectiveOps | None = None,
        bias: bool = False,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self._collectives: CollectiveOps = collectives or SingleDeviceCollectives()
        tp = self._collectives.world_size
        if in_features % tp != 0:
            raise ValueError(f"in_features ({in_features}) not divisible by tp_size ({tp})")
        self.in_features = in_features
        self.out_features = out_features
        self.local_in_features = in_features // tp
        self.weight = nn.Parameter(
            torch.empty((out_features, self.local_in_features), dtype=dtype, device=device),
            requires_grad=False,
        )
        self.bias = (
            nn.Parameter(
                torch.zeros((out_features,), dtype=dtype, device=device), requires_grad=False
            )
            if bias
            else None
        )

    def load_sharded_weight(self, full_weight: Tensor, full_bias: Tensor | None = None) -> None:
        rank = self._collectives.rank
        start = rank * self.local_in_features
        end = start + self.local_in_features
        with torch.no_grad():
            self.weight.copy_(full_weight[:, start:end].to(self.weight.device, self.weight.dtype))
            if self.bias is not None and full_bias is not None:
                self.bias.copy_(full_bias.to(self.bias.device, self.bias.dtype))

    def forward(self, x_shard: Tensor) -> Tensor:
        partial = functional.linear(x_shard, self.weight, None)
        reduced = self._collectives.all_reduce_sum(partial)
        if self.bias is not None:
            return reduced + self.bias
        return reduced


class ExpertParallelRouter:
    """All-to-All MoE Expert Parallelism dispatcher and combiner over ``CollectiveOps``."""

    def __init__(self, *, num_experts: int, collectives: CollectiveOps) -> None:
        self._ep = collectives
        ep_size = collectives.world_size
        if num_experts % ep_size != 0:
            raise ValueError(f"num_experts ({num_experts}) not divisible by ep_size ({ep_size})")
        self._num_experts = num_experts
        self._experts_per_rank = num_experts // ep_size
        self._local_start = collectives.rank * self._experts_per_rank

    @property
    def local_expert_range(self) -> tuple[int, int]:
        return self._local_start, self._local_start + self._experts_per_rank

    def dispatch_and_combine(
        self,
        hidden: Tensor,
        expert_ids: Tensor,
        local_expert_fn: Callable[[int, Tensor], Tensor],
    ) -> Tensor:
        """Dispatch top-1 routed tokens via All-to-All, run local experts, and combine back."""
        ep_size = self._ep.world_size
        n_tokens, hidden_dim = int(hidden.shape[0]), int(hidden.shape[1])
        owner_rank = expert_ids // self._experts_per_rank

        send_hidden: list[Tensor] = []
        send_local_eid: list[Tensor] = []
        send_indices: list[Tensor] = []
        for r in range(ep_size):
            idx = torch.nonzero(owner_rank == r, as_tuple=False).flatten()
            send_indices.append(idx)
            send_hidden.append(hidden.index_select(0, idx))
            send_local_eid.append(expert_ids.index_select(0, idx) - r * self._experts_per_rank)

        recv_hidden = self._ep.all_to_all(send_hidden)
        recv_local_eid = self._ep.all_to_all(send_local_eid)

        processed: list[Tensor] = []
        for r in range(ep_size):
            h_chunk = recv_hidden[r]
            eid_chunk = recv_local_eid[r]
            out_chunk = torch.zeros_like(h_chunk)
            for local_e in range(self._experts_per_rank):
                mask = torch.nonzero(eid_chunk == local_e, as_tuple=False).flatten()
                if mask.numel() > 0:
                    global_e = self._local_start + local_e
                    expert_out = local_expert_fn(global_e, h_chunk.index_select(0, mask))
                    out_chunk.index_copy_(0, mask, expert_out)
            processed.append(out_chunk)

        returned = self._ep.all_to_all(processed)
        result = torch.zeros((n_tokens, hidden_dim), dtype=hidden.dtype, device=hidden.device)
        for r in range(ep_size):
            if send_indices[r].numel() > 0:
                result.index_copy_(0, send_indices[r], returned[r])
        return result
