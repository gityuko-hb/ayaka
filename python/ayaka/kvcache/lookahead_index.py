"""Breakthrough 4: Zero-Retrain 2-Layer Lookahead Predictor & Speculative I/O Amortization.

Hides L2/L3 NVMe & RDMA read latency on standard pretrained LLMs (Qwen3, Llama, DeepSeek,
Gemma) without retraining a single parameter:
- **LookaheadCentroidIndex**: Ultra-compact INT8 block centroids in VRAM (~64-512 KB/layer),
  populated automatically during SealKV sealing (reusing block-mean K vectors), queried at
  Layer ``L - 2`` to issue HIGH-priority ``UnifiedIoLink`` prefetches 2 layers ahead.
- **CrossLayerMoEPrefetcher**: Projects ``h_L`` through ``gate_{L+1}`` (< 5 us) to prefetch
  Layer ``L + 1`` routed MoE experts into ``PureCache`` + ``PagedExpertPool`` overlapped with
  Layer ``L`` FFN execution.
- **SpeculativePrefetchAmortizer**: Tracks verify-window (``M = 9..16``) amortization where a
  single 4 KiB Super-Page fetch into SMEM serves all draft tokens in one pass.

Importing this module does not import torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ayaka.core.types import KVLayoutKind
from ayaka.utils.torch_utils import require_torch, resolve_device
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "CrossLayerMoEPrefetcher",
    "LookaheadCentroidIndex",
    "LookaheadPrediction",
    "SpeculativeAmortizationStats",
    "SpeculativePrefetchAmortizer",
]


@dataclass(frozen=True, slots=True)
class LookaheadPrediction:
    """Predicted cold logical block indices to prefetch 2 layers ahead."""

    cold_block_indices: Tensor  # [batch, max_selected] int32 (-1 padded)
    cold_counts: Tensor  # [batch] int32


class LookaheadCentroidIndex:
    """Zero-retrain INT8 block centroid index resident in VRAM for 2-layer lookahead prefetch."""

    def __init__(
        self,
        *,
        num_layers: int,
        max_blocks: int,
        num_kv_heads: int,
        head_dim: int,
        device: Any = "cpu",
    ) -> None:
        self.num_layers = require_int(num_layers, "num_layers", minimum=1)
        self.max_blocks = require_int(max_blocks, "max_blocks", minimum=2)
        self.num_kv_heads = require_int(num_kv_heads, "num_kv_heads", minimum=1)
        self.head_dim = require_int(head_dim, "head_dim", minimum=1)
        torch = require_torch(capability="lookahead")
        dev = resolve_device(device, capability="lookahead")
        self._device = dev
        self._centroids_i8: Tensor = torch.zeros(
            (num_layers, max_blocks, num_kv_heads, head_dim), dtype=torch.int8, device=dev
        )
        self._scales_fp16: Tensor = torch.zeros(
            (num_layers, max_blocks, num_kv_heads), dtype=torch.float16, device=dev
        )

    @property
    def nbytes(self) -> int:
        return int(self._centroids_i8.nbytes + self._scales_fp16.nbytes)

    def update_from_raw_blocks(
        self,
        layer_id: int,
        block_ids: Tensor,
        raw_k: Tensor,
        *,
        layout: KVLayoutKind = KVLayoutKind.NHD,
    ) -> None:
        """Compute symmetric INT8 block-mean centroids from raw K blocks on-device (0 sync)."""
        torch = require_torch(capability="lookahead")
        ids = block_ids.to(device=self._device, dtype=torch.long).reshape(-1)
        if ids.numel() == 0:
            return
        k_sel = raw_k.index_select(0, ids).float()
        # NHD: [N, block_size, H_kv, D] -> mean over dim 1
        # HND: [N, H_kv, block_size, D] -> mean over dim 2
        mean_k = k_sel.mean(dim=1) if layout is KVLayoutKind.NHD else k_sel.mean(dim=2)
        amax = mean_k.abs().amax(dim=-1).clamp(min=1e-6)  # [N, H_kv]
        scale = amax / 127.0
        q_i8 = (mean_k / scale.unsqueeze(-1)).round().clamp(-127.0, 127.0).to(torch.int8)
        self._centroids_i8[layer_id, ids] = q_i8
        self._scales_fp16[layer_id, ids] = scale.to(torch.float16)

    def predict_top_k_cold(
        self,
        layer_id: int,
        q_approx: Tensor,
        block_table: Tensor,
        kv_num_blocks: Tensor,
        *,
        top_k: int,
        sink_blocks: int = 8,
        window_blocks: int = 16,
        cofetch_next: bool = True,
    ) -> LookaheadPrediction:
        """Score INT8 centroids for ``layer_id`` and return Top-K cold block indices.

        ``q_approx`` has shape ``[batch, num_heads, head_dim]`` (projected from ``h_{L-2}``).
        Only middle blocks strictly outside ``[0, sink_blocks)`` and
        ``[num_blks - window_blocks, num_blks)`` are scored for cold NVMe/Arena prefetch.
        """
        torch = require_torch(capability="lookahead")
        require_int(top_k, "top_k", minimum=1)
        batch, num_heads, head_dim = (
            int(q_approx.shape[0]),
            int(q_approx.shape[1]),
            int(q_approx.shape[2]),
        )
        group_size = num_heads // self.num_kv_heads
        # Average query heads per KV head group for ultra-fast GQA centroid scoring
        q_kv = q_approx.float().reshape(batch, self.num_kv_heads, group_size, head_dim).mean(dim=2)
        max_cols = int(block_table.shape[1])
        max_out = top_k * (2 if cofetch_next else 1)
        out_idx = torch.full((batch, max_out), -1, dtype=torch.int32, device=self._device)
        out_cnt = torch.zeros((batch,), dtype=torch.int32, device=self._device)

        c_layer = self._centroids_i8[layer_id]  # [max_blocks, H_kv, D]
        s_layer = self._scales_fp16[layer_id].float()  # [max_blocks, H_kv]
        bt_arr = block_table.detach().cpu()
        nblks_arr = kv_num_blocks.detach().cpu()
        bt_cpu = [[int(bt_arr[r, c].item()) for c in range(max_cols)] for r in range(batch)]
        nblks_cpu = [int(nblks_arr[r].item()) for r in range(batch)]

        for b in range(batch):
            total_b = min(int(nblks_cpu[b]), max_cols)
            cold_hi = max(sink_blocks, total_b - window_blocks)
            if cold_hi <= sink_blocks:
                continue
            row_bt = bt_cpu[b]
            cold_logical = list(range(sink_blocks, cold_hi))
            phys_ids = [abs(int(row_bt[idx])) for idx in cold_logical]
            valid_pairs = [
                (idx, pid)
                for idx, pid in zip(cold_logical, phys_ids, strict=True)
                if 0 < pid < self.max_blocks
            ]
            if not valid_pairs:
                continue
            pids_t = torch.tensor(
                [p for _, p in valid_pairs], dtype=torch.long, device=self._device
            )
            c_sub = c_layer.index_select(0, pids_t).float() * s_layer.index_select(
                0, pids_t
            ).unsqueeze(-1)
            # [num_cold, H_kv, D] dot [H_kv, D] -> [num_cold]
            scores = torch.einsum("nhd,hd->n", c_sub, q_kv[b])
            k_eff = min(top_k, len(valid_pairs))
            top_pos = torch.topk(scores, k=k_eff, largest=True).indices.detach().cpu().tolist()
            selected: list[int] = []
            seen: set[int] = set()
            for pos in top_pos:
                l_idx = valid_pairs[int(pos)][0]
                if l_idx not in seen:
                    seen.add(l_idx)
                    selected.append(l_idx)
                if cofetch_next and (l_idx + 1) < cold_hi and (l_idx + 1) not in seen:
                    seen.add(l_idx + 1)
                    selected.append(l_idx + 1)
            sel_n = min(len(selected), max_out)
            if sel_n > 0:
                out_idx[b, :sel_n] = torch.tensor(
                    selected[:sel_n], dtype=torch.int32, device=self._device
                )
                out_cnt[b] = sel_n
        return LookaheadPrediction(cold_block_indices=out_idx, cold_counts=out_cnt)


class CrossLayerMoEPrefetcher:
    """Zero-retrain cross-layer MoE router predictor (``gate_{L+1}(h_L)``)."""

    @staticmethod
    def predict_next_layer_experts(
        hidden_l: Tensor,
        next_router_weight: Tensor,
        *,
        top_k: int,
        prefetch_extra: int = 2,
    ) -> list[int]:
        """Predict distinct expert IDs likely needed at Layer ``L + 1`` from ``h_L``."""
        torch = require_torch(capability="lookahead")
        with torch.no_grad():
            logits = torch.matmul(hidden_l.to(next_router_weight.dtype), next_router_weight.t())
            k_sel = min(int(next_router_weight.shape[0]), top_k + max(0, prefetch_extra))
            _, top_ids = torch.topk(logits, k=k_sel, dim=-1)
            return sorted({int(x) for x in top_ids.reshape(-1).detach().cpu().tolist()})


@dataclass(frozen=True, slots=True)
class SpeculativeAmortizationStats:
    """Amortization telemetry across speculative verify windows (M = 9..16)."""

    verify_steps: int
    total_tokens_verified: int
    total_pages_fetched: int
    effective_amortization_factor: float


class SpeculativePrefetchAmortizer:
    """Tracks I/O fetch amortization across multi-token speculative verify windows."""

    def __init__(self) -> None:
        self._steps = 0
        self._tokens = 0
        self._pages = 0

    def record_verify_window(self, window_tokens: int, cold_pages_fetched: int) -> None:
        self._steps += 1
        self._tokens += max(1, int(window_tokens))
        self._pages += max(0, int(cold_pages_fetched))

    def stats(self) -> SpeculativeAmortizationStats:
        factor = (self._tokens / self._steps) if self._steps > 0 else 1.0
        return SpeculativeAmortizationStats(
            verify_steps=self._steps,
            total_tokens_verified=self._tokens,
            total_pages_fetched=self._pages,
            effective_amortization_factor=factor,
        )
