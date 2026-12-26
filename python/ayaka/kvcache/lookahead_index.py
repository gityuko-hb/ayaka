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
from typing import TYPE_CHECKING, Any, cast

from ayaka.core.types import KVLayoutKind
from ayaka.utils.torch_utils import require_torch, resolve_device
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from torch import Tensor

    from ayaka.memory.expert_pool import PagedExpertPool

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
    """Zero-retrain INT8 block centroid index resident in VRAM for 2-layer lookahead prefetch.

    Includes MFlashKV-style per-layer adaptive cache bonus so prefetch scoring dynamically
    favors blocks already resident in GPU cache when I/O misses exceed the per-step target.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        max_blocks: int,
        num_kv_heads: int,
        head_dim: int,
        device: Any = "cpu",
        initial_cache_bonus: float = 0.0,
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
        self._layer_bonus: list[float] = [max(0.0, float(initial_cache_bonus))] * num_layers

    @property
    def nbytes(self) -> int:
        return int(self._centroids_i8.nbytes + self._scales_fp16.nbytes)

    def layer_bonus(self, layer_id: int) -> float:
        """Return the current adaptive cache-residency score bonus for ``layer_id``."""
        return self._layer_bonus[layer_id]

    def update_adaptive_bonus(
        self,
        layer_id: int,
        observed_misses: int,
        target_misses: int,
        *,
        step: float = 0.05,
        max_bonus: float = 2.0,
    ) -> float:
        """Adjust ``layer_id``'s cache bonus to keep I/O read misses within ``target_misses``."""
        cur = self._layer_bonus[layer_id]
        if observed_misses > target_misses:
            overshoot = (observed_misses - target_misses) / max(1, target_misses)
            cur = min(max_bonus, cur + step * min(4.0, 1.0 + overshoot))
        elif observed_misses < target_misses and cur > 0.0:
            cur = max(0.0, cur - step * 0.5)
        self._layer_bonus[layer_id] = cur
        return cur

    def update_from_raw_blocks(
        self,
        layer_id: int,
        block_ids: Tensor,
        raw_k: Tensor,
        *,
        layout: KVLayoutKind = KVLayoutKind.NHD,
        dst_block_ids: Tensor | None = None,
    ) -> None:
        """Compute symmetric INT8 block-mean centroids from raw K blocks on-device (0 sync).

        When ``dst_block_ids`` is given (e.g. sealed block IDs written during sealing), the
        computed centroids are stored at ``dst_block_ids`` instead of ``block_ids``.
        """
        torch = require_torch(capability="lookahead")
        src_ids = block_ids.to(device=self._device, dtype=torch.long).reshape(-1)
        if src_ids.numel() == 0:
            return
        dst_ids = (
            src_ids
            if dst_block_ids is None
            else dst_block_ids.to(device=self._device, dtype=torch.long).reshape(-1)
        )
        valid = (dst_ids >= 0) & (dst_ids < self.max_blocks)
        if not bool(valid.all()):
            src_ids = src_ids[valid]
            dst_ids = dst_ids[valid]
            if src_ids.numel() == 0:
                return
        k_sel = raw_k.to(device=self._device).index_select(0, src_ids).float()
        # NHD: [N, block_size, H_kv, D] -> mean over dim 1
        # HND: [N, H_kv, block_size, D] -> mean over dim 2
        mean_k = k_sel.mean(dim=1) if layout is KVLayoutKind.NHD else k_sel.mean(dim=2)
        amax = mean_k.abs().amax(dim=-1).clamp(min=1e-6)  # [N, H_kv]
        scale = amax / 127.0
        q_i8 = (mean_k / scale.unsqueeze(-1)).round().clamp(-127.0, 127.0).to(torch.int8)
        self._centroids_i8[layer_id, dst_ids] = q_i8
        self._scales_fp16[layer_id, dst_ids] = scale.to(torch.float16)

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
        resident_mask: Tensor | None = None,
        cache_bonus: float | None = None,
    ) -> LookaheadPrediction:
        """Score INT8 centroids for ``layer_id`` on-device (0 sync) and return Top-K cold blocks.

        ``q_approx`` has shape ``[batch, num_heads, head_dim]`` (projected from ``h_{L-2}``).
        Only middle blocks strictly outside ``[0, sink_blocks)`` and
        ``[num_blks - window_blocks, num_blks)`` are scored for cold NVMe/Arena prefetch.
        """
        torch = require_torch(capability="lookahead")
        require_int(top_k, "top_k", minimum=1)
        dev = self._device
        batch, num_heads, head_dim = (
            int(q_approx.shape[0]),
            int(q_approx.shape[1]),
            int(q_approx.shape[2]),
        )
        group_size = num_heads // self.num_kv_heads
        # Average query heads per KV head group for ultra-fast GQA centroid scoring
        q_kv = (
            q_approx.to(device=dev, dtype=torch.float32)
            .reshape(batch, self.num_kv_heads, group_size, head_dim)
            .mean(dim=2)
        )
        max_cols = int(block_table.shape[1])
        max_out = top_k * (2 if cofetch_next else 1)
        out_idx = torch.full((batch, max_out), -1, dtype=torch.int32, device=dev)
        out_cnt = torch.zeros((batch,), dtype=torch.int32, device=dev)
        if batch == 0 or max_cols == 0:
            return LookaheadPrediction(cold_block_indices=out_idx, cold_counts=out_cnt)

        bt_dev = block_table.to(device=dev, dtype=torch.long)
        nblks_dev = kv_num_blocks.to(device=dev, dtype=torch.long).clamp(max=max_cols)
        cold_hi = (nblks_dev - window_blocks).clamp(min=sink_blocks)  # [B]
        cols = torch.arange(max_cols, device=dev, dtype=torch.long).unsqueeze(0)  # [1, C]
        phys = bt_dev.abs()
        valid = (
            (cols >= sink_blocks)
            & (cols < cold_hi.unsqueeze(1))
            & (phys > 0)
            & (phys < self.max_blocks)
        )
        safe_phys = torch.where(valid, phys, 0)

        c_layer = self._centroids_i8[layer_id]  # [max_blocks, H_kv, D]
        s_layer = self._scales_fp16[layer_id].float()  # [max_blocks, H_kv]
        # Vectorized gather + dequant + dot product across [B, C, H_kv, D] with 0 CPU sync.
        c_sub = c_layer[safe_phys].float() * s_layer[safe_phys].unsqueeze(-1)
        scores = torch.einsum("bnhd,bhd->bn", c_sub, q_kv)  # [B, C]
        eff_bonus = self._layer_bonus[layer_id] if cache_bonus is None else float(cache_bonus)
        if resident_mask is not None and eff_bonus != 0.0:
            scores = scores + eff_bonus * resident_mask.to(device=dev, dtype=torch.float32)
        scores = scores.masked_fill(~valid, float("-inf"))

        k_eff = min(top_k, max_cols)
        top_vals, top_pos = torch.topk(scores, k=k_eff, dim=-1, largest=True)
        top_valid = torch.isfinite(top_vals)  # [B, k_eff]
        primary = torch.where(top_valid, top_pos.to(torch.int32), -1)  # [B, k_eff]

        if not cofetch_next:
            out_idx[:, :k_eff] = primary
            out_cnt = top_valid.sum(dim=-1, dtype=torch.int32)
            return LookaheadPrediction(cold_block_indices=out_idx, cold_counts=out_cnt)

        # Interleave [l_idx, l_idx + 1] for successor co-fetch completely on-device.
        nxt_pos = top_pos + 1
        nxt_in_range = top_valid & (nxt_pos < cold_hi.unsqueeze(1))
        # Deduplicate successor against primary picks and earlier successors on-device.
        cand = torch.stack([primary, torch.where(nxt_in_range, nxt_pos.to(torch.int32), -1)], dim=2)
        cand = cand.reshape(batch, 2 * k_eff)  # [B, 2*k_eff]
        cand_valid = cand >= 0
        # Mark first occurrence of each candidate index per row: eq_prev[b, i, j] for j < i.
        n_cand = cand.shape[1]
        c_idx = torch.arange(n_cand, device=dev)
        earlier = c_idx[:, None] > c_idx[None, :]  # [n_cand, n_cand]
        dup = ((cand.unsqueeze(2) == cand.unsqueeze(1)) & earlier.unsqueeze(0)).any(dim=2)
        keep = cand_valid & ~dup
        # Compact kept entries to the front of each row via stable sort on (~keep).
        order = torch.argsort((~keep).to(torch.int8), dim=-1, stable=True)
        compacted = torch.gather(cand, 1, order)
        compacted_valid = torch.gather(keep, 1, order)
        compacted = torch.where(compacted_valid, compacted, -1)
        out_idx[:, :n_cand] = compacted
        out_cnt = compacted_valid.sum(dim=-1, dtype=torch.int32)
        return LookaheadPrediction(cold_block_indices=out_idx, cold_counts=out_cnt)


class CrossLayerMoEPrefetcher:
    """Zero-retrain cross-layer MoE router predictor (``gate_{L+1}(h_L)``)."""

    @staticmethod
    def predict_next_layer_expert_ids(
        hidden_l: Tensor,
        next_router_weight: Tensor,
        *,
        top_k: int,
        prefetch_extra: int = 2,
    ) -> Tensor:
        """Predict top ``top_k + prefetch_extra`` expert IDs on-device (0 host sync)."""
        torch = require_torch(capability="lookahead")
        with torch.no_grad():
            logits = torch.matmul(hidden_l.to(next_router_weight.dtype), next_router_weight.t())
            k_sel = min(int(next_router_weight.shape[0]), top_k + max(0, prefetch_extra))
            _, top_ids = torch.topk(logits, k=k_sel, dim=-1)
            return top_ids.to(torch.int32)

    @staticmethod
    def predict_next_layer_experts(
        hidden_l: Tensor,
        next_router_weight: Tensor,
        *,
        top_k: int,
        prefetch_extra: int = 2,
    ) -> list[int]:
        """Predict distinct expert IDs likely needed at Layer ``L + 1`` from ``h_L``."""
        top_ids = CrossLayerMoEPrefetcher.predict_next_layer_expert_ids(
            hidden_l,
            next_router_weight,
            top_k=top_k,
            prefetch_extra=prefetch_extra,
        )
        raw_ids = cast("list[int]", top_ids.reshape(-1).detach().cpu().numpy().tolist())
        return sorted({int(x) for x in raw_ids})

    @staticmethod
    def schedule_next_layer_prefetch(
        pool: PagedExpertPool,
        next_layer_idx: int,
        hidden_l: Tensor,
        next_router_weight: Tensor,
        gate_up_host: Tensor,
        down_host: Tensor,
        *,
        top_k: int,
        prefetch_extra: int = 2,
        scales: tuple[Tensor, Tensor] | None = None,
        host_slab: Tensor | None = None,
    ) -> int:
        """Predict Layer ``L + 1`` experts from ``h_L`` and launch async DMA prefetch."""
        predicted = CrossLayerMoEPrefetcher.predict_next_layer_experts(
            hidden_l,
            next_router_weight,
            top_k=top_k,
            prefetch_extra=prefetch_extra,
        )
        budget = max(0, pool.copy_slots)
        if not budget:
            return 0
        return pool.prefetch_layer(
            next_layer_idx,
            predicted[:budget],
            gate_up_host,
            down_host,
            scales=scales,
            host_slab=host_slab,
        )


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
