"""The mixture-of-experts feed-forward block with fused or eager host-resident experts.

A router (``gate``, a :class:`~ayaka.layers.linear.Linear` with one output per expert) scores
each row; :meth:`~ayaka.ops.moe.MoeOps.route` keeps the ``top_k`` experts and their weights; and
:meth:`~ayaka.ops.moe.MoeOps.experts` sums the chosen SiLU-gated expert MLPs, weighted::

    weights, ids = route(gate(x), k)
    y = sum_j weights[j] * down[ids[j]] @ (silu(gate_e) * up_e)

The experts of a layer are two stacked tensors held as matrices, so that a checkpoint that
stores the experts one by one fills them by rows (``CausalLM.stored_parts``), like a fused
q/k/v: ``experts.gate_up_proj`` is ``[E * 2I, H]`` (expert ``e``'s gate rows, then its up rows)
and ``experts.down_proj`` is ``[E * H, I]``. The op sees them as ``[E, 2I, H]`` and
``[E, H, I]``, views of the same memory.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional

from ayaka.layers.linear import Linear
from ayaka.layers.quantization.lut3 import (
    LUT3_BLOCK_ELEMS,
    LUT3_WORDS_PER_BLOCK,
    quantize_lut3_weights,
)
from ayaka.layers.quantization.rht import block_rht
from ayaka.utils.torch_memory import empty_host_tensor

if TYPE_CHECKING:
    from ayaka.memory.expert_pool import ExpertPool, PagedExpertPool
    from ayaka.ops.backend import OpsBackend
    from ayaka.weights.quant import QuantFormat

__all__ = ["MoEBlock", "StackedExperts", "paged_experts", "paged_graph_rows"]


class StackedExperts(nn.Module):
    """The expert weights of one layer, stacked: ``gate_up_proj`` and ``down_proj``.

    Args:
        hidden_size: ``H``, the width of the stream.
        intermediate_size: ``I``, the width of one expert's gate and of its up projection.
        num_experts: ``E``.
        dtype: Compute dtype of the parameters.
        device: Where the parameters live.
        host: Allocate the matrices directly on CPU, using pinned memory when available.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        *,
        dtype: torch.dtype,
        device: torch.device | str | None = None,
        host: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts

        def matrix(rows: int, cols: int) -> nn.Parameter:
            if host:
                tensor, _ = empty_host_tensor((rows, cols), dtype, pinned=True, allow_pageable=True)
            else:
                tensor = torch.empty(rows, cols, dtype=dtype, device=device)
            return nn.Parameter(tensor, requires_grad=False)

        self.gate_up_proj = matrix(num_experts * 2 * intermediate_size, hidden_size)
        self.down_proj = matrix(num_experts * hidden_size, intermediate_size)
        self._lut3_format: QuantFormat | None = None

    @property
    def lut3_format(self) -> QuantFormat | None:
        """Active 3-bit LUT-3 / RHT-LUT3 quantization format, or ``None`` when unquantized."""
        return self._lut3_format

    def quantize_to_lut3(self, recipe: QuantFormat, *, refine_iters: int = 2) -> None:
        """Quantize stacked floating experts in place into packed 3-bit LUT-3 / RHT-LUT3."""
        if not recipe.is_lut3 or recipe.group_size is None:
            raise ValueError(f"expected a lut3 QuantFormat, got {recipe.name}")
        group_size = recipe.group_size
        rht_bs = recipe.rht_block_size
        rht_seed = recipe.rht_seed
        with torch.no_grad():
            gu_q, gu_s, codebook = quantize_lut3_weights(
                self.gate_up_proj.detach(),
                group_size=group_size,
                rht_block_size=rht_bs,
                rht_seed=rht_seed,
                refine_iters=refine_iters,
            )
            dn_q, dn_s, _ = quantize_lut3_weights(
                self.down_proj.detach(),
                group_size=group_size,
                rht_block_size=rht_bs,
                rht_seed=rht_seed,
                refine_iters=refine_iters,
            )
        self.gate_up_proj = nn.Parameter(gu_q, requires_grad=False)
        self.down_proj = nn.Parameter(dn_q, requires_grad=False)
        self.register_buffer("gate_up_scale", gu_s)
        self.register_buffer("down_scale", dn_s)
        self.register_buffer("lut3_codebook", codebook)
        self._lut3_format = recipe

    def stacked_lut3(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(gu_q, gu_s, dn_q, dn_s, codebook)`` reshaped with leading ``E`` dimension."""
        if self._lut3_format is None or self._lut3_format.group_size is None:
            raise RuntimeError("StackedExperts is not quantized as lut3")
        count, inner, hidden = self.num_experts, self.intermediate_size, self.hidden_size
        gs = self._lut3_format.group_size
        gu_words = (hidden // LUT3_BLOCK_ELEMS) * LUT3_WORDS_PER_BLOCK
        dn_words = (inner // LUT3_BLOCK_ELEMS) * LUT3_WORDS_PER_BLOCK
        gu_s = self.get_buffer("gate_up_scale").view(count, 2 * inner, hidden // gs)
        dn_s = self.get_buffer("down_scale").view(count, hidden, inner // gs)
        codebook = self.get_buffer("lut3_codebook")
        return (
            self.gate_up_proj.view(count, 2 * inner, gu_words),
            gu_s,
            self.down_proj.view(count, hidden, dn_words),
            dn_s,
            codebook,
        )

    def stacked(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``gate_up`` ``[E, 2I, H]`` and ``down`` ``[E, H, I]``: views, nothing is copied."""
        count, inner, hidden = self.num_experts, self.intermediate_size, self.hidden_size
        return (
            self.gate_up_proj.view(count, 2 * inner, hidden),
            self.down_proj.view(count, hidden, inner),
        )


class MoEBlock(nn.Module):
    """Top-k routed SiLU-gated experts, resident on the device by default.

    Args:
        hidden_size: Width of the input and the output.
        intermediate_size: Width of one expert's gate and up projections.
        num_experts: Experts in the layer.
        top_k: Experts each row is sent to.
        renormalize: Divide the ``top_k`` weights of a row by their sum
            (``norm_topk_prob``); otherwise they stay softmax probabilities over all experts.
        ops: The backend whose ``moe`` and ``linear`` ops do the work.
        dtype: Compute dtype of the parameters.
        device: Where the parameters live.
        expert_pool: Share device slots across layers with host-resident expert matrices.
            The router stays on the compute device. This mode requires eager execution.

    Raises:
        ValueError: If ``top_k`` is not between 1 and ``num_experts``.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        *,
        renormalize: bool,
        ops: OpsBackend,
        dtype: torch.dtype,
        device: torch.device | str | None = None,
        expert_pool: ExpertPool | PagedExpertPool | None = None,
        layer_id: int = 0,
    ) -> None:
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError(f"top_k must be between 1 and {num_experts}, got {top_k}")
        self.top_k = top_k
        self.renormalize = renormalize
        self.layer_id = layer_id
        self.gate = Linear(
            hidden_size, num_experts, bias=False, ops=ops, dtype=dtype, device=device
        )
        self._pool: ExpertPool | PagedExpertPool | None = expert_pool
        self._layer_key = object()
        if expert_pool is not None:
            if (
                expert_pool.hidden_size != hidden_size
                or expert_pool.intermediate_size != intermediate_size
                or expert_pool.gate_up.dtype != dtype
                or expert_pool.gate_up.device != self.gate.weight.device
            ):
                raise ValueError("expert pool layout must match the MoE block")
            # PyTorch leaves the hook argument untyped in its Module stub.
            self.register_load_state_dict_post_hook(self._invalidate)  # pyright: ignore[reportUnknownMemberType]
        self.experts = StackedExperts(
            hidden_size,
            intermediate_size,
            num_experts,
            dtype=dtype,
            device=device,
            host=expert_pool is not None,
        )
        self._moe = ops.moe
        self._linear = ops.linear

    @property
    def paged_pool(self) -> ExpertPool | PagedExpertPool | None:
        """The pool the experts are read from, or ``None`` when they stay on the device."""
        return self._pool

    def _invalidate(self, module: nn.Module, incompatible_keys: object) -> None:
        if self._pool is not None:
            self._pool.clear()

    def attach_paged_pool(self, pool: PagedExpertPool, *, layer_id: int) -> None:
        """Migrate resident expert weights to pinned host RAM and bind a shared paged pool."""
        if (
            pool.hidden_size != self.experts.hidden_size
            or pool.intermediate_size != self.experts.intermediate_size
            or pool.gate_up.dtype != self.experts.gate_up_proj.dtype
            or pool.gate_up.device != self.gate.weight.device
        ):
            raise ValueError("paged expert pool layout must match the MoE block")
        with torch.no_grad():
            if self.experts.gate_up_proj.device.type != "cpu":
                gu_host, _ = empty_host_tensor(
                    tuple(self.experts.gate_up_proj.shape),
                    self.experts.gate_up_proj.dtype,
                    pinned=True,
                    allow_pageable=True,
                )
                gu_host.copy_(self.experts.gate_up_proj.detach().cpu())
                self.experts.gate_up_proj = nn.Parameter(gu_host, requires_grad=False)
            if self.experts.down_proj.device.type != "cpu":
                dn_host, _ = empty_host_tensor(
                    tuple(self.experts.down_proj.shape),
                    self.experts.down_proj.dtype,
                    pinned=True,
                    allow_pageable=True,
                )
                dn_host.copy_(self.experts.down_proj.detach().cpu())
                self.experts.down_proj = nn.Parameter(dn_host, requires_grad=False)
        was_attached = self._pool is not None
        self._pool = pool
        self.layer_id = layer_id
        if not was_attached:
            self.register_load_state_dict_post_hook(self._invalidate)  # pyright: ignore[reportUnknownMemberType]

    def expert_scales(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Stacked ``[E, 2I//128, H//128]`` and ``[E, H//128, I//128]`` FP32 block scales if FP8."""
        if self.experts.gate_up_proj.dtype != torch.float8_e4m3fn:
            return None
        count = self.experts.num_experts
        gu, dn = self.experts.stacked()
        return (
            self.experts.get_buffer("gate_up_scale").view(count, gu.shape[1] // 128, -1),
            self.experts.get_buffer("down_scale").view(count, dn.shape[1] // 128, -1),
        )

    def _offload_paged(
        self,
        pool: PagedExpertPool,
        rows: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
    ) -> torch.Tensor:
        gate_up, down = self.experts.stacked()
        indexed_rows = grouped_rows = None
        if rows.is_cuda:
            from ayaka.ops.backends.triton.moe_grouped import grouped_fp8_moe_rows
            from ayaka.ops.backends.triton.moe_offload import triton_indexed_moe_rows

            indexed_rows, grouped_rows = triton_indexed_moe_rows, grouped_fp8_moe_rows
        if pool.graph_split is not None:
            return pool.dispatch_split(
                self.layer_id,
                rows,
                gate_up,
                down,
                weights,
                ids,
                self._moe.expert_rows,
                split=pool.graph_split,
                scales=self.expert_scales(),
                indexed_rows=indexed_rows,
            )
        # Inside CUDA Graph capture, execute 100% on-device through fixed-address slot_table!
        if rows.is_cuda and torch.cuda.is_current_stream_capturing() and not pool.fp8:
            slots = pool.lookup_slots_in_graph(self.layer_id, ids)
            num_rows, top_k = ids.shape
            each = self._moe.expert_rows(
                rows.repeat_interleave(top_k, dim=0),
                pool.gate_up,
                pool.down,
                slots.reshape(-1),
            )
            ordered = each.float().view(num_rows, top_k, rows.shape[1])
            return (ordered * weights.unsqueeze(-1)).sum(dim=1).to(rows.dtype)
        return pool.dispatch_exact(
            self.layer_id,
            rows,
            gate_up,
            down,
            weights,
            ids,
            self._moe.expert_rows,
            scales=self.expert_scales(),
            indexed_rows=indexed_rows,
            grouped_rows=grouped_rows,
        )

    def _offload(
        self, pool: ExpertPool, rows: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor
    ) -> torch.Tensor:
        gate_up, down = self.experts.stacked()
        each = rows.new_empty((ids.numel(), rows.shape[1]))
        for positions, slots in pool.batches(self._layer_key, gate_up, down, ids):
            # Bound the extra gather workspace even when many tokens route to one expert.
            chunk = min(pool.capacity, 32)
            for start in range(0, slots.numel(), chunk):
                indices = positions[start : start + chunk]
                values = self._moe.expert_rows(
                    rows[indices // self.top_k],
                    pool.gate_up,
                    pool.down,
                    slots[start : start + chunk],
                )
                each.index_copy_(0, indices, values)
        ordered = each.float().view(*ids.shape, rows.shape[1])
        return (ordered * weights.unsqueeze(-1)).sum(dim=1).to(rows.dtype)

    def _forward_lut3(
        self,
        rows: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
    ) -> torch.Tensor:
        recipe = self.experts.lut3_format
        if recipe is None or recipe.group_size is None:
            raise RuntimeError("MoEBlock._forward_lut3 called on non-lut3 experts")
        gu_q, gu_s, dn_q, dn_s, codebook = self.experts.stacked_lut3()
        if codebook.device != rows.device:
            codebook = codebook.to(device=rows.device)
        rht_bs = recipe.rht_block_size
        rht_seed = recipe.rht_seed
        gs = recipe.group_size
        inner = self.experts.intermediate_size
        hidden = self.experts.hidden_size
        num_rows, top_k = ids.shape
        x_in = block_rht(rows, block_size=rht_bs, seed=rht_seed) if rht_bs is not None else rows

        out_acc = torch.zeros((num_rows, hidden), dtype=torch.float32, device=rows.device)
        ids_cpu = ids.reshape(-1).detach().cpu()
        flat_ids = [int(ids_cpu[i].item()) for i in range(int(ids_cpu.shape[0]))]
        flat_w = weights.reshape(-1)
        by_expert: dict[int, list[int]] = {}
        for flat_pos, eid in enumerate(flat_ids):
            by_expert.setdefault(int(eid), []).append(flat_pos)

        for eid, route_positions in by_expert.items():
            pos_t = torch.tensor(route_positions, dtype=torch.long, device=rows.device)
            tok_t = pos_t // top_k
            sub_x = x_in.index_select(0, tok_t)
            h_buf = torch.empty((sub_x.shape[0], 2 * inner), dtype=rows.dtype, device=rows.device)
            gu_w_e = gu_q[eid].to(device=rows.device, non_blocking=True)
            gu_s_e = gu_s[eid].to(device=rows.device, non_blocking=True)
            self._linear.lut3_linear(sub_x, gu_w_e, gu_s_e, codebook, None, h_buf, group_size=gs)
            act = functional.silu(h_buf[..., :inner]) * h_buf[..., inner:]
            act_in = block_rht(act, block_size=rht_bs, seed=rht_seed) if rht_bs is not None else act
            y_buf = torch.empty((sub_x.shape[0], hidden), dtype=rows.dtype, device=rows.device)
            dn_w_e = dn_q[eid].to(device=rows.device, non_blocking=True)
            dn_s_e = dn_s[eid].to(device=rows.device, non_blocking=True)
            self._linear.lut3_linear(act_in, dn_w_e, dn_s_e, codebook, None, y_buf, group_size=gs)
            w_e = flat_w.index_select(0, pos_t).unsqueeze(-1)
            out_acc.index_add_(0, tok_t, y_buf.float() * w_e)
        return out_acc.to(rows.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``[..., hidden_size]`` to ``[..., hidden_size]``."""
        rows = x.reshape(-1, x.shape[-1])
        logits = self.gate(rows)
        weights = torch.empty(rows.shape[0], self.top_k, dtype=torch.float32, device=x.device)
        ids = torch.empty(rows.shape[0], self.top_k, dtype=torch.int32, device=x.device)
        self._moe.route(logits, weights, ids, renormalize=self.renormalize)
        if self.experts.lut3_format is not None:
            return self._forward_lut3(rows, weights, ids).view(x.shape)
        if self._pool is not None:
            from ayaka.memory.expert_pool import PagedExpertPool

            if isinstance(self._pool, PagedExpertPool):
                return self._offload_paged(self._pool, rows, weights, ids).view(x.shape)
            return self._offload(self._pool, rows, weights, ids).view(x.shape)
        gate_up, down = self.experts.stacked()
        out = torch.empty_like(rows)
        self._moe.experts(rows, gate_up, down, weights, ids, out)
        return out.view(x.shape)


def paged_experts(model: nn.Module) -> PagedExpertPool | None:
    """The pool that pages the experts of ``model``, or ``None`` when they stay on the device."""
    from ayaka.memory.expert_pool import PagedExpertPool

    for module in model.modules():
        if isinstance(module, MoEBlock) and isinstance(module.paged_pool, PagedExpertPool):
            return module.paged_pool
    return None


def paged_graph_rows(model: nn.Module) -> int | None:
    """The most rows a captured decode step of ``model`` may have, or ``None`` for no limit.

    With paged experts, the experts of every row of a layer must fit the pool together. ``0``
    means that no step can be captured: a cold expert may run on the CPU, or the kernel that
    reads FP8 experts in place is missing.
    """
    from ayaka.ops.backends.triton.moe_offload import indexed_moe_available

    pool = paged_experts(model)
    if pool is None:
        return None
    if pool.host_compute_max_rows > 0 or (pool.fp8 and not indexed_moe_available(pool.device)):
        return 0
    top_k = max(m.top_k for m in model.modules() if isinstance(m, MoEBlock))
    return pool.capacity // top_k
