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

from ayaka.layers.linear import Linear
from ayaka.utils.torch_memory import empty_host_tensor

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ayaka.memory.expert_pool import ExpertPool, PagedExpertPool
    from ayaka.ops.backend import OpsBackend

__all__ = [
    "MoEBlock",
    "StackedExperts",
    "link_expert_hints",
    "paged_experts",
    "paged_graph_rows",
]

_AUX_MOE_STREAMS: dict[torch.device, torch.cuda.Stream] = {}


def _aux_moe_stream(device: torch.device) -> torch.cuda.Stream:
    """Return a persistent per-device side stream for concurrent ``shared || routed`` MoE."""
    stream = _AUX_MOE_STREAMS.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _AUX_MOE_STREAMS[device] = stream
    return stream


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
        #: Whether paging packs these experts into page-locked RAM; the loader decides by the host.
        self.page_lock = True
        self._host_slab: torch.Tensor | None = None
        self._packed_views: tuple[torch.Tensor, torch.Tensor] | None = None
        self._packed_scales: tuple[torch.Tensor, torch.Tensor] | None = None

    @property
    def host_slab(self) -> torch.Tensor | None:
        """Contiguous pinned ``[E, slab_bytes]`` uint8 slab owning all experts and scales."""
        return self._host_slab

    @property
    def packed_scales(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """``[E, ...]`` FP32 block scale views inside :attr:`host_slab`, if FP8-packed."""
        return self._packed_scales

    def apply_packed_slab(
        self,
        slab: torch.Tensor,
        views: tuple[torch.Tensor, torch.Tensor],
        scales: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> None:
        """Bind a single pinned ``uint8`` host slab and release unpacked parameter storage."""
        self._host_slab = slab
        self._packed_views = views
        self._packed_scales = scales
        with torch.no_grad():
            was_pinned = self.gate_up_proj.is_pinned() or self.down_proj.is_pinned()
            gu_dtype = self.gate_up_proj.dtype
            dn_dtype = self.down_proj.dtype
            self.gate_up_proj = nn.Parameter(
                torch.empty(0, dtype=gu_dtype, device="cpu"), requires_grad=False
            )
            self.down_proj = nn.Parameter(
                torch.empty(0, dtype=dn_dtype, device="cpu"), requires_grad=False
            )
            if "gate_up_scale" in self._buffers:
                self.register_buffer(
                    "gate_up_scale", torch.empty(0, dtype=torch.float32, device="cpu")
                )
            if "down_scale" in self._buffers:
                self.register_buffer(
                    "down_scale", torch.empty(0, dtype=torch.float32, device="cpu")
                )
            if was_pinned:
                torch_c = getattr(torch, "_C", None)
                empty_host = getattr(torch_c, "_host_emptyCache", None)
                if callable(empty_host):
                    empty_host()

    def stacked(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``gate_up`` ``[E, 2I, H]`` and ``down`` ``[E, H, I]``: views, nothing is copied."""
        if self._packed_views is not None:
            return self._packed_views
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
        # The blocks of the next layers, nearest first; a tuple keeps them out of the module tree.
        self._hint_blocks: tuple[MoEBlock, ...] = ()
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
        self._fork_ev: torch.cuda.Event | None = None
        self._join_ev: torch.cuda.Event | None = None

    @property
    def paged_pool(self) -> ExpertPool | PagedExpertPool | None:
        """The pool the experts are read from, or ``None`` when they stay on the device."""
        return self._pool

    def set_hint_blocks(self, blocks: Sequence[MoEBlock]) -> None:
        """The blocks whose experts a captured step of this block hints, nearest layer first."""
        self._hint_blocks = tuple(blocks)

    def _invalidate(self, module: nn.Module, incompatible_keys: object) -> None:
        if self._pool is not None:
            self._pool.clear()

    def attach_paged_pool(
        self, pool: PagedExpertPool, *, layer_id: int, pin_host: bool = True
    ) -> None:
        """Migrate resident expert weights to host RAM and bind a shared paged pool.

        With ``pin_host`` the experts are packed into one page-locked slab, so a miss is a single
        device copy. Without it they stay pageable and the pool stages each miss through its ring.
        A pool with a source of its own takes nothing from the block.
        """
        if (
            pool.hidden_size != self.experts.hidden_size
            or pool.intermediate_size != self.experts.intermediate_size
            or (
                not (pool.has_source and pool.is_quantized)
                and pool.gate_up.dtype != self.experts.gate_up_proj.dtype
            )
            or pool.gate_up.device != self.gate.weight.device
        ):
            raise ValueError("paged expert pool layout must match the MoE block")
        if pool.has_source:
            # The pool's slots and its source own the experts; this block has none to move.
            self._pool = pool
            self.layer_id = layer_id
            return
        with torch.no_grad():
            if self.experts.gate_up_proj.device.type != "cpu":
                gu_host, _ = empty_host_tensor(
                    tuple(self.experts.gate_up_proj.shape),
                    self.experts.gate_up_proj.dtype,
                    pinned=pin_host,
                    allow_pageable=True,
                )
                gu_host.copy_(self.experts.gate_up_proj.detach().cpu())
                self.experts.gate_up_proj = nn.Parameter(gu_host, requires_grad=False)
            if self.experts.down_proj.device.type != "cpu":
                dn_host, _ = empty_host_tensor(
                    tuple(self.experts.down_proj.shape),
                    self.experts.down_proj.dtype,
                    pinned=pin_host,
                    allow_pageable=True,
                )
                dn_host.copy_(self.experts.down_proj.detach().cpu())
                self.experts.down_proj = nn.Parameter(dn_host, requires_grad=False)
        if (
            pin_host
            and pool.device.type == "cuda"
            and (
                self.experts.host_slab is None
                or tuple(self.experts.host_slab.shape)
                != (self.experts.num_experts, pool.slab_bytes)
            )
        ):
            gu_3d, dn_3d = self.experts.stacked()
            scales = self.expert_scales()
            slab, views, packed_scales = pool.pack_host_slab(gu_3d, dn_3d, scales=scales)
            self.experts.apply_packed_slab(slab, views, packed_scales)
        was_attached = self._pool is not None
        self._pool = pool
        self.layer_id = layer_id
        if not was_attached:
            self.register_load_state_dict_post_hook(self._invalidate)  # pyright: ignore[reportUnknownMemberType]

    def expert_scales(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Stacked ``[E, 2I//128, H//128]`` and ``[E, H//128, I//128]`` FP32 block scales if FP8."""
        if self._pool is not None and getattr(self._pool, "has_source", False):
            return None
        if self.experts.packed_scales is not None:
            return self.experts.packed_scales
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
        *,
        shared_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        combine_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        gate_up, down = self.experts.stacked()
        indexed_rows = grouped_rows = None
        if rows.is_cuda:
            from ayaka.ops.backends.triton.moe_grouped import grouped_fp8_moe_rows
            from ayaka.ops.backends.triton.moe_offload import triton_indexed_moe_rows

            indexed_rows, grouped_rows = triton_indexed_moe_rows, grouped_fp8_moe_rows
        host_slab = self.experts.host_slab
        if (
            pool.mono_capture is not None
            and rows.is_cuda
            and torch.cuda.is_current_stream_capturing()
        ):
            return pool.dispatch_monolithic(
                self.layer_id,
                rows,
                gate_up,
                down,
                weights,
                ids,
                self._moe.expert_rows,
                scales=self.expert_scales(),
                indexed_rows=indexed_rows,
                host_slab=host_slab,
                shared_fn=shared_fn,
                has_hints=bool(self._hint_blocks),
                combine_fn=combine_fn,
            )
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
                host_slab=host_slab,
                shared_fn=shared_fn,
                hint_fn=self._expert_hints if self._hint_blocks else None,
                combine_fn=combine_fn,
            )
        # Inside CUDA Graph capture, execute 100% on-device through fixed-address slot_table!
        if rows.is_cuda and torch.cuda.is_current_stream_capturing() and not pool.is_quantized:

            def _routed_in_graph() -> torch.Tensor:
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

            return self._run_with_shared_stream(
                rows, shared_fn, _routed_in_graph, combine_fn=combine_fn
            )

        def _routed_exact() -> torch.Tensor:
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
                host_slab=host_slab,
            )

        return self._run_with_shared_stream(rows, shared_fn, _routed_exact, combine_fn=combine_fn)

    def _run_with_shared_stream(
        self,
        rows: torch.Tensor,
        shared_fn: Callable[[torch.Tensor], torch.Tensor] | None,
        routed_fn: Callable[[], torch.Tensor],
        *,
        combine_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run ``shared_fn(rows)`` on an aux CUDA stream concurrently with ``routed_fn()``."""
        if shared_fn is None:
            return routed_fn()
        if not rows.is_cuda:
            out = routed_fn()
            shared_out = shared_fn(rows)
            return out + shared_out if combine_fn is None else combine_fn(out, shared_out)
        main_stream = torch.cuda.current_stream(rows.device)
        aux_stream = _aux_moe_stream(rows.device)
        if self._fork_ev is None or self._join_ev is None:
            self._fork_ev = torch.cuda.Event()
            self._join_ev = torch.cuda.Event()
        self._fork_ev.record(main_stream)
        aux_stream.wait_event(self._fork_ev)
        rows.record_stream(aux_stream)
        with torch.cuda.stream(aux_stream):
            shared_out = shared_fn(rows)
            self._join_ev.record(aux_stream)
        out = routed_fn()
        main_stream.wait_event(self._join_ev)
        shared_out.record_stream(main_stream)
        return out + shared_out if combine_fn is None else combine_fn(out, shared_out)

    def _expert_hints(self, rows: torch.Tensor) -> torch.Tensor:
        """The experts the routers of the next layers choose for the input of this one.

        A layer changes the hidden state little, so most of them are what those layers will ask for.
        """
        shape = (len(self._hint_blocks), rows.shape[0], self.top_k)
        ids = torch.empty(shape, dtype=torch.int32, device=rows.device)
        scratch = torch.empty(shape[1:], dtype=torch.float32, device=rows.device)
        for index, block in enumerate(self._hint_blocks):
            self._moe.route(block.gate(rows), scratch, ids[index], renormalize=False)
        return ids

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

    def forward(
        self,
        x: torch.Tensor,
        *,
        shared_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        combine_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Map ``[..., hidden_size]`` to ``[..., hidden_size]``.

        Args:
            x: The rows.
            shared_fn: What every row gets besides its experts, a function of ``[rows,
                hidden_size]``; its result is added. A captured step with paged experts computes
                it while the host stages the experts.
            combine_fn: Optional combiner ``(moe_out, shared_out) -> combined`` replacing the
                default ``moe_out + shared_out`` (e.g. fused post-combine residual + RMSNorm).
        """
        rows = x.reshape(-1, x.shape[-1])
        logits = self.gate(rows)
        weights = torch.empty(rows.shape[0], self.top_k, dtype=torch.float32, device=x.device)
        ids = torch.empty(rows.shape[0], self.top_k, dtype=torch.int32, device=x.device)
        self._moe.route(logits, weights, ids, renormalize=self.renormalize)
        if self._pool is not None:
            from ayaka.memory.expert_pool import PagedExpertPool

            if isinstance(self._pool, PagedExpertPool):
                return self._offload_paged(
                    self._pool, rows, weights, ids, shared_fn=shared_fn, combine_fn=combine_fn
                ).view(x.shape)
            pool = self._pool
            return self._run_with_shared_stream(
                rows,
                shared_fn,
                lambda: self._offload(pool, rows, weights, ids),
                combine_fn=combine_fn,
            ).view(x.shape)
        gate_up, down = self.experts.stacked()
        out = torch.empty_like(rows)
        self._moe.experts(rows, gate_up, down, weights, ids, out)
        if shared_fn is None:
            return out.view(x.shape)
        shared_out = shared_fn(rows)
        combined = out + shared_out if combine_fn is None else combine_fn(out, shared_out)
        return combined.view(x.shape)


def link_expert_hints(blocks: Sequence[MoEBlock], layers: int) -> None:
    """Let every block hint the experts of the ``layers`` blocks after it, ``0`` for no hints.

    Args:
        blocks: The blocks of one model in the order a step runs them.
        layers: How many blocks ahead a hint reaches.
    """
    for index, block in enumerate(blocks):
        block.set_hint_blocks(blocks[index + 1 : index + 1 + layers])


def paged_experts(model: nn.Module) -> PagedExpertPool | None:
    """The pool that pages the experts of ``model``, or ``None`` when they stay on the device."""
    from ayaka.memory.expert_pool import PagedExpertPool

    for module in model.modules():
        if isinstance(module, MoEBlock) and isinstance(module.paged_pool, PagedExpertPool):
            return module.paged_pool
    return None


def paged_graph_rows(model: nn.Module) -> int | None:
    """The most rows a captured decode step of ``model`` may have, or ``None`` for no limit.

    With paged experts, the experts of every row of a layer must fit the pool together, beside
    those that own their slot. ``0`` means that no step can be captured: a dense layer is copied
    to the device while the step runs, a cold expert may run on the CPU, or the kernel that reads
    FP8 experts in place is missing.
    """
    from ayaka.layers.ffn.streamed import StreamedGatedMLP
    from ayaka.ops.backends.cuda import kernels as cuda_kernels
    from ayaka.ops.backends.triton.moe_offload import indexed_moe_available

    if any(isinstance(module, StreamedGatedMLP) for module in model.modules()):
        return 0
    pool = paged_experts(model)
    if pool is None:
        return None
    if pool.host_compute_max_rows > 0:
        return 0
    if pool.is_quantized:
        has_indexed = cuda_kernels.is_available() or (
            pool.fp8 and indexed_moe_available(pool.device)
        )
        if not has_indexed:
            return 0
    top_k = max(m.top_k for m in model.modules() if isinstance(m, MoEBlock))
    return pool.copy_slots // top_k
