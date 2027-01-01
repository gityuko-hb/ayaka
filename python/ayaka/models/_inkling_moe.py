"""The routed experts of Inkling 2: sigmoid routing and softcapped SwiGLU over packed weights.

::

    s   = sigmoid(gate @ x)                         one score per expert, float32
    ids = top_k(s + bias)                           the bias chooses, it does not weigh
    w   = route_scale * s[ids] / sum(s[ids])
    y   = sum_j w[j] * down[ids[j]] @ act(gate_up[ids[j]] @ x)

    act(g, u) = softcap(g, 4) * sigmoid(g) * softcap(u, 25)      softcap(v, c) = c * tanh(v / c)

:class:`~ayaka.layers.ffn.moe.MoEBlock` differs in every line (softmax routing, SiLU, dense
experts), so this is a block of its own. The rows of ``gate_up`` stay interleaved as the checkpoint
stores them, gate then up for each inner unit.

The experts keep the checkpoint's precision, NVFP4 or MXFP8 per matrix. Only the experts a step
routes to are unpacked, one at a time (or a few, in the fixed-shape path), so the workspace is one
dense expert, whatever the model's size. The CUDA kernels multiply the packed weights themselves,
also those of experts that are paged or placed: a step copies every expert it needs into the cache
and computes all of them in one launch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, cast

import torch
from torch import nn
from torch.nn import functional

from ayaka.core.errors import ModelLoadError
from ayaka.memory.packed_experts import packed_bytes, piece_offsets
from ayaka.ops.backends.cuda import kernels as cuda_kernels
from ayaka.weights.modelopt import (
    MXFP8,
    NVFP4,
    check_mxfp8_scales,
    check_nvfp4_scales,
    dequantize_modelopt_nvfp4,
    dequantize_mxfp8,
)

if TYPE_CHECKING:
    from ayaka.configs.inkling import InklingConfig
    from ayaka.configs.model import ModelConfig
    from ayaka.memory.packed_experts import PackedExpertCache
    from ayaka.weights.quant import QuantFormat

__all__ = ["InklingExperts", "InklingMoE", "PackedMatrix"]

#: (row, expert) pairs the fixed-shape path unpacks at a time.
_GATHERED_PAIRS: Final = 4
#: Tokens a launch over cached experts takes: bounds its FP32 workspace ``[tokens * k, H]``.
_SLOT_TOKENS: Final = 256


class PackedMatrix(nn.Module):
    """One projection ``[rows, cols]`` of every expert of a layer, in the checkpoint's format.

    Parameters, all stacked over the experts: ``weight``; ``scale`` for a quantized format; and for
    NVFP4 ``amax`` and the shared ``denominator``.
    """

    def __init__(
        self,
        num_experts: int,
        rows: int,
        cols: int,
        fmt: QuantFormat | None,
        *,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ) -> None:
        super().__init__()
        self.format = fmt
        self.compute_dtype = dtype
        block = 1 if fmt is None or fmt.block is None else fmt.block[1]
        if cols % block:
            raise ModelLoadError(
                f"{cols} inputs per row are not a multiple of the {block}-element quantization "
                "blocks",
                context={"block": block, "inputs": cols},
            )

        def stacked(*shape: int, of: torch.dtype) -> nn.Parameter:
            return nn.Parameter(torch.empty(shape, dtype=of, device=device), requires_grad=False)

        if fmt is None:
            self.weight = stacked(num_experts, rows, cols, of=dtype)
        elif fmt == NVFP4:
            self.weight = stacked(num_experts, rows, cols // 2, of=torch.uint8)
            self.scale = stacked(num_experts, rows, cols // block, of=torch.float8_e4m3fn)
            self.amax = stacked(num_experts, of=torch.float32)
            self.denominator = stacked(1, of=torch.float32)
        elif fmt == MXFP8:
            self.weight = stacked(num_experts, rows, cols, of=torch.float8_e4m3fn)
            self.scale = stacked(num_experts, rows, cols // block, of=torch.uint8)
        else:
            raise ModelLoadError(f"Inkling 2 experts cannot be stored as {fmt.name}")

    def paged_tensors(self) -> tuple[nn.Parameter, ...]:
        """The tensors that move with an expert; the few floats of the outer scale never do."""
        return (self.weight,) if self.format is None else (self.weight, self.scale)

    def pieces(self, expert: int) -> tuple[torch.Tensor, ...]:
        """The stored tensors of one expert."""
        return tuple(tensor[expert] for tensor in self.paged_tensors())

    def unpack(self, pieces: tuple[torch.Tensor, ...], experts: int | torch.Tensor) -> torch.Tensor:
        """Dense weights in the compute dtype of ``pieces``, which belong to ``experts``."""
        if self.format is None:
            return pieces[0]
        weight, scale = pieces
        if self.format == MXFP8:
            return dequantize_mxfp8(weight, scale, dtype=self.compute_dtype)
        outer = self.amax[experts] / self.denominator[0]
        return dequantize_modelopt_nvfp4(weight, scale, outer, dtype=self.compute_dtype)

    def check(self, name: str) -> None:
        """Refuse scales no quantizer writes.

        Raises:
            ModelLoadError: Naming the tensor.
        """
        if self.format == NVFP4:
            if self.scale.is_meta:
                if not bool((torch.isfinite(self.denominator) & (self.denominator > 0)).all()):
                    raise ModelLoadError(
                        f"{name}: corrupt quantization: the outer scale denominator is not finite "
                        "and positive",
                        context={"parameter": name},
                    )
                if not bool((torch.isfinite(self.amax) & (self.amax >= 0)).all()):
                    raise ModelLoadError(
                        f"{name}: corrupt quantization: an expert's amax is negative or not finite",
                        context={"parameter": name},
                    )
                return
            check_nvfp4_scales(name, self.scale, self.amax, self.denominator)
        elif self.format == MXFP8:
            if self.scale.is_meta:
                return
            check_mxfp8_scales(name, self.scale)


class InklingExperts(nn.Module):
    """The experts of one decoder layer, and where their weights are read from."""

    def __init__(
        self,
        config: ModelConfig,
        inkling: InklingConfig,
        layer_id: int,
        formats: tuple[QuantFormat | None, QuantFormat | None],
        *,
        dtype: torch.dtype,
        device: torch.device | str | None,
        use_cuda_kernels: bool = False,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.gate_cap = inkling.gate_softcap
        self.up_cap = inkling.up_softcap
        self._use_cuda_kernels = use_cuda_kernels
        count, hidden, inner = config.num_experts, config.hidden_size, config.moe_intermediate_size
        self.gate_up = PackedMatrix(
            count, 2 * inner, hidden, formats[0], dtype=dtype, device=device
        )
        self.down = PackedMatrix(count, hidden, inner, formats[1], dtype=dtype, device=device)
        self._piece_specs: tuple[tuple[tuple[int, ...], torch.dtype], ...] = tuple(
            (tuple(int(d) for d in p.shape[1:]), p.dtype)
            for p in (*self.gate_up.paged_tensors(), *self.down.paged_tensors())
        )
        self._piece_offsets, self._slot_bytes = piece_offsets(self._piece_specs)
        self._cache: PackedExpertCache | None = None

    @property
    def cache(self) -> PackedExpertCache | None:
        """The device slots the experts are read through, or ``None`` when they are resident."""
        return self._cache

    def attach_cache(self, cache: PackedExpertCache) -> None:
        """Read the experts, which are in host RAM, through ``cache``."""
        self._cache = cache

    def paged_tensors(self) -> tuple[nn.Parameter, ...]:
        """Every tensor that stays in host RAM when the experts are paged."""
        return (*self.gate_up.paged_tensors(), *self.down.paged_tensors())

    def expert_bytes(self) -> int:
        """Bytes of a device slot that holds one expert of this layer."""
        return packed_bytes((*self.gate_up.pieces(0), *self.down.pieces(0)))

    def _can_use_cuda_moe(self, x: torch.Tensor) -> bool:
        return (
            self._use_cuda_kernels
            and x.is_cuda
            and self.gate_up.format is not None
            and self.gate_up.format == self.down.format
            and self.gate_up.format in (NVFP4, MXFP8)
            and cuda_kernels.has_inkling_moe()
        )

    def _cuda_moe(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        if self.gate_up.format == NVFP4:
            return cuda_kernels.nvfp4_inkling_moe(
                x,
                self.gate_up.weight,
                self.gate_up.scale,
                self.gate_up.amax,
                self.gate_up.denominator,
                self.down.weight,
                self.down.scale,
                self.down.amax,
                self.down.denominator,
                ids,
                weights,
                gate_cap=self.gate_cap,
                up_cap=self.up_cap,
            )
        return cuda_kernels.mxfp8_inkling_moe(
            x,
            self.gate_up.weight,
            self.gate_up.scale,
            self.down.weight,
            self.down.scale,
            ids,
            weights,
            gate_cap=self.gate_cap,
            up_cap=self.up_cap,
        )

    def _cuda_single_expert(
        self,
        x_rows: torch.Tensor,
        stored: tuple[torch.Tensor, ...],
        expert: int,
        factors: torch.Tensor,
    ) -> torch.Tensor:
        split = len(self.gate_up.paged_tensors())
        gu_w, gu_s = stored[:split]
        dn_w, dn_s = stored[split:]
        zeros = torch.zeros((x_rows.shape[0], 1), dtype=torch.int32, device=x_rows.device)
        rw = factors[:, None]
        if self.gate_up.format == NVFP4:
            return cuda_kernels.nvfp4_inkling_moe(
                x_rows,
                gu_w.unsqueeze(0),
                gu_s.unsqueeze(0),
                self.gate_up.amax[expert : expert + 1],
                self.gate_up.denominator,
                dn_w.unsqueeze(0),
                dn_s.unsqueeze(0),
                self.down.amax[expert : expert + 1],
                self.down.denominator,
                zeros,
                rw,
                gate_cap=self.gate_cap,
                up_cap=self.up_cap,
            )
        return cuda_kernels.mxfp8_inkling_moe(
            x_rows,
            gu_w.unsqueeze(0),
            gu_s.unsqueeze(0),
            dn_w.unsqueeze(0),
            dn_s.unsqueeze(0),
            zeros,
            rw,
            gate_cap=self.gate_cap,
            up_cap=self.up_cap,
        )

    def forward(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Weighted sum over the experts ``ids`` ``[N, k]`` of every row of ``x`` ``[N, H]``."""
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            if self._cache is not None:
                raise ModelLoadError("paged Inkling 2 experts cannot run inside a CUDA graph")
            if self._can_use_cuda_moe(x):
                return self._cuda_moe(x, ids, weights)
            return self.gathered(x, ids, weights)
        if self._cache is None and self._can_use_cuda_moe(x):
            return self._cuda_moe(x, ids, weights)
        inner = self.gate_up.weight.shape[1] // 2
        if (
            self._cache is not None
            and self._can_use_cuda_moe(x)
            and cuda_kernels.inkling_slots_fit(x, inner)
        ):
            tiles = [slice(at, at + _SLOT_TOKENS) for at in range(0, len(x), _SLOT_TOKENS)]
            parts = [
                self._from_slots(self._cache, x[rows], ids[rows], weights[rows], inner)
                for rows in tiles
            ]
            return parts[0] if len(parts) == 1 else torch.cat([x[:0], *parts])
        return self._grouped(x, ids, weights)

    def _from_slots(
        self,
        cache: PackedExpertCache,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        inner: int,
    ) -> torch.Tensor:
        """Put every expert of the step into the cache, then compute them in one launch.

        The host has to know the experts to copy them, so this waits once for ``ids``.
        """
        routes = ids.reshape(-1).cpu().long()
        needed = cast("list[int]", routes.unique().tolist())  # pyright: ignore[reportUnknownMemberType]
        gate_up, down = self.gate_up, self.down
        with cache.staged(self.layer_id, needed, self._slot_bytes) as batches:
            return cuda_kernels.inkling_moe_slots(
                x,
                routes,
                weights,
                [
                    {
                        expert: [address + offset for offset in self._piece_offsets]
                        for expert, address in batch.addresses.items()
                    }
                    for batch in batches
                ],
                (gate_up.amax, gate_up.denominator, down.amax, down.denominator)
                if gate_up.format == NVFP4
                else (),
                inner=inner,
                gate_cap=self.gate_cap,
                up_cap=self.up_cap,
                fill=lambda index: cache.fill(self.layer_id, batches[index], self._pieces),
            )

    def _pieces(self, expert: int) -> tuple[torch.Tensor, ...]:
        return (*self.gate_up.pieces(expert), *self.down.pieces(expert))

    def gathered(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Every (row, expert) pair unpacks its own weights: fixed shapes, no host read."""
        rows, top_k = ids.shape
        inputs = x.repeat_interleave(top_k, dim=0)[:, None, :]
        chosen = ids.reshape(-1).long()
        parts: list[torch.Tensor] = []
        for first in range(0, rows * top_k, _GATHERED_PAIRS):
            pairs = slice(first, first + _GATHERED_PAIRS)
            pick = chosen[pairs]
            pieces = tuple(tensor[pick] for tensor in self.gate_up.paged_tensors())
            hidden = torch.bmm(inputs[pairs], self.gate_up.unpack(pieces, pick).transpose(1, 2))
            pieces = tuple(tensor[pick] for tensor in self.down.paged_tensors())
            down = self.down.unpack(pieces, pick).transpose(1, 2)
            parts.append(torch.bmm(self._activate(hidden), down).squeeze(1))
        each = torch.cat(parts).float().view(rows, top_k, -1)
        return (each * weights[..., None]).sum(dim=1).to(x.dtype)

    def _grouped(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Every expert in use is unpacked once and multiplies all of its rows."""
        top_k = ids.shape[1]
        flat = ids.reshape(-1).long()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=len(self.gate_up.weight))
        sizes = cast("list[int]", counts.tolist())  # pyright: ignore[reportUnknownMemberType]
        sources = order // top_k
        factors = weights.reshape(-1)[order]
        total = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        use_cuda_single = self._can_use_cuda_moe(x)
        start = 0
        for expert, size in enumerate(sizes):
            if not size:
                continue
            taken = sources[start : start + size]
            if self._cache is not None and self._cache.has_store:
                stored = self._cache.fetch_placed((self.layer_id, expert), self._piece_specs)
            else:
                stored = (*self.gate_up.pieces(expert), *self.down.pieces(expert))
                if self._cache is not None:
                    stored = self._cache.fetch((self.layer_id, expert), stored)
            if use_cuda_single:
                weighted = self._cuda_single_expert(
                    x[taken], stored, expert, factors[start : start + size]
                )
                total.index_add_(0, taken, weighted.float())
            else:
                split = len(self.gate_up.paged_tensors())
                hidden = functional.linear(x[taken], self.gate_up.unpack(stored[:split], expert))
                down = self.down.unpack(stored[split:], expert)
                each = functional.linear(self._activate(hidden), down)
                total.index_add_(0, taken, each * factors[start : start + size, None])
            start += size
        return total.to(x.dtype)

    def _activate(self, hidden: torch.Tensor) -> torch.Tensor:
        gate, up = hidden[..., ::2].float(), hidden[..., 1::2].float()
        capped = torch.tanh(gate / self.gate_cap) * self.gate_cap
        up = torch.tanh(up / self.up_cap) * self.up_cap
        return (capped * torch.sigmoid(gate) * up).to(hidden.dtype)


class InklingMoE(nn.Module):
    """Router and experts of one decoder layer; every loop pass calls the same module."""

    def __init__(
        self,
        config: ModelConfig,
        inkling: InklingConfig,
        layer_id: int,
        formats: tuple[QuantFormat | None, QuantFormat | None],
        *,
        dtype: torch.dtype,
        device: torch.device | str | None,
        use_cuda_kernels: bool = False,
    ) -> None:
        super().__init__()
        self.top_k = config.experts_per_token
        self.route_scale = inkling.route_scale
        self.gate_weight = nn.Parameter(
            torch.empty(config.num_experts, config.hidden_size, dtype=dtype, device=device),
            requires_grad=False,
        )
        self.gate_bias = nn.Parameter(
            torch.empty(config.num_experts, dtype=torch.float32, device=device),
            requires_grad=False,
        )
        self.experts = InklingExperts(
            config,
            inkling,
            layer_id,
            formats,
            dtype=dtype,
            device=device,
            use_cuda_kernels=use_cuda_kernels,
        )

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(logits [N, E], expert ids [N, k], weights [N, k])``; ties go to the lower id."""
        logits = functional.linear(x.float(), self.gate_weight.float())
        scores = torch.sigmoid(logits)
        order = torch.sort(scores + self.gate_bias, dim=-1, descending=True, stable=True).indices
        ids = order[:, : self.top_k]
        weights = scores.gather(1, ids)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, ids, weights * self.route_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``[N, H]`` to ``[N, H]``."""
        _, ids, weights = self.route(x)
        return self.experts(x, ids, weights)
