"""Dense feed-forward blocks: the plain MLP and the gated MLP."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import nn
from torch.nn import functional

from ayaka.layers.activation import GELU, GELUAndMul, SiLUAndMul
from ayaka.layers.linear import Linear
from ayaka.layers.quantization.method import UNQUANTIZED
from ayaka.memory.cpu_simd import cpu_bf16_gemv, has_native_cpu_simd
from ayaka.utils.torch_memory import empty_host_tensor
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Callable

    from ayaka.layers.quantization.method import QuantMethod
    from ayaka.ops.backend import OpsBackend

__all__ = ["MLP", "GatedActivation", "GatedMLP", "SplitGatedMLP"]

type GatedActivation = Literal["silu", "gelu", "gelu_tanh"]
"""The activations a :class:`GatedMLP` can gate with."""


class MLP(nn.Module):
    """``down_proj(gelu(up_proj(x)))``: the feed-forward block of GPT-2.

    Args:
        hidden_size: Width of the input and the output.
        intermediate_size: Width between the two projections.
        bias: Whether both projections have a bias.
        tanh: Use the tanh approximation of GELU (GPT-2's ``gelu_new``).
        ops: The backend whose ops do the work.
        dtype: Compute dtype of the parameters.
        device: Where the parameters live.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        bias: bool = True,
        tanh: bool,
        ops: OpsBackend,
        dtype: torch.dtype,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.up_proj = Linear(
            hidden_size, intermediate_size, bias=bias, ops=ops, dtype=dtype, device=device
        )
        self.act = GELU(tanh=tanh, ops=ops)
        self.down_proj = Linear(
            intermediate_size, hidden_size, bias=bias, ops=ops, dtype=dtype, device=device
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``[..., hidden_size]`` to ``[..., hidden_size]``."""
        return self.down_proj(self.act(self.up_proj(x)))


class GatedMLP(nn.Module):
    """``down_proj(act(gate) * up)``: the feed-forward block of Llama-style models.

    The gate and up projections are one :class:`Linear`, ``gate_up_proj``, whose
    output rows are the gate rows followed by the up rows. That is the packing
    the ``*_and_mul`` ops take, and it makes the first projection one matrix
    product. A checkpoint that stores the two separately is concatenated, gate
    first, when it is loaded.

    Args:
        hidden_size: Width of the input and the output.
        intermediate_size: Width of the gate and of the up projection.
        activation: ``"silu"``, or ``"gelu"`` (exact) or ``"gelu_tanh"`` for the gate.
        bias: Whether the projections have a bias.
        ops: The backend whose ops do the work.
        dtype: Compute dtype of the parameters.
        device: Where the parameters live.
        quant: How both projections store and multiply their weights; ``None`` for the
            compute dtype.

    Raises:
        ValueError: If ``activation`` is not one of the names above.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        activation: GatedActivation = "silu",
        bias: bool = False,
        ops: OpsBackend,
        dtype: torch.dtype,
        device: torch.device | str | None = None,
        quant: QuantMethod | None = None,
        down_quant: QuantMethod | None = None,
    ) -> None:
        super().__init__()
        self.activation: GatedActivation = activation
        self.gate_up_proj = Linear(
            hidden_size,
            2 * intermediate_size,
            bias=bias,
            ops=ops,
            dtype=dtype,
            device=device,
            quant=quant,
        )
        self.act: nn.Module
        match activation:
            case "silu":
                self.act = SiLUAndMul(ops=ops)
            case "gelu" | "gelu_tanh":
                self.act = GELUAndMul(tanh=activation == "gelu_tanh", ops=ops)
            case _:
                raise ValueError(
                    f"activation must be 'silu', 'gelu' or 'gelu_tanh', got {activation!r}"
                )
        self.down_proj = Linear(
            intermediate_size,
            hidden_size,
            bias=bias,
            ops=ops,
            dtype=dtype,
            device=device,
            quant=down_quant if down_quant is not None else quant,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``[..., hidden_size]`` to ``[..., hidden_size]``."""
        return self.down_proj(self.act(self.gate_up_proj(x)))

    def forward_split(self, x: torch.Tensor, first_channels: int) -> torch.Tensor:
        """Evaluate two disjoint channel ranges and add the output bias once.

        The split is in intermediate channels. Both halves of the packed gate
        and up projection must use the same interval. The two outer boundaries
        use the original forward path. Interior splits require dense weights.
        """
        width = self.down_proj.in_features
        require_int(first_channels, "first_channels", minimum=0)
        if first_channels > width:
            raise ValueError("first_channels exceeds the intermediate width")
        if first_channels in (0, width):
            return self.forward(x)
        if self.gate_up_proj.method is not UNQUANTIZED or self.down_proj.method is not UNQUANTIZED:
            raise ValueError("splitting requires unquantized projections")

        def project(start: int, stop: int) -> torch.Tensor:
            gate = self.gate_up_proj
            bias = gate.bias
            gated = functional.linear(
                x, gate.weight[start:stop], None if bias is None else bias[start:stop]
            )
            up = functional.linear(
                x,
                gate.weight[width + start : width + stop],
                None if bias is None else bias[width + start : width + stop],
            )
            activated = self.act(torch.cat((gated, up), dim=-1))
            return functional.linear(activated, self.down_proj.weight[:, start:stop])

        result = project(0, first_channels) + project(first_channels, width)
        bias = self.down_proj.bias
        return result if bias is None else result + bias


def _apply_gated_activation(
    gate: torch.Tensor, up: torch.Tensor, activation: GatedActivation
) -> torch.Tensor:
    match activation:
        case "silu":
            return functional.silu(gate) * up
        case "gelu":
            return functional.gelu(gate, approximate="none") * up
        case "gelu_tanh":
            return functional.gelu(gate, approximate="tanh") * up


class SplitGatedMLP(nn.Module):
    """Channel-split :class:`GatedMLP` with VRAM-resident hot channels and pinned-host cold
    channels overlapped via double-buffered async DMA or Roofline host-CPU compute.

    Algebraically exact: partitioning ``intermediate_size = vram_channels + host_channels``
    computes::

        y = down_vram(act(gate_vram(x)) * up_vram(x))
          + down_host(act(gate_host(x)) * up_host(x))

    When running on CUDA, chunk 0 of the spilled host slice begins H2D DMA on a dedicated
    transfer stream *while* the GPU computes ``vram_mlp(x)``, and subsequent chunks overlap
    double-buffered H2D with GPU matmuls. At low batch sizes (when ``route_host_compute`` returns
    True or ``rows <= host_compute_max_rows``), the host slice executes directly on CPU RAM so
    only ``[rows, hidden]`` activations cross PCIe.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        vram_channels: int,
        activation: GatedActivation = "silu",
        ops: OpsBackend,
        dtype: torch.dtype,
        device: torch.device | str | None = None,
        quant: QuantMethod | None = None,
        down_quant: QuantMethod | None = None,
        stream_chunks: int = 2,
        host_compute_max_rows: int = 0,
        route_host_compute: Callable[[int, int], bool] | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = require_int(hidden_size, "hidden_size", minimum=1)
        self.intermediate_size = require_int(intermediate_size, "intermediate_size", minimum=1)
        self.vram_channels = require_int(vram_channels, "vram_channels", minimum=0)
        if self.vram_channels > self.intermediate_size:
            raise ValueError(
                f"vram_channels ({self.vram_channels}) exceeds "
                f"intermediate_size ({self.intermediate_size})"
            )
        self.host_channels = self.intermediate_size - self.vram_channels
        self.activation: GatedActivation = activation
        self.stream_chunks = require_int(stream_chunks, "stream_chunks", minimum=1)
        self.host_compute_max_rows = require_int(
            host_compute_max_rows, "host_compute_max_rows", minimum=0
        )
        self._route_host_compute = route_host_compute
        self._device = torch.device(device) if device is not None else torch.device("cpu")
        self._dtype = dtype
        resolved_quant = quant if quant is not None else UNQUANTIZED
        resolved_down_quant = down_quant if down_quant is not None else resolved_quant
        if resolved_quant is not UNQUANTIZED or resolved_down_quant is not UNQUANTIZED:
            raise ValueError("SplitGatedMLP requires unquantized projections")

        self.vram_mlp: GatedMLP | None = (
            GatedMLP(
                hidden_size,
                self.vram_channels,
                activation=activation,
                bias=False,
                ops=ops,
                dtype=dtype,
                device=self._device,
                quant=quant,
                down_quant=down_quant,
            )
            if self.vram_channels > 0
            else None
        )

        # Pinned-host tensors for the spilled [host_channels] partition:
        #   host_gate: [host_channels, hidden_size]
        #   host_up:   [host_channels, hidden_size]
        #   host_down: [hidden_size, host_channels]
        if self.host_channels > 0:
            hg, _ = empty_host_tensor(
                (self.host_channels, hidden_size), dtype, pinned=True, allow_pageable=True
            )
            hu, _ = empty_host_tensor(
                (self.host_channels, hidden_size), dtype, pinned=True, allow_pageable=True
            )
            hd, _ = empty_host_tensor(
                (hidden_size, self.host_channels), dtype, pinned=True, allow_pageable=True
            )
            self.host_gate: nn.Parameter | None = nn.Parameter(hg, requires_grad=False)
            self.host_up: nn.Parameter | None = nn.Parameter(hu, requires_grad=False)
            self.host_down: nn.Parameter | None = nn.Parameter(hd, requires_grad=False)
        else:
            self.host_gate = None
            self.host_up = None
            self.host_down = None

        self._chunk_bounds: tuple[tuple[int, int], ...] = self._build_chunks()
        self._max_chunk = max((hi - lo for lo, hi in self._chunk_bounds), default=0)

        # Preallocated double-buffered GPU staging buffers for zero-alloc overlapped PCIe streaming.
        self._dma_stream: Any = (
            torch.cuda.Stream(device=self._device)
            if (self._device.type == "cuda" and self.host_channels > 0)
            else None
        )
        self._stage_gate: tuple[torch.Tensor, ...] = ()
        self._stage_up: tuple[torch.Tensor, ...] = ()
        self._stage_down: tuple[torch.Tensor, ...] = ()
        if self._device.type == "cuda" and self._max_chunk > 0:
            nbuf = min(2, len(self._chunk_bounds))
            self._stage_gate = tuple(
                torch.empty((self._max_chunk, hidden_size), dtype=dtype, device=self._device)
                for _ in range(nbuf)
            )
            self._stage_up = tuple(
                torch.empty((self._max_chunk, hidden_size), dtype=dtype, device=self._device)
                for _ in range(nbuf)
            )
            self._stage_down = tuple(
                torch.empty((hidden_size, self._max_chunk), dtype=dtype, device=self._device)
                for _ in range(nbuf)
            )

        self.host_compute_steps = 0
        self.stream_steps = 0

    def _build_chunks(self) -> tuple[tuple[int, int], ...]:
        if self.host_channels == 0:
            return ()
        n = min(self.stream_chunks, self.host_channels)
        base, rem = divmod(self.host_channels, n)
        bounds: list[tuple[int, int]] = []
        cursor = 0
        for idx in range(n):
            width = base + (1 if idx < rem else 0)
            bounds.append((cursor, cursor + width))
            cursor += width
        return tuple(bounds)

    @property
    def host_weight_bytes(self) -> int:
        if self.host_gate is None or self.host_up is None or self.host_down is None:
            return 0
        return int(self.host_gate.nbytes + self.host_up.nbytes + self.host_down.nbytes)

    @classmethod
    def from_gated_mlp(
        cls,
        mlp: GatedMLP,
        *,
        vram_channels: int,
        ops: OpsBackend,
        activation: GatedActivation | None = None,
        stream_chunks: int = 2,
        host_compute_max_rows: int = 0,
        route_host_compute: Callable[[int, int], bool] | None = None,
        device: torch.device | str | None = None,
    ) -> SplitGatedMLP:
        """Split a loaded dense :class:`GatedMLP` cleanly into VRAM + pinned-host partitions."""
        if mlp.gate_up_proj.bias is not None or mlp.down_proj.bias is not None:
            raise ValueError("SplitGatedMLP requires bias-free GatedMLP projections")
        if mlp.gate_up_proj.method is not UNQUANTIZED or mlp.down_proj.method is not UNQUANTIZED:
            raise ValueError("SplitGatedMLP requires unquantized GatedMLP projections")
        gu_w = mlp.gate_up_proj.weight
        dn_w = mlp.down_proj.weight
        hidden_size = mlp.gate_up_proj.in_features
        intermediate_size = mlp.down_proj.in_features
        resolved_act = activation if activation is not None else mlp.activation
        split = cls(
            hidden_size,
            intermediate_size,
            vram_channels=vram_channels,
            activation=resolved_act,
            ops=ops,
            dtype=gu_w.dtype,
            device=gu_w.device if device is None else device,
            stream_chunks=stream_chunks,
            host_compute_max_rows=host_compute_max_rows,
            route_host_compute=route_host_compute,
        )
        gate_w = gu_w[:intermediate_size]
        up_w = gu_w[intermediate_size:]
        with torch.no_grad():
            if split.vram_mlp is not None and vram_channels > 0:
                split.vram_mlp.gate_up_proj.weight[:vram_channels].copy_(gate_w[:vram_channels])
                split.vram_mlp.gate_up_proj.weight[vram_channels:].copy_(up_w[:vram_channels])
                split.vram_mlp.down_proj.weight.copy_(dn_w[:, :vram_channels])
            if (
                split.host_gate is not None
                and split.host_up is not None
                and split.host_down is not None
            ):
                split.host_gate.copy_(gate_w[vram_channels:].cpu())
                split.host_up.copy_(up_w[vram_channels:].cpu())
                split.host_down.copy_(dn_w[:, vram_channels:].cpu())
        return split

    def _use_host_compute(self, num_rows: int) -> bool:
        if self._route_host_compute is not None:
            return bool(self._route_host_compute(num_rows, self.host_weight_bytes))
        return self.host_compute_max_rows > 0 and num_rows <= self.host_compute_max_rows

    def _compute_host_slice_cpu(self, rows: torch.Tensor) -> torch.Tensor:
        if self.host_gate is None or self.host_up is None or self.host_down is None:
            return torch.zeros_like(rows, dtype=torch.float32)
        x_cpu = rows.detach().to("cpu", non_blocking=False)
        if (
            self.host_gate.dtype == torch.bfloat16
            and self.host_up.dtype == torch.bfloat16
            and self.host_down.dtype == torch.bfloat16
            and has_native_cpu_simd()
        ):
            # Wave P3: Zero-copy AVX-512/AVX2 BF16 GEMV directly from pinned host RAM
            g = cpu_bf16_gemv(x_cpu, self.host_gate)
            u = cpu_bf16_gemv(x_cpu, self.host_up)
            act = _apply_gated_activation(g, u, self.activation)
            out_cpu = cpu_bf16_gemv(act, self.host_down)
        else:
            use_f32 = x_cpu.dtype in (torch.float16, torch.bfloat16)
            xh = x_cpu.float() if use_f32 else x_cpu
            wg = self.host_gate.float() if use_f32 else self.host_gate
            wu = self.host_up.float() if use_f32 else self.host_up
            wd = self.host_down.float() if use_f32 else self.host_down
            g = functional.linear(xh, wg)
            u = functional.linear(xh, wu)
            act = _apply_gated_activation(g, u, self.activation)
            out_cpu = functional.linear(act, wd)
        self.host_compute_steps += 1
        return out_cpu.to(device=rows.device, dtype=torch.float32, non_blocking=True)

    def _stream_host_slice_gpu(
        self, rows: torch.Tensor, vram_partial: torch.Tensor | None
    ) -> torch.Tensor:
        if self.host_gate is None or self.host_up is None or self.host_down is None:
            return (
                vram_partial.float()
                if vram_partial is not None
                else torch.zeros_like(rows, dtype=torch.float32)
            )
        host_gate = self.host_gate
        host_up = self.host_up
        host_down = self.host_down
        self.stream_steps += 1
        if self._device.type != "cuda" or self._dma_stream is None:
            acc = (
                vram_partial.float()
                if vram_partial is not None
                else torch.zeros_like(rows, dtype=torch.float32)
            )
            g = functional.linear(rows, host_gate.to(rows.device))
            u = functional.linear(rows, host_up.to(rows.device))
            act = _apply_gated_activation(g, u, self.activation)
            return acc + functional.linear(act, host_down.to(rows.device)).float()

        # Double-buffered async H2D pipeline on dedicated DMA stream.
        compute_stream = torch.cuda.current_stream(self._device)
        dma_stream = self._dma_stream
        nbuf = len(self._stage_gate)
        ready_events = [torch.cuda.Event() for _ in range(nbuf)]
        done_events: list[Any] = [None] * nbuf

        def _enqueue_chunk(chunk_idx: int, slot: int) -> None:
            lo, hi = self._chunk_bounds[chunk_idx]
            w = hi - lo
            with torch.cuda.stream(dma_stream):
                if done_events[slot] is not None:
                    dma_stream.wait_event(done_events[slot])
                self._stage_gate[slot][:w].copy_(host_gate[lo:hi], non_blocking=True)
                self._stage_up[slot][:w].copy_(host_up[lo:hi], non_blocking=True)
                self._stage_down[slot][:, :w].copy_(host_down[:, lo:hi], non_blocking=True)
                ready_events[slot].record(dma_stream)

        # Prefetch chunk 0 before/during accumulation.
        _enqueue_chunk(0, 0)
        acc = (
            vram_partial.float()
            if vram_partial is not None
            else torch.zeros_like(rows, dtype=torch.float32)
        )
        num_chunks = len(self._chunk_bounds)
        for idx in range(num_chunks):
            slot = idx % nbuf
            if idx + 1 < num_chunks:
                _enqueue_chunk(idx + 1, (idx + 1) % nbuf)
            compute_stream.wait_event(ready_events[slot])
            lo, hi = self._chunk_bounds[idx]
            w = hi - lo
            g = functional.linear(rows, self._stage_gate[slot][:w])
            u = functional.linear(rows, self._stage_up[slot][:w])
            act = _apply_gated_activation(g, u, self.activation)
            acc = acc + functional.linear(act, self._stage_down[slot][:, :w]).float()
            ev_done = torch.cuda.Event()
            ev_done.record(compute_stream)
            done_events[slot] = ev_done
        return acc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``[..., hidden_size]`` to ``[..., hidden_size]`` across VRAM + pinned-host slices."""
        rows = x.reshape(-1, x.shape[-1])
        if self.host_channels == 0:
            if self.vram_mlp is None:
                return torch.zeros_like(x)
            return self.vram_mlp(rows).view(x.shape)

        if self._use_host_compute(int(rows.shape[0])):
            # Start GPU hot slice first, run cold slice on CPU in parallel, then sum!
            vram_out = self.vram_mlp(rows) if self.vram_mlp is not None else None
            host_out = self._compute_host_slice_cpu(rows)
            total = host_out if vram_out is None else (vram_out.float() + host_out)
            return total.to(x.dtype).view(x.shape)

        # Overlapped double-buffered PCIe streaming: kick off chunk 0 on DMA stream while
        # GPU computes vram_mlp(rows), then finish remaining host chunks.
        vram_out = self.vram_mlp(rows) if self.vram_mlp is not None else None
        total = self._stream_host_slice_gpu(rows, vram_out)
        return total.to(x.dtype).view(x.shape)
