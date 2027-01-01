"""The parts of an Inkling 2 decoder layer: residual attention, messages, convolutions, attention.

Every row of a step is a token of some request, so tensors are ``[N, ...]`` and never padded. What a
layer remembers between steps belongs to one *run* of it (a cache id, see
:mod:`ayaka.configs.inkling`), not to the layer: the modules here hold weights only, and take the
run's caches as an :class:`InklingRun`.

A run's fixed-size state has two parts, both in the request's recurrent state slot:

* ``conv`` ``[slots, channels, taps - 1]``: the last inputs of its four short convolutions (keys,
  values, attention output, expert output), side by side along the channels;
* ``ring`` ``[slots, 2 * kv_heads, window, head_dim]``: the keys and values of a sliding-window
  layer. Full-attention layers keep theirs in the paged cache instead.

Convolutions, norms, residual attention and gates compute in float32 on inputs rounded to the
compute dtype, as the reference does; the states hold those inputs, so they lose nothing.

Written with torch operators, these small steps are most of the kernels a forward pass launches. On
a GPU with the ``cuda`` backend each is one fused kernel instead (``fused``, see
:func:`fused_layer_ops`); the torch form stays the reference, and runs where there is no kernel for
the case.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from torch.nn import functional

from ayaka.core.errors import EngineError
from ayaka.layers.linear import Linear
from ayaka.ops.backends.cuda import kernels as cuda_kernels
from ayaka.ops.relative_attention import WindowSpan

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayaka.configs.inkling import InklingConfig
    from ayaka.configs.model import ModelConfig
    from ayaka.layers.context import ForwardContext, StateCheckpointCapture
    from ayaka.ops.backend import OpsBackend

__all__ = [
    "InklingAttention",
    "InklingRun",
    "InklingStep",
    "MessageGate",
    "RMSScale",
    "ShortConv",
    "conv_channels",
    "fused_layer_ops",
    "residual_attention",
    "rms_normalize",
]

#: Epsilon of the norms without a weight inside the attention residuals; the checkpoint's
#: ``rms_norm_eps`` is for the others.
_RESIDUAL_EPS = 1e-6


def fused_layer_ops(ops: OpsBackend) -> bool:
    """Whether the small steps of a layer run as fused kernels: the ``cuda`` backend is in use and
    its library has them. Set ``AYAKA_INKLING_FUSED_LAYER_OPS=0`` to force the torch path."""
    if os.environ.get("AYAKA_INKLING_FUSED_LAYER_OPS") == "0":
        return False
    return "cuda" in ops.providers.values() and cuda_kernels.has_inkling_layer_ops()


def rms_normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    """``x / rms(x)`` over the last dimension, in float32."""
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def _clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Scale each float32 vector down to an L2 norm of ``threshold``; shorter ones stay."""
    norm = x.square().sum(-1, keepdim=True).sqrt()
    return x * torch.clamp(threshold / (norm + 1e-6), max=1.0)


def residual_attention(
    query: torch.Tensor, blocks: Sequence[torch.Tensor], *, fused: bool = False
) -> torch.Tensor:
    """Read the block states of the stream with learned queries.

    Args:
        query: ``[Q, H]``.
        blocks: The completed blocks and the current partial one, each ``[N, H]``.
        fused: Use the CUDA kernel when the rows are on a GPU.

    Returns:
        ``[N, Q, H]`` float32: for each query, the softmax-weighted sum of the normalized blocks.
    """
    if fused and query.is_cuda and len(blocks) <= cuda_kernels.INKLING_MAX_BLOCKS:
        mixed = cuda_kernels.inkling_residual_attention(query, blocks, eps=_RESIDUAL_EPS)
        return mixed.transpose(0, 1)
    states = rms_normalize(torch.stack(list(blocks), dim=1), _RESIDUAL_EPS)
    logits = torch.matmul(states, query.float().t()) * query.shape[-1] ** -0.5  # [N, blocks, Q]
    return torch.matmul(torch.softmax(logits, dim=1).transpose(1, 2), states)


class RMSScale(nn.Module):
    """RMS normalization with a gain: float32 inside, rounded to the dtype of the gain."""

    def __init__(
        self,
        width: int,
        eps: float,
        *,
        dtype: torch.dtype,
        device: torch.device | str | None,
        fused: bool = False,
    ) -> None:
        super().__init__()
        self.eps = eps
        self._fused = fused
        self.weight = nn.Parameter(
            torch.empty(width, dtype=dtype, device=device), requires_grad=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize ``[..., width]``."""
        weight = self.weight
        if self._fused and x.is_cuda and x.ndim == 2 and x.is_contiguous():
            return cuda_kernels.inkling_rms_norm(x, gain=weight, eps=self.eps, dtype=weight.dtype)
        return (weight * rms_normalize(x, self.eps)).to(weight.dtype)


class MessageGate(nn.Module):
    """Merge a message of the previous loop pass into a sublayer input.

    ``(1 - tanh(forget @ h)) * x + tanh(gain @ h) * message`` with the low-rank
    ``h = down @ [norm(x); norm(message)]``.
    """

    def __init__(
        self,
        hidden_size: int,
        rank: int,
        eps: float,
        *,
        dtype: torch.dtype,
        device: torch.device | str | None,
        fused: bool = False,
    ) -> None:
        super().__init__()
        self.eps = eps
        self._fused = fused

        def matrix(rows: int, cols: int) -> nn.Parameter:
            return nn.Parameter(
                torch.empty(rows, cols, dtype=dtype, device=device), requires_grad=False
            )

        self.down_weight = matrix(rank, 2 * hidden_size)
        self.gain_weight = matrix(hidden_size, rank)
        self.forget_weight = matrix(hidden_size, rank)

    def forward(self, x: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        """``[N, H]`` and ``[N, H]`` to ``[N, H]``, float32."""
        down = self.down_weight
        if self._fused and x.is_cuda:
            x, message = x.float().contiguous(), message.float().contiguous()
            both = cuda_kernels.inkling_rms_norm(x, message, eps=self.eps, dtype=down.dtype)
            low = functional.linear(both, down)
            return cuda_kernels.inkling_gate_merge(
                low, self.forget_weight, self.gain_weight, x, message
            )
        pair = torch.cat((rms_normalize(x, self.eps), rms_normalize(message, self.eps)), dim=-1)
        hidden = functional.linear(pair.to(down.dtype), down).float()
        forget = torch.tanh(functional.linear(hidden, self.forget_weight.float()))
        gain = torch.tanh(functional.linear(hidden, self.gain_weight.float()))
        return (1 - forget) * x.float() + gain * message.float()


@dataclass(frozen=True, slots=True, eq=False)
class InklingStep:
    """What every run of a forward pass shares, read from the context once.

    Attributes:
        context: The step's context.
        positions: ``[N]`` int64 position of each row.
        slots: ``[B]`` int64 state slot of each request.
        spans: The rows of each request of a prefill, or ``None`` for a decode step.
        capture: Where to leave state snapshots, or ``None``.
        row_slots: ``[N]`` int64 state slot of each row, if the step has no ``spans``.
        offsets: ``[N]`` int64 index of each row in its request's draft window, or ``None`` for any
            other step. Such a step leaves the convolution states as they are: it does not know yet
            which rows will be accepted.
        conv_slots: int32 state slot of each group of consecutive rows a convolution walks: a
            request of a prefill, a row of a decode step.
        conv_bounds: ``[groups + 1]`` int32 first row of each group, or ``None`` for one row each.
    """

    context: ForwardContext
    positions: torch.Tensor
    slots: torch.Tensor
    spans: tuple[WindowSpan, ...] | None
    capture: StateCheckpointCapture | None
    row_slots: torch.Tensor
    conv_slots: torch.Tensor
    conv_bounds: torch.Tensor | None = None
    offsets: torch.Tensor | None = None

    @classmethod
    def read(cls, context: ForwardContext) -> InklingStep:
        """Read the step from ``context``; a decode step reads nothing back from the device.

        Raises:
            EngineError: If the context has no recurrent-state metadata, or a draft window comes
                without a place to keep its convolution inputs.
        """
        linear = context.linear_attention
        if linear is None:
            raise EngineError("Inkling 2 needs ForwardContext.linear_attention for its state slots")
        positions = context.positions.long()
        slots = linear.state_slots.long()
        if linear.is_verify:
            if context.linear_verify is None:
                raise EngineError("Inkling 2 needs ForwardContext.linear_verify for draft windows")
            request = context.attention.request_of_row.long()
            row = torch.arange(positions.shape[0], device=positions.device)
            offsets = row - linear.cu_seqlens.long()[request]
            rows = slots[request]
            return cls(context, positions, slots, None, None, rows, rows.int(), offsets=offsets)
        if not linear.is_prefill:
            return cls(context, positions, slots, None, None, slots, slots.int())
        bounds, slot_ids = _host_ints(linear.cu_seqlens), _host_ints(slots)
        firsts = bounds[: len(slot_ids)]
        starts = _host_ints(positions[linear.cu_seqlens[:-1].long().clamp(max=len(positions) - 1)])
        spans = tuple(
            WindowSpan(slot, first, stop - first, start)
            for slot, first, stop, start in zip(slot_ids, firsts, bounds[1:], starts, strict=True)
        )
        groups = (slots.int(), linear.cu_seqlens[: len(slot_ids) + 1].int())
        return cls(context, positions, slots, spans, context.checkpoint_capture, slots, *groups)


@dataclass(frozen=True, slots=True, eq=False)
class InklingRun:
    """The caches of one run of a layer in one step."""

    step: InklingStep
    cache_id: int
    conv: torch.Tensor
    ring: torch.Tensor
    stash: torch.Tensor | None = None

    @classmethod
    def of(cls, step: InklingStep, cache_id: int, ops: OpsBackend) -> InklingRun:
        """The run that owns ``cache_id``, its state brought up to the last accepted token."""
        state = step.context.state_for(cache_id)
        verify = step.context.linear_verify
        if verify is not None:
            verify.flush_layer_commits(cache_id, ops.linear_attention, state, step.slots)
        # ``offsets`` is only set when there is such a view.
        keep = verify is not None and step.offsets is not None
        stash = verify.conv_inputs(cache_id) if keep and verify is not None else None
        return cls(step, cache_id, state.conv_state, state.ssm_state, stash)

    def snapshot(self, tails: Sequence[_ConvTail], ring: _RingUpdate | None) -> None:
        """Leave this run's state at every checkpoint boundary of the step.

        ``tails`` are the convolution inputs of the step in channel order; ``ring`` is the window
        before the step and the keys and values the step added.
        """
        capture, spans = self.step.capture, self.step.spans
        if capture is None or spans is None:
            return
        for index, (span, boundaries) in enumerate(zip(spans, capture.boundaries, strict=True)):
            for offset, digest in boundaries:
                conv = torch.zeros_like(self.conv[span.slot])
                for tail in tails:
                    piece = tail.padded[index][:, offset : offset + conv.shape[1]]
                    conv[tail.channels] = piece.to(conv.dtype)
                window = self.ring[span.slot]
                if ring is not None:
                    window = ring.before[index].clone()
                    ring.advance(window, index, offset)
                capture.snapshots[(self.cache_id, digest)] = (window.cpu(), conv.cpu())


@dataclass(frozen=True, slots=True, eq=False)
class _ConvTail:
    """Per request, ``[channels, taps - 1 + count]`` inputs of one convolution: past, then new."""

    channels: slice
    padded: list[torch.Tensor]


@dataclass(frozen=True, slots=True, eq=False)
class _RingUpdate:
    """The window of each request before a step, and what the step adds to it."""

    before: list[torch.Tensor]
    kv: torch.Tensor
    spans: tuple[WindowSpan, ...]
    ops: OpsBackend

    def advance(self, window: torch.Tensor, index: int, count: int) -> None:
        span = self.spans[index]
        added = self.kv[span.first : span.first + count]
        self.ops.relative_attention.advance_window(window, added, span.start)


def conv_channels(config: ModelConfig, inkling: InklingConfig) -> int:
    """Channels of the convolution state of a run: keys, values, attention output, MLP output."""
    kv_width = max(
        config.num_kv_heads * config.head_dim, inkling.local_num_kv_heads * inkling.local_head_dim
    )
    return 2 * kv_width + 2 * config.hidden_size


class ShortConv(nn.Module):
    """A depthwise causal convolution over the last few tokens, plus its input, rescaled.

    With ``y[t] = sum_lag w[lag] * x[t - lag]`` over ``K`` taps, the static form returns
    ``(y + x) / sqrt(K + 1)``. The dynamic form adds to each tap a weight per head, projected from
    the token's own hidden state, and divides by ``sqrt(2 * K + 1)``.

    Args:
        width: Channels.
        taps: ``K``.
        first_channel: Where its channels start in the state of a run.
        dynamic_heads: Heads of the dynamic form, or ``None`` for the static one.
        input_size: Width of the hidden state the dynamic taps are projected from.
        fused: Use the CUDA kernel when the rows are on a GPU.
    """

    def __init__(
        self,
        width: int,
        taps: int,
        first_channel: int,
        *,
        dynamic_heads: int | None = None,
        input_size: int = 0,
        dtype: torch.dtype,
        device: torch.device | str | None,
        fused: bool = False,
    ) -> None:
        super().__init__()
        self._fused = fused and taps in cuda_kernels.INKLING_TAPS
        self.taps = taps
        self.channels = slice(first_channel, first_channel + width)
        self.heads = dynamic_heads

        def parameter(*shape: int) -> nn.Parameter:
            return nn.Parameter(torch.empty(shape, dtype=dtype, device=device), requires_grad=False)

        if dynamic_heads is None:
            #: ``[C, 1, K]``, oldest tap first, as ``torch.nn.Conv1d`` orders them.
            self.weight = parameter(width, 1, taps)
        else:
            #: ``[K, C]``, the current token first.
            self.static_w = parameter(taps, width)
            self.weight_proj = parameter(dynamic_heads * taps, input_size)

    def forward(
        self, x: torch.Tensor, run: InklingRun, hidden: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, _ConvTail | None]:
        """Convolve ``[N, C]`` and advance the run's state.

        ``hidden`` ``[N, H]`` is what the dynamic taps are projected from. The second result is the
        inputs a checkpoint of the step needs, or ``None`` when it takes none.
        """
        divisor = self.taps + 1 if self.heads is None else 2 * self.taps + 1
        # A draft window keeps the state and a checkpoint needs the inputs: torch form.
        if self._fused and x.is_cuda and run.stash is None and run.step.capture is None:
            return self._fused_forward(x, run, hidden, 1 / math.sqrt(divisor)), None
        inputs = x.float()
        taps = self._taps(hidden)
        state = run.conv[:, self.channels]
        spans, slots = run.step.spans, run.step.slots
        tail: _ConvTail | None = None
        if run.stash is not None and run.step.offsets is not None:
            run.stash[: inputs.shape[0], self.channels] = x.to(run.stash.dtype)
            window = self._draft_windows(inputs, state, run.step.row_slots, run.step.offsets)
            out = (window * taps).sum(-1)
        elif spans is None:
            window = torch.cat((state[slots].float(), inputs[..., None]), dim=-1)  # [N, C, K]
            out = (window * taps).sum(-1)
            state.index_copy_(0, slots, window[..., 1:].to(state.dtype))
        else:
            out = torch.empty_like(inputs)
            padded: list[torch.Tensor] = []
            for slot, first, count, _ in spans:
                rows = slice(first, first + count)
                context = torch.cat((state[slot].float(), inputs[rows].t()), dim=-1)
                padded.append(context)
                if not count:
                    continue
                if self.heads is None:
                    weight = self.weight.float()
                    convolved = functional.conv1d(context[None], weight, groups=weight.shape[0])
                    out[rows] = convolved[0].t()
                else:
                    windows = context.unfold(-1, self.taps, 1).transpose(0, 1)
                    out[rows] = (windows * taps[rows]).sum(-1)
                state[slot] = context[:, count:].to(state.dtype)
            tail = _ConvTail(self.channels, padded) if run.step.capture is not None else None
        return ((out + inputs) / math.sqrt(divisor)).to(x.dtype), tail

    def _fused_forward(
        self, x: torch.Tensor, run: InklingRun, hidden: torch.Tensor | None, factor: float
    ) -> torch.Tensor:
        """The same in one kernel, which also advances the state."""
        taps, dynamic = self.weight[:, 0] if self.heads is None else self.static_w, None
        if self.heads is not None:
            dynamic = functional.linear(self._need(hidden), self.weight_proj)
        return cuda_kernels.inkling_short_conv(
            x,
            taps,
            dynamic,
            run.conv,
            run.step.conv_slots,
            run.step.conv_bounds,
            first_channel=self.channels.start,
            heads=self.heads or 1,
            num_taps=self.taps,
            factor=factor,
        )

    def _draft_windows(
        self, inputs: torch.Tensor, state: torch.Tensor, slots: torch.Tensor, offsets: torch.Tensor
    ) -> torch.Tensor:
        """``[N, C, K]``: the inputs each row of a draft window convolves, oldest first.

        They come from the rows before it in the window and, further back, from the state.
        """
        past, row = self.taps - 1, torch.arange(inputs.shape[0], device=inputs.device)
        held = state[slots].float()  # [N, C, K - 1]
        columns: list[torch.Tensor] = []
        for lag in range(past, 0, -1):
            before = inputs[(row - lag).clamp(min=0)]
            index = (past - lag + offsets).clamp(max=past - 1)
            index = index[:, None, None].expand(-1, held.shape[1], 1)
            stored = held.gather(-1, index)[..., 0]
            columns.append(torch.where(offsets[:, None] >= lag, before, stored))
        return torch.stack((*columns, inputs), dim=-1)

    def _taps(self, hidden: torch.Tensor | None) -> torch.Tensor:
        """The taps of every row, oldest first: ``[C, K]``, or ``[N, C, K]`` when dynamic."""
        if self.heads is None:
            return self.weight[:, 0].float()
        dynamic = functional.linear(self._need(hidden), self.weight_proj).float()
        dynamic = dynamic.view(dynamic.shape[0], self.heads, 1, self.taps)
        static = self.static_w.float().t().reshape(self.heads, -1, self.taps)
        return (static + dynamic).flatten(1, 2).flip(-1)

    @staticmethod
    def _need(hidden: torch.Tensor | None) -> torch.Tensor:
        if hidden is None:
            raise ValueError("a dynamic convolution needs the hidden states of its rows")
        return hidden


class InklingAttention(nn.Module):
    """Gated attention with clipped queries and keys, convolved keys and values, a learned relative
    bias and a sink per query.

    A sliding-window layer attends to the ring of its run. A full-attention layer attends to the
    paged cache; there the queries and the relative states grow with the logarithm of the position,
    and the key and value convolutions are dynamic.
    """

    def __init__(
        self,
        config: ModelConfig,
        inkling: InklingConfig,
        *,
        local: bool,
        ops: OpsBackend,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ) -> None:
        super().__init__()
        self.local = local
        self.num_heads = inkling.local_num_heads if local else config.num_attention_heads
        self.num_kv_heads = inkling.local_num_kv_heads if local else config.num_kv_heads
        self.head_dim = inkling.local_head_dim if local else config.head_dim
        self.scale = self.head_dim**-0.5
        self.eps = config.norm_eps
        self.qk_clip, self.rel_clip = inkling.qk_clip, inkling.rel_clip
        self.log_scale = (inkling.log_scale_floor, inkling.log_scale_alpha)
        self._ops = ops
        self._fused = fused_layer_ops(ops)
        hidden, taps = config.hidden_size, inkling.conv_kernel_size
        width, kv_width = self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim
        extent = config.sliding_window if local else inkling.rel_extent
        if extent is None:
            raise ValueError("a sliding-window layer needs the window")

        def linear(rows: int, cols: int = hidden) -> Linear:
            return Linear(cols, rows, bias=False, ops=ops, dtype=dtype, device=device)

        def parameter(*shape: int) -> nn.Parameter:
            return nn.Parameter(torch.empty(shape, dtype=dtype, device=device), requires_grad=False)

        def conv(first_channel: int) -> ShortConv:
            return ShortConv(
                kv_width,
                taps,
                first_channel,
                dynamic_heads=None if local else self.num_kv_heads,
                input_size=hidden,
                dtype=dtype,
                device=device,
                fused=self._fused,
            )

        self.q_proj, self.k_proj, self.v_proj = linear(width), linear(kv_width), linear(kv_width)
        self.rel_proj = linear(self.num_heads * inkling.rel_dim)
        self.sink_proj = linear(self.num_heads)
        self.gate_proj, self.o_proj = linear(width), linear(hidden, width)
        self.q_scale = parameter(self.num_heads, self.head_dim)
        self.rel_scale = parameter(self.num_heads, inkling.rel_dim)
        self.rel_profile = parameter(inkling.rel_dim, extent)
        self.k_conv, self.v_conv = conv(0), conv(kv_width)

    def forward(
        self, q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, run: InklingRun
    ) -> tuple[torch.Tensor, list[_ConvTail], _RingUpdate | None]:
        """Attend from ``q_in`` ``[N, H]`` over this step's and the run's cached keys and values.

        Returns:
            ``[N, H]``, and what a state checkpoint of the step needs.
        """
        rows, dtype = q_in.shape[0], q_in.dtype
        heads, kv_heads, dim = self.num_heads, self.num_kv_heads, self.head_dim
        q = self._scaled(self.q_proj(q_in).view(rows, heads, dim), self.q_scale, self.qk_clip, run)
        rel = self.rel_proj(q_in).view(rows, heads, -1)
        rel = self._scaled(rel, self.rel_scale, self.rel_clip, run)
        sinks = self.sink_proj(q_in)
        keys, k_tail = self.k_conv(self.k_proj(k_in), run, k_in)
        values, v_tail = self.v_conv(self.v_proj(v_in), run, v_in)
        keys, values = keys.view(rows, kv_heads, dim), values.view(rows, kv_heads, dim)
        fused = self._fused and q.is_cuda
        if fused:
            k = cuda_kernels.inkling_head_vectors(keys, clip=self.qk_clip)
            v = cuda_kernels.inkling_head_vectors(values, eps=self.eps)
        else:
            k = _clip(keys.float(), self.qk_clip).to(dtype)
            v = rms_normalize(values, self.eps).to(dtype)
        attended = torch.empty_like(q)
        update: _RingUpdate | None = None
        if self.local:
            kv = torch.cat((k, v), dim=1)
            spans = run.step.spans
            if run.step.capture is not None and spans is not None:
                before = [
                    run.ring[span.slot].clone() if wanted else run.ring[span.slot]
                    for span, wanted in zip(spans, run.step.capture.boundaries, strict=True)
                ]
                update = _RingUpdate(before, kv, spans, self._ops)
            self._ops.relative_attention.attend_window(
                q,
                kv,
                rel,
                self.rel_profile,
                sinks,
                run.ring,
                attended,
                scale=self.scale,
                slots=run.step.row_slots,
                positions=run.step.positions,
                spans=spans,
            )
        else:
            sealkv = run.step.context.sealkv
            if sealkv is not None and sealkv.has_layer(run.cache_id):
                sealkv.store_raw(run.cache_id, k, v)
                sealkv.attend_relative(
                    run.cache_id, q, rel, self.rel_profile, sinks, attended, scale=self.scale
                )
            else:
                meta = run.step.context.attention_for(run.cache_id)
                buffers = run.step.context.buffers(run.cache_id)
                self._ops.kvcache.store(k, v, buffers, meta)
                self._ops.relative_attention.attend_paged(
                    q, rel, self.rel_profile, sinks, buffers, meta, attended, scale=self.scale
                )
        attended, gate = attended.reshape(rows, heads * dim), self.gate_proj(q_in)
        if fused:
            gated = cuda_kernels.inkling_sigmoid_product(attended, gate)
        else:
            gated = (attended.float() * torch.sigmoid(gate.float())).to(dtype)
        out = self.o_proj(gated)
        return out, [tail for tail in (k_tail, v_tail) if tail is not None], update

    def _scaled(
        self, x: torch.Tensor, scale: torch.Tensor, threshold: float, run: InklingRun
    ) -> torch.Tensor:
        """Learned scale, L2 clip and, in full-attention layers, the growth with the position."""
        if self._fused and x.is_cuda:
            positions = None if self.local else run.step.positions
            return cuda_kernels.inkling_head_vectors(
                x, gain=scale, clip=threshold, positions=positions, growth=self.log_scale
            )
        clipped = _clip(x.float() * scale.float(), threshold).to(x.dtype)
        if self.local:
            return clipped
        floor, alpha = self.log_scale
        ratio = ((run.step.positions + 1).float() / floor).clamp(min=1.0)
        growth = 1.0 + alpha * torch.log(ratio)
        return (clipped.float() * growth[:, None, None]).to(x.dtype)


def _host_ints(tensor: torch.Tensor) -> list[int]:
    return cast("list[int]", tensor.tolist())  # pyright: ignore[reportUnknownMemberType]
