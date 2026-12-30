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
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from torch.nn import functional

from ayaka.core.errors import EngineError, UnsupportedFeatureError
from ayaka.layers.linear import Linear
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
    "residual_attention",
    "rms_normalize",
]

#: Epsilon of the norms without a weight inside the attention residuals; the checkpoint's
#: ``rms_norm_eps`` is for the others.
_RESIDUAL_EPS = 1e-6


def rms_normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    """``x / rms(x)`` over the last dimension, in float32."""
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def _clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Scale each float32 vector down to an L2 norm of ``threshold``; shorter ones stay."""
    norm = x.square().sum(-1, keepdim=True).sqrt()
    return x * torch.clamp(threshold / (norm + 1e-6), max=1.0)


def residual_attention(query: torch.Tensor, blocks: Sequence[torch.Tensor]) -> torch.Tensor:
    """Read the block states of the stream with learned queries.

    Args:
        query: ``[Q, H]``.
        blocks: The completed blocks and the current partial one, each ``[N, H]``.

    Returns:
        ``[N, Q, H]`` float32: for each query, the softmax-weighted sum of the normalized blocks.
    """
    states = rms_normalize(torch.stack(list(blocks), dim=1), _RESIDUAL_EPS)
    logits = torch.matmul(states, query.float().t()) * query.shape[-1] ** -0.5  # [N, blocks, Q]
    return torch.matmul(torch.softmax(logits, dim=1).transpose(1, 2), states)


class RMSScale(nn.Module):
    """RMS normalization with a gain: float32 inside and out."""

    def __init__(
        self, width: int, eps: float, *, dtype: torch.dtype, device: torch.device | str | None
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(
            torch.empty(width, dtype=dtype, device=device), requires_grad=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize ``[..., width]``; the caller rounds to the compute dtype."""
        return self.weight * rms_normalize(x, self.eps)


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
    ) -> None:
        super().__init__()
        self.eps = eps

        def matrix(rows: int, cols: int) -> nn.Parameter:
            return nn.Parameter(
                torch.empty(rows, cols, dtype=dtype, device=device), requires_grad=False
            )

        self.down_weight = matrix(rank, 2 * hidden_size)
        self.gain_weight = matrix(hidden_size, rank)
        self.forget_weight = matrix(hidden_size, rank)

    def forward(self, x: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        """``[N, H]`` and ``[N, H]`` to ``[N, H]``, float32."""
        pair = torch.cat((rms_normalize(x, self.eps), rms_normalize(message, self.eps)), dim=-1)
        hidden = functional.linear(pair.to(self.down_weight.dtype), self.down_weight).float()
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
    """

    context: ForwardContext
    positions: torch.Tensor
    slots: torch.Tensor
    spans: tuple[WindowSpan, ...] | None
    capture: StateCheckpointCapture | None

    @classmethod
    def read(cls, context: ForwardContext) -> InklingStep:
        """Read the step from ``context``; a decode step reads nothing back from the device.

        Raises:
            EngineError: If the context has no recurrent-state metadata.
            UnsupportedFeatureError: For a speculative verification step.
        """
        linear = context.linear_attention
        if linear is None:
            raise EngineError("Inkling 2 needs ForwardContext.linear_attention for its state slots")
        if linear.is_verify:
            raise UnsupportedFeatureError(
                "Inkling 2 does not support speculative decoding: a verify window would advance "
                "its convolution states and attention rings past the accepted tokens",
                context={"features": ("speculative",)},
            )
        positions = context.positions.long()
        slots = linear.state_slots.long()
        if not linear.is_prefill:
            return cls(context, positions, slots, None, None)
        bounds, slot_ids = _host_ints(linear.cu_seqlens), _host_ints(slots)
        firsts = bounds[: len(slot_ids)]
        starts = _host_ints(positions[linear.cu_seqlens[:-1].long().clamp(max=len(positions) - 1)])
        spans = tuple(
            WindowSpan(slot, first, stop - first, start)
            for slot, first, stop, start in zip(slot_ids, firsts, bounds[1:], starts, strict=True)
        )
        return cls(context, positions, slots, spans, context.checkpoint_capture)


@dataclass(frozen=True, slots=True, eq=False)
class InklingRun:
    """The caches of one run of a layer in one step."""

    step: InklingStep
    cache_id: int
    conv: torch.Tensor
    ring: torch.Tensor

    @classmethod
    def of(cls, step: InklingStep, cache_id: int) -> InklingRun:
        """The run that owns ``cache_id``."""
        state = step.context.state_for(cache_id)
        return cls(step, cache_id, state.conv_state, state.ssm_state)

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
    ) -> None:
        super().__init__()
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
        inputs = x.float()
        taps = self._taps(hidden)
        state = run.conv[:, self.channels]
        spans, slots = run.step.spans, run.step.slots
        tail: _ConvTail | None = None
        if spans is None:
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
        divisor = self.taps + 1 if self.heads is None else 2 * self.taps + 1
        return ((out + inputs) / math.sqrt(divisor)).to(x.dtype), tail

    def _taps(self, hidden: torch.Tensor | None) -> torch.Tensor:
        """The taps of every row, oldest first: ``[C, K]``, or ``[N, C, K]`` when dynamic."""
        if self.heads is None:
            return self.weight[:, 0].float()
        if hidden is None:
            raise ValueError("a dynamic convolution needs the hidden states of its rows")
        dynamic = functional.linear(hidden, self.weight_proj).float()
        dynamic = dynamic.view(hidden.shape[0], self.heads, 1, self.taps)
        static = self.static_w.float().t().reshape(self.heads, -1, self.taps)
        return (static + dynamic).flatten(1, 2).flip(-1)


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
        k = _clip(keys.view(rows, kv_heads, dim).float(), self.qk_clip).to(dtype)
        v = rms_normalize(values.view(rows, kv_heads, dim), self.eps).to(dtype)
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
                slots=run.step.slots,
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
        gate = torch.sigmoid(self.gate_proj(q_in).float())
        out = self.o_proj((attended.reshape(rows, heads * dim).float() * gate).to(dtype))
        return out, [tail for tail in (k_tail, v_tail) if tail is not None], update

    def _scaled(
        self, x: torch.Tensor, scale: torch.Tensor, threshold: float, run: InklingRun
    ) -> torch.Tensor:
        """Learned scale, L2 clip and, in full-attention layers, the growth with the position."""
        clipped = _clip(x.float() * scale.float(), threshold).to(x.dtype)
        if self.local:
            return clipped
        floor, alpha = self.log_scale
        ratio = ((run.step.positions + 1).float() / floor).clamp(min=1.0)
        growth = 1.0 + alpha * torch.log(ratio)
        return (clipped.float() * growth[:, None, None]).to(x.dtype)


def _host_ints(tensor: torch.Tensor) -> list[int]:
    return cast("list[int]", tensor.tolist())  # pyright: ignore[reportUnknownMemberType]
