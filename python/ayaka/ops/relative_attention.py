"""Attention with a learned relative position bias and a sink per query: the op contract.

Inkling 2 has no rotary embedding. Each query row brings two things besides its query vectors:

* ``rel_states`` ``[N, heads, d_rel]``, which mix the layer's bank of bias-against-distance
  profiles ``rel_profile`` ``[d_rel, extent]`` into one bias per backward distance. A key more than
  ``extent - 1`` tokens back gets no bias;
* ``sinks`` ``[N, heads]``, the logit of a key with a zero value: it only absorbs probability.

::

    logits[n, h, j] = scale * q[n, h] . k[j] + (rel_states[n, h] @ rel_profile)[pos[n] - pos[j]]
    out[n, h]       = softmax([logits[n, h, :], sinks[n, h]])[:-1] @ v

:class:`~ayaka.ops.attention.AttentionOps` cannot express either term, so this is a family of its
own. It reads two kinds of cache: the paged cache of the full-attention layers, and the fixed ring
of the last ``window`` tokens a sliding-window layer keeps per request. Position ``p`` lives in
entry ``p % window`` of the ring, so one decode step overwrites the entry that just left the window
and every shape is constant.

A ring may have a few entries more than the window. They let a step hold draft tokens: a row sees
neither the rows after it nor, later, the refused ones, because both lie past the window until a new
token overwrites them. Nothing has to be undone.

Importing this module does not import torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Protocol

if TYPE_CHECKING:
    from torch import Tensor

    from ayaka.ops.attention import AttentionMetadata
    from ayaka.ops.kvcache import KVBuffers

__all__ = ["RelativeAttentionOps", "WindowSpan"]


class WindowSpan(NamedTuple):
    """The rows one request has in a prefill step.

    Attributes:
        slot: The request's state slot.
        first: Its first row in the step.
        rows: How many rows it has.
        start: Position of its first row in the sequence.
    """

    slot: int
    first: int
    rows: int
    start: int


class RelativeAttentionOps(Protocol):
    """Attention with a relative position bias and per-query sinks."""

    def attend_paged(
        self,
        q: Tensor,
        rel_states: Tensor,
        rel_profile: Tensor,
        sinks: Tensor,
        buffers: KVBuffers,
        meta: AttentionMetadata,
        out: Tensor,
        *,
        scale: float,
    ) -> None:
        """Full causal attention over the paged cache, which already holds this step's keys.

        Args:
            q: ``[N, heads, head_dim]`` queries in the compute dtype.
            rel_states: ``[N, heads, d_rel]``.
            rel_profile: ``[d_rel, extent]``.
            sinks: ``[N, heads]``.
            buffers: The layer's cache, raw or ``fp8_e4m3``.
            meta: The planned step, from any attention backend. The rows of a ``VERIFY`` step each
                attend up to their own position.
            out: Receives the result; the shape and dtype of ``q``.
            scale: Factor on the dot products only.
        """
        ...

    def attend_window(
        self,
        q: Tensor,
        kv: Tensor,
        rel_states: Tensor,
        rel_profile: Tensor,
        sinks: Tensor,
        ring: Tensor,
        out: Tensor,
        *,
        scale: float,
        slots: Tensor,
        positions: Tensor,
        spans: tuple[WindowSpan, ...] | None,
    ) -> None:
        """Sliding-window attention over the per-request rings, which this call also advances.

        Args:
            q: ``[N, heads, head_dim]`` queries.
            kv: ``[N, 2 * kv_heads, head_dim]``: the keys of the rows, then their values.
            rel_states: ``[N, heads, d_rel]``.
            rel_profile: ``[d_rel, window]``: the bias covers the whole window.
            sinks: ``[N, heads]``.
            ring: ``[max_slots, 2 * kv_heads, entries, head_dim]``, updated in place; at least
                ``window`` entries, and ``rows - 1`` more for a step of draft windows.
            out: Receives the result; the shape and dtype of ``q``.
            scale: Factor on the dot products only.
            slots: ``[B]`` state slot of each request; ``0`` is padding. Without ``spans``, the slot
                of each row, and rows of one slot have consecutive positions.
            positions: ``[N]`` position of each row.
            spans: The rows of each request of a prefill, or ``None`` for a decode or draft step,
                which runs without reading anything back to the host.
        """
        ...

    def advance_window(self, ring: Tensor, kv: Tensor, start: int) -> None:
        """Write ``kv`` ``[count, 2 * kv_heads, head_dim]`` at positions ``start ...`` of one
        request's ``ring`` ``[2 * kv_heads, entries, head_dim]``."""
        ...
