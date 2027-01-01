"""The forward context: what one model step tells every layer.

A step is planned once, by the model runner, and then run through every layer.
The runner builds a :class:`ForwardContext` from the planned
:class:`~ayaka.ops.attention.AttentionMetadata` and the cache tensors of each
layer, and passes it down. A layer never builds or edits one, and nothing in it
changes during the step.

This module does not import torch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING

from ayaka.core.errors import EngineError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from torch import Tensor

    from ayaka.core.types import ForwardMode
    from ayaka.ops.attention import AttentionMetadata, ShardedAttention
    from ayaka.ops.kvcache import KVBuffers, LatentKVBuffers, SealKVStepView
    from ayaka.ops.linear_attention import (
        LinearAttentionMetadata,
        LinearVerifyStepView,
        RecurrentStateBuffers,
    )

__all__ = ["FeatureSink", "ForwardContext", "RotaryRows", "StateCheckpointCapture"]

_EMPTY_PROXY: Mapping[int, object] = MappingProxyType({})


def _empty_attention_map() -> Mapping[int, AttentionMetadata]:
    return {}


def _empty_latent_map() -> Mapping[int, LatentKVBuffers]:
    return {}


def _empty_state_map() -> Mapping[int, RecurrentStateBuffers]:
    return {}


@dataclass(frozen=True, slots=True, eq=False)
class StateCheckpointCapture:
    """Prefill token offsets where linear-attention layers should snapshot state.

    Attributes:
        boundaries: Per-request sequence of ``(token_offset_within_chunk, digest)``
            pairs (strictly ascending token offsets in ``1..chunk_len``).
        snapshots: Mutable sink populated during the forward pass, keyed by
            ``(layer_id, digest)`` -> ``(ssm_state_tensor, conv_state_tensor)``.
    """

    boundaries: tuple[tuple[tuple[int, bytes], ...], ...]
    snapshots: dict[tuple[int, bytes], tuple[Tensor, Tensor]]


@dataclass(slots=True)
class FeatureSink:
    """Captures intermediate post-layer residual sums during a forward pass.

    Attributes:
        layer_ids: Zero-based decoder layer indices whose outputs are recorded.
        buffers: Optional pre-allocated ``[max_rows, hidden_size]`` destination tensors,
            keyed by layer id, written in place for CUDA graph compatibility.
        captured: Views of captured hidden states keyed by layer id for the active step.
    """

    layer_ids: frozenset[int]
    buffers: Mapping[int, Tensor] | None = None
    captured: dict[int, Tensor] = field(default_factory=lambda: {})

    def record_state(self, index: int, x: Tensor) -> None:
        """Record ``x`` itself under ``index``, a point of the forward pass the model defines."""
        if index not in self.layer_ids:
            return
        if self.buffers is not None and index in self.buffers:
            dest = self.buffers[index][: x.shape[0]]
            dest.copy_(x)
            x = dest
        self.captured[index] = x

    def record(self, layer_idx: int, x: Tensor, residual: Tensor) -> None:
        """Record the post-layer hidden sum ``x + residual`` when ``layer_idx`` is requested."""
        if layer_idx not in self.layer_ids:
            return
        if self.buffers is not None and layer_idx in self.buffers:
            dest = self.buffers[layer_idx][: x.shape[0]]
            dest.copy_(x)
            dest.add_(residual)
            self.captured[layer_idx] = dest
        else:
            self.captured[layer_idx] = x + residual

    def get(self, layer_idx: int) -> Tensor:
        """Return the tensor captured for ``layer_idx``."""
        return self.captured[layer_idx]

    def clear(self) -> None:
        """Drop captured references at the end of a step."""
        self.captured.clear()


class RotaryRows:
    """Rows that one pass through the layers has computed, so that only its first layer has to.

    The runner keeps one context for the warm-up, the capture and the replays of a CUDA graph, and
    writes new positions into the same tensor in between. Rows of an earlier pass would be wrong
    without a sign, so they are dropped when a pass begins: layers run in ascending order, and a
    layer that does not come after the last one is the first of the next pass.
    """

    __slots__ = ("_known", "_layer")

    def __init__(self) -> None:
        self._known: dict[tuple[int, int], tuple[Tensor, Tensor, Tensor]] = {}
        self._layer = -1

    def for_layer(self, layer_id: int) -> dict[tuple[int, int], tuple[Tensor, Tensor, Tensor]]:
        """What the layers before ``layer_id`` have computed in this pass."""
        if layer_id <= self._layer:
            self._known = {}
        self._layer = layer_id
        return self._known


@dataclass(frozen=True, slots=True, eq=False)
class ForwardContext:
    """An immutable snapshot of one step's metadata and cache tensors.

    The step's slot mapping, block tables and the query and context lengths of
    each request are in ``attention`` (see
    :class:`~ayaka.ops.attention.AttentionMetadata` for their meaning and for
    the paged layout). Multi-group models also supply ``layer_attention``,
    ``latent_kv_buffers``, ``state_buffers``, and ``linear_attention``. The context
    itself is frozen and its mappings are read-only.

    Attributes:
        attention: Default planned step (group 0).
        kv_buffers: Standard paged KV cache tensors by layer id.
        layer_attention: Optional per-layer attention metadata overriding
            ``attention`` for models with multiple KV or latent KV groups.
        latent_kv_buffers: Compressed MLA latent KV tensors by layer id.
        state_buffers: Recurrent linear-attention state tensors by layer id.
        linear_attention: Step metadata for recurrent linear-attention layers.
        checkpoint_capture: Optional prefill checkpoint boundary hook.
        input_embeds: Optional precomputed token/vision embeddings ``[N, hidden]``.
        mrope_positions: Optional 3D multimodal RoPE positions ``[3, N]`` int64 for Qwen3.5.
        rope_position_offsets: Optional ``[N]`` int64 per-row offset added to 1D RoPE
            positions during decode after multimodal prompts.
        bidirectional_spans: Half-open ``(start, end)`` token intervals in the step batch
            where vision sliding attention uses bidirectional masking.
        feature_sink: Optional collector for intermediate post-layer hidden states.
        sharded_attention: The attention layers, if this is one of several ranks that each hold a
            part of the sequence; they then need no cache tensors here.
        rotary_rows: Rows of the rotary table that a layer has computed, for the layers after it.
            Empty while the model has a table.
    """

    attention: AttentionMetadata
    kv_buffers: Mapping[int, KVBuffers]
    layer_attention: Mapping[int, AttentionMetadata] = field(default_factory=_empty_attention_map)
    latent_kv_buffers: Mapping[int, LatentKVBuffers] = field(default_factory=_empty_latent_map)
    state_buffers: Mapping[int, RecurrentStateBuffers] = field(default_factory=_empty_state_map)
    linear_attention: LinearAttentionMetadata | None = None
    checkpoint_capture: StateCheckpointCapture | None = None
    input_embeds: Tensor | None = None
    mrope_positions: Tensor | None = None
    rope_position_offsets: Tensor | None = None
    bidirectional_spans: tuple[tuple[int, int], ...] = ()
    feature_sink: FeatureSink | None = None
    sealkv: SealKVStepView | None = None
    linear_verify: LinearVerifyStepView | None = None
    on_layer_end: Callable[[int, Tensor, Tensor | None], None] | None = None
    sharded_attention: ShardedAttention | None = None
    rotary_rows: RotaryRows = field(default_factory=RotaryRows)

    def __post_init__(self) -> None:
        # Private read-only copies: the runner may keep reusing the dicts it built this from.
        object.__setattr__(self, "kv_buffers", MappingProxyType(dict(self.kv_buffers)))
        object.__setattr__(self, "layer_attention", MappingProxyType(dict(self.layer_attention)))
        object.__setattr__(
            self, "latent_kv_buffers", MappingProxyType(dict(self.latent_kv_buffers))
        )
        object.__setattr__(self, "state_buffers", MappingProxyType(dict(self.state_buffers)))

    @property
    def mode(self) -> ForwardMode:
        """How the step uses its rows."""
        return self.attention.mode

    @property
    def positions(self) -> Tensor:
        """``[N]`` int32 position of each row in its sequence, for position embeddings."""
        return self.attention.positions

    def attention_for(self, layer_id: int) -> AttentionMetadata:
        """Return the attention metadata governing ``layer_id``."""
        return self.layer_attention.get(layer_id, self.attention)

    def buffers(self, layer_id: int) -> KVBuffers:
        """Return the cache tensors of one layer.

        Raises:
            EngineError: If the runner built this context without that layer.
        """
        try:
            return self.kv_buffers[layer_id]
        except KeyError:
            raise EngineError(
                f"the forward context has no KV buffers for layer {layer_id}; "
                f"it has them for layers {sorted(self.kv_buffers)}",
                context={"layer_id": layer_id},
            ) from None

    def latent_buffers(self, layer_id: int) -> LatentKVBuffers:
        """Return the latent MLA cache tensors of one layer."""
        try:
            return self.latent_kv_buffers[layer_id]
        except KeyError:
            raise EngineError(
                f"the forward context has no latent KV buffers for layer {layer_id}; "
                f"it has them for layers {sorted(self.latent_kv_buffers)}",
                context={"layer_id": layer_id},
            ) from None

    def state_for(self, layer_id: int) -> RecurrentStateBuffers:
        """Return the recurrent state tensors of one linear-attention layer."""
        try:
            return self.state_buffers[layer_id]
        except KeyError:
            raise EngineError(
                f"the forward context has no state buffers for layer {layer_id}; "
                f"it has them for layers {sorted(self.state_buffers)}",
                context={"layer_id": layer_id},
            ) from None
