"""What the Inkling 2 looped models add to a :class:`~ayaka.configs.model.ModelConfig`.

An Inkling 2 Loop model runs a core of its decoder layers several times per token with the same
weights. Three ids follow from that, and nothing here or downstream may confuse them::

    layer id      0 .. num_layers - 1        which weights run          (memory: weights)
    cache id      0 .. num_executions - 1    whose KV and conv state    (memory: cache)
    execution id  0 .. num_executions - 1    when it runs, in order

:meth:`InklingConfig.schedule` is the one place that relates them. The first pass over the core
uses the layer ids as cache ids; every later pass gets a block of ids of its own after them, which
is the order the reference implementation (``transformers`` ``inkling2_loop``, ``cache_offset``)
appends its cache layers in::

    layers 0..5 | 6..17 pass 0 | 6..17 pass 1 | 6..17 pass 2 | 18..23      execution order
    ids    0..5 | 6..17        | 24..35       | 36..47       | 18..23      cache ids

The module is pure Python: ``ayaka plan`` builds the schedule without torch.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, NamedTuple, cast

from ayaka.configs.base import ConfigMixin
from ayaka.core.errors import ConfigError, ModelLoadError
from ayaka.utils.validation import require_int, require_number

__all__ = [
    "INKLING2_LOOP_ARCHITECTURE",
    "InklingConfig",
    "LayerExecution",
    "parse_inkling_fields",
]

INKLING2_LOOP_ARCHITECTURE: Final = "Inkling2LoopForConditionalGeneration"
#: ``<|unused_200054|>``, which the chat template writes for an image. The published config does not
#: name it; this is the default of ``image_token_id`` in ``transformers``' ``Inkling2LoopConfig``.
_IMAGE_TOKEN: Final = 200054

_LOCAL_TYPES: Final = frozenset({"hybrid_sliding", "sliding_attention"})
_GLOBAL_TYPES: Final = frozenset({"hybrid", "full_attention"})

#: Switches of the checkpoint format whose other value names a different computation. They are
#: checked, not stored: a checkpoint that flips one is refused instead of being run wrongly.
_REQUIRED_SWITCHES: Final[tuple[tuple[str, object], ...]] = (
    ("use_value_norm_no_gamma", True),
    ("attn_res_normalize_values", True),
    ("use_gate_bias", True),
    ("q_bias", False),
    ("o_bias", False),
    ("pre_norm_pre_affine", False),
    ("final_norm_pre_affine", False),
    ("n_shared_experts", 0),
    ("scoring_func", "sigmoid"),
)


class LayerExecution(NamedTuple):
    """One run of a decoder layer inside a forward pass.

    Attributes:
        execution_id: Position in the forward pass.
        layer_id: The decoder layer whose weights run.
        pass_id: Which pass over the looped core this is; ``0`` outside the core.
        cache_id: The KV cache and convolution state this run owns.
    """

    execution_id: int
    layer_id: int
    pass_id: int
    cache_id: int


@dataclass(frozen=True, slots=True)
class InklingConfig(ConfigMixin):
    """The Inkling 2 hyperparameters that no other architecture has.

    Attributes:
        padded_vocab_size: Rows the checkpoint stores for the embedding and the output head. The
            head drops the rows past :attr:`ModelConfig.vocab_size
            <ayaka.configs.model.ModelConfig>`, which no token uses.
        local_num_heads: Query heads of the sliding-window layers.
        local_num_kv_heads: Key/value heads of the sliding-window layers.
        local_head_dim: Width of a head of the sliding-window layers.
        rel_dim: Per-head width of the states that mix the relative position profiles.
        rel_extent: Distances the relative position bias covers in the full-attention layers; the
            sliding-window layers cover their window.
        log_scale_floor: Position from which the queries of the full-attention layers grow.
        log_scale_alpha: Strength of that growth.
        qk_clip: Largest L2 norm of a query or key head vector.
        rel_clip: Largest L2 norm of a relative state.
        conv_kernel_size: Taps of every short convolution.
        block_layers: Decoder layers summed into one block of the attention residuals.
        gate_softcap: Bound of the linear factor of the expert gate.
        up_softcap: Bound of the expert up projection.
        route_scale: Factor on the normalized routing weights.
        loop_start: First looped layer.
        loop_end: One past the last looped layer.
        loop_passes: Times the core runs.
        loop_gate_rank: Rank of the gates that merge a message of the previous pass.
    """

    padded_vocab_size: int
    local_num_heads: int
    local_num_kv_heads: int
    local_head_dim: int
    rel_dim: int
    rel_extent: int
    log_scale_floor: int
    log_scale_alpha: float
    qk_clip: float
    rel_clip: float
    conv_kernel_size: int
    block_layers: int
    gate_softcap: float
    up_softcap: float
    route_scale: float
    loop_start: int
    loop_end: int
    loop_passes: int
    loop_gate_rank: int

    def __post_init__(self) -> None:
        for name in (
            "padded_vocab_size",
            "local_num_heads",
            "local_num_kv_heads",
            "local_head_dim",
            "rel_dim",
            "rel_extent",
            "log_scale_floor",
            "block_layers",
            "loop_start",
            "loop_end",
            "loop_passes",
            "loop_gate_rank",
        ):
            require_int(getattr(self, name), f"model.inkling.{name}", minimum=1)
        # One tap would leave a convolution no past to remember, and no state to allocate.
        require_int(self.conv_kernel_size, "model.inkling.conv_kernel_size", minimum=2)
        for name in ("qk_clip", "rel_clip", "gate_softcap", "up_softcap", "route_scale"):
            _finite(self, name, positive=True)
        _finite(self, "log_scale_alpha", positive=False)
        if self.local_num_heads % self.local_num_kv_heads:
            raise ConfigError(
                "model.inkling.local_num_kv_heads",
                "KV_HEADS_NOT_DIVISOR",
                f"{self.local_num_kv_heads} key/value heads must divide {self.local_num_heads} "
                "attention heads",
            )
        if self.loop_start >= self.loop_end:
            raise ConfigError(
                "model.inkling.loop_end",
                "INVALID_RANGE",
                f"the loop [{self.loop_start}, {self.loop_end}) has no layers",
            )
        for name in ("loop_start", "loop_end"):
            if getattr(self, name) % self.block_layers:
                raise ConfigError(
                    f"model.inkling.{name}",
                    "INVALID_RANGE",
                    f"{getattr(self, name)} must be a multiple of the {self.block_layers} layers "
                    "of an attention-residual block",
                )

    @property
    def loop_layers(self) -> range:
        """The decoder layers that run :attr:`loop_passes` times."""
        return range(self.loop_start, self.loop_end)

    def num_executions(self, num_layers: int) -> int:
        """Decoder layers run per token, the repeated ones counted every time."""
        return num_layers + (self.loop_passes - 1) * len(self.loop_layers)

    def cache_id(self, layer_id: int, pass_id: int, num_layers: int) -> int:
        """The cache id of pass ``pass_id`` over ``layer_id``."""
        if pass_id == 0:
            return layer_id
        if layer_id not in self.loop_layers or not 0 < pass_id < self.loop_passes:
            raise ValueError(f"layer {layer_id} has no pass {pass_id}")
        return num_layers + (pass_id - 1) * len(self.loop_layers) + layer_id - self.loop_start

    def schedule(self, num_layers: int) -> tuple[LayerExecution, ...]:
        """Every layer run of a forward pass, in order: prelude, passes of the core, coda."""
        order = [
            *((layer, 0) for layer in range(self.loop_start)),
            *((layer, p) for p in range(self.loop_passes) for layer in self.loop_layers),
            *((layer, 0) for layer in range(self.loop_end, num_layers)),
        ]
        return tuple(
            LayerExecution(index, layer, p, self.cache_id(layer, p, num_layers))
            for index, (layer, p) in enumerate(order)
        )


def _finite(config: InklingConfig, name: str, *, positive: bool) -> None:
    value = float(require_number(getattr(config, name), f"model.inkling.{name}"))
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ConfigError(
            f"model.inkling.{name}",
            "INVALID_RANGE",
            f"must be finite and {'positive' if positive else 'not negative'}, got {value}",
        )
    object.__setattr__(config, name, value)


def parse_inkling_fields(raw_config: Mapping[str, object]) -> dict[str, Any]:
    """The :class:`~ayaka.configs.model.ModelConfig` fields of an ``inkling2_loop`` ``config.json``.

    Reads the published checkpoint's names (``loop_config``, ``local_layer_ids``,
    ``model_max_length``) and the ones ``transformers`` writes when it saves the same config
    (``loop_layer_index_start``, ``layer_types``, ``max_position_embeddings``).

    Raises:
        ModelLoadError: If a required key is missing.
        ConfigError: If a value is out of range, or asks for a variant that is not implemented.
    """
    text = _section(raw_config.get("text_config"), "text_config")
    if text is None:
        raise ModelLoadError(
            "config.json lacks text_config, which holds the Inkling 2 language model",
            context={"missing": ("text_config",)},
        )
    for name, wanted in _REQUIRED_SWITCHES:
        value = text.get(name)
        if value is not None and value != wanted:
            raise ConfigError(
                f"model.text_config.{name}",
                "INKLING_VARIANT_UNSUPPORTED",
                f"{name}={value!r} is not implemented; Inkling 2 Loop runs with {wanted!r}",
            )
    if raw_config.get("tie_word_embeddings") or text.get("tie_word_embeddings"):
        raise ConfigError(
            "model.tie_word_embeddings",
            "INKLING_VARIANT_UNSUPPORTED",
            "Inkling 2 Loop checkpoints store separate embedding and output tables",
        )

    fields = _Fields(text)
    num_layers = fields.integer("num_hidden_layers")
    heads, kv_heads = fields.integer("num_attention_heads"), fields.integer("num_key_value_heads")
    head_dim = fields.integer("head_dim")
    experts = fields.integer("n_routed_experts", "num_local_experts")
    expert_width = fields.integer("moe_intermediate_size", "intermediate_size")
    window = fields.integer("sliding_window_size", "sliding_window")
    padded_vocab = fields.integer("vocab_size")
    vocab = fields.integer("unpadded_vocab_size", default=padded_vocab)
    if vocab > padded_vocab:
        raise ConfigError(
            "model.text_config.unpadded_vocab_size",
            "INVALID_RANGE",
            f"{vocab} tokens do not fit the {padded_vocab} stored rows",
        )
    start, end, passes, rank = _loop(text, fields)
    if end > num_layers:
        raise ConfigError(
            "model.inkling.loop_end",
            "INVALID_RANGE",
            f"the loop ends at layer {end} but the model has {num_layers}",
        )
    inkling = InklingConfig(
        padded_vocab_size=padded_vocab,
        local_num_heads=fields.integer("swa_num_attention_heads", default=heads),
        local_num_kv_heads=fields.integer("swa_num_key_value_heads", default=kv_heads),
        local_head_dim=fields.integer("swa_head_dim", default=head_dim),
        rel_dim=fields.integer("d_rel"),
        rel_extent=fields.integer("rel_extent"),
        log_scale_floor=fields.integer("log_scaling_n_floor"),
        log_scale_alpha=fields.number("log_scaling_alpha"),
        qk_clip=fields.number("qk_l2_clip_threshold"),
        rel_clip=fields.number("rel_l2_clip_threshold"),
        conv_kernel_size=fields.integer("sconv_kernel_size", "conv_kernel_size"),
        block_layers=fields.integer("n_layers_per_attn_res_block"),
        gate_softcap=fields.number("mlp_gate_softcap"),
        up_softcap=fields.number("mlp_up_softcap"),
        route_scale=fields.number("route_scale", "routed_scaling_factor"),
        loop_start=start,
        loop_end=end,
        loop_passes=passes,
        loop_gate_rank=rank,
    )
    vision = _section(raw_config.get("vision_config"), "vision_config")
    return {
        "architecture": INKLING2_LOOP_ARCHITECTURE,
        "vocab_size": vocab,
        "hidden_size": fields.integer("hidden_size"),
        "num_layers": num_layers,
        "num_attention_heads": heads,
        "num_kv_heads": kv_heads,
        "head_dim": head_dim,
        "intermediate_size": expert_width,
        "max_position_embeddings": fields.integer("model_max_length", "max_position_embeddings"),
        "hidden_act": "silu",
        "norm_eps": fields.number("rms_norm_eps"),
        "tie_word_embeddings": False,
        "sliding_window": window,
        "layer_types": _attention_types(text, num_layers),
        "num_experts": experts,
        "experts_per_token": fields.integer("num_experts_per_tok"),
        "moe_intermediate_size": expert_width,
        "norm_topk_prob": True,
        "final_logit_softcapping": fields.number("final_logit_softcapping"),
        "vision_config": None if vision is None else dict(vision),
        "image_token_id": None if vision is None else _image_token(raw_config),
        "inkling": inkling,
    }


def _image_token(raw_config: Mapping[str, object]) -> int:
    value = raw_config.get("image_token_id", _IMAGE_TOKEN)
    return require_int(value, "model.image_token_id", minimum=0)


class _Fields:
    """Reads required numbers of ``text_config`` by any of the names a writer gives them."""

    def __init__(self, text: Mapping[str, object]) -> None:
        self._text = text

    def _find(self, names: tuple[str, ...]) -> tuple[str, object]:
        for name in names:
            if self._text.get(name) is not None:
                return name, self._text[name]
        raise ModelLoadError(
            f"config.json text_config lacks {' or '.join(names)}", context={"missing": names}
        )

    def integer(self, *names: str, default: int | None = None) -> int:
        if default is not None and all(self._text.get(name) is None for name in names):
            return default
        name, value = self._find(names)
        return require_int(value, f"model.text_config.{name}", minimum=1)

    def number(self, *names: str) -> float:
        name, value = self._find(names)
        return float(require_number(value, f"model.text_config.{name}"))


def _loop(text: Mapping[str, object], fields: _Fields) -> tuple[int, int, int, int]:
    """``(start, end, passes, gate rank)`` from ``loop_config`` or its flattened form."""
    loop = _section(text.get("loop_config"), "text_config.loop_config")
    if loop is None:
        return (
            fields.integer("loop_layer_index_start"),
            fields.integer("loop_layer_index_end"),
            fields.integer("loop_num_passes"),
            fields.integer("loop_gate_rank"),
        )
    if loop.get("is_varloop"):
        raise ConfigError(
            "model.text_config.loop_config.is_varloop",
            "INKLING_VARIANT_UNSUPPORTED",
            "variable-loop checkpoints are not implemented; only a fixed number of passes is",
        )
    found = _Fields(loop)
    return (
        found.integer("core_start"),
        found.integer("core_end"),
        found.integer("num_passes"),
        found.integer("gate_rank"),
    )


def _attention_types(text: Mapping[str, object], num_layers: int) -> tuple[str, ...]:
    """``sliding_attention`` or ``full_attention`` per decoder layer."""
    listed = text.get("layer_types")
    if isinstance(listed, Sequence) and not isinstance(listed, str):
        kinds = [str(kind) for kind in cast("Sequence[object]", listed)]
        unknown = sorted(set(kinds) - _LOCAL_TYPES - _GLOBAL_TYPES)
        if unknown or len(kinds) != num_layers:
            raise ConfigError(
                "model.text_config.layer_types",
                "INVALID_CHOICE",
                f"expected {num_layers} attention kinds, got {len(kinds)} with unknown {unknown}",
            )
        local = {index for index, kind in enumerate(kinds) if kind in _LOCAL_TYPES}
    else:
        ids = text.get("local_layer_ids")
        if not isinstance(ids, Sequence) or isinstance(ids, str):
            raise ModelLoadError(
                "config.json text_config lacks local_layer_ids or layer_types",
                context={"missing": ("local_layer_ids", "layer_types")},
            )
        local = {
            require_int(layer, "model.text_config.local_layer_ids", minimum=0)
            for layer in cast("Sequence[object]", ids)
        }
        if local and max(local) >= num_layers:
            raise ConfigError(
                "model.text_config.local_layer_ids",
                "INVALID_RANGE",
                f"layer {max(local)} is not one of the {num_layers} layers",
            )
    return tuple(
        "sliding_attention" if layer in local else "full_attention" for layer in range(num_layers)
    )


def _section(value: object, path: str) -> Mapping[str, object] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ConfigError(f"model.{path}", "INVALID_TYPE", "must be an object")
    return cast("Mapping[str, object]", value)
