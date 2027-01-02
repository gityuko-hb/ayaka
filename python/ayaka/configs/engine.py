"""The single configuration object that builds an engine.

``EngineConfig`` composes the model source, the tokenizer, the device, the cache
and the scheduler records. ``ayaka.engine.build.build_engine`` takes this and
nothing else, so a run is described, compared and fingerprinted as one value.

The architecture (:class:`~ayaka.configs.model.ModelConfig`) is not part of it:
it is read from the checkpoint after the source is resolved, so it is a result of
building, not an input. Checks that need it happen there.

::

    ModelSourceConfig --+--> tokenizer_config (derived unless given)
    DeviceConfig -------+
    CacheConfig --------+--> EngineConfig --> build_engine
    SchedulerConfig ----+
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Final, Literal, cast

from ayaka.configs.base import ConfigMixin
from ayaka.configs.cache import CacheConfig
from ayaka.configs.device import DeviceConfig
from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.configs.model import RopeScaling
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.configs.speculative import SpeculativeConfig
from ayaka.configs.tokenizer import TokenizerConfig, tokenizer_config_from_source
from ayaka.core.errors import ConfigError
from ayaka.utils.validation import require_bool, require_int, require_number

__all__ = ["REMOVED_FLAGS", "EngineConfig", "check_removed_flags"]

#: CLI / config flags that were removed or renamed; fail-fast with migration guidance.
REMOVED_FLAGS: Final[dict[str, str]] = {
    "--disable-cuda-graph": "use --no-cuda-graph",
    "--enable-host-kv": "use --host-kv (with optional --host-kv-max-mb <MB> / --host-kv-codec)",
    "--speculative-draft-tokens": "use --spec-max-draft-tokens <K>",
    "--kv-fp8": "use --kv-dtype fp8 (or sealkv_k4v4 / sealkv_k4v2 / sealkv_k2v2)",
}


def check_removed_flags(argv: tuple[str, ...] | list[str]) -> None:
    """Fail fast when a caller passes a removed flag instead of ignoring or overriding it."""
    for token in argv:
        flag = token.split("=", 1)[0]
        replacement = REMOVED_FLAGS.get(flag)
        if replacement is not None:
            raise ConfigError(
                flag,
                "REMOVED_FLAG",
                f"flag {flag!r} was removed; {replacement}",
            )


@dataclass(frozen=True, slots=True)
class EngineConfig(ConfigMixin):
    """Everything ``build_engine`` needs to build an engine.

    Attributes:
        source: Where the model and, by default, its tokenizer come from.
        tokenizer: Tokenizer settings, or ``None`` for the defaults of
            :func:`~ayaka.configs.tokenizer.tokenizer_config_from_source`. Read
            the effective value from :attr:`tokenizer_config`.
        device: Device, dtype and ops backends.
        cache: KV cache sizing.
        scheduler: Scheduling limits.
        speculative: Speculative decoding settings.
        max_model_len: The longest sequence (prompt and output) the engine serves, below the
            model's own context; ``None`` serves the model's whole context. A shorter context
            plans less KV per request, so more requests run at once.

    Raises:
        TypeError: If a field is not an instance of its record type.
        ConfigError: When fields of different records conflict:
            ``TOKENIZER_TRUST_CONFLICT`` (the tokenizer may run remote code that
            the source forbids), ``TOKENIZER_OFFLINE_CONFLICT`` (the tokenizer may
            use the network although the source is offline),
            ``STEP_SMALLER_THAN_BLOCK`` (a step budget below one cache block can
            never fill a block), ``RUNNING_EXCEEDS_BLOCKS`` (more running requests
            than the explicit block count has blocks for).
    """

    source: ModelSourceConfig
    tokenizer: TokenizerConfig | None = None
    device: DeviceConfig = field(default_factory=DeviceConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    host_memory: HostMemoryConfig = field(default_factory=HostMemoryConfig)
    structured_backend: Literal["llguidance", "xgrammar"] = "llguidance"
    speculative: SpeculativeConfig = field(default_factory=SpeculativeConfig)
    max_model_len: int | None = None
    rope_scaling: RopeScaling | None = None
    yarn_factor: float | None = None
    auto_yarn: bool = False

    def __post_init__(self) -> None:
        if self.max_model_len is not None:
            require_int(self.max_model_len, "engine.max_model_len", minimum=1)
        require_bool(self.auto_yarn, "engine.auto_yarn")
        rope_scaling = cast("object", self.rope_scaling)
        if rope_scaling is not None and not isinstance(rope_scaling, RopeScaling):
            raise TypeError("engine.rope_scaling must be a RopeScaling or None")
        if self.yarn_factor is not None:
            factor = require_number(self.yarn_factor, "engine.yarn_factor")
            if not math.isfinite(factor) or factor < 1.0:
                raise ConfigError(
                    "engine.yarn_factor",
                    "INVALID_RANGE",
                    f"yarn_factor must be finite and >= 1.0, got {factor}",
                )
            object.__setattr__(self, "yarn_factor", float(factor))
        enabled_rope_modes = sum(
            (self.rope_scaling is not None, self.yarn_factor is not None, self.auto_yarn)
        )
        if enabled_rope_modes > 1:
            raise ConfigError(
                "engine.rope_scaling",
                "ROPE_SCALING_CONFLICT",
                "set at most one of rope_scaling, yarn_factor, or auto_yarn",
            )
        if self.structured_backend not in ("llguidance", "xgrammar"):  # pyright: ignore[reportUnnecessaryComparison]
            raise ConfigError(
                "engine.structured_backend",
                "INVALID_CHOICE",
                f"must be llguidance or xgrammar, got {self.structured_backend!r}",
            )
        for name, kind in (
            ("source", ModelSourceConfig),
            ("device", DeviceConfig),
            ("cache", CacheConfig),
            ("scheduler", SchedulerConfig),
            ("host_memory", HostMemoryConfig),
            ("speculative", SpeculativeConfig),
        ):
            if not isinstance(cast("object", getattr(self, name)), kind):
                raise TypeError(f"engine.{name} must be a {kind.__name__}")
        tokenizer = cast("object", self.tokenizer)
        if tokenizer is not None and not isinstance(tokenizer, TokenizerConfig):
            raise TypeError("engine.tokenizer must be a TokenizerConfig or None")

        if self.tokenizer is not None:
            if self.tokenizer.trust_remote_code and not self.source.allows_remote_code:
                raise ConfigError(
                    "engine.tokenizer",
                    "TOKENIZER_TRUST_CONFLICT",
                    "tokenizer.trust_remote_code is set but the model source trust is "
                    "'strict'; set the source trust to allow_remote_code or clear the flag",
                )
            if self.source.offline and not self.tokenizer.offline:
                raise ConfigError(
                    "engine.tokenizer",
                    "TOKENIZER_OFFLINE_CONFLICT",
                    "the model source is offline but the tokenizer may use the network",
                )
        if self.scheduler.max_tokens_per_step < self.cache.block_size:
            raise ConfigError(
                "engine.scheduler",
                "STEP_SMALLER_THAN_BLOCK",
                f"max_tokens_per_step={self.scheduler.max_tokens_per_step} is smaller than "
                f"cache.block_size={self.cache.block_size}",
            )
        blocks = self.cache.num_blocks
        running = self.scheduler.max_running
        if blocks is not None and running is not None and running > blocks - 1:
            raise ConfigError(
                "engine.scheduler",
                "RUNNING_EXCEEDS_BLOCKS",
                f"max_running={running} needs a block each, but cache.num_blocks={blocks} "
                f"leaves {blocks - 1} after the padding block",
            )
        if (
            self.speculative.enabled
            and self.speculative.method == "dflash"
            and not self.speculative.draft_model.strip()
        ):
            raise ConfigError(
                "engine.speculative.draft_model",
                "DFLASH_NEEDS_DRAFT_MODEL",
                "speculative.method='dflash' requires speculative.draft_model to be set",
            )
        if (
            self.cache.kv_dtype.startswith("sealkv_")
            and self.speculative.enabled
            and self.speculative.method == "mtp"
        ):
            raise ConfigError(
                "engine.speculative",
                "SEALKV_WITH_MTP",
                "SealKV KV compression does not combine with MTP speculative decoding yet; "
                "use --kv-dtype auto or another speculative method",
            )
        if (
            self.cache.kv_dtype.startswith("sealkv_")
            and self.host_memory.enabled
            and (
                self.device.device_type != "cuda"
                or self.host_memory.host_codec != "raw"
                or not self.cache.prefix_cache
            )
        ):
            raise ConfigError(
                "engine.host_memory",
                "SEALKV_WITH_HOST_KV",
                "SealKV host tiering requires CUDA, prefix caching and --host-kv-codec raw",
            )
        if self.cache.sealkv_tiered:
            if not self.cache.kv_dtype.startswith("sealkv_"):
                raise ConfigError(
                    "engine.cache.sealkv_tiered",
                    "SEALKV_TIERED_REQUIRES_SEALKV",
                    "sealkv_tiered requires a SealKV --kv-dtype "
                    "(e.g. sealkv_k4v2 or sealkv_v2_k4v2)",
                )
            if self.cache.block_size != 16:
                raise ConfigError(
                    "engine.cache.sealkv_tiered",
                    "SEALKV_TIERED_REQUIRES_BLOCK_16",
                    f"sealkv_tiered requires cache.block_size == 16, got {self.cache.block_size}",
                )
            if self.host_memory.enabled:
                raise ConfigError(
                    "engine.host_memory",
                    "SEALKV_TIERED_WITH_HOST_KV",
                    "sealkv_tiered owns its own host-RAM cold tier; do not combine with --host-kv",
                )
        if (
            self.scheduler.step_composer == "mixed_budget"
            and self.device.device_type == "cuda"
            and self.device.uses_cuda_graph
            and not self.device.piecewise_graph
        ):
            raise ConfigError(
                "engine.scheduler.step_composer",
                "MIXED_BUDGET_GRAPH_CONFLICT",
                "step_composer='mixed_budget' with CUDA graphs requires --piecewise-graph "
                "(or pass --no-cuda-graph to run eager)",
            )
        if self.host_memory.places_weights:
            self._check_weight_placement()

    def _check_weight_placement(self) -> None:
        """Refuse what copying weights during a step does not work with yet."""
        unsupported = {
            f"device {self.device.device!r} (it needs a GPU)": self.device.device_type != "cuda",
            "speculative decoding": self.speculative.enabled,
            f"source.pack_cache={self.source.pack_cache!r}": self.source.pack_cache != "off",
        }
        if clashes := [name for name, is_set in unsupported.items() if is_set]:
            raise ConfigError(
                "host_memory.weight_placement",
                "PLACEMENT_UNSUPPORTED",
                f"weight_placement='auto' does not combine with {', '.join(clashes)}",
            )

    @property
    def tokenizer_config(self) -> TokenizerConfig:
        """The tokenizer settings in effect: ``tokenizer``, or the source's defaults."""
        if self.tokenizer is not None:
            return self.tokenizer
        return tokenizer_config_from_source(self.source)
