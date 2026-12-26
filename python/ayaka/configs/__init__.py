"""Host-side configuration records: model, tokenizer, device, cache, scheduler, engine and server.

Every record is frozen and validated at construction. Importing this package is
cheap: each public name is resolved from its submodule on first access.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.configs.base import (
        ConfigMixin,
        FrozenMapping,
        freeze_mapping,
        validate_buckets,
    )
    from ayaka.configs.cache import CacheConfig, KVDtypeMode, StateCheckpointPolicy
    from ayaka.configs.device import DeviceConfig
    from ayaka.configs.engine import REMOVED_FLAGS, EngineConfig, check_removed_flags
    from ayaka.configs.host_memory import (
        SUPPORTED_EXPERT_PIN_MODES,
        SUPPORTED_EXPERT_WARMUP_MODES,
        SUPPORTED_HOST_CODECS,
        SUPPORTED_WEIGHT_PLACEMENTS,
        ExpertPinMode,
        ExpertWarmupMode,
        HostCodecName,
        HostMemoryConfig,
        WeightPlacementMode,
    )
    from ayaka.configs.model import (
        ModelConfig,
        RopeScaling,
        RopeScalingKind,
        recommended_yarn_scaling,
    )
    from ayaka.configs.model_source import (
        SUPPORTED_PACK_CACHE_MODES,
        ModelSourceConfig,
        ModelTrustPolicy,
        PackCacheMode,
        RequestFormat,
    )
    from ayaka.configs.scheduler import (
        PreemptionPolicyName,
        SchedulerBackendName,
        SchedulerConfig,
        SchedulingPolicyName,
    )
    from ayaka.configs.server import (
        DEFAULT_PORT,
        DEFAULT_REASONING_EFFORT_BUDGETS,
        OverlongPolicy,
        ServerConfig,
    )
    from ayaka.configs.session import (
        DEFAULT_SESSION_MAX_BYTES,
        DEFAULT_SESSION_MAX_ENTRIES,
        DEFAULT_SESSION_TTL_SECONDS,
        SessionConfig,
    )
    from ayaka.configs.speculative import (
        SPECULATIVE_CONTROLLERS,
        SPECULATIVE_METHODS,
        SpeculativeConfig,
        SpeculativeController,
        SpeculativeMethod,
    )
    from ayaka.configs.tokenizer import (
        DetokBackend,
        DetokenizeParams,
        DetokUpdate,
        EncodeResult,
        SpecialTokenPolicyName,
        TokenizerConfig,
        TokenizerMode,
        TruncationSide,
        tokenizer_config_from_source,
    )

__all__ = [
    "DEFAULT_PORT",
    "DEFAULT_REASONING_EFFORT_BUDGETS",
    "DEFAULT_SESSION_MAX_BYTES",
    "DEFAULT_SESSION_MAX_ENTRIES",
    "DEFAULT_SESSION_TTL_SECONDS",
    "REMOVED_FLAGS",
    "SPECULATIVE_CONTROLLERS",
    "SPECULATIVE_METHODS",
    "SUPPORTED_EXPERT_PIN_MODES",
    "SUPPORTED_EXPERT_WARMUP_MODES",
    "SUPPORTED_HOST_CODECS",
    "SUPPORTED_PACK_CACHE_MODES",
    "SUPPORTED_WEIGHT_PLACEMENTS",
    "CacheConfig",
    "ConfigMixin",
    "DetokBackend",
    "DetokUpdate",
    "DetokenizeParams",
    "DeviceConfig",
    "EncodeResult",
    "EngineConfig",
    "ExpertPinMode",
    "ExpertWarmupMode",
    "FrozenMapping",
    "HostCodecName",
    "HostMemoryConfig",
    "KVDtypeMode",
    "ModelConfig",
    "ModelSourceConfig",
    "ModelTrustPolicy",
    "OverlongPolicy",
    "PackCacheMode",
    "PreemptionPolicyName",
    "RequestFormat",
    "RopeScaling",
    "RopeScalingKind",
    "SchedulerBackendName",
    "SchedulerConfig",
    "SchedulingPolicyName",
    "ServerConfig",
    "SessionConfig",
    "SpecialTokenPolicyName",
    "SpeculativeConfig",
    "SpeculativeController",
    "SpeculativeMethod",
    "StateCheckpointPolicy",
    "TokenizerConfig",
    "TokenizerMode",
    "TruncationSide",
    "WeightPlacementMode",
    "check_removed_flags",
    "freeze_mapping",
    "recommended_yarn_scaling",
    "tokenizer_config_from_source",
    "validate_buckets",
]

_EXPORTS = {
    "base": (
        "ConfigMixin",
        "FrozenMapping",
        "freeze_mapping",
        "validate_buckets",
    ),
    "cache": ("CacheConfig", "KVDtypeMode", "StateCheckpointPolicy"),
    "device": ("DeviceConfig",),
    "engine": ("REMOVED_FLAGS", "EngineConfig", "check_removed_flags"),
    "host_memory": (
        "SUPPORTED_EXPERT_PIN_MODES",
        "SUPPORTED_EXPERT_WARMUP_MODES",
        "SUPPORTED_HOST_CODECS",
        "SUPPORTED_WEIGHT_PLACEMENTS",
        "ExpertPinMode",
        "ExpertWarmupMode",
        "HostCodecName",
        "HostMemoryConfig",
        "WeightPlacementMode",
    ),
    "model": ("ModelConfig", "RopeScaling", "RopeScalingKind", "recommended_yarn_scaling"),
    "model_source": (
        "SUPPORTED_PACK_CACHE_MODES",
        "ModelSourceConfig",
        "ModelTrustPolicy",
        "PackCacheMode",
        "RequestFormat",
    ),
    "scheduler": (
        "PreemptionPolicyName",
        "SchedulerBackendName",
        "SchedulerConfig",
        "SchedulingPolicyName",
    ),
    "server": (
        "DEFAULT_PORT",
        "DEFAULT_REASONING_EFFORT_BUDGETS",
        "OverlongPolicy",
        "ServerConfig",
    ),
    "session": (
        "DEFAULT_SESSION_MAX_BYTES",
        "DEFAULT_SESSION_MAX_ENTRIES",
        "DEFAULT_SESSION_TTL_SECONDS",
        "SessionConfig",
    ),
    "speculative": (
        "SPECULATIVE_CONTROLLERS",
        "SPECULATIVE_METHODS",
        "SpeculativeConfig",
        "SpeculativeController",
        "SpeculativeMethod",
    ),
    "tokenizer": (
        "DetokBackend",
        "DetokUpdate",
        "DetokenizeParams",
        "EncodeResult",
        "SpecialTokenPolicyName",
        "TokenizerConfig",
        "TokenizerMode",
        "TruncationSide",
        "tokenizer_config_from_source",
    ),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
