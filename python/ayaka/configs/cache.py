"""How the KV cache is sized: block size, block count, dtype codec, and state checkpoints.

``CacheConfig`` is a frozen host value. It holds the user's choices only. The
geometry of a block (bytes per token, layers, heads) comes from the model, so
this module knows nothing about ``kvcache``; ``memory.plan_budget`` combines the
two and turns ``memory_ratio`` or ``num_blocks`` into a block count.

Block ``0`` of every pool is padding and never given to a request, which is why
an explicit block count has a floor of two.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Literal

from ayaka.configs.base import ConfigMixin
from ayaka.core.errors import ConfigError
from ayaka.utils.math_utils import div_ceil
from ayaka.utils.validation import require_bool, require_int, require_number

__all__ = [
    "CacheConfig",
    "KVDtypeMode",
    "SealKVGuardPolicy",
    "SealKVIndexLayout",
    "SealKVReadMode",
    "StateCheckpointPolicy",
]

type KVDtypeMode = Literal[
    "auto", "fp8", "sealkv_k4v4", "sealkv_k4v2", "sealkv_k2v2", "sealkv_v2_k4v2"
]
"""KV cache storage dtype policy: ``"auto"``, ``"fp8"``, or SealKV 4/2-bit codecs."""

type SealKVReadMode = Literal["full", "guard", "tail", "drop"]
"""Cold host-RAM read policy for SealKV Tiered mode."""

type SealKVGuardPolicy = Literal["certified", "calibrated"]
"""Guard bound policy for SealKV Tiered ``guard`` mode."""

type SealKVIndexLayout = Literal["compact", "tail", "guard_box4"]
"""Resident GPU index entry layout for SealKV Tiered."""

type StateCheckpointPolicy = Literal["fixed", "adaptive"]
"""Recurrent state checkpoint placement policy: ``"fixed"`` stride or ``"adaptive"``."""

_KV_DTYPE_MODES: Final = (
    "auto",
    "fp8",
    "sealkv_k4v4",
    "sealkv_k4v2",
    "sealkv_k2v2",
    "sealkv_v2_k4v2",
)
_SEALKV_READ_MODES: Final = ("full", "guard", "tail", "drop")
_SEALKV_GUARD_POLICIES: Final = ("certified", "calibrated")
_SEALKV_INDEX_LAYOUTS: Final = ("compact", "tail", "guard_box4")
_STATE_CHECKPOINT_POLICIES: Final = ("fixed", "adaptive")


@dataclass(frozen=True, slots=True)
class CacheConfig(ConfigMixin):
    """Block size, storage dtype codec, and memory budget of the paged KV cache.

    Attributes:
        block_size: Tokens per cache block.
        num_blocks: Fixed block count per pool, or ``None`` to derive it from
            ``memory_ratio``.
        memory_ratio: Fraction of the free memory measured before anything is
            loaded that the engine may use, in ``(0, 1]``.
        kv_reserve_tokens: Tokens of KV the engine must be able to hold for one
            request, or ``None`` for the model's own context length.
        prefix_cache: Share the KV of full prompt blocks between requests with the
            same prefix.
        kv_dtype: Opt-in KV cache storage mode: ``"auto"`` keeps the compute
            dtype unchanged; ``"fp8"`` halves KV cache VRAM using ``float8_e4m3fn``.
        kv_fp8_scale: Static scale applied when storing and reading FP8 KV values.
        state_checkpoint_stride: Store recurrent state checkpoints every N blocks
            on hybrid linear-attention models (>= 1), besides one near the end of every
            prompt. Each checkpoint interrupts the prefill of every recurrent layer and
            copies its state to the host, so a small stride makes long prompts slow.
        state_checkpoint_max_bytes: Host RAM byte ceiling for recurrent state
            checkpoints (0 disables state checkpointing).
    """

    block_size: int = 16
    num_blocks: int | None = None
    memory_ratio: float = 0.90
    kv_reserve_tokens: int | None = None
    prefix_cache: bool = True
    kv_dtype: KVDtypeMode = "auto"
    kv_fp8_scale: float = 1.0
    state_checkpoint_stride: int = 64
    state_checkpoint_max_bytes: int = 512 * 1024 * 1024
    state_checkpoint_policy: StateCheckpointPolicy = "adaptive"
    sealkv_tiered: bool = False
    sealkv_group_budget: int = 64
    sealkv_read_mode: SealKVReadMode = "guard"
    sealkv_guard_policy: SealKVGuardPolicy = "calibrated"
    sealkv_guard_eps: float = 0.05
    sealkv_index_layout: SealKVIndexLayout = "guard_box4"

    def __post_init__(self) -> None:
        require_int(self.block_size, "cache.block_size", minimum=1)
        require_bool(self.prefix_cache, "cache.prefix_cache")
        require_bool(self.sealkv_tiered, "cache.sealkv_tiered")
        require_int(self.sealkv_group_budget, "cache.sealkv_group_budget", minimum=1)
        if self.sealkv_read_mode not in _SEALKV_READ_MODES:
            raise ConfigError(
                "cache.sealkv_read_mode",
                "INVALID_CHOICE",
                f"must be one of {list(_SEALKV_READ_MODES)}, got {self.sealkv_read_mode!r}",
            )
        if self.sealkv_guard_policy not in _SEALKV_GUARD_POLICIES:
            raise ConfigError(
                "cache.sealkv_guard_policy",
                "INVALID_CHOICE",
                f"must be one of {list(_SEALKV_GUARD_POLICIES)}, got {self.sealkv_guard_policy!r}",
            )
        guard_eps = require_number(self.sealkv_guard_eps, "cache.sealkv_guard_eps")
        if not math.isfinite(guard_eps) or not (0.0 < guard_eps < 1.0):
            raise ConfigError(
                "cache.sealkv_guard_eps",
                "INVALID_RANGE",
                f"must be finite and in (0, 1), got {guard_eps}",
            )
        object.__setattr__(self, "sealkv_guard_eps", float(guard_eps))
        if self.sealkv_index_layout not in _SEALKV_INDEX_LAYOUTS:
            raise ConfigError(
                "cache.sealkv_index_layout",
                "INVALID_CHOICE",
                f"must be one of {list(_SEALKV_INDEX_LAYOUTS)}, got {self.sealkv_index_layout!r}",
            )
        if self.sealkv_read_mode == "tail" and self.sealkv_index_layout == "compact":
            raise ConfigError(
                "cache.sealkv_index_layout",
                "SEALKV_TIERED_TAIL_NEEDS_MEAN_V",
                "sealkv_read_mode='tail' requires sealkv_index_layout 'tail' or 'guard_box4'",
            )
        if self.kv_dtype not in _KV_DTYPE_MODES:
            raise ConfigError(
                "cache.kv_dtype",
                "INVALID_CHOICE",
                f"must be one of {list(_KV_DTYPE_MODES)}, got {self.kv_dtype!r}",
            )
        fp8_scale = require_number(self.kv_fp8_scale, "cache.kv_fp8_scale")
        if not math.isfinite(fp8_scale) or fp8_scale <= 0.0:
            raise ConfigError(
                "cache.kv_fp8_scale",
                "INVALID_RANGE",
                f"must be finite and positive, got {fp8_scale}",
            )
        object.__setattr__(self, "kv_fp8_scale", float(fp8_scale))
        require_int(self.state_checkpoint_stride, "cache.state_checkpoint_stride", minimum=1)
        require_int(self.state_checkpoint_max_bytes, "cache.state_checkpoint_max_bytes", minimum=0)
        if self.state_checkpoint_policy not in _STATE_CHECKPOINT_POLICIES:
            raise ConfigError(
                "cache.state_checkpoint_policy",
                "INVALID_CHOICE",
                f"must be one of {list(_STATE_CHECKPOINT_POLICIES)}, got "
                f"{self.state_checkpoint_policy!r}",
            )
        ratio = require_number(self.memory_ratio, "cache.memory_ratio")
        if not 0.0 < ratio <= 1.0:
            raise ConfigError(
                "cache.memory_ratio",
                "INVALID_RANGE",
                f"must be in (0, 1], got {ratio}",
            )
        object.__setattr__(self, "memory_ratio", ratio)
        if self.kv_reserve_tokens is not None:
            require_int(self.kv_reserve_tokens, "cache.kv_reserve_tokens", minimum=1)
        if self.num_blocks is None:
            return
        require_int(self.num_blocks, "cache.num_blocks", minimum=None)
        if self.num_blocks < 2:
            raise ConfigError(
                "cache.num_blocks",
                "NUM_BLOCKS_TOO_SMALL",
                f"must be >= 2 (block 0 is padding), got {self.num_blocks}",
            )
        if self.kv_reserve_tokens is not None:
            needed = div_ceil(self.kv_reserve_tokens, self.block_size)
            if needed > self.num_blocks - 1:
                raise ConfigError(
                    "cache.kv_reserve_tokens",
                    "RESERVE_EXCEEDS_BLOCKS",
                    f"{self.kv_reserve_tokens} tokens need {needed} blocks of "
                    f"{self.block_size}, but num_blocks={self.num_blocks} leaves "
                    f"{self.num_blocks - 1} after the padding block",
                )
