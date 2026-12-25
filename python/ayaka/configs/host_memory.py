"""Host-RAM KV cache tiering configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, cast

from ayaka.configs.base import ConfigMixin
from ayaka.core.errors import ConfigError
from ayaka.utils.validation import require_int, require_number

__all__ = [
    "SUPPORTED_EXPERT_PIN_MODES",
    "SUPPORTED_EXPERT_WARMUP_MODES",
    "SUPPORTED_HOST_CODECS",
    "ExpertPinMode",
    "ExpertWarmupMode",
    "HostCodecName",
    "HostMemoryConfig",
]

type HostCodecName = Literal["raw", "fp8", "wht_int4"]
type ExpertPinMode = Literal["auto", "staging", "all"]
type ExpertWarmupMode = Literal["async", "lazy", "none"]

#: Supported host-RAM KV codec names.
SUPPORTED_HOST_CODECS: Final[tuple[HostCodecName, ...]] = ("raw", "fp8", "wht_int4")
#: Supported host expert page-locking strategies.
SUPPORTED_EXPERT_PIN_MODES: Final[tuple[ExpertPinMode, ...]] = ("auto", "staging", "all")
#: Supported startup warm-up modes for PagedExpertPool.
SUPPORTED_EXPERT_WARMUP_MODES: Final[tuple[ExpertWarmupMode, ...]] = ("async", "lazy", "none")


@dataclass(frozen=True, slots=True)
class HostMemoryConfig(ConfigMixin):
    """Settings for offloading evicted KV blocks to pinned or pageable host RAM.

    Host KV tiering is opt-in (``enabled=False`` by default) so machines with tight
    host RAM or missing GPU bandwidth measurements never allocate host pools unasked.

    Attributes:
        enabled: Whether host-RAM KV offloading and promotion are active.
        ram_keep_fraction: Share of available/cgroup host RAM left untouched for the
            operating system and other processes, in ``[0.05, 0.90]``.
        max_host_kv_mb: Optional hard cap on host KV storage in MiB; ``None`` derives
            the ceiling solely from available host/cgroup RAM and ``ram_keep_fraction``.
        pinned: Whether to request CUDA pinned (page-locked) host buffers.
        allow_pageable: Whether to fall back to pageable host memory when pinned
            allocation fails on CPU-only hosts or under strict ``RLIMIT_MEMLOCK``.
        max_inflight_offloads: Bounded queue depth for asynchronous write-behind
            offloads before applying backpressure.
        host_codec: Opt-in host-RAM compression codec (``"raw"``, ``"fp8"``, or
            ``"wht_int4"``). Defaults to lossless ``"raw"``.
        paged_expert_slots: Device slots that the experts of all MoE layers share; ``0`` keeps every
            expert on the device.
        paged_expert_lookahead: MoE layers ahead of which a captured decode step expects experts and
            copies them to the device; ``0`` copies an expert only once a layer has routed to it.
            Needs ``paged_expert_slots`` and the native library. It never changes the tokens.
        paged_expert_host_threads: Host threads that evaluate a missing FP8 expert while the device
            works on the others, instead of waiting for its copy; ``0`` copies every missing expert.
            Needs ``paged_expert_slots``, BF16 and the native library. The host rounds differently
            in the last bit now and then, so greedy tokens may depend on what was on the device.
    """

    enabled: bool = False
    ram_keep_fraction: float = 0.20
    max_host_kv_mb: int | None = None
    pinned: bool = True
    allow_pageable: bool = False
    max_inflight_offloads: int = 8
    host_codec: HostCodecName = "raw"
    disk_kv_dir: str | None = None
    disk_kv_max_mb: int = 8192
    disk_kv_tenant_max_mb: int | None = None
    disk_kv_ttl_seconds: float | None = None
    disk_kv_fsync: bool = False
    paged_expert_slots: int = 0
    paged_expert_lookahead: int = 0
    paged_expert_host_threads: int = 0
    expert_host_compute_max_rows: int = 1
    expert_pin_mode: ExpertPinMode = "auto"
    expert_warmup: ExpertWarmupMode = "async"
    mlp_vram_fraction: float = 1.0
    mlp_stream_chunks: int = 2
    offload_embed_to_host: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(cast("object", self.enabled), bool):
            raise TypeError("host_memory.enabled must be a bool")
        if not isinstance(cast("object", self.pinned), bool):
            raise TypeError("host_memory.pinned must be a bool")
        if not isinstance(cast("object", self.allow_pageable), bool):
            raise TypeError("host_memory.allow_pageable must be a bool")
        keep = require_number(self.ram_keep_fraction, "host_memory.ram_keep_fraction")
        if not 0.05 <= keep <= 0.90:
            raise ConfigError(
                "host_memory.ram_keep_fraction",
                "INVALID_RANGE",
                f"ram_keep_fraction must be in [0.05, 0.90], got {keep}",
            )
        object.__setattr__(self, "ram_keep_fraction", keep)
        if self.max_host_kv_mb is not None:
            require_int(self.max_host_kv_mb, "host_memory.max_host_kv_mb", minimum=1)
        require_int(self.max_inflight_offloads, "host_memory.max_inflight_offloads", minimum=1)
        if not isinstance(cast("object", self.host_codec), str):
            raise TypeError("host_memory.host_codec must be a str")
        if self.host_codec not in SUPPORTED_HOST_CODECS:
            raise ConfigError(
                "host_memory.host_codec",
                "INVALID_VALUE",
                f"host_codec must be one of {list(SUPPORTED_HOST_CODECS)}, got {self.host_codec!r}",
            )
        if self.disk_kv_dir is not None:
            if not isinstance(cast("object", self.disk_kv_dir), str):
                raise TypeError("host_memory.disk_kv_dir must be a str or None")
            if not self.disk_kv_dir.strip():
                raise ConfigError(
                    "host_memory.disk_kv_dir",
                    "INVALID_VALUE",
                    "disk_kv_dir must not be empty when set",
                )
        require_int(self.disk_kv_max_mb, "host_memory.disk_kv_max_mb", minimum=1)
        if self.disk_kv_tenant_max_mb is not None:
            require_int(self.disk_kv_tenant_max_mb, "host_memory.disk_kv_tenant_max_mb", minimum=1)
        if self.disk_kv_ttl_seconds is not None:
            ttl = require_number(self.disk_kv_ttl_seconds, "host_memory.disk_kv_ttl_seconds")
            if ttl <= 0.0:
                raise ConfigError(
                    "host_memory.disk_kv_ttl_seconds",
                    "INVALID_RANGE",
                    f"disk_kv_ttl_seconds must be positive when set, got {ttl}",
                )
            object.__setattr__(self, "disk_kv_ttl_seconds", ttl)
        if not isinstance(cast("object", self.disk_kv_fsync), bool):
            raise TypeError("host_memory.disk_kv_fsync must be a bool")
        require_int(self.paged_expert_slots, "host_memory.paged_expert_slots", minimum=0)
        for name in ("paged_expert_lookahead", "paged_expert_host_threads"):
            value = require_int(getattr(self, name), f"host_memory.{name}", minimum=0)
            if value > 0 and self.paged_expert_slots == 0:
                raise ConfigError(
                    f"host_memory.{name}", "REQUIRED", f"{name} needs paged_expert_slots > 0"
                )
        require_int(
            self.expert_host_compute_max_rows,
            "host_memory.expert_host_compute_max_rows",
            minimum=0,
        )
        if not isinstance(cast("object", self.expert_pin_mode), str):
            raise TypeError("host_memory.expert_pin_mode must be a str")
        if self.expert_pin_mode not in SUPPORTED_EXPERT_PIN_MODES:
            raise ConfigError(
                "host_memory.expert_pin_mode",
                "INVALID_VALUE",
                f"expert_pin_mode must be one of {list(SUPPORTED_EXPERT_PIN_MODES)}, "
                f"got {self.expert_pin_mode!r}",
            )
        if not isinstance(cast("object", self.expert_warmup), str):
            raise TypeError("host_memory.expert_warmup must be a str")
        if self.expert_warmup not in SUPPORTED_EXPERT_WARMUP_MODES:
            raise ConfigError(
                "host_memory.expert_warmup",
                "INVALID_VALUE",
                f"expert_warmup must be one of {list(SUPPORTED_EXPERT_WARMUP_MODES)}, "
                f"got {self.expert_warmup!r}",
            )
        mlp_frac = require_number(self.mlp_vram_fraction, "host_memory.mlp_vram_fraction")
        if not 0.0 <= mlp_frac <= 1.0:
            raise ConfigError(
                "host_memory.mlp_vram_fraction",
                "INVALID_RANGE",
                f"mlp_vram_fraction must be in [0.0, 1.0], got {mlp_frac}",
            )
        object.__setattr__(self, "mlp_vram_fraction", mlp_frac)
        require_int(self.mlp_stream_chunks, "host_memory.mlp_stream_chunks", minimum=1)
        if self.offload_embed_to_host is not None and not isinstance(
            cast("object", self.offload_embed_to_host), bool
        ):
            raise TypeError("host_memory.offload_embed_to_host must be a bool or None")
