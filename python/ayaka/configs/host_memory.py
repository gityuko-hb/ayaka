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
    "SUPPORTED_WEIGHT_PLACEMENTS",
    "SUPPORTED_WEIGHT_RESIDENCY_MODES",
    "ExpertPinMode",
    "ExpertWarmupMode",
    "HostCodecName",
    "HostMemoryConfig",
    "WeightPlacementMode",
    "WeightResidencyMode",
]

type HostCodecName = Literal["raw", "fp8", "wht_int4"]
type ExpertPinMode = Literal["auto", "staging", "all"]
type ExpertWarmupMode = Literal["async", "lazy", "none"]
type WeightPlacementMode = Literal["off", "auto"]
type WeightResidencyMode = Literal["auto", "resident", "prefetch", "mmap"]

#: Supported host-RAM KV codec names.
SUPPORTED_HOST_CODECS: Final[tuple[HostCodecName, ...]] = ("raw", "fp8", "wht_int4")
#: Supported host expert page-locking strategies.
SUPPORTED_EXPERT_PIN_MODES: Final[tuple[ExpertPinMode, ...]] = ("auto", "staging", "all")
#: Supported startup warm-up modes for PagedExpertPool.
SUPPORTED_EXPERT_WARMUP_MODES: Final[tuple[ExpertWarmupMode, ...]] = ("async", "lazy", "none")
#: Supported ways to decide which memory owns each weight.
SUPPORTED_WEIGHT_PLACEMENTS: Final[tuple[WeightPlacementMode, ...]] = ("off", "auto")
#: Supported host residency strategies when loading packed weights (AYPK01).
SUPPORTED_WEIGHT_RESIDENCY_MODES: Final[tuple[WeightResidencyMode, ...]] = (
    "auto",
    "resident",
    "prefetch",
    "mmap",
)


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
        weight_placement: ``"auto"`` plans one owner for every weight, device, host RAM or
            checkpoint file, from the memory this machine has
            (:func:`~ayaka.memory.placement.plan_placement`). ``"off"`` keeps all weights on the
            device unless ``paged_expert_slots`` or ``mlp_vram_fraction`` say otherwise.
        weight_file_tier: Whether ``"auto"`` may leave weights that do not fit the RAM in the
            checkpoint file and read them when a step needs them.
        weight_ram_keep_mb: Host RAM in MiB that ``"auto"`` leaves for the rest of the machine.
        mlp_host_rows: With ``"auto"``, most rows of a step whose dense layers in host RAM run on
            the CPU instead of being copied to the device. ``0`` never does; ``None`` measures
            the machine at start-up and picks the count up to which the CPU is faster. Tokens can
            differ from those of the device, because the CPU rounds its products differently.
        expert_ranking: With ``"auto"``, a JSON file that maps the names of expert units to
            numbers. The device owns the experts with the highest ones. ``None`` spreads the
            device's share evenly over the layers.
        offload_head_to_host: Whether an untied output head indexed by ``device.pruned_head``
            should move to pinned Host-UVA RAM so Stage 5 fetches only surviving rows over PCIe.
            ``None`` (default) enables it automatically when VRAM is under weight pressure (paged
            experts, ``mlp_vram_fraction < 1.0``, or ``weight_placement="auto"`` when weights spill
            to host), and keeps the head on GPU when all weights fit in VRAM. ``True`` and
            ``False`` force it explicitly.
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
    weight_residency: WeightResidencyMode = "auto"
    mlp_vram_fraction: float = 1.0
    mlp_stream_chunks: int = 2
    offload_embed_to_host: bool | None = None
    offload_head_to_host: bool | None = None
    weight_placement: WeightPlacementMode = "off"
    weight_file_tier: bool = False
    weight_ram_keep_mb: int = 4096
    mlp_host_rows: int | None = 0
    expert_ranking: str | None = None
    flashcore_arena: bool = False
    flashcore_lookahead: int = 0
    flashcore_top_k_blocks: int = 128
    flashcore_verify_crc: bool = False
    flashcore_index_per_kv_head: bool | None = None

    @property
    def places_weights(self) -> bool:
        """Whether a plan decides which memory owns each weight."""
        return self.weight_placement == "auto"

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
        lookahead = require_int(
            self.paged_expert_lookahead, "host_memory.paged_expert_lookahead", minimum=0
        )
        if lookahead > 0 and self.paged_expert_slots == 0:
            raise ConfigError(
                "host_memory.paged_expert_lookahead",
                "REQUIRED",
                "paged_expert_lookahead needs paged_expert_slots > 0",
            )
        host_threads = require_int(
            self.paged_expert_host_threads, "host_memory.paged_expert_host_threads", minimum=0
        )
        if host_threads > 0 and self.paged_expert_slots == 0 and not self.places_weights:
            raise ConfigError(
                "host_memory.paged_expert_host_threads",
                "REQUIRED",
                "paged_expert_host_threads needs paged_expert_slots > 0 or weight_placement='auto'",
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
        if not isinstance(cast("object", self.weight_residency), str):
            raise TypeError("host_memory.weight_residency must be a str")
        if self.weight_residency not in SUPPORTED_WEIGHT_RESIDENCY_MODES:
            raise ConfigError(
                "host_memory.weight_residency",
                "INVALID_VALUE",
                f"weight_residency must be one of {list(SUPPORTED_WEIGHT_RESIDENCY_MODES)}, "
                f"got {self.weight_residency!r}",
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
        if self.offload_head_to_host is not None and not isinstance(
            cast("object", self.offload_head_to_host), bool
        ):
            raise TypeError("host_memory.offload_head_to_host must be a bool or None")
        if not isinstance(cast("object", self.flashcore_arena), bool):
            raise TypeError("host_memory.flashcore_arena must be a bool")
        require_int(self.flashcore_lookahead, "host_memory.flashcore_lookahead", minimum=0)
        require_int(self.flashcore_top_k_blocks, "host_memory.flashcore_top_k_blocks", minimum=1)
        if not isinstance(cast("object", self.flashcore_verify_crc), bool):
            raise TypeError("host_memory.flashcore_verify_crc must be a bool")
        if self.flashcore_index_per_kv_head is not None and not isinstance(
            cast("object", self.flashcore_index_per_kv_head), bool
        ):
            raise TypeError("host_memory.flashcore_index_per_kv_head must be a bool or None")
        self._check_weight_placement()

    def _check_weight_placement(self) -> None:
        if self.weight_placement not in SUPPORTED_WEIGHT_PLACEMENTS:
            raise ConfigError(
                "host_memory.weight_placement",
                "INVALID_VALUE",
                f"weight_placement must be one of {list(SUPPORTED_WEIGHT_PLACEMENTS)}, "
                f"got {self.weight_placement!r}",
            )
        if not isinstance(cast("object", self.weight_file_tier), bool):
            raise TypeError("host_memory.weight_file_tier must be a bool")
        require_int(self.weight_ram_keep_mb, "host_memory.weight_ram_keep_mb", minimum=0)
        if self.mlp_host_rows is not None:
            require_int(self.mlp_host_rows, "host_memory.mlp_host_rows", minimum=0)
        if self.expert_ranking is not None and not self.expert_ranking.strip():
            raise ConfigError(
                "host_memory.expert_ranking", "INVALID_VALUE", "expert_ranking must not be empty"
            )
        if not self.places_weights:
            if self.expert_ranking is not None:
                raise ConfigError(
                    "host_memory.expert_ranking",
                    "NEEDS_WEIGHT_PLACEMENT",
                    "expert_ranking needs weight_placement='auto', which chooses the experts",
                )
            if self.mlp_host_rows != 0:
                raise ConfigError(
                    "host_memory.mlp_host_rows",
                    "NEEDS_WEIGHT_PLACEMENT",
                    "mlp_host_rows needs weight_placement='auto', which keeps layers in host RAM",
                )
            if self.weight_file_tier:
                raise ConfigError(
                    "host_memory.weight_file_tier",
                    "NEEDS_WEIGHT_PLACEMENT",
                    "weight_file_tier needs weight_placement='auto', which decides what stays in "
                    "the file",
                )
            return
        manual = {
            "paged_expert_slots": self.paged_expert_slots > 0,
            "mlp_vram_fraction": self.mlp_vram_fraction < 1.0,
            "offload_embed_to_host": self.offload_embed_to_host is not None,
            "enabled (host KV)": self.enabled,
        }
        if clashes := [name for name, is_set in manual.items() if is_set]:
            raise ConfigError(
                "host_memory.weight_placement",
                "PLACEMENT_CONFLICT",
                "weight_placement='auto' decides where the weights live and plans the host RAM; "
                f"unset {', '.join(clashes)}",
            )
