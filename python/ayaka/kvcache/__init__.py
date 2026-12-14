"""The KV and recurrent-state cache: block/slot geometry, storage, and ownership.

Public names are resolved from the module that defines them on first access, so
importing this package never loads torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.kvcache.blocks import Block, BlockPool
    from ayaka.kvcache.codecs import (
        WHT_INT4_SUPPORTED_HEAD_DIMS,
        Fp8HostCodec,
        HostCodec,
        RawHostCodec,
        WhtInt4HostCodec,
        resolve_host_codec,
    )
    from ayaka.kvcache.disk_store import (
        DISK_KV_ALIGN_BYTES,
        DiskEntryKind,
        DiskKVStats,
        DiskKVStore,
        direct_io_backend_name,
        probe_large_pages,
    )
    from ayaka.kvcache.host_store import HostKVStats, HostKVStore, LayerPromoteHandle
    from ayaka.kvcache.inflight import InFlightPrefixTracker
    from ayaka.kvcache.manager import KVCacheManager, KVCacheStats
    from ayaka.kvcache.prefix.base import PrefixCache, PrefixMatch
    from ayaka.kvcache.prefix.hash_cache import HashPrefixCache
    from ayaka.kvcache.pressure import PressureLevel, PressureThresholds, evaluate_pressure
    from ayaka.kvcache.resize import ResizePlan, plan_pool_resize
    from ayaka.kvcache.state_slots import (
        PADDING_STATE_SLOT,
        StateCheckpointStore,
        StateSlotPool,
    )
    from ayaka.kvcache.storage.pool import KVPool, LatentKVPool, RecurrentStatePool
    from ayaka.kvcache.storage.spec import (
        PADDING_BLOCK_ID,
        KVGroup,
        KVSpec,
        LatentKVGroup,
        LatentKVSpec,
        RecurrentStateGroup,
        RecurrentStateSpec,
    )
    from ayaka.kvcache.table import BlockTable

__all__ = [
    "DISK_KV_ALIGN_BYTES",
    "PADDING_BLOCK_ID",
    "PADDING_STATE_SLOT",
    "WHT_INT4_SUPPORTED_HEAD_DIMS",
    "Block",
    "BlockPool",
    "BlockTable",
    "DiskEntryKind",
    "DiskKVStats",
    "DiskKVStore",
    "Fp8HostCodec",
    "HashPrefixCache",
    "HostCodec",
    "HostKVStats",
    "HostKVStore",
    "InFlightPrefixTracker",
    "KVCacheManager",
    "KVCacheStats",
    "KVGroup",
    "KVPool",
    "KVSpec",
    "LatentKVGroup",
    "LatentKVPool",
    "LatentKVSpec",
    "LayerPromoteHandle",
    "PrefixCache",
    "PrefixMatch",
    "PressureLevel",
    "PressureThresholds",
    "RawHostCodec",
    "RecurrentStateGroup",
    "RecurrentStatePool",
    "RecurrentStateSpec",
    "ResizePlan",
    "StateCheckpointStore",
    "StateSlotPool",
    "WhtInt4HostCodec",
    "direct_io_backend_name",
    "evaluate_pressure",
    "plan_pool_resize",
    "probe_large_pages",
    "resolve_host_codec",
]

_EXPORTS = {
    "blocks": ("Block", "BlockPool"),
    "codecs": (
        "WHT_INT4_SUPPORTED_HEAD_DIMS",
        "Fp8HostCodec",
        "HostCodec",
        "RawHostCodec",
        "WhtInt4HostCodec",
        "resolve_host_codec",
    ),
    "disk_store": (
        "DISK_KV_ALIGN_BYTES",
        "DiskEntryKind",
        "DiskKVStats",
        "DiskKVStore",
        "direct_io_backend_name",
        "probe_large_pages",
    ),
    "host_store": ("HostKVStats", "HostKVStore", "LayerPromoteHandle"),
    "inflight": ("InFlightPrefixTracker",),
    "manager": ("KVCacheManager", "KVCacheStats"),
    "prefix.base": ("PrefixCache", "PrefixMatch"),
    "prefix.hash_cache": ("HashPrefixCache",),
    "pressure": ("PressureLevel", "PressureThresholds", "evaluate_pressure"),
    "resize": ("ResizePlan", "plan_pool_resize"),
    "state_slots": ("PADDING_STATE_SLOT", "StateCheckpointStore", "StateSlotPool"),
    "storage.pool": ("KVPool", "LatentKVPool", "RecurrentStatePool"),
    "storage.spec": (
        "PADDING_BLOCK_ID",
        "KVGroup",
        "KVSpec",
        "LatentKVGroup",
        "LatentKVSpec",
        "RecurrentStateGroup",
        "RecurrentStateSpec",
    ),
    "table": ("BlockTable",),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
