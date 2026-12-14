"""The KV and recurrent-state cache: block/slot geometry, storage, and ownership.

Public names are resolved from the module that defines them on first access, so
importing this package never loads torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.kvcache.arena import ArenaStats, BandKind, MoveOp, UnifiedArena
    from ayaka.kvcache.backend import (
        BlockLedgerBackend,
        NativeBlockLedgerBackend,
        NativePrefixBackend,
        PrefixBackend,
        PythonBlockLedgerBackend,
        PythonPrefixBackend,
        create_kv_backend,
        create_prefix_backend,
        native_kvcache_available,
    )
    from ayaka.kvcache.blocks import Block, BlockPool
    from ayaka.kvcache.codecs import (
        WHT_INT4_SUPPORTED_HEAD_DIMS,
        Fp8HostCodec,
        HostCodec,
        RawHostCodec,
        WhtInt4HostCodec,
        resolve_host_codec,
    )
    from ayaka.kvcache.host_store import HostKVStats, HostKVStore, LayerPromoteHandle
    from ayaka.kvcache.inflight import InFlightPrefixTracker
    from ayaka.kvcache.manager import KVCacheManager, KVCacheStats
    from ayaka.kvcache.prefix.base import PrefixCache, PrefixMatch
    from ayaka.kvcache.prefix.hash_cache import HashPrefixCache
    from ayaka.kvcache.pressure import PressureLevel, PressureThresholds, evaluate_pressure
    from ayaka.kvcache.resize import ResizePlan, plan_pool_resize
    from ayaka.kvcache.sparse_window import (
        SparseWindowController,
        SparseWindowSelection,
        SphereBlockSummary,
        apply_successor_cofetch,
        build_sphere_index,
        sphere_score_blocks,
    )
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
        LoopShareBinding,
        RecurrentStateGroup,
        RecurrentStateSpec,
        SparseIndexCodec,
        SparseIndexGroup,
        SparseIndexSpec,
    )
    from ayaka.kvcache.table import BlockTable

__all__ = [
    "PADDING_BLOCK_ID",
    "PADDING_STATE_SLOT",
    "WHT_INT4_SUPPORTED_HEAD_DIMS",
    "ArenaStats",
    "BandKind",
    "Block",
    "BlockLedgerBackend",
    "BlockPool",
    "BlockTable",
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
    "LoopShareBinding",
    "MoveOp",
    "NativeBlockLedgerBackend",
    "NativePrefixBackend",
    "PrefixBackend",
    "PrefixCache",
    "PrefixMatch",
    "PressureLevel",
    "PressureThresholds",
    "PythonBlockLedgerBackend",
    "PythonPrefixBackend",
    "RawHostCodec",
    "RecurrentStateGroup",
    "RecurrentStatePool",
    "RecurrentStateSpec",
    "ResizePlan",
    "SparseIndexCodec",
    "SparseIndexGroup",
    "SparseIndexSpec",
    "SparseWindowController",
    "SparseWindowSelection",
    "SphereBlockSummary",
    "StateCheckpointStore",
    "StateSlotPool",
    "UnifiedArena",
    "WhtInt4HostCodec",
    "apply_successor_cofetch",
    "build_sphere_index",
    "create_kv_backend",
    "create_prefix_backend",
    "evaluate_pressure",
    "native_kvcache_available",
    "plan_pool_resize",
    "resolve_host_codec",
    "sphere_score_blocks",
]

_EXPORTS = {
    "arena": ("ArenaStats", "BandKind", "MoveOp", "UnifiedArena"),
    "backend": (
        "BlockLedgerBackend",
        "NativeBlockLedgerBackend",
        "NativePrefixBackend",
        "PrefixBackend",
        "PythonBlockLedgerBackend",
        "PythonPrefixBackend",
        "create_kv_backend",
        "create_prefix_backend",
        "native_kvcache_available",
    ),
    "blocks": ("Block", "BlockPool"),
    "codecs": (
        "WHT_INT4_SUPPORTED_HEAD_DIMS",
        "Fp8HostCodec",
        "HostCodec",
        "RawHostCodec",
        "WhtInt4HostCodec",
        "resolve_host_codec",
    ),
    "host_store": ("HostKVStats", "HostKVStore", "LayerPromoteHandle"),
    "inflight": ("InFlightPrefixTracker",),
    "manager": ("KVCacheManager", "KVCacheStats"),
    "prefix.base": ("PrefixCache", "PrefixMatch"),
    "prefix.hash_cache": ("HashPrefixCache",),
    "pressure": ("PressureLevel", "PressureThresholds", "evaluate_pressure"),
    "resize": ("ResizePlan", "plan_pool_resize"),
    "sparse_window": (
        "SparseWindowController",
        "SparseWindowSelection",
        "SphereBlockSummary",
        "apply_successor_cofetch",
        "build_sphere_index",
        "sphere_score_blocks",
    ),
    "state_slots": ("PADDING_STATE_SLOT", "StateCheckpointStore", "StateSlotPool"),
    "storage.pool": ("KVPool", "LatentKVPool", "RecurrentStatePool"),
    "storage.spec": (
        "PADDING_BLOCK_ID",
        "KVGroup",
        "KVSpec",
        "LatentKVGroup",
        "LatentKVSpec",
        "LoopShareBinding",
        "RecurrentStateGroup",
        "RecurrentStateSpec",
        "SparseIndexCodec",
        "SparseIndexGroup",
        "SparseIndexSpec",
    ),
    "table": ("BlockTable",),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
