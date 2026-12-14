"""The KV and recurrent-state cache: block/slot geometry, storage, and ownership.

Public names are resolved from the module that defines them on first access, so
importing this package never loads torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.kvcache.arena import (
        ArenaStats,
        BandKind,
        MoveOp,
        UnifiedArena,
    )
    from ayaka.kvcache.backend import (
        BlockLedgerBackend,
        create_kv_backend,
        create_prefix_backend,
        native_kvcache_available,
        NativeBlockLedgerBackend,
        NativePrefixBackend,
        PrefixBackend,
        PythonBlockLedgerBackend,
        PythonPrefixBackend,
    )
    from ayaka.kvcache.blocks import (
        Block,
        BlockPool,
    )
    from ayaka.kvcache.codecs import (
        Fp8HostCodec,
        HostCodec,
        RawHostCodec,
        resolve_host_codec,
        WHT_INT4_SUPPORTED_HEAD_DIMS,
        WhtInt4HostCodec,
    )
    from ayaka.kvcache.disk_store import (
        direct_io_backend_name,
        DISK_KV_ALIGN_BYTES,
        DiskEntryKind,
        DiskKVStats,
        DiskKVStore,
        probe_large_pages,
    )
    from ayaka.kvcache.host_store import (
        HostKVStats,
        HostKVStore,
        LayerPromoteHandle,
    )
    from ayaka.kvcache.inflight import (
        InFlightPrefixTracker,
    )
    from ayaka.kvcache.manager import (
        KVCacheManager,
        KVCacheStats,
    )
    from ayaka.kvcache.prefix.base import (
        PrefixCache,
        PrefixMatch,
    )
    from ayaka.kvcache.prefix.hash_cache import (
        HashPrefixCache,
    )
    from ayaka.kvcache.pressure import (
        evaluate_pressure,
        PressureLevel,
        PressureThresholds,
    )
    from ayaka.kvcache.resize import (
        plan_pool_resize,
        ResizePlan,
    )
    from ayaka.kvcache.sealkv import (
        RdmaSlabDescriptor,
        SEALKV_BLOCK_SIZE,
        sealkv_block_stride_bytes,
        sealkv_codec_bits,
        SEALKV_CODECS,
        SEALKV_DEFAULT_SEED,
        SEALKV_K2V2_CODEC,
        SEALKV_K4V2_CODEC,
        SEALKV_K4V4_CODEC,
        sealkv_rdma_aligned_stride,
        SEALKV_RDMA_PAGE_ALIGN,
        sealkv_record_bytes,
        SEALKV_SUPPORTED_HEAD_DIMS,
        SealKVBuffers,
        SealKVPool,
        SealKVSpec,
    )
    from ayaka.kvcache.sealkv_manager import (
        SealKVAdmitResult,
        SealKVManagerStats,
        SealKVSessionManager,
        SealKVStepAdapter,
    )
    from ayaka.kvcache.sparse_window import (
        apply_successor_cofetch,
        build_sphere_index,
        SparseWindowController,
        SparseWindowSelection,
        sphere_score_blocks,
        SphereBlockSummary,
    )
    from ayaka.kvcache.state_slots import (
        PADDING_STATE_SLOT,
        StateCheckpointStore,
        StateSlotPool,
    )
    from ayaka.kvcache.state_verify import (
        factor_bytes_per_token,
        LayerFactorBuffers,
        LinearVerifyScratch,
        LinearVerifyStepAdapter,
        PendingGDNCommit,
        snapshot_bytes_per_token,
    )
    from ayaka.kvcache.storage.pool import (
        KVPool,
        LatentKVPool,
        RecurrentStatePool,
    )
    from ayaka.kvcache.storage.spec import (
        KVGroup,
        KVSpec,
        LatentKVGroup,
        LatentKVSpec,
        LoopShareBinding,
        PADDING_BLOCK_ID,
        RecurrentStateGroup,
        RecurrentStateSpec,
        SparseIndexCodec,
        SparseIndexGroup,
        SparseIndexSpec,
    )
    from ayaka.kvcache.table import (
        BlockTable,
    )

__all__ = [
    "ArenaStats",
    "BandKind",
    "Block",
    "BlockLedgerBackend",
    "BlockPool",
    "BlockTable",
    "DISK_KV_ALIGN_BYTES",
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
    "LayerFactorBuffers",
    "LayerPromoteHandle",
    "LinearVerifyScratch",
    "LinearVerifyStepAdapter",
    "LoopShareBinding",
    "MoveOp",
    "NativeBlockLedgerBackend",
    "NativePrefixBackend",
    "PADDING_BLOCK_ID",
    "PADDING_STATE_SLOT",
    "PendingGDNCommit",
    "PrefixBackend",
    "PrefixCache",
    "PrefixMatch",
    "PressureLevel",
    "PressureThresholds",
    "PythonBlockLedgerBackend",
    "PythonPrefixBackend",
    "RawHostCodec",
    "RdmaSlabDescriptor",
    "RecurrentStateGroup",
    "RecurrentStatePool",
    "RecurrentStateSpec",
    "ResizePlan",
    "SEALKV_BLOCK_SIZE",
    "SEALKV_CODECS",
    "SEALKV_DEFAULT_SEED",
    "SEALKV_K2V2_CODEC",
    "SEALKV_K4V2_CODEC",
    "SEALKV_K4V4_CODEC",
    "SEALKV_RDMA_PAGE_ALIGN",
    "SEALKV_SUPPORTED_HEAD_DIMS",
    "SealKVAdmitResult",
    "SealKVBuffers",
    "SealKVManagerStats",
    "SealKVPool",
    "SealKVSessionManager",
    "SealKVSpec",
    "SealKVStepAdapter",
    "SparseIndexCodec",
    "SparseIndexGroup",
    "SparseIndexSpec",
    "SparseWindowController",
    "SparseWindowSelection",
    "SphereBlockSummary",
    "StateCheckpointStore",
    "StateSlotPool",
    "UnifiedArena",
    "WHT_INT4_SUPPORTED_HEAD_DIMS",
    "WhtInt4HostCodec",
    "apply_successor_cofetch",
    "build_sphere_index",
    "create_kv_backend",
    "create_prefix_backend",
    "direct_io_backend_name",
    "evaluate_pressure",
    "factor_bytes_per_token",
    "native_kvcache_available",
    "plan_pool_resize",
    "probe_large_pages",
    "resolve_host_codec",
    "sealkv_block_stride_bytes",
    "sealkv_codec_bits",
    "sealkv_rdma_aligned_stride",
    "sealkv_record_bytes",
    "snapshot_bytes_per_token",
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
    "sealkv": (
        "SEALKV_BLOCK_SIZE",
        "SEALKV_CODECS",
        "SEALKV_DEFAULT_SEED",
        "SEALKV_K2V2_CODEC",
        "SEALKV_K4V2_CODEC",
        "SEALKV_K4V4_CODEC",
        "SEALKV_RDMA_PAGE_ALIGN",
        "SEALKV_SUPPORTED_HEAD_DIMS",
        "RdmaSlabDescriptor",
        "SealKVBuffers",
        "SealKVPool",
        "SealKVSpec",
        "sealkv_block_stride_bytes",
        "sealkv_codec_bits",
        "sealkv_rdma_aligned_stride",
        "sealkv_record_bytes",
    ),
    "sealkv_manager": (
        "SealKVAdmitResult",
        "SealKVManagerStats",
        "SealKVSessionManager",
        "SealKVStepAdapter",
    ),
    "sparse_window": (
        "SparseWindowController",
        "SparseWindowSelection",
        "SphereBlockSummary",
        "apply_successor_cofetch",
        "build_sphere_index",
        "sphere_score_blocks",
    ),
    "state_slots": ("PADDING_STATE_SLOT", "StateCheckpointStore", "StateSlotPool"),
    "state_verify": (
        "LayerFactorBuffers",
        "LinearVerifyScratch",
        "LinearVerifyStepAdapter",
        "PendingGDNCommit",
        "factor_bytes_per_token",
        "snapshot_bytes_per_token",
    ),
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
