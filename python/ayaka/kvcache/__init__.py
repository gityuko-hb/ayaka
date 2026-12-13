"""The KV and recurrent-state cache: block/slot geometry, storage, and ownership.

Public names are resolved from the module that defines them on first access, so
importing this package never loads torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.kvcache.arena import ArenaStats, BandKind, MoveOp, UnifiedArena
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
    from ayaka.kvcache.sealkv import (
        SEALKV_BLOCK_SIZE,
        SEALKV_CODECS,
        SEALKV_DEFAULT_SEED,
        SEALKV_K2V2_CODEC,
        SEALKV_K4V2_CODEC,
        SEALKV_K4V4_CODEC,
        SEALKV_RDMA_PAGE_ALIGN,
        SEALKV_SUPPORTED_HEAD_DIMS,
        RdmaSlabDescriptor,
        SealKVBuffers,
        SealKVPool,
        SealKVSpec,
        sealkv_block_stride_bytes,
        sealkv_codec_bits,
        sealkv_decode_reference,
        sealkv_ragged_reference,
        sealkv_rdma_aligned_stride,
        sealkv_record_bytes,
        sealkv_seal_reference,
        sealkv_unseal_reference,
    )
    from ayaka.kvcache.sealkv_manager import (
        SealKVAdmitResult,
        SealKVManagerStats,
        SealKVSessionManager,
        SealKVStepAdapter,
    )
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
    from ayaka.kvcache.state_verify import (
        LayerFactorBuffers,
        LinearVerifyScratch,
        LinearVerifyStepAdapter,
        PendingGDNCommit,
        factor_bytes_per_token,
        snapshot_bytes_per_token,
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
    "SEALKV_BLOCK_SIZE",
    "SEALKV_CODECS",
    "SEALKV_DEFAULT_SEED",
    "SEALKV_K2V2_CODEC",
    "SEALKV_K4V2_CODEC",
    "SEALKV_K4V4_CODEC",
    "SEALKV_RDMA_PAGE_ALIGN",
    "SEALKV_SUPPORTED_HEAD_DIMS",
    "WHT_INT4_SUPPORTED_HEAD_DIMS",
    "ArenaStats",
    "BandKind",
    "Block",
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
    "LayerFactorBuffers",
    "LayerPromoteHandle",
    "LinearVerifyScratch",
    "LinearVerifyStepAdapter",
    "LoopShareBinding",
    "MoveOp",
    "PendingGDNCommit",
    "PrefixCache",
    "PrefixMatch",
    "PressureLevel",
    "PressureThresholds",
    "RawHostCodec",
    "RdmaSlabDescriptor",
    "RecurrentStateGroup",
    "RecurrentStatePool",
    "RecurrentStateSpec",
    "ResizePlan",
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
    "WhtInt4HostCodec",
    "apply_successor_cofetch",
    "build_sphere_index",
    "evaluate_pressure",
    "factor_bytes_per_token",
    "plan_pool_resize",
    "resolve_host_codec",
    "sealkv_block_stride_bytes",
    "sealkv_codec_bits",
    "sealkv_decode_reference",
    "sealkv_ragged_reference",
    "sealkv_rdma_aligned_stride",
    "sealkv_record_bytes",
    "sealkv_seal_reference",
    "sealkv_unseal_reference",
    "snapshot_bytes_per_token",
    "sphere_score_blocks",
]

_EXPORTS = {
    "arena": ("ArenaStats", "BandKind", "MoveOp", "UnifiedArena"),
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
        "sealkv_decode_reference",
        "sealkv_ragged_reference",
        "sealkv_rdma_aligned_stride",
        "sealkv_record_bytes",
        "sealkv_seal_reference",
        "sealkv_unseal_reference",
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
