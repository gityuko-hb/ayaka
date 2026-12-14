"""Unit tests for SparseIndexSpec, LoopShareBinding, and GLM-5.4 2-pass KV topology."""

from __future__ import annotations

import pytest

from ayaka.core.types import KVLayoutKind, RequestId
from ayaka.kvcache.manager import KVCacheManager
from ayaka.kvcache.prefix.hash_cache import HashPrefixCache
from ayaka.kvcache.prefix.hashing import ChainRoot
from ayaka.kvcache.storage.spec import (
    KVGroup,
    KVSpec,
    LatentKVGroup,
    LatentKVSpec,
    LoopShareBinding,
    SparseIndexGroup,
    SparseIndexSpec,
)
from ayaka.utils.dtypes import DType

pytestmark = pytest.mark.unit


@pytest.mark.unit
def test_sparse_index_spec_and_loop_share_binding_validation_and_sizing() -> None:
    sphere = SparseIndexSpec(
        num_layers=1,
        num_kv_heads=1,
        head_dim=256,
        block_size=16,
        index_codec="sphere_int4",
        rope_dim=64,
        beta=0.10,
        cofetch_hops=1,
    )
    # 256 // 2 + 8 = 136 bytes per head per block (7.53x smaller than BF16 min/max).
    assert sphere.bytes_per_block() == 136
    assert sphere.fixed_bytes() == 0

    dsa = SparseIndexSpec(
        num_layers=2,
        num_kv_heads=4,
        head_dim=64,
        block_size=16,
        index_codec="dsa_indexer",
    )
    assert dsa.bytes_per_block() == 2 * 4 * (2 * 64)

    with pytest.raises(ValueError, match="index_codec"):
        SparseIndexSpec(
            num_layers=1,
            num_kv_heads=1,
            head_dim=64,
            block_size=16,
            index_codec="invalid",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="rope_dim"):
        SparseIndexSpec(
            num_layers=1,
            num_kv_heads=1,
            head_dim=64,
            block_size=16,
            index_codec="sphere_int4",
            rope_dim=128,
        )
    with pytest.raises(ValueError, match="num_loops"):
        LoopShareBinding(source_group_index=0, num_loops=1)


@pytest.mark.unit
def test_glm54_loop_share_binding_two_pass_caps_pass2_local_window_blocks() -> None:
    block_size = 4
    # Group 0: LatentKVGroup for Pass 1 full-context MLA KV.
    g0 = LatentKVGroup(
        layer_ids=(0, 1),
        spec=LatentKVSpec(
            num_layers=2,
            kv_lora_rank=64,
            qk_rope_head_dim=32,
            block_size=block_size,
            dtype=DType.BF16,
        ),
    )
    # Group 1: SparseIndexGroup coupled with Group 0 for DSA top-k indexing.
    g1 = SparseIndexGroup(
        layer_ids=(0, 1),
        spec=SparseIndexSpec(
            num_layers=2,
            num_kv_heads=2,
            head_dim=64,
            block_size=block_size,
            index_codec="dsa_indexer",
        ),
        coupled_with=0,
    )
    # Group 2: Looped Pass 2 KVGroup sharing Pass 1 KV & top-k indices, allocating only
    # an 8-token (2-block) local sliding window instead of duplicating full-context KV.
    binding = LoopShareBinding(
        source_group_index=0,
        num_loops=2,
        reuse_sparse_indices=True,
        local_sliding_window=8,
    )
    g2 = KVGroup(
        layer_ids=(2, 3),
        spec=KVSpec(
            num_layers=2,
            num_kv_heads=2,
            head_dim=64,
            block_size=block_size,
            dtype=DType.BF16,
            layout=KVLayoutKind.NHD,
        ),
        loop_binding=binding,
    )

    kv = KVCacheManager(
        [g0, g1, g2],
        [16, 16, 6],  # Group 2 only needs a small local sliding-window pool!
        max_requests=2,
        max_blocks_per_request=12,
        prefix=HashPrefixCache(
            ChainRoot(
                model_id="glm-5.4",
                dtype="bf16",
                codec="raw",
                block_size=block_size,
                num_loops=2,
            )
        ),
    )
    assert kv.coupled_group(1) == 0
    assert kv.loop_share_source(2) == 0
    assert kv.group_block_cap(0) is None
    assert kv.group_block_cap(1) is None
    assert kv.group_block_cap(2) == 2

    # Allocate a 32-token sequence (8 blocks): Group 0 & 1 get 8 blocks; Group 2 is capped at 2!
    req_id = RequestId("loop-req")
    tokens = list(range(1, 33))
    match = kv.match_prefix(tokens, None)
    assert match is not None
    assert kv.allocate(req_id, 32, match)
    blocks = kv.blocks(req_id)
    assert len(blocks[0]) == 8
    assert len(blocks[1]) == 8
    assert len(blocks[2]) == 2

    kv.commit(req_id, 32)
    assert kv.cache_blocks(req_id, tokens) == 8
    kv.check_integrity()

    kv.free(req_id)
    assert kv.free_counts == (15, 15, 5)
    kv.check_integrity()


@pytest.mark.unit
def test_kv_cache_manager_rejects_invalid_loop_binding_or_coupled_target() -> None:
    spec = KVSpec(
        num_layers=1,
        num_kv_heads=1,
        head_dim=64,
        block_size=4,
        dtype=DType.FP32,
        layout=KVLayoutKind.NHD,
    )
    self_bound = KVGroup(
        layer_ids=(0,),
        spec=spec,
        loop_binding=LoopShareBinding(source_group_index=0, num_loops=2),
    )
    with pytest.raises(ValueError, match="source_group_index"):
        KVCacheManager([self_bound], [8], max_requests=2, max_blocks_per_request=4)
