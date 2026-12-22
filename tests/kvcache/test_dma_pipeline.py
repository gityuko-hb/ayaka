"""Layer-ordered host cache promotion, slot lifetime and cache misses."""

from typing import Any

import pytest

from ayaka.core.types import KVLayoutKind
from ayaka.kvcache.host_store import HostKVStore
from ayaka.kvcache.storage.pool import KVPool
from ayaka.kvcache.storage.spec import KVGroup, KVSpec
from ayaka.utils.dtypes import DType

torch: Any = pytest.importorskip("torch")


def _group(first: int = 0) -> KVGroup:
    return KVGroup(
        (first, first + 2),
        KVSpec(
            num_layers=2,
            num_kv_heads=2,
            head_dim=128,
            block_size=16,
            dtype=DType.BF16,
            layout=KVLayoutKind.NHD,
        ),
    )


@pytest.mark.unit
def test_partial_miss_preserves_slots_and_destinations() -> None:
    groups = [_group(), _group(1)]
    pools = [KVPool(group, 5, device="cpu") for group in groups]
    host = HostKVStore(groups, 1, pinned=False)
    try:
        for i, pool in enumerate(pools):
            pool.block_tensors(1)[0].fill_(i + 1)
            assert host.offload(i, 1, b"x", pool)
            if i == 0:
                assert host.promote_batch_pipelined([b"x"], [[2, 2]], pools) is None
                assert not pool.block_tensors(2)[0].count_nonzero()
        with pytest.raises(ValueError, match="distinct"):
            host.promote_batch_pipelined([b"x", b"x"], [[2, 2], [2, 3]], pools)
        handle = host.promote_batch_pipelined([b"x"], [[2, 2]], pools)
        assert handle is not None
        with pytest.raises(KeyError):
            handle.wait_layer(9)
        handle.wait_all()
        for i, pool in enumerate(pools):
            assert (pool.block_tensors(2)[0] == i + 1).all()
    finally:
        host.close()
    assert not host.has(b"x")


@pytest.mark.parametrize(
    "device",
    [pytest.param("cpu", marks=pytest.mark.unit), pytest.param("cuda", marks=pytest.mark.gpu)],
)
@pytest.mark.parametrize("codec", ["raw", "fp8", "wht_int4"])
@pytest.mark.parametrize("layer_major", [False, True])
def test_prefix_reordered_and_repeated(device: str, codec: str, layer_major: bool) -> None:
    group = _group()
    pool = KVPool(group, 10, device=device)
    host = HostKVStore([group], 2, pinned=device == "cuda", codec=codec, layer_major=layer_major)
    try:
        for i, digest in enumerate((b"a", b"b"), 1):
            for source in pool.block_tensors(i):
                source.normal_()
            assert host.offload(0, i, digest, pool)
        handle = host.promote_batch_pipelined([b"a", b"b", b"a"], [[4], [5], [3]], [pool])
        assert handle is not None
        for lid in group.layer_ids:
            handle.wait_layer(lid)
            for tensor in pool.layer_tensors(lid):
                assert torch.equal(tensor[3], tensor[4])
        for i, digest in enumerate((b"a", b"b"), 1):
            assert host.promote(digest, [i + 5], [pool])
            for actual, expected in zip(
                pool.block_tensors(i + 3), pool.block_tensors(i + 5), strict=True
            ):
                assert torch.equal(actual, expected)
    finally:
        host.close()


@pytest.mark.gpu
@pytest.mark.parametrize("layer_major", [False, True])
def test_adjacent_slots_wait_for_pending_offloads(layer_major: bool) -> None:
    """A strided host slice must not be packed before its CUDA writes finish."""
    group = _group()
    pool = KVPool(group, 6, device="cuda")
    host = HostKVStore([group], 2, layer_major=layer_major)
    try:
        for block in (1, 2):
            for tensor in pool.block_tensors(block):
                tensor.fill_(block)
        torch.cuda._sleep(20_000_000)
        assert host.offload(0, 1, b"a", pool)
        assert host.offload(0, 2, b"b", pool)
        assert host.promote(b"b", [5], [pool])
        handle = host.promote_batch_pipelined([b"a", b"b"], [[3], [4]], [pool])
        assert handle is not None
        handle.wait_all()
        for tensor in pool.block_tensors(5):
            assert (tensor == 2).all()
        for block in (1, 2):
            for tensor in pool.block_tensors(block + 2):
                assert (tensor == block).all()
    finally:
        host.close()


@pytest.mark.gpu
def test_eviction_waits_for_other_stream_read() -> None:
    group = _group()
    pool = KVPool(group, 5, device="cuda")
    host = HostKVStore([group], 1)
    try:
        pool.block_tensors(1)[0].fill_(7)
        assert host.offload(0, 1, b"first", pool)
        host.flush()
        reader = torch.cuda.Stream()
        reader.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(reader):
            torch.cuda._sleep(20_000_000)
            handle = host.promote_batch_pipelined([b"first"], [[2]], [pool])
        assert handle is not None
        assert host.offload(0, 3, b"replacement", pool)
        handle.wait_all()
        assert (pool.block_tensors(2)[0] == 7).all()
        assert host.promote(b"replacement", [4], [pool])
        assert not pool.block_tensors(4)[0].count_nonzero()
    finally:
        host.close()


@pytest.mark.unit
def test_pitched_copy_uses_byte_strides_and_view_offsets() -> None:
    from unittest.mock import Mock

    from ayaka.kvcache.host_store import _copy_layers

    src = torch.empty((3, 5, 2, 4), dtype=torch.bfloat16)[:, 1]
    dst = torch.empty((3, 7, 2, 4), dtype=torch.bfloat16)[:, 3]
    runtime = Mock()
    runtime.cudaMemcpy2DAsync.return_value = (runtime.cudaError_t.cudaSuccess,)
    _copy_layers(runtime, 42, src, dst)
    runtime.cudaMemcpy2DAsync.assert_called_once_with(
        dst.data_ptr(),
        112,
        src.data_ptr(),
        80,
        16,
        3,
        runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost,
        42,
    )
    runtime.cudaMemcpy2DAsync.return_value = (123,)
    with pytest.raises(RuntimeError, match="123"):
        _copy_layers(runtime, 42, src, dst)


@pytest.mark.gpu
def test_pitched_write_preserves_adjacent_slots_and_orders_source_reuse() -> None:
    group = _group()
    pool = KVPool(group, 9, device="cuda")
    host = HostKVStore([group], 3, layer_major=True)
    caller = torch.cuda.Stream()
    caller.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(caller):
            for block in (1, 2, 3):
                for i, tensor in enumerate(pool.block_tensors(block)):
                    tensor[0].fill_(block + 10 * i)
                    tensor[1].fill_(block + 10 * i + 100)
                assert host.offload(0, block, bytes([block]), pool)
                for tensor in pool.block_tensors(block):
                    tensor.zero_()
            handle = host.promote_batch_pipelined(
                [b"\x01", b"\x02", b"\x03"], [[4], [5], [6]], [pool]
            )
            assert handle is not None
            handle.wait_all()
            for block in (1, 2, 3):
                for i, tensor in enumerate(pool.block_tensors(block + 3)):
                    assert (tensor[0] == block + 10 * i).all()
                    assert (tensor[1] == block + 10 * i + 100).all()
    finally:
        host.close()


@pytest.mark.gpu
@pytest.mark.parametrize("layer_major", [False, True])
@pytest.mark.parametrize("scratch_blocks", [1, 3, 64])
def test_a_restore_moves_neighbouring_slots_in_one_transfer(
    layer_major: bool, scratch_blocks: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from ayaka.kvcache import host_store

    group = _group()
    pool = KVPool(group, num_blocks=20, device="cuda")
    store = HostKVStore([group], 12, layer_major=layer_major)
    keys, values = pool.block_tensors(0)
    per_block = keys.numel() * keys.element_size() + values.numel() * values.element_size()
    monkeypatch.setattr(host_store, "_RESTORE_SCRATCH_BYTES", scratch_blocks * per_block)
    digests = [bytes([i]) * 16 for i in range(8)]
    expected = []
    for block, digest in enumerate(digests, start=1):
        pair = pool.block_tensors(block)
        for tensor in pair:
            tensor.copy_(torch.randn_like(tensor))
        expected.append(tuple(tensor.clone() for tensor in pair))
        assert store.offload(0, block, digest, pool)
    store.flush()
    for block in range(1, 20):
        for tensor in pool.block_tensors(block):
            tensor.zero_()

    # Neither the order of the digests nor the places they go to follow the slots.
    order = [0, 1, 2, 6, 7, 3, 5, 4]
    places = [11, 4, 9, 2, 17, 6, 19, 13]
    handle = store.promote_batch_pipelined(
        [digests[i] for i in order], [[place] for place in places], [pool]
    )
    assert handle is not None
    handle.wait_all()

    for index, place in zip(order, places, strict=True):
        for restored, wanted in zip(pool.block_tensors(place), expected[index], strict=True):
            torch.testing.assert_close(restored, wanted, atol=0, rtol=0)
    untouched = set(range(1, 20)) - set(places)
    assert all(not tensor.any() for block in untouched for tensor in pool.block_tensors(block))
    store.close()
