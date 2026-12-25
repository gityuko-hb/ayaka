"""Regression vectors for RMS midpoints and near-threshold SealKV codes."""

from __future__ import annotations

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from ayaka.core.types import KVLayoutKind  # noqa: E402
from ayaka.kvcache.sealkv import (  # noqa: E402
    SEALKV_K4V2_CODEC,
    SEALKV_V2_K4V2_CODEC,
    SealKVPool,
    SealKVSpec,
    sealkv_seal_reference,
    sealkv_unseal_reference,
)
from ayaka.utils.dtypes import DType  # noqa: E402


@pytest.mark.parametrize(
    "device",
    [pytest.param("cpu", marks=pytest.mark.unit), pytest.param("cuda", marks=pytest.mark.gpu)],
)
@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
@pytest.mark.parametrize("codec", [SEALKV_K4V2_CODEC, SEALKV_V2_K4V2_CODEC])
def test_all_record_bytes(codec: str, layout: KVLayoutKind, device: str) -> None:
    if device == "cuda":
        from ayaka.ops.backends.cuda import kernels

        if not kernels.is_available():
            pytest.skip("native CUDA library required")
        if codec == SEALKV_V2_K4V2_CODEC:
            assert kernels.has_sealkv_pairs()
    generator = torch.Generator(device=device).manual_seed(17)
    ids = torch.arange(1, 129, device=device, dtype=torch.int32)
    for width in (64, 128, 192, 256):
        spec = SealKVSpec(1, 4, width, DType.BF16, layout=layout, codec=codec)
        pool = SealKVPool(spec, 129, 129, device=device)
        buf = pool.buffers(0)
        x = torch.randn(128, 16, 4, width, device=device, dtype=torch.bfloat16, generator=generator)
        for raw in (buf.raw_k, buf.raw_v):
            raw[1:].copy_(x if layout is KVLayoutKind.NHD else x.transpose(1, 2))
        pool.seal_blocks(0, ids, ids)
        first = (buf.sealed_k[1:].clone(), buf.sealed_v[1:].clone())
        buf.sealed_k[1:].fill_(255)
        buf.sealed_v[1:].fill_(255)
        pool.seal_blocks(0, ids, ids)
        for bits, expected, records in zip(
            (4, 2), first, (buf.sealed_k, buf.sealed_v), strict=True
        ):
            assert torch.equal(expected, records[1:]), (width, bits, "repeat")
            ref = sealkv_seal_reference(x, buf.signs, bits=bits, codec=codec)
            torch.testing.assert_close(expected, ref, rtol=0, atol=0)
        pool.unseal_blocks(0, ids, ids)
        for bits, records, raw in zip((4, 2), first, (buf.raw_k, buf.raw_v), strict=True):
            ref = sealkv_unseal_reference(
                records, buf.signs, bits=bits, head_dim=width, dtype=x.dtype, codec=codec
            )
            actual = raw[1:] if layout is KVLayoutKind.NHD else raw[1:].transpose(1, 2)
            torch.testing.assert_close(actual.float(), ref.float(), atol=0.032, rtol=0.005)


@pytest.mark.unit
def test_rdma_rejects_equal_sizes_before_any_write() -> None:
    spec = SealKVSpec(1, 8, 128, DType.BF16, codec=SEALKV_V2_K4V2_CODEC)
    assert spec.sealed_bytes_per_block() == 14080
    ids = torch.tensor([1])
    source = SealKVPool(spec, 2, 2, device="cpu")
    k, v, desc = source.pack_rdma_slab(0, ids)
    assert k.nbytes + v.nbytes == 20480
    for target in (
        replace(spec, seed=23),
        replace(spec, layout=KVLayoutKind.HND),
        replace(spec, codec=SEALKV_K4V2_CODEC),
        spec,
    ):
        pool = SealKVPool(target, 2, 2, device="cpu")
        pool.sealed_k_tensor.fill_(91)
        with pytest.raises(ValueError, match="slab"):
            pool.unpack_rdma_slab(
                0, k, v, ids, desc if target != spec else replace(desc, v_block_stride_bytes=1)
            )
        assert (pool.sealed_k_tensor == 91).all()
    for bad in (torch.tensor([0]), torch.tensor([-1]), torch.tensor([2]), ids.float()):
        with pytest.raises(ValueError, match="slab"):
            source.pack_rdma_slab(0, bad)
        with pytest.raises(ValueError, match="slab"):
            source.unpack_rdma_slab(0, k, v, bad, desc)
    repeated = ids.repeat(2)
    slabs = source.pack_rdma_slab(0, repeated)
    with pytest.raises(ValueError, match="duplicate slab"):
        source.unpack_rdma_slab(0, slabs[0], slabs[1], repeated, slabs[2])
