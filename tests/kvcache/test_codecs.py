"""Unit tests for HostCodec (Raw, Fp8, WhtInt4) and HostKVStore codec/LatentKV support."""

from __future__ import annotations

import math
import subprocess
import sys
from typing import Any

import pytest

from ayaka.configs.engine import EngineConfig
from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.core.types import KVLayoutKind
from ayaka.engine.memory_setup import configure_host_kv
from ayaka.kvcache.codecs import (
    WHT_INT4_SUPPORTED_HEAD_DIMS,
    Fp8HostCodec,
    HostCodec,
    RawHostCodec,
    WhtInt4HostCodec,
    resolve_host_codec,
)
from ayaka.kvcache.host_store import HostKVStore
from ayaka.kvcache.manager import KVCacheManager
from ayaka.kvcache.storage.pool import KVPool, LatentKVPool
from ayaka.kvcache.storage.spec import KVGroup, KVSpec, LatentKVGroup, LatentKVSpec
from ayaka.utils.dtypes import DType

torch: Any = pytest.importorskip("torch")

pytestmark = pytest.mark.unit


def _kv_spec(head_dim: int = 128, dtype: DType = DType.BF16, block_size: int = 4) -> KVSpec:
    return KVSpec(
        num_layers=2,
        num_kv_heads=2,
        head_dim=head_dim,
        block_size=block_size,
        dtype=dtype,
        layout=KVLayoutKind.NHD,
    )


def _latent_spec(block_size: int = 4) -> LatentKVSpec:
    return LatentKVSpec(
        num_layers=2,
        kv_lora_rank=64,
        qk_rope_head_dim=32,
        block_size=block_size,
        dtype=DType.FP32,
    )


def _dense_sylvester_hadamard(n: int) -> Any:
    """Reference normalized Sylvester Hadamard matrix of power-of-two size ``n``."""
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(n)


def _dense_block_wht_reference(x: Any, signs: Any) -> Any:
    """PyTorch matrix-multiply reference for block-diagonal orthonormal WHT-INT4."""
    dim = int(x.shape[-1])
    block = dim & -dim
    h = _dense_sylvester_hadamard(block)
    x_f32 = x.to(torch.float32) * signs
    chunks = x_f32.reshape(*x.shape[:-1], dim // block, block)
    rotated = (chunks @ h.T).reshape(x.shape)
    amax = rotated.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0.0, amax / 7.0, torch.ones_like(amax))
    q = torch.round(rotated / scale).clamp(-7.0, 7.0)
    deq = q * scale
    inv_chunks = deq.reshape(*x.shape[:-1], dim // block, block) @ h
    return (inv_chunks.reshape(x.shape) * signs).to(x.dtype)


@pytest.mark.unit
def test_codec_support_matrix_and_encoded_byte_counts() -> None:
    raw = RawHostCodec()
    fp8 = Fp8HostCodec()
    wht = WhtInt4HostCodec()
    assert isinstance(raw, HostCodec)
    assert isinstance(fp8, HostCodec)
    assert isinstance(wht, HostCodec)

    spec128 = _kv_spec(head_dim=128, dtype=DType.BF16, block_size=1)
    spec256 = _kv_spec(head_dim=256, dtype=DType.BF16, block_size=1)
    latent = _latent_spec(block_size=4)

    assert raw.supports(spec128)
    assert raw.supports(latent)
    assert fp8.supports(spec128)
    assert fp8.supports(latent)
    assert wht.supports(spec128)
    assert wht.supports(spec256)
    assert not wht.supports(latent)
    assert not wht.supports(_kv_spec(head_dim=96))

    # Per tok/head K+V bytes: 136 B for D=128, 264 B for D=256.
    vectors128 = spec128.num_layers * spec128.block_size * spec128.num_kv_heads
    assert wht.encoded_block_bytes(spec128) == vectors128 * 136
    assert wht.encoded_block_bytes(spec256) == vectors128 * 264
    assert (
        wht.encoded_block_bytes(spec128)
        < fp8.encoded_block_bytes(spec128)
        < raw.encoded_block_bytes(spec128)
    )

    assert isinstance(resolve_host_codec(None), RawHostCodec)
    assert isinstance(resolve_host_codec("raw"), RawHostCodec)
    assert isinstance(resolve_host_codec("fp8"), Fp8HostCodec)
    assert isinstance(resolve_host_codec("wht_int4"), WhtInt4HostCodec)
    with pytest.raises(ValueError, match="unknown host codec"):
        resolve_host_codec("bad_codec")


@pytest.mark.unit
@pytest.mark.parametrize("head_dim", sorted(WHT_INT4_SUPPORTED_HEAD_DIMS))
def test_wht_int4_matches_pytorch_dense_hadamard_reference(head_dim: int) -> None:
    torch.manual_seed(head_dim)
    codec = WhtInt4HostCodec(seed=42)
    spec = _kv_spec(head_dim=head_dim, dtype=DType.FP32, block_size=4)
    k_host, v_host, _ = codec.alloc_host_pair(spec, 2, pinned=False, allow_pageable=True)

    shape = (spec.num_layers, spec.block_size, spec.num_kv_heads, head_dim)
    k_src = torch.randn(shape, dtype=torch.float32)
    v_src = torch.randn(shape, dtype=torch.float32)
    # Inject a heavy channel outlier to exercise WHT outlier spreading.
    k_src[..., 0] *= 20.0
    v_src[..., 3] *= 15.0

    codec.encode_into(k_src, v_src, k_host[0], v_host[0])
    k_out = torch.empty_like(k_src)
    v_out = torch.empty_like(v_src)
    codec.decode_into(k_host[0], v_host[0], k_out, v_out)

    signs = codec.signs_for(head_dim, k_src.device)
    k_ref = _dense_block_wht_reference(k_src, signs)
    v_ref = _dense_block_wht_reference(v_src, signs)

    assert torch.allclose(k_out, k_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v_out, v_ref, atol=1e-5, rtol=1e-5)

    # Verify high cosine similarity even with heavy channel outliers.
    cos_k = torch.nn.functional.cosine_similarity(
        k_src.flatten(0, -2), k_out.flatten(0, -2), dim=-1
    )
    cos_v = torch.nn.functional.cosine_similarity(
        v_src.flatten(0, -2), v_out.flatten(0, -2), dim=-1
    )
    assert float(cos_k.mean().item()) > 0.99
    assert float(cos_v.mean().item()) > 0.99


@pytest.mark.unit
def test_host_kv_store_supports_latent_kv_groups_and_rejects_wht_int4_on_latent() -> None:
    spec = _latent_spec(block_size=4)
    group = LatentKVGroup(layer_ids=(0, 1), spec=spec)
    pool = LatentKVPool(group, 4, device="cpu")
    dst_pool = LatentKVPool(group, 4, device="cpu")

    torch.manual_seed(7)
    ckv, kpe = pool.block_tensors(1)
    ckv.copy_(torch.randn_like(ckv))
    kpe.copy_(torch.randn_like(kpe))

    # WHT-INT4 must never silently accept LatentKVGroup.
    with pytest.raises(ValueError, match="does not support LatentKVSpec"):
        HostKVStore([group], capacity_blocks=2, pinned=False, allow_pageable=True, codec="wht_int4")

    # Raw codec restores LatentKVGroup bit-for-bit.
    raw_host = HostKVStore([group], capacity_blocks=2, pinned=False, allow_pageable=True)
    try:
        assert raw_host.codec_name == "raw"
        assert raw_host.offload(0, 1, b"latent-raw", pool)
        raw_host.flush()
        assert raw_host.promote(b"latent-raw", [2], [dst_pool])
        out_ckv, out_kpe = dst_pool.block_tensors(2)
        assert torch.equal(out_ckv, ckv)
        assert torch.equal(out_kpe, kpe)
    finally:
        raw_host.close()

    # FP8 codec round-trips LatentKVGroup with low quantization error.
    fp8_host = HostKVStore(
        [group], capacity_blocks=2, pinned=False, allow_pageable=True, codec="fp8"
    )
    try:
        assert fp8_host.codec_name == "fp8"
        assert fp8_host.offload(0, 1, b"latent-fp8", pool)
        fp8_host.flush()
        assert fp8_host.promote(b"latent-fp8", [3], [dst_pool])
        out_ckv, out_kpe = dst_pool.block_tensors(3)
        assert torch.allclose(out_ckv, ckv, atol=0.15, rtol=0.1)
        assert torch.allclose(out_kpe, kpe, atol=0.15, rtol=0.1)
    finally:
        fp8_host.close()


@pytest.mark.unit
def test_host_kv_store_wht_int4_roundtrip_on_kv_group() -> None:
    spec = _kv_spec(head_dim=128, dtype=DType.FP32, block_size=4)
    group = KVGroup(layer_ids=(0, 1), spec=spec)
    src = KVPool(group, 4, device="cpu")
    dst = KVPool(group, 4, device="cpu")

    torch.manual_seed(11)
    k_src, v_src = src.block_tensors(1)
    k_src.copy_(torch.randn_like(k_src))
    v_src.copy_(torch.randn_like(v_src))

    host = HostKVStore(
        [group], capacity_blocks=2, pinned=False, allow_pageable=True, codec="wht_int4"
    )
    try:
        assert host.codec_name == "wht_int4"
        assert host.offload(0, 1, b"kv-wht", src)
        host.flush()
        assert host.promote(b"kv-wht", [2], [dst])
        k_dst, v_dst = dst.block_tensors(2)
        cos_k = torch.nn.functional.cosine_similarity(
            k_src.flatten(0, -2), k_dst.flatten(0, -2), dim=-1
        )
        cos_v = torch.nn.functional.cosine_similarity(
            v_src.flatten(0, -2), v_dst.flatten(0, -2), dim=-1
        )
        assert float(cos_k.mean().item()) > 0.99
        assert float(cos_v.mean().item()) > 0.99
    finally:
        host.close()


@pytest.mark.unit
def test_configure_host_kv_budgets_and_wires_configured_codec() -> None:
    spec = _kv_spec(head_dim=128, dtype=DType.BF16, block_size=16)
    group = KVGroup(layer_ids=(0, 1), spec=spec)
    pool = KVPool(group, 4, device="cpu")

    def _build(codec_name: str) -> HostKVStore:
        kv = KVCacheManager([group], [4], max_requests=2, max_blocks_per_request=4)
        cfg = EngineConfig(
            source=ModelSourceConfig("org/model"),
            host_memory=HostMemoryConfig(
                enabled=True,
                max_host_kv_mb=1,
                pinned=False,
                allow_pageable=True,
                host_codec=codec_name,  # type: ignore[arg-type]
            ),
        )
        store = configure_host_kv(kv, [pool], cfg)
        assert store is not None
        return store

    raw_store = _build("raw")
    fp8_store = _build("fp8")
    wht_store = _build("wht_int4")
    try:
        assert raw_store.codec_name == "raw"
        assert fp8_store.codec_name == "fp8"
        assert wht_store.codec_name == "wht_int4"
        # Under the same 1 MiB host RAM cap, compressed codecs fit strictly more blocks.
        assert raw_store.capacity_blocks < fp8_store.capacity_blocks < wht_store.capacity_blocks
    finally:
        raw_store.close()
        fp8_store.close()
        wht_store.close()


@pytest.mark.unit
def test_importing_codecs_does_not_import_torch() -> None:
    program = (
        "import sys\n"
        "import ayaka.kvcache.codecs\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
    )
    result = subprocess.run(  # noqa: S603  # fixed argv, no external input
        [sys.executable, "-I", "-c", program], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
