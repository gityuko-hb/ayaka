"""Parity and CUDA-Graph safety tests for PR-14 native CUDA KV kernels."""

from __future__ import annotations

import pytest

from ayaka.ops.backend import available_backends


@pytest.mark.unit
def test_cuda_backend_is_registered() -> None:
    names = {caps.name for caps in available_backends()}
    assert "cuda" in names


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128, 192, 256, 320])
def test_wht_int4_cuda_matches_torch_reference(head_dim: int) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.kvcache._hadamard import walsh_hadamard_transform
    from ayaka.kvcache.codecs import WhtInt4HostCodec
    from ayaka.ops.backends.cuda import kernels

    if not kernels.is_available():
        pytest.skip("ayaka_cuda_kernels not built")

    torch.manual_seed(42)
    device = torch.device("cuda")
    codec = WhtInt4HostCodec(seed=0x5A17)
    signs = codec.signs_for(head_dim, device)
    x = torch.randn((2, 4, 16, head_dim), dtype=torch.bfloat16, device=device)

    # Pure-PyTorch reference encode
    rotated = walsh_hadamard_transform(x.float() * signs)
    amax = rotated.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0.0, amax / 7.0, torch.ones_like(amax))
    q = torch.round(rotated / scale).clamp(-7.0, 7.0).to(torch.int8)
    u = (q + 8).to(torch.uint8)
    ref_codes = (u[..., 0::2] & 0x0F) | ((u[..., 1::2] & 0x0F) << 4)
    ref_packed = torch.empty((*x.shape[:-1], head_dim // 2 + 4), dtype=torch.uint8, device=device)
    ref_packed[..., : head_dim // 2].copy_(ref_codes)
    ref_packed[..., head_dim // 2 :].copy_(scale.contiguous().view(torch.uint8))

    # Fused CUDA kernel encode + decode
    cu_packed = torch.empty_like(ref_packed)
    kernels.wht_int4_encode(x, signs, cu_packed)

    cu_restored = torch.empty_like(x)
    kernels.wht_int4_decode(cu_packed, signs, cu_restored)

    ref_restored = torch.empty_like(x)
    lo = (ref_packed[..., : head_dim // 2] & 0x0F).to(torch.int8) - 8
    hi = ((ref_packed[..., : head_dim // 2] >> 4) & 0x0F).to(torch.int8) - 8
    q_ref = torch.stack((lo, hi), dim=-1).flatten(-2).float()
    s_ref = ref_packed[..., head_dim // 2 :].contiguous().view(torch.float32)
    ref_restored.copy_((walsh_hadamard_transform(q_ref * s_ref) * signs).to(x.dtype))

    # Verify cosine similarity vs original and closeness to PyTorch reference
    cos_orig = torch.nn.functional.cosine_similarity(
        x.float().flatten(), cu_restored.float().flatten(), dim=0
    ).item()
    cos_ref = torch.nn.functional.cosine_similarity(
        ref_restored.float().flatten(), cu_restored.float().flatten(), dim=0
    ).item()
    assert cos_orig > 0.990, f"head_dim={head_dim} cos_orig={cos_orig}"
    assert cos_ref > 0.9995, f"head_dim={head_dim} cos_ref={cos_ref}"


@pytest.mark.gpu
def test_fp8_host_cuda_matches_torch_reference() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.ops.backends.cuda import kernels

    if not kernels.is_available():
        pytest.skip("ayaka_cuda_kernels not built")

    torch.manual_seed(7)
    device = torch.device("cuda")
    x = torch.randn((4, 16, 128), dtype=torch.bfloat16, device=device) * 3.5

    packed = torch.empty((4, 16, 132), dtype=torch.uint8, device=device)
    kernels.fp8_host_encode(x, packed)
    restored = torch.empty_like(x)
    kernels.fp8_host_decode(packed, restored)

    cos = torch.nn.functional.cosine_similarity(
        x.float().flatten(), restored.float().flatten(), dim=0
    ).item()
    assert cos > 0.999, f"fp8 cosine={cos}"


@pytest.mark.gpu
@pytest.mark.parametrize("is_fp8", [False, True])
@pytest.mark.parametrize("layout_name", ["nhd", "hnd"])
def test_reshape_and_cache_cuda_matches_torch_store(is_fp8: bool, layout_name: str) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.core.types import ForwardMode, KVLayoutKind
    from ayaka.ops.attention import AttentionMetadata
    from ayaka.ops.backends.cuda import kernels
    from ayaka.ops.backends.cuda import kvcache as cuda_kv
    from ayaka.ops.backends.torch import kvcache as torch_kv
    from ayaka.ops.kvcache import FP8_E4M3_CODEC, RAW_CODEC, KVBuffers

    if not kernels.is_available():
        pytest.skip("ayaka_cuda_kernels not built")

    torch.manual_seed(11)
    device = torch.device("cuda")
    layout = KVLayoutKind.NHD if layout_name == "nhd" else KVLayoutKind.HND
    num_blocks, block_size, num_kv_heads, head_dim = 8, 16, 4, 128
    num_tokens = 25
    shape = (
        (num_blocks, block_size, num_kv_heads, head_dim)
        if layout is KVLayoutKind.NHD
        else (num_blocks, num_kv_heads, block_size, head_dim)
    )
    cache_dtype = torch.float8_e4m3fn if is_fp8 else torch.bfloat16
    codec = FP8_E4M3_CODEC if is_fp8 else RAW_CODEC

    k = torch.randn((num_tokens, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    v = torch.randn((num_tokens, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    slots = torch.randperm(num_blocks * block_size, device=device, dtype=torch.int64)[:num_tokens]
    meta = AttentionMetadata(
        mode=ForwardMode.PREFILL,
        block_size=block_size,
        rows_per_request=torch.tensor([num_tokens], dtype=torch.int32, device=device),
        request_of_row=torch.zeros((num_tokens,), dtype=torch.int32, device=device),
        positions=torch.arange(num_tokens, dtype=torch.int64, device=device),
        slot_mapping=slots,
        kv_lengths=torch.tensor([num_tokens], dtype=torch.int32, device=device),
        block_table=torch.zeros((1, num_blocks), dtype=torch.int32, device=device),
        plan=None,
    )

    ref_buf = KVBuffers(
        k=torch.zeros(shape, dtype=cache_dtype, device=device),
        v=torch.zeros(shape, dtype=cache_dtype, device=device),
        layout=layout,
        codec=codec,
        k_scale=0.5,
        v_scale=0.25,
    )
    cu_buf = KVBuffers(
        k=torch.zeros(shape, dtype=cache_dtype, device=device),
        v=torch.zeros(shape, dtype=cache_dtype, device=device),
        layout=layout,
        codec=codec,
        k_scale=0.5,
        v_scale=0.25,
    )

    torch_kv.store(k, v, ref_buf, meta)
    cuda_kv.store(k, v, cu_buf, meta)

    if is_fp8:
        assert torch.allclose(cu_buf.k.float(), ref_buf.k.float(), atol=1e-2, rtol=1e-2)
        assert torch.allclose(cu_buf.v.float(), ref_buf.v.float(), atol=1e-2, rtol=1e-2)
    else:
        assert torch.equal(cu_buf.k, ref_buf.k)
        assert torch.equal(cu_buf.v, ref_buf.v)


@pytest.mark.gpu
def test_sphere_topk_cofetch_is_cuda_graph_safe() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.ops.backends.cuda import kernels

    if not kernels.is_available():
        pytest.skip("ayaka_cuda_kernels not built")

    torch.manual_seed(99)
    device = torch.device("cuda")
    batch, num_pool, max_blocks, dim = 4, 64, 32, 64
    queries = torch.randn((batch, dim), dtype=torch.float32, device=device)
    centroids = torch.randn((num_pool, dim), dtype=torch.float32, device=device)
    block_table = torch.randint(1, num_pool, (batch, max_blocks), dtype=torch.int32, device=device)
    kv_num_blocks = torch.tensor([24, 18, 30, 10], dtype=torch.int32, device=device)
    out_indices = torch.full((batch, 16), -1, dtype=torch.int32, device=device)
    out_counts = torch.zeros((batch,), dtype=torch.int32, device=device)

    # Capture inside a CUDA graph and replay
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        kernels.sphere_topk_cofetch(
            queries,
            centroids,
            block_table,
            kv_num_blocks,
            out_indices,
            out_counts,
            top_k=2,
            sink_blocks=2,
            local_blocks=2,
        )
    g.replay()
    torch.cuda.synchronize()

    counts = out_counts.cpu().tolist()
    for b in range(batch):
        assert 4 <= counts[b] <= 16
        valid = out_indices[b, : counts[b]].cpu().tolist()
        assert valid == sorted(set(valid))
        assert 0 in valid  # sink block 0 present
        assert 1 in valid  # sink block 1 present
        assert (kv_num_blocks[b].item() - 1) in valid  # local block present
