"""Parity, CUDA-Graph, and MIXED-step tests for PR-16 fused CUDA Attention."""

from __future__ import annotations

import math

import pytest

from ayaka.core.types import ForwardMode, KVLayoutKind
from ayaka.ops.backend import load_backend
from ayaka.utils.dtypes import DType


def _make_kv_buffers(
    torch_mod: object,
    *,
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    layout: KVLayoutKind,
    is_fp8: bool,
    device: object,
) -> object:
    import torch

    from ayaka.ops.kvcache import FP8_E4M3_CODEC, RAW_CODEC, KVBuffers

    shape = (
        (num_blocks, block_size, num_kv_heads, head_dim)
        if layout is KVLayoutKind.NHD
        else (num_blocks, num_kv_heads, block_size, head_dim)
    )
    raw_k = torch.randn(shape, dtype=torch.bfloat16, device=device) * 0.5  # type: ignore[arg-type]
    raw_v = torch.randn(shape, dtype=torch.bfloat16, device=device) * 0.5  # type: ignore[arg-type]
    if is_fp8:
        k_scale, v_scale = 0.25, 0.25
        k = (raw_k.float() / k_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        v = (raw_v.float() / v_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return KVBuffers(
            k=k, v=v, layout=layout, codec=FP8_E4M3_CODEC, k_scale=k_scale, v_scale=v_scale
        )
    return KVBuffers(k=raw_k, v=raw_v, layout=layout, codec=RAW_CODEC)


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_fp8", [False, True])
@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
@pytest.mark.parametrize("window", [None, 24])
def test_cuda_decode_splitkv_matches_torch(
    head_dim: int, is_fp8: bool, layout: KVLayoutKind, window: int | None
) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.ops.backends.cuda import attention as cuda_attn
    from ayaka.ops.backends.cuda import kernels
    from ayaka.ops.backends.torch import attention as torch_attn

    if not kernels.is_available():
        pytest.skip("ayaka_cuda_kernels not built")

    torch.manual_seed(123)
    device = torch.device("cuda")
    batch, num_heads, num_kv_heads, block_size, max_blocks = 3, 16, 4, 16, 8
    num_pool = 32
    buffers = _make_kv_buffers(
        torch,
        num_blocks=num_pool,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        layout=layout,
        is_fp8=is_fp8,
        device=device,
    )
    q = torch.randn((batch, num_heads, head_dim), dtype=torch.bfloat16, device=device)
    rows = torch.ones((batch,), dtype=torch.int32, device=device)
    kv_lens = torch.tensor([63, 19, 95], dtype=torch.int32, device=device)
    block_rows = torch.randint(1, num_pool, (batch, max_blocks), dtype=torch.int32, device=device)
    sinks = torch.randn((num_heads,), dtype=torch.float32, device=device) * 0.2
    scale = 1.0 / math.sqrt(head_dim)

    ref_meta = torch_attn.plan(ForwardMode.DECODE, rows, kv_lens, block_rows, block_size)
    ref_out = torch.empty_like(q)
    torch_attn.attend(q, buffers, ref_meta, ref_out, scale=scale, window=window, sinks=sinks)  # type: ignore[arg-type]

    cu_meta = cuda_attn.plan(ForwardMode.DECODE, rows, kv_lens, block_rows, block_size)
    cu_out = torch.empty_like(q)
    cuda_attn.attend(q, buffers, cu_meta, cu_out, scale=scale, window=window, sinks=sinks)  # type: ignore[arg-type]
    torch.cuda.synchronize()

    max_err = (ref_out.float() - cu_out.float()).abs().max().item()
    assert max_err < 2.5e-2, f"decode mismatch max_err={max_err}"


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128, 192, 256])
@pytest.mark.parametrize(
    ("num_heads", "num_kv_heads"), [(3, 3), (4, 2), (8, 2), (14, 2), (16, 2), (10, 1)]
)
@pytest.mark.parametrize("is_fp8", [False, True])
@pytest.mark.parametrize("num_splits", [1, 4])
def test_cuda_decode_shares_keys_between_heads(
    head_dim: int, num_heads: int, num_kv_heads: int, is_fp8: bool, num_splits: int
) -> None:
    """Every head group size against FP32 softmax attention, on lengths around the chunk edges."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.ops.backends.cuda import kernels

    if not kernels.is_available():
        pytest.skip("ayaka_cuda_kernels not built")

    torch.manual_seed(head_dim + num_heads)
    lengths = [0, 1, 3, 18, 130]
    block_size = 16 if num_heads % 4 else 12  # a power of two or not
    layout = KVLayoutKind.NHD if num_heads % 3 else KVLayoutKind.HND
    dtype = torch.bfloat16 if head_dim != 64 else torch.float16
    window = 40 if num_kv_heads == 2 else None
    blocks = -(-max(lengths) // block_size)
    cache = [
        torch.randn(len(lengths) * blocks + 1, block_size, num_kv_heads, head_dim, device="cuda")
        for _ in range(2)
    ]
    scales = (0.25, 0.5) if is_fp8 else (1.0, 1.0)
    if is_fp8:
        stored = [(c / s).to(torch.float8_e4m3fn) for c, s in zip(cache, scales, strict=True)]
    else:
        stored = [c.to(dtype) for c in cache]
    if layout is KVLayoutKind.HND:
        stored = [c.transpose(1, 2).contiguous() for c in stored]
    table = 1 + torch.randperm(len(lengths) * blocks, device="cuda").to(torch.int32)
    table = table.view(len(lengths), blocks)
    q = torch.randn(len(lengths), num_heads, head_dim, dtype=dtype, device="cuda")
    sinks = torch.randn(num_heads, device="cuda") if num_heads == 8 else None

    expected = torch.zeros(q.shape, device="cuda")
    for request, length in enumerate(lengths):
        if not length:
            continue  # a padding request gets zeros
        first = max(0, length - window) if window else 0
        kv = []
        for tensor, factor in zip(stored, scales, strict=True):
            flat = tensor[table[request].long()].float() * factor
            if layout is KVLayoutKind.HND:
                flat = flat.transpose(1, 2)
            flat = flat.reshape(-1, num_kv_heads, head_dim)[first:length]
            kv.append(flat.repeat_interleave(num_heads // num_kv_heads, 1))
        scores = torch.einsum("hd,thd->ht", q[request].float(), kv[0]) * head_dim**-0.5
        if sinks is not None:
            scores = torch.cat([scores, sinks[:, None]], 1)
        weights = scores.softmax(-1)[:, : length - first]
        expected[request] = torch.einsum("ht,thd->hd", weights, kv[1])

    room = (len(lengths), num_heads, num_splits)
    partial = {
        "partial_o": torch.empty((*room, head_dim), device="cuda"),
        "partial_m": torch.empty(room, device="cuda"),
        "partial_l": torch.empty(room, device="cuda"),
    }

    def run(target: object) -> None:
        kernels.paged_decode_splitkv(
            q,
            stored[0],
            stored[1],
            table,
            torch.tensor(lengths, dtype=torch.int32, device="cuda"),
            target,  # type: ignore[arg-type]  # torch is imported inside the test
            block_size=block_size,
            layout=layout,
            is_fp8=is_fp8,
            scale=head_dim**-0.5,
            k_scale=scales[0],
            v_scale=scales[1],
            window=window,
            sinks=sinks,
            num_splits=num_splits,
            **(partial if num_splits > 1 else {}),
        )

    out = torch.empty_like(q)
    run(out)
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=1e-2)
    again = torch.empty_like(q)
    run(again)
    assert torch.equal(out, again)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", [ForwardMode.PREFILL, ForwardMode.MIXED, ForwardMode.VERIFY])
def test_cuda_ragged_attention_matches_torch_across_modes(mode: ForwardMode) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.ops.backends.cuda import attention as cuda_attn
    from ayaka.ops.backends.cuda import kernels
    from ayaka.ops.backends.torch import attention as torch_attn

    if not kernels.is_available():
        pytest.skip("ayaka_cuda_kernels not built")

    torch.manual_seed(321)
    device = torch.device("cuda")
    num_heads, num_kv_heads, head_dim, block_size, max_blocks = 16, 4, 128, 16, 8
    buffers = _make_kv_buffers(
        torch,
        num_blocks=32,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        layout=KVLayoutKind.NHD,
        is_fp8=False,
        device=device,
    )
    # Mixed batch: req0 chunked-prefill (12 rows), req1 decode (1 row), req2 verify/chunk (5 rows)
    rows = torch.tensor([12, 1, 5], dtype=torch.int32, device=device)
    kv_lens = torch.tensor([44, 67, 29], dtype=torch.int32, device=device)
    block_rows = torch.randint(1, 32, (3, max_blocks), dtype=torch.int32, device=device)
    total_rows = int(rows.sum().item())
    q = torch.randn((total_rows, num_heads, head_dim), dtype=torch.bfloat16, device=device)
    scale = 1.0 / math.sqrt(head_dim)

    ref_meta = torch_attn.plan(mode, rows, kv_lens, block_rows, block_size)
    ref_out = torch.empty_like(q)
    torch_attn.attend(q, buffers, ref_meta, ref_out, scale=scale, window=32)  # type: ignore[arg-type]

    cu_meta = cuda_attn.plan(mode, rows, kv_lens, block_rows, block_size)
    cu_out = torch.empty_like(q)
    cuda_attn.attend(q, buffers, cu_meta, cu_out, scale=scale, window=32)  # type: ignore[arg-type]
    torch.cuda.synchronize()

    max_err = (ref_out.float() - cu_out.float()).abs().max().item()
    assert max_err < 2.5e-2, f"mode={mode} max_err={max_err}"


@pytest.mark.gpu
def test_cuda_decode_and_mixed_graph_capture_and_backend_load() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.ops.backends.cuda import attention as cuda_attn
    from ayaka.ops.backends.cuda import kernels

    if not kernels.is_available():
        pytest.skip("ayaka_cuda_kernels not built")

    backend = load_backend(["cuda", "torch"], device="cuda", dtype=DType.BF16, cuda_graph=True)
    assert backend.providers["attention"] == "cuda"
    assert backend.providers["kvcache"] == "cuda"

    device = torch.device("cuda")
    num_heads, num_kv_heads, head_dim, block_size, max_blocks = 16, 4, 128, 16, 8
    buffers = _make_kv_buffers(
        torch,
        num_blocks=32,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        layout=KVLayoutKind.NHD,
        is_fp8=False,
        device=device,
    )
    meta = cuda_attn.graph_metadata(4, max_blocks, block_size, device, num_splits=4)
    q = torch.randn((4, num_heads, head_dim), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(q)
    scale = 1.0 / math.sqrt(head_dim)

    kv_lens_cpu = torch.tensor([48, 33, 0, 0], dtype=torch.int32)
    bt_cpu = torch.randint(1, 32, (4, max_blocks), dtype=torch.int32)
    bt_cpu[2:] = 0
    cuda_attn.update_graph_metadata(meta, kv_lens_cpu, bt_cpu)

    # Warmup workspace before capture
    cuda_attn.attend(q, buffers, meta, out, scale=scale)  # type: ignore[arg-type]
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cuda_attn.attend(q, buffers, meta, out, scale=scale)  # type: ignore[arg-type]
    kv_lens_cpu[0] = 64
    cuda_attn.update_graph_metadata(meta, kv_lens_cpu, bt_cpu)
    g.replay()
    torch.cuda.synchronize()

    assert torch.isfinite(out[:2]).all()
    assert torch.equal(out[2:], torch.zeros_like(out[2:]))
