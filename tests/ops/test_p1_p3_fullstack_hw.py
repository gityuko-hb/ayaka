"""Verification tests for Waves P1-P3 Full-Stack Hardware Optimizations (GPU x RAM x SSD x CPU)."""

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING

import pytest

pytest.importorskip("torch")

import torch
from torch.nn import functional

from ayaka.core.types import KVLayoutKind
from ayaka.device.numa import (
    SIMD_AVX2,
    SIMD_SCALAR,
    cpu_simd_level,
    cpu_simd_name,
    physical_core_count,
)
from ayaka.kvcache.io_link import (
    ARENA_PAGE_BYTES,
    IO_OP_READ,
    IO_OP_WRITE,
    IO_PRIO_HIGH,
    ArenaSealLog,
    IoBatchItem,
    StripedArenaSealLog,
    UnifiedIoLink,
    coalesce_io_items,
)
from ayaka.kvcache.sealkv import SEALKV_K4V4_CODEC, SealKVPool, SealKVSpec
from ayaka.kvcache.sealkv_manager import SealKVGraphBuffers, SealKVSessionManager
from ayaka.layers.ffn.dense import SplitGatedMLP
from ayaka.memory.cpu_simd import cpu_bf16_gemv, cpu_lut3_linear, has_native_cpu_simd
from ayaka.memory.pinned_ring import ZeroBouncePinnedRing
from ayaka.ops.backend import load_backend
from ayaka.ops.backends.cuda.kernels import (
    fused_add_rms_norm,
    fused_qkv_qknorm_rope_store,
    fused_silu_and_mul,
    set_l2_persist_window,
)
from ayaka.scheduler.backend import resolve_scheduler_backend
from ayaka.utils.dtypes import DType
from ayaka.utils.native_lib import load_native_kernels

if TYPE_CHECKING:
    from pathlib import Path


def _ref_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, interleaved: bool
) -> torch.Tensor:
    xf = x.float()
    half = cos.shape[-1]
    rot = xf[..., : 2 * half]
    pass_t = xf[..., 2 * half :]
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    if interleaved:
        x0 = rot[..., 0::2]
        x1 = rot[..., 1::2]
        o0 = x0 * c - x1 * s
        o1 = x1 * c + x0 * s
        out = torch.stack((o0, o1), dim=-1).flatten(-2)
    else:
        x0 = rot[..., :half]
        x1 = rot[..., half:]
        out = torch.cat((x0 * c - x1 * s, x1 * c + x0 * s), dim=-1)
    return torch.cat((out, pass_t), dim=-1).to(x.dtype)


def _ref_head_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w.float()).to(x.dtype)


def _pack_lut3(indices: torch.Tensor) -> torch.Tensor:
    """Pack [N, K] uint8 indices in 0..7 into [N, (K // 32) * 3] int32 matching lut3_gemm.cu."""
    n, k = indices.shape
    num_packs = k // 32
    idx_u = indices.to(torch.int64).view(n, num_packs, 32)
    w0 = torch.zeros((n, num_packs), dtype=torch.int64)
    w1 = torch.zeros((n, num_packs), dtype=torch.int64)
    w2 = torch.zeros((n, num_packs), dtype=torch.int64)
    for i in range(32):
        bit = 3 * i
        v = idx_u[:, :, i] & 7
        if bit < 30:
            w0 |= v << bit
        elif bit == 30:
            w0 |= (v & 3) << 30
            w1 |= (v >> 2) & 1
        elif bit < 63:
            w1 |= v << (bit - 32)
        elif bit == 63:
            w1 |= (v & 1) << 31
            w2 |= (v >> 1) & 3
        else:
            w2 |= v << (bit - 64)
    stacked = torch.stack((w0, w1, w2), dim=-1).view(n, num_packs * 3)
    return stacked.to(torch.uint32).view(torch.int32).contiguous()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for P1 GPU fused kernels")
@pytest.mark.parametrize("with_qknorm", [False, True])
@pytest.mark.parametrize("interleaved", [False, True])
def test_p1_fused_qkv_qknorm_rope_store_parity(with_qknorm: bool, interleaved: bool) -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_rows, num_heads, num_kv_heads, head_dim = 17, 16, 4, 128
    block_size, num_blocks, max_pos = 16, 8, 64
    eps = 1e-6

    qkv = torch.randn(
        num_rows, (num_heads + 2 * num_kv_heads) * head_dim, device=device, dtype=dtype
    )
    q_norm_w = torch.randn(head_dim, device=device, dtype=dtype) if with_qknorm else None
    k_norm_w = torch.randn(head_dim, device=device, dtype=dtype) if with_qknorm else None

    angles = torch.randn(max_pos, head_dim // 2, device=device, dtype=torch.float32)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    cos_sin_cache = torch.cat((cos, sin), dim=-1).contiguous()
    positions = torch.arange(num_rows, device=device, dtype=torch.int64) * 3
    slot_mapping = torch.arange(num_rows, device=device, dtype=torch.int64) + 16

    k_cache = torch.zeros(
        num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dtype
    )
    v_cache = torch.zeros_like(k_cache)
    q_out = torch.empty(num_rows, num_heads, head_dim, device=device, dtype=dtype)

    fused_qkv_qknorm_rope_store(
        qkv=qkv,
        q_norm_weight=q_norm_w,
        k_norm_weight=k_norm_w,
        cos_sin_cache=cos_sin_cache,
        positions=positions,
        slot_mapping=slot_mapping,
        q_out=q_out,
        k_cache=k_cache,
        v_cache=v_cache,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rotary_dim=head_dim,
        interleaved=interleaved,
        layout=KVLayoutKind.NHD,
        is_fp8=False,
        eps=eps,
    )

    # PyTorch reference
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    q_ref = qkv[:, :q_size].view(num_rows, num_heads, head_dim)
    k_ref = qkv[:, q_size : q_size + kv_size].view(num_rows, num_kv_heads, head_dim)
    v_ref = qkv[:, q_size + kv_size :].view(num_rows, num_kv_heads, head_dim)
    if q_norm_w is not None and k_norm_w is not None:
        q_ref = _ref_head_rmsnorm(q_ref, q_norm_w, eps)
        k_ref = _ref_head_rmsnorm(k_ref, k_norm_w, eps)
    q_ref = _ref_rope(q_ref, cos[positions], sin[positions], interleaved=interleaved)
    k_ref = _ref_rope(k_ref, cos[positions], sin[positions], interleaved=interleaved)

    torch.testing.assert_close(q_out.float(), q_ref.float(), atol=2e-2, rtol=2e-2)
    flat_k = k_cache.view(-1, num_kv_heads, head_dim)[slot_mapping]
    flat_v = v_cache.view(-1, num_kv_heads, head_dim)[slot_mapping]
    torch.testing.assert_close(flat_k.float(), k_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(flat_v.float(), v_ref.float(), atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for P1 norm/act/L2")
def test_p1_fused_add_rms_norm_silu_mul_and_l2_pin() -> None:
    torch.manual_seed(7)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    x = torch.randn(32, 2048, device=device, dtype=dtype)
    res = torch.randn(32, 2048, device=device, dtype=dtype)
    w = torch.randn(2048, device=device, dtype=dtype)

    x_ref = (x.float() + res.float()).to(dtype)
    inv = torch.rsqrt(x_ref.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    norm_ref = (x_ref.float() * inv * w.float()).to(dtype)

    fused_add_rms_norm(x, res, w, eps=1e-6)
    torch.testing.assert_close(res.float(), x_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(x.float(), norm_ref.float(), atol=2e-2, rtol=2e-2)

    gate_up = torch.randn(16, 4096, device=device, dtype=dtype)
    out = torch.empty(16, 2048, device=device, dtype=dtype)
    fused_silu_and_mul(gate_up, out)
    ref_act = (functional.silu(gate_up[:, :2048].float()) * gate_up[:, 2048:].float()).to(dtype)
    torch.testing.assert_close(out.float(), ref_act.float(), atol=2e-2, rtol=2e-2)

    # L2 persistence window & SealKV sink pinning
    set_l2_persist_window(out, hit_ratio=0.5)
    pool = SealKVPool(
        SealKVSpec(
            num_layers=2,
            num_kv_heads=4,
            head_dim=64,
            dtype=DType.BF16,
            codec=SEALKV_K4V4_CODEC,
        ),
        num_raw_blocks=8,
        num_sealed_blocks=16,
        device=device,
    )
    assert pool.pin_sink_in_l2(hit_ratio=0.5) is True


def test_p2_hugepage_ring_registered_ioring_coalesce_and_striping(tmp_path: Path) -> None:
    # 1. Coalescing adjacent 4 KiB items into 64 KiB SQEs
    base_ptr = 0x100000
    items = [
        IoBatchItem(
            arena_offset=i * ARENA_PAGE_BYTES,
            host_ptr=base_ptr + i * ARENA_PAGE_BYTES,
            nbytes=ARENA_PAGE_BYTES,
            op=IO_OP_READ,
            prio=IO_PRIO_HIGH,
        )
        for i in range(20)
    ]
    merged = coalesce_io_items(items, max_bytes=65536)
    assert len(merged) == 2
    assert merged[0].nbytes == 65536
    assert merged[1].nbytes == 4 * ARENA_PAGE_BYTES

    # 2. ZeroBouncePinnedRing + Registered IoRing + Zero-Bounce NVMe read into pinned slot
    with ZeroBouncePinnedRing(
        num_slots=4, slot_bytes=16384, register_cuda=torch.cuda.is_available()
    ) as ring:
        assert ring.host_ptr != 0
        assert ring.host_ptr % ARENA_PAGE_BYTES == 0
        if torch.cuda.is_available():
            assert ring.dev_ptr != 0

        arena_file = tmp_path / "p2_reg_arena.bin"
        link = UnifiedIoLink(arena_file, total_bytes=256 * 1024, queue_depth=64)
        try:
            # Registration is native only; without the library the link reports False and copies.
            assert link.register_pinned_ring(ring) is (load_native_kernels() is not None)
            # Write 16 KiB via registered buffer into arena and read back into slot 1
            payload = bytes([i & 0xFF for i in range(16384)])
            ctypes.memmove(ring.slot_host_ptr(0), payload, len(payload))
            link.submit_batch_sync(
                (
                    IoBatchItem(
                        arena_offset=0,
                        host_ptr=ring.slot_host_ptr(0),
                        nbytes=16384,
                        op=IO_OP_WRITE,
                        prio=IO_PRIO_HIGH,
                    ),
                )
            )
            link.submit_batch_sync(
                (
                    IoBatchItem(
                        arena_offset=0,
                        host_ptr=ring.slot_host_ptr(1),
                        nbytes=16384,
                        op=IO_OP_READ,
                        prio=IO_PRIO_HIGH,
                    ),
                )
            )
            assert ctypes.string_at(ring.slot_host_ptr(1), len(payload)) == payload
        finally:
            link.close()

        # ArenaSealLog zero-bounce read directly into pinned ring slot
        log = ArenaSealLog(tmp_path / "zb_log", max_bytes=256 * 1024)
        try:
            log.io_link.register_pinned_ring(ring)
            data = b"AYAKA_ZERO_BOUNCE_SEALKV_PAGE" * 100
            digest, wrote = log.put_seal_once(data)
            assert wrote is True
            res = log.read_into_pinned_slot(digest, ring, slot_index=2)
            assert res is not None
            off, plen = res
            assert plen == len(data)
            assert ctypes.string_at(ring.slot_host_ptr(2) + off, plen) == data
        finally:
            log.close()

    # 3. Multi-NVMe software striping
    striped = StripedArenaSealLog(
        [tmp_path / "nvme0", tmp_path / "nvme1"], max_bytes_per_drive=256 * 1024
    )
    try:
        assert striped.num_shards == 2
        payloads = [f"shard-block-{i}-".encode() * 64 for i in range(12)]
        digests = [striped.put_seal_once(p)[0] for p in payloads]
        got = striped.get_batch(digests)
        assert got == payloads
    finally:
        striped.close()


def test_p3_cpu_simd_bf16_lut3_numa_and_scheduler_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    assert physical_core_count() >= 1
    assert cpu_simd_level() >= SIMD_SCALAR
    assert cpu_simd_name() in ("scalar", "avx2_fma", "avx512f")
    if has_native_cpu_simd():
        assert cpu_simd_level() >= SIMD_AVX2

    torch.manual_seed(123)
    # 1. Zero-copy BF16 GEMV parity for M=1, 4, 7 with and without bias
    n, k = 256, 512
    w_bf16 = torch.randn(n, k, dtype=torch.bfloat16)
    bias = torch.randn(n, dtype=torch.float32)
    for m in (1, 4, 7):
        x = torch.randn(m, k, dtype=torch.float32)
        y = cpu_bf16_gemv(x, w_bf16, bias)
        y_ref = functional.linear(x, w_bf16.float(), bias)
        torch.testing.assert_close(y, y_ref, atol=1e-3, rtol=1e-3)

    # 2. 3-bit LUT-3 CPU linear parity matching lut3_gemm.cu exact bit layout
    if has_native_cpu_simd():
        lut = torch.tensor(
            [-1.732, -1.155, -0.656, -0.212, 0.212, 0.656, 1.155, 1.732], dtype=torch.float32
        )
        group_size = 128
        idx = torch.randint(0, 8, (n, k), dtype=torch.uint8)
        qw = _pack_lut3(idx)
        scales = torch.rand(n, k // group_size, dtype=torch.float32) * 0.5 + 0.1
        x = torch.randn(3, k, dtype=torch.float32)
        y_lut = cpu_lut3_linear(x, qw, scales, lut, bias, group_size=group_size)
        w_deq = lut[idx.long()] * scales.repeat_interleave(group_size, dim=1)
        y_lut_ref = functional.linear(x, w_deq, bias)
        torch.testing.assert_close(y_lut, y_lut_ref, atol=1e-3, rtol=1e-3)

    # 3. SplitGatedMLP CPU compute path uses zero-copy BF16 GEMV accurately
    ops = load_backend(("torch",), device="cpu", dtype=DType.BF16)
    split = SplitGatedMLP(
        128,
        256,
        vram_channels=64,
        ops=ops,
        dtype=torch.bfloat16,
        device="cpu",
        host_compute_max_rows=4,
    )
    inp = torch.randn(2, 128, dtype=torch.bfloat16)
    out_split = split(inp)
    assert out_split.shape == inp.shape
    assert split.host_compute_steps == 1

    # 4. Scheduler backend auto/env resolution
    monkeypatch.setenv("AYAKA_SCHEDULER_BACKEND", "auto")
    info = resolve_scheduler_backend("python")
    assert info.requested == "auto"
    assert info.active in ("python", "rust")


def test_p3_sealkv_async_overlap_eligibility_and_double_buffered_staging() -> None:
    pool = SealKVPool(
        SealKVSpec(
            num_layers=2,
            num_kv_heads=2,
            head_dim=64,
            dtype=DType.FP32,
            codec=SEALKV_K4V4_CODEC,
            sink_blocks=1,
            window_blocks=2,
        ),
        num_raw_blocks=8,
        num_sealed_blocks=16,
        device="cpu",
    )
    mgr = SealKVSessionManager(pool, model_id="overlap-test", enable_prefix_cache=False)
    # Admit 10-token prompt (fits in 1 raw block of size 16)
    mgr.admit("r0", list(range(10)))
    assert mgr.can_run_ahead_request("r0") is True
    assert mgr.can_overlap_decode(["r0"], [10]) is True

    # At position 15 (kv_len=16, exact block boundary), overlap pauses cleanly for 1 step
    assert mgr.can_overlap_decode(["r0"], [15]) is False

    # Double-buffered SealKVGraphBuffers supports alternating slots 0 and 1
    bufs = SealKVGraphBuffers.allocate(max_batch=2, max_blocks=8, device="cpu")
    assert bufs.host_staging_slot(0)[0].data_ptr() != bufs.host_staging_slot(1)[0].data_ptr()
    mgr.stage_graph_decode(["r0"], [11], [10], bucket=2, graph_bufs=bufs, slot=0)
    mgr.stage_graph_decode(["r0"], [12], [11], bucket=2, graph_bufs=bufs, slot=1)
    assert int(bufs.kv_lengths[0].item()) == 12
