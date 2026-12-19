"""Unit and GPU parity tests for P0-P2 Qwen3-8B performance optimizations."""

from __future__ import annotations

from typing import Any

import pytest

from ayaka.configs.device import DeviceConfig
from ayaka.core.types import KVLayoutKind
from ayaka.entrypoints.cli._flags import build_parser
from ayaka.entrypoints.cli.command import _engine_config  # pyright: ignore[reportPrivateUsage]
from ayaka.ops.backend import available_backends, load_backend
from ayaka.utils.dtypes import DType

torch: Any = pytest.importorskip("torch")


@pytest.mark.unit
def test_cli_defaults_align_with_perf_targets() -> None:
    parser = build_parser()
    args = parser.parse_args(["serve", "org/model", "--device", "cuda", "--dtype", "bf16"])
    cfg = _engine_config(args, max_running=args.max_running)

    assert cfg.device.graph_buckets == (1, 2, 4, 8, 16, 32)
    assert cfg.scheduler.max_tokens_per_step == 8192
    assert cfg.scheduler.backend == "auto"


@pytest.mark.unit
def test_cli_custom_graph_buckets_flag() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "serve",
            "org/model",
            "--device",
            "cuda",
            "--dtype",
            "bf16",
            "--graph-buckets",
            "1,4,8,16",
        ]
    )
    cfg = _engine_config(args, max_running=args.max_running)

    assert cfg.device.graph_buckets == (1, 4, 8, 16)
    assert DeviceConfig().graph_buckets == (1, 2, 4, 8, 16, 32)


@pytest.mark.unit
def test_cuda_backend_declares_norm_and_activation_graph_safe() -> None:
    cuda_caps = next(c for c in available_backends() if c.name == "cuda")
    assert {"activation", "attention", "kvcache", "norm"}.issubset(cuda_caps.families)
    assert {"activation", "attention", "kvcache", "norm"}.issubset(cuda_caps.graph_safe)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_vec8_fused_add_rms_norm_and_rms_norm_parity(dtype: Any) -> None:
    from ayaka.ops.backends.cuda import kernels as cuda_kernels
    from ayaka.ops.backends.torch import norm as ref_norm

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("requires CUDA GPU and built ayaka_cuda_kernels")

    torch.manual_seed(0)
    rows, hidden = 16, 4096
    x = torch.randn((rows, hidden), dtype=dtype, device="cuda")
    res = torch.randn((rows, hidden), dtype=dtype, device="cuda")
    w = torch.randn((hidden,), dtype=dtype, device="cuda")

    # 1. Fused Add + RMSNorm
    x_ref, res_ref = x.clone(), res.clone()
    ref_norm.fused_add_rms_norm(x_ref, res_ref, w, eps=1e-6)
    x_cu, res_cu = x.clone(), res.clone()
    assert cuda_kernels.fused_add_rms_norm(x_cu, res_cu, w, eps=1e-6)
    torch.testing.assert_close(res_cu, res_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x_cu, x_ref, rtol=1e-2, atol=1e-2)

    # 2. Standalone RMSNorm
    out_ref = torch.empty_like(x)
    ref_norm.rms_norm(x, w, out_ref, eps=1e-6)
    out_cu = torch.empty_like(x)
    assert cuda_kernels.fused_rms_norm(x, w, out_cu, eps=1e-6)
    torch.testing.assert_close(out_cu, out_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_vec8_fused_silu_and_mul_parity(dtype: Any) -> None:
    from ayaka.ops.backends.cuda import kernels as cuda_kernels
    from ayaka.ops.backends.torch import activation as ref_act

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("requires CUDA GPU and built ayaka_cuda_kernels")

    torch.manual_seed(1)
    rows, inter = 16, 12288
    gate_up = torch.randn((rows, inter * 2), dtype=dtype, device="cuda")
    out_ref = torch.empty((rows, inter), dtype=dtype, device="cuda")
    out_cu = torch.empty((rows, inter), dtype=dtype, device="cuda")

    ref_act.silu_and_mul(gate_up, out_ref)
    assert cuda_kernels.fused_silu_and_mul(gate_up, out_cu)
    torch.testing.assert_close(out_cu, out_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32], ids=["bf16", "fp16", "fp32"]
)
def test_fused_argmax_matches_reference_and_breaks_ties_smallest_id(dtype: Any) -> None:
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("requires CUDA GPU and built ayaka_cuda_kernels")

    torch.manual_seed(2)
    rows, vocab = 16, 151936
    logits = torch.randn((rows, vocab), dtype=dtype, device="cuda")
    # Inject exact ties on row 0 and row 7 (non-aligned indices)
    logits[0, 17] = 50.0
    logits[0, 99999] = 50.0
    logits[7, 4096] = 60.0
    logits[7, 4097] = 60.0
    logits[7, 151935] = 60.0

    out_cu = torch.empty((rows,), dtype=torch.int64, device="cuda")
    assert cuda_kernels.fused_argmax(logits, out_cu)

    wide = logits.float()
    ids = torch.arange(vocab, device="cuda")
    best = wide.amax(dim=-1, keepdim=True)
    expected = torch.where(wide == best, ids, vocab).amin(dim=-1)

    assert torch.equal(out_cu, expected)
    assert int(out_cu[0].item()) == 17
    assert int(out_cu[7].item()) == 4096


@pytest.mark.gpu
def test_fused_qkv_hd128_i32pos_matches_qwen3_reference() -> None:
    from ayaka.ops.backends.cuda import kernels as cuda_kernels
    from ayaka.ops.backends.torch import norm as ref_norm
    from ayaka.ops.backends.torch import rope as ref_rope

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("requires CUDA GPU and built ayaka_cuda_kernels")

    torch.manual_seed(3)
    rows, num_heads, num_kv_heads, head_dim, block_size = 16, 32, 8, 128, 16
    q_w = num_heads * head_dim
    kv_w = num_kv_heads * head_dim
    dtype = torch.bfloat16

    qkv = torch.randn((rows, q_w + 2 * kv_w), dtype=dtype, device="cuda")
    qn_w = torch.randn((head_dim,), dtype=dtype, device="cuda")
    kn_w = torch.randn((head_dim,), dtype=dtype, device="cuda")
    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, head_dim, 2, device="cuda").float() / head_dim))
    cos_sin = torch.empty((64, head_dim), dtype=torch.float32, device="cuda")
    ref_rope.build_cache(inv_freq, cos_sin, attention_factor=1.0)
    positions_i32 = torch.arange(rows, dtype=torch.int32, device="cuda")
    slot_mapping = torch.arange(rows, dtype=torch.int64, device="cuda") + block_size

    # Reference path
    q_r, k_r, v_r = qkv.split([q_w, kv_w, kv_w], dim=-1)
    q_r = q_r.reshape(rows, num_heads, head_dim).contiguous()
    k_r = k_r.reshape(rows, num_kv_heads, head_dim).contiguous()
    v_r = v_r.reshape(rows, num_kv_heads, head_dim).contiguous()
    q_n, k_n = torch.empty_like(q_r), torch.empty_like(k_r)
    ref_norm.rms_norm(q_r, qn_w, q_n, eps=1e-6)
    ref_norm.rms_norm(k_r, kn_w, k_n, eps=1e-6)
    ref_rope.apply(positions_i32, q_n, k_n, cos_sin, interleaved=False)

    # Fused hd128 register path with int32 positions
    q_out = torch.empty((rows, num_heads, head_dim), dtype=dtype, device="cuda")
    k_cache = torch.zeros((4, block_size, num_kv_heads, head_dim), dtype=dtype, device="cuda")
    v_cache = torch.zeros((4, block_size, num_kv_heads, head_dim), dtype=dtype, device="cuda")
    assert cuda_kernels.fused_qkv_qknorm_rope_store(
        qkv,
        qn_w,
        kn_w,
        cos_sin,
        positions_i32,
        slot_mapping,
        q_out,
        k_cache,
        v_cache,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rotary_dim=head_dim,
        interleaved=False,
        layout=KVLayoutKind.NHD,
        is_fp8=False,
        eps=1e-6,
    )
    torch.testing.assert_close(q_out, q_n, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k_cache[1], k_n, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(v_cache[1], v_r, rtol=1e-2, atol=1e-2)

    # Verify cuda backend loads norm + activation cleanly
    ops = load_backend(["cuda", "torch"], device="cuda", dtype=DType.BF16, cuda_graph=True)
    assert ops.providers["norm"] == "cuda"
    assert ops.providers["activation"] == "cuda"


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
def test_triton_fused_tier2_kernels_parity() -> None:
    """Tier-2 Triton fallback kernels compile and match Torch references under Triton 3.8+."""
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA GPU")

    from ayaka.ops.backends.torch import activation as ref_act
    from ayaka.ops.backends.torch import norm as ref_norm
    from ayaka.ops.backends.torch import rope as ref_rope
    from ayaka.ops.backends.triton import fused_ops as triton_fused

    assert triton_fused.is_available()
    torch.manual_seed(7)
    dtype = torch.bfloat16
    rows, hidden, inter = 8, 256, 512

    x = torch.randn((rows, hidden), dtype=dtype, device="cuda")
    res = torch.randn((rows, hidden), dtype=dtype, device="cuda")
    w = torch.randn((hidden,), dtype=dtype, device="cuda")

    out_ref = torch.empty_like(x)
    out_tri = torch.empty_like(x)
    ref_norm.rms_norm(x, w, out_ref, eps=1e-6)
    assert triton_fused.triton_rms_norm(x, w, out_tri, eps=1e-6)
    torch.testing.assert_close(out_tri, out_ref, rtol=1e-2, atol=1e-2)

    x_ref, res_ref = x.clone(), res.clone()
    x_tri, res_tri = x.clone(), res.clone()
    ref_norm.fused_add_rms_norm(x_ref, res_ref, w, eps=1e-6)
    assert triton_fused.triton_fused_add_rms_norm(x_tri, res_tri, w, eps=1e-6)
    torch.testing.assert_close(res_tri, res_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x_tri, x_ref, rtol=1e-2, atol=1e-2)

    gate_up = torch.randn((rows, inter * 2), dtype=dtype, device="cuda")
    act_ref = torch.empty((rows, inter), dtype=dtype, device="cuda")
    act_tri = torch.empty((rows, inter), dtype=dtype, device="cuda")
    ref_act.silu_and_mul(gate_up, act_ref)
    assert triton_fused.triton_silu_and_mul(gate_up, act_tri)
    torch.testing.assert_close(act_tri, act_ref, rtol=1e-2, atol=1e-2)

    num_heads, num_kv_heads, head_dim, block_size = 4, 2, 128, 16
    q_w, kv_w = num_heads * head_dim, num_kv_heads * head_dim
    qkv = torch.randn((rows, q_w + 2 * kv_w), dtype=dtype, device="cuda")
    qn_w = torch.randn((head_dim,), dtype=dtype, device="cuda")
    kn_w = torch.randn((head_dim,), dtype=dtype, device="cuda")
    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, head_dim, 2, device="cuda").float() / head_dim))
    cos_sin = torch.empty((32, head_dim), dtype=torch.float32, device="cuda")
    ref_rope.build_cache(inv_freq, cos_sin, attention_factor=1.0)
    positions_i32 = torch.arange(rows, dtype=torch.int32, device="cuda")
    slot_mapping = torch.arange(rows, dtype=torch.int64, device="cuda") + block_size

    q_r, k_r, v_r = qkv.split([q_w, kv_w, kv_w], dim=-1)
    q_r = q_r.reshape(rows, num_heads, head_dim).contiguous()
    k_r = k_r.reshape(rows, num_kv_heads, head_dim).contiguous()
    v_r = v_r.reshape(rows, num_kv_heads, head_dim).contiguous()
    q_n, k_n = torch.empty_like(q_r), torch.empty_like(k_r)
    ref_norm.rms_norm(q_r, qn_w, q_n, eps=1e-6)
    ref_norm.rms_norm(k_r, kn_w, k_n, eps=1e-6)
    ref_rope.apply(positions_i32, q_n, k_n, cos_sin, interleaved=False)

    q_out = torch.empty((rows, num_heads, head_dim), dtype=dtype, device="cuda")
    k_cache = torch.zeros((4, block_size, num_kv_heads, head_dim), dtype=dtype, device="cuda")
    v_cache = torch.zeros((4, block_size, num_kv_heads, head_dim), dtype=dtype, device="cuda")
    assert triton_fused.triton_qkv_qknorm_rope_store(
        qkv,
        qn_w,
        kn_w,
        cos_sin,
        positions_i32,
        slot_mapping,
        q_out,
        k_cache,
        v_cache,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rotary_dim=head_dim,
        interleaved=False,
        layout=KVLayoutKind.NHD,
        is_fp8=False,
        eps=1e-6,
    )
    torch.testing.assert_close(q_out, q_n, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k_cache[1, :rows], k_n, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(v_cache[1, :rows], v_r, rtol=1e-2, atol=1e-2)
