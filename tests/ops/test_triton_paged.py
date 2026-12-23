"""Triton kernels: paged attention on fragmented pages, and the fused decoder-layer kernels."""

from __future__ import annotations

from typing import Any

import pytest

from ayaka.core.types import ForwardMode, KVLayoutKind
from ayaka.ops.backend import load_backend
from ayaka.ops.backends.triton import fused_ops
from ayaka.ops.kvcache import FP8_E4M3_CODEC, RAW_CODEC, KVBuffers
from ayaka.utils.dtypes import DType

torch: Any = pytest.importorskip("torch")
# Triton 3.8 generates an AST node deprecated by Python 3.13 during JIT.
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning"),
]


@pytest.mark.parametrize("mode", [ForwardMode.DECODE, ForwardMode.VERIFY, ForwardMode.PREFILL])
@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
@pytest.mark.parametrize("fp8", [False, True])
def test_visible_prefix(mode: ForwardMode, layout: KVLayoutKind, fp8: bool) -> None:
    ops = load_backend(["triton_paged", "torch"], device="cuda", dtype=DType.BF16, head_dim=128)
    assert ops.providers["attention"] == "triton_paged"
    ref = load_backend(["torch"], device="cuda", dtype=DType.BF16)
    gen = torch.Generator().manual_seed(314)

    def cache() -> Any:
        x = torch.randn((8, 16, 2, 128), generator=gen)
        x[0].fill_(float("nan"))
        if layout is KVLayoutKind.HND:
            x = x.transpose(1, 2).contiguous()
        return x.to(device="cuda", dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16)

    kv = KVBuffers(cache(), cache(), layout, FP8_E4M3_CODEC if fp8 else RAW_CODEC, 0.5, 2.0)
    rows = [1, 1, 1] if mode is ForwardMode.DECODE else [5, 3, 2]

    def index(values: Any) -> Any:
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    meta = ops.attention.plan(
        mode, index(rows), index([35, 18, 0]), index([[3, 2, 5], [4, 1, 0], [0, 0, 0]]), 16
    )
    q = torch.randn((sum(rows), 8, 128), generator=gen).to(device="cuda", dtype=torch.bfloat16)
    actual = torch.empty_like(q)
    expected = torch.empty_like(q)
    ops.attention.attend(q, kv, meta, actual, scale=128**-0.5)
    ref.attention.attend(q, kv, meta, expected, scale=128**-0.5)
    torch.testing.assert_close(actual, expected, atol=0.016, rtol=0.01)
    assert not actual[-rows[-1] :].any()


@pytest.mark.parametrize("width", [128, 1024, 3072])
def test_decoder_norm_and_swiglu(width: int) -> None:
    ref = load_backend(["torch"], device="cuda", dtype=DType.BF16)
    assert fused_ops.is_available()
    x = torch.randn(9, width, device="cuda", dtype=torch.bfloat16)
    r = torch.randn_like(x)
    w = torch.randn_like(x[0])
    actual = torch.empty_like(x)
    expected = torch.empty_like(x)
    assert fused_ops.triton_rms_norm(x, w, actual, eps=1e-6)
    ref.norm.rms_norm(x, w, expected, eps=1e-6)
    torch.testing.assert_close(actual, expected)
    packed = torch.cat([x, r], -1)
    assert fused_ops.triton_silu_and_mul(packed, actual)
    ref.activation.silu_and_mul(packed, expected)
    torch.testing.assert_close(actual, expected)
    orig_r = r.clone()
    orig_x = x.clone()
    assert fused_ops.triton_fused_add_rms_norm(x, r, w, eps=1e-6)
    ref.norm.fused_add_rms_norm(orig_x, orig_r, w, eps=1e-6)
    torch.testing.assert_close(r, orig_r, atol=0, rtol=0)
    torch.testing.assert_close(x, orig_x)


@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("fp8", [False, True])
def test_rotate_and_write(layout: KVLayoutKind, interleaved: bool, fp8: bool) -> None:
    ref = load_backend(["torch"], device="cuda", dtype=DType.BF16)
    q = torch.randn(4, 8, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q[:, :2].contiguous())
    v = torch.randn_like(k)
    v[0, 0, 0] = 4096
    qkv = torch.cat([part.flatten(1) for part in (q, k, v)], dim=-1)
    rot = torch.empty(64, 128, device="cuda")
    ref.rope.build_cache(
        10000.0 ** (-torch.arange(0, 128, 2, device="cuda").float() / 128),
        rot,
        attention_factor=1.0,
    )
    pos = torch.tensor([2, 3, 17, 18], dtype=torch.int32, device="cuda")

    def idx(values: Any) -> Any:
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    meta = ref.attention.plan(
        ForwardMode.VERIFY, idx([2, 2]), idx([4, 19]), idx([[3, 0], [1, 2]]), 16
    )

    def buffers() -> KVBuffers:
        shape = (4, 2, 16, 128) if layout is KVLayoutKind.HND else (4, 16, 2, 128)
        t = torch.zeros(shape, device="cuda", dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16)
        return KVBuffers(t, t.clone(), layout, FP8_E4M3_CODEC if fp8 else RAW_CODEC, 2.0, 0.5)

    actual, expected = buffers(), buffers()
    q_out = torch.zeros_like(q)
    ran = fused_ops.triton_qkv_qknorm_rope_store(
        qkv,
        None,
        None,
        rot,
        pos,
        meta.slot_mapping,
        q_out,
        actual.k,
        actual.v,
        num_heads=8,
        num_kv_heads=2,
        head_dim=128,
        rotary_dim=128,
        interleaved=interleaved,
        layout=layout,
        is_fp8=fp8,
        eps=1e-6,
    )
    if fp8 or interleaved:
        # The kernel declines these and leaves the outputs alone, so the caller runs the plain ops.
        assert not ran
        assert not q_out.any()
        assert not actual.k.float().any()
        assert not actual.v.float().any()
        return
    assert ran
    ref.rope.apply(pos, q, k, rot, interleaved=interleaved)
    ref.kvcache.store(k, v, expected, meta)
    torch.testing.assert_close(q_out, q, atol=0, rtol=0)
    torch.testing.assert_close(actual.k, expected.k, atol=0, rtol=0)
    torch.testing.assert_close(actual.v, expected.v, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_dense_projection_independent_of_batch_size(dtype: Any) -> None:
    ops = load_backend(
        ["triton_stable", "torch"],
        device="cuda",
        dtype=DType.BF16 if dtype == torch.bfloat16 else DType.FP16,
    )
    assert ops.providers["linear"] == "triton_stable"
    x = torch.randn(33, 1024, device="cuda", dtype=dtype)
    weight = torch.randn(256, 1024, device="cuda", dtype=dtype)

    def project(rows: Any) -> Any:
        out = rows.new_empty(rows.shape[0], 256)
        ops.linear.linear(rows, weight, None, out)
        return out

    together = project(x)
    for row in (0, 4, 16, 32):
        torch.testing.assert_close(
            project(x[row : row + 1]), together[row : row + 1], atol=0, rtol=0
        )
    torch.testing.assert_close(
        together, (x.float() @ weight.float().T).to(dtype), atol=0.04, rtol=0.01
    )
