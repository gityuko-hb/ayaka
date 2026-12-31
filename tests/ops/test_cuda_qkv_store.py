"""The fused step from the projection to the queries and the cache, against plain PyTorch."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.core.types import KVLayoutKind  # noqa: E402

pytestmark = pytest.mark.gpu

ROWS, HEADS, KV_HEADS, BLOCK = 21, 6, 2, 16


def _kernels() -> Any:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.ops.backends.cuda import kernels

    if not kernels.is_available():
        pytest.skip("ayaka_cuda_kernels not built")
    return kernels


def _expected(x: Any, weight: Any, table: Any, positions: Any, rotary: int, eps: float) -> Any:
    x = x.float()
    if weight is not None:
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.float()
    if table is None:
        return x
    half = rotary // 2
    turn = table[positions.long()][:, None]
    cos, sin = turn[..., :half], turn[..., half:]
    first, second, rest = x[..., :half], x[..., half:rotary], x[..., rotary:]
    return torch.cat((first * cos - second * sin, second * cos + first * sin, rest), dim=-1)


@pytest.mark.parametrize(
    ("dim", "rotary"),
    [
        *[(64, 64), (128, 128), (128, 64), (192, 192), (192, 64), (256, 256), (256, 128)],
        # Without rotation, and what the kernel for any width takes.
        *[(64, 0), (256, 0), (128, 32), (96, 96)],
    ],
)
@pytest.mark.parametrize("norm", [False, True], ids=["plain", "norm"])
@pytest.mark.parametrize("fp8", [False, True], ids=["raw", "fp8"])
@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_queries_and_cache(
    dim: int, rotary: int, norm: bool, fp8: bool, layout: KVLayoutKind, dtype: str
) -> None:
    kernels = _kernels()
    generator = torch.Generator("cuda").manual_seed(dim + rotary)
    compute = getattr(torch, dtype)

    def normal(*shape: int) -> Any:
        return torch.randn(shape, device="cuda", generator=generator).to(compute)

    qkv = normal(ROWS, (HEADS + 2 * KV_HEADS) * dim)
    weights = (normal(dim), normal(dim)) if norm else (None, None)
    angles = torch.randn(100, rotary // 2, device="cuda", generator=generator)
    table = torch.cat((angles.cos(), angles.sin()), dim=-1) if rotary else None
    positions = torch.arange(ROWS, device="cuda", dtype=torch.int32) * 3 + 1
    slots = torch.randperm(8 * BLOCK, device="cuda", generator=generator)[:ROWS]
    slots[3] = -1  # a row that stores nothing
    inner = (BLOCK, KV_HEADS) if layout is KVLayoutKind.NHD else (KV_HEADS, BLOCK)
    store = torch.float8_e4m3fn if fp8 else compute
    caches = [torch.zeros((8, *inner, dim), device="cuda", dtype=store) for _ in range(2)]
    q = torch.empty(ROWS, HEADS, dim, device="cuda", dtype=compute)
    scales = (1.5, 0.75) if fp8 else (1.0, 1.0)
    assert kernels.fused_qkv_qknorm_rope_store(
        qkv,
        *weights,
        table,
        positions if rotary else None,
        slots,
        q,
        *caches,
        num_heads=HEADS,
        num_kv_heads=KV_HEADS,
        head_dim=dim,
        rotary_dim=rotary,
        interleaved=False,
        layout=layout,
        is_fp8=fp8,
        eps=1e-6,
        k_scale=scales[0],
        v_scale=scales[1],
    )

    parts = qkv.view(ROWS, -1, dim).split((HEADS, KV_HEADS, KV_HEADS), dim=1)
    wanted_q = _expected(parts[0], weights[0], table, positions, rotary, 1e-6)
    wanted_k = _expected(parts[1], weights[1], table, positions, rotary, 1e-6)
    torch.testing.assert_close(q.float(), wanted_q, rtol=1e-2, atol=1e-2)
    kept = slots >= 0
    error = 0.08 if fp8 else 1e-2
    for cache, wanted, scale in zip(caches, (wanted_k, parts[2].float()), scales, strict=True):
        rows = (cache if layout is KVLayoutKind.NHD else cache.transpose(1, 2)).flatten(0, 1)
        stored = rows[slots[kept]].float() * scale
        torch.testing.assert_close(stored, wanted[kept], rtol=error, atol=error)
        others = torch.ones(len(rows), dtype=torch.bool, device="cuda")
        others[slots[kept]] = False
        assert not rows[others].float().any()
