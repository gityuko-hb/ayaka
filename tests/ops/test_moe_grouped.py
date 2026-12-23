"""The grouped FP8 expert kernels against a float32 product with the exact weights."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.memory import expert_pool  # noqa: E402
from ayaka.memory.expert_pool import PagedExpertPool  # noqa: E402
from ayaka.ops.backends.triton.moe_grouped import TILE_ROWS, grouped_fp8_moe_rows  # noqa: E402
from ayaka.ops.backends.triton.moe_offload import triton_indexed_moe_rows  # noqa: E402

_HIDDEN, _INNER, _EXPERTS, _TOP_K = 256, 128, 6, 2


def _host_experts() -> tuple[Any, Any, tuple[Any, Any]]:
    generator = torch.Generator().manual_seed(3)

    def fp8(*shape: int) -> Any:
        return (torch.randn(shape, generator=generator) * 30).to(torch.float8_e4m3fn).pin_memory()

    def scale(*shape: int) -> Any:
        return (torch.rand(shape, generator=generator) * 3e-3).pin_memory()

    return (
        fp8(_EXPERTS, 2 * _INNER, _HIDDEN),
        fp8(_EXPERTS, _HIDDEN, _INNER),
        (scale(_EXPERTS, 2, 2), scale(_EXPERTS, 2, 1)),
    )


def _exact(weight: Any, scale: Any) -> Any:
    rows, cols = scale.shape
    wide = weight.float().view(rows, 128, cols, 128) * scale[:, None, :, None]
    return wide.reshape(weight.shape)


@pytest.mark.unit
def test_the_pool_cuts_tiles_the_kernels_accept() -> None:
    assert expert_pool._TILE_ROWS == TILE_ROWS


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
@pytest.mark.parametrize("slots", [2, 5, _EXPERTS])
def test_a_paged_fp8_prefill_is_the_exact_weighted_sum(slots: int) -> None:
    """Experts with one row, with a whole number of tiles and with a rest, over several groups."""
    pytest.importorskip("triton")
    gate_up, down, scales = _host_experts()
    rows = 97
    ids = torch.empty(rows, _TOP_K, dtype=torch.int32)
    ids[:, 0] = torch.arange(rows) // 32  # experts 0, 1 and 2: 32 rows each, expert 3: one row
    ids[:, 1] = 4 + (torch.arange(rows) % 3 == 0)
    ids = ids[torch.randperm(rows, generator=torch.Generator().manual_seed(1))]
    x = torch.randn(rows, _HIDDEN, device="cuda", dtype=torch.bfloat16)
    weights = torch.rand(rows, _TOP_K, device="cuda")
    calls: list[int] = []

    def grouped(*args: Any) -> Any:
        calls.append(int(args[1].shape[0]))
        return grouped_fp8_moe_rows(*args)

    def unused(*_: Any) -> Any:
        raise AssertionError("FP8 experts do not gather weight copies")

    pool = PagedExpertPool(
        slots, 1, _EXPERTS, _HIDDEN, _INNER, dtype=torch.bfloat16, device="cuda", fp8=True
    )
    actual = pool.dispatch_exact(
        0, x, gate_up, down, weights, ids.cuda(), unused, scales=scales, grouped_rows=grouped
    )

    assert sum(calls) == rows * _TOP_K
    expected = torch.zeros(rows, _HIDDEN, device="cuda")
    for expert in range(_EXPERTS):
        hidden = x.float() @ _exact(gate_up[expert], scales[0][expert]).cuda().T
        act = torch.nn.functional.silu(hidden[:, :_INNER]) * hidden[:, _INNER:]
        out = act.to(torch.bfloat16).float() @ _exact(down[expert], scales[1][expert]).cuda().T
        for rank in range(_TOP_K):
            chosen = ids[:, rank].cuda() == expert
            expected += out.to(torch.bfloat16).float() * (weights[:, rank] * chosen)[:, None]
    torch.testing.assert_close(
        actual.float(), expected, rtol=2e-2, atol=float(expected.std()) * 2e-2
    )


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
def test_a_paged_fp8_prefill_is_invariant_to_cache_residency_and_async_dma() -> None:
    """Rare hit experts must not switch kernels mid-layer across cold/primed/async states."""
    pytest.importorskip("triton")
    num_experts = 16
    generator = torch.Generator().manual_seed(11)
    gu = (
        (torch.randn(num_experts, 2 * _INNER, _HIDDEN, generator=generator) * 30)
        .to(torch.float8_e4m3fn)
        .pin_memory()
    )
    dn = (
        (torch.randn(num_experts, _HIDDEN, _INNER, generator=generator) * 30)
        .to(torch.float8_e4m3fn)
        .pin_memory()
    )
    scales = (
        (torch.rand(num_experts, 2, 2, generator=generator) * 3e-3).pin_memory(),
        (torch.rand(num_experts, 2, 1, generator=generator) * 3e-3).pin_memory(),
    )

    rows = 64
    ids = torch.empty(rows, _TOP_K, dtype=torch.int32)
    # Frequent experts (0..3) alongside 4 rare experts (12..15) with 1 route each (avg=1.0 <= 2.0).
    ids[:, 0] = torch.arange(rows) % 4
    ids[:, 1] = (torch.arange(rows) + 1) % 4
    ids[:4, 1] = torch.tensor([12, 13, 14, 15], dtype=torch.int32)
    x = torch.randn(rows, _HIDDEN, device="cuda", dtype=torch.bfloat16)
    weights = torch.rand(rows, _TOP_K, device="cuda")

    def unused(*_: Any) -> Any:
        raise AssertionError("FP8 experts do not gather weight copies")

    def run_dispatch(*, slots: int, prestage: list[int], async_dma: bool) -> tuple[Any, list[str]]:
        pool = PagedExpertPool(
            slots, 1, num_experts, _HIDDEN, _INNER, dtype=torch.bfloat16, device="cuda", fp8=True
        )
        if not async_dma:
            pool._dma_stream = None
        if prestage:
            pool.stage_experts(0, prestage, gu, dn, scales=scales)
        kernels_used: list[str] = []

        def tracked_indexed(*args: Any, **kwargs: Any) -> Any:
            kernels_used.append("indexed")
            return triton_indexed_moe_rows(*args, **kwargs)

        def tracked_grouped(*args: Any, **kwargs: Any) -> Any:
            kernels_used.append("grouped")
            return grouped_fp8_moe_rows(*args, **kwargs)

        out = pool.dispatch_exact(
            0,
            x,
            gu,
            dn,
            weights,
            ids.cuda(),
            unused,
            scales=scales,
            indexed_rows=tracked_indexed,
            grouped_rows=tracked_grouped,
        )
        return out, kernels_used

    cold_sync, cold_sync_kernels = run_dispatch(slots=4, prestage=[], async_dma=False)
    cold_async, cold_async_kernels = run_dispatch(slots=4, prestage=[], async_dma=True)
    rare_hits_async, rare_kernels = run_dispatch(slots=8, prestage=[12, 13, 14, 15], async_dma=True)
    warm_async, warm_kernels = run_dispatch(
        slots=num_experts, prestage=list(range(num_experts)), async_dma=True
    )

    assert set(cold_sync_kernels) == {"grouped"}
    assert set(cold_async_kernels) == {"grouped"}
    assert set(rare_kernels) == {"grouped"}
    assert set(warm_kernels) == {"grouped"}
    assert torch.equal(cold_async, cold_sync)
    assert torch.equal(rare_hits_async, cold_sync)
    assert torch.equal(warm_async, cold_sync)
