"""Multi-precision HostExperts CPU SIMD parity and MonolithicReplay integration tests (Phase M2)."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")
from torch.nn import functional  # noqa: E402

from ayaka.memory import _native_paged_pool as native  # noqa: E402
from ayaka.memory.expert_format import (  # noqa: E402
    ExpertWeightFormat,
    compute_expert_slab_layout,
)
from ayaka.memory.expert_pool import PagedExpertPool  # noqa: E402
from ayaka.ops.backends.torch.linear import dequantize_w4a16  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.weights.mxfp4 import dequantize_mxfp4  # noqa: E402
from ayaka.weights.nvfp4 import dequantize_nvfp4, quantize_nvfp4  # noqa: E402

_EXPERTS = 6
_HIDDEN = 256
_INNER = 128


def _pack_u4_k(u4: Any) -> Any:
    """Pack ``[..., K]`` uint8 values in ``0..15`` into ``[..., K // 8]`` int32 along K."""
    *prefix, k = u4.shape
    u4_g = u4.reshape(*prefix, k // 8, 8).to(torch.int32)
    shifts = torch.arange(8, dtype=torch.int32) * 4
    return (u4_g << shifts).sum(dim=-1).to(torch.int32).contiguous()


def _make_format_experts(
    fmt: ExpertWeightFormat,
    compute_dtype: Any,
    *,
    hidden: int = _HIDDEN,
    inner: int = _INNER,
    experts: int = _EXPERTS,
    group_size: int | None = None,
    zp_offset: int = 0,
    seed: int = 11,
) -> tuple[
    PagedExpertPool,
    Any,
    tuple[Any, Any],
    tuple[Any, Any] | None,
    tuple[Any, Any] | None,
    Any,
    Any,
]:
    """Build a pool, packed host slab, views, and exact float64 reference matrices for ``fmt``."""
    g = torch.Generator().manual_seed(seed)
    gu_gscale = 0.73 if fmt is ExpertWeightFormat.NVFP4_BLK16 else 1.0
    dn_gscale = 1.17 if fmt is ExpertWeightFormat.NVFP4_BLK16 else 1.0

    pool = PagedExpertPool(
        slots=4,
        num_layers=1,
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=inner,
        dtype=compute_dtype,
        device="cpu",
        weight_format=fmt,
        group_size=group_size,
        zp_offset=zp_offset,
        gate_up_global_scale=gu_gscale,
        down_global_scale=dn_gscale,
        contiguous=True,
    )
    gs = pool.slab_layout.group_size
    scales: tuple[Any, Any] | None = None
    zeros: tuple[Any, Any] | None = None

    if fmt.is_float:
        w_dt = {
            ExpertWeightFormat.FP32: torch.float32,
            ExpertWeightFormat.BF16: torch.bfloat16,
            ExpertWeightFormat.FP16: torch.float16,
        }[fmt]
        gu = (torch.randn((experts, 2 * inner, hidden), generator=g) * 0.25).to(w_dt)
        dn = (torch.randn((experts, hidden, inner), generator=g) * 0.25).to(w_dt)
        gu_ref = gu.double()
        dn_ref = dn.double()
    elif fmt is ExpertWeightFormat.FP8_BLOCK128:
        gu = (torch.randn((experts, 2 * inner, hidden), generator=g) * 0.4).to(torch.float8_e4m3fn)
        dn = (torch.randn((experts, hidden, inner), generator=g) * 0.4).to(torch.float8_e4m3fn)
        gus = torch.rand((experts, 2 * inner // 128, hidden // 128), generator=g) * 0.05 + 0.01
        dns = torch.rand((experts, hidden // 128, inner // 128), generator=g) * 0.05 + 0.01
        scales = (gus, dns)
        gu_ref = gu.double() * gus.double().repeat_interleave(128, 1).repeat_interleave(128, 2)
        dn_ref = dn.double() * dns.double().repeat_interleave(128, 1).repeat_interleave(128, 2)
    elif fmt is ExpertWeightFormat.FP8_CHANNEL:
        gu = (torch.randn((experts, 2 * inner, hidden), generator=g) * 0.4).to(torch.float8_e4m3fn)
        dn = (torch.randn((experts, hidden, inner), generator=g) * 0.4).to(torch.float8_e4m3fn)
        gus = torch.rand((experts, 2 * inner, 1), generator=g) * 0.05 + 0.01
        dns = torch.rand((experts, hidden, 1), generator=g) * 0.05 + 0.01
        scales = (gus, dns)
        gu_ref = gu.double() * gus.double()
        dn_ref = dn.double() * dns.double()
    elif fmt in (ExpertWeightFormat.INT4_G128_SYM, ExpertWeightFormat.INT4_G128_ASYM):
        gu_u4 = torch.randint(0, 16, (experts, 2 * inner, hidden), generator=g, dtype=torch.uint8)
        dn_u4 = torch.randint(0, 16, (experts, hidden, inner), generator=g, dtype=torch.uint8)
        gu = _pack_u4_k(gu_u4)
        dn = _pack_u4_k(dn_u4)
        gus = (torch.rand((experts, 2 * inner, hidden // gs), generator=g) * 0.04 + 0.01).to(
            compute_dtype
        )
        dns = (torch.rand((experts, hidden, inner // gs), generator=g) * 0.04 + 0.01).to(
            compute_dtype
        )
        scales = (gus, dns)
        if fmt is ExpertWeightFormat.INT4_G128_ASYM:
            guz = torch.randint(
                0, 15, (experts, 2 * inner, hidden // gs), generator=g, dtype=torch.uint8
            )
            dnz = torch.randint(
                0, 15, (experts, hidden, inner // gs), generator=g, dtype=torch.uint8
            )
            zeros = (guz, dnz)
        gu_ref = torch.stack(
            [
                dequantize_w4a16(
                    gu[e],
                    gus[e],
                    None if zeros is None else zeros[0][e],
                    group_size=gs,
                    packing="packed_k",
                    symmetric=(fmt is ExpertWeightFormat.INT4_G128_SYM),
                    zp_offset=zp_offset,
                    dtype=torch.float32,
                ).double()
                for e in range(experts)
            ]
        )
        dn_ref = torch.stack(
            [
                dequantize_w4a16(
                    dn[e],
                    dns[e],
                    None if zeros is None else zeros[1][e],
                    group_size=gs,
                    packing="packed_k",
                    symmetric=(fmt is ExpertWeightFormat.INT4_G128_SYM),
                    zp_offset=zp_offset,
                    dtype=torch.float32,
                ).double()
                for e in range(experts)
            ]
        )
    elif fmt is ExpertWeightFormat.MXFP4_BLK32:
        gu = torch.randint(
            0, 256, (experts, 2 * inner, hidden // 2), generator=g, dtype=torch.uint8
        )
        dn = torch.randint(0, 256, (experts, hidden, inner // 2), generator=g, dtype=torch.uint8)
        gus = torch.randint(
            120, 125, (experts, 2 * inner, hidden // 32), generator=g, dtype=torch.uint8
        )
        dns = torch.randint(
            120, 125, (experts, hidden, inner // 32), generator=g, dtype=torch.uint8
        )
        scales = (gus, dns)
        gu_ref = dequantize_mxfp4(
            gu.reshape(experts, 2 * inner, hidden // 32, 16), gus, dtype=torch.float32
        ).double()
        dn_ref = dequantize_mxfp4(
            dn.reshape(experts, hidden, inner // 32, 16), dns, dtype=torch.float32
        ).double()
    else:  # NVFP4_BLK16
        gu_raw = torch.randn((experts, 2 * inner, hidden), generator=g) * 0.4
        dn_raw = torch.randn((experts, hidden, inner), generator=g) * 0.4
        gu, gus, _ = quantize_nvfp4(gu_raw, global_scale=gu_gscale)
        dn, dns, _ = quantize_nvfp4(dn_raw, global_scale=dn_gscale)
        scales = (gus, dns)
        gu_ref = dequantize_nvfp4(gu, gus, global_scale=gu_gscale, dtype=torch.float32).double()
        dn_ref = dequantize_nvfp4(dn, dns, global_scale=dn_gscale, dtype=torch.float32).double()

    slab, views, packed_scales = pool.pack_host_slab(gu, dn, scales=scales, zeros=zeros)
    return pool, slab, views, packed_scales, zeros, gu_ref, dn_ref


def _expert_ref(gu_ref: Any, dn_ref: Any, rows: Any, compute_dtype: Any) -> Any:
    inner = dn_ref.shape[-1]
    both = rows.double() @ gu_ref.T
    act = (functional.silu(both[:, :inner]) * both[:, inner:]).to(compute_dtype)
    return act.double() @ dn_ref.T


@pytest.mark.unit
@pytest.mark.parametrize(
    ("fmt", "compute_dtype", "zp_offset"),
    [
        (ExpertWeightFormat.FP32, torch.float32, 0),
        (ExpertWeightFormat.BF16, torch.bfloat16, 0),
        (ExpertWeightFormat.FP16, torch.float16, 0),
        (ExpertWeightFormat.FP8_BLOCK128, torch.bfloat16, 0),
        (ExpertWeightFormat.FP8_CHANNEL, torch.bfloat16, 0),
        (ExpertWeightFormat.INT4_G128_SYM, torch.bfloat16, 0),
        (ExpertWeightFormat.INT4_G128_ASYM, torch.bfloat16, 0),
        (ExpertWeightFormat.INT4_G128_ASYM, torch.float16, 1),
        (ExpertWeightFormat.MXFP4_BLK32, torch.bfloat16, 0),
        (ExpertWeightFormat.NVFP4_BLK16, torch.bfloat16, 0),
    ],
)
@pytest.mark.parametrize("threads", [1, 4])
def test_host_experts_v2_matches_float64_reference_all_formats(
    fmt: ExpertWeightFormat, compute_dtype: Any, zp_offset: int, threads: int
) -> None:
    if not native.host_experts_v2_available():
        pytest.skip("ayaka_cuda_kernels built without host_experts_v2")
    pool, slab, _, _, _, gu_ref, dn_ref = _make_format_experts(
        fmt, compute_dtype, zp_offset=zp_offset
    )
    handle = native.host_experts_create_v2(pool.slab_layout, threads)
    assert handle is not None
    try:
        for count in (1, 2, 3, 5, 8):
            rows = torch.randn((count, _HIDDEN), generator=torch.Generator().manual_seed(count + 7))
            rows = rows.to(compute_dtype)
            out = native.host_experts_run_v2(handle, slab, rows)
            assert out.shape == (_EXPERTS, count, _HIDDEN)
            assert out.dtype == compute_dtype
            tol = 1e-4 if compute_dtype == torch.float32 else 0.015
            for e in range(_EXPERTS):
                ref = _expert_ref(gu_ref[e], dn_ref[e], rows, compute_dtype)
                err = float((out[e].double() - ref).abs().max())
                scale = max(float(ref.abs().max()), 1.0)
                assert err <= tol * scale, f"{fmt.name} rows={count} err={err} scale={scale}"
    finally:
        native.host_experts_destroy(handle)


@pytest.mark.unit
@pytest.mark.parametrize(
    "fmt",
    [
        ExpertWeightFormat.BF16,
        ExpertWeightFormat.FP8_CHANNEL,
        ExpertWeightFormat.MXFP4_BLK32,
        ExpertWeightFormat.NVFP4_BLK16,
    ],
)
def test_host_experts_v2_non_128_aligned_shapes(fmt: ExpertWeightFormat) -> None:
    if not native.host_experts_v2_available():
        pytest.skip("ayaka_cuda_kernels built without host_experts_v2")
    pool, slab, _, _, _, gu_ref, dn_ref = _make_format_experts(
        fmt, torch.bfloat16, hidden=160, inner=96, experts=3
    )
    handle = native.host_experts_create_v2(pool.slab_layout, 2)
    assert handle is not None
    try:
        rows = torch.randn((2, 160), dtype=torch.bfloat16)
        out = native.host_experts_run_v2(handle, slab, rows)
        for e in range(3):
            ref = _expert_ref(gu_ref[e], dn_ref[e], rows, torch.bfloat16)
            err = float((out[e].double() - ref).abs().max())
            assert err <= 0.015 * max(float(ref.abs().max()), 1.0)
    finally:
        native.host_experts_destroy(handle)


@pytest.mark.unit
def test_compute_expert_slab_layout_byte_alignment_all_formats() -> None:
    for fmt in ExpertWeightFormat:
        comp = DType.FP32 if fmt is ExpertWeightFormat.FP32 else DType.BF16
        layout = compute_expert_slab_layout(256, 128, fmt, comp)
        assert layout.slab_bytes % 16 == 0
        assert layout.gate_up_at == 0
        assert layout.down_at % 16 == 0
        assert layout.down_at > 0
        if fmt.has_scales:
            assert layout.gate_up_scale_at >= layout.down_at
            assert layout.down_scale_at > layout.gate_up_scale_at
        else:
            assert layout.gate_up_scale_at == -1
            assert layout.down_scale_at == -1
        if fmt.has_zeros:
            assert layout.gate_up_zp_at > layout.down_scale_at
            assert layout.down_zp_at > layout.gate_up_zp_at
        else:
            assert layout.gate_up_zp_at == -1
            assert layout.down_zp_at == -1


@pytest.mark.unit
@pytest.mark.parametrize(
    "fmt",
    [
        ExpertWeightFormat.FP32,
        ExpertWeightFormat.BF16,
        ExpertWeightFormat.FP8_BLOCK128,
        ExpertWeightFormat.FP8_CHANNEL,
        ExpertWeightFormat.INT4_G128_SYM,
        ExpertWeightFormat.INT4_G128_ASYM,
        ExpertWeightFormat.MXFP4_BLK32,
        ExpertWeightFormat.NVFP4_BLK16,
    ],
)
def test_paged_expert_pool_cpu_dispatch_exact_all_formats(fmt: ExpertWeightFormat) -> None:
    comp = torch.float32 if fmt is ExpertWeightFormat.FP32 else torch.bfloat16
    pool, _, views, scales, zeros, gu_ref, dn_ref = _make_format_experts(fmt, comp)
    rows = torch.randn((2, _HIDDEN), dtype=comp)
    ids = torch.tensor([[0, 3], [1, 5]], dtype=torch.int32)
    weights = torch.tensor([[0.6, 0.4], [0.3, 0.7]], dtype=torch.float32)

    def _dummy_rows(x: Any, gu: Any, dn: Any, slots: Any) -> Any:
        out = []
        for idx in range(x.shape[0]):
            s = int(slots[idx])
            h = functional.linear(x[idx : idx + 1].float(), gu[s].float())
            a = functional.silu(h[:, :_INNER]) * h[:, _INNER:]
            out.append(functional.linear(a, dn[s].float()).to(x.dtype))
        return torch.cat(out, dim=0)

    actual = pool.dispatch_exact(
        0, rows, views[0], views[1], weights, ids, _dummy_rows, scales=scales, zeros=zeros
    )
    expected = torch.zeros((2, _HIDDEN), dtype=torch.float64)
    for r in range(2):
        for k in range(2):
            e = int(ids[r, k])
            expected[r] += float(weights[r, k]) * _expert_ref(
                gu_ref[e], dn_ref[e], rows[r : r + 1], comp
            ).squeeze(0)
    tol = 1e-4 if comp == torch.float32 else 0.02
    err = float((actual.double() - expected).abs().max())
    assert err <= tol * max(float(expected.abs().max()), 1.0)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("fmt", "compute_dtype"),
    [
        (ExpertWeightFormat.FP32, torch.float32),
        (ExpertWeightFormat.BF16, torch.bfloat16),
        (ExpertWeightFormat.FP16, torch.float16),
        (ExpertWeightFormat.FP8_BLOCK128, torch.bfloat16),
        (ExpertWeightFormat.FP8_CHANNEL, torch.bfloat16),
        (ExpertWeightFormat.INT4_G128_SYM, torch.bfloat16),
        (ExpertWeightFormat.INT4_G128_ASYM, torch.bfloat16),
        (ExpertWeightFormat.MXFP4_BLK32, torch.bfloat16),
        (ExpertWeightFormat.NVFP4_BLK16, torch.bfloat16),
    ],
)
def test_monolithic_replay_with_host_experts_all_formats_gpu(
    fmt: ExpertWeightFormat, compute_dtype: Any
) -> None:
    if not torch.cuda.is_available() or not native.mono_replay_available():
        pytest.skip("CUDA or monolithic replay unavailable")
    cpu_pool, slab, views, scales, zeros, gu_ref, dn_ref = _make_format_experts(
        fmt, compute_dtype, seed=31
    )
    gpu_pool = PagedExpertPool(
        slots=3,  # smaller than _EXPERTS=6 so misses happen and run on HostExperts!
        num_layers=1,
        num_experts=_EXPERTS,
        hidden_size=_HIDDEN,
        intermediate_size=_INNER,
        dtype=compute_dtype,
        device="cuda",
        weight_format=fmt,
        group_size=cpu_pool.slab_layout.group_size or None,
        zp_offset=cpu_pool.slab_layout.zp_offset,
        gate_up_global_scale=cpu_pool.slab_layout.gate_up_global_scale,
        down_global_scale=cpu_pool.slab_layout.down_global_scale,
        use_pure_cache=False,
    )
    assert gpu_pool.use_host_experts(2) is True

    # Pre-warm experts 0 and 1 on GPU, leaving 2..5 on HostExperts.
    gpu_pool.stage_experts(
        0, [0, 1], views[0], views[1], scales=scales, zeros=zeros, host_slab=slab
    )
    torch.cuda.synchronize()

    rows_buf = torch.zeros((2, _HIDDEN), dtype=compute_dtype, device="cuda")
    ids_buf = torch.zeros((2, 2), dtype=torch.int32, device="cuda")
    weights_buf = torch.tensor([[0.6, 0.4], [0.25, 0.75]], dtype=torch.float32, device="cuda")
    out_holder: list[Any] = []

    def _never_called(x: Any, gu: Any, dn: Any, slots: Any) -> Any:
        raise AssertionError("indexed CUDA kernel should handle all formats directly")

    def _body() -> None:
        out_holder.clear()
        out_holder.append(
            gpu_pool.dispatch_monolithic(
                0,
                rows_buf,
                views[0],
                views[1],
                weights_buf,
                ids_buf,
                _never_called,
                scales=scales,
                zeros=zeros,
                host_slab=slab,
            )
        )

    handle = gpu_pool.capture_monolithic(_body, rows=2, pool=torch.cuda.graphs.graph_pool_handle())
    assert handle is not None
    out_buf = out_holder[0]

    # Step 1: mix of GPU hits (0, 1) and HostExperts misses (3, 5).
    gen = torch.Generator().manual_seed(99)
    x_cpu = torch.randn((2, _HIDDEN), generator=gen).to(compute_dtype)
    rows_buf.copy_(x_cpu)
    ids_cpu = torch.tensor([[0, 3], [1, 5]], dtype=torch.int32)
    ids_buf.copy_(ids_cpu)
    handle.replay()
    torch.cuda.synchronize()

    rstats = gpu_pool.replay_stats()
    assert rstats.host_experts >= 2, f"{fmt.name}: expected HostExperts misses, got {rstats}"

    expected = torch.zeros((2, _HIDDEN), dtype=torch.float64)
    for r in range(2):
        for k in range(2):
            e = int(ids_cpu[r, k])
            expected[r] += float(weights_buf[r, k].cpu()) * _expert_ref(
                gu_ref[e], dn_ref[e], x_cpu[r : r + 1], compute_dtype
            ).squeeze(0)
    tol = 1e-3 if compute_dtype == torch.float32 else 0.02
    err = float((out_buf.cpu().double() - expected).abs().max())
    assert err <= tol * max(float(expected.abs().max()), 1.0), (
        f"{fmt.name} monolithic hit+host miss err={err}"
    )

    # Step 2: 100% GPU hit (experts 0 and 1).
    prev_host = gpu_pool.replay_stats().host_experts
    ids_hit = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    ids_buf.copy_(ids_hit)
    handle.replay()
    torch.cuda.synchronize()
    assert gpu_pool.replay_stats().host_experts == prev_host
    expected_hit = torch.zeros((2, _HIDDEN), dtype=torch.float64)
    for r in range(2):
        for k in range(2):
            e = int(ids_hit[r, k])
            expected_hit[r] += float(weights_buf[r, k].cpu()) * _expert_ref(
                gu_ref[e], dn_ref[e], x_cpu[r : r + 1], compute_dtype
            ).squeeze(0)
    err_hit = float((out_buf.cpu().double() - expected_hit).abs().max())
    assert err_hit <= tol * max(float(expected_hit.abs().max()), 1.0), (
        f"{fmt.name} monolithic 100% hit err={err_hit}"
    )
