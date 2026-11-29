"""Quantized linear op contracts, capability dispatch, W4A16 reference parity, and lazy imports."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace
from typing import Any, cast

import pytest

from ayaka.core.errors import BackendError, ConfigError
from ayaka.device.capabilities import device_capabilities, parse_sm_arch
from ayaka.device.info import DeviceInfo
from ayaka.ops import backend as backend_module
from ayaka.ops.backend import BackendCaps, BackendFamilies, load_backend, register_backend
from ayaka.ops.linear import select_fp8_route, select_w4a16_route
from ayaka.utils.dtypes import COMPUTE_DTYPES, DType

pytestmark = pytest.mark.unit


def _awq_pack_u4(u4: Any) -> Any:
    """Pack ``[..., N]`` uint4 values in AutoAWQ nibble order ``[0, 2, 4, 6, 1, 3, 5, 7]``."""
    import torch

    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32, device=u4.device)
    grouped = u4.to(torch.int32).reshape(*u4.shape[:-1], u4.shape[-1] // 8, 8)
    return (grouped << shifts).sum(dim=-1).to(torch.int32)


def _seq_pack_u4_last(u4: Any) -> Any:
    """Pack ``[..., M]`` uint4 values sequentially along the last dimension."""
    import torch

    shifts = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28], dtype=torch.int32, device=u4.device)
    grouped = u4.to(torch.int32).reshape(*u4.shape[:-1], u4.shape[-1] // 8, 8)
    return (grouped << shifts).sum(dim=-1).to(torch.int32)


def _seq_pack_u4_first(u4: Any) -> Any:
    """Pack ``[K, N]`` uint4 values sequentially along dim 0 into ``[K // 8, N]`` int32."""
    import torch

    shifts = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28], dtype=torch.int32, device=u4.device)
    grouped = u4.to(torch.int32).reshape(u4.shape[0] // 8, 8, u4.shape[1])
    return (grouped << shifts.view(1, 8, 1)).sum(dim=1).to(torch.int32)


class TestDeviceCapabilitiesQuant:
    @pytest.mark.parametrize(
        ("arch", "expected"),
        [
            ("sm_75", (7, 5)),
            ("sm_80", (8, 0)),
            ("sm_86", (8, 6)),
            ("sm_89", (8, 9)),
            ("sm_90", (9, 0)),
            ("sm_120", (12, 0)),
            ("cpu", None),
            ("sm_", None),
            ("invalid", None),
        ],
    )
    def test_parse_sm_arch(self, arch: str, expected: tuple[int, int] | None) -> None:
        assert parse_sm_arch(arch) == expected

    @pytest.mark.parametrize(
        ("kind", "cc", "fp8", "w4a16"),
        [
            ("cpu", (0, 0), False, False),
            ("cuda", (7, 5), False, False),
            ("cuda", (8, 0), False, True),
            ("cuda", (8, 6), False, True),
            ("cuda", (8, 9), True, True),
            ("cuda", (9, 0), True, True),
        ],
    )
    def test_quant_capability_flags(
        self, kind: Any, cc: tuple[int, int], fp8: bool, w4a16: bool
    ) -> None:
        info = DeviceInfo(
            kind=kind,
            index=0,
            name="gpu" if kind == "cuda" else "cpu",
            total_bytes=8 * 2**30,
            free_bytes=8 * 2**30,
            compute_capability=cc,
        )
        caps = device_capabilities(info, platform="linux", wsl=False)

        assert caps.compute_capability == (cc if kind == "cuda" else (0, 0))
        assert caps.supports_fp8_gemm is fp8
        assert caps.supports_w4a16_kernel is w4a16


class TestRouteSelection:
    def test_fp8_routes_across_architectures(self) -> None:
        # sm_89+ (L4, RTX 40xx): native FP8 Tensor Cores
        assert (
            select_fp8_route((8, 9), device="cuda", dtype=DType.BF16, block=None, has_triton=False)
            == "scaled_mm"
        )
        assert (
            select_fp8_route(
                (8, 9), device="cuda", dtype=DType.BF16, block=(128, 128), has_triton=True
            )
            == "triton_block_fp8"
        )
        assert (
            select_fp8_route(
                (8, 9), device="cuda", dtype=DType.BF16, block=(128, 128), has_triton=False
            )
            == "slice_dequant"
        )

        # sm_80 (A100) and sm_86 (RTX 3050): no FP8 Tensor Cores -> W8A16 or slice fallback
        assert (
            select_fp8_route((8, 0), device="cuda", dtype=DType.BF16, block=None, has_triton=True)
            == "triton_w8a16"
        )
        assert (
            select_fp8_route((8, 0), device="cuda", dtype=DType.BF16, block=None, has_triton=False)
            == "slice_dequant"
        )
        assert (
            select_fp8_route(
                (8, 6), device="cuda", dtype=DType.FP16, block=(128, 128), has_triton=True
            )
            == "triton_w8a16"
        )

        # sm_75, CPU, fp32 -> slice_dequant
        assert (
            select_fp8_route((7, 5), device="cuda", dtype=DType.FP16, block=None, has_triton=True)
            == "slice_dequant"
        )
        assert (
            select_fp8_route(None, device="cpu", dtype=DType.BF16, block=None, has_triton=True)
            == "slice_dequant"
        )
        assert (
            select_fp8_route((8, 9), device="cuda", dtype=DType.FP32, block=None, has_triton=True)
            == "slice_dequant"
        )

    def test_w4a16_routes_across_architectures(self) -> None:
        assert (
            select_w4a16_route((8, 9), device="cuda", dtype=DType.BF16, has_triton=True)
            == "triton_w4a16"
        )
        assert (
            select_w4a16_route((8, 6), device="cuda", dtype=DType.FP16, has_triton=True)
            == "triton_w4a16"
        )
        assert (
            select_w4a16_route((8, 0), device="cuda", dtype=DType.BF16, has_triton=True)
            == "triton_w4a16"
        )
        assert (
            select_w4a16_route((8, 9), device="cuda", dtype=DType.BF16, has_triton=False)
            == "torch_dequant"
        )
        assert (
            select_w4a16_route((7, 5), device="cuda", dtype=DType.FP16, has_triton=True)
            == "torch_dequant"
        )
        assert (
            select_w4a16_route(None, device="cpu", dtype=DType.FP32, has_triton=True)
            == "torch_dequant"
        )


class TestBackendMinComputeCapability:
    def test_backend_below_min_sm_falls_back_to_next(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(backend_module, "_registry", {})
        all_families = frozenset(backend_module._FAMILIES)
        fast_caps = BackendCaps(
            name="sm89-linear",
            families=frozenset({"linear"}),
            platforms=frozenset({sys.platform}),
            devices=frozenset({"cuda"}),
            dtypes=frozenset({DType.FP16, DType.BF16}),
            graph_safe=frozenset({"linear"}),
            min_compute_capability=(8, 9),
        )
        fallback_caps = BackendCaps(
            name="fallback",
            families=all_families,
            platforms=frozenset({sys.platform}),
            devices=frozenset({"cpu", "cuda"}),
            dtypes=frozenset(COMPUTE_DTYPES),
            graph_safe=all_families,
            external_uniform=True,
            multi_row_attention=True,
        )
        register_backend(
            fast_caps,
            lambda: cast("BackendFamilies", {"linear": SimpleNamespace(owner="sm89-linear")}),
        )
        register_backend(
            fallback_caps,
            lambda: cast(
                "BackendFamilies",
                {f: SimpleNamespace(owner="fallback") for f in all_families},
            ),
        )

        on_a100 = load_backend(
            ["sm89-linear", "fallback"],
            device="cuda",
            dtype=DType.BF16,
            compute_capability=(8, 0),
        )
        on_l4 = load_backend(
            ["sm89-linear", "fallback"],
            device="cuda",
            dtype=DType.BF16,
            compute_capability=(8, 9),
        )

        assert on_a100.providers["linear"] == "fallback"
        assert on_l4.providers["linear"] == "sm89-linear"

    def test_sole_backend_below_min_sm_reports_reason(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(backend_module, "_registry", {})
        all_families = frozenset(backend_module._FAMILIES)
        caps = BackendCaps(
            name="ada-only",
            families=all_families,
            platforms=frozenset({sys.platform}),
            devices=frozenset({"cuda"}),
            dtypes=frozenset(COMPUTE_DTYPES),
            graph_safe=all_families,
            external_uniform=True,
            multi_row_attention=True,
            min_compute_capability=(8, 9),
        )
        register_backend(
            caps,
            lambda: cast(
                "BackendFamilies",
                {f: SimpleNamespace(owner="ada-only") for f in all_families},
            ),
        )

        with pytest.raises(
            ConfigError, match="needs compute capability sm_89 \\(device has sm_86\\)"
        ):
            load_backend(["ada-only"], device="cuda", dtype=DType.BF16, compute_capability=(8, 6))


class TestW4A16ReferenceParity:
    @pytest.mark.parametrize("packing", ["awq", "gptq", "packed_k"])
    @pytest.mark.parametrize("symmetric", [False, True])
    @pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
    def test_w4a16_linear_matches_exact_dequant(
        self, packing: Any, symmetric: bool, dtype_name: str
    ) -> None:
        torch = pytest.importorskip("torch")
        from ayaka.ops.backends.torch import linear as ops

        dtype = getattr(torch, dtype_name)
        gen = torch.Generator().manual_seed(42)
        in_features, out_features, group_size = 256, 32, 32
        num_groups = in_features // group_size
        w_u4_kn = torch.randint(
            0, 16, (in_features, out_features), generator=gen, dtype=torch.int32
        )
        scales_gn = (
            torch.rand((num_groups, out_features), generator=gen, dtype=torch.float32) * 0.05
            + 0.005
        )
        if symmetric:
            zeros_gn = torch.full((num_groups, out_features), 8, dtype=torch.int32)
            zp_offset = 0
        else:
            zeros_gn = torch.randint(
                1, 15, (num_groups, out_features), generator=gen, dtype=torch.int32
            )
            zp_offset = 1 if packing == "gptq" else 0

        dense_nk = (
            (w_u4_kn.float() - zeros_gn.repeat_interleave(group_size, dim=0).float())
            * scales_gn.repeat_interleave(group_size, dim=0)
        ).t()

        if packing == "awq":
            qweight = _awq_pack_u4(w_u4_kn)
            scales = scales_gn.to(dtype)
            qzeros = None if symmetric else _awq_pack_u4(zeros_gn)
        elif packing == "gptq":
            qweight = _seq_pack_u4_first(w_u4_kn)
            scales = scales_gn.to(dtype)
            qzeros = None if symmetric else _seq_pack_u4_last(zeros_gn - zp_offset)
        else:
            qweight = _seq_pack_u4_last(w_u4_kn.t().contiguous())
            scales = scales_gn.t().contiguous().to(dtype)
            qzeros = None if symmetric else _seq_pack_u4_last(zeros_gn.t().contiguous())

        x = torch.randn(2, 5, in_features, generator=gen, dtype=torch.float32)
        bias = torch.randn(out_features, generator=gen, dtype=torch.float32)
        out = torch.empty((2, 5, out_features), dtype=dtype)

        ops.w4a16_linear(
            x.to(dtype),
            qweight,
            scales,
            qzeros,
            bias.to(dtype),
            out,
            group_size=group_size,
            packing=packing,
            symmetric=symmetric,
            zp_offset=zp_offset,
        )
        expected = torch.nn.functional.linear(x.to(dtype), dense_nk.to(dtype), bias.to(dtype))
        tol = 1e-5 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(out, expected, rtol=tol, atol=tol)

    def test_w4a16_bad_arguments_refused(self) -> None:
        torch = pytest.importorskip("torch")
        from ayaka.ops.backends.torch import linear as ops

        x = torch.randn(2, 64, dtype=torch.float32)
        qweight = torch.zeros((64, 4), dtype=torch.int32)
        scales = torch.ones((2, 32), dtype=torch.float32)
        out = torch.empty((2, 32), dtype=torch.float32)

        with pytest.raises(BackendError, match="unknown W4A16 packing"):
            ops.w4a16_linear(
                x, qweight, scales, None, None, out, group_size=32, packing=cast("Any", "bad")
            )
        with pytest.raises(BackendError, match="group_size must be positive"):
            ops.w4a16_linear(x, qweight, scales, None, None, out, group_size=0, packing="awq")
        with pytest.raises(BackendError, match="features but weight takes"):
            ops.w4a16_linear(
                torch.randn(2, 32), qweight, scales, None, None, out, group_size=32, packing="awq"
            )
        with pytest.raises(BackendError, match="scales must be"):
            ops.w4a16_linear(
                x, qweight, torch.ones((1, 32)), None, None, out, group_size=32, packing="awq"
            )

    def test_scaled_linear_accepts_static_input_scale_and_refuses_bad(self) -> None:
        torch = pytest.importorskip("torch")
        from ayaka.ops.backends.torch import linear as ops

        x = torch.randn(2, 32, dtype=torch.float32)
        w = torch.ones((16, 32), dtype=torch.float8_e4m3fn)
        scale = torch.ones((16, 1), dtype=torch.float32)
        out = torch.empty((2, 16), dtype=torch.float32)

        ops.scaled_linear(
            x, w, scale, None, out, block=None, input_scale=torch.ones(1, dtype=torch.float32)
        )
        torch.testing.assert_close(
            out, x.sum(dim=-1, keepdim=True).expand(2, 16), rtol=1e-5, atol=1e-5
        )

        with pytest.raises(BackendError, match="input_scale"):
            ops.scaled_linear(
                x, w, scale, None, out, block=None, input_scale=torch.ones(2, dtype=torch.float32)
            )


def test_lazy_import_boundary_preserved() -> None:
    """Importing ayaka, device capabilities, and ops never imports torch, triton or nvml."""
    program = (
        "import sys\n"
        "import ayaka\n"
        "import ayaka.device\n"
        "import ayaka.device.capabilities\n"
        "import ayaka.ops\n"
        "import ayaka.ops.linear\n"
        "import ayaka.ops.backend\n"
        "for forbidden in ('torch', 'triton', 'pynvml'):\n"
        "    assert forbidden not in sys.modules, f'{forbidden} was eagerly imported'\n"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", program], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
