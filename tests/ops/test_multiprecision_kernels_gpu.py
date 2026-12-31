"""GPU parity, slot==0 sentinel, CUDA Graph, and placement tests for Phase M3 multi-precision."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")
from torch.nn import functional  # noqa: E402

from ayaka.configs.model import ModelConfig  # noqa: E402
from ayaka.engine.weight_placement import placement_units  # noqa: E402
from ayaka.layers.quantization.w4a16 import repack_w4a16_tensors  # noqa: E402
from ayaka.memory.placement import WeightAccess  # noqa: E402
from ayaka.models.registry import resolve_model  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.ops.backends.cuda import kernels  # noqa: E402
from ayaka.ops.backends.torch import linear as torch_linear  # noqa: E402
from ayaka.ops.backends.torch.linear import dequantize_w4a16  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.weights.mxfp4 import dequantize_mxfp4, mxfp4_linear  # noqa: E402
from ayaka.weights.nvfp4 import (  # noqa: E402
    dequantize_nvfp4,
    nvfp4_linear,
    quantize_nvfp4,
)
from ayaka.weights.quant import QuantFormat, read_quant_format  # noqa: E402
from placement_support import tiny_config  # noqa: E402


def _pack_u4_k(u4: Any) -> Any:
    *prefix, k = u4.shape
    u4_g = u4.reshape(*prefix, k // 8, 8).to(torch.int32)
    shifts = torch.arange(8, dtype=torch.int32, device=u4.device) * 4
    return (u4_g << shifts).sum(dim=-1).to(torch.int32).contiguous()


@pytest.mark.unit
def test_nvfp4_quant_format_and_roundtrip_cpu() -> None:
    qf_direct = read_quant_format({"quantization_config": {"quant_method": "nvfp4"}})
    assert qf_direct is not None
    assert qf_direct.producer == "nvfp4"
    assert qf_direct.weight_dtype is DType.FP4_E2M1
    assert qf_direct.block == (1, 16)

    qf_ct = read_quant_format(
        {
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": "nvfp4-pack-quantized",
                "config_groups": {
                    "group_0": {
                        "targets": ["Linear"],
                        "weights": {"type": "float", "num_bits": 4},
                    }
                },
            }
        }
    )
    assert qf_ct is not None
    assert qf_ct.producer == "nvfp4"

    torch.manual_seed(7)
    w = torch.randn(32, 64, dtype=torch.float32) * 0.5
    blocks, scales, gscale = quantize_nvfp4(w)
    restored = dequantize_nvfp4(blocks, scales, global_scale=gscale, dtype=torch.float32)
    rel_err = float((restored - w).norm() / w.norm())
    assert rel_err < 0.18
    x = torch.randn(2, 64, dtype=torch.bfloat16)
    y = nvfp4_linear(x, blocks, scales, global_scale=gscale, native=False)
    ref = functional.linear(x.float(), restored).to(torch.bfloat16)
    torch.testing.assert_close(y, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.unit
def test_cuda_multiprecision_wrappers_return_false_on_cpu() -> None:
    x = torch.randn(1, 128, dtype=torch.bfloat16)
    out = torch.empty(1, 128, dtype=torch.bfloat16)
    assert kernels.float_gemv(x, torch.zeros(128, 128, dtype=torch.bfloat16), None, out) is False
    assert (
        kernels.fp8_channel_gemv(
            x,
            torch.zeros(128, 128, dtype=torch.float8_e4m3fn),
            torch.ones(128, dtype=torch.float32),
            None,
            out,
        )
        is False
    )
    assert (
        kernels.int4_gemv(
            x,
            torch.zeros(128, 16, dtype=torch.int32),
            torch.ones(128, 1, dtype=torch.bfloat16),
            None,
            None,
            out,
        )
        is False
    )
    assert (
        kernels.nvfp4_gemm(
            x,
            torch.zeros(128, 64, dtype=torch.uint8),
            torch.ones(128, 8, dtype=torch.uint8),
            1.0,
            None,
            out,
        )
        is False
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("quant", "expected_slices"),
    [
        (None, 2),
        (
            QuantFormat(
                producer="compressed-tensors",
                weight_dtype=DType.FP8_E4M3,
                scale_layout="channel",
                block=None,
                scale_name="weight_scale",
            ),
            4,
        ),
        (
            QuantFormat(
                producer="compressed-tensors",
                weight_dtype=DType.INT4,
                scale_layout="group",
                block=None,
                scale_name="weight_scale",
                group_size=128,
                weight_name="weight_packed",
                symmetric=True,
                packing="packed_k",
            ),
            4,
        ),
        (
            QuantFormat(
                producer="gptq",
                weight_dtype=DType.INT4,
                scale_layout="group",
                block=None,
                scale_name="scales",
                group_size=128,
                weight_name="qweight",
                zero_point_name="qzeros",
                symmetric=False,
                packing="gptq",
                zp_offset=1,
            ),
            6,
        ),
        (
            QuantFormat(
                producer="mxfp4",
                weight_dtype=DType.FP4_E2M1,
                scale_layout="block",
                block=(1, 32),
                scale_name="scales",
            ),
            4,
        ),
        (
            QuantFormat(
                producer="nvfp4",
                weight_dtype=DType.FP4_E2M1,
                scale_layout="block",
                block=(1, 16),
                scale_name="weight_scale",
                weight_name="weight_packed",
            ),
            4,
        ),
    ],
)
def test_placement_units_accepts_all_safetensors_formats(
    quant: QuantFormat | None, expected_slices: int
) -> None:
    raw: dict[str, Any] = tiny_config(
        "hybrid_moe",
        hidden_size=128,
        intermediate_size=128,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        head_dim=32,
        num_attention_heads=4,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
    )
    config = ModelConfig.from_hf_config(raw)
    ops = load_backend(["torch"], device="cpu", dtype=DType.BF16)
    model_cls = resolve_model(config.architecture)
    model = model_cls(config, ops=ops, dtype=DType.BF16, device="meta", quant=quant)
    units = placement_units(model)
    routed = [u for u in units if u.access is WeightAccess.ROUTED]
    assert len(routed) == 24
    assert len(routed[0].slices) == expected_slices


@pytest.mark.unit
def test_mixed_precision_quant_plan_placement_units() -> None:
    """Mixed QuantPlan (BF16 GDN/attn + NVFP4/INT4 experts) yields valid placement units."""
    from ayaka.weights.quant_plan import ModuleQuantRule, QuantPlan

    raw: dict[str, Any] = tiny_config(
        "hybrid_moe",
        hidden_size=128,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
    )
    config = ModelConfig.from_hf_config(raw)
    ops = load_backend(["torch"], device="cpu", dtype=DType.BF16)
    model_cls = resolve_model(config.architecture)
    nvfp4_fmt = QuantFormat(
        producer="nvfp4",
        weight_dtype=DType.FP4_E2M1,
        scale_layout="block",
        block=(1, 16),
        scale_name="weight_scale",
        weight_name="weight_packed",
    )
    int4_asym_fmt = QuantFormat(
        producer="gptq",
        weight_dtype=DType.INT4,
        scale_layout="group",
        block=None,
        scale_name="scales",
        group_size=128,
        weight_name="qweight",
        zero_point_name="qzeros",
        symmetric=False,
        packing="gptq",
        zp_offset=1,
    )
    # Mix NVFP4 on layers 0..1, asymmetric INT4 on layers 2..3, and BF16 everywhere else.
    plan = QuantPlan(
        default=None,
        rules=(
            ModuleQuantRule(r"layers\.[01]\.mlp\.experts", nvfp4_fmt),
            ModuleQuantRule(r"layers\.[23]\.mlp\.experts", int4_asym_fmt),
        ),
    )
    model = model_cls(config, ops=ops, dtype=DType.BF16, device="meta", quant_plan=plan)
    units = placement_units(model)
    routed = [u for u in units if u.access is WeightAccess.ROUTED]
    assert len(routed) == 24
    layer_slices = {u.layer: len(u.slices) for u in routed}
    assert layer_slices == {0: 4, 1: 4, 2: 6, 3: 6}


@pytest.mark.gpu
@pytest.mark.parametrize("m_dim", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_float_gemv_gpu(m_dim: int, dtype: Any, with_bias: bool) -> None:
    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA or native library unavailable")
    torch.manual_seed(11 + m_dim)
    x = torch.randn(m_dim, 512, dtype=dtype, device="cuda")
    w = torch.randn(384, 512, dtype=dtype, device="cuda") * 0.25
    bias = torch.randn(384, dtype=dtype, device="cuda") * 0.1 if with_bias else None
    out = torch.empty(m_dim, 384, dtype=dtype, device="cuda")
    assert kernels.float_gemv(x, w, bias, out) is True
    ref = functional.linear(x.float(), w.float(), None if bias is None else bias.float()).to(dtype)
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)


@pytest.mark.gpu
@pytest.mark.parametrize("m_dim", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_fp8_channel_gemv_gpu(m_dim: int, dtype: Any, with_bias: bool) -> None:
    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA or native library unavailable")
    torch.manual_seed(21 + m_dim)
    x = torch.randn(m_dim, 512, dtype=dtype, device="cuda")
    w = (torch.randn(384, 512, device="cuda") * 0.4).to(torch.float8_e4m3fn)
    s = torch.rand(384, dtype=torch.float32, device="cuda") * 0.3 + 0.05
    bias = torch.randn(384, dtype=dtype, device="cuda") * 0.1 if with_bias else None
    out = torch.empty(m_dim, 384, dtype=dtype, device="cuda")
    assert kernels.fp8_channel_gemv(x, w, s, bias, out) is True
    ref = functional.linear(
        x.float(), w.float() * s[:, None], None if bias is None else bias.float()
    ).to(dtype)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("m_dim", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("packing", ["packed_k", "marlin"])
@pytest.mark.parametrize(("symmetric", "zp_offset"), [(True, 0), (False, 0), (False, 1)])
def test_int4_gemv_gpu(
    m_dim: int, dtype: Any, packing: str, symmetric: bool, zp_offset: int
) -> None:
    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA or native library unavailable")
    torch.manual_seed(31 + m_dim)
    n_dim, k_dim, group_size = 256, 512, 128
    x = torch.randn(m_dim, k_dim, dtype=dtype, device="cuda")
    u4 = torch.randint(0, 16, (n_dim, k_dim), device="cuda", dtype=torch.uint8)
    qw_pk = _pack_u4_k(u4)
    sc_pk = (torch.rand(n_dim, k_dim // group_size, device="cuda") * 0.05 + 0.01).to(dtype)
    zp_pk = (
        None
        if symmetric
        else torch.randint(0, 15, (n_dim, k_dim // group_size), device="cuda", dtype=torch.uint8)
    )
    bias = torch.randn(n_dim, dtype=dtype, device="cuda") * 0.1
    ref_w = dequantize_w4a16(
        qw_pk,
        sc_pk,
        zp_pk,
        group_size=group_size,
        packing="packed_k",
        symmetric=symmetric,
        zp_offset=zp_offset,
        dtype=torch.float32,
    )
    ref = functional.linear(x.float(), ref_w, bias.float()).to(dtype)

    if packing == "marlin":
        qw, sc, zp = repack_w4a16_tensors(qw_pk, sc_pk, zp_pk, packing="packed_k")
    else:
        qw, sc, zp = qw_pk, sc_pk, zp_pk

    out = torch.empty(m_dim, n_dim, dtype=dtype, device="cuda")
    assert (
        kernels.int4_gemv(
            x,
            qw,
            sc,
            zp,
            bias,
            out,
            group_size=group_size,
            packing=packing,
            symmetric=symmetric,
            zp_offset=zp_offset,
        )
        is True
    )
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("m_dim", [1, 3, 4])
@pytest.mark.parametrize("n_dim", [1, 6, 259, 264])
@pytest.mark.parametrize(
    ("packing", "zeros"),
    [("packed_k", None), ("packed_k", "bytes"), ("packed_k", "nibbles"), ("marlin", None)],
)
def test_int4_gemv_takes_any_number_of_rows_gpu(
    m_dim: int, n_dim: int, packing: str, zeros: str | None
) -> None:
    """Blocks cover 16 rows or 64 columns: the last one is partly empty here."""
    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA or native library unavailable")
    torch.manual_seed(n_dim)
    k_dim, group_size = 1536, 64  # one and a half steps of a warp
    groups = k_dim // group_size
    x = torch.randn(m_dim, k_dim, dtype=torch.bfloat16, device="cuda")
    qw = _pack_u4_k(torch.randint(0, 16, (n_dim, k_dim), device="cuda", dtype=torch.uint8))
    sc = (torch.rand(n_dim, groups, device="cuda") * 0.05 + 0.01).to(torch.bfloat16)
    zp: Any = None
    if zeros is not None:
        zp = torch.randint(0, 16, (n_dim, groups), device="cuda", dtype=torch.uint8)
    if zeros == "nibbles":
        zp = _pack_u4_k(zp)
    ref_w = dequantize_w4a16(
        qw,
        sc,
        zp,
        group_size=group_size,
        packing="packed_k",
        symmetric=zp is None,
        zp_offset=0,
        dtype=torch.float32,
    )
    if packing == "marlin":
        qw, sc, _ = repack_w4a16_tensors(qw, sc, None, packing="packed_k")

    def run(source: Any, target: Any) -> bool:
        return kernels.int4_gemv(
            source,
            qw,
            sc,
            zp,
            None,
            target,
            group_size=group_size,
            packing=packing,
            symmetric=zp is None,
        )

    guarded = torch.full((m_dim * n_dim + 64,), 7.0, dtype=x.dtype, device="cuda")
    out = guarded[: m_dim * n_dim].view(m_dim, n_dim)
    assert run(x, out) is True
    ref = functional.linear(x.float(), ref_w).to(x.dtype)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    assert bool((guarded[m_dim * n_dim :] == 7.0).all())  # nothing written past the last row

    shifted = torch.empty(m_dim * k_dim + 1, dtype=x.dtype, device="cuda")[1:]
    assert run(shifted.view(m_dim, k_dim), out) is False  # not aligned for 16-byte reads


def _int4_weight(
    n_dim: int, k_dim: int, group_size: int, packing: str, zeros: str | None, dtype: Any
) -> tuple[Any, Any, Any, Any]:
    """Random weights, scales and zero points in one layout, and the same weight dequantized."""
    groups = k_dim // group_size
    qw = _pack_u4_k(torch.randint(0, 16, (n_dim, k_dim), device="cuda", dtype=torch.uint8))
    sc = (torch.rand(n_dim, groups, device="cuda") * 0.05 + 0.01).to(dtype)
    zp: Any = None
    if zeros is not None:
        zp = torch.randint(0, 16, (n_dim, groups), device="cuda", dtype=torch.uint8)
    if zeros == "nibbles":
        zp = _pack_u4_k(zp)
    dense = dequantize_w4a16(
        qw,
        sc,
        zp,
        group_size=group_size,
        packing="packed_k",
        symmetric=zp is None,
        zp_offset=1,
        dtype=dtype,
    )
    if packing == "marlin":
        qw, sc, zp = repack_w4a16_tensors(qw, sc, zp, packing="packed_k")
    return qw, sc, zp, dense


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [16, 32, 128])
@pytest.mark.parametrize("group_size", [32, 128])
@pytest.mark.parametrize(
    ("packing", "zeros"),
    [
        ("packed_k", None),
        ("packed_k", "bytes"),
        ("packed_k", "nibbles"),
        ("marlin", None),
        ("marlin", "nibbles"),
    ],
)
def test_int4_gemm_decodes_every_weight_gpu(
    packing: str, zeros: str | None, group_size: int, rows: int, dtype: Any
) -> None:
    """With one-hot rows the product is the weight matrix itself, so it has to match bit for bit."""
    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA or native library unavailable")
    torch.manual_seed(rows)
    n_dim, k_dim = 200, 1024
    qw, sc, zp, dense = _int4_weight(n_dim, k_dim, group_size, packing, zeros, dtype)
    first = 384  # rows that touch groups in the middle, on both sides of a stage
    x = torch.eye(k_dim, dtype=dtype, device="cuda")[first : first + rows]
    out = torch.empty(rows, n_dim, dtype=dtype, device="cuda")
    assert kernels.int4_gemm(
        x,
        qw,
        sc,
        zp,
        None,
        out,
        group_size=group_size,
        packing=packing,
        symmetric=zp is None,
        zp_offset=1,
    )
    assert torch.equal(out, dense.t()[first : first + rows])


@pytest.mark.gpu
@pytest.mark.parametrize("m_dim", [1, 5, 17, 70])
@pytest.mark.parametrize(
    ("packing", "zeros", "n_dim"),
    [
        ("packed_k", None, 259),
        ("packed_k", "bytes", 37),
        ("marlin", None, 44),
        ("marlin", None, 264),
    ],
)
def test_int4_gemm_fills_partial_tiles_and_adds_bias_gpu(
    m_dim: int, packing: str, zeros: str | None, n_dim: int
) -> None:
    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA or native library unavailable")
    torch.manual_seed(m_dim)
    k_dim, group_size = 1120, 32  # the last stage of 128 columns is not full
    qw, sc, zp, dense = _int4_weight(n_dim, k_dim, group_size, packing, zeros, torch.bfloat16)
    x = torch.randn(m_dim, k_dim, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(n_dim, dtype=x.dtype, device="cuda")
    guarded = torch.full((m_dim * n_dim + 64,), 7.0, dtype=x.dtype, device="cuda")
    out = guarded[: m_dim * n_dim].view(m_dim, n_dim)

    def run(target: Any) -> bool:
        return kernels.int4_gemm(
            x,
            qw,
            sc,
            zp,
            bias,
            target,
            group_size=group_size,
            packing=packing,
            symmetric=zp is None,
            zp_offset=1,
        )

    assert run(out)
    ref = functional.linear(x.float(), dense.float(), bias.float()).to(x.dtype)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    assert bool((guarded[m_dim * n_dim :] == 7.0).all())  # nothing written past the last row

    captured = torch.empty_like(out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert run(captured)
    for _ in range(10):
        x.normal_()
        graph.replay()
        assert run(out)
        assert torch.equal(captured, out)


@pytest.mark.gpu
@pytest.mark.parametrize("m_dim", [3, 8, 40])
def test_w4a16_linear_needs_neither_triton_nor_dequantized_weights_gpu(
    m_dim: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA or native library unavailable")
    torch.manual_seed(m_dim)
    qw, sc, zp, dense = _int4_weight(96, 1024, 128, "marlin", "nibbles", torch.bfloat16)
    x = torch.randn(m_dim, 1024, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(m_dim, 96, dtype=x.dtype, device="cuda")

    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("the weight was dequantized")

    monkeypatch.setattr(torch_linear, "has_triton", lambda: False)
    monkeypatch.setattr(torch_linear, "dequantize_w4a16", refuse)
    torch_linear.w4a16_linear(x, qw, sc, zp, None, out, packing="marlin", zp_offset=1)
    ref = functional.linear(x.float(), dense.float()).to(x.dtype)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.gpu
def test_int4_gemm_refuses_what_it_cannot_copy_gpu() -> None:
    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA or native library unavailable")
    qw, sc, _, _ = _int4_weight(42, 256, 128, "marlin", None, torch.bfloat16)
    x = torch.randn(8, 256, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(8, 42, dtype=x.dtype, device="cuda")
    assert not kernels.int4_gemm(x, qw, sc, None, None, out, packing="marlin")  # 42 % 4 != 0
    assert not kernels.int4_gemm(
        x.float(), qw, sc.float(), None, None, out.float(), packing="marlin"
    )


@pytest.mark.gpu
@pytest.mark.parametrize("packing", ["packed_k", "marlin"])
def test_int4_gemv_replays_in_a_cuda_graph_gpu(packing: str) -> None:
    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA or native library unavailable")
    torch.manual_seed(5)
    x = torch.randn(2, 1024, dtype=torch.bfloat16, device="cuda")
    qw = _pack_u4_k(torch.randint(0, 16, (320, 1024), device="cuda", dtype=torch.uint8))
    sc = (torch.rand(320, 8, device="cuda") * 0.05 + 0.01).to(x.dtype)
    if packing == "marlin":
        qw, sc, _ = repack_w4a16_tensors(qw, sc, None, packing="packed_k")
    captured = torch.empty(2, 320, dtype=x.dtype, device="cuda")
    eager = torch.empty_like(captured)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert kernels.int4_gemv(x, qw, sc, None, None, captured, packing=packing)
    for _ in range(10):
        x.normal_()
        graph.replay()
        assert kernels.int4_gemv(x, qw, sc, None, None, eager, packing=packing)
        torch.testing.assert_close(captured, eager, atol=0.0, rtol=0.0)


@pytest.mark.gpu
@pytest.mark.parametrize("m_dim", [1, 2, 3, 4, 8, 20])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_nvfp4_gemm_and_cuda_graph_gpu(m_dim: int, dtype: Any, with_bias: bool) -> None:
    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA or native library unavailable")
    torch.manual_seed(41 + m_dim)
    n_dim, k_dim = 192, 256
    w_raw = torch.randn(n_dim, k_dim, device="cuda") * 0.4
    blocks, scales, gscale = quantize_nvfp4(w_raw, global_scale=0.65)
    x = torch.randn(m_dim, k_dim, dtype=dtype, device="cuda")
    bias = torch.randn(n_dim, dtype=dtype, device="cuda") * 0.1 if with_bias else None

    out = nvfp4_linear(x, blocks, scales, global_scale=gscale, bias=bias, native=True)
    ref = nvfp4_linear(x, blocks, scales, global_scale=gscale, bias=bias, native=False)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = nvfp4_linear(x, blocks, scales, global_scale=gscale, bias=bias, native=True)
    x.normal_()
    graph.replay()
    ref2 = nvfp4_linear(x, blocks, scales, global_scale=gscale, bias=bias, native=False)
    torch.testing.assert_close(captured, ref2, atol=2e-2, rtol=2e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mxfp4_routed_linear_single_launch_gpu(dtype: Any) -> None:
    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA or native library unavailable")
    torch.manual_seed(51)
    routes, n_dim, k_dim = 8, 131, 1120
    x = torch.randn(routes, 1, k_dim, dtype=dtype, device="cuda")
    blocks = torch.randint(
        0, 256, (routes, 1, n_dim, k_dim // 32, 16), device="cuda", dtype=torch.uint8
    )
    scales = torch.randint(
        119, 125, (routes, 1, n_dim, k_dim // 32), device="cuda", dtype=torch.uint8
    )
    actual = mxfp4_linear(x, blocks, scales, native=True)
    ref = mxfp4_linear(x, blocks, scales, native=False)
    torch.testing.assert_close(actual, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "kind", ["fp32", "bf16", "fp8_ch", "int4_sym", "int4_asym", "mxfp4", "nvfp4"]
)
def test_indexed_moe_all_formats_match_ref_and_skip_slot_zero_gpu(kind: str) -> None:
    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA or native library unavailable")
    torch.manual_seed(61)
    dtype = torch.float32 if kind == "fp32" else torch.bfloat16
    hidden, inner = 256, 128
    rows = torch.randn(2, hidden, dtype=dtype, device="cuda")
    tok_ids = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device="cuda")
    slots = torch.tensor([1, 0, 2, 0], dtype=torch.int32, device="cuda")
    act = torch.empty(4, inner, dtype=dtype, device="cuda")
    out = torch.empty(4, hidden, dtype=dtype, device="cuda")

    if kind in ("fp32", "bf16"):
        gu = torch.randn(4, 2 * inner, hidden, dtype=dtype, device="cuda") * 0.25
        dn = torch.randn(4, hidden, inner, dtype=dtype, device="cuda") * 0.25
        gu[0].fill_(99.0)
        dn[0].fill_(99.0)
        assert kernels.float_indexed_moe(rows, tok_ids, gu, dn, slots, act, out) is True
        gu_ref, dn_ref = gu.float(), dn.float()
    elif kind == "fp8_ch":
        gu = (torch.randn(4, 2 * inner, hidden, device="cuda") * 0.3).to(torch.float8_e4m3fn)
        dn = (torch.randn(4, hidden, inner, device="cuda") * 0.3).to(torch.float8_e4m3fn)
        gus = torch.rand(4, 2 * inner, dtype=torch.float32, device="cuda") * 0.2 + 0.05
        dns = torch.rand(4, hidden, dtype=torch.float32, device="cuda") * 0.2 + 0.05
        gu[0].fill_(1.0)
        dn[0].fill_(1.0)
        gus[0].fill_(99.0)
        dns[0].fill_(99.0)
        assert (
            kernels.fp8_channel_indexed_moe(rows, tok_ids, gu, dn, slots, gus, dns, act, out)
            is True
        )
        gu_ref = gu.float() * gus[:, :, None]
        dn_ref = dn.float() * dns[:, :, None]
    elif kind in ("int4_sym", "int4_asym"):
        sym = kind == "int4_sym"
        gu_u4 = torch.randint(0, 16, (4, 2 * inner, hidden), device="cuda", dtype=torch.uint8)
        dn_u4 = torch.randint(0, 16, (4, hidden, inner), device="cuda", dtype=torch.uint8)
        gu = _pack_u4_k(gu_u4)
        dn = _pack_u4_k(dn_u4)
        gus = (torch.rand(4, 2 * inner, hidden // 128, device="cuda") * 0.05 + 0.01).to(dtype)
        dns = (torch.rand(4, hidden, inner // 128, device="cuda") * 0.05 + 0.01).to(dtype)
        guz = (
            None
            if sym
            else torch.randint(
                0, 15, (4, 2 * inner, hidden // 128), device="cuda", dtype=torch.uint8
            )
        )
        dnz = (
            None
            if sym
            else torch.randint(0, 15, (4, hidden, inner // 128), device="cuda", dtype=torch.uint8)
        )
        gu[0].fill_(0x7FFFFFFF)
        dn[0].fill_(0x7FFFFFFF)
        gus[0].fill_(99.0)
        dns[0].fill_(99.0)
        assert (
            kernels.int4_indexed_moe(
                rows,
                tok_ids,
                gu,
                dn,
                slots,
                gus,
                dns,
                act,
                out,
                gate_up_zp=guz,
                down_zp=dnz,
                group_size=128,
                symmetric=sym,
                zp_offset=0 if sym else 1,
            )
            is True
        )
        gu_ref = torch.stack(
            [
                dequantize_w4a16(
                    gu[s],
                    gus[s],
                    None if guz is None else guz[s],
                    group_size=128,
                    packing="packed_k",
                    symmetric=sym,
                    zp_offset=0 if sym else 1,
                    dtype=torch.float32,
                )
                for s in range(4)
            ]
        )
        dn_ref = torch.stack(
            [
                dequantize_w4a16(
                    dn[s],
                    dns[s],
                    None if dnz is None else dnz[s],
                    group_size=128,
                    packing="packed_k",
                    symmetric=sym,
                    zp_offset=0 if sym else 1,
                    dtype=torch.float32,
                )
                for s in range(4)
            ]
        )
    elif kind == "mxfp4":
        gu = torch.randint(0, 256, (4, 2 * inner, hidden // 2), device="cuda", dtype=torch.uint8)
        dn = torch.randint(0, 256, (4, hidden, inner // 2), device="cuda", dtype=torch.uint8)
        gus = torch.randint(
            120, 125, (4, 2 * inner, hidden // 32), device="cuda", dtype=torch.uint8
        )
        dns = torch.randint(120, 125, (4, hidden, inner // 32), device="cuda", dtype=torch.uint8)
        gu[0].fill_(0x77)
        dn[0].fill_(0x77)
        gus[0].fill_(200)
        dns[0].fill_(200)
        assert kernels.mxfp4_indexed_moe(rows, tok_ids, gu, dn, slots, gus, dns, act, out) is True
        gu_ref = dequantize_mxfp4(
            gu.reshape(4, 2 * inner, hidden // 32, 16), gus, dtype=torch.float32
        )
        dn_ref = dequantize_mxfp4(dn.reshape(4, hidden, inner // 32, 16), dns, dtype=torch.float32)
    else:  # nvfp4
        gu_raw = torch.randn(4, 2 * inner, hidden, device="cuda") * 0.4
        dn_raw = torch.randn(4, hidden, inner, device="cuda") * 0.4
        gu, gus, _ = quantize_nvfp4(gu_raw, global_scale=0.8)
        dn, dns, _ = quantize_nvfp4(dn_raw, global_scale=1.1)
        gu[0].fill_(0x77)
        dn[0].fill_(0x77)
        gus[0].fill_(0x7E)
        dns[0].fill_(0x7E)
        assert (
            kernels.nvfp4_indexed_moe(
                rows,
                tok_ids,
                gu,
                dn,
                slots,
                gus,
                dns,
                act,
                out,
                gate_up_global_scale=0.8,
                down_global_scale=1.1,
            )
            is True
        )
        gu_ref = dequantize_nvfp4(gu, gus, global_scale=0.8, dtype=torch.float32)
        dn_ref = dequantize_nvfp4(dn, dns, global_scale=1.1, dtype=torch.float32)

    # Slot == 0 routes must be exact zero even though slot 0 holds huge non-zero junk!
    assert out[1].abs().max().item() == 0.0
    assert out[3].abs().max().item() == 0.0

    tol = 1e-4 if dtype == torch.float32 else 3e-2
    for route, tok, slot in ((0, 0, 1), (2, 1, 2)):
        h = functional.linear(rows[tok : tok + 1].float(), gu_ref[slot])
        a = (functional.silu(h[:, :inner]) * h[:, inner:]).to(dtype).float()
        ref = functional.linear(a, dn_ref[slot]).to(dtype).squeeze(0)
        torch.testing.assert_close(out[route], ref, atol=tol, rtol=tol)
