"""NVFP4 and MXFP8 decoding against values worked out by hand, and what is refused."""

from __future__ import annotations

import copy
from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.core.errors import ModelLoadError  # noqa: E402
from ayaka.weights.modelopt import (  # noqa: E402
    MXFP8,
    NVFP4,
    check_mxfp8_scales,
    check_nvfp4_scales,
    dequantize_modelopt_nvfp4,
    dequantize_mxfp8,
    precision_from_config,
    precision_from_names,
)
from ayaka.weights.quant import read_quant_format  # noqa: E402
from inkling_official import OFFICIAL_CONFIG, official_expert_names  # noqa: E402
from inkling_support import precision_document, tiny_config  # noqa: E402

pytestmark = pytest.mark.unit

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _fp8(values: list[float] | list[list[float]]) -> Any:
    return torch.tensor(values, dtype=torch.float32).to(torch.float8_e4m3fn)


class TestNVFP4:
    def test_every_code_low_nibble_first(self) -> None:
        # Bytes 0x10, 0x32, ... hold the codes 0..15 in order: the even element is the low nibble.
        packed = torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=torch.uint8)

        out = dequantize_modelopt_nvfp4(
            packed, _fp8([[1.0]]), torch.tensor(1.0), dtype=torch.float32
        )

        assert out.tolist() == [[*E2M1, *(-value for value in E2M1)]]

    def test_a_scale_covers_sixteen_elements_and_the_outer_scale_one_expert(self) -> None:
        packed = torch.full((2, 1, 16), 0x22, dtype=torch.uint8)  # every element is 1.0
        scales = torch.tensor([[[2.0, 0.25]], [[8.0, 1.0]]]).to(torch.float8_e4m3fn)
        outer = torch.tensor([448.0, 224.0]) / torch.tensor([448.0])

        out = dequantize_modelopt_nvfp4(packed, scales, outer, dtype=torch.float32)

        assert out.shape == (2, 1, 32)
        assert out[0, 0].tolist() == [2.0] * 16 + [0.25] * 16
        assert out[1, 0].tolist() == [4.0] * 16 + [0.5] * 16

    def test_is_rounded_once_to_the_compute_dtype(self) -> None:
        packed = torch.full((1, 8), 0x55, dtype=torch.uint8)  # 3.0
        outer = torch.tensor(1.0 / 3.0)

        out = dequantize_modelopt_nvfp4(packed, _fp8([[1.125]]), outer, dtype=torch.bfloat16)

        want = (torch.tensor(3.0 * 1.125) * outer).to(torch.bfloat16)
        assert out.dtype == torch.bfloat16
        assert bool((out == want).all())

    @pytest.mark.parametrize(
        ("packed", "scales", "outer", "message"),
        [
            ((4, 8), (4, 2), (), "do not match scales"),
            ((4, 8), (4, 1), (4,), "one outer scale per matrix"),
        ],
    )
    def test_wrong_shapes_are_refused(
        self, packed: tuple[int, ...], scales: tuple[int, ...], outer: tuple[int, ...], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            dequantize_modelopt_nvfp4(
                torch.zeros(packed, dtype=torch.uint8),
                torch.zeros(scales, dtype=torch.float8_e4m3fn),
                torch.ones(outer),
            )

    def test_wrong_dtypes_are_refused(self) -> None:
        with pytest.raises(ValueError, match="uint8 codes and float8_e4m3fn scales"):
            # UE8M0 scales, as MXFP4 has them.
            dequantize_modelopt_nvfp4(
                torch.zeros((1, 8), dtype=torch.uint8),
                torch.zeros((1, 1), dtype=torch.uint8),
                torch.tensor(1.0),
            )


class TestMXFP8:
    def test_every_exponent_is_an_exact_power_of_two(self) -> None:
        exponents = torch.arange(255, dtype=torch.uint8)[:, None]
        values = torch.ones((255, 32), dtype=torch.float8_e4m3fn)

        out = dequantize_mxfp8(values, exponents, dtype=torch.float32)

        assert out[:, 0].double().tolist() == [2.0 ** (e - 127) for e in range(255)]

    def test_a_scale_covers_thirty_two_elements(self) -> None:
        values = _fp8([[1.5] * 32 + [-448.0] * 32])
        exponents = torch.tensor([[128, 126]], dtype=torch.uint8)

        out = dequantize_mxfp8(values, exponents)

        assert out.dtype == torch.bfloat16
        assert out.tolist() == [[3.0] * 32 + [-224.0] * 32]

    def test_wrong_inputs_are_refused(self) -> None:
        values = torch.zeros((1, 64), dtype=torch.float8_e4m3fn)
        with pytest.raises(ValueError, match="do not match scales"):
            dequantize_mxfp8(values, torch.zeros((1, 4), dtype=torch.uint8))
        with pytest.raises(ValueError, match="float8_e4m3fn values and uint8 scales"):
            dequantize_mxfp8(values, torch.zeros((1, 2), dtype=torch.float32))


class TestCorruptScales:
    def test_nvfp4(self) -> None:
        good, amax, denominator = _fp8([1.0, 0.0]), torch.tensor([1.0]), torch.tensor([448.0])
        check_nvfp4_scales("w", good, amax, denominator)
        for scales, peak, below in (
            (_fp8([1.0, -1.0]), amax, denominator),
            (_fp8([1.0, float("nan")]), amax, denominator),
            (good, torch.tensor([float("inf")]), denominator),
            (good, torch.tensor([-1.0]), denominator),
            (good, amax, torch.tensor([0.0])),
        ):
            with pytest.raises(ModelLoadError, match="w: corrupt quantization"):
                check_nvfp4_scales("w", scales, peak, below)

    def test_mxfp8(self) -> None:
        check_mxfp8_scales("w", torch.tensor([0, 254], dtype=torch.uint8))
        with pytest.raises(ModelLoadError, match="UE8M0 255"):
            check_mxfp8_scales("w", torch.tensor([0, 255], dtype=torch.uint8))


class TestPrecision:
    def test_the_header_and_the_document_agree_on_the_tiny_checkpoint(self) -> None:
        document = precision_from_config(precision_document(tiny_config()))

        assert document["model.llm.layers.0.mlp.experts.w13_weight"] == NVFP4
        assert document["model.llm.layers.7.mlp.experts.w2_weight"] == MXFP8
        assert len(document) == 16

    def test_names_of_the_published_checkpoint(self) -> None:
        found = precision_from_names(official_expert_names())

        assert len(found) == 48
        nvfp4 = {name for name, fmt in found.items() if fmt == NVFP4}
        assert nvfp4 == {
            f"model.llm.layers.{layer}.mlp.experts.{part}_weight"
            for layer in range(20)
            for part in ("w13", "w2")
        }

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"compute_dtype": "mxfp4"}, "compute_dtype 'mxfp4' is not supported"),
            ({"weight_scale_format": "other"}, "weight_scale_format='other'"),
            ({"output_dtype": "float8_e4m3fn"}, "output_dtype='float8_e4m3fn'"),
            ({"weight_block_shape": [1, 32]}, r"blocks of \[1, 32\]"),
            ({"tensors": ["model.llm.embed.weight"]}, "only expert weights may be"),
        ],
    )
    def test_a_layout_it_does_not_read_is_refused(
        self, change: dict[str, Any], message: str
    ) -> None:
        document = copy.deepcopy(precision_document(tiny_config()))
        document["model"]["parameter_groups"][1].update(change)
        with pytest.raises(ModelLoadError, match=message):
            precision_from_config(document)

    def test_config_json_names_the_recipe(self) -> None:
        assert read_quant_format(OFFICIAL_CONFIG) == NVFP4
        with pytest.raises(ModelLoadError, match="quant_algo 'FP8'"):
            read_quant_format(
                OFFICIAL_CONFIG
                | {"quantization_config": {"quant_method": "modelopt", "quant_algo": "FP8"}}
            )
        with pytest.raises(ModelLoadError, match="only read for Inkling 2 Loop"):
            read_quant_format(OFFICIAL_CONFIG | {"architectures": ["LlamaForCausalLM"]})
