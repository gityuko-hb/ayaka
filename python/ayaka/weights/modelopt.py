"""NVFP4 and MXFP8 weights as the Inkling 2 checkpoints store them.

``config.json`` says only ``{"quant_method": "modelopt", "quant_algo": "NVFP4"}``. Which tensor has
which precision is in ``hf_quant_config.json`` next to it: the experts of most layers are NVFP4,
those of the last ones MXFP8, everything else stays BF16 or FP32. For an expert tensor ``X`` of
``E`` experts with ``R`` rows of ``C`` inputs each, the checkpoint stores

========  ============================  ==========================================================
Format    Tensor                        Contents
========  ============================  ==========================================================
NVFP4     ``X`` u8 ``[E, R, C/2]``      two E2M1 codes a byte, the even element in the low nibble
          ``X_scale`` ``[E, R, C/16]``  E4M3 scale of each 16 elements
          ``X_amax`` fp32 ``[E]``       largest magnitude of the expert
          ``X_outer_scale_denominator`` fp32 ``[1]``, shared by the experts
MXFP8     ``X`` E4M3 ``[E, R, C]``      the values
          ``X_scale`` u8 ``[E, R, C/32]``  UE8M0 scale of each 32 elements: ``2 ** (e - 127)``
========  ============================  ==========================================================

::

    nvfp4:  w = e2m1(code) * scale * (amax / outer_scale_denominator)
    mxfp8:  w = e4m3(value) * 2 ** (e - 127)

NVFP4 is not MXFP4 (:mod:`ayaka.weights.mxfp4`): its blocks are half as long, its scales are E4M3
instead of powers of two, and it has a scale per expert on top. MXFP8 is not the FP8 of
:mod:`ayaka.weights.quant`, whose scale is one float per tensor, row or 2-D block.

The checkpoint also asks for the experts' *inputs* to be quantized the same way on hardware with
native kernels. The fallback here, like the reference in ``transformers``, keeps them in the
compute dtype.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, cast

import torch
from torch.nn import functional

from ayaka.core.errors import ModelLoadError
from ayaka.utils.dtypes import DType
from ayaka.weights.mxfp4 import FP4_E2M1_LUT
from ayaka.weights.quant import QuantFormat

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = [
    "MXFP8",
    "NVFP4",
    "check_mxfp8_scales",
    "check_nvfp4_scales",
    "dequantize_modelopt_nvfp4",
    "dequantize_mxfp8",
    "precision_from_config",
    "precision_from_names",
]

#: E2M1 values with an E4M3 scale per 16 elements and one more scale per expert.
NVFP4: Final = QuantFormat(
    producer="modelopt",
    weight_dtype=DType.FP4_E2M1,
    scale_layout="block",
    block=(1, 16),
    scale_name="weight_scale",
)
#: E4M3 values with a power-of-two scale per 32 elements.
MXFP8: Final = QuantFormat(
    producer="modelopt",
    weight_dtype=DType.FP8_E4M3,
    scale_layout="block",
    block=(1, 32),
    scale_name="weight_scale",
)

_UE8M0_BIAS: Final = 127
_UE8M0_NAN: Final = 255
_BYTE_TABLES: dict[torch.device, torch.Tensor] = {}

#: What a precision group must say for its tensors to have the layout above.
_EXPECTED: Final[Mapping[str, Mapping[str, object]]] = {
    "nvfp4": {
        "output_dtype": "uint8",
        "weight_transform": "nvfp4_nearest",
        "weight_scale_format": "amax_denominator",
    },
    "mxfp8": {"output_dtype": "float8_e4m3fn", "weight_transform": "mxfp8_nearest"},
}
_BLOCK_SHAPES: Final[Mapping[str, tuple[tuple[int, int], ...]]] = {
    "nvfp4": ((1, 16),),
    # [32, 32] shares one scale value between 32 rows; it is still stored once per row.
    "mxfp8": ((1, 32), (32, 32)),
}
_FORMATS: Final[Mapping[str, QuantFormat]] = {"nvfp4": NVFP4, "mxfp8": MXFP8}
_EXPERT_WEIGHT: Final = re.compile(r".*\.mlp\.experts\.(?:w13|w2)_weight")


def _byte_table(device: torch.device) -> torch.Tensor:
    """``[256, 2]`` float32: the two E2M1 values of every byte, low nibble first."""
    table = _BYTE_TABLES.get(device)
    if table is None:
        with torch.inference_mode(False):
            values = torch.tensor(FP4_E2M1_LUT, dtype=torch.float32, device=device)
            code = torch.arange(256, device=device)
            table = torch.stack((values[code & 0xF], values[code >> 4]), dim=-1)
        _BYTE_TABLES[device] = table
    return table


def dequantize_modelopt_nvfp4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    outer: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack NVFP4 ``packed`` ``[..., R, C/2]`` to ``[..., R, C]`` in ``dtype``.

    Args:
        packed: uint8, two codes a byte.
        scales: E4M3 ``[..., R, C/16]``.
        outer: float32 ``[...]``: ``amax / outer_scale_denominator`` of each matrix.
        dtype: Dtype of the result, rounded once from float32.
    """
    if packed.dtype != torch.uint8 or scales.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"nvfp4 needs uint8 codes and float8_e4m3fn scales, got {packed.dtype} and "
            f"{scales.dtype}"
        )
    if packed.shape != (*scales.shape[:-1], 8 * scales.shape[-1]):
        raise ValueError(
            f"nvfp4 codes {list(packed.shape)} do not match scales {list(scales.shape)}: "
            "a scale covers 16 elements, 8 bytes"
        )
    if outer.shape != packed.shape[:-2]:
        raise ValueError(
            f"nvfp4 needs one outer scale per matrix {list(packed.shape[:-2])}, "
            f"got {list(outer.shape)}"
        )
    values = functional.embedding(packed.int(), _byte_table(packed.device))
    values = values.reshape(*scales.shape, 16) * scales.float()[..., None]
    values = values * outer.float()[..., None, None, None]
    return values.flatten(-2).to(dtype)


def dequantize_mxfp8(
    values: torch.Tensor, exponents: torch.Tensor, *, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Scale MXFP8 ``values`` ``[..., R, C]`` by their ``exponents`` ``[..., R, C/32]``."""
    if values.dtype != torch.float8_e4m3fn or exponents.dtype != torch.uint8:
        raise ValueError(
            f"mxfp8 needs float8_e4m3fn values and uint8 scales, got {values.dtype} and "
            f"{exponents.dtype}"
        )
    if values.shape != (*exponents.shape[:-1], 32 * exponents.shape[-1]):
        raise ValueError(
            f"mxfp8 values {list(values.shape)} do not match scales {list(exponents.shape)}: "
            "a scale covers 32 elements"
        )
    blocks = values.float().reshape(*exponents.shape, 32)
    power = (exponents.int() - _UE8M0_BIAS)[..., None]
    return torch.ldexp(blocks, power).flatten(-2).to(dtype)


def check_nvfp4_scales(
    name: str, scales: torch.Tensor, amax: torch.Tensor, denominator: torch.Tensor
) -> None:
    """Refuse NVFP4 scales no quantizer writes: a sign, a NaN, or an outer scale that is not a
    finite ratio.

    Raises:
        ModelLoadError: Naming the tensor and the problem.
    """
    if bool((scales.view(torch.uint8) > 0x7E).any()):  # 0x7F is NaN, 0x80 and up are negative
        raise _corrupt(name, "a block scale is negative or NaN")
    if not bool((torch.isfinite(denominator) & (denominator > 0)).all()):
        raise _corrupt(name, "the outer scale denominator is not finite and positive")
    if not bool((torch.isfinite(amax) & (amax >= 0)).all()):
        raise _corrupt(name, "an expert's amax is negative or not finite")


def check_mxfp8_scales(name: str, exponents: torch.Tensor) -> None:
    """Refuse the UE8M0 code that means NaN.

    Raises:
        ModelLoadError: Naming the tensor.
    """
    if bool((exponents == _UE8M0_NAN).any()):
        raise _corrupt(name, "a block scale is NaN (UE8M0 255)")


def precision_from_config(document: Mapping[str, object]) -> dict[str, QuantFormat]:
    """The quantized tensors an Inkling 2 ``hf_quant_config.json`` lists, with their formats.

    Raises:
        ModelLoadError: If the document is not of that kind, or a group asks for a layout this
            module does not read.
    """
    if document.get("quant_method") != "inkling2":
        raise _refused(f"quant_method is {document.get('quant_method')!r}, not 'inkling2'")
    found: dict[str, QuantFormat] = {}
    model = _object(document.get("model"), "model")
    for index, entry in enumerate(_list(model.get("parameter_groups"), "model.parameter_groups")):
        where = f"model.parameter_groups[{index}]"
        group = _object(entry, where)
        compute = group.get("compute_dtype")
        names = [str(name) for name in _list(group.get("tensors"), f"{where}.tensors")]
        if compute in ("bfloat16", "float32"):
            continue
        if not isinstance(compute, str) or compute not in _FORMATS:
            raise _refused(f"{where}: compute_dtype {compute!r} is not supported")
        for key, wanted in _EXPECTED[compute].items():
            if group.get(key) != wanted:
                raise _refused(f"{where}: {compute} with {key}={group.get(key)!r}, not {wanted!r}")
        shape = tuple(_list(group.get("weight_block_shape"), f"{where}.weight_block_shape"))
        if shape not in _BLOCK_SHAPES[compute]:
            raise _refused(f"{where}: {compute} with blocks of {list(shape)}")
        for name in names:
            if _EXPERT_WEIGHT.fullmatch(name) is None:
                raise _refused(f"{where}: {name} is {compute}, but only expert weights may be")
            if name in found:
                raise _refused(f"{name} is listed twice")
            found[name] = _FORMATS[compute]
    return found


def precision_from_names(names: Iterable[str]) -> dict[str, QuantFormat]:
    """The formats a checkpoint's tensor names imply: ``X_amax`` is only stored next to an NVFP4
    ``X``, and ``X_scale`` without it next to an MXFP8 one."""
    listed = set(names)
    return {
        name: NVFP4 if f"{name}_amax" in listed else MXFP8
        for name in sorted(listed)
        if _EXPERT_WEIGHT.fullmatch(name) and f"{name}_scale" in listed
    }


def _object(value: object, where: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise _refused(f"{where} must be an object")
    return cast("Mapping[str, object]", value)


def _list(value: object, where: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, str):
        raise _refused(f"{where} must be a list")
    return cast("Sequence[object]", value)


def _refused(reason: str) -> ModelLoadError:
    return ModelLoadError(
        f"hf_quant_config.json: {reason}", context={"field": "hf_quant_config.json"}
    )


def _corrupt(name: str, reason: str) -> ModelLoadError:
    return ModelLoadError(f"{name}: corrupt quantization: {reason}", context={"parameter": name})
