"""Linear ops: the contract a backend implements for ``ayaka.layers.linear``.

Three products:

* :meth:`LinearOps.linear` on weights in the compute dtype;
* :meth:`LinearOps.scaled_linear` on 8-bit floating weights with per-tensor, per-row or
  block dequantization scales (``ayaka.layers.quantization.fp8``), supporting static and
  dynamic activation scaling;
* :meth:`LinearOps.w4a16_linear` on 4-bit group-quantized integer weights (AWQ, GPTQ,
  compressed-tensors packed-K or Marlin layout) with 16-bit activations.

:func:`select_fp8_route` and :func:`select_w4a16_route` decide which kernel family runs on
a given ``compute_capability`` and dtype without importing ``torch`` or ``triton``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal, Protocol

from ayaka.utils.dtypes import DType

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "FP8_GEMM_MIN_SM",
    "W4A16_MIN_SM",
    "Fp8KernelRoute",
    "LinearOps",
    "Lut3KernelRoute",
    "W4A16KernelRoute",
    "W4Packing",
    "select_fp8_route",
    "select_lut3_route",
    "select_w4a16_route",
]

#: Minimum CUDA compute capability for native FP8 Tensor Core GEMM (Ada Lovelace, sm_89).
FP8_GEMM_MIN_SM: Final[tuple[int, int]] = (8, 9)
#: Minimum CUDA compute capability for fast W4A16 / W8A16 Ampere+ GPU kernels (sm_80).
W4A16_MIN_SM: Final[tuple[int, int]] = (8, 0)

type W4Packing = Literal["awq", "gptq", "packed_k", "marlin"]
"""How 8 4-bit weights are packed into each int32 word of a W4A16 weight tensor."""

type Fp8KernelRoute = Literal["scaled_mm", "triton_block_fp8", "triton_w8a16", "slice_dequant"]
"""Selected kernel path for an 8-bit floating linear op."""

type W4A16KernelRoute = Literal["triton_w4a16", "torch_dequant"]
"""Selected kernel path for a 4-bit weight / 16-bit activation linear op."""

type Lut3KernelRoute = Literal["cuda_lut3", "torch_dequant"]
"""Selected kernel path for a 3-bit LUT-3 weight / 16-bit activation linear op."""

_HALF_DTYPES: Final = frozenset({DType.FP16, DType.BF16})


def select_fp8_route(
    compute_capability: tuple[int, int] | None,
    *,
    device: str,
    dtype: DType,
    block: tuple[int, int] | None,
    has_triton: bool = False,
) -> Fp8KernelRoute:
    """Choose the FP8 linear kernel route for ``device``, ``compute_capability`` and ``block``.

    * On ``sm_89``+ (Ada, Hopper, Blackwell) with ``fp16`` or ``bf16`` activations:
      - per-tensor / per-row (``block is None``) uses native FP8 Tensor Core ``scaled_mm``;
      - block-scaled (``block is not None``) uses ``triton_block_fp8`` when Triton is available.
    * On ``sm_80`` / ``sm_86`` (Ampere, no FP8 Tensor Cores) with Triton: uses weight-only
      ``triton_w8a16`` so FP8 checkpoints avoid slow slice dequantization without crashing.
    * On CPU, ``fp32``, older GPUs (``sm < 80``), or without Triton where needed: falls back
      to ``slice_dequant``.
    """
    if device != "cuda" or dtype not in _HALF_DTYPES or compute_capability is None:
        return "slice_dequant"
    if block is None:
        if compute_capability >= FP8_GEMM_MIN_SM:
            return "scaled_mm"
        if compute_capability >= W4A16_MIN_SM and has_triton:
            return "triton_w8a16"
        return "slice_dequant"
    if compute_capability >= FP8_GEMM_MIN_SM and has_triton:
        return "triton_block_fp8"
    if compute_capability >= W4A16_MIN_SM and has_triton:
        return "triton_w8a16"
    return "slice_dequant"


def select_w4a16_route(
    compute_capability: tuple[int, int] | None,
    *,
    device: str,
    dtype: DType,
    has_triton: bool = False,
) -> W4A16KernelRoute:
    """Choose the W4A16 linear kernel route for ``device`` and ``compute_capability``.

    Uses ``triton_w4a16`` on CUDA ``sm_80``+ (A100, RTX 3050 ``sm_86``, L4 ``sm_89``+) with
    ``fp16`` or ``bf16`` activations when Triton is available, and ``torch_dequant`` elsewhere.
    """
    if (
        device == "cuda"
        and dtype in _HALF_DTYPES
        and compute_capability is not None
        and compute_capability >= W4A16_MIN_SM
        and has_triton
    ):
        return "triton_w4a16"
    return "torch_dequant"


def select_lut3_route(
    compute_capability: tuple[int, int] | None,
    *,
    device: str,
    dtype: DType,
    has_cuda_kernels: bool = False,
) -> Lut3KernelRoute:
    """Choose the 3-bit LUT-3 linear kernel route without importing torch or CUDA."""
    if (
        device == "cuda"
        and dtype in _HALF_DTYPES
        and compute_capability is not None
        and compute_capability >= W4A16_MIN_SM
        and has_cuda_kernels
    ):
        return "cuda_lut3"
    return "torch_dequant"


class LinearOps(Protocol):
    """Affine projection of the last dimension."""

    def linear(self, x: Tensor, weight: Tensor, bias: Tensor | None, out: Tensor) -> None:
        """Write ``x @ weight.T + bias`` into ``out``.

        ``x`` is ``[..., in_features]``, ``weight`` is
        ``[out_features, in_features]``, ``bias`` is ``[out_features]`` or
        ``None`` and ``out`` is ``[..., out_features]``. All of them share one
        compute dtype. ``out`` must not overlap an input.
        """
        ...

    def scaled_linear(
        self,
        x: Tensor,
        weight: Tensor,
        scale: Tensor,
        bias: Tensor | None,
        out: Tensor,
        *,
        block: tuple[int, int] | None,
        input_scale: Tensor | None = None,
    ) -> None:
        """Write ``x @ (scale * weight).T + bias`` into ``out``: a product on 8-bit weights.

        ``weight`` is ``[out_features, in_features]`` in an 8-bit float dtype
        (``float8_e4m3fn`` or ``float8_e5m2``) and ``scale`` is float32:

        * ``block is None``: ``[out_features, 1]`` (per-row, or per-tensor broadcast to rows);
        * ``block == (b0, b1)``: ``[ceil(out_features / b0), ceil(in_features / b1)]``, one
          scale per ``b0 x b1`` block of ``weight``, the last block of each side possibly short.

        ``input_scale``, when given, is a static float32 scalar/1-element activation scale
        (``compressed-tensors`` static FP8); ``None`` selects dynamic per-token scaling on fast
        FP8 hardware or leaves activations in compute dtype on fallback paths.
        """
        ...

    def w4a16_linear(
        self,
        x: Tensor,
        qweight: Tensor,
        scales: Tensor,
        qzeros: Tensor | None,
        bias: Tensor | None,
        out: Tensor,
        *,
        group_size: int = 128,
        packing: W4Packing = "awq",
        symmetric: bool = False,
        zp_offset: int = 0,
    ) -> None:
        """Write ``x @ dequant(qweight, scales, qzeros).T + bias`` into ``out``.

        ``x`` is ``[..., in_features]`` and ``out`` is ``[..., out_features]``, both in the
        compute dtype. ``qweight`` packs 8 unsigned 4-bit integers into each ``int32`` word
        according to ``packing``:

        * ``"awq"``: ``qweight`` ``[in_features, out_features // 8]`` (AWQ nibble order
          ``[0, 2, 4, 6, 1, 3, 5, 7]`` along ``N``), ``scales`` ``[in_features // group_size,
          out_features]``, ``qzeros`` ``[in_features // group_size, out_features // 8]`` or
          ``None``;
        * ``"gptq"``: ``qweight`` ``[in_features // 8, out_features]`` (sequential nibbles along
          ``K``), ``scales`` ``[in_features // group_size, out_features]``, ``qzeros``
          ``[in_features // group_size, out_features // 8]`` (with ``zp_offset``) or ``None``;
        * ``"packed_k"``: ``qweight`` ``[out_features, in_features // 8]`` (sequential nibbles
          along ``K``), ``scales`` ``[out_features, in_features // group_size]``, ``qzeros``
          ``[out_features, (in_features // group_size) // 8]`` or ``None``;
        * ``"marlin"``: repacked ``[in_features // 8, out_features]`` contiguous-along-N
          int32 layout with pre-unpacked or packed zero points for fast GPU decode.
        """
        ...

    def lut3_linear(
        self,
        x: Tensor,
        qweight: Tensor,
        scales: Tensor,
        lut: Tensor,
        bias: Tensor | None,
        out: Tensor,
        *,
        group_size: int = 128,
    ) -> None:
        """Write ``x @ dequant_lut3(qweight, scales, lut).T + bias`` into ``out``.

        ``qweight`` is ``[out_features, (in_features // 32) * 3]`` int32 packing 32
        3-bit indices per 3 uint32 words; ``scales`` is ``[out_features, K // group_size]``
        in the compute dtype; ``lut`` is an 8-element float32 codebook.
        """
        ...
