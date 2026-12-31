"""Reference linear ops; implements :class:`ayaka.ops.linear.LinearOps`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import torch
from torch.nn import functional

from ayaka.core.errors import BackendError
from ayaka.ops.backends.torch._checks import require_compute_dtype, require_like
from ayaka.ops.backends.torch.fp8_gemm import (
    can_use_scaled_mm,
    device_compute_capability,
    has_triton,
    scaled_mm_linear,
)

if TYPE_CHECKING:
    from ayaka.ops.linear import W4Packing

__all__ = [
    "SLICE_BYTES",
    "dequantize_lut3",
    "dequantize_rows",
    "dequantize_w4a16",
    "linear",
    "lut3_linear",
    "scaled_linear",
    "slice_rows",
    "w4a16_linear",
]

#: Bit shifts to unpack AWQ-interleaved 4-bit nibbles in output order [0..7].
_AWQ_SHIFTS: Final[tuple[int, ...]] = (0, 16, 4, 20, 8, 24, 12, 28)
#: Bit shifts to unpack sequential 4-bit nibbles in order [0..7].
_SEQ_SHIFTS: Final[tuple[int, ...]] = (0, 4, 8, 12, 16, 20, 24, 28)
_VALID_W4_PACKINGS: Final = frozenset({"awq", "gptq", "packed_k", "marlin"})


def linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor
) -> None:
    op = "linear.linear"
    require_compute_dtype(op, "x", x)
    if weight.ndim != 2:
        raise BackendError(
            f"{op}: weight must be [out_features, in_features], got {list(weight.shape)}",
            context={"op": op, "argument": "weight"},
        )
    out_features = weight.shape[0]
    require_like(op, "weight", weight, (out_features, x.shape[-1]), x.dtype)
    if bias is not None:
        require_like(op, "bias", bias, (out_features,), x.dtype)
    require_like(op, "out", out, (*x.shape[:-1], out_features), x.dtype)
    # Computed in the dtype of the inputs: widening would copy the whole weight.
    if x.is_cuda and x.ndim == 2 and bias is None and out.is_contiguous():
        torch.mm(x, weight.t(), out=out)  # the same product without a copy node in a CUDA graph
        return
    out.copy_(functional.linear(x, weight, bias))


#: Bytes of float32 weight one slice of :func:`scaled_linear` dequantizes at a time. Every slice of
#: every layer is written into the same two buffers (:func:`_workspace`), so this bounds the extra
#: memory of all 8-bit linear layers together.
SLICE_BYTES: Final = 64 * 2**20
_FP8_DTYPES: Final = (torch.float8_e4m3fn, torch.float8_e5m2)
#: One float32 buffer and one compute-dtype buffer per device, compute dtype and size.
_workspaces: dict[tuple[torch.device, torch.dtype, int], tuple[torch.Tensor, torch.Tensor]] = {}
#: Cached int32 shift tensors per (device, shifts) so unpack never reallocates inside a call.
_shift_cache: dict[tuple[torch.device, tuple[int, ...]], torch.Tensor] = {}


def _shifts(device: torch.device, values: tuple[int, ...]) -> torch.Tensor:
    key = (device, values)
    found = _shift_cache.get(key)
    if found is None:
        found = torch.tensor(values, dtype=torch.int32, device=device)
        _shift_cache[key] = found
    return found


def _workspace(
    device: torch.device, dtype: torch.dtype, elements: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The two buffers every slice is dequantized into: float32, then the compute dtype.

    They are allocated on the first call and kept, so the allocator does not see a new tensor of
    a new size for every slice of every layer (which fragments its cache next to a KV cache sized
    to fill the device), and a CUDA graph captured later finds them at the same address. The
    start-up run makes the first call, so the start-up profile counts them.
    """
    key = (device, dtype, elements)
    found = _workspaces.get(key)
    if found is None:
        # A draft can allocate these under inference_mode before a later
        # engine's prefill warmup writes them under no_grad at the same address.
        with torch.inference_mode(False):
            found = (
                torch.empty(elements, dtype=torch.float32, device=device),
                torch.empty(elements, dtype=dtype, device=device),
            )
        _workspaces[key] = found
    return found


def _validate_scaled_args(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    block: tuple[int, int] | None,
    input_scale: torch.Tensor | None,
) -> tuple[int, int]:
    op = "linear.scaled_linear"
    require_compute_dtype(op, "x", x)
    if weight.ndim != 2 or weight.dtype not in _FP8_DTYPES:
        raise BackendError(
            f"{op}: weight must be a 2-d 8-bit float tensor, got {list(weight.shape)} "
            f"{weight.dtype}",
            context={"op": op, "argument": "weight"},
        )
    out_features, in_features = weight.shape
    if in_features != x.shape[-1]:
        raise BackendError(
            f"{op}: x has {x.shape[-1]} features but weight takes {in_features}",
            context={"op": op, "argument": "x"},
        )
    require_like(op, "weight", weight, (out_features, in_features), weight.dtype)
    if block is None:
        require_like(op, "scale", scale, (out_features, 1), torch.float32)
    else:
        rows, columns = block
        require_like(
            op,
            "scale",
            scale,
            (-(-out_features // rows), -(-in_features // columns)),
            torch.float32,
        )
    if input_scale is not None and (
        input_scale.dtype != torch.float32
        or input_scale.device != x.device
        or input_scale.numel() != 1
    ):
        raise BackendError(
            f"{op}: input_scale must be a 1-element float32 tensor on {x.device}, got "
            f"{list(input_scale.shape)} {input_scale.dtype} on {input_scale.device}",
            context={"op": op, "argument": "input_scale"},
        )
    if bias is not None:
        require_like(op, "bias", bias, (out_features,), x.dtype)
    require_like(op, "out", out, (*x.shape[:-1], out_features), x.dtype)
    if not out.is_contiguous():
        raise BackendError(f"{op}: out must be contiguous", context={"op": op, "argument": "out"})
    return out_features, in_features


def scaled_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    *,
    block: tuple[int, int] | None,
    input_scale: torch.Tensor | None = None,
) -> None:
    """Run an 8-bit floating linear projection: fast FP8 on ``sm_89``+, slice fallback elsewhere."""
    out_features, in_features = _validate_scaled_args(
        x, weight, scale, bias, out, block, input_scale
    )
    flat_x = x.reshape(-1, in_features)
    flat_out = out.view(-1, out_features)
    if can_use_scaled_mm(flat_x, weight, scale, block=block):
        scaled_mm_linear(flat_x, weight, scale, bias, flat_out, input_scale=input_scale)
        return
    if block == (128, 128) and _native_block_fp8(flat_x, weight, scale, bias, flat_out):
        return
    if flat_x.is_cuda and has_triton():
        from ayaka.ops.backends.triton.fp8_block import (
            can_use_triton_block_fp8,
            can_use_triton_w8a16,
            triton_block_fp8_linear,
            triton_w8a16_rowwise_linear,
        )

        if block is not None and can_use_triton_block_fp8(flat_x, weight, scale, block=block):
            triton_block_fp8_linear(flat_x, weight, scale, bias, flat_out, block=block)
            return
        if block is None and can_use_triton_w8a16(flat_x, weight, scale, block=None):
            triton_w8a16_rowwise_linear(flat_x, weight, scale, bias, flat_out)
            return
    step = slice_rows(out_features, in_features, block)
    exact, rounded = _workspace(x.device, x.dtype, max(step * in_features, SLICE_BYTES // 4))
    for start in range(0, out_features, step):
        stop = min(start + step, out_features)
        rows = dequantize_rows(weight, scale, start, stop, block, out=exact)
        dense = rounded[: rows.numel()].view_as(rows)
        dense.copy_(rows)
        part_bias = None if bias is None else bias[start:stop]
        flat_out[:, start:stop] = functional.linear(flat_x, dense, part_bias)


#: Rows up to which a block-FP8 product keeps 16-bit activations. More rows are bound by the Tensor
#: Cores and not by memory, and those multiply FP8 by FP8 twice as fast (``sm_89``+).
_EXACT_FP8_ROWS: Final = 32


def _native_block_fp8(
    flat_x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    flat_out: torch.Tensor,
) -> bool:
    """Run a 128x128 block-FP8 product on the native library. ``False`` when it cannot."""
    if weight.dtype != torch.float8_e4m3fn or flat_x.dtype not in (torch.float16, torch.bfloat16):
        return False
    capability = device_compute_capability(flat_x.device)
    if capability is None or capability < (8, 0) or not flat_x.shape[0]:
        return False
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    rows = int(flat_x.shape[0])
    if rows <= 4:
        return cuda_kernels.fp8_block128_gemv(flat_x, weight, scale, bias, flat_out)
    rounded = rows > _EXACT_FP8_ROWS and capability >= (8, 9)
    return cuda_kernels.fp8_block128_gemm(
        flat_x, weight, scale, bias, flat_out, fp8_activations=rounded
    )


def slice_rows(out_features: int, in_features: int, block: tuple[int, int] | None) -> int:
    """Rows of one slice: as many as fit :data:`SLICE_BYTES` in float32, whole blocks only."""
    rows = max(1, SLICE_BYTES // (4 * max(in_features, 1)))
    if block is not None:
        rows = max(block[0], rows - rows % block[0])
    return min(rows, out_features)


def dequantize_rows(
    weight: torch.Tensor,
    scale: torch.Tensor,
    start: int,
    stop: int,
    block: tuple[int, int] | None,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rows ``start:stop`` of ``scale * weight`` in float32; ``start`` is on a block boundary.

    With ``out``, a float32 buffer of at least that many elements, the rows are written into its
    first elements and scaled in place; otherwise a new tensor is returned.
    """
    in_features = weight.shape[1]
    count = stop - start
    if out is None:
        rows = weight[start:stop].to(torch.float32)
    else:
        rows = out[: count * in_features].view(count, in_features)
        rows.copy_(weight[start:stop])
    if block is None:
        return rows.mul_(scale[start:stop])
    block_rows, block_columns = block
    first = start // block_rows
    last = -(-stop // block_rows)
    scales = scale[first:last]
    if count % block_rows == 0 and in_features % block_columns == 0:
        shaped = rows.view(count // block_rows, block_rows, -1, block_columns)
        shaped.mul_(scales[:, None, :, None])
        return rows
    expanded = scales.repeat_interleave(block_rows, dim=0)[:count]
    expanded = expanded.repeat_interleave(block_columns, dim=1)[:, :in_features]
    return rows.mul_(expanded)


def _unpack_u4_last_dim(packed: torch.Tensor, shifts: tuple[int, ...]) -> torch.Tensor:
    """Unpack 8 unsigned 4-bit values from each int32 along the last dimension."""
    sh = _shifts(packed.device, shifts)
    return ((packed.unsqueeze(-1) >> sh) & 0xF).reshape(*packed.shape[:-1], packed.shape[-1] * 8)


def _unpack_u4_first_dim(packed: torch.Tensor, shifts: tuple[int, ...]) -> torch.Tensor:
    """Unpack 8 unsigned 4-bit values from each int32 along dimension 0."""
    sh = _shifts(packed.device, shifts).view(1, 8, 1)
    unpacked = ((packed.unsqueeze(1) >> sh) & 0xF).reshape(packed.shape[0] * 8, packed.shape[1])
    return unpacked


def dequantize_w4a16(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    *,
    group_size: int = 128,
    packing: W4Packing = "awq",
    symmetric: bool = False,
    zp_offset: int = 0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize a packed W4A16 weight into ``[out_features, in_features]`` in ``dtype``."""
    op = "linear.w4a16_linear"
    if packing not in _VALID_W4_PACKINGS:
        raise BackendError(
            f"{op}: unknown W4A16 packing {packing!r}",
            context={"op": op, "argument": "packing"},
        )
    if group_size < 1:
        raise BackendError(
            f"{op}: group_size must be positive, got {group_size}",
            context={"op": op, "argument": "group_size"},
        )

    if packing == "awq":
        # qweight: [K, N // 8], scales: [K // G, N], qzeros: [K // G, N // 8]
        w_u4 = _unpack_u4_last_dim(qweight, _AWQ_SHIFTS).to(torch.float32)  # [K, N]
        if symmetric or qzeros is None:
            zeros = torch.full_like(scales, 8.0, dtype=torch.float32)
        else:
            zeros = _unpack_u4_last_dim(qzeros, _AWQ_SHIFTS).to(torch.float32) + float(zp_offset)
        z_exp = zeros.repeat_interleave(group_size, dim=0)
        s_exp = scales.to(torch.float32).repeat_interleave(group_size, dim=0)
        return ((w_u4 - z_exp) * s_exp).t().to(dtype)

    if packing in ("gptq", "marlin"):
        # qweight: [K // 8, N], scales: [K // G, N], qzeros: [K // G, N // 8]
        w_u4 = _unpack_u4_first_dim(qweight, _SEQ_SHIFTS).to(torch.float32)  # [K, N]
        if symmetric or qzeros is None:
            zeros = torch.full_like(scales, 8.0, dtype=torch.float32)
        else:
            zeros = _unpack_u4_last_dim(qzeros, _SEQ_SHIFTS).to(torch.float32) + float(zp_offset)
        z_exp = zeros.repeat_interleave(group_size, dim=0)
        s_exp = scales.to(torch.float32).repeat_interleave(group_size, dim=0)
        return ((w_u4 - z_exp) * s_exp).t().to(dtype)

    # packing == "packed_k": qweight [N, K // 8], scales [N, K // G], qzeros [N, (K // G) // 8]
    w_u4 = _unpack_u4_last_dim(qweight, _SEQ_SHIFTS).to(torch.float32)  # [N, K]
    if symmetric or qzeros is None:
        zeros = torch.full_like(scales, 8.0, dtype=torch.float32)
    elif qzeros.dtype == torch.int32 and qzeros.shape[-1] * 8 == scales.shape[-1]:
        zeros = _unpack_u4_last_dim(qzeros, _SEQ_SHIFTS).to(torch.float32) + float(zp_offset)
    else:
        zeros = qzeros.to(torch.float32) + float(zp_offset)
    z_exp = zeros.repeat_interleave(group_size, dim=1)
    s_exp = scales.to(torch.float32).repeat_interleave(group_size, dim=1)
    return ((w_u4 - z_exp) * s_exp).to(dtype)


def _w4a16_dims(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    *,
    group_size: int,
    packing: W4Packing,
    symmetric: bool,
) -> tuple[int, int]:
    op = "linear.w4a16_linear"
    if packing not in _VALID_W4_PACKINGS:
        raise BackendError(
            f"{op}: unknown W4A16 packing {packing!r}",
            context={"op": op, "argument": "packing"},
        )
    if qweight.ndim != 2 or qweight.dtype != torch.int32:
        raise BackendError(
            f"{op}: qweight must be a 2-d int32 tensor, got {list(qweight.shape)} {qweight.dtype}",
            context={"op": op, "argument": "qweight"},
        )
    if group_size < 1:
        raise BackendError(
            f"{op}: group_size must be positive, got {group_size}",
            context={"op": op, "argument": "group_size"},
        )
    if packing == "awq":
        in_features = int(qweight.shape[0])
        out_features = int(qweight.shape[1]) * 8
        if in_features % group_size != 0:
            raise BackendError(
                f"{op}: in_features ({in_features}) must be divisible by group_size ({group_size})",
                context={"op": op, "argument": "group_size"},
            )
        num_groups = in_features // group_size
        if tuple(scales.shape) != (num_groups, out_features):
            raise BackendError(
                f"{op}: scales must be [{num_groups}, {out_features}], got {list(scales.shape)}",
                context={"op": op, "argument": "scales"},
            )
        if not symmetric and qzeros is not None:
            if qzeros.dtype != torch.int32:
                raise BackendError(
                    f"{op}: qzeros must be int32, got {qzeros.dtype}",
                    context={"op": op, "argument": "qzeros"},
                )
            if tuple(qzeros.shape) != (num_groups, out_features // 8):
                raise BackendError(
                    f"{op}: qzeros must be [{num_groups}, {out_features // 8}], got "
                    f"{list(qzeros.shape)}",
                    context={"op": op, "argument": "qzeros"},
                )
        return out_features, in_features

    if packing in ("gptq", "marlin"):
        in_features = int(qweight.shape[0]) * 8
        out_features = int(qweight.shape[1])
        if in_features % group_size != 0:
            raise BackendError(
                f"{op}: in_features ({in_features}) must be divisible by group_size ({group_size})",
                context={"op": op, "argument": "group_size"},
            )
        num_groups = in_features // group_size
        if tuple(scales.shape) != (num_groups, out_features):
            raise BackendError(
                f"{op}: scales must be [{num_groups}, {out_features}], got {list(scales.shape)}",
                context={"op": op, "argument": "scales"},
            )
        if not symmetric and qzeros is not None:
            if out_features % 8 != 0:
                raise BackendError(
                    f"{op}: asymmetric {packing} out_features ({out_features}) must be a multiple "
                    "of 8",
                    context={"op": op, "argument": "qzeros"},
                )
            if qzeros.dtype != torch.int32:
                raise BackendError(
                    f"{op}: qzeros must be int32, got {qzeros.dtype}",
                    context={"op": op, "argument": "qzeros"},
                )
            if tuple(qzeros.shape) != (num_groups, out_features // 8):
                raise BackendError(
                    f"{op}: qzeros must be [{num_groups}, {out_features // 8}], got "
                    f"{list(qzeros.shape)}",
                    context={"op": op, "argument": "qzeros"},
                )
        return out_features, in_features

    # packed_k
    out_features = int(qweight.shape[0])
    in_features = int(qweight.shape[1]) * 8
    if in_features % group_size != 0:
        raise BackendError(
            f"{op}: in_features ({in_features}) must be divisible by group_size ({group_size})",
            context={"op": op, "argument": "group_size"},
        )
    num_groups = in_features // group_size
    if tuple(scales.shape) != (out_features, num_groups):
        raise BackendError(
            f"{op}: scales must be [{out_features}, {num_groups}], got {list(scales.shape)}",
            context={"op": op, "argument": "scales"},
        )
    if not symmetric and qzeros is not None:
        packed_ok = (
            num_groups % 8 == 0
            and qzeros.dtype == torch.int32
            and tuple(qzeros.shape) == (out_features, num_groups // 8)
        )
        unpacked_ok = tuple(qzeros.shape) == (out_features, num_groups)
        if not packed_ok and not unpacked_ok:
            raise BackendError(
                f"{op}: qzeros must be [{out_features}, {num_groups}] or int32 "
                f"[{out_features}, {num_groups // 8}], got {list(qzeros.shape)} {qzeros.dtype}",
                context={"op": op, "argument": "qzeros"},
            )
    return out_features, in_features


def w4a16_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    *,
    group_size: int = 128,
    packing: W4Packing = "awq",
    symmetric: bool = False,
    zp_offset: int = 0,
) -> None:
    """Reference W4A16 linear: unpack 4-bit group-quantized weights and multiply."""
    op = "linear.w4a16_linear"
    require_compute_dtype(op, "x", x)
    out_features, in_features = _w4a16_dims(
        qweight, scales, qzeros, group_size=group_size, packing=packing, symmetric=symmetric
    )
    if x.shape[-1] != in_features:
        raise BackendError(
            f"{op}: x has {x.shape[-1]} features but weight takes {in_features}",
            context={"op": op, "argument": "x"},
        )
    if qweight.device != x.device or scales.device != x.device:
        raise BackendError(
            f"{op}: qweight and scales must live on {x.device}",
            context={"op": op, "argument": "qweight"},
        )
    if qzeros is not None and qzeros.device != x.device:
        raise BackendError(
            f"{op}: qzeros must live on {x.device}",
            context={"op": op, "argument": "qzeros"},
        )
    if bias is not None:
        require_like(op, "bias", bias, (out_features,), x.dtype)
    require_like(op, "out", out, (*x.shape[:-1], out_features), x.dtype)
    if not out.is_contiguous():
        raise BackendError(f"{op}: out must be contiguous", context={"op": op, "argument": "out"})

    if x.is_cuda:
        flat_x = x.reshape(-1, in_features)
        flat_out = out.view(-1, out_features)
        if int(flat_x.shape[0]) and packing in ("packed_k", "marlin", "gptq"):
            from ayaka.ops.backends.cuda import kernels as cuda_kernels

            few = int(flat_x.shape[0]) <= 4
            native = cuda_kernels.int4_gemv if few else cuda_kernels.int4_gemm
            if native(
                flat_x,
                qweight,
                scales,
                qzeros,
                bias,
                flat_out,
                group_size=group_size,
                packing=packing,
                symmetric=symmetric,
                zp_offset=zp_offset,
            ):
                return
        if has_triton():
            from ayaka.ops.backends.triton.w4a16 import can_use_triton_w4a16, triton_w4a16_linear

            if can_use_triton_w4a16(flat_x, qweight, group_size=group_size, packing=packing):
                triton_w4a16_linear(
                    flat_x,
                    qweight,
                    scales,
                    qzeros,
                    bias,
                    flat_out,
                    group_size=group_size,
                    symmetric=symmetric,
                    zp_offset=zp_offset,
                )
                return

    dense = dequantize_w4a16(
        qweight,
        scales,
        qzeros,
        group_size=group_size,
        packing=packing,
        symmetric=symmetric,
        zp_offset=zp_offset,
        dtype=x.dtype,
    )
    out.copy_(functional.linear(x, dense, bias))


def dequantize_lut3(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    lut: torch.Tensor,
    *,
    group_size: int = 128,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize 3-bit LUT-3 packed weights ``[N, (K // 32) * 3]`` into ``[N, K]``."""
    if qweight.ndim != 2 or qweight.shape[1] % 3 != 0:
        raise BackendError(
            f"linear.lut3_linear: qweight must be [N, 3*blocks], got {list(qweight.shape)}"
        )
    out_features = int(qweight.shape[0])
    num_blocks = int(qweight.shape[1]) // 3
    in_features = num_blocks * 32
    if group_size <= 0 or group_size % 32 != 0 or in_features % group_size != 0:
        raise BackendError(
            f"linear.lut3_linear: invalid group_size {group_size} for K={in_features}"
        )
    words = qweight.to(torch.int64).reshape(out_features, num_blocks, 3) & 0xFFFFFFFF
    w0, w1, w2 = words[:, :, 0], words[:, :, 1], words[:, :, 2]
    idx = torch.empty((out_features, num_blocks, 32), dtype=torch.int64, device=qweight.device)
    for i in range(32):
        bit_pos = 3 * i
        word_idx = bit_pos >> 5
        shift = bit_pos & 31
        if word_idx == 0:
            val = (w0 >> shift) & 0x7
            if shift > 29:
                val |= (w1 << (32 - shift)) & 0x7
        elif word_idx == 1:
            val = (w1 >> shift) & 0x7
            if shift > 29:
                val |= (w2 << (32 - shift)) & 0x7
        else:
            val = (w2 >> shift) & 0x7
        idx[:, :, i] = val
    lut_f = lut.float().to(qweight.device)
    vals = lut_f[idx.reshape(out_features, in_features)]
    num_groups = in_features // group_size
    dense = vals.reshape(out_features, num_groups, group_size) * scales.float().unsqueeze(-1)
    return dense.reshape(out_features, in_features).to(dtype)


def lut3_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    lut: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    *,
    group_size: int = 128,
) -> None:
    """Compute ``x @ dequant_lut3(qweight, scales, lut).T + bias`` into ``out``."""
    op = "linear.lut3_linear"
    require_compute_dtype(op, "x", x)
    if qweight.ndim != 2 or qweight.shape[1] % 3 != 0:
        raise BackendError(f"{op}: qweight must be [N, 3*blocks], got {list(qweight.shape)}")
    out_features = int(qweight.shape[0])
    in_features = (int(qweight.shape[1]) // 3) * 32
    if x.shape[-1] != in_features:
        raise BackendError(f"{op}: x last dim {x.shape[-1]} != in_features {in_features}")
    if qweight.device != x.device or scales.device != x.device:
        raise BackendError(f"{op}: qweight and scales must live on {x.device}")
    if bias is not None:
        require_like(op, "bias", bias, (out_features,), x.dtype)
    require_like(op, "out", out, (*x.shape[:-1], out_features), x.dtype)
    if not out.is_contiguous():
        raise BackendError(f"{op}: out must be contiguous", context={"op": op, "argument": "out"})

    if x.is_cuda:
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        if cuda_kernels.is_available():
            try:
                cuda_kernels.lut3_linear(x, qweight, scales, lut, bias, out, group_size=group_size)
                return
            except BackendError:
                pass

    dense = dequantize_lut3(qweight, scales, lut, group_size=group_size, dtype=x.dtype)
    out.copy_(functional.linear(x, dense, bias))
