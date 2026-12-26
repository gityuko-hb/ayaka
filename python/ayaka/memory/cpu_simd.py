"""Wave P3: Zero-Copy AVX-512F / AVX2+FMA Multi-Threaded CPU GEMM/GEMV Wrappers.

Eliminates PyTorch's BF16->FP32 full-matrix temporary allocation on host CPU offload paths
(``PagedExpertPool`` cold MoE experts & ``SplitGatedMLP`` cold dense channels) and provides
a native 3-bit LUT-3 CPU linear kernel using single-instruction ``vpermps`` codebook lookup.
"""

from __future__ import annotations

import ctypes

import torch
from torch.nn import functional

from ayaka.utils.native_lib import load_native_kernels

__all__ = [
    "cpu_bf16_gemv",
    "cpu_fp8_block128_gemv",
    "cpu_lut3_linear",
    "has_native_cpu_simd",
]


def _bind_cpu_simd() -> ctypes.CDLL | None:
    lib = load_native_kernels()
    if lib is None or not hasattr(lib, "ayaka_cpu_bf16_gemv"):
        return None
    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    lib.ayaka_cpu_bf16_gemv.argtypes = [vp, vp, vp, vp, i32, i32, i32, i32]
    lib.ayaka_cpu_bf16_gemv.restype = i32
    if hasattr(lib, "ayaka_cpu_lut3_linear"):
        lib.ayaka_cpu_lut3_linear.argtypes = [vp, vp, vp, vp, vp, vp, i32, i32, i32, i32, i32]
        lib.ayaka_cpu_lut3_linear.restype = i32
    if hasattr(lib, "ayaka_cpu_fp8_block128_gemv"):
        lib.ayaka_cpu_fp8_block128_gemv.argtypes = [vp, vp, vp, vp, vp, i32, i32, i32, i32]
        lib.ayaka_cpu_fp8_block128_gemv.restype = i32
    return lib


def has_native_cpu_simd() -> bool:
    """Return True if the native AVX-512/AVX2 CPU GEMM library is loaded."""
    return _bind_cpu_simd() is not None


def cpu_bf16_gemv(
    x: torch.Tensor,
    w_bf16: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    num_threads: int = 0,
) -> torch.Tensor:
    """Zero-copy BF16 weight matrix-vector/small-batch multiply on CPU, returning FP32.

    Args:
        x: ``[..., K]`` CPU tensor (converted to contiguous float32 if needed).
        w_bf16: ``[N, K]`` contiguous ``torch.bfloat16`` CPU weight matrix (never copied to FP32).
        bias: Optional ``[N]`` CPU bias tensor.
        num_threads: Worker threads (``0`` = auto physical core count).
    """
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    m, k = int(x2.shape[0]), int(x2.shape[1])
    n = int(w_bf16.shape[0])

    lib = _bind_cpu_simd()
    if lib is not None and w_bf16.device.type == "cpu" and w_bf16.dtype == torch.bfloat16:
        x_f32 = x2.to(device="cpu", dtype=torch.float32).contiguous()
        w_c = w_bf16.contiguous()
        b_f32 = (
            bias.to(device="cpu", dtype=torch.float32).contiguous() if bias is not None else None
        )
        out = torch.empty((m, n), dtype=torch.float32, device="cpu")
        rc = int(
            lib.ayaka_cpu_bf16_gemv(
                ctypes.c_void_p(x_f32.data_ptr()),
                ctypes.c_void_p(w_c.data_ptr()),
                ctypes.c_void_p(b_f32.data_ptr() if b_f32 is not None else 0),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(n),
                ctypes.c_int32(k),
                ctypes.c_int32(num_threads),
            )
        )
        if rc == 0:
            return out.view(*orig_shape[:-1], n)

    # Portable PyTorch fallback
    xf = x2.to(device="cpu", dtype=torch.float32)
    wf = w_bf16.to(device="cpu", dtype=torch.float32)
    bf = bias.to(device="cpu", dtype=torch.float32) if bias is not None else None
    return functional.linear(xf, wf, bf).view(*orig_shape[:-1], n)


def cpu_lut3_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    lut: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    group_size: int = 128,
    num_threads: int = 0,
) -> torch.Tensor:
    """AVX-512F / AVX2+FMA 3-bit LUT-3 (W3A32) CPU linear using 1-instruction ``vpermps`` LUT.

    Uses the exact same packed 3-bit layout ``[N, (K // 32) * 3] int32`` as CUDA ``lut3_gemm.cu``.
    """
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    m, k = int(x2.shape[0]), int(x2.shape[1])
    n = int(qweight.shape[0])

    lib = _bind_cpu_simd()
    if lib is not None and hasattr(lib, "ayaka_cpu_lut3_linear"):
        x_f32 = x2.to(device="cpu", dtype=torch.float32).contiguous()
        qw_c = qweight.to(device="cpu", dtype=torch.int32).contiguous()
        sc_f32 = scales.to(device="cpu", dtype=torch.float32).contiguous()
        lut_f32 = lut.to(device="cpu", dtype=torch.float32).contiguous()
        b_f32 = (
            bias.to(device="cpu", dtype=torch.float32).contiguous() if bias is not None else None
        )
        out = torch.empty((m, n), dtype=torch.float32, device="cpu")
        rc = int(
            lib.ayaka_cpu_lut3_linear(
                ctypes.c_void_p(x_f32.data_ptr()),
                ctypes.c_void_p(qw_c.data_ptr()),
                ctypes.c_void_p(sc_f32.data_ptr()),
                ctypes.c_void_p(lut_f32.data_ptr()),
                ctypes.c_void_p(b_f32.data_ptr() if b_f32 is not None else 0),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(n),
                ctypes.c_int32(k),
                ctypes.c_int32(group_size),
                ctypes.c_int32(num_threads),
            )
        )
        if rc == 0:
            return out.view(*orig_shape[:-1], n)

    raise RuntimeError("Native ayaka_cpu_lut3_linear is unavailable")


def cpu_fp8_block128_gemv(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    num_threads: int = 0,
) -> torch.Tensor:
    """Zero-copy block-128x128 FP8 E4M3FN CPU GEMV/small-batch GEMM returning FP32.

    Streams ``w_fp8`` (``[N, K] float8_e4m3fn``) directly from pinned host RAM through an
    L1-resident E4M3 LUT on AVX-512F / AVX2+FMA cores without allocating a dequantized matrix.
    """
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    m, k = int(x2.shape[0]), int(x2.shape[1])
    n = int(w_fp8.shape[0])

    lib = _bind_cpu_simd()
    if (
        lib is not None
        and hasattr(lib, "ayaka_cpu_fp8_block128_gemv")
        and w_fp8.device.type == "cpu"
        and w_fp8.dtype == torch.float8_e4m3fn
    ):
        x_f32 = x2.to(device="cpu", dtype=torch.float32).contiguous()
        w_c = w_fp8.contiguous()
        sc_f32 = scales.to(device="cpu", dtype=torch.float32).contiguous()
        b_f32 = (
            bias.to(device="cpu", dtype=torch.float32).contiguous() if bias is not None else None
        )
        out = torch.empty((m, n), dtype=torch.float32, device="cpu")
        rc = int(
            lib.ayaka_cpu_fp8_block128_gemv(
                ctypes.c_void_p(x_f32.data_ptr()),
                ctypes.c_void_p(w_c.data_ptr()),
                ctypes.c_void_p(sc_f32.data_ptr()),
                ctypes.c_void_p(b_f32.data_ptr() if b_f32 is not None else 0),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(n),
                ctypes.c_int32(k),
                ctypes.c_int32(num_threads),
            )
        )
        if rc == 0:
            return out.view(*orig_shape[:-1], n)

    # Portable PyTorch fallback
    xf = x2.to(device="cpu", dtype=torch.float32)
    sc_exp = (
        scales.to(device="cpu", dtype=torch.float32)
        .repeat_interleave(128, dim=0)
        .repeat_interleave(128, dim=1)[:n, :k]
    )
    wf = w_fp8.to(device="cpu", dtype=torch.float32) * sc_exp
    bf = bias.to(device="cpu", dtype=torch.float32) if bias is not None else None
    return functional.linear(xf, wf, bf).view(*orig_shape[:-1], n)
