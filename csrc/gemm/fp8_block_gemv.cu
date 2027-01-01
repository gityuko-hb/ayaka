/*
 * Vectorized uint4 FP8 block-128x128 GEMV & indexed MoE decode kernels for CUDA.
 *
 * Designed for memory-bandwidth-bound decode (M=1 dense projections and indexed paged MoE routes).
 * Each warp reads 16 FP8 bytes per lane (512 bytes/warp/step = 4 complete 128-element blocks),
 * multiplying each 128-element partial dot product by its single FP32 block scale before warp
 * reduction. Works on sm_80+ (uses hardware FP8->FP16 conversion on sm_89+, exact bit-shift
 * E4M3->FP16 decode on sm_80/86).
 *
 * Indexed MoE kernels early-exit immediately when slot == 0 (padding or host-evaluated routes),
 * avoiding wasted reads of zero-filled slot 0 from HBM/L2.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#include <cuda_fp8.h>
#endif
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_arch.cuh"
#include "ayaka_kernels.h"

namespace {

__device__ __forceinline__ __half2 e4m3x2_to_half2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return __half2(__nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3
    ));
#else
    const uint32_t b0 = packed & 0xFFu;
    const uint32_t b1 = (packed >> 8) & 0xFFu;
    const uint32_t m0 = b0 & 0x7Fu;
    const uint32_t m1 = b1 & 0x7Fu;
    const uint16_t h0 = (m0 == 0x7Fu) ? 0x7E00u : static_cast<uint16_t>(((b0 & 0x80u) << 8) | (m0 << 7));
    const uint16_t h1 = (m1 == 0x7Fu) ? 0x7E00u : static_cast<uint16_t>(((b1 & 0x80u) << 8) | (m1 << 7));
    const __half2 raw = __halves2half2(__ushort_as_half(h0), __ushort_as_half(h1));
    return __hmul2(raw, __float2half2_rn(256.0f));
#endif
}

template <typename ActT>
__device__ __forceinline__ float2 load_act2(const ActT* p);

template <>
__device__ __forceinline__ float2 load_act2<__nv_bfloat16>(const __nv_bfloat16* p) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
}

template <>
__device__ __forceinline__ float2 load_act2<__half>(const __half* p) {
    return __half22float2(*reinterpret_cast<const __half2*>(p));
}

template <typename ActT>
__device__ __forceinline__ ActT from_float(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ __half from_float<__half>(float v) {
    return __float2half(v);
}

template <typename ActT>
__device__ __forceinline__ float to_float(ActT v);

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_float<__half>(__half v) {
    return __half2float(v);
}

template <typename ActT>
__device__ __forceinline__ float dot16_fp8(const uint4 w16, const uint4 x_lo, const uint4 x_hi) {
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&w16);
    const ActT* x0 = reinterpret_cast<const ActT*>(&x_lo);
    const ActT* x1 = reinterpret_cast<const ActT*>(&x_hi);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t packed = w32[i];
        const float2 wf0 = __half22float2(e4m3x2_to_half2(static_cast<uint16_t>(packed & 0xFFFFu)));
        const float2 wf1 = __half22float2(e4m3x2_to_half2(static_cast<uint16_t>(packed >> 16)));
        const ActT* xp = (i < 2) ? (x0 + i * 4) : (x1 + (i - 2) * 4);
        const float2 xf0 = load_act2<ActT>(xp);
        const float2 xf1 = load_act2<ActT>(xp + 2);
        acc = fmaf(wf0.x, xf0.x, acc);
        acc = fmaf(wf0.y, xf0.y, acc);
        acc = fmaf(wf1.x, xf1.x, acc);
        acc = fmaf(wf1.y, xf1.y, acc);
    }
    return acc;
}

// 1 row per warp with 2 warps/block: maximizes SM occupancy for small/medium N (n_dim <= 2048).
template <typename ActT, int WARPS_PER_BLOCK>
__global__ void fp8_block128_gemv_1row_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ s,
    const ActT* __restrict__ bias,
    ActT* __restrict__ out,
    int32_t n_dim,
    int32_t k_dim,
    int64_t stride_sn,
    int64_t stride_sk
) {
    ayaka::ptx::pdl_enter();
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= n_dim) {
        return;
    }
    const float* s_row = s + static_cast<int64_t>(row >> 7) * stride_sn;
    const uint8_t* w_row = w + static_cast<int64_t>(row) * k_dim;

    float acc = 0.0f;
    for (int32_t k = lane * 16; k < k_dim; k += 512) {
        const uint4 x_lo = *reinterpret_cast<const uint4*>(x + k);
        const uint4 x_hi = *reinterpret_cast<const uint4*>(x + k + 8);
        const uint4 w16 = *reinterpret_cast<const uint4*>(w_row + k);
        const float sc = s_row[static_cast<int64_t>(k >> 7) * stride_sk];
        acc = fmaf(dot16_fp8<ActT>(w16, x_lo, x_hi), sc, acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        if (bias != nullptr) {
            acc += to_float(bias[row]);
        }
        out[row] = from_float<ActT>(acc);
    }
}

// 2 rows per warp: amortizes activation loads across 2 adjacent rows in the same 128-row scale block.
template <typename ActT, int WARPS_PER_BLOCK>
__global__ void fp8_block128_gemv_2row_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ s,
    const ActT* __restrict__ bias,
    ActT* __restrict__ out,
    int32_t n_dim,
    int32_t k_dim,
    int64_t stride_sn,
    int64_t stride_sk
) {
    ayaka::ptx::pdl_enter();
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row0 = (blockIdx.x * WARPS_PER_BLOCK + warp) * 2;
    if (row0 >= n_dim) {
        return;
    }
    const bool has_row1 = (row0 + 1) < n_dim;
    const float* s_row = s + static_cast<int64_t>(row0 >> 7) * stride_sn;
    const uint8_t* w0 = w + static_cast<int64_t>(row0) * k_dim;
    const uint8_t* w1 = has_row1 ? (w0 + k_dim) : w0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int32_t k = lane * 16; k < k_dim; k += 512) {
        const uint4 x_lo = *reinterpret_cast<const uint4*>(x + k);
        const uint4 x_hi = *reinterpret_cast<const uint4*>(x + k + 8);
        const uint4 w0_16 = *reinterpret_cast<const uint4*>(w0 + k);
        const float sc = s_row[static_cast<int64_t>(k >> 7) * stride_sk];
        acc0 = fmaf(dot16_fp8<ActT>(w0_16, x_lo, x_hi), sc, acc0);
        if (has_row1) {
            const uint4 w1_16 = *reinterpret_cast<const uint4*>(w1 + k);
            acc1 = fmaf(dot16_fp8<ActT>(w1_16, x_lo, x_hi), sc, acc1);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
        if (has_row1) {
            acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
        }
    }
    if (lane == 0) {
        if (bias != nullptr) {
            acc0 += to_float(bias[row0]);
            if (has_row1) {
                acc1 += to_float(bias[row0 + 1]);
            }
        }
        out[row0] = from_float<ActT>(acc0);
        if (has_row1) {
            out[row0 + 1] = from_float<ActT>(acc1);
        }
    }
}

// Multi-row (M = 2..4) verify-window kernel: reads each FP8 weight row once and dots all M rows.
template <typename ActT, int WARPS_PER_BLOCK, int M>
__global__ void fp8_block128_gemv_mrow_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ s,
    const ActT* __restrict__ bias,
    ActT* __restrict__ out,
    int32_t n_dim,
    int32_t k_dim,
    int64_t stride_sn,
    int64_t stride_sk
) {
    ayaka::ptx::pdl_enter();
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= n_dim) {
        return;
    }
    const float* s_row = s + static_cast<int64_t>(row >> 7) * stride_sn;
    const uint8_t* w_row = w + static_cast<int64_t>(row) * k_dim;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = 0.0f;
    }
    for (int32_t k = lane * 16; k < k_dim; k += 512) {
        const uint4 w16 = *reinterpret_cast<const uint4*>(w_row + k);
        const float sc = s_row[static_cast<int64_t>(k >> 7) * stride_sk];
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&w16);
        float2 wf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t packed = w32[i];
            wf[2 * i] = __half22float2(e4m3x2_to_half2(static_cast<uint16_t>(packed & 0xFFFFu)));
            wf[2 * i + 1] = __half22float2(e4m3x2_to_half2(static_cast<uint16_t>(packed >> 16)));
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const ActT* xm = x + static_cast<int64_t>(m) * k_dim + k;
            const uint4 x_lo = *reinterpret_cast<const uint4*>(xm);
            const uint4 x_hi = *reinterpret_cast<const uint4*>(xm + 8);
            const ActT* x0 = reinterpret_cast<const ActT*>(&x_lo);
            const ActT* x1 = reinterpret_cast<const ActT*>(&x_hi);
            float partial = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const ActT* xp = (i < 2) ? (x0 + i * 4) : (x1 + (i - 2) * 4);
                const float2 xf0 = load_act2<ActT>(xp);
                const float2 xf1 = load_act2<ActT>(xp + 2);
                partial = fmaf(wf[2 * i].x, xf0.x, partial);
                partial = fmaf(wf[2 * i].y, xf0.y, partial);
                partial = fmaf(wf[2 * i + 1].x, xf1.x, partial);
                partial = fmaf(wf[2 * i + 1].y, xf1.y, partial);
            }
            acc[m] = fmaf(partial, sc, acc[m]);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], offset);
        }
    }
    if (lane == 0) {
        const float b = (bias != nullptr) ? to_float(bias[row]) : 0.0f;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            out[static_cast<int64_t>(m) * n_dim + row] = from_float<ActT>(acc[m] + b);
        }
    }
}

template <typename ActT, int WARPS_PER_BLOCK>
__global__ void fp8_indexed_moe_gu_silu_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ s,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ slot_ids,
    ActT* __restrict__ act,
    int64_t xs0,
    int64_t ws0,
    int64_t ss0,
    int64_t ss1,
    int32_t hidden,
    int32_t inner
) {
    ayaka::ptx::pdl_enter();
    const int32_t route = blockIdx.y;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= inner) {
        return;
    }
    const int32_t slot = slot_ids[route];
    if (slot == 0) {
        if (lane == 0) {
            act[static_cast<int64_t>(route) * inner + row] = from_float<ActT>(0.0f);
        }
        return;
    }
    const int32_t tok = tok_ids[route];
    const ActT* x_row = x + static_cast<int64_t>(tok) * xs0;
    const uint8_t* wg = w + static_cast<int64_t>(slot) * ws0 + static_cast<int64_t>(row) * hidden;
    const uint8_t* wu = wg + static_cast<int64_t>(inner) * hidden;
    const float* sg = s + static_cast<int64_t>(slot) * ss0 + static_cast<int64_t>(row >> 7) * ss1;
    const float* su = sg + static_cast<int64_t>(inner >> 7) * ss1;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int32_t k = lane * 16; k < hidden; k += 512) {
        const uint4 x_lo = *reinterpret_cast<const uint4*>(x_row + k);
        const uint4 x_hi = *reinterpret_cast<const uint4*>(x_row + k + 8);
        const uint4 wg16 = *reinterpret_cast<const uint4*>(wg + k);
        const uint4 wu16 = *reinterpret_cast<const uint4*>(wu + k);
        const int32_t kb = k >> 7;
        acc_g = fmaf(dot16_fp8<ActT>(wg16, x_lo, x_hi), sg[kb], acc_g);
        acc_u = fmaf(dot16_fp8<ActT>(wu16, x_lo, x_hi), su[kb], acc_u);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc_g += __shfl_down_sync(0xFFFFFFFFu, acc_g, offset);
        acc_u += __shfl_down_sync(0xFFFFFFFFu, acc_u, offset);
    }
    if (lane == 0) {
        const float y = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
        act[static_cast<int64_t>(route) * inner + row] = from_float<ActT>(y);
    }
}

template <typename ActT, int WARPS_PER_BLOCK>
__global__ void fp8_indexed_moe_down_2row_kernel(
    const ActT* __restrict__ act,
    const uint8_t* __restrict__ w,
    const float* __restrict__ s,
    const int32_t* __restrict__ slot_ids,
    ActT* __restrict__ out,
    int64_t ws0,
    int64_t ss0,
    int64_t ss1,
    int32_t hidden,
    int32_t inner
) {
    ayaka::ptx::pdl_enter();
    const int32_t route = blockIdx.y;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row0 = (blockIdx.x * WARPS_PER_BLOCK + warp) * 2;
    if (row0 >= hidden) {
        return;
    }
    const int32_t slot = slot_ids[route];
    if (slot == 0) {
        if (lane == 0) {
            out[static_cast<int64_t>(route) * hidden + row0] = from_float<ActT>(0.0f);
            out[static_cast<int64_t>(route) * hidden + row0 + 1] = from_float<ActT>(0.0f);
        }
        return;
    }
    const ActT* a_row = act + static_cast<int64_t>(route) * inner;
    const uint8_t* w0 = w + static_cast<int64_t>(slot) * ws0 + static_cast<int64_t>(row0) * inner;
    const uint8_t* w1 = w0 + inner;
    const float* s_row = s + static_cast<int64_t>(slot) * ss0 + static_cast<int64_t>(row0 >> 7) * ss1;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int32_t k = lane * 16; k < inner; k += 512) {
        const uint4 a_lo = *reinterpret_cast<const uint4*>(a_row + k);
        const uint4 a_hi = *reinterpret_cast<const uint4*>(a_row + k + 8);
        const uint4 w0_16 = *reinterpret_cast<const uint4*>(w0 + k);
        const uint4 w1_16 = *reinterpret_cast<const uint4*>(w1 + k);
        const float sc = s_row[k >> 7];
        acc0 = fmaf(dot16_fp8<ActT>(w0_16, a_lo, a_hi), sc, acc0);
        acc1 = fmaf(dot16_fp8<ActT>(w1_16, a_lo, a_hi), sc, acc1);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
    }
    if (lane == 0) {
        out[static_cast<int64_t>(route) * hidden + row0] = from_float<ActT>(acc0);
        out[static_cast<int64_t>(route) * hidden + row0 + 1] = from_float<ActT>(acc1);
    }
}

template <typename ActT>
int32_t launch_fp8_block128_gemv(
    const void* x,
    const void* w,
    const float* scale,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int64_t stride_sn,
    int64_t stride_sk,
    cudaStream_t st
) {
    constexpr int kWarps = 4;
    const auto* xp = reinterpret_cast<const ActT*>(x);
    const auto* wp = reinterpret_cast<const uint8_t*>(w);
    const auto* bp = reinterpret_cast<const ActT*>(bias);
    auto* op = reinterpret_cast<ActT*>(out);
    if (m_dim == 1) {
        if (n_dim <= 2048) {
            constexpr int kSmallWarps = 2;
            const int32_t blocks = (n_dim + kSmallWarps - 1) / kSmallWarps;
            ayaka::launch(fp8_block128_gemv_1row_kernel<ActT, kSmallWarps>, blocks, kSmallWarps * 32, st,
                xp, wp, scale, bp, op, n_dim, k_dim, stride_sn, stride_sk
            );
        } else {
            const int32_t blocks = (n_dim + kWarps * 2 - 1) / (kWarps * 2);
            ayaka::launch(fp8_block128_gemv_2row_kernel<ActT, kWarps>, blocks, kWarps * 32, st,
                xp, wp, scale, bp, op, n_dim, k_dim, stride_sn, stride_sk
            );
        }
    } else {
        const int32_t blocks = (n_dim + kWarps - 1) / kWarps;
        if (m_dim == 2) {
            ayaka::launch(fp8_block128_gemv_mrow_kernel<ActT, kWarps, 2>, blocks, kWarps * 32, st,
                xp, wp, scale, bp, op, n_dim, k_dim, stride_sn, stride_sk
            );
        } else if (m_dim == 3) {
            ayaka::launch(fp8_block128_gemv_mrow_kernel<ActT, kWarps, 3>, blocks, kWarps * 32, st,
                xp, wp, scale, bp, op, n_dim, k_dim, stride_sn, stride_sk
            );
        } else if (m_dim == 4) {
            ayaka::launch(fp8_block128_gemv_mrow_kernel<ActT, kWarps, 4>, blocks, kWarps * 32, st,
                xp, wp, scale, bp, op, n_dim, k_dim, stride_sn, stride_sk
            );
        } else {
            return -1;
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

// =========================================================================
// FP8 per-channel (1 FP32 scale per output row) GEMV (M=1..4) & Indexed MoE
// =========================================================================

template <typename ActT, int WARPS_PER_BLOCK>
__global__ void fp8_channel_gemv_1row_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ s,
    const ActT* __restrict__ bias,
    ActT* __restrict__ out,
    int32_t n_dim,
    int32_t k_dim
) {
    ayaka::ptx::pdl_enter();
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= n_dim) {
        return;
    }
    const uint8_t* w_row = w + static_cast<int64_t>(row) * k_dim;
    float acc = 0.0f;
    for (int32_t k = lane * 16; k < k_dim; k += 512) {
        const uint4 x_lo = *reinterpret_cast<const uint4*>(x + k);
        const uint4 x_hi = *reinterpret_cast<const uint4*>(x + k + 8);
        const uint4 w16 = *reinterpret_cast<const uint4*>(w_row + k);
        acc += dot16_fp8<ActT>(w16, x_lo, x_hi);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        acc *= s[row];
        if (bias != nullptr) {
            acc += to_float(bias[row]);
        }
        out[row] = from_float<ActT>(acc);
    }
}

template <typename ActT, int WARPS_PER_BLOCK>
__global__ void fp8_channel_gemv_2row_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ s,
    const ActT* __restrict__ bias,
    ActT* __restrict__ out,
    int32_t n_dim,
    int32_t k_dim
) {
    ayaka::ptx::pdl_enter();
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row0 = (blockIdx.x * WARPS_PER_BLOCK + warp) * 2;
    if (row0 >= n_dim) {
        return;
    }
    const bool has_r1 = (row0 + 1) < n_dim;
    const uint8_t* w0 = w + static_cast<int64_t>(row0) * k_dim;
    const uint8_t* w1 = has_r1 ? (w0 + k_dim) : w0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int32_t k = lane * 16; k < k_dim; k += 512) {
        const uint4 x_lo = *reinterpret_cast<const uint4*>(x + k);
        const uint4 x_hi = *reinterpret_cast<const uint4*>(x + k + 8);
        const uint4 w0_16 = *reinterpret_cast<const uint4*>(w0 + k);
        acc0 += dot16_fp8<ActT>(w0_16, x_lo, x_hi);
        if (has_r1) {
            const uint4 w1_16 = *reinterpret_cast<const uint4*>(w1 + k);
            acc1 += dot16_fp8<ActT>(w1_16, x_lo, x_hi);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
    }
    if (lane == 0) {
        acc0 *= s[row0];
        if (bias != nullptr) {
            acc0 += to_float(bias[row0]);
        }
        out[row0] = from_float<ActT>(acc0);
        if (has_r1) {
            acc1 *= s[row0 + 1];
            if (bias != nullptr) {
                acc1 += to_float(bias[row0 + 1]);
            }
            out[row0 + 1] = from_float<ActT>(acc1);
        }
    }
}

template <typename ActT, int WARPS_PER_BLOCK, int M>
__global__ void fp8_channel_gemv_mrow_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ s,
    const ActT* __restrict__ bias,
    ActT* __restrict__ out,
    int32_t n_dim,
    int32_t k_dim
) {
    ayaka::ptx::pdl_enter();
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= n_dim) {
        return;
    }
    const uint8_t* w_row = w + static_cast<int64_t>(row) * k_dim;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = 0.0f;
    }
    for (int32_t k = lane * 16; k < k_dim; k += 512) {
        const uint4 w16 = *reinterpret_cast<const uint4*>(w_row + k);
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&w16);
        float2 wf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t packed = w32[i];
            wf[2 * i] = __half22float2(e4m3x2_to_half2(static_cast<uint16_t>(packed & 0xFFFFu)));
            wf[2 * i + 1] = __half22float2(e4m3x2_to_half2(static_cast<uint16_t>(packed >> 16)));
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const ActT* xm = x + static_cast<int64_t>(m) * k_dim + k;
            const uint4 x_lo = *reinterpret_cast<const uint4*>(xm);
            const uint4 x_hi = *reinterpret_cast<const uint4*>(xm + 8);
            const ActT* x0 = reinterpret_cast<const ActT*>(&x_lo);
            const ActT* x1 = reinterpret_cast<const ActT*>(&x_hi);
            float partial = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const ActT* xp = (i < 2) ? (x0 + i * 4) : (x1 + (i - 2) * 4);
                const float2 xf0 = load_act2<ActT>(xp);
                const float2 xf1 = load_act2<ActT>(xp + 2);
                partial = fmaf(wf[2 * i].x, xf0.x, partial);
                partial = fmaf(wf[2 * i].y, xf0.y, partial);
                partial = fmaf(wf[2 * i + 1].x, xf1.x, partial);
                partial = fmaf(wf[2 * i + 1].y, xf1.y, partial);
            }
            acc[m] += partial;
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], offset);
        }
    }
    if (lane == 0) {
        const float sc = s[row];
        const float b = (bias != nullptr) ? to_float(bias[row]) : 0.0f;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            out[static_cast<int64_t>(m) * n_dim + row] = from_float<ActT>(acc[m] * sc + b);
        }
    }
}

template <typename ActT, int WARPS_PER_BLOCK>
__global__ void fp8_channel_indexed_moe_gu_silu_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ s,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ slot_ids,
    ActT* __restrict__ act,
    int64_t xs0,
    int64_t ws0,
    int64_t ss0,
    int32_t hidden,
    int32_t inner
) {
    ayaka::ptx::pdl_enter();
    const int32_t route = blockIdx.y;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= inner) {
        return;
    }
    const int32_t slot = slot_ids[route];
    if (slot == 0) {
        if (lane == 0) {
            act[static_cast<int64_t>(route) * inner + row] = from_float<ActT>(0.0f);
        }
        return;
    }
    const int32_t tok = tok_ids[route];
    const ActT* x_row = x + static_cast<int64_t>(tok) * xs0;
    const uint8_t* wg = w + static_cast<int64_t>(slot) * ws0 + static_cast<int64_t>(row) * hidden;
    const uint8_t* wu = wg + static_cast<int64_t>(inner) * hidden;
    const float* s_slot = s + static_cast<int64_t>(slot) * ss0;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int32_t k = lane * 16; k < hidden; k += 512) {
        const uint4 x_lo = *reinterpret_cast<const uint4*>(x_row + k);
        const uint4 x_hi = *reinterpret_cast<const uint4*>(x_row + k + 8);
        const uint4 wg16 = *reinterpret_cast<const uint4*>(wg + k);
        const uint4 wu16 = *reinterpret_cast<const uint4*>(wu + k);
        acc_g += dot16_fp8<ActT>(wg16, x_lo, x_hi);
        acc_u += dot16_fp8<ActT>(wu16, x_lo, x_hi);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc_g += __shfl_down_sync(0xFFFFFFFFu, acc_g, offset);
        acc_u += __shfl_down_sync(0xFFFFFFFFu, acc_u, offset);
    }
    if (lane == 0) {
        acc_g *= s_slot[row];
        acc_u *= s_slot[inner + row];
        const float y = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
        act[static_cast<int64_t>(route) * inner + row] = from_float<ActT>(y);
    }
}

template <typename ActT, int WARPS_PER_BLOCK>
__global__ void fp8_channel_indexed_moe_down_2row_kernel(
    const ActT* __restrict__ act,
    const uint8_t* __restrict__ w,
    const float* __restrict__ s,
    const int32_t* __restrict__ slot_ids,
    ActT* __restrict__ out,
    int64_t ws0,
    int64_t ss0,
    int32_t hidden,
    int32_t inner
) {
    ayaka::ptx::pdl_enter();
    const int32_t route = blockIdx.y;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row0 = (blockIdx.x * WARPS_PER_BLOCK + warp) * 2;
    if (row0 >= hidden) {
        return;
    }
    const bool has_r1 = (row0 + 1) < hidden;
    const int32_t slot = slot_ids[route];
    if (slot == 0) {
        if (lane == 0) {
            out[static_cast<int64_t>(route) * hidden + row0] = from_float<ActT>(0.0f);
            if (has_r1) {
                out[static_cast<int64_t>(route) * hidden + row0 + 1] = from_float<ActT>(0.0f);
            }
        }
        return;
    }
    const ActT* a_row = act + static_cast<int64_t>(route) * inner;
    const uint8_t* w0 = w + static_cast<int64_t>(slot) * ws0 + static_cast<int64_t>(row0) * inner;
    const uint8_t* w1 = has_r1 ? (w0 + inner) : w0;
    const float* s_slot = s + static_cast<int64_t>(slot) * ss0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int32_t k = lane * 16; k < inner; k += 512) {
        const uint4 a_lo = *reinterpret_cast<const uint4*>(a_row + k);
        const uint4 a_hi = *reinterpret_cast<const uint4*>(a_row + k + 8);
        const uint4 w0_16 = *reinterpret_cast<const uint4*>(w0 + k);
        acc0 += dot16_fp8<ActT>(w0_16, a_lo, a_hi);
        if (has_r1) {
            const uint4 w1_16 = *reinterpret_cast<const uint4*>(w1 + k);
            acc1 += dot16_fp8<ActT>(w1_16, a_lo, a_hi);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
    }
    if (lane == 0) {
        out[static_cast<int64_t>(route) * hidden + row0] = from_float<ActT>(acc0 * s_slot[row0]);
        if (has_r1) {
            out[static_cast<int64_t>(route) * hidden + row0 + 1] =
                from_float<ActT>(acc1 * s_slot[row0 + 1]);
        }
    }
}

template <typename ActT>
int32_t launch_fp8_channel_gemv(
    const void* x,
    const void* w,
    const float* scale,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    cudaStream_t st
) {
    constexpr int kWarps = 4;
    const auto* xp = reinterpret_cast<const ActT*>(x);
    const auto* wp = reinterpret_cast<const uint8_t*>(w);
    const auto* bp = reinterpret_cast<const ActT*>(bias);
    auto* op = reinterpret_cast<ActT*>(out);
    if (m_dim == 1) {
        if (n_dim <= 2048) {
            constexpr int kSmallWarps = 2;
            const int32_t blocks = (n_dim + kSmallWarps - 1) / kSmallWarps;
            ayaka::launch(fp8_channel_gemv_1row_kernel<ActT, kSmallWarps>, blocks, kSmallWarps * 32, st,
                xp, wp, scale, bp, op, n_dim, k_dim
            );
        } else {
            const int32_t blocks = (n_dim + kWarps * 2 - 1) / (kWarps * 2);
            ayaka::launch(fp8_channel_gemv_2row_kernel<ActT, kWarps>, blocks, kWarps * 32, st,
                xp, wp, scale, bp, op, n_dim, k_dim
            );
        }
    } else {
        const int32_t blocks = (n_dim + kWarps - 1) / kWarps;
        if (m_dim == 2) {
            ayaka::launch(fp8_channel_gemv_mrow_kernel<ActT, kWarps, 2>, blocks, kWarps * 32, st,
                xp, wp, scale, bp, op, n_dim, k_dim
            );
        } else if (m_dim == 3) {
            ayaka::launch(fp8_channel_gemv_mrow_kernel<ActT, kWarps, 3>, blocks, kWarps * 32, st,
                xp, wp, scale, bp, op, n_dim, k_dim
            );
        } else if (m_dim == 4) {
            ayaka::launch(fp8_channel_gemv_mrow_kernel<ActT, kWarps, 4>, blocks, kWarps * 32, st,
                xp, wp, scale, bp, op, n_dim, k_dim
            );
        } else {
            return -1;
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_fp8_channel_gemv(
    const void* x,
    const void* w,
    const float* scale,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int32_t dtype_code,
    void* stream
) {
    if (!x || !w || !scale || !out || m_dim < 1 || m_dim > 4 || n_dim <= 0 || k_dim <= 0 ||
        (k_dim & 15) != 0) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == AYAKA_DTYPE_BF16) {
        return launch_fp8_channel_gemv<__nv_bfloat16>(x, w, scale, bias, out, m_dim, n_dim, k_dim, st);
    }
    if (dtype_code == AYAKA_DTYPE_FP16) {
        return launch_fp8_channel_gemv<__half>(x, w, scale, bias, out, m_dim, n_dim, k_dim, st);
    }
    return -2;
}

AYAKA_API int32_t ayaka_fp8_channel_indexed_moe(
    const void* x,
    const void* gate_up,
    const float* gate_up_scale,
    const void* down,
    const float* down_scale,
    const int32_t* token_ids,
    const int32_t* slot_ids,
    void* act_buf,
    void* out,
    int32_t num_routes,
    int32_t hidden,
    int32_t inner,
    int64_t xs0,
    int64_t gu_ws0,
    int64_t gu_ss0,
    int64_t dn_ws0,
    int64_t dn_ss0,
    int32_t dtype_code,
    void* stream
) {
    if (!x || !gate_up || !gate_up_scale || !down || !down_scale || !token_ids || !slot_ids ||
        !act_buf || !out || num_routes <= 0 || hidden <= 0 || inner <= 0 || (hidden & 15) != 0 ||
        (inner & 15) != 0) {
        return -1;
    }
    constexpr int kWarps = 4;
    const dim3 gu_grid((inner + kWarps - 1) / kWarps, num_routes);
    const dim3 dn_grid((hidden + kWarps * 2 - 1) / (kWarps * 2), num_routes);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == AYAKA_DTYPE_BF16) {
        ayaka::launch(fp8_channel_indexed_moe_gu_silu_kernel<__nv_bfloat16, kWarps>, gu_grid, kWarps * 32, st,
            reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<const uint8_t*>(gate_up),
            gate_up_scale,
            token_ids,
            slot_ids,
            reinterpret_cast<__nv_bfloat16*>(act_buf),
            xs0,
            gu_ws0,
            gu_ss0,
            hidden,
            inner
        );
        ayaka::launch(fp8_channel_indexed_moe_down_2row_kernel<__nv_bfloat16, kWarps>, dn_grid, kWarps * 32, st,
            reinterpret_cast<const __nv_bfloat16*>(act_buf),
            reinterpret_cast<const uint8_t*>(down),
            down_scale,
            slot_ids,
            reinterpret_cast<__nv_bfloat16*>(out),
            dn_ws0,
            dn_ss0,
            hidden,
            inner
        );
    } else if (dtype_code == AYAKA_DTYPE_FP16) {
        ayaka::launch(fp8_channel_indexed_moe_gu_silu_kernel<__half, kWarps>, gu_grid, kWarps * 32, st,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const uint8_t*>(gate_up),
            gate_up_scale,
            token_ids,
            slot_ids,
            reinterpret_cast<__half*>(act_buf),
            xs0,
            gu_ws0,
            gu_ss0,
            hidden,
            inner
        );
        ayaka::launch(fp8_channel_indexed_moe_down_2row_kernel<__half, kWarps>, dn_grid, kWarps * 32, st,
            reinterpret_cast<const __half*>(act_buf),
            reinterpret_cast<const uint8_t*>(down),
            down_scale,
            slot_ids,
            reinterpret_cast<__half*>(out),
            dn_ws0,
            dn_ss0,
            hidden,
            inner
        );
    } else {
        return -2;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

AYAKA_API int32_t ayaka_fp8_block128_gemv(
    const void* x,
    const void* w,
    const float* scale,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int64_t stride_sn,
    int64_t stride_sk,
    int32_t dtype_code,
    void* stream
) {
    if (!x || !w || !scale || !out || m_dim < 1 || m_dim > 4 || n_dim <= 0 || k_dim <= 0 ||
        (k_dim & 127) != 0) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == AYAKA_DTYPE_BF16) {
        return launch_fp8_block128_gemv<__nv_bfloat16>(
            x, w, scale, bias, out, m_dim, n_dim, k_dim, stride_sn, stride_sk, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP16) {
        return launch_fp8_block128_gemv<__half>(
            x, w, scale, bias, out, m_dim, n_dim, k_dim, stride_sn, stride_sk, st
        );
    }
    return -2;
}

AYAKA_API int32_t ayaka_fp8_indexed_moe(
    const void* x,
    const void* gate_up,
    const float* gate_up_scale,
    const void* down,
    const float* down_scale,
    const int32_t* token_ids,
    const int32_t* slot_ids,
    void* act_buf,
    void* out,
    int32_t num_routes,
    int32_t hidden,
    int32_t inner,
    int64_t xs0,
    int64_t gu_ws0,
    int64_t gu_ss0,
    int64_t gu_ss1,
    int64_t dn_ws0,
    int64_t dn_ss0,
    int64_t dn_ss1,
    int32_t dtype_code,
    void* stream
) {
    if (!x || !gate_up || !gate_up_scale || !down || !down_scale || !token_ids || !slot_ids ||
        !act_buf || !out || num_routes <= 0 || hidden <= 0 || inner <= 0 || (hidden & 127) != 0 ||
        (inner & 127) != 0) {
        return -1;
    }
    constexpr int kWarps = 4;
    const dim3 gu_grid((inner + kWarps - 1) / kWarps, num_routes);
    const dim3 dn_grid((hidden + kWarps * 2 - 1) / (kWarps * 2), num_routes);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == AYAKA_DTYPE_BF16) {
        ayaka::launch(fp8_indexed_moe_gu_silu_kernel<__nv_bfloat16, kWarps>, gu_grid, kWarps * 32, st,
            reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<const uint8_t*>(gate_up),
            gate_up_scale,
            token_ids,
            slot_ids,
            reinterpret_cast<__nv_bfloat16*>(act_buf),
            xs0,
            gu_ws0,
            gu_ss0,
            gu_ss1,
            hidden,
            inner
        );
        ayaka::launch(fp8_indexed_moe_down_2row_kernel<__nv_bfloat16, kWarps>, dn_grid, kWarps * 32, st,
            reinterpret_cast<const __nv_bfloat16*>(act_buf),
            reinterpret_cast<const uint8_t*>(down),
            down_scale,
            slot_ids,
            reinterpret_cast<__nv_bfloat16*>(out),
            dn_ws0,
            dn_ss0,
            dn_ss1,
            hidden,
            inner
        );
    } else if (dtype_code == AYAKA_DTYPE_FP16) {
        ayaka::launch(fp8_indexed_moe_gu_silu_kernel<__half, kWarps>, gu_grid, kWarps * 32, st,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const uint8_t*>(gate_up),
            gate_up_scale,
            token_ids,
            slot_ids,
            reinterpret_cast<__half*>(act_buf),
            xs0,
            gu_ws0,
            gu_ss0,
            gu_ss1,
            hidden,
            inner
        );
        ayaka::launch(fp8_indexed_moe_down_2row_kernel<__half, kWarps>, dn_grid, kWarps * 32, st,
            reinterpret_cast<const __half*>(act_buf),
            reinterpret_cast<const uint8_t*>(down),
            down_scale,
            slot_ids,
            reinterpret_cast<__half*>(out),
            dn_ws0,
            dn_ss0,
            dn_ss1,
            hidden,
            inner
        );
    } else {
        return -2;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // extern "C"
