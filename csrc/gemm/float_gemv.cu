/*
 * Vectorized 128-bit (uint4/float4) FP32/BF16/FP16 decode GEMV (M=1..4) and indexed paged MoE
 * kernels (with slot == 0 early exit).
 *
 * Eliminates cuBLAS small-shape launch/padding overhead at M=1..4 and enables MonolithicReplay
 * with HostExperts for unquantized FP32/BF16/FP16 checkpoints.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_kernels.h"

namespace {

template <typename ActT>
struct FloatTraits;

template <>
struct FloatTraits<__nv_bfloat16> {
    static constexpr int kElemsPerVec = 8;
    __device__ static __forceinline__ float to_f(const __nv_bfloat16 v) { return __bfloat162float(v); }
    __device__ static __forceinline__ __nv_bfloat16 from_f(const float v) { return __float2bfloat16(v); }
    __device__ static __forceinline__ float dot_vec(const uint4 wv, const uint4 xv) {
        const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const auto* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 wf = __bfloat1622float2(w2[i]);
            const float2 xf = __bfloat1622float2(x2[i]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
        return acc;
    }
};

template <>
struct FloatTraits<__half> {
    static constexpr int kElemsPerVec = 8;
    __device__ static __forceinline__ float to_f(const __half v) { return __half2float(v); }
    __device__ static __forceinline__ __half from_f(const float v) { return __float2half(v); }
    __device__ static __forceinline__ float dot_vec(const uint4 wv, const uint4 xv) {
        const auto* w2 = reinterpret_cast<const __half2*>(&wv);
        const auto* x2 = reinterpret_cast<const __half2*>(&xv);
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 wf = __half22float2(w2[i]);
            const float2 xf = __half22float2(x2[i]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
        return acc;
    }
};

template <>
struct FloatTraits<float> {
    static constexpr int kElemsPerVec = 4;
    __device__ static __forceinline__ float to_f(const float v) { return v; }
    __device__ static __forceinline__ float from_f(const float v) { return v; }
    __device__ static __forceinline__ float dot_vec(const uint4 wv, const uint4 xv) {
        const auto* wf = reinterpret_cast<const float*>(&wv);
        const auto* xf = reinterpret_cast<const float*>(&xv);
        float acc = wf[0] * xf[0];
        acc = fmaf(wf[1], xf[1], acc);
        acc = fmaf(wf[2], xf[2], acc);
        acc = fmaf(wf[3], xf[3], acc);
        return acc;
    }
};

template <typename ActT, int WARPS_PER_BLOCK>
__global__ void float_gemv_1row_kernel(
    const ActT* __restrict__ x,
    const ActT* __restrict__ w,
    const ActT* __restrict__ bias,
    ActT* __restrict__ out,
    int32_t n_dim,
    int32_t k_dim
) {
    using Tr = FloatTraits<ActT>;
    constexpr int V = Tr::kElemsPerVec;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= n_dim) {
        return;
    }
    const ActT* w_row = w + static_cast<int64_t>(row) * k_dim;
    float acc = 0.0f;
    for (int32_t k = lane * V; k < k_dim; k += 32 * V) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x + k);
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
        acc += Tr::dot_vec(wv, xv);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        if (bias != nullptr) {
            acc += Tr::to_f(bias[row]);
        }
        out[row] = Tr::from_f(acc);
    }
}

template <typename ActT, int WARPS_PER_BLOCK>
__global__ void float_gemv_2row_kernel(
    const ActT* __restrict__ x,
    const ActT* __restrict__ w,
    const ActT* __restrict__ bias,
    ActT* __restrict__ out,
    int32_t n_dim,
    int32_t k_dim
) {
    using Tr = FloatTraits<ActT>;
    constexpr int V = Tr::kElemsPerVec;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row0 = (blockIdx.x * WARPS_PER_BLOCK + warp) * 2;
    if (row0 >= n_dim) {
        return;
    }
    const bool has_r1 = (row0 + 1) < n_dim;
    const ActT* w0 = w + static_cast<int64_t>(row0) * k_dim;
    const ActT* w1 = has_r1 ? (w0 + k_dim) : w0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int32_t k = lane * V; k < k_dim; k += 32 * V) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x + k);
        const uint4 w0v = *reinterpret_cast<const uint4*>(w0 + k);
        acc0 += Tr::dot_vec(w0v, xv);
        if (has_r1) {
            const uint4 w1v = *reinterpret_cast<const uint4*>(w1 + k);
            acc1 += Tr::dot_vec(w1v, xv);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        if (bias != nullptr) {
            acc0 += Tr::to_f(bias[row0]);
            if (has_r1) {
                acc1 += Tr::to_f(bias[row0 + 1]);
            }
        }
        out[row0] = Tr::from_f(acc0);
        if (has_r1) {
            out[row0 + 1] = Tr::from_f(acc1);
        }
    }
}

// A warp owns each dot product. Tiling the token dimension only reuses the
// weight load. Each lane visits the same float4 groups in the same order.
template <typename ActT, int WARPS_PER_BLOCK, int M, bool TILED = false>
__global__ void float_gemv_mrow_kernel(
    const ActT* __restrict__ x,
    const ActT* __restrict__ w,
    const ActT* __restrict__ bias,
    ActT* __restrict__ out,
    int32_t n_dim,
    int32_t k_dim,
    int32_t m_dim = M
) {
    using Tr = FloatTraits<ActT>;
    constexpr int V = Tr::kElemsPerVec;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const uint32_t column = TILED ? blockIdx.y + blockIdx.z * gridDim.y : blockIdx.x;
    const uint32_t row = column * WARPS_PER_BLOCK + warp;
    if (row >= static_cast<uint32_t>(n_dim)) {
        return;
    }
    const ActT* w_row = w + static_cast<int64_t>(row) * k_dim;
    const int32_t start = TILED ? blockIdx.x * M : 0;
    const int32_t valid = TILED ? min(M, m_dim - start) : M;
    x += static_cast<int64_t>(start) * k_dim;
    out += static_cast<int64_t>(start) * n_dim;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = 0.0f;
    }
    for (int32_t k = lane * V; k < k_dim; k += 32 * V) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            // Clamp the final tile's reads to a real row. Only valid rows
            // are stored, so the inner loop needs no per-row branch.
            const int input = min(m, valid - 1);
            const auto* xp = x + static_cast<int64_t>(input) * k_dim + k;
            const uint4 xv = *reinterpret_cast<const uint4*>(xp);
            acc[m] += Tr::dot_vec(wv, xv);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], off);
        }
    }
    if (lane == 0) {
        const float b = (bias != nullptr) ? Tr::to_f(bias[row]) : 0.0f;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m < valid) {
                out[static_cast<int64_t>(m) * n_dim + row] = Tr::from_f(acc[m] + b);
            }
        }
    }
}

template <typename ActT, int WARPS_PER_BLOCK>
__global__ void float_indexed_moe_gu_silu_kernel(
    const ActT* __restrict__ x,
    const ActT* __restrict__ w,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ slot_ids,
    ActT* __restrict__ act,
    int64_t xs0,
    int64_t ws0,
    int32_t hidden,
    int32_t inner
) {
    using Tr = FloatTraits<ActT>;
    constexpr int V = Tr::kElemsPerVec;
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
            act[static_cast<int64_t>(route) * inner + row] = Tr::from_f(0.0f);
        }
        return;
    }
    const int32_t tok = tok_ids[route];
    const ActT* x_row = x + static_cast<int64_t>(tok) * xs0;
    const ActT* wg = w + static_cast<int64_t>(slot) * ws0 + static_cast<int64_t>(row) * hidden;
    const ActT* wu = wg + static_cast<int64_t>(inner) * hidden;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int32_t k = lane * V; k < hidden; k += 32 * V) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x_row + k);
        const uint4 wgv = *reinterpret_cast<const uint4*>(wg + k);
        const uint4 wuv = *reinterpret_cast<const uint4*>(wu + k);
        acc_g += Tr::dot_vec(wgv, xv);
        acc_u += Tr::dot_vec(wuv, xv);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xFFFFFFFFu, acc_g, off);
        acc_u += __shfl_down_sync(0xFFFFFFFFu, acc_u, off);
    }
    if (lane == 0) {
        const float y = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
        act[static_cast<int64_t>(route) * inner + row] = Tr::from_f(y);
    }
}

template <typename ActT, int WARPS_PER_BLOCK>
__global__ void float_indexed_moe_down_2row_kernel(
    const ActT* __restrict__ act,
    const ActT* __restrict__ w,
    const int32_t* __restrict__ slot_ids,
    ActT* __restrict__ out,
    int64_t ws0,
    int32_t hidden,
    int32_t inner
) {
    using Tr = FloatTraits<ActT>;
    constexpr int V = Tr::kElemsPerVec;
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
            out[static_cast<int64_t>(route) * hidden + row0] = Tr::from_f(0.0f);
            if (has_r1) {
                out[static_cast<int64_t>(route) * hidden + row0 + 1] = Tr::from_f(0.0f);
            }
        }
        return;
    }
    const ActT* a_row = act + static_cast<int64_t>(route) * inner;
    const ActT* w0 = w + static_cast<int64_t>(slot) * ws0 + static_cast<int64_t>(row0) * inner;
    const ActT* w1 = has_r1 ? (w0 + inner) : w0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int32_t k = lane * V; k < inner; k += 32 * V) {
        const uint4 av = *reinterpret_cast<const uint4*>(a_row + k);
        const uint4 w0v = *reinterpret_cast<const uint4*>(w0 + k);
        acc0 += Tr::dot_vec(w0v, av);
        if (has_r1) {
            const uint4 w1v = *reinterpret_cast<const uint4*>(w1 + k);
            acc1 += Tr::dot_vec(w1v, av);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        out[static_cast<int64_t>(route) * hidden + row0] = Tr::from_f(acc0);
        if (has_r1) {
            out[static_cast<int64_t>(route) * hidden + row0 + 1] = Tr::from_f(acc1);
        }
    }
}

template <typename ActT>
int32_t launch_float_gemv(
    const void* x,
    const void* w,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    cudaStream_t st
) {
    constexpr int V = FloatTraits<ActT>::kElemsPerVec;
    if ((k_dim % V) != 0) {
        return -1;
    }
    constexpr int kWarps = 4;
    const auto* xp = reinterpret_cast<const ActT*>(x);
    const auto* wp = reinterpret_cast<const ActT*>(w);
    const auto* bp = reinterpret_cast<const ActT*>(bias);
    auto* op = reinterpret_cast<ActT*>(out);
    if (m_dim == 1) {
        if (n_dim <= 2048) {
            constexpr int kSmallWarps = 2;
            const int32_t blocks = (n_dim + kSmallWarps - 1) / kSmallWarps;
            float_gemv_1row_kernel<ActT, kSmallWarps><<<blocks, kSmallWarps * 32, 0, st>>>(
                xp, wp, bp, op, n_dim, k_dim
            );
        } else {
            const int32_t blocks = (n_dim + kWarps * 2 - 1) / (kWarps * 2);
            float_gemv_2row_kernel<ActT, kWarps><<<blocks, kWarps * 32, 0, st>>>(
                xp, wp, bp, op, n_dim, k_dim
            );
        }
    } else if (m_dim == 2) {
        const int32_t blocks = (n_dim + kWarps - 1) / kWarps;
        float_gemv_mrow_kernel<ActT, kWarps, 2><<<blocks, kWarps * 32, 0, st>>>(
            xp, wp, bp, op, n_dim, k_dim
        );
    } else if (m_dim == 3) {
        const int32_t blocks = (n_dim + kWarps - 1) / kWarps;
        float_gemv_mrow_kernel<ActT, kWarps, 3><<<blocks, kWarps * 32, 0, st>>>(
            xp, wp, bp, op, n_dim, k_dim
        );
    } else if (m_dim == 4) {
        const int32_t blocks = (n_dim + kWarps - 1) / kWarps;
        float_gemv_mrow_kernel<ActT, kWarps, 4><<<blocks, kWarps * 32, 0, st>>>(
            xp, wp, bp, op, n_dim, k_dim
        );
    } else {
        return -1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

template <typename ActT>
int32_t launch_float_indexed_moe(
    const void* x,
    const void* gate_up,
    const void* down,
    const int32_t* token_ids,
    const int32_t* slot_ids,
    void* act_buf,
    void* out,
    int32_t num_routes,
    int32_t hidden,
    int32_t inner,
    int64_t xs0,
    int64_t gu_ws0,
    int64_t dn_ws0,
    cudaStream_t st
) {
    constexpr int V = FloatTraits<ActT>::kElemsPerVec;
    if ((hidden % V) != 0 || (inner % V) != 0) {
        return -1;
    }
    constexpr int kWarps = 4;
    const dim3 gu_grid((inner + kWarps - 1) / kWarps, num_routes);
    const dim3 dn_grid((hidden + kWarps * 2 - 1) / (kWarps * 2), num_routes);
    float_indexed_moe_gu_silu_kernel<ActT, kWarps><<<gu_grid, kWarps * 32, 0, st>>>(
        reinterpret_cast<const ActT*>(x),
        reinterpret_cast<const ActT*>(gate_up),
        token_ids,
        slot_ids,
        reinterpret_cast<ActT*>(act_buf),
        xs0,
        gu_ws0,
        hidden,
        inner
    );
    float_indexed_moe_down_2row_kernel<ActT, kWarps><<<dn_grid, kWarps * 32, 0, st>>>(
        reinterpret_cast<const ActT*>(act_buf),
        reinterpret_cast<const ActT*>(down),
        slot_ids,
        reinterpret_cast<ActT*>(out),
        dn_ws0,
        hidden,
        inner
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_linear_f32(
    const float* x,
    const float* w,
    const float* bias,
    float* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    void* stream
) {
    if (!x || !w || !out || m_dim < 1 || n_dim < 1 || k_dim < 1 || k_dim % 4 != 0 ||
        n_dim > INT32_MAX - 7 || k_dim > INT32_MAX - 128 ||
        (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) % 16 != 0) {
        return -1;
    }
    auto st = reinterpret_cast<cudaStream_t>(stream);
    if (m_dim <= 4) {
        return launch_float_gemv<float>(x, w, bias, out, m_dim, n_dim, k_dim, st);
    }
    constexpr int warps = 4;
    const int blocks = 1 + (n_dim - 1) / warps;
    // Schedule neighboring CTAs on the same weights across token tiles.
    // Split very wide projections across Y and Z (both limited to 65535).
    const int planes = 1 + (blocks - 1) / 65535;
    const int height = 1 + (blocks - 1) / planes;
    if (m_dim <= 8) {
        const dim3 grid(1, height, planes);
        float_gemv_mrow_kernel<float, warps, 8, true><<<grid, warps * 32, 0, st>>>(
            x, w, bias, out, n_dim, k_dim, m_dim
        );
    } else {
        constexpr int tile = 16;
        const dim3 grid(1 + (m_dim - 1) / tile, height, planes);
        float_gemv_mrow_kernel<float, warps, tile, true><<<grid, warps * 32, 0, st>>>(
            x, w, bias, out, n_dim, k_dim, m_dim
        );
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

AYAKA_API int32_t ayaka_float_gemv(
    const void* x,
    const void* w,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int32_t dtype_code,
    void* stream
) {
    if (!x || !w || !out || m_dim < 1 || m_dim > 4 || n_dim <= 0 || k_dim <= 0) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == AYAKA_DTYPE_BF16) {
        return launch_float_gemv<__nv_bfloat16>(x, w, bias, out, m_dim, n_dim, k_dim, st);
    }
    if (dtype_code == AYAKA_DTYPE_FP16) {
        return launch_float_gemv<__half>(x, w, bias, out, m_dim, n_dim, k_dim, st);
    }
    if (dtype_code == AYAKA_DTYPE_FP32) {
        return launch_float_gemv<float>(x, w, bias, out, m_dim, n_dim, k_dim, st);
    }
    return -2;
}

AYAKA_API int32_t ayaka_float_indexed_moe(
    const void* x,
    const void* gate_up,
    const void* down,
    const int32_t* token_ids,
    const int32_t* slot_ids,
    void* act_buf,
    void* out,
    int32_t num_routes,
    int32_t hidden,
    int32_t inner,
    int64_t xs0,
    int64_t gu_ws0,
    int64_t dn_ws0,
    int32_t dtype_code,
    void* stream
) {
    if (!x || !gate_up || !down || !token_ids || !slot_ids || !act_buf || !out ||
        num_routes <= 0 || hidden <= 0 || inner <= 0) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == AYAKA_DTYPE_BF16) {
        return launch_float_indexed_moe<__nv_bfloat16>(
            x, gate_up, down, token_ids, slot_ids, act_buf, out, num_routes, hidden, inner,
            xs0, gu_ws0, dn_ws0, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP16) {
        return launch_float_indexed_moe<__half>(
            x, gate_up, down, token_ids, slot_ids, act_buf, out, num_routes, hidden, inner,
            xs0, gu_ws0, dn_ws0, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP32) {
        return launch_float_indexed_moe<float>(
            x, gate_up, down, token_ids, slot_ids, act_buf, out, num_routes, hidden, inner,
            xs0, gu_ws0, dn_ws0, st
        );
    }
    return -2;
}

}  // extern "C"
