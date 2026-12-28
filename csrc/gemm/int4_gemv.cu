/*
 * Vectorized INT4 W4A16 decode GEMV (M=1..4) and indexed paged MoE kernels (slot == 0 skip).
 *
 * Uses the Marlin lop3 FP16 exponent trick (0x64006400) for branchless register-only 4-bit
 * unpacking (zero shared-memory LUT bank conflicts, exact integer arithmetic).
 *
 * Supports:
 *   - packed_k ([N, K/8] int32, scales [N, K/G], optional u8 [N, K/G] or i32 [N, K/G/8] zeros):
 *     uint4 loads 32 INT4 weights/lane = 1,024 weights/warp/step (all in 1 group when G % 32 == 0).
 *   - marlin / gptq coalesced-N ([K/8, N] int32, scales [K/G, N], optional i32 [K/G, N/8] zeros):
 *     2D block (BN=64, BK_WORKERS=4) with coalesced N loads and in-block shared-memory reduction.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_kernels.h"

namespace {

__device__ __forceinline__ uint32_t lop3_u4_to_f16x2(uint32_t w_shifted) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t res;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;"
        : "=r"(res)
        : "r"(w_shifted), "n"(0x000F000Fu), "n"(0x64006400u));
    return res;
#else
    return (w_shifted & 0x000F000Fu) | 0x64006400u;
#endif
}

template <typename ActT>
__device__ __forceinline__ float act_to_f(ActT v);

template <>
__device__ __forceinline__ float act_to_f<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float act_to_f<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float act_to_f<float>(float v) {
    return v;
}

template <typename ActT>
__device__ __forceinline__ ActT f_to_act(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 f_to_act<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ __half f_to_act<__half>(float v) {
    return __float2half(v);
}

template <>
__device__ __forceinline__ float f_to_act<float>(float v) {
    return v;
}

// Dot product of 8 sequential 4-bit unsigned weights in `w` (minus `zp`) with 8 activations `x[0..7]`.
template <typename ActT>
__device__ __forceinline__ float dot8_int4(uint32_t w, const __half2 bias_h2, const ActT* x8) {
    const uint32_t p0 = lop3_u4_to_f16x2(w);
    const uint32_t p1 = lop3_u4_to_f16x2(w >> 4);
    const uint32_t p2 = lop3_u4_to_f16x2(w >> 8);
    const uint32_t p3 = lop3_u4_to_f16x2(w >> 12);

    const float2 q04 = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p0), bias_h2));
    const float2 q15 = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p1), bias_h2));
    const float2 q26 = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p2), bias_h2));
    const float2 q37 = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p3), bias_h2));

    float acc = q04.x * act_to_f(x8[0]);
    acc = fmaf(q15.x, act_to_f(x8[1]), acc);
    acc = fmaf(q26.x, act_to_f(x8[2]), acc);
    acc = fmaf(q37.x, act_to_f(x8[3]), acc);
    acc = fmaf(q04.y, act_to_f(x8[4]), acc);
    acc = fmaf(q15.y, act_to_f(x8[5]), acc);
    acc = fmaf(q26.y, act_to_f(x8[6]), acc);
    acc = fmaf(q37.y, act_to_f(x8[7]), acc);
    return acc;
}

// Dot product of 32 sequential 4-bit weights (1 uint4 = 4 int32 words) with 32 activations.
template <typename ActT>
__device__ __forceinline__ float dot32_int4(uint4 w4, float zp, const ActT* x32) {
    const __half2 bias_h2 = __float2half2_rn(1024.0f + zp);
    float acc = dot8_int4<ActT>(w4.x, bias_h2, x32);
    acc += dot8_int4<ActT>(w4.y, bias_h2, x32 + 8);
    acc += dot8_int4<ActT>(w4.z, bias_h2, x32 + 16);
    acc += dot8_int4<ActT>(w4.w, bias_h2, x32 + 24);
    return acc;
}

template <int ZpMode>
__device__ __forceinline__ float load_packed_k_zp(
    const void* qzeros, int64_t row, int32_t g, int32_t num_groups, int32_t zp_offset
) {
    if constexpr (ZpMode == 0) {
        return 8.0f;
    } else if constexpr (ZpMode == 1) {
        // uint8 [N, num_groups]
        const auto* zp = reinterpret_cast<const uint8_t*>(qzeros);
        return static_cast<float>(static_cast<int32_t>(zp[row * num_groups + g]) + zp_offset);
    } else {
        // int32 [N, num_groups / 8]
        const auto* zp = reinterpret_cast<const uint32_t*>(qzeros);
        const int32_t z_cols = num_groups >> 3;
        const uint32_t word = zp[row * z_cols + (g >> 3)];
        const int32_t nib = static_cast<int32_t>((word >> ((g & 7) << 2)) & 0xFu);
        return static_cast<float>(nib + zp_offset);
    }
}

// =========================================================================
// packed_k GEMV (M=1..4): qweight [N, K/8] int32, scales [N, K/G] ActT
// =========================================================================

template <typename ActT, int WARPS_PER_BLOCK, int M, int ZpMode>
__global__ void int4_packed_k_gemv_kernel(
    const ActT* __restrict__ x,
    const int32_t* __restrict__ qweight,
    const ActT* __restrict__ scales,
    const void* __restrict__ qzeros,
    const ActT* __restrict__ bias,
    ActT* __restrict__ out,
    int32_t n_dim,
    int32_t k_dim,
    int32_t group_size,
    int32_t zp_offset
) {
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= n_dim) {
        return;
    }
    const int32_t k_words = k_dim >> 3;
    const int32_t num_groups = k_dim / group_size;
    const int32_t* w_row = qweight + static_cast<int64_t>(row) * k_words;
    const ActT* s_row = scales + static_cast<int64_t>(row) * num_groups;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = 0.0f;
    }

    for (int32_t k = lane * 32; k < k_dim; k += 1024) {
        const uint4 w4 = *reinterpret_cast<const uint4*>(w_row + (k >> 3));
        const int32_t g = k / group_size;
        const float sc = act_to_f(s_row[g]);
        const float zp = load_packed_k_zp<ZpMode>(qzeros, row, g, num_groups, zp_offset);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const ActT* xm = x + static_cast<int64_t>(m) * k_dim + k;
            acc[m] = fmaf(dot32_int4<ActT>(w4, zp, xm), sc, acc[m]);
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
        const float b = (bias != nullptr) ? act_to_f(bias[row]) : 0.0f;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            out[static_cast<int64_t>(m) * n_dim + row] = f_to_act<ActT>(acc[m] + b);
        }
    }
}

// =========================================================================
// marlin / gptq coalesced-N GEMV (M=1..4): qweight [K/8, N], scales [K/G, N]
// =========================================================================

template <typename ActT, int BN, int BK_WORKERS, int M, bool Symmetric>
__global__ void int4_marlin_gemv_kernel(
    const ActT* __restrict__ x,
    const int32_t* __restrict__ qweight,
    const ActT* __restrict__ scales,
    const int32_t* __restrict__ qzeros,
    const ActT* __restrict__ bias,
    ActT* __restrict__ out,
    int32_t n_dim,
    int32_t k_dim,
    int32_t group_size,
    int32_t zp_offset
) {
    __shared__ float smem[BK_WORKERS][M][BN];

    const int32_t tx = threadIdx.x;
    const int32_t ty = threadIdx.y;
    const int32_t col = blockIdx.x * BN + tx;
    const int32_t num_groups = k_dim / group_size;
    const int32_t words_per_group = group_size >> 3;
    const int32_t z_cols = n_dim >> 3;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = 0.0f;
    }

    if (col < n_dim) {
        for (int32_t g = ty; g < num_groups; g += BK_WORKERS) {
            const float sc = act_to_f(scales[static_cast<int64_t>(g) * n_dim + col]);
            float zp = 8.0f;
            if constexpr (!Symmetric) {
                const uint32_t zw =
                    static_cast<uint32_t>(qzeros[static_cast<int64_t>(g) * z_cols + (col >> 3)]);
                zp = static_cast<float>(static_cast<int32_t>((zw >> ((col & 7) << 2)) & 0xFu) + zp_offset);
            }
            const __half2 bias_h2 = __float2half2_rn(1024.0f + zp);
            const int32_t w_base = g * words_per_group;
            const int32_t k_base = g * group_size;

            float g_acc[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                g_acc[m] = 0.0f;
            }
            for (int32_t wi = 0; wi < words_per_group; ++wi) {
                const uint32_t w = static_cast<uint32_t>(
                    qweight[static_cast<int64_t>(w_base + wi) * n_dim + col]
                );
                const int32_t k0 = k_base + wi * 8;
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    g_acc[m] += dot8_int4<ActT>(w, bias_h2, x + static_cast<int64_t>(m) * k_dim + k0);
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[m] = fmaf(g_acc[m], sc, acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        smem[ty][m][tx] = acc[m];
    }
    __syncthreads();

    if (ty == 0 && col < n_dim) {
        const float b = (bias != nullptr) ? act_to_f(bias[col]) : 0.0f;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float sum = b;
#pragma unroll
            for (int w = 0; w < BK_WORKERS; ++w) {
                sum += smem[w][m][tx];
            }
            out[static_cast<int64_t>(m) * n_dim + col] = f_to_act<ActT>(sum);
        }
    }
}

// =========================================================================
// Indexed Paged INT4 MoE (packed_k, slot == 0 early exit)
// =========================================================================

template <typename ActT, int WARPS_PER_BLOCK, bool Symmetric>
__global__ void int4_indexed_moe_gu_silu_kernel(
    const ActT* __restrict__ x,
    const int32_t* __restrict__ w,
    const ActT* __restrict__ s,
    const uint8_t* __restrict__ zp,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ slot_ids,
    ActT* __restrict__ act,
    int64_t xs0,
    int64_t ws0,
    int64_t ss0,
    int64_t zs0,
    int32_t hidden,
    int32_t inner,
    int32_t group_size,
    int32_t zp_offset
) {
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
            act[static_cast<int64_t>(route) * inner + row] = f_to_act<ActT>(0.0f);
        }
        return;
    }
    const int32_t tok = tok_ids[route];
    const int32_t k_words = hidden >> 3;
    const int32_t num_groups = hidden / group_size;

    const ActT* x_row = x + static_cast<int64_t>(tok) * xs0;
    const int32_t* wg = w + static_cast<int64_t>(slot) * ws0 + static_cast<int64_t>(row) * k_words;
    const int32_t* wu = wg + static_cast<int64_t>(inner) * k_words;
    const ActT* sg = s + static_cast<int64_t>(slot) * ss0 + static_cast<int64_t>(row) * num_groups;
    const ActT* su = sg + static_cast<int64_t>(inner) * num_groups;
    const uint8_t* zg =
        Symmetric ? nullptr : (zp + static_cast<int64_t>(slot) * zs0 + static_cast<int64_t>(row) * num_groups);
    const uint8_t* zu = Symmetric ? nullptr : (zg + static_cast<int64_t>(inner) * num_groups);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int32_t k = lane * 32; k < hidden; k += 1024) {
        const int32_t g = k / group_size;
        const uint4 wg4 = *reinterpret_cast<const uint4*>(wg + (k >> 3));
        const uint4 wu4 = *reinterpret_cast<const uint4*>(wu + (k >> 3));
        const float zpg = Symmetric ? 8.0f : static_cast<float>(static_cast<int32_t>(zg[g]) + zp_offset);
        const float zpu = Symmetric ? 8.0f : static_cast<float>(static_cast<int32_t>(zu[g]) + zp_offset);
        acc_g = fmaf(dot32_int4<ActT>(wg4, zpg, x_row + k), act_to_f(sg[g]), acc_g);
        acc_u = fmaf(dot32_int4<ActT>(wu4, zpu, x_row + k), act_to_f(su[g]), acc_u);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xFFFFFFFFu, acc_g, off);
        acc_u += __shfl_down_sync(0xFFFFFFFFu, acc_u, off);
    }
    if (lane == 0) {
        const float y = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
        act[static_cast<int64_t>(route) * inner + row] = f_to_act<ActT>(y);
    }
}

template <typename ActT, int WARPS_PER_BLOCK, bool Symmetric>
__global__ void int4_indexed_moe_down_2row_kernel(
    const ActT* __restrict__ act,
    const int32_t* __restrict__ w,
    const ActT* __restrict__ s,
    const uint8_t* __restrict__ zp,
    const int32_t* __restrict__ slot_ids,
    ActT* __restrict__ out,
    int64_t ws0,
    int64_t ss0,
    int64_t zs0,
    int32_t hidden,
    int32_t inner,
    int32_t group_size,
    int32_t zp_offset
) {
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
            out[static_cast<int64_t>(route) * hidden + row0] = f_to_act<ActT>(0.0f);
            if (has_r1) {
                out[static_cast<int64_t>(route) * hidden + row0 + 1] = f_to_act<ActT>(0.0f);
            }
        }
        return;
    }
    const int32_t k_words = inner >> 3;
    const int32_t num_groups = inner / group_size;
    const ActT* a_row = act + static_cast<int64_t>(route) * inner;
    const int32_t* w0 = w + static_cast<int64_t>(slot) * ws0 + static_cast<int64_t>(row0) * k_words;
    const int32_t* w1 = has_r1 ? (w0 + k_words) : w0;
    const ActT* s0 = s + static_cast<int64_t>(slot) * ss0 + static_cast<int64_t>(row0) * num_groups;
    const ActT* s1 = has_r1 ? (s0 + num_groups) : s0;
    const uint8_t* z0 =
        Symmetric ? nullptr : (zp + static_cast<int64_t>(slot) * zs0 + static_cast<int64_t>(row0) * num_groups);
    const uint8_t* z1 = (Symmetric || !has_r1) ? z0 : (z0 + num_groups);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int32_t k = lane * 32; k < inner; k += 1024) {
        const int32_t g = k / group_size;
        const uint4 w0_4 = *reinterpret_cast<const uint4*>(w0 + (k >> 3));
        const float zp0 = Symmetric ? 8.0f : static_cast<float>(static_cast<int32_t>(z0[g]) + zp_offset);
        acc0 = fmaf(dot32_int4<ActT>(w0_4, zp0, a_row + k), act_to_f(s0[g]), acc0);
        if (has_r1) {
            const uint4 w1_4 = *reinterpret_cast<const uint4*>(w1 + (k >> 3));
            const float zp1 = Symmetric ? 8.0f : static_cast<float>(static_cast<int32_t>(z1[g]) + zp_offset);
            acc1 = fmaf(dot32_int4<ActT>(w1_4, zp1, a_row + k), act_to_f(s1[g]), acc1);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        out[static_cast<int64_t>(route) * hidden + row0] = f_to_act<ActT>(acc0);
        if (has_r1) {
            out[static_cast<int64_t>(route) * hidden + row0 + 1] = f_to_act<ActT>(acc1);
        }
    }
}

template <typename ActT, int M>
int32_t launch_int4_gemv_m(
    const ActT* x,
    const int32_t* qweight,
    const ActT* scales,
    const void* qzeros,
    const ActT* bias,
    ActT* out,
    int32_t n_dim,
    int32_t k_dim,
    int32_t group_size,
    int32_t packing,
    bool symmetric,
    int32_t zp_offset,
    cudaStream_t st
) {
    if (packing == AYAKA_INT4_MARLIN_I32ZP) {
        constexpr int BN = 64;
        constexpr int BK_W = 4;
        const dim3 grid((n_dim + BN - 1) / BN);
        const dim3 block(BN, BK_W);
        if (symmetric || qzeros == nullptr) {
            int4_marlin_gemv_kernel<ActT, BN, BK_W, M, true><<<grid, block, 0, st>>>(
                x, qweight, scales, nullptr, bias, out, n_dim, k_dim, group_size, zp_offset
            );
        } else {
            int4_marlin_gemv_kernel<ActT, BN, BK_W, M, false><<<grid, block, 0, st>>>(
                x, qweight, scales, reinterpret_cast<const int32_t*>(qzeros), bias, out,
                n_dim, k_dim, group_size, zp_offset
            );
        }
    } else {
        if ((k_dim & 31) != 0 || (group_size & 31) != 0) {
            return -1;
        }
        constexpr int kWarps = 4;
        const int32_t blocks = (n_dim + kWarps - 1) / kWarps;
        if (symmetric || qzeros == nullptr) {
            int4_packed_k_gemv_kernel<ActT, kWarps, M, 0><<<blocks, kWarps * 32, 0, st>>>(
                x, qweight, scales, nullptr, bias, out, n_dim, k_dim, group_size, zp_offset
            );
        } else if (packing == AYAKA_INT4_PACKED_K_U8ZP) {
            int4_packed_k_gemv_kernel<ActT, kWarps, M, 1><<<blocks, kWarps * 32, 0, st>>>(
                x, qweight, scales, qzeros, bias, out, n_dim, k_dim, group_size, zp_offset
            );
        } else if (packing == AYAKA_INT4_PACKED_K_I32ZP) {
            if (((k_dim / group_size) & 7) != 0) {
                return -1;
            }
            int4_packed_k_gemv_kernel<ActT, kWarps, M, 2><<<blocks, kWarps * 32, 0, st>>>(
                x, qweight, scales, qzeros, bias, out, n_dim, k_dim, group_size, zp_offset
            );
        } else {
            return -1;
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

template <typename ActT>
int32_t launch_int4_gemv(
    const void* x,
    const int32_t* qweight,
    const void* scales,
    const void* qzeros,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int32_t group_size,
    int32_t packing,
    bool symmetric,
    int32_t zp_offset,
    cudaStream_t st
) {
    const auto* xp = reinterpret_cast<const ActT*>(x);
    const auto* sp = reinterpret_cast<const ActT*>(scales);
    const auto* bp = reinterpret_cast<const ActT*>(bias);
    auto* op = reinterpret_cast<ActT*>(out);
    if (m_dim == 1) {
        return launch_int4_gemv_m<ActT, 1>(
            xp, qweight, sp, qzeros, bp, op, n_dim, k_dim, group_size, packing, symmetric, zp_offset, st
        );
    }
    if (m_dim == 2) {
        return launch_int4_gemv_m<ActT, 2>(
            xp, qweight, sp, qzeros, bp, op, n_dim, k_dim, group_size, packing, symmetric, zp_offset, st
        );
    }
    if (m_dim == 3) {
        return launch_int4_gemv_m<ActT, 3>(
            xp, qweight, sp, qzeros, bp, op, n_dim, k_dim, group_size, packing, symmetric, zp_offset, st
        );
    }
    if (m_dim == 4) {
        return launch_int4_gemv_m<ActT, 4>(
            xp, qweight, sp, qzeros, bp, op, n_dim, k_dim, group_size, packing, symmetric, zp_offset, st
        );
    }
    return -1;
}

template <typename ActT>
int32_t launch_int4_indexed_moe(
    const void* x,
    const int32_t* gate_up,
    const void* gate_up_scale,
    const uint8_t* gate_up_zp,
    const int32_t* down,
    const void* down_scale,
    const uint8_t* down_zp,
    const int32_t* token_ids,
    const int32_t* slot_ids,
    void* act_buf,
    void* out,
    int32_t num_routes,
    int32_t hidden,
    int32_t inner,
    int32_t group_size,
    bool symmetric,
    int32_t zp_offset,
    int64_t xs0,
    int64_t gu_ws0,
    int64_t gu_ss0,
    int64_t gu_zs0,
    int64_t dn_ws0,
    int64_t dn_ss0,
    int64_t dn_zs0,
    cudaStream_t st
) {
    constexpr int kWarps = 4;
    const dim3 gu_grid((inner + kWarps - 1) / kWarps, num_routes);
    const dim3 dn_grid((hidden + kWarps * 2 - 1) / (kWarps * 2), num_routes);
    if (symmetric) {
        int4_indexed_moe_gu_silu_kernel<ActT, kWarps, true><<<gu_grid, kWarps * 32, 0, st>>>(
            reinterpret_cast<const ActT*>(x), gate_up, reinterpret_cast<const ActT*>(gate_up_scale),
            nullptr, token_ids, slot_ids, reinterpret_cast<ActT*>(act_buf),
            xs0, gu_ws0, gu_ss0, 0, hidden, inner, group_size, zp_offset
        );
        int4_indexed_moe_down_2row_kernel<ActT, kWarps, true><<<dn_grid, kWarps * 32, 0, st>>>(
            reinterpret_cast<const ActT*>(act_buf), down, reinterpret_cast<const ActT*>(down_scale),
            nullptr, slot_ids, reinterpret_cast<ActT*>(out),
            dn_ws0, dn_ss0, 0, hidden, inner, group_size, zp_offset
        );
    } else {
        int4_indexed_moe_gu_silu_kernel<ActT, kWarps, false><<<gu_grid, kWarps * 32, 0, st>>>(
            reinterpret_cast<const ActT*>(x), gate_up, reinterpret_cast<const ActT*>(gate_up_scale),
            gate_up_zp, token_ids, slot_ids, reinterpret_cast<ActT*>(act_buf),
            xs0, gu_ws0, gu_ss0, gu_zs0, hidden, inner, group_size, zp_offset
        );
        int4_indexed_moe_down_2row_kernel<ActT, kWarps, false><<<dn_grid, kWarps * 32, 0, st>>>(
            reinterpret_cast<const ActT*>(act_buf), down, reinterpret_cast<const ActT*>(down_scale),
            down_zp, slot_ids, reinterpret_cast<ActT*>(out),
            dn_ws0, dn_ss0, dn_zs0, hidden, inner, group_size, zp_offset
        );
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_int4_gemv(
    const void* x,
    const int32_t* qweight,
    const void* scales,
    const void* qzeros,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int32_t group_size,
    int32_t packing,
    int32_t symmetric,
    int32_t zp_offset,
    int32_t dtype_code,
    void* stream
) {
    if (!x || !qweight || !scales || !out || m_dim < 1 || m_dim > 4 || n_dim <= 0 || k_dim <= 0 ||
        group_size <= 0 || (group_size & 7) != 0 || (k_dim % group_size) != 0) {
        return -1;
    }
    const bool is_sym = (symmetric != 0) || (qzeros == nullptr);
    if (!is_sym && packing == AYAKA_INT4_MARLIN_I32ZP && (n_dim & 7) != 0) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == AYAKA_DTYPE_BF16) {
        return launch_int4_gemv<__nv_bfloat16>(
            x, qweight, scales, qzeros, bias, out, m_dim, n_dim, k_dim, group_size, packing,
            is_sym, zp_offset, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP16) {
        return launch_int4_gemv<__half>(
            x, qweight, scales, qzeros, bias, out, m_dim, n_dim, k_dim, group_size, packing,
            is_sym, zp_offset, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP32) {
        return launch_int4_gemv<float>(
            x, qweight, scales, qzeros, bias, out, m_dim, n_dim, k_dim, group_size, packing,
            is_sym, zp_offset, st
        );
    }
    return -2;
}

AYAKA_API int32_t ayaka_int4_indexed_moe(
    const void* x,
    const int32_t* gate_up,
    const void* gate_up_scale,
    const uint8_t* gate_up_zp,
    const int32_t* down,
    const void* down_scale,
    const uint8_t* down_zp,
    const int32_t* token_ids,
    const int32_t* slot_ids,
    void* act_buf,
    void* out,
    int32_t num_routes,
    int32_t hidden,
    int32_t inner,
    int32_t group_size,
    int32_t symmetric,
    int32_t zp_offset,
    int64_t xs0,
    int64_t gu_ws0,
    int64_t gu_ss0,
    int64_t gu_zs0,
    int64_t dn_ws0,
    int64_t dn_ss0,
    int64_t dn_zs0,
    int32_t dtype_code,
    void* stream
) {
    const bool is_sym = (symmetric != 0) || (!gate_up_zp || !down_zp);
    if (!x || !gate_up || !gate_up_scale || !down || !down_scale || !token_ids || !slot_ids ||
        !act_buf || !out || num_routes <= 0 || hidden <= 0 || inner <= 0 || group_size <= 0 ||
        (group_size & 31) != 0 || (hidden % group_size) != 0 || (inner % group_size) != 0) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == AYAKA_DTYPE_BF16) {
        return launch_int4_indexed_moe<__nv_bfloat16>(
            x, gate_up, gate_up_scale, gate_up_zp, down, down_scale, down_zp, token_ids, slot_ids,
            act_buf, out, num_routes, hidden, inner, group_size, is_sym, zp_offset,
            xs0, gu_ws0, gu_ss0, gu_zs0, dn_ws0, dn_ss0, dn_zs0, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP16) {
        return launch_int4_indexed_moe<__half>(
            x, gate_up, gate_up_scale, gate_up_zp, down, down_scale, down_zp, token_ids, slot_ids,
            act_buf, out, num_routes, hidden, inner, group_size, is_sym, zp_offset,
            xs0, gu_ws0, gu_ss0, gu_zs0, dn_ws0, dn_ss0, dn_zs0, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP32) {
        return launch_int4_indexed_moe<float>(
            x, gate_up, gate_up_scale, gate_up_zp, down, down_scale, down_zp, token_ids, slot_ids,
            act_buf, out, num_routes, hidden, inner, group_size, is_sym, zp_offset,
            xs0, gu_ws0, gu_ss0, gu_zs0, dn_ws0, dn_ss0, dn_zs0, st
        );
    }
    return -2;
}

}  // extern "C"
