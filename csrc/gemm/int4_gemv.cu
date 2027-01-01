/*
 * Vectorized INT4 W4A16 decode GEMV (M=1..4) and indexed paged MoE kernels (slot == 0 skip).
 *
 * Uses the Marlin lop3 FP16 exponent trick (0x64006400) for branchless register-only 4-bit
 * unpacking (zero shared-memory LUT bank conflicts, exact integer arithmetic).
 *
 * Supports:
 *   - packed_k ([N, K/8] int32, scales [N, K/G], optional u8 [N, K/G] or i32 [N, K/G/8] zeros):
 *     a warp takes 4 rows and 1,024 weights of each per step, so the rows share one read of x.
 *   - marlin / gptq coalesced-N ([K/8, N] int32, scales [K/G, N], optional i32 [K/G, N/8] zeros):
 *     a thread takes 4 neighbouring columns; 8 threads split K and add up in shared memory.
 *
 * x is read 16 bytes at a time and must be aligned to that.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_arch.cuh"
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

// Two 16-bit activations of one word.
template <typename ActT>
__device__ __forceinline__ float2 pair_to_f(uint32_t pair);

template <>
__device__ __forceinline__ float2 pair_to_f<__nv_bfloat16>(uint32_t pair) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pair));
}

template <>
__device__ __forceinline__ float2 pair_to_f<__half>(uint32_t pair) {
    return __half22float2(*reinterpret_cast<const __half2*>(&pair));
}

// Eight consecutive activations. `src` must be aligned to 16 bytes.
template <typename ActT>
__device__ __forceinline__ void load_x8(const ActT* src, float (&v)[8]) {
    const uint4 raw = *reinterpret_cast<const uint4*>(src);
    const float2 a = pair_to_f<ActT>(raw.x);
    const float2 b = pair_to_f<ActT>(raw.y);
    const float2 c = pair_to_f<ActT>(raw.z);
    const float2 d = pair_to_f<ActT>(raw.w);
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    v[4] = c.x; v[5] = c.y; v[6] = d.x; v[7] = d.y;
}

template <>
__device__ __forceinline__ void load_x8<float>(const float* src, float (&v)[8]) {
    const float4 lo = reinterpret_cast<const float4*>(src)[0];
    const float4 hi = reinterpret_cast<const float4*>(src)[1];
    v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w;
    v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
}

// The eight weights of `w` minus the zero point; `bias_h2` holds 1024 + zero point twice.
__device__ __forceinline__ void unpack8(uint32_t w, const __half2 bias_h2, float (&q)[8]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t pair = lop3_u4_to_f16x2(w >> (4 * i));
        const float2 v = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&pair), bias_h2));
        q[i] = v.x;
        q[i + 4] = v.y;
    }
}

__device__ __forceinline__ float dot8(const float (&q)[8], const float (&x)[8]) {
    float acc = q[0] * x[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        acc = fmaf(q[i], x[i], acc);
    }
    return acc;
}

// Where a packed_k row keeps its zero points.
enum ZeroPoints { kSymmetric, kBytes, kNibbles };

template <typename ActT>
struct PackedRow {
    const int32_t* weights;
    const ActT* scales;
    const void* zeros;
};

template <ZeroPoints ZP>
__device__ __forceinline__ float zero_point(const void* zeros, int32_t g, int32_t zp_offset) {
    if constexpr (ZP == kSymmetric) {
        return 8.0f;
    } else if constexpr (ZP == kBytes) {
        return static_cast<float>(static_cast<int32_t>(static_cast<const uint8_t*>(zeros)[g]) + zp_offset);
    } else {
        const uint32_t word = static_cast<const uint32_t*>(zeros)[g >> 3];
        return static_cast<float>(static_cast<int32_t>((word >> ((g & 7) << 2)) & 0xFu) + zp_offset);
    }
}

// acc[r][m] = row r times vector m, summed over the warp. A lane takes 32 weights of every row per step.
template <ZeroPoints ZP, int ROWS, int M, typename ActT>
__device__ __forceinline__ void packed_rows_dot(
    const PackedRow<ActT> (&rows)[ROWS],
    const ActT* x,
    int64_t x_stride,
    int32_t k_dim,
    int32_t group_size,
    int32_t zp_offset,
    int32_t lane,
    float (&acc)[ROWS][M]
) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[r][m] = 0.0f;
        }
    }
    for (int32_t k = lane * 32; k < k_dim; k += 1024) {
        const int32_t g = k / group_size;
        uint4 words[ROWS];
        __half2 bias_h2[ROWS];
        float dot[ROWS][M];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            words[r] = *reinterpret_cast<const uint4*>(rows[r].weights + (k >> 3));
            bias_h2[r] = __float2half2_rn(1024.0f + zero_point<ZP>(rows[r].zeros, g, zp_offset));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float q[ROWS][8];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint32_t w = j == 0 ? words[r].x : j == 1 ? words[r].y : j == 2 ? words[r].z : words[r].w;
                unpack8(w, bias_h2[r], q[r]);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float x8[8];
                load_x8<ActT>(x + m * x_stride + k + 8 * j, x8);
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    dot[r][m] = j == 0 ? dot8(q[r], x8) : dot[r][m] + dot8(q[r], x8);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float sc = act_to_f(rows[r].scales[g]);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[r][m] = fmaf(dot[r][m], sc, acc[r][m]);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[r][m] += __shfl_down_sync(0xFFFFFFFFu, acc[r][m], off);
            }
        }
    }
}

// =========================================================================
// packed_k GEMV (M=1..4): qweight [N, K/8] int32, scales [N, K/G] ActT
// =========================================================================

constexpr int kWarps = 4;
constexpr int kRowsPerWarp = 4;

template <typename ActT, int M, ZeroPoints ZP>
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
    ayaka::ptx::pdl_enter();
    const int32_t lane = threadIdx.x & 31;
    const int32_t row0 = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * kRowsPerWarp;
    if (row0 >= n_dim) {
        return;
    }
    const int32_t num_groups = k_dim / group_size;
    const int64_t zero_bytes = ZP == kBytes ? num_groups : (num_groups >> 3) * 4;

    PackedRow<ActT> rows[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int64_t row = min(row0 + r, n_dim - 1);  // past the end: the last row again, not written
        rows[r].weights = qweight + row * (k_dim >> 3);
        rows[r].scales = scales + row * num_groups;
        rows[r].zeros = static_cast<const uint8_t*>(qzeros) + row * zero_bytes;
    }
    float acc[kRowsPerWarp][M];
    packed_rows_dot<ZP>(rows, x, k_dim, k_dim, group_size, zp_offset, lane, acc);

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int32_t row = row0 + r;
            if (row < n_dim) {
                const float b = (bias != nullptr) ? act_to_f(bias[row]) : 0.0f;
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    out[static_cast<int64_t>(m) * n_dim + row] = f_to_act<ActT>(acc[r][m] + b);
                }
            }
        }
    }
}

// =========================================================================
// marlin / gptq coalesced-N GEMV (M=1..4): qweight [K/8, N], scales [K/G, N]
// =========================================================================

constexpr int kMarlinColumnThreads = 16;
constexpr int kMarlinWorkers = 8;

// COLS neighbouring values of one row; 4 of them need n_dim % 4 == 0 to be aligned.
template <int COLS>
__device__ __forceinline__ void load_columns(const int32_t* src, uint32_t (&w)[COLS]) {
    if constexpr (COLS == 4) {
        const uint4 v = *reinterpret_cast<const uint4*>(src);
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
    } else {
        w[0] = static_cast<uint32_t>(*src);
    }
}

template <typename ActT, int COLS, int M, bool Symmetric>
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
    ayaka::ptx::pdl_enter();
    constexpr int BN = kMarlinColumnThreads * COLS;
    __shared__ float smem[kMarlinWorkers][M][BN];

    const int32_t tx = threadIdx.x * COLS;
    const int32_t ty = threadIdx.y;
    const int32_t col = blockIdx.x * BN + tx;
    const int32_t num_groups = k_dim / group_size;
    const int32_t words_per_group = group_size >> 3;
    const int32_t z_cols = n_dim >> 3;

    float acc[COLS][M];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[c][m] = 0.0f;
        }
    }

    if (col < n_dim) {
        for (int32_t g = ty; g < num_groups; g += kMarlinWorkers) {
            __half2 bias_h2[COLS];
            float g_acc[COLS][M];
            uint32_t zeros = 0;
            if constexpr (!Symmetric) {
                zeros = static_cast<uint32_t>(qzeros[static_cast<int64_t>(g) * z_cols + (col >> 3)]) >>
                        ((col & 7) << 2);
            }
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                const float zp =
                    Symmetric ? 8.0f
                              : static_cast<float>(static_cast<int32_t>((zeros >> (4 * c)) & 0xFu) + zp_offset);
                bias_h2[c] = __float2half2_rn(1024.0f + zp);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    g_acc[c][m] = 0.0f;
                }
            }
            for (int32_t wi = 0; wi < words_per_group; ++wi) {
                const int64_t word = static_cast<int64_t>(g) * words_per_group + wi;
                uint32_t w[COLS];
                float q[COLS][8];
                load_columns<COLS>(qweight + word * n_dim + col, w);
#pragma unroll
                for (int c = 0; c < COLS; ++c) {
                    unpack8(w[c], bias_h2[c], q[c]);
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float x8[8];
                    load_x8<ActT>(x + static_cast<int64_t>(m) * k_dim + word * 8, x8);
#pragma unroll
                    for (int c = 0; c < COLS; ++c) {
                        g_acc[c][m] += dot8(q[c], x8);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                const float sc = act_to_f(scales[static_cast<int64_t>(g) * n_dim + col + c]);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    acc[c][m] = fmaf(g_acc[c][m], sc, acc[c][m]);
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            smem[ty][m][tx + c] = acc[c][m];
        }
    }
    __syncthreads();

    if (ty == 0 && col < n_dim) {
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const float b = (bias != nullptr) ? act_to_f(bias[col + c]) : 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float sum = b;
#pragma unroll
                for (int w = 0; w < kMarlinWorkers; ++w) {
                    sum += smem[w][m][tx + c];
                }
                out[static_cast<int64_t>(m) * n_dim + col + c] = f_to_act<ActT>(sum);
            }
        }
    }
}

// =========================================================================
// Indexed Paged INT4 MoE (packed_k, slot == 0 early exit)
// =========================================================================

// Gate and up rows of two inner features per warp.
template <typename ActT, bool Symmetric>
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
    ayaka::ptx::pdl_enter();
    constexpr int FEATURES = kRowsPerWarp / 2;
    const int32_t route = blockIdx.y;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row0 = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * FEATURES;
    if (row0 >= inner) {
        return;
    }
    const int64_t slot = slot_ids[route];
    float acc[kRowsPerWarp][1] = {};
    if (slot != 0) {
        const int32_t num_groups = hidden / group_size;
        PackedRow<ActT> rows[kRowsPerWarp];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int64_t gate = min(row0 + r / 2, inner - 1);
            const int64_t row = (r & 1) ? gate + inner : gate;
            rows[r].weights = w + slot * ws0 + row * (hidden >> 3);
            rows[r].scales = s + slot * ss0 + row * num_groups;
            rows[r].zeros = zp + (Symmetric ? 0 : slot * zs0 + row * num_groups);
        }
        packed_rows_dot<Symmetric ? kSymmetric : kBytes>(
            rows, x + tok_ids[route] * xs0, 0, hidden, group_size, zp_offset, lane, acc
        );
    }
    if (lane == 0) {
#pragma unroll
        for (int f = 0; f < FEATURES; ++f) {
            if (row0 + f < inner) {
                const float gate = acc[2 * f][0];
                const float y = (gate / (1.0f + expf(-gate))) * acc[2 * f + 1][0];
                act[static_cast<int64_t>(route) * inner + row0 + f] = f_to_act<ActT>(y);
            }
        }
    }
}

template <typename ActT, bool Symmetric>
__global__ void int4_indexed_moe_down_kernel(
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
    ayaka::ptx::pdl_enter();
    const int32_t route = blockIdx.y;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row0 = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * kRowsPerWarp;
    if (row0 >= hidden) {
        return;
    }
    const int64_t slot = slot_ids[route];
    float acc[kRowsPerWarp][1] = {};
    if (slot != 0) {
        const int32_t num_groups = inner / group_size;
        PackedRow<ActT> rows[kRowsPerWarp];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int64_t row = min(row0 + r, hidden - 1);
            rows[r].weights = w + slot * ws0 + row * (inner >> 3);
            rows[r].scales = s + slot * ss0 + row * num_groups;
            rows[r].zeros = zp + (Symmetric ? 0 : slot * zs0 + row * num_groups);
        }
        packed_rows_dot<Symmetric ? kSymmetric : kBytes>(
            rows, act + static_cast<int64_t>(route) * inner, 0, inner, group_size, zp_offset, lane, acc
        );
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            if (row0 + r < hidden) {
                out[static_cast<int64_t>(route) * hidden + row0 + r] = f_to_act<ActT>(acc[r][0]);
            }
        }
    }
}

bool aligned_to_16(const void* pointer) {
    return (reinterpret_cast<uintptr_t>(pointer) & 15u) == 0;
}

template <typename ActT, int COLS, int M>
void launch_int4_marlin(
    const ActT* x,
    const int32_t* qweight,
    const ActT* scales,
    const void* qzeros,
    const ActT* bias,
    ActT* out,
    int32_t n_dim,
    int32_t k_dim,
    int32_t group_size,
    bool symmetric,
    int32_t zp_offset,
    cudaStream_t st
) {
    constexpr int BN = kMarlinColumnThreads * COLS;
    const dim3 grid((n_dim + BN - 1) / BN);
    const dim3 block(kMarlinColumnThreads, kMarlinWorkers);
    if (symmetric || qzeros == nullptr) {
        ayaka::launch(int4_marlin_gemv_kernel<ActT, COLS, M, true>, grid, block, st,
            x, qweight, scales, nullptr, bias, out, n_dim, k_dim, group_size, zp_offset
        );
    } else {
        ayaka::launch(int4_marlin_gemv_kernel<ActT, COLS, M, false>, grid, block, st,
            x, qweight, scales, reinterpret_cast<const int32_t*>(qzeros), bias, out,
            n_dim, k_dim, group_size, zp_offset
        );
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
        if ((n_dim & 3) == 0 && aligned_to_16(qweight)) {
            launch_int4_marlin<ActT, 4, M>(
                x, qweight, scales, qzeros, bias, out, n_dim, k_dim, group_size, symmetric, zp_offset, st
            );
        } else {
            launch_int4_marlin<ActT, 1, M>(
                x, qweight, scales, qzeros, bias, out, n_dim, k_dim, group_size, symmetric, zp_offset, st
            );
        }
    } else {
        if ((k_dim & 31) != 0 || (group_size & 31) != 0) {
            return -1;
        }
        constexpr int kBlockRows = kWarps * kRowsPerWarp;
        const int32_t blocks = (n_dim + kBlockRows - 1) / kBlockRows;
        if (symmetric || qzeros == nullptr) {
            ayaka::launch(int4_packed_k_gemv_kernel<ActT, M, kSymmetric>, blocks, kWarps * 32, st,
                x, qweight, scales, nullptr, bias, out, n_dim, k_dim, group_size, zp_offset
            );
        } else if (packing == AYAKA_INT4_PACKED_K_U8ZP) {
            ayaka::launch(int4_packed_k_gemv_kernel<ActT, M, kBytes>, blocks, kWarps * 32, st,
                x, qweight, scales, qzeros, bias, out, n_dim, k_dim, group_size, zp_offset
            );
        } else if (packing == AYAKA_INT4_PACKED_K_I32ZP) {
            if (((k_dim / group_size) & 7) != 0) {
                return -1;
            }
            ayaka::launch(int4_packed_k_gemv_kernel<ActT, M, kNibbles>, blocks, kWarps * 32, st,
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
    constexpr int kInnerPerBlock = kWarps * kRowsPerWarp / 2;
    constexpr int kHiddenPerBlock = kWarps * kRowsPerWarp;
    const dim3 gu_grid((inner + kInnerPerBlock - 1) / kInnerPerBlock, num_routes);
    const dim3 dn_grid((hidden + kHiddenPerBlock - 1) / kHiddenPerBlock, num_routes);
    if (symmetric) {
        ayaka::launch(int4_indexed_moe_gu_silu_kernel<ActT, true>, gu_grid, kWarps * 32, st,
            reinterpret_cast<const ActT*>(x), gate_up, reinterpret_cast<const ActT*>(gate_up_scale),
            nullptr, token_ids, slot_ids, reinterpret_cast<ActT*>(act_buf),
            xs0, gu_ws0, gu_ss0, 0, hidden, inner, group_size, zp_offset
        );
        ayaka::launch(int4_indexed_moe_down_kernel<ActT, true>, dn_grid, kWarps * 32, st,
            reinterpret_cast<const ActT*>(act_buf), down, reinterpret_cast<const ActT*>(down_scale),
            nullptr, slot_ids, reinterpret_cast<ActT*>(out),
            dn_ws0, dn_ss0, 0, hidden, inner, group_size, zp_offset
        );
    } else {
        ayaka::launch(int4_indexed_moe_gu_silu_kernel<ActT, false>, gu_grid, kWarps * 32, st,
            reinterpret_cast<const ActT*>(x), gate_up, reinterpret_cast<const ActT*>(gate_up_scale),
            gate_up_zp, token_ids, slot_ids, reinterpret_cast<ActT*>(act_buf),
            xs0, gu_ws0, gu_ss0, gu_zs0, hidden, inner, group_size, zp_offset
        );
        ayaka::launch(int4_indexed_moe_down_kernel<ActT, false>, dn_grid, kWarps * 32, st,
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
        group_size <= 0 || (group_size & 7) != 0 || (k_dim % group_size) != 0 || !aligned_to_16(x)) {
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
        (group_size & 31) != 0 || (hidden % group_size) != 0 || (inner % group_size) != 0 ||
        !aligned_to_16(x) || (xs0 & 7) != 0 || !aligned_to_16(act_buf)) {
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
