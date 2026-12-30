/*
 * Universal Multi-Precision Exact PrunedHead (v1 legacy BF16 argmax + v2 bit-planar 1+1+1+1
 * progressive cascade with b1 XOR+POPC Tensor Core scan, all 9 AyakaWeightFormat head formats,
 * and exact top_k <= 64).
 *
 * Mathematical guarantee (identical across all 9 formats & all 3 activation dtypes):
 *   w_v . h  =  mu . h  +  (coords_v * cscale_v) . (P^T h)  +  r_v . q  +  r_v . (P^T P h)
 *
 * The residual r_v is stored in 4 bit-planes (plane0=MSB/sign, plane1=b2, plane2=b1, plane3=LSB)
 * occupying the exact same 4 bits/elem as v1, while Pass 1 reads ONLY plane0 (1 bit/elem = 63.6 MB
 * for 248,320 x 2,048) + int8 coords (15.9 MB) + meta1 (4.0 MB) = 83.5 MB (~0.35 ms on NVIDIA L4!).
 * Subsequent passes read plane1, plane2, plane3, and finally exact native head weights ONLY for
 * surviving rows whose upper bound reaches the k-th exact seed logit.
 *
 * Exact q_int16 bit-planar representation (16 bit-planes = 2 b1 mma.m16n8k256.xor.popc calls):
 *   dot(2*b - 1, q_int16) = 32768 * D - popc(b) - sum_{j=0..7} 2^j popc(b ^ g_lo[j])
 *                                               - 256 * sum_{j=0..7} 2^j popc(b ^ g_hi[j])
 * with exact quantization residual |q - q_hat| <= (sqrt(D)/65534)|q| rigorously bounded in every pass.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#include <cuda_fp8.h>
#endif

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

namespace {

constexpr int32_t kProjectThreads = 256;
constexpr int32_t kScanWarps = 4;
constexpr int32_t kScanRows = 2;
constexpr int32_t kRowsPerScanBlock = kScanWarps * kScanRows;
constexpr int32_t kSeedBlocks = 64;
constexpr int32_t kExactThreads = 256;

// V2 constants
constexpr int32_t kV2Pass1Warps = 4;
constexpr int32_t kV2RowsPerWarpMma = 16;
constexpr int32_t kV2RowsPerBlockMma = kV2Pass1Warps * kV2RowsPerWarpMma;  // 64 rows/block
constexpr int32_t kV2SeedBlocks = 128;
constexpr int32_t kV2PersistentBlocks = 256;
constexpr int32_t kV2RefineWarps = 8;  // 256 threads/block
constexpr int32_t kV2MaxDimWords = 512;  // supports dim up to 16,384 in SMEM (4 KiB at dim=2048)

// ---------------------------------------------------------------------------
// Shared state structs
// ---------------------------------------------------------------------------

struct Shared {
    float mean_dot;
    float code_shift;
    float query_norm;
    float hidden_norm;
    int32_t best_exact;
    int32_t survivors;
    uint64_t winner;
};
static_assert(sizeof(Shared) <= AYAKA_PRUNED_HEAD_STATE_BYTES, "v1 state buffer too small");

struct SharedV2 {
    float mean_dot;          // [0] mu . h
    float q_scale;           // [1] max(|q|) / 32767.0f
    float q_hat_norm;        // [2] |q_hat| (16-bit quantized q)
    float hidden_norm;       // [3] |h|
    int32_t best_exact;      // [4] threshold exact logit (ordered)
    int32_t survivors;       // [5] Pass-4 exact rows read (matches v1 state[5] contract!)
    float q_dq_norm;         // [6] |q - q_hat|
    float query_norm;        // [7] |q|
    int32_t surv1_count;     // [8] Pass-1 survivors -> Pass 2
    int32_t surv2_count;     // [9] Pass-2 survivors -> Pass 3
    int32_t surv3_count;     // [10] Pass-3 survivors -> Pass 4
    int32_t surv4_count;     // [11] Pass-4 survivors -> Exact native verify
    int32_t beat_count;      // [12] Exact candidates >= k-th seed (for top_k > 1)
    int32_t _pad0;           // [13]
    uint64_t winner;         // [14..15] greedy winner key (k == 1)
    uint64_t topk_keys[AYAKA_PRUNED_HEAD_MAX_TOPK];  // [16..143] sorted descending seed/final top-k
};
static_assert(sizeof(SharedV2) <= AYAKA_PRUNED_HEAD_V2_STATE_BYTES, "v2 state buffer too small");

// ---------------------------------------------------------------------------
// Ordering & dtype-exact rounding helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ int32_t ordered(float value) {
    const int32_t bits = value == 0.0f ? 0 : __float_as_int(value);
    return bits >= 0 ? bits : static_cast<int32_t>(bits ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float from_ordered(int32_t key) {
    return __int_as_float(key >= 0 ? key : static_cast<int32_t>(key ^ 0x7FFFFFFF));
}

__device__ __forceinline__ float round_logit(float logit, int32_t out_dtype) {
    if (out_dtype == AYAKA_DTYPE_BF16) {
        return __bfloat162float(__float2bfloat16(logit));
    }
    if (out_dtype == AYAKA_DTYPE_FP16) {
        return __half2float(__float2half(logit));
    }
    return logit;
}

__device__ __forceinline__ uint64_t winner_key_dtype(float logit, int32_t row, int32_t out_dtype) {
    const float rounded = round_logit(logit, out_dtype);
    const uint32_t high = static_cast<uint32_t>(ordered(rounded)) ^ 0x80000000u;
    return (static_cast<uint64_t>(high) << 32) | static_cast<uint32_t>(~row);
}

__device__ __forceinline__ uint64_t winner_key(float logit, int32_t row) {
    return winner_key_dtype(logit, row, AYAKA_DTYPE_BF16);
}

__device__ __forceinline__ float key_to_logit(uint64_t key) {
    const uint32_t high = static_cast<uint32_t>(key >> 32) ^ 0x80000000u;
    return from_ordered(static_cast<int32_t>(high));
}

__device__ __forceinline__ int32_t key_to_row(uint64_t key) {
    return static_cast<int32_t>(~static_cast<uint32_t>(key));
}

__device__ __forceinline__ float rounding_edge_dtype(float logit, int32_t out_dtype) {
    if (!isfinite(logit)) {
        return logit;
    }
    if (out_dtype == AYAKA_DTYPE_BF16) {
        const float top = __bfloat162float(__float2bfloat16(logit));
        const float below = from_ordered(ordered(top) - 0x10000);
        return 0.5f * top + 0.5f * below;
    }
    if (out_dtype == AYAKA_DTYPE_FP16) {
        const __half h = __float2half(logit);
        const uint16_t bits = __half_as_ushort(h);
        const int32_t ord_h = (bits & 0x8000u) ? -static_cast<int32_t>(bits & 0x7FFFu)
                                               : static_cast<int32_t>(bits);
        const int32_t ord_prev = ord_h - 1;
        const uint16_t prev_bits = (ord_prev < 0)
            ? static_cast<uint16_t>(0x8000u | static_cast<uint16_t>(-ord_prev))
            : static_cast<uint16_t>(ord_prev);
        const float top = __half2float(h);
        const float below = __half2float(__ushort_as_half(prev_bits));
        return 0.5f * top + 0.5f * below;
    }
    // FP32: 4 ULPs margin covers FMA reassociation between dense GEMV and block_sum.
    return from_ordered(ordered(logit) - 4);
}

__device__ __forceinline__ float apply_softcap(float z, float softcap) {
    if (!(softcap > 0.0f)) {
        return z;
    }
    const double c = static_cast<double>(softcap);
    return static_cast<float>(tanh(static_cast<double>(z) / c) * c);
}

__device__ __forceinline__ float softcap_raw_edge(float v_k, float softcap, int32_t out_dtype) {
    if (!(softcap > 0.0f)) {
        return rounding_edge_dtype(v_k, out_dtype);
    }
    if (!isfinite(v_k)) {
        return v_k;
    }
    const double c = static_cast<double>(softcap);
    const float v_lo = nextafterf(nextafterf(v_k, -INFINITY), -INFINITY);
    if (v_lo <= -softcap) {
        return -INFINITY;
    }
    const double y = static_cast<double>(v_lo) / c;
    const double raw_lo = (y >= 1.0 - 1e-7) ? (7.8 * c) : (atanh(y) * c);
    const float edge = static_cast<float>(raw_lo) - 1e-3f * softcap;
    return rounding_edge_dtype(edge, AYAKA_DTYPE_FP32);
}

__device__ __forceinline__ float rounding_edge(float logit) {
    return rounding_edge_dtype(logit, AYAKA_DTYPE_BF16);
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xFFFFFFFFu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float block_sum(float value, float* scratch) {
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    value = warp_sum(value);
    if (lane == 0) {
        scratch[warp] = value;
    }
    __syncthreads();
    float total = 0.0f;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int32_t i = 0; i < kExactThreads / 32; ++i) {
            total += scratch[i];
        }
    }
    return total;
}

// ---------------------------------------------------------------------------
// Quantization decoders for Pass-4 multi-precision native verification
// ---------------------------------------------------------------------------

__device__ __forceinline__ float decode_e4m3(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if ((b & 0x7Fu) == 0x7Fu) {
        return 0.0f;
    }
    return __half2float(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3));
#else
    const uint32_t m = b & 0x7Fu;
    if (m == 0x7Fu) {
        return 0.0f;
    }
    const uint16_t h_bits = static_cast<uint16_t>(((b & 0x80u) << 8) | (m << 7));
    return __half2float(__ushort_as_half(h_bits)) * 256.0f;
#endif
}

__device__ __forceinline__ float decode_e2m1(uint32_t nibble) {
    const uint32_t mag2 = (0xC8643210u >> ((nibble & 7u) << 2)) & 0xFu;
    const float v = __uint2float_rn(mag2) * 0.5f;
    return __uint_as_float(__float_as_uint(v) | ((nibble & 8u) << 28));
}

__device__ __forceinline__ float decode_ue8m0(uint8_t sc) {
    if (sc == 0) {
        return ldexpf(1.0f, -127);
    }
    if (sc == 255) {
        return ldexpf(1.0f, 128);
    }
    return __uint_as_float(static_cast<uint32_t>(sc) << 23);
}

// Universal multi-precision exact native row dot product, returned on thread 0.
// Supports all 9 AyakaWeightFormat values & all 3 hidden dtypes (BF16/FP16/FP32).
__device__ __forceinline__ float exact_logit_fmt(
    const void* __restrict__ head,
    const void* __restrict__ head_scales,
    const uint8_t* __restrict__ head_zeros,
    const void* __restrict__ hidden,
    int32_t row,
    int32_t dim,
    int32_t weight_format,
    int32_t hidden_dtype,
    int32_t scale_dtype,
    int32_t group_size,
    int32_t zp_offset,
    float global_scale,
    float* scratch
) {
    float sum = 0.0f;
    if (weight_format == AYAKA_WFMT_BF16 && hidden_dtype == AYAKA_DTYPE_BF16) {
        const __nv_bfloat162* w = reinterpret_cast<const __nv_bfloat162*>(
            reinterpret_cast<const __nv_bfloat16*>(head) + static_cast<int64_t>(row) * dim);
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(hidden);
        for (int32_t k = threadIdx.x * 4; k < dim / 2; k += kExactThreads * 4) {
#pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const float2 a = __bfloat1622float2(w[k + i]);
                const float2 b = __bfloat1622float2(h[k + i]);
                sum = fmaf(a.x, b.x, sum);
                sum = fmaf(a.y, b.y, sum);
            }
        }
    } else if (weight_format == AYAKA_WFMT_FP16 && hidden_dtype == AYAKA_DTYPE_FP16) {
        const __half2* w = reinterpret_cast<const __half2*>(
            reinterpret_cast<const __half*>(head) + static_cast<int64_t>(row) * dim);
        const __half2* h = reinterpret_cast<const __half2*>(hidden);
        for (int32_t k = threadIdx.x * 4; k < dim / 2; k += kExactThreads * 4) {
#pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const float2 a = __half22float2(w[k + i]);
                const float2 b = __half22float2(h[k + i]);
                sum = fmaf(a.x, b.x, sum);
                sum = fmaf(a.y, b.y, sum);
            }
        }
    } else if (weight_format == AYAKA_WFMT_FP32) {
        const float* w = reinterpret_cast<const float*>(head) + static_cast<int64_t>(row) * dim;
        for (int32_t k = threadIdx.x; k < dim; k += kExactThreads) {
            sum = fmaf(w[k], ayaka::load_as_f32(hidden, k, hidden_dtype), sum);
        }
    } else if (weight_format == AYAKA_WFMT_BF16) {
        const __nv_bfloat16* w =
            reinterpret_cast<const __nv_bfloat16*>(head) + static_cast<int64_t>(row) * dim;
        for (int32_t k = threadIdx.x; k < dim; k += kExactThreads) {
            sum = fmaf(__bfloat162float(w[k]), ayaka::load_as_f32(hidden, k, hidden_dtype), sum);
        }
    } else if (weight_format == AYAKA_WFMT_FP16) {
        const __half* w =
            reinterpret_cast<const __half*>(head) + static_cast<int64_t>(row) * dim;
        for (int32_t k = threadIdx.x; k < dim; k += kExactThreads) {
            sum = fmaf(__half2float(w[k]), ayaka::load_as_f32(hidden, k, hidden_dtype), sum);
        }
    } else if (weight_format == AYAKA_WFMT_FP8_BLOCK128) {
        const uint8_t* w =
            reinterpret_cast<const uint8_t*>(head) + static_cast<int64_t>(row) * dim;
        const int32_t k_blks = (dim + 127) / 128;
        const int64_t sc_base = static_cast<int64_t>(row / 128) * k_blks;
        for (int32_t k = threadIdx.x; k < dim; k += kExactThreads) {
            const float sc = ayaka::load_as_f32(head_scales, sc_base + (k >> 7), scale_dtype);
            const float wv = decode_e4m3(w[k]) * sc;
            sum = fmaf(wv, ayaka::load_as_f32(hidden, k, hidden_dtype), sum);
        }
    } else if (weight_format == AYAKA_WFMT_FP8_CHANNEL) {
        const uint8_t* w =
            reinterpret_cast<const uint8_t*>(head) + static_cast<int64_t>(row) * dim;
        const float row_sc = ayaka::load_as_f32(head_scales, row, scale_dtype);
        for (int32_t k = threadIdx.x; k < dim; k += kExactThreads) {
            sum = fmaf(decode_e4m3(w[k]), ayaka::load_as_f32(hidden, k, hidden_dtype), sum);
        }
        sum *= row_sc;
    } else if (weight_format == AYAKA_WFMT_INT4_G128_SYM ||
               weight_format == AYAKA_WFMT_INT4_G128_ASYM) {
        const int32_t words_k = dim >> 3;
        const int32_t num_g = dim / group_size;
        const uint32_t* qw =
            reinterpret_cast<const uint32_t*>(head) + static_cast<int64_t>(row) * words_k;
        const int64_t s_base = static_cast<int64_t>(row) * num_g;
        const uint8_t* zp_row = (weight_format == AYAKA_WFMT_INT4_G128_ASYM)
            ? (head_zeros + s_base)
            : nullptr;
        for (int32_t widx = threadIdx.x; widx < words_k; widx += kExactThreads) {
            const int32_t k0 = widx << 3;
            const int32_t g = k0 / group_size;
            const float sc = ayaka::load_as_f32(head_scales, s_base + g, scale_dtype);
            const float zp = zp_row ? static_cast<float>(static_cast<int32_t>(zp_row[g]) + zp_offset)
                                    : 8.0f;
            const uint32_t word = qw[widx];
            float p = 0.0f;
#pragma unroll
            for (int32_t j = 0; j < 8; ++j) {
                const float q = static_cast<float>((word >> (j * 4)) & 0xFu) - zp;
                p = fmaf(q, ayaka::load_as_f32(hidden, k0 + j, hidden_dtype), p);
            }
            sum = fmaf(p, sc, sum);
        }
    } else if (weight_format == AYAKA_WFMT_MXFP4_BLK32) {
        const int32_t k_bytes = dim >> 1;
        const int32_t k_blks = dim >> 5;
        const uint8_t* bp =
            reinterpret_cast<const uint8_t*>(head) + static_cast<int64_t>(row) * k_bytes;
        const uint8_t* sp =
            reinterpret_cast<const uint8_t*>(head_scales) + static_cast<int64_t>(row) * k_blks;
        for (int32_t bi = threadIdx.x; bi < k_bytes; bi += kExactThreads) {
            const int32_t k0 = bi << 1;
            const float sc = decode_ue8m0(sp[k0 >> 5]);
            const uint8_t byte = bp[bi];
            const float h0 = ayaka::load_as_f32(hidden, k0, hidden_dtype);
            const float h1 = ayaka::load_as_f32(hidden, k0 + 1, hidden_dtype);
            sum = fmaf(decode_e2m1(byte & 0xFu) * sc, h0, sum);
            sum = fmaf(decode_e2m1(byte >> 4) * sc, h1, sum);
        }
    } else if (weight_format == AYAKA_WFMT_NVFP4_BLK16) {
        const int32_t k_bytes = dim >> 1;
        const int32_t k_blks = dim >> 4;
        const uint8_t* bp =
            reinterpret_cast<const uint8_t*>(head) + static_cast<int64_t>(row) * k_bytes;
        const uint8_t* sp =
            reinterpret_cast<const uint8_t*>(head_scales) + static_cast<int64_t>(row) * k_blks;
        for (int32_t bi = threadIdx.x; bi < k_bytes; bi += kExactThreads) {
            const int32_t k0 = bi << 1;
            const float sc = decode_e4m3(sp[k0 >> 4]);
            const uint8_t byte = bp[bi];
            const float h0 = ayaka::load_as_f32(hidden, k0, hidden_dtype);
            const float h1 = ayaka::load_as_f32(hidden, k0 + 1, hidden_dtype);
            sum = fmaf(decode_e2m1(byte & 0xFu) * sc, h0, sum);
            sum = fmaf(decode_e2m1(byte >> 4) * sc, h1, sum);
        }
        sum *= global_scale;
    }
    return block_sum(sum, scratch);
}

// ===========================================================================
// Legacy V1 BF16 kernels (preserved verbatim for backward compatibility)
// ===========================================================================

__device__ __forceinline__ float exact_logit(
    const __nv_bfloat16* __restrict__ head,
    const __nv_bfloat16* __restrict__ hidden,
    int32_t row,
    int32_t dim,
    float* scratch
) {
    return exact_logit_fmt(
        head, nullptr, nullptr, hidden, row, dim, AYAKA_WFMT_BF16, AYAKA_DTYPE_BF16,
        AYAKA_DTYPE_BF16, 0, 0, 1.0f, scratch
    );
}

__global__ void project_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const float* __restrict__ basis,
    float* __restrict__ projected,
    int32_t dim
) {
    __shared__ float scratch[kProjectThreads / 32];
    const float* direction = basis + static_cast<int64_t>(blockIdx.x) * dim;
    float sum = 0.0f;
    for (int32_t k = threadIdx.x; k < dim; k += kProjectThreads) {
        sum = fmaf(direction[k], __bfloat162float(hidden[k]), sum);
    }
    sum = block_sum(sum, scratch);
    if (threadIdx.x == 0) {
        projected[blockIdx.x] = sum;
    }
}

__global__ void residual_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const float* __restrict__ basis,
    const float* __restrict__ mean,
    const float* __restrict__ projected,
    float* __restrict__ query,
    Shared* __restrict__ state,
    int32_t dim,
    int32_t rank
) {
    __shared__ float scratch[kProjectThreads / 32];
    float mean_dot = 0.0f, sum = 0.0f, query_square = 0.0f, hidden_square = 0.0f;
    for (int32_t k = threadIdx.x; k < dim; k += kProjectThreads) {
        const float h = __bfloat162float(hidden[k]);
        float inside = 0.0f;
        for (int32_t r = 0; r < rank; ++r) {
            inside = fmaf(basis[static_cast<int64_t>(r) * dim + k], projected[r], inside);
        }
        const float q = h - inside;
        query[k] = q;
        mean_dot = fmaf(mean[k], h, mean_dot);
        sum += q;
        query_square = fmaf(q, q, query_square);
        hidden_square = fmaf(h, h, hidden_square);
    }
    mean_dot = block_sum(mean_dot, scratch);
    __syncthreads();
    sum = block_sum(sum, scratch);
    __syncthreads();
    query_square = block_sum(query_square, scratch);
    __syncthreads();
    hidden_square = block_sum(hidden_square, scratch);
    if (threadIdx.x == 0) {
        state->mean_dot = mean_dot;
        state->code_shift = (1.0f + 7.5f / 16.0f) * sum;
        const float lost = static_cast<float>(dim) * FLT_MIN;
        state->query_norm = sqrtf(query_square + lost);
        state->hidden_norm = sqrtf(hidden_square + lost);
        state->best_exact = INT32_MIN;
        state->survivors = 0;
        state->winner = 0;
    }
}

template <int J>
__device__ __forceinline__ float code_at(uint32_t word) {
    constexpr int32_t kShift = 19 - 4 * J;
    const uint32_t moved = kShift >= 0 ? word << (kShift & 31) : word >> ((-kShift) & 31);
    return __uint_as_float((moved & 0x00780000u) | 0x3F800000u);
}

__device__ __forceinline__ float dot_word(uint32_t word, const float4& a, const float4& b, float sum) {
    sum = fmaf(code_at<0>(word), a.x, sum);
    sum = fmaf(code_at<1>(word), a.y, sum);
    sum = fmaf(code_at<2>(word), a.z, sum);
    sum = fmaf(code_at<3>(word), a.w, sum);
    sum = fmaf(code_at<4>(word), b.x, sum);
    sum = fmaf(code_at<5>(word), b.y, sum);
    sum = fmaf(code_at<6>(word), b.z, sum);
    return fmaf(code_at<7>(word), b.w, sum);
}

__global__ void scan_kernel(
    const uint8_t* __restrict__ codes,
    const __half* __restrict__ coords,
    const float4* __restrict__ rows,
    const float* __restrict__ query,
    const float* __restrict__ projected,
    const Shared* __restrict__ state,
    float* __restrict__ upper,
    float* __restrict__ block_estimate,
    int32_t* __restrict__ block_row,
    int32_t vocab,
    int32_t dim,
    int32_t rank
) {
    __shared__ float s_estimate[kRowsPerScanBlock];
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t first = blockIdx.x * kRowsPerScanBlock;
    const int32_t row0 = first + warp * kScanRows;
    const int32_t row_bytes = dim / 2;

    float code_sum[kScanRows];
    float coord_sum[kScanRows];
#pragma unroll
    for (int32_t r = 0; r < kScanRows; ++r) {
        code_sum[r] = 0.0f;
        coord_sum[r] = 0.0f;
    }
    if (row0 < vocab) {
        for (int32_t k = lane * 32; k < dim; k += 1024) {
            uint4 word[kScanRows];
#pragma unroll
            for (int32_t r = 0; r < kScanRows; ++r) {
                const int32_t row = min(row0 + r, vocab - 1);
                word[r] = *reinterpret_cast<const uint4*>(
                    codes + static_cast<int64_t>(row) * row_bytes + k / 2
                );
            }
            const float4* q = reinterpret_cast<const float4*>(query + k);
            const float4 q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
#pragma unroll
            for (int32_t r = 0; r < kScanRows; ++r) {
                code_sum[r] = dot_word(word[r].x, q0, q1, code_sum[r]);
                code_sum[r] = dot_word(word[r].y, q2, q3, code_sum[r]);
            }
            const float4 q4 = q[4], q5 = q[5], q6 = q[6], q7 = q[7];
#pragma unroll
            for (int32_t r = 0; r < kScanRows; ++r) {
                code_sum[r] = dot_word(word[r].z, q4, q5, code_sum[r]);
                code_sum[r] = dot_word(word[r].w, q6, q7, code_sum[r]);
            }
        }
        for (int32_t k = lane * 2; k < rank; k += 64) {
            const float2 p = *reinterpret_cast<const float2*>(projected + k);
#pragma unroll
            for (int32_t r = 0; r < kScanRows; ++r) {
                const int32_t row = min(row0 + r, vocab - 1);
                const float2 c = __half22float2(*reinterpret_cast<const __half2*>(
                    coords + static_cast<int64_t>(row) * rank + k
                ));
                coord_sum[r] = fmaf(c.x, p.x, coord_sum[r]);
                coord_sum[r] = fmaf(c.y, p.y, coord_sum[r]);
            }
        }
    }
#pragma unroll
    for (int32_t r = 0; r < kScanRows; ++r) {
        const float code_total = warp_sum(code_sum[r]);
        const float coord_total = warp_sum(coord_sum[r]);
        if (lane == 0) {
            const int32_t row = row0 + r;
            float estimate = -INFINITY;
            if (row < vocab) {
                const float4 of_row = rows[row];
                estimate = state->mean_dot + coord_total + of_row.x * (code_total - state->code_shift);
                upper[row] = estimate + of_row.y * state->query_norm + of_row.z * state->hidden_norm;
            }
            s_estimate[warp * kScanRows + r] = estimate;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t best = 0;
#pragma unroll
        for (int32_t i = 1; i < kRowsPerScanBlock; ++i) {
            if (s_estimate[i] > s_estimate[best]) {
                best = i;
            }
        }
        block_estimate[blockIdx.x] = s_estimate[best];
        block_row[blockIdx.x] = first + best;
    }
}

__global__ void seed_kernel(
    const __nv_bfloat16* __restrict__ head,
    const __nv_bfloat16* __restrict__ hidden,
    const float* __restrict__ block_estimate,
    const int32_t* __restrict__ block_row,
    Shared* __restrict__ state,
    int32_t scan_blocks,
    int32_t dim
) {
    __shared__ float scratch[kExactThreads / 32];
    __shared__ float s_value[kExactThreads / 32];
    __shared__ int32_t s_index[kExactThreads / 32];
    __shared__ int32_t s_row;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    float best = -INFINITY;
    int32_t index = -1;
    for (int32_t i = blockIdx.x + threadIdx.x * kSeedBlocks; i < scan_blocks;
         i += kExactThreads * kSeedBlocks) {
        if (block_estimate[i] > best) {
            best = block_estimate[i];
            index = i;
        }
    }
#pragma unroll
    for (int32_t mask = 16; mask > 0; mask >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
        const int32_t other_index = __shfl_xor_sync(0xFFFFFFFFu, index, mask);
        if (other > best) {
            best = other;
            index = other_index;
        }
    }
    if (lane == 0) {
        s_value[warp] = best;
        s_index[warp] = index;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int32_t i = 0; i < kExactThreads / 32; ++i) {
            if (s_value[i] > best) {
                best = s_value[i];
                index = s_index[i];
            }
        }
        s_row = index < 0 ? -1 : block_row[index];
    }
    __syncthreads();
    const int32_t row = s_row;
    if (row < 0) {
        return;
    }
    const float logit = exact_logit(head, hidden, row, dim, scratch);
    if (threadIdx.x == 0 && logit == logit) {
        atomicMax(&state->best_exact, ordered(logit));
        atomicMax(reinterpret_cast<unsigned long long*>(&state->winner),
                  static_cast<unsigned long long>(winner_key(logit, row)));
    }
}

__global__ void verify_kernel(
    const __nv_bfloat16* __restrict__ head,
    const __nv_bfloat16* __restrict__ hidden,
    const float* __restrict__ upper,
    Shared* __restrict__ state,
    int32_t vocab,
    int32_t dim
) {
    __shared__ float scratch[kExactThreads / 32];
    __shared__ int32_t s_rows[kExactThreads];
    __shared__ int32_t s_count;
    const int32_t first = blockIdx.x * kExactThreads;
    if (threadIdx.x == 0) {
        s_count = 0;
    }
    __syncthreads();
    const int32_t mine = first + threadIdx.x;
    if (mine < vocab && !(upper[mine] < rounding_edge(from_ordered(state->best_exact)))) {
        s_rows[atomicAdd(&s_count, 1)] = mine;
    }
    __syncthreads();
    const int32_t count = s_count;
    if (count == 0) {
        return;
    }
    uint64_t winner = 0;
    for (int32_t i = 0; i < count; ++i) {
        const int32_t row = s_rows[i];
        const float logit = exact_logit(head, hidden, row, dim, scratch);
        if (threadIdx.x == 0 && logit == logit) {
            const uint64_t key = winner_key(logit, row);
            winner = key > winner ? key : winner;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(&state->survivors, count);
        atomicMax(reinterpret_cast<unsigned long long*>(&state->winner),
                  static_cast<unsigned long long>(winner));
    }
}

__global__ void token_kernel(const Shared* __restrict__ state, int64_t* __restrict__ out) {
    *out = state->winner == 0 ? 0 : static_cast<int64_t>(~static_cast<uint32_t>(state->winner));
}

// ===========================================================================
// V2 Universal Multi-Precision Bit-Planar Cascade Kernels
// ===========================================================================

__global__ void project_v2_kernel(
    const void* __restrict__ hidden,
    const float* __restrict__ basis,
    float* __restrict__ projected,
    int32_t dim,
    int32_t hidden_dtype
) {
    __shared__ float scratch[kProjectThreads / 32];
    const float* direction = basis + static_cast<int64_t>(blockIdx.x) * dim;
    float sum = 0.0f;
    for (int32_t k = threadIdx.x; k < dim; k += kProjectThreads) {
        sum = fmaf(direction[k], ayaka::load_as_f32(hidden, k, hidden_dtype), sum);
    }
    sum = block_sum(sum, scratch);
    if (threadIdx.x == 0) {
        projected[blockIdx.x] = sum;
    }
}

// Step 0b: Multi-block parallel residual computation q = h - P(P^T h) + partial reductions + qmax.
// 8 blocks read basis [rank, dim] in parallel across 8 SMs (~5 us vs 32 us on 1 SM!).
__global__ void residual_compute_v2_kernel(
    const void* __restrict__ hidden,
    const float* __restrict__ basis,
    const float* __restrict__ mean,
    const float* __restrict__ projected,
    float* __restrict__ query,
    float* __restrict__ partial_buf,  // [num_blocks * 4]: mean_dot, q_sq, h_sq, q_max
    int32_t dim,
    int32_t rank,
    int32_t hidden_dtype
) {
    __shared__ float scratch[kProjectThreads / 32];
    __shared__ float s_proj[256];
    for (int32_t r = threadIdx.x; r < rank && r < 256; r += kProjectThreads) {
        s_proj[r] = projected[r];
    }
    __syncthreads();

    float mean_dot = 0.0f, query_sq = 0.0f, hidden_sq = 0.0f, local_max = 0.0f;
    const int32_t stride = gridDim.x * kProjectThreads;
    for (int32_t k = blockIdx.x * kProjectThreads + threadIdx.x; k < dim; k += stride) {
        const float h = ayaka::load_as_f32(hidden, k, hidden_dtype);
        float inside = 0.0f;
        for (int32_t r = 0; r < rank; ++r) {
            const float pr = (r < 256) ? s_proj[r] : projected[r];
            inside = fmaf(basis[static_cast<int64_t>(r) * dim + k], pr, inside);
        }
        const float q = h - inside;
        query[k] = q;
        mean_dot = fmaf(mean[k], h, mean_dot);
        query_sq = fmaf(q, q, query_sq);
        hidden_sq = fmaf(h, h, hidden_sq);
        local_max = fmaxf(local_max, fabsf(q));
    }

    mean_dot = block_sum(mean_dot, scratch);
    __syncthreads();
    query_sq = block_sum(query_sq, scratch);
    __syncthreads();
    hidden_sq = block_sum(hidden_sq, scratch);
    __syncthreads();

    float wm = local_max;
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        wm = fmaxf(wm, __shfl_down_sync(0xFFFFFFFFu, wm, off));
    }
    if ((threadIdx.x & 31) == 0) {
        scratch[threadIdx.x >> 5] = wm;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
#pragma unroll
        for (int32_t i = 0; i < kProjectThreads / 32; ++i) {
            m = fmaxf(m, scratch[i]);
        }
        partial_buf[blockIdx.x * 4 + 0] = mean_dot;
        partial_buf[blockIdx.x * 4 + 1] = query_sq;
        partial_buf[blockIdx.x * 4 + 2] = hidden_sq;
        partial_buf[blockIdx.x * 4 + 3] = m;
    }
}

// Step 0c: Reduce 8 partial blocks, pack 16 bit-planes of q_int16, and initialize SharedV2 (~3 us!).
__global__ void residual_quant_v2_kernel(
    const float* __restrict__ query,
    const float* __restrict__ partial_buf,
    uint32_t* __restrict__ q_bp_lo,
    uint32_t* __restrict__ q_bp_hi,
    SharedV2* __restrict__ state,
    int32_t dim,
    int32_t num_partial
) {
    __shared__ float scratch[kProjectThreads / 32];
    __shared__ float s_mean_dot;
    __shared__ float s_q_sq;
    __shared__ float s_h_sq;
    __shared__ float s_qmax;
    if (threadIdx.x == 0) {
        float md = 0.0f, qs = 0.0f, hs = 0.0f, qm = 0.0f;
        for (int32_t i = 0; i < num_partial; ++i) {
            md += partial_buf[i * 4 + 0];
            qs += partial_buf[i * 4 + 1];
            hs += partial_buf[i * 4 + 2];
            qm = fmaxf(qm, partial_buf[i * 4 + 3]);
        }
        s_mean_dot = md;
        s_q_sq = qs;
        s_h_sq = hs;
        s_qmax = qm;
    }
    __syncthreads();

    const int32_t words = dim >> 5;
    const float qmax = s_qmax;
    const bool valid_scale = (qmax > 0.0f) && isfinite(qmax);
    const float q_scale = valid_scale ? (qmax / 32767.0f) : 0.0f;
    const float inv_q_scale = valid_scale ? (32767.0f / qmax) : 0.0f;

    float qhat_sq = 0.0f, dq_sq = 0.0f;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t num_warps = kProjectThreads >> 5;
    for (int32_t w = warp; w < words; w += num_warps) {
        const float qv = query[(w << 5) + lane];
        int32_t qi = 0;
        if (valid_scale) {
            qi = __float2int_rn(qv * inv_q_scale);
            qi = max(-32767, min(32767, qi));
        }
        const float qh = static_cast<float>(qi) * q_scale;
        const float dq = qv - qh;
        qhat_sq = fmaf(qh, qh, qhat_sq);
        dq_sq = fmaf(dq, dq, dq_sq);
        const uint32_t u = static_cast<uint32_t>(qi + 32768);
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
            const uint32_t mask_lo = __ballot_sync(0xFFFFFFFFu, (u >> j) & 1u);
            const uint32_t mask_hi = __ballot_sync(0xFFFFFFFFu, (u >> (j + 8)) & 1u);
            if (lane == 0) {
                q_bp_lo[j * words + w] = mask_lo;
                q_bp_hi[j * words + w] = mask_hi;
            }
        }
    }

    qhat_sq = block_sum(qhat_sq, scratch);
    __syncthreads();
    dq_sq = block_sum(dq_sq, scratch);

    if (threadIdx.x == 0) {
        const float lost = static_cast<float>(dim) * FLT_MIN;
        const float q_norm = sqrtf(s_q_sq + lost);
        const float qh_norm = valid_scale ? sqrtf(qhat_sq + lost) : q_norm;
        state->mean_dot = s_mean_dot;
        state->q_scale = q_scale;
        state->query_norm = q_norm;
        state->hidden_norm = sqrtf(s_h_sq + lost);
        state->q_hat_norm = fmaxf(qh_norm, q_norm);
        state->q_dq_norm = valid_scale ? sqrtf(dq_sq + lost) : q_norm;
        state->best_exact = INT32_MIN;
        state->survivors = 0;
        state->surv1_count = 0;
        state->surv2_count = 0;
        state->surv3_count = 0;
        state->surv4_count = 0;
        state->beat_count = 0;
        state->winner = 0;
        for (int32_t i = 0; i < AYAKA_PRUNED_HEAD_MAX_TOPK; ++i) {
            state->topk_keys[i] = 0;
        }
    }
}

// Warp-level exact 1-bit dot product against conflict-free transposed q_int16 bit-planes in SMEM.
// s_q_lo / s_q_hi have stride = words + 1 (odd stride eliminates 8-way SMEM bank conflicts).
__device__ __forceinline__ float warp_bitplane_dot_smem(
    const uint32_t* __restrict__ b_row,
    const uint32_t* __restrict__ s_q_lo,
    const uint32_t* __restrict__ s_q_hi,
    int32_t words,
    int32_t q_stride,
    int32_t dim,
    float q_scale
) {
    const int32_t lane = threadIdx.x & 31;
    int32_t pop_b = 0;
    int32_t sum_lo = 0;
    int32_t sum_hi = 0;
    for (int32_t w = lane; w < words; w += 32) {
        const uint32_t bw = b_row[w];
        pop_b += __popc(bw);
        int32_t lo_w = 0;
        int32_t hi_w = 0;
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
            lo_w += __popc(bw ^ s_q_lo[j * q_stride + w]) << j;
            hi_w += __popc(bw ^ s_q_hi[j * q_stride + w]) << j;
        }
        sum_lo += lo_w;
        sum_hi += hi_w;
    }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        pop_b += __shfl_down_sync(0xFFFFFFFFu, pop_b, off);
        sum_lo += __shfl_down_sync(0xFFFFFFFFu, sum_lo, off);
        sum_hi += __shfl_down_sync(0xFFFFFFFFu, sum_hi, off);
    }
    const int32_t dot_i32 = 32768 * dim - pop_b - sum_lo - (sum_hi << 8);
    return static_cast<float>(dot_i32) * q_scale;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1000)
__device__ __forceinline__ void mma_b1_xor_popc_m16n8k256(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Pass 1 (MMA fast path): scans lane-swizzled plane0_tiled [ceil(V/16), dim/256, 32, 4] uint32
// (1 coalesced uint4 LDG.E.128 per k-tile!) + coords_i8 [V, rank] + meta1 [V, 4].
__global__ void pass1_plane0_mma_kernel(
    const uint32_t* __restrict__ plane0_tiled,
    const int8_t* __restrict__ coords,
    const float4* __restrict__ meta1,
    const float* __restrict__ projected,
    const uint32_t* __restrict__ q_bp_lo,
    const uint32_t* __restrict__ q_bp_hi,
    const SharedV2* __restrict__ state,
    float* __restrict__ base_buf,
    float* __restrict__ d0_buf,
    float* __restrict__ upper1,
    float* __restrict__ block_est,
    int32_t* __restrict__ block_row,
    int32_t vocab,
    int32_t dim,
    int32_t rank
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1000)
    extern __shared__ uint32_t smem_raw[];
    const int32_t words = dim >> 5;
    const int32_t k_tiles = dim >> 8;
    // Pack q_bp directly into lane-swizzled uint4 [k_tiles][32] = 1 conflict-free LDS.128 per kt!
    uint4* s_q_u4 = reinterpret_cast<uint4*>(smem_raw);  // k_tiles * 32 uint4 (16 * words u32)
    float* s_proj = reinterpret_cast<float*>(s_q_u4 + k_tiles * 32);
    float* s_best_est = s_proj + rank;
    int32_t* s_best_row = reinterpret_cast<int32_t*>(s_best_est + kV2Pass1Warps);

    const int32_t total_lanes = k_tiles * 32;
    for (int32_t idx = threadIdx.x; idx < total_lanes; idx += blockDim.x) {
        const int32_t kt = idx >> 5;
        const int32_t ln = idx & 31;
        const int32_t lg = ln >> 2;
        const int32_t lt = ln & 3;
        const int32_t kw = kt * 8;
        s_q_u4[idx] = make_uint4(
            q_bp_lo[lg * words + kw + lt],
            q_bp_lo[lg * words + kw + 4 + lt],
            q_bp_hi[lg * words + kw + lt],
            q_bp_hi[lg * words + kw + 4 + lt]
        );
    }
    for (int32_t i = threadIdx.x; i < rank; i += blockDim.x) {
        s_proj[i] = projected[i];
    }
    __syncthreads();

    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t g = lane >> 2;  // 0..7
    const int32_t t = lane & 3;   // 0..3

    const int32_t tile16 = blockIdx.x * kV2Pass1Warps + warp;
    const int32_t row_base = tile16 * 16;

    float warp_best_est = -INFINITY;
    int32_t warp_best_row = -1;

    if (row_base < vocab) {
        int32_t dlo0 = 0, dlo1 = 0, dlo2 = 0, dlo3 = 0;
        int32_t dhi0 = 0, dhi1 = 0, dhi2 = 0, dhi3 = 0;
        int32_t pop0 = 0, pop1 = 0;

        // plane0_tiled: [tile16][kt][32] uint4 -> 1 coalesced 128-bit load per kt!
        const uint4* tile_u4 = reinterpret_cast<const uint4*>(plane0_tiled)
            + static_cast<int64_t>(tile16) * (static_cast<int64_t>(k_tiles) * 32);
        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            const uint4 a = tile_u4[kt * 32 + lane];
            const uint4 b = s_q_u4[kt * 32 + lane];
            pop0 += __popc(a.x) + __popc(a.z);
            pop1 += __popc(a.y) + __popc(a.w);
            mma_b1_xor_popc_m16n8k256(dlo0, dlo1, dlo2, dlo3, a.x, a.y, a.z, a.w, b.x, b.y);
            mma_b1_xor_popc_m16n8k256(dhi0, dhi1, dhi2, dhi3, a.x, a.y, a.z, a.w, b.z, b.w);
        }

        // Reduce 8 bit-planes + popc across the 4 lanes in each group (t = 0..3).
        const int32_t sh_e = 2 * t;
        const int32_t sh_o = 2 * t + 1;
        int32_t lo_r0 = (dlo0 << sh_e) + (dlo1 << sh_o);
        int32_t hi_r0 = (dhi0 << sh_e) + (dhi1 << sh_o);
        int32_t lo_r1 = (dlo2 << sh_e) + (dlo3 << sh_o);
        int32_t hi_r1 = (dhi2 << sh_e) + (dhi3 << sh_o);

        // Coords dot product for rows r0 = row_base + g and r1 = row_base + g + 8
        const int32_t r0 = row_base + g;
        const int32_t r1 = row_base + g + 8;
        float c0 = 0.0f, c1 = 0.0f;
        if (r0 < vocab) {
            const int8_t* cp0 = coords + static_cast<int64_t>(r0) * rank;
            for (int32_t k = t * 16; k < rank; k += 64) {
                const uint4 raw = *reinterpret_cast<const uint4*>(cp0 + k);
                const int8_t* p = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
                for (int32_t i = 0; i < 16; ++i) {
                    c0 = fmaf(static_cast<float>(p[i]), s_proj[k + i], c0);
                }
            }
        }
        if (r1 < vocab) {
            const int8_t* cp1 = coords + static_cast<int64_t>(r1) * rank;
            for (int32_t k = t * 16; k < rank; k += 64) {
                const uint4 raw = *reinterpret_cast<const uint4*>(cp1 + k);
                const int8_t* p = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
                for (int32_t i = 0; i < 16; ++i) {
                    c1 = fmaf(static_cast<float>(p[i]), s_proj[k + i], c1);
                }
            }
        }

#pragma unroll
        for (int32_t mask = 2; mask >= 1; mask >>= 1) {
            pop0 += __shfl_xor_sync(0xFFFFFFFFu, pop0, mask);
            pop1 += __shfl_xor_sync(0xFFFFFFFFu, pop1, mask);
            lo_r0 += __shfl_xor_sync(0xFFFFFFFFu, lo_r0, mask);
            hi_r0 += __shfl_xor_sync(0xFFFFFFFFu, hi_r0, mask);
            lo_r1 += __shfl_xor_sync(0xFFFFFFFFu, lo_r1, mask);
            hi_r1 += __shfl_xor_sync(0xFFFFFFFFu, hi_r1, mask);
            c0 += __shfl_xor_sync(0xFFFFFFFFu, c0, mask);
            c1 += __shfl_xor_sync(0xFFFFFFFFu, c1, mask);
        }

        const float mean_dot = state->mean_dot;
        const float q_scale = state->q_scale;
        const float q_hat_norm = state->q_hat_norm;
        const float h_norm = state->hidden_norm;

        if (t == 0) {
            if (r0 < vocab) {
                const float4 m = meta1[r0];  // coord_scale, s1, rad1_eff, slack
                const float base = mean_dot + m.x * c0;
                const float d0 = static_cast<float>(32768 * dim - pop0 - lo_r0 - (hi_r0 << 8)) * q_scale;
                const float est1 = base + m.y * d0;
                base_buf[r0] = base;
                d0_buf[r0] = d0;
                upper1[r0] = est1 + m.z * q_hat_norm + m.w * h_norm;
                warp_best_est = est1;
                warp_best_row = r0;
            }
            if (r1 < vocab) {
                const float4 m = meta1[r1];
                const float base = mean_dot + m.x * c1;
                const float d0 = static_cast<float>(32768 * dim - pop1 - lo_r1 - (hi_r1 << 8)) * q_scale;
                const float est1 = base + m.y * d0;
                base_buf[r1] = base;
                d0_buf[r1] = d0;
                upper1[r1] = est1 + m.z * q_hat_norm + m.w * h_norm;
                if (est1 > warp_best_est) {
                    warp_best_est = est1;
                    warp_best_row = r1;
                }
            }
        }
    }

    // Reduce best estimate across all 32 lanes of the warp (only t==0 had values; others have -INF)
#pragma unroll
    for (int32_t mask = 16; mask >= 4; mask >>= 1) {
        const float oe = __shfl_xor_sync(0xFFFFFFFFu, warp_best_est, mask);
        const int32_t orow = __shfl_xor_sync(0xFFFFFFFFu, warp_best_row, mask);
        if (oe > warp_best_est) {
            warp_best_est = oe;
            warp_best_row = orow;
        }
    }
    if (lane == 0) {
        s_best_est[warp] = warp_best_est;
        s_best_row[warp] = warp_best_row;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float be = s_best_est[0];
        int32_t br = s_best_row[0];
#pragma unroll
        for (int32_t i = 1; i < kV2Pass1Warps; ++i) {
            if (s_best_est[i] > be) {
                be = s_best_est[i];
                br = s_best_row[i];
            }
        }
        block_est[blockIdx.x] = be;
        block_row[blockIdx.x] = br;
    }
#endif
}

// Pass 1 (portable warp-popc fallback for dim % 256 != 0, sm < 80, or sm >= 100):
// Reads plane0 row-major [V, dim/32] + coords_i8 + meta1.
__global__ void pass1_plane0_popc_kernel(
    const uint32_t* __restrict__ plane0,
    const int8_t* __restrict__ coords,
    const float4* __restrict__ meta1,
    const float* __restrict__ projected,
    const uint32_t* __restrict__ q_bp_lo,
    const uint32_t* __restrict__ q_bp_hi,
    const SharedV2* __restrict__ state,
    float* __restrict__ base_buf,
    float* __restrict__ d0_buf,
    float* __restrict__ upper1,
    float* __restrict__ block_est,
    int32_t* __restrict__ block_row,
    int32_t vocab,
    int32_t dim,
    int32_t rank
) {
    extern __shared__ uint32_t smem_raw[];
    const int32_t words = dim >> 5;
    const int32_t q_stride = words + 1;
    uint32_t* s_q_lo = smem_raw;
    uint32_t* s_q_hi = s_q_lo + 8 * q_stride;
    float* s_proj = reinterpret_cast<float*>(s_q_hi + 8 * q_stride);
    float* s_best_est = s_proj + rank;
    int32_t* s_best_row = reinterpret_cast<int32_t*>(s_best_est + kV2Pass1Warps);

    for (int32_t i = threadIdx.x; i < 8 * words; i += blockDim.x) {
        const int32_t j = i / words;
        const int32_t w = i - j * words;
        s_q_lo[j * q_stride + w] = q_bp_lo[i];
        s_q_hi[j * q_stride + w] = q_bp_hi[i];
    }
    for (int32_t i = threadIdx.x; i < rank; i += blockDim.x) {
        s_proj[i] = projected[i];
    }
    __syncthreads();

    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row_base = (blockIdx.x * kV2Pass1Warps + warp) * kV2RowsPerWarpMma;
    const float mean_dot = state->mean_dot;
    const float q_scale = state->q_scale;
    const float q_hat_norm = state->q_hat_norm;
    const float h_norm = state->hidden_norm;

    float best_e = -INFINITY;
    int32_t best_r = -1;
    for (int32_t r = 0; r < kV2RowsPerWarpMma; ++r) {
        const int32_t row = row_base + r;
        if (row >= vocab) {
            break;
        }
        const float d0 = warp_bitplane_dot_smem(
            plane0 + static_cast<int64_t>(row) * words, s_q_lo, s_q_hi, words, q_stride, dim, q_scale);
        float c_sum = 0.0f;
        const int8_t* cp = coords + static_cast<int64_t>(row) * rank;
        for (int32_t k = lane; k < rank; k += 32) {
            c_sum = fmaf(static_cast<float>(cp[k]), s_proj[k], c_sum);
        }
        c_sum = warp_sum(c_sum);
        if (lane == 0) {
            const float4 m = meta1[row];
            const float base = mean_dot + m.x * c_sum;
            const float est1 = base + m.y * d0;
            base_buf[row] = base;
            d0_buf[row] = d0;
            upper1[row] = est1 + m.z * q_hat_norm + m.w * h_norm;
            if (est1 > best_e) {
                best_e = est1;
                best_r = row;
            }
        }
    }
    if (lane == 0) {
        s_best_est[warp] = best_e;
        s_best_row[warp] = best_r;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float be = s_best_est[0];
        int32_t br = s_best_row[0];
#pragma unroll
        for (int32_t i = 1; i < kV2Pass1Warps; ++i) {
            if (s_best_est[i] > be) {
                be = s_best_est[i];
                br = s_best_row[i];
            }
        }
        block_est[blockIdx.x] = be;
        block_row[blockIdx.x] = br;
    }
}

// Step 2a: kV2SeedBlocks (128) blocks pick 128 seed rows & evaluate exact native logits.
// For top_k == 1, updates state->best_exact and state->winner directly via lock-free atomicMax!
__global__ void seed_eval_v2_kernel(
    const void* __restrict__ head,
    const void* __restrict__ head_scales,
    const uint8_t* __restrict__ head_zeros,
    const void* __restrict__ hidden,
    const float* __restrict__ block_est,
    const int32_t* __restrict__ block_row,
    uint64_t* __restrict__ seed_keys,
    float* __restrict__ seed_logits,
    SharedV2* __restrict__ state,
    int32_t scan_blocks,
    int32_t dim,
    int32_t top_k,
    int32_t weight_format,
    int32_t hidden_dtype,
    int32_t scale_dtype,
    int32_t group_size,
    int32_t zp_offset,
    float global_scale,
    float logit_softcap
) {
    __shared__ float scratch[kExactThreads / 32];
    __shared__ float s_val[kExactThreads / 32];
    __shared__ int32_t s_idx[kExactThreads / 32];
    __shared__ int32_t s_row;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;

    float best = -INFINITY;
    int32_t index = -1;
    for (int32_t i = blockIdx.x + threadIdx.x * kV2SeedBlocks; i < scan_blocks;
         i += kExactThreads * kV2SeedBlocks) {
        const float e = block_est[i];
        if (e > best) {
            best = e;
            index = i;
        }
    }
#pragma unroll
    for (int32_t mask = 16; mask > 0; mask >>= 1) {
        const float oe = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, index, mask);
        if (oe > best) {
            best = oe;
            index = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best;
        s_idx[warp] = index;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int32_t i = 0; i < kExactThreads / 32; ++i) {
            if (s_val[i] > best) {
                best = s_val[i];
                index = s_idx[i];
            }
        }
        s_row = index < 0 ? -1 : block_row[index];
    }
    __syncthreads();
    const int32_t row = s_row;
    if (row < 0) {
        if (threadIdx.x == 0 && top_k > 1) {
            seed_keys[blockIdx.x] = 0;
            seed_logits[blockIdx.x] = -INFINITY;
        }
        return;
    }
    const float raw_logit = exact_logit_fmt(
        head, head_scales, head_zeros, hidden, row, dim,
        weight_format, hidden_dtype, scale_dtype, group_size, zp_offset, global_scale, scratch);
    const float logit = apply_softcap(raw_logit, logit_softcap);
    const int32_t cmp_dtype = (logit_softcap > 0.0f) ? AYAKA_DTYPE_FP32 : hidden_dtype;
    if (threadIdx.x == 0) {
        if (logit == logit) {
            const uint64_t key = winner_key_dtype(logit, row, cmp_dtype);
            if (top_k == 1) {
                atomicMax(&state->best_exact, ordered(logit));
                atomicMax(reinterpret_cast<unsigned long long*>(&state->winner),
                          static_cast<unsigned long long>(key));
            } else {
                seed_keys[blockIdx.x] = key;
                seed_logits[blockIdx.x] = logit;
            }
        } else if (top_k > 1) {
            seed_keys[blockIdx.x] = 0;
            seed_logits[blockIdx.x] = -INFINITY;
        }
    }
}

// Step 2b (ONLY for top_k > 1): 128-thread parallel SMEM bitonic sort (~3 us vs 343 us!).
__global__ void seed_sort_v2_kernel(
    const uint64_t* __restrict__ seed_keys,
    const float* __restrict__ seed_logits,
    SharedV2* __restrict__ state,
    int32_t top_k
) {
    __shared__ uint64_t s_k[kV2SeedBlocks];
    __shared__ float s_l[kV2SeedBlocks];
    const int32_t tid = threadIdx.x;
    s_k[tid] = seed_keys[tid];
    s_l[tid] = seed_logits[tid];
    __syncthreads();

    // Parallel bitonic sort descending on 128 elements (log2(128)=7 stages, 28 steps -> ~3 us!)
    for (int32_t k = 2; k <= kV2SeedBlocks; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            const int32_t ixj = tid ^ j;
            if (ixj > tid) {
                const bool desc = (tid & k) == 0;
                const uint64_t ka = s_k[tid];
                const uint64_t kb = s_k[ixj];
                if ((desc && ka < kb) || (!desc && ka > kb)) {
                    s_k[tid] = kb;
                    s_k[ixj] = ka;
                    const float la = s_l[tid];
                    s_l[tid] = s_l[ixj];
                    s_l[ixj] = la;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        // Compact unique rows in sorted descending order (duplicate keys are adjacent!).
        int32_t keep = 0;
        int32_t prev_row = -1;
        float kth_logit = -INFINITY;
        for (int32_t i = 0; i < kV2SeedBlocks && keep < top_k; ++i) {
            const uint64_t key = s_k[i];
            if (key == 0) {
                break;
            }
            const int32_t r = key_to_row(key);
            if (keep > 0 && r == prev_row) {
                continue;
            }
            state->topk_keys[keep] = key;
            kth_logit = s_l[i];
            prev_row = r;
            ++keep;
        }
        if (keep > 0) {
            state->winner = state->topk_keys[0];
        }
        state->best_exact = (keep >= top_k) ? ordered(kth_logit) : ordered(-INFINITY);
    }
}

// Step 3: compact Pass-1 survivors from upper1[0..vocab-1] (also writes 31 KiB active bitmask
// so dense-survivor Stage 2+3 can scan in 100% sequential row order with zero scrambled reads!).
__global__ void filter_pass1_v2_kernel(
    const float* __restrict__ upper1,
    const SharedV2* __restrict__ state,
    int32_t* __restrict__ surv1,
    uint32_t* __restrict__ active_mask,
    int32_t* __restrict__ surv1_count,
    int32_t vocab,
    int32_t hidden_dtype,
    float logit_softcap
) {
    const float edge = softcap_raw_edge(from_ordered(state->best_exact), logit_softcap, hidden_dtype);
    const int32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    const bool keep = (row < vocab) && !(upper1[row] < edge);
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, keep);
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp_word = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (lane == 0 && (warp_word << 5) < vocab) {
        active_mask[warp_word] = ballot;
    }
    if (ballot == 0u) {
        return;
    }
    int32_t base = 0;
    if (lane == 0) {
        base = atomicAdd(surv1_count, __popc(ballot));
    }
    base = __shfl_sync(0xFFFFFFFFu, base, 0);
    if (keep) {
        const uint32_t pre_mask = (1u << lane) - 1u;
        surv1[base + __popc(ballot & pre_mask)] = row;
    }
}

// Step 4a-fused: When Pass-1 leaves >= 25% survivors (e.g. tied-embedding models), scan plane1 +
// plane2 TOGETHER in strict sequential row order using active_mask (zero scrambled reads, skips
// d1_buf/surv_b traffic, and prunes directly to surv3!). Exits in 1 cycle when surv1 < vocab/4!
__global__ void refine_p12_dense_mma_v2_kernel(
    const uint32_t* __restrict__ plane1,
    const uint32_t* __restrict__ plane2,
    const float4* __restrict__ meta1,
    const float4* __restrict__ meta234,
    const float* __restrict__ base_buf,
    const float* __restrict__ d0_buf,
    float* __restrict__ d1_buf,
    float* __restrict__ d2_buf,
    const uint32_t* __restrict__ q_bp_lo,
    const uint32_t* __restrict__ q_bp_hi,
    const uint32_t* __restrict__ active_mask,
    SharedV2* __restrict__ state,
    int32_t* __restrict__ out_surv3,
    int32_t vocab,
    int32_t dim,
    int32_t hidden_dtype,
    float logit_softcap
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1000)
    const int32_t s1 = state->surv1_count;
    if (s1 < (vocab >> 2)) {
        return;
    }
    extern __shared__ uint32_t smem_raw[];
    const int32_t words = dim >> 5;
    const int32_t k_tiles = dim >> 8;
    uint4* s_q_u4 = reinterpret_cast<uint4*>(smem_raw);
    const int32_t total_lanes = k_tiles * 32;
    for (int32_t idx = threadIdx.x; idx < total_lanes; idx += blockDim.x) {
        const int32_t kt = idx >> 5;
        const int32_t ln = idx & 31;
        const int32_t lg = ln >> 2;
        const int32_t lt = ln & 3;
        const int32_t kw = kt * 8;
        s_q_u4[idx] = make_uint4(
            q_bp_lo[lg * words + kw + lt],
            q_bp_lo[lg * words + kw + 4 + lt],
            q_bp_hi[lg * words + kw + lt],
            q_bp_hi[lg * words + kw + 4 + lt]
        );
    }
    __syncthreads();

    const int32_t warp_global = blockIdx.x * kV2RefineWarps + (threadIdx.x >> 5);
    const int32_t total_warps = gridDim.x * kV2RefineWarps;
    const int32_t lane = threadIdx.x & 31;
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const float q_scale = state->q_scale;
    const float q_hat_norm = state->q_hat_norm;
    const float q_dq_norm = state->q_dq_norm;
    const float h_norm = state->hidden_norm;
    const float edge = softcap_raw_edge(from_ordered(state->best_exact), logit_softcap, hidden_dtype);

    const int32_t num_tiles16 = (vocab + 15) >> 4;
    for (int32_t tile = warp_global; tile < num_tiles16; tile += total_warps) {
        const uint32_t m_word = active_mask[tile >> 1];
        const uint32_t m16 = (tile & 1) ? (m_word >> 16) : (m_word & 0xFFFFu);
        if (m16 == 0u) {
            continue;
        }
        const int32_t row_base = tile << 4;
        const int32_t r0 = row_base + g;
        const int32_t r1 = row_base + g + 8;
        const bool a0_ok = ((m16 >> g) & 1u) != 0u && r0 < vocab;
        const bool a1_ok = ((m16 >> (g + 8)) & 1u) != 0u && r1 < vocab;

        // plane1 & plane2 are lane-swizzled [tiles16, k_tiles, 32, 4] uint32 -> 1 uint4 LDG.E.128 each!
        const uint4* p1_u4 = reinterpret_cast<const uint4*>(plane1)
            + static_cast<int64_t>(tile) * (static_cast<int64_t>(k_tiles) * 32);
        const uint4* p2_u4 = reinterpret_cast<const uint4*>(plane2)
            + static_cast<int64_t>(tile) * (static_cast<int64_t>(k_tiles) * 32);

        int32_t p1_lo0 = 0, p1_lo1 = 0, p1_lo2 = 0, p1_lo3 = 0;
        int32_t p1_hi0 = 0, p1_hi1 = 0, p1_hi2 = 0, p1_hi3 = 0;
        int32_t p2_lo0 = 0, p2_lo1 = 0, p2_lo2 = 0, p2_lo3 = 0;
        int32_t p2_hi0 = 0, p2_hi1 = 0, p2_hi2 = 0, p2_hi3 = 0;
        int32_t pop1_0 = 0, pop1_1 = 0, pop2_0 = 0, pop2_1 = 0;

        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            const uint4 b = s_q_u4[kt * 32 + lane];
            const uint4 x = p1_u4[kt * 32 + lane];
            pop1_0 += __popc(x.x) + __popc(x.z);
            pop1_1 += __popc(x.y) + __popc(x.w);
            mma_b1_xor_popc_m16n8k256(p1_lo0, p1_lo1, p1_lo2, p1_lo3, x.x, x.y, x.z, x.w, b.x, b.y);
            mma_b1_xor_popc_m16n8k256(p1_hi0, p1_hi1, p1_hi2, p1_hi3, x.x, x.y, x.z, x.w, b.z, b.w);

            const uint4 y = p2_u4[kt * 32 + lane];
            pop2_0 += __popc(y.x) + __popc(y.z);
            pop2_1 += __popc(y.y) + __popc(y.w);
            mma_b1_xor_popc_m16n8k256(p2_lo0, p2_lo1, p2_lo2, p2_lo3, y.x, y.y, y.z, y.w, b.x, b.y);
            mma_b1_xor_popc_m16n8k256(p2_hi0, p2_hi1, p2_hi2, p2_hi3, y.x, y.y, y.z, y.w, b.z, b.w);
        }

        const int32_t sh_e = 2 * t;
        const int32_t sh_o = 2 * t + 1;
        int32_t l1_0 = (p1_lo0 << sh_e) + (p1_lo1 << sh_o), h1_0 = (p1_hi0 << sh_e) + (p1_hi1 << sh_o);
        int32_t l1_1 = (p1_lo2 << sh_e) + (p1_lo3 << sh_o), h1_1 = (p1_hi2 << sh_e) + (p1_hi3 << sh_o);
        int32_t l2_0 = (p2_lo0 << sh_e) + (p2_lo1 << sh_o), h2_0 = (p2_hi0 << sh_e) + (p2_hi1 << sh_o);
        int32_t l2_1 = (p2_lo2 << sh_e) + (p2_lo3 << sh_o), h2_1 = (p2_hi2 << sh_e) + (p2_hi3 << sh_o);
#pragma unroll
        for (int32_t mask = 2; mask >= 1; mask >>= 1) {
            pop1_0 += __shfl_xor_sync(0xFFFFFFFFu, pop1_0, mask);
            pop1_1 += __shfl_xor_sync(0xFFFFFFFFu, pop1_1, mask);
            l1_0 += __shfl_xor_sync(0xFFFFFFFFu, l1_0, mask);
            h1_0 += __shfl_xor_sync(0xFFFFFFFFu, h1_0, mask);
            l1_1 += __shfl_xor_sync(0xFFFFFFFFu, l1_1, mask);
            h1_1 += __shfl_xor_sync(0xFFFFFFFFu, h1_1, mask);
            pop2_0 += __shfl_xor_sync(0xFFFFFFFFu, pop2_0, mask);
            pop2_1 += __shfl_xor_sync(0xFFFFFFFFu, pop2_1, mask);
            l2_0 += __shfl_xor_sync(0xFFFFFFFFu, l2_0, mask);
            h2_0 += __shfl_xor_sync(0xFFFFFFFFu, h2_0, mask);
            l2_1 += __shfl_xor_sync(0xFFFFFFFFu, l2_1, mask);
            h2_1 += __shfl_xor_sync(0xFFFFFFFFu, h2_1, mask);
        }

        auto check_p12 = [&](bool ok, int32_t row, int32_t p1v, int32_t l1v, int32_t h1v,
                             int32_t p2v, int32_t l2v, int32_t h2v) -> bool {
            if (!ok) {
                return false;
            }
            const float d1 = static_cast<float>(32768 * dim - p1v - l1v - (h1v << 8)) * q_scale;
            const float4 m_a = meta234[static_cast<int64_t>(row) * 2 + 0];
            const float4 m_b = meta234[static_cast<int64_t>(row) * 2 + 1];
            const float slack = meta1[row].w;
            const float base = base_buf[row];
            const float d0 = d0_buf[row];
            const float est2 = base + m_a.x * d0 + m_a.y * d1;
            const float upper2 = est2 + m_a.z * q_hat_norm + m_b.w * q_dq_norm + slack * h_norm;
            if (upper2 < edge) {
                return false;
            }
            const float d2 = static_cast<float>(32768 * dim - p2v - l2v - (h2v << 8)) * q_scale;
            const float est3 = base + m_a.w * (4.0f * d0 + 2.0f * d1 + d2);
            const float upper3 = est3 + m_b.x * q_hat_norm + m_b.w * q_dq_norm + slack * h_norm;
            if (upper3 < edge) {
                return false;
            }
            // Write d1/d2 ONLY for rows that actually survive Stage 3!
            d1_buf[row] = d1;
            d2_buf[row] = d2;
            return true;
        };

        const bool keep0 = (t == 0) && check_p12(a0_ok, r0, pop1_0, l1_0, h1_0, pop2_0, l2_0, h2_0);
        const bool keep1 = (t == 0) && check_p12(a1_ok, r1, pop1_1, l1_1, h1_1, pop2_1, l2_1, h2_1);
        const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, keep0);
        const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, keep1);
        const int32_t n0 = __popc(m0);
        const int32_t n1 = __popc(m1);
        const int32_t total_keep = n0 + n1;
        if (total_keep > 0) {
            int32_t dst = 0;
            if (lane == 0) {
                dst = atomicAdd(&state->surv3_count, total_keep);
            }
            dst = __shfl_sync(0xFFFFFFFFu, dst, 0);
            const uint32_t pre = (1u << lane) - 1u;
            if (keep0) {
                out_surv3[dst + __popc(m0 & pre)] = r0;
            }
            if (keep1) {
                out_surv3[dst + n0 + __popc(m1 & pre)] = r1;
            }
        }
    }
#endif
}

// Step 4b: Sparse-survivor MMA Pass-2/3/4 refinement (16 surviving rows/warp via mma.b1.xor.popc!).
// For STAGE 2 and 3, skips immediately when surv1 >= vocab/4 (already handled by dense fused kernel!).
template <int STAGE>
__global__ void refine_plane_mma_v2_kernel(
    const uint32_t* __restrict__ plane,
    const float4* __restrict__ meta1,
    const float4* __restrict__ meta234,
    const float* __restrict__ base_buf,
    const float* __restrict__ d0_buf,
    float* __restrict__ d1_buf,
    float* __restrict__ d2_buf,
    const uint32_t* __restrict__ q_bp_lo,
    const uint32_t* __restrict__ q_bp_hi,
    const SharedV2* __restrict__ state,
    const int32_t* __restrict__ in_surv,
    int32_t* __restrict__ out_surv,
    int32_t* __restrict__ out_count,
    int32_t vocab,
    int32_t dim,
    int32_t hidden_dtype,
    float logit_softcap
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1000)
    if constexpr (STAGE == 2 || STAGE == 3) {
        if (state->surv1_count >= (vocab >> 2)) {
            return;
        }
    }
    const int32_t count =
        (STAGE == 2) ? state->surv1_count : ((STAGE == 3) ? state->surv2_count : state->surv3_count);
    if (count == 0) {
        return;
    }
    extern __shared__ uint32_t smem_raw[];
    const int32_t words = dim >> 5;
    const int32_t k_tiles = dim >> 8;
    uint4* s_q_u4 = reinterpret_cast<uint4*>(smem_raw);
    const int32_t total_lanes = k_tiles * 32;
    for (int32_t idx = threadIdx.x; idx < total_lanes; idx += blockDim.x) {
        const int32_t kt = idx >> 5;
        const int32_t ln = idx & 31;
        const int32_t lg = ln >> 2;
        const int32_t lt = ln & 3;
        const int32_t kw = kt * 8;
        s_q_u4[idx] = make_uint4(
            q_bp_lo[lg * words + kw + lt],
            q_bp_lo[lg * words + kw + 4 + lt],
            q_bp_hi[lg * words + kw + lt],
            q_bp_hi[lg * words + kw + 4 + lt]
        );
    }
    __syncthreads();

    const int32_t warp_global = blockIdx.x * kV2RefineWarps + (threadIdx.x >> 5);
    const int32_t total_warps = gridDim.x * kV2RefineWarps;
    const int32_t lane = threadIdx.x & 31;
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;

    const float q_scale = state->q_scale;
    const float q_hat_norm = state->q_hat_norm;
    const float q_dq_norm = state->q_dq_norm;
    const float h_norm = state->hidden_norm;
    const float edge = softcap_raw_edge(from_ordered(state->best_exact), logit_softcap, hidden_dtype);

    const int32_t num_groups16 = (count + 15) >> 4;
    for (int32_t grp = warp_global; grp < num_groups16; grp += total_warps) {
        const int32_t idx0 = (grp << 4) + g;
        const int32_t idx1 = idx0 + 8;
        const int32_t r0 = (idx0 < count) ? in_surv[idx0] : -1;
        const int32_t r1 = (idx1 < count) ? in_surv[idx1] : -1;
        const int64_t tile_stride = static_cast<int64_t>(k_tiles) * 128;
        const uint32_t* p0 = nullptr;
        const uint32_t* p1 = nullptr;
        if constexpr (STAGE == 2 || STAGE == 3) {
            // plane1 & plane2 are lane-swizzled [tiles16, k_tiles, 32, 4] uint32.
            if (r0 >= 0) {
                p0 = plane + static_cast<int64_t>(r0 >> 4) * tile_stride
                    + (((r0 & 7) << 2) + t) * 4 + ((r0 >> 3) & 1);
            }
            if (r1 >= 0) {
                p1 = plane + static_cast<int64_t>(r1 >> 4) * tile_stride
                    + (((r1 & 7) << 2) + t) * 4 + ((r1 >> 3) & 1);
            }
        } else {
            p0 = (r0 >= 0) ? (plane + static_cast<int64_t>(r0) * words) : nullptr;
            p1 = (r1 >= 0) ? (plane + static_cast<int64_t>(r1) * words) : nullptr;
        }

        int32_t dlo0 = 0, dlo1 = 0, dlo2 = 0, dlo3 = 0;
        int32_t dhi0 = 0, dhi1 = 0, dhi2 = 0, dhi3 = 0;
        int32_t pop0 = 0, pop1 = 0;

        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            uint32_t a0, a1, a2, a3;
            if constexpr (STAGE == 2 || STAGE == 3) {
                const int32_t off = kt * 128;
                a0 = p0 ? p0[off] : 0u;
                a2 = p0 ? p0[off + 2] : 0u;
                a1 = p1 ? p1[off] : 0u;
                a3 = p1 ? p1[off + 2] : 0u;
            } else {
                const int32_t kw = kt << 3;
                a0 = p0 ? p0[kw + t] : 0u;
                a2 = p0 ? p0[kw + 4 + t] : 0u;
                a1 = p1 ? p1[kw + t] : 0u;
                a3 = p1 ? p1[kw + 4 + t] : 0u;
            }
            const uint4 b = s_q_u4[kt * 32 + lane];
            pop0 += __popc(a0) + __popc(a2);
            pop1 += __popc(a1) + __popc(a3);
            mma_b1_xor_popc_m16n8k256(dlo0, dlo1, dlo2, dlo3, a0, a1, a2, a3, b.x, b.y);
            mma_b1_xor_popc_m16n8k256(dhi0, dhi1, dhi2, dhi3, a0, a1, a2, a3, b.z, b.w);
        }

        const int32_t sh_e = 2 * t;
        const int32_t sh_o = 2 * t + 1;
        int32_t lo_r0 = (dlo0 << sh_e) + (dlo1 << sh_o);
        int32_t hi_r0 = (dhi0 << sh_e) + (dhi1 << sh_o);
        int32_t lo_r1 = (dlo2 << sh_e) + (dlo3 << sh_o);
        int32_t hi_r1 = (dhi2 << sh_e) + (dhi3 << sh_o);
#pragma unroll
        for (int32_t mask = 2; mask >= 1; mask >>= 1) {
            pop0 += __shfl_xor_sync(0xFFFFFFFFu, pop0, mask);
            pop1 += __shfl_xor_sync(0xFFFFFFFFu, pop1, mask);
            lo_r0 += __shfl_xor_sync(0xFFFFFFFFu, lo_r0, mask);
            hi_r0 += __shfl_xor_sync(0xFFFFFFFFu, hi_r0, mask);
            lo_r1 += __shfl_xor_sync(0xFFFFFFFFu, lo_r1, mask);
            hi_r1 += __shfl_xor_sync(0xFFFFFFFFu, hi_r1, mask);
        }

        auto check_row = [&](int32_t row, int32_t pop_v, int32_t lo_v, int32_t hi_v) -> bool {
            if (row < 0) {
                return false;
            }
            const float d_cur =
                static_cast<float>(32768 * dim - pop_v - lo_v - (hi_v << 8)) * q_scale;
            const float4 m_a = meta234[static_cast<int64_t>(row) * 2 + 0];
            const float4 m_b = meta234[static_cast<int64_t>(row) * 2 + 1];
            const float slack = meta1[row].w;
            const float base = base_buf[row];
            const float d0 = d0_buf[row];
            float upper = 0.0f;
            if constexpr (STAGE == 2) {
                d1_buf[row] = d_cur;
                const float est2 = base + m_a.x * d0 + m_a.y * d_cur;
                upper = est2 + m_a.z * q_hat_norm + m_b.w * q_dq_norm + slack * h_norm;
            } else if constexpr (STAGE == 3) {
                d2_buf[row] = d_cur;
                const float d1 = d1_buf[row];
                const float est3 = base + m_a.w * (4.0f * d0 + 2.0f * d1 + d_cur);
                upper = est3 + m_b.x * q_hat_norm + m_b.w * q_dq_norm + slack * h_norm;
            } else {
                const float d1 = d1_buf[row];
                const float d2 = d2_buf[row];
                const float est4 = base + m_b.y * (4.0f * d0 + 2.0f * d1 + d2 + 0.5f * d_cur);
                upper = est4 + m_b.z * q_hat_norm + m_b.w * q_dq_norm + slack * h_norm;
            }
            return !(upper < edge);
        };

        const bool keep0 = (t == 0) && check_row(r0, pop0, lo_r0, hi_r0);
        const bool keep1 = (t == 0) && check_row(r1, pop1, lo_r1, hi_r1);
        const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, keep0);
        const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, keep1);
        const int32_t n0 = __popc(m0);
        const int32_t n1 = __popc(m1);
        const int32_t total_keep = n0 + n1;
        if (total_keep > 0) {
            int32_t dst = 0;
            if (lane == 0) {
                dst = atomicAdd(out_count, total_keep);
            }
            dst = __shfl_sync(0xFFFFFFFFu, dst, 0);
            const uint32_t pre = (1u << lane) - 1u;
            if (keep0) {
                out_surv[dst + __popc(m0 & pre)] = r0;
            }
            if (keep1) {
                out_surv[dst + n0 + __popc(m1 & pre)] = r1;
            }
        }
    }
#endif
}

// Step 4b: Portable Pass-2/3/4 refinement fallback for dim % 256 != 0 or sm < 80 / sm >= 100.
template <int STAGE>
__global__ void refine_plane_v2_kernel(
    const uint32_t* __restrict__ plane,
    const float4* __restrict__ meta1,    // .w = slack
    const float4* __restrict__ meta234,  // 2 float4s per row
    const float* __restrict__ base_buf,
    const float* __restrict__ d0_buf,
    float* __restrict__ d1_buf,
    float* __restrict__ d2_buf,
    const uint32_t* __restrict__ q_bp_lo,
    const uint32_t* __restrict__ q_bp_hi,
    const SharedV2* __restrict__ state,
    const int32_t* __restrict__ in_surv,
    int32_t* __restrict__ out_surv,
    int32_t* __restrict__ out_count,
    int32_t dim,
    int32_t hidden_dtype,
    float logit_softcap
) {
    const int32_t count =
        (STAGE == 2) ? state->surv1_count : ((STAGE == 3) ? state->surv2_count : state->surv3_count);
    if (count == 0) {
        return;
    }
    extern __shared__ uint32_t smem_raw[];
    const int32_t words = dim >> 5;
    const int32_t q_stride = words + 1;
    uint32_t* s_q_lo = smem_raw;
    uint32_t* s_q_hi = s_q_lo + 8 * q_stride;
    for (int32_t i = threadIdx.x; i < 8 * words; i += blockDim.x) {
        const int32_t j = i / words;
        const int32_t w = i - j * words;
        s_q_lo[j * q_stride + w] = q_bp_lo[i];
        s_q_hi[j * q_stride + w] = q_bp_hi[i];
    }
    __syncthreads();

    const int32_t warp_global = blockIdx.x * kV2RefineWarps + (threadIdx.x >> 5);
    const int32_t total_warps = gridDim.x * kV2RefineWarps;
    const int32_t lane = threadIdx.x & 31;

    const float q_scale = state->q_scale;
    const float q_hat_norm = state->q_hat_norm;
    const float q_dq_norm = state->q_dq_norm;
    const float h_norm = state->hidden_norm;
    const float edge = softcap_raw_edge(from_ordered(state->best_exact), logit_softcap, hidden_dtype);

    // Per-warp 16-entry local buffer in registers (on lane 0) -> 16x fewer global atomics!
    constexpr int32_t kBufCap = 16;
    int32_t local_buf[kBufCap];
    int32_t local_n = 0;

    for (int32_t idx = warp_global; idx < count; idx += total_warps) {
        const int32_t row = in_surv[idx];
        const float d_cur = warp_bitplane_dot_smem(
            plane + static_cast<int64_t>(row) * words, s_q_lo, s_q_hi, words, q_stride, dim, q_scale);
        if (lane == 0) {
            const float4 m_a = meta234[static_cast<int64_t>(row) * 2 + 0];
            const float4 m_b = meta234[static_cast<int64_t>(row) * 2 + 1];
            const float slack = meta1[row].w;
            const float base = base_buf[row];
            const float d0 = d0_buf[row];
            float upper = 0.0f;
            if constexpr (STAGE == 2) {
                d1_buf[row] = d_cur;
                const float est2 = base + m_a.x * d0 + m_a.y * d_cur;
                upper = est2 + m_a.z * q_hat_norm + m_b.w * q_dq_norm + slack * h_norm;
            } else if constexpr (STAGE == 3) {
                d2_buf[row] = d_cur;
                const float d1 = d1_buf[row];
                const float est3 = base + m_a.w * (4.0f * d0 + 2.0f * d1 + d_cur);
                upper = est3 + m_b.x * q_hat_norm + m_b.w * q_dq_norm + slack * h_norm;
            } else {
                const float d1 = d1_buf[row];
                const float d2 = d2_buf[row];
                const float est4 = base + m_b.y * (4.0f * d0 + 2.0f * d1 + d2 + 0.5f * d_cur);
                upper = est4 + m_b.z * q_hat_norm + m_b.w * q_dq_norm + slack * h_norm;
            }
            if (!(upper < edge)) {
                local_buf[local_n++] = row;
                if (local_n == kBufCap) {
                    const int32_t dst = atomicAdd(out_count, kBufCap);
#pragma unroll
                    for (int32_t j = 0; j < kBufCap; ++j) {
                        out_surv[dst + j] = local_buf[j];
                    }
                    local_n = 0;
                }
            }
        }
    }
    if (lane == 0 && local_n > 0) {
        const int32_t dst = atomicAdd(out_count, local_n);
        for (int32_t j = 0; j < local_n; ++j) {
            out_surv[dst + j] = local_buf[j];
        }
    }
}

// Step 5: Persistent exact native verification over ONLY surv4[0..surv4_count-1].
__global__ void verify_exact_v2_kernel(
    const void* __restrict__ head,
    const void* __restrict__ head_scales,
    const uint8_t* __restrict__ head_zeros,
    const void* __restrict__ hidden,
    const int32_t* __restrict__ surv4,
    uint64_t* __restrict__ cand_keys,
    SharedV2* __restrict__ state,
    int32_t dim,
    int32_t top_k,
    int32_t weight_format,
    int32_t hidden_dtype,
    int32_t scale_dtype,
    int32_t group_size,
    int32_t zp_offset,
    float global_scale,
    float logit_softcap
) {
    const int32_t count = state->surv4_count;
    if (count == 0) {
        return;
    }
    __shared__ float scratch[kExactThreads / 32];
    uint64_t local_winner = 0;
    const uint64_t min_topk_key = (top_k > 1) ? state->topk_keys[top_k - 1] : 0;

    const int32_t cmp_dtype = (logit_softcap > 0.0f) ? AYAKA_DTYPE_FP32 : hidden_dtype;
    for (int32_t i = blockIdx.x; i < count; i += gridDim.x) {
        const int32_t row = surv4[i];
        const float raw_logit = exact_logit_fmt(
            head, head_scales, head_zeros, hidden, row, dim,
            weight_format, hidden_dtype, scale_dtype, group_size, zp_offset, global_scale, scratch);
        const float logit = apply_softcap(raw_logit, logit_softcap);
        if (threadIdx.x == 0 && logit == logit) {
            const uint64_t key = winner_key_dtype(logit, row, cmp_dtype);
            if (top_k == 1) {
                local_winner = key > local_winner ? key : local_winner;
            } else if (key >= min_topk_key) {
                cand_keys[atomicAdd(&state->beat_count, 1)] = key;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (blockIdx.x == 0) {
            state->survivors = count;
        }
        if (top_k == 1 && local_winner != 0) {
            atomicMax(reinterpret_cast<unsigned long long*>(&state->winner),
                      static_cast<unsigned long long>(local_winner));
        }
    }
}

// Step 6: Finalize exact top-k (k = 1..64) into out_ids[0..k-1] and optional out_vals[0..k-1].
__global__ void finalize_topk_v2_kernel(
    const uint64_t* __restrict__ cand_keys,
    SharedV2* __restrict__ state,
    int64_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int32_t vocab,
    int32_t top_k
) {
    if (threadIdx.x != 0) {
        return;
    }
    if (top_k == 1) {
        const uint64_t w = state->winner;
        if (w == 0) {
            out_ids[0] = 0;
            if (out_vals) {
                out_vals[0] = NAN;
            }
        } else {
            out_ids[0] = static_cast<int64_t>(key_to_row(w));
            if (out_vals) {
                out_vals[0] = key_to_logit(w);
            }
        }
        return;
    }

    // Merge seed top-k with all surviving exact candidates >= min_topk_key.
    uint64_t best[AYAKA_PRUNED_HEAD_MAX_TOPK];
    int32_t size = 0;
    for (int32_t i = 0; i < top_k; ++i) {
        if (state->topk_keys[i] != 0) {
            best[size++] = state->topk_keys[i];
        }
    }
    const int32_t beats = state->beat_count;
    for (int32_t i = 0; i < beats; ++i) {
        const uint64_t key = cand_keys[i];
        if (key == 0) {
            continue;
        }
        if (size == top_k && key <= best[top_k - 1]) {
            continue;
        }
        const int32_t r = key_to_row(key);
        bool dup = false;
        for (int32_t j = 0; j < size; ++j) {
            if (key_to_row(best[j]) == r) {
                dup = true;
                break;
            }
        }
        if (dup) {
            continue;
        }
        // Insert descending into best[0..size]
        int32_t pos = size < top_k ? size++ : (top_k - 1);
        while (pos > 0 && key > best[pos - 1]) {
            best[pos] = best[pos - 1];
            --pos;
        }
        best[pos] = key;
    }
    for (int32_t i = 0; i < top_k; ++i) {
        if (i < size) {
            out_ids[i] = static_cast<int64_t>(key_to_row(best[i]));
            if (out_vals) {
                out_vals[i] = key_to_logit(best[i]);
            }
        } else {
            out_ids[i] = static_cast<int64_t>(i < vocab ? i : 0);
            if (out_vals) {
                out_vals[i] = NAN;
            }
        }
    }
}

inline int64_t align16_i64(int64_t n) {
    return (n + 15) & ~static_cast<int64_t>(15);
}

}  // namespace

extern "C" AYAKA_API int32_t ayaka_pruned_head_argmax(
    const void* hidden,
    const void* head,
    const uint8_t* codes,
    const void* coords,
    const float* rows,
    const float* basis,
    const float* mean,
    float* work,
    void* state,
    int64_t* out,
    int32_t vocab,
    int32_t dim,
    int32_t rank,
    void* stream
) {
    if (!hidden || !head || !codes || !coords || !rows || !basis || !mean || !work || !state ||
        !out || vocab <= 0 || dim <= 0 || dim % 32 != 0 || rank <= 0 || rank % 64 != 0 ||
        rank > dim) {
        return -1;
    }
    const uintptr_t aligned = reinterpret_cast<uintptr_t>(codes) |
                              reinterpret_cast<uintptr_t>(rows) | reinterpret_cast<uintptr_t>(work);
    if ((aligned & 15u) != 0 || (reinterpret_cast<uintptr_t>(state) & 7u) != 0) {
        return -1;
    }
    const auto on = reinterpret_cast<cudaStream_t>(stream);
    const auto* h = reinterpret_cast<const __nv_bfloat16*>(hidden);
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(head);
    auto* shared = reinterpret_cast<Shared*>(state);
    const int32_t scan_blocks = (vocab + kRowsPerScanBlock - 1) / kRowsPerScanBlock;
    float* query = work;
    float* projected = query + dim;
    float* upper = projected + rank;
    float* block_estimate = upper + vocab;
    int32_t* block_row = reinterpret_cast<int32_t*>(block_estimate + scan_blocks);

    project_kernel<<<rank, kProjectThreads, 0, on>>>(h, basis, projected, dim);
    residual_kernel<<<1, kProjectThreads, 0, on>>>(
        h, basis, mean, projected, query, shared, dim, rank
    );
    scan_kernel<<<scan_blocks, kScanWarps * 32, 0, on>>>(
        codes, reinterpret_cast<const __half*>(coords), reinterpret_cast<const float4*>(rows), query,
        projected, shared, upper, block_estimate, block_row, vocab, dim, rank
    );
    seed_kernel<<<kSeedBlocks, kExactThreads, 0, on>>>(
        w, h, block_estimate, block_row, shared, scan_blocks, dim
    );
    verify_kernel<<<(vocab + kExactThreads - 1) / kExactThreads, kExactThreads, 0, on>>>(
        w, h, upper, shared, vocab, dim
    );
    token_kernel<<<1, 1, 0, on>>>(shared, out);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

extern "C" AYAKA_API int64_t ayaka_pruned_head_work_floats(int32_t vocab, int32_t dim, int32_t rank) {
    if (vocab <= 0 || dim <= 0 || rank <= 0) {
        return -1;
    }
    const int64_t scan_blocks = (static_cast<int64_t>(vocab) + kRowsPerScanBlock - 1) / kRowsPerScanBlock;
    return static_cast<int64_t>(dim) + rank + vocab + 2 * scan_blocks;
}

extern "C" AYAKA_API int64_t ayaka_pruned_head_work_bytes_v2(int32_t vocab, int32_t dim, int32_t rank) {
    if (vocab <= 0 || dim <= 0 || dim % 32 != 0 || rank <= 0 || rank % 64 != 0) {
        return -1;
    }
    const int64_t words = dim / 32;
    const int64_t scan_blocks =
        (static_cast<int64_t>(vocab) + kV2RowsPerBlockMma - 1) / kV2RowsPerBlockMma;
    int64_t off = 0;
    off = align16_i64(off + static_cast<int64_t>(dim) * 4);              // query
    off = align16_i64(off + static_cast<int64_t>(rank) * 4);             // projected
    off = align16_i64(off + 8 * words * 4);                              // q_bp_lo
    off = align16_i64(off + 8 * words * 4);                              // q_bp_hi
    off = align16_i64(off + static_cast<int64_t>(vocab) * 4);            // base_buf
    off = align16_i64(off + static_cast<int64_t>(vocab) * 4);            // d0_buf
    off = align16_i64(off + static_cast<int64_t>(vocab) * 4);            // d1_buf
    off = align16_i64(off + static_cast<int64_t>(vocab) * 4);            // d2_buf
    off = align16_i64(off + static_cast<int64_t>(vocab) * 4);            // upper1
    off = align16_i64(off + scan_blocks * 4);                            // block_est
    off = align16_i64(off + scan_blocks * 4);                            // block_row
    off = align16_i64(off + kV2SeedBlocks * 8);                          // seed_keys
    off = align16_i64(off + kV2SeedBlocks * 4);                          // seed_logits
    off = align16_i64(off + static_cast<int64_t>(vocab) * 4);            // surv_a
    off = align16_i64(off + static_cast<int64_t>(vocab) * 4);            // surv_b
    off = align16_i64(off + static_cast<int64_t>(vocab) * 8);            // cand_keys
    off = align16_i64(off + ((static_cast<int64_t>(vocab) + 31) / 32) * 4);  // active_mask
    off = align16_i64(off + 16 * 4 * 4);                                 // partial_buf (up to 16 blocks)
    return off;
}

extern "C" AYAKA_API int32_t ayaka_pruned_head_topk_v2(
    const void* hidden,
    const void* head,
    const void* head_scales,
    const uint8_t* head_zeros,
    const uint32_t* plane0,
    const uint32_t* plane1,
    const uint32_t* plane2,
    const uint32_t* plane3,
    const int8_t* coords,
    const float* meta1,
    const float* meta234,
    const float* basis,
    const float* mean,
    void* work,
    void* state,
    int64_t* out_ids,
    float* out_vals,
    int32_t vocab,
    int32_t dim,
    int32_t rank,
    int32_t top_k,
    int32_t weight_format,
    int32_t hidden_dtype,
    int32_t scale_dtype,
    int32_t group_size,
    int32_t zp_offset,
    float global_scale,
    int32_t plane0_tiled,
    float logit_softcap,
    void* stream
) {
    if (!hidden || !head || !plane0 || !plane1 || !plane2 || !plane3 || !coords || !meta1 ||
        !meta234 || !basis || !mean || !work || !state || !out_ids || vocab <= 0 || dim <= 0 ||
        dim % 32 != 0 || (dim >> 5) > kV2MaxDimWords || rank <= 0 || rank % 64 != 0 ||
        rank > dim || top_k <= 0 || top_k > AYAKA_PRUNED_HEAD_MAX_TOPK || top_k > vocab ||
        weight_format < 0 || weight_format > AYAKA_WFMT_NVFP4_BLK16 || hidden_dtype < 0 ||
        hidden_dtype > AYAKA_DTYPE_FP32) {
        return -1;
    }
    if (weight_format >= AYAKA_WFMT_FP8_BLOCK128 && !head_scales) {
        return -1;
    }
    if (weight_format == AYAKA_WFMT_INT4_G128_ASYM && !head_zeros) {
        return -1;
    }
    if ((weight_format == AYAKA_WFMT_INT4_G128_SYM ||
         weight_format == AYAKA_WFMT_INT4_G128_ASYM) &&
        (group_size <= 0 || dim % group_size != 0)) {
        return -1;
    }
    const uintptr_t aligned = reinterpret_cast<uintptr_t>(coords) |
                              reinterpret_cast<uintptr_t>(meta1) |
                              reinterpret_cast<uintptr_t>(meta234) |
                              reinterpret_cast<uintptr_t>(work);
    if ((aligned & 15u) != 0 || (reinterpret_cast<uintptr_t>(state) & 7u) != 0) {
        return -1;
    }

    const auto on = reinterpret_cast<cudaStream_t>(stream);
    auto* shared = reinterpret_cast<SharedV2*>(state);
    auto* base_ptr = reinterpret_cast<uint8_t*>(work);
    const int64_t words = dim / 32;
    const int32_t scan_blocks = (vocab + kV2RowsPerBlockMma - 1) / kV2RowsPerBlockMma;

    int64_t off = 0;
    auto alloc = [&](int64_t bytes) -> void* {
        void* p = base_ptr + off;
        off = align16_i64(off + bytes);
        return p;
    };
    auto* query = reinterpret_cast<float*>(alloc(static_cast<int64_t>(dim) * 4));
    auto* projected = reinterpret_cast<float*>(alloc(static_cast<int64_t>(rank) * 4));
    auto* q_bp_lo = reinterpret_cast<uint32_t*>(alloc(8 * words * 4));
    auto* q_bp_hi = reinterpret_cast<uint32_t*>(alloc(8 * words * 4));
    auto* base_buf = reinterpret_cast<float*>(alloc(static_cast<int64_t>(vocab) * 4));
    auto* d0_buf = reinterpret_cast<float*>(alloc(static_cast<int64_t>(vocab) * 4));
    auto* d1_buf = reinterpret_cast<float*>(alloc(static_cast<int64_t>(vocab) * 4));
    auto* d2_buf = reinterpret_cast<float*>(alloc(static_cast<int64_t>(vocab) * 4));
    auto* upper1 = reinterpret_cast<float*>(alloc(static_cast<int64_t>(vocab) * 4));
    auto* block_est = reinterpret_cast<float*>(alloc(static_cast<int64_t>(scan_blocks) * 4));
    auto* block_row = reinterpret_cast<int32_t*>(alloc(static_cast<int64_t>(scan_blocks) * 4));
    auto* seed_keys = reinterpret_cast<uint64_t*>(alloc(kV2SeedBlocks * 8));
    auto* seed_logits = reinterpret_cast<float*>(alloc(kV2SeedBlocks * 4));
    auto* surv_a = reinterpret_cast<int32_t*>(alloc(static_cast<int64_t>(vocab) * 4));
    auto* surv_b = reinterpret_cast<int32_t*>(alloc(static_cast<int64_t>(vocab) * 4));
    auto* cand_keys = reinterpret_cast<uint64_t*>(alloc(static_cast<int64_t>(vocab) * 8));
    auto* active_mask =
        reinterpret_cast<uint32_t*>(alloc(((static_cast<int64_t>(vocab) + 31) / 32) * 4));
    auto* partial_buf = reinterpret_cast<float*>(alloc(16 * 4 * 4));

    // Step 0: Project & multi-block residual + 16-bit bit-planar q packing
    const int32_t res_blocks = min(8, max(1, (dim + kProjectThreads - 1) / kProjectThreads));
    project_v2_kernel<<<rank, kProjectThreads, 0, on>>>(hidden, basis, projected, dim, hidden_dtype);
    residual_compute_v2_kernel<<<res_blocks, kProjectThreads, 0, on>>>(
        hidden, basis, mean, projected, query, partial_buf, dim, rank, hidden_dtype
    );
    residual_quant_v2_kernel<<<1, kProjectThreads, 0, on>>>(
        query, partial_buf, q_bp_lo, q_bp_hi, shared, dim, res_blocks
    );

    // Step 1: Pass 1 (plane0 1-bit + coords_i8 + meta1)
    const int64_t q_stride = words + 1;
    const size_t smem_pass1_mma =
        static_cast<size_t>(16 * words + rank + 2 * kV2Pass1Warps) * sizeof(uint32_t);
    const size_t smem_pass1_popc =
        static_cast<size_t>(16 * q_stride + rank + 2 * kV2Pass1Warps) * sizeof(uint32_t);
    const bool use_mma = (plane0_tiled != 0) && (dim % 256 == 0);
    if (use_mma) {
        pass1_plane0_mma_kernel<<<scan_blocks, kV2Pass1Warps * 32, smem_pass1_mma, on>>>(
            plane0, coords, reinterpret_cast<const float4*>(meta1), projected, q_bp_lo, q_bp_hi,
            shared, base_buf, d0_buf, upper1, block_est, block_row, vocab, dim, rank
        );
    } else {
        pass1_plane0_popc_kernel<<<scan_blocks, kV2Pass1Warps * 32, smem_pass1_popc, on>>>(
            plane0, coords, reinterpret_cast<const float4*>(meta1), projected, q_bp_lo, q_bp_hi,
            shared, base_buf, d0_buf, upper1, block_est, block_row, vocab, dim, rank
        );
    }

    // Step 2: Evaluate 128 seeds in native format & establish exact top-k threshold
    seed_eval_v2_kernel<<<kV2SeedBlocks, kExactThreads, 0, on>>>(
        head, head_scales, head_zeros, hidden, block_est, block_row, seed_keys, seed_logits,
        shared, scan_blocks, dim, top_k, weight_format, hidden_dtype, scale_dtype, group_size,
        zp_offset, global_scale, logit_softcap
    );
    if (top_k > 1) {
        seed_sort_v2_kernel<<<1, kV2SeedBlocks, 0, on>>>(seed_keys, seed_logits, shared, top_k);
    }

    // Step 3: Filter Pass-1 survivors into surv_a + active_mask
    filter_pass1_v2_kernel<<<(vocab + 255) / 256, 256, 0, on>>>(
        upper1, shared, surv_a, active_mask, &shared->surv1_count, vocab, hidden_dtype,
        logit_softcap
    );

    // Step 4: Progressive bit-plane cascade (plane1 -> plane2 -> plane3, persistent grids)
    if (use_mma) {
        const size_t smem_refine_mma = static_cast<size_t>(16 * words) * sizeof(uint32_t);
        // Dense-survivor fused plane1+plane2 (exits in 1 cycle if surv1 < vocab/4)
        refine_p12_dense_mma_v2_kernel<<<kV2PersistentBlocks, kV2RefineWarps * 32, smem_refine_mma, on>>>(
            plane1, plane2, reinterpret_cast<const float4*>(meta1),
            reinterpret_cast<const float4*>(meta234), base_buf, d0_buf, d1_buf, d2_buf,
            q_bp_lo, q_bp_hi, active_mask, shared, surv_a, vocab, dim, hidden_dtype, logit_softcap
        );
        // Sparse-survivor plane1 -> plane2 (exits in 1 cycle if surv1 >= vocab/4)
        refine_plane_mma_v2_kernel<2><<<kV2PersistentBlocks, kV2RefineWarps * 32, smem_refine_mma, on>>>(
            plane1, reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
            base_buf, d0_buf, d1_buf, d2_buf, q_bp_lo, q_bp_hi, shared, surv_a, surv_b,
            &shared->surv2_count, vocab, dim, hidden_dtype, logit_softcap
        );
        refine_plane_mma_v2_kernel<3><<<kV2PersistentBlocks, kV2RefineWarps * 32, smem_refine_mma, on>>>(
            plane2, reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
            base_buf, d0_buf, d1_buf, d2_buf, q_bp_lo, q_bp_hi, shared, surv_b, surv_a,
            &shared->surv3_count, vocab, dim, hidden_dtype, logit_softcap
        );
        refine_plane_mma_v2_kernel<4><<<kV2PersistentBlocks, kV2RefineWarps * 32, smem_refine_mma, on>>>(
            plane3, reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
            base_buf, d0_buf, d1_buf, d2_buf, q_bp_lo, q_bp_hi, shared, surv_a, surv_b,
            &shared->surv4_count, vocab, dim, hidden_dtype, logit_softcap
        );
    } else {
        const size_t smem_refine = static_cast<size_t>(16 * q_stride) * sizeof(uint32_t);
        refine_plane_v2_kernel<2><<<kV2PersistentBlocks, kV2RefineWarps * 32, smem_refine, on>>>(
            plane1, reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
            base_buf, d0_buf, d1_buf, d2_buf, q_bp_lo, q_bp_hi, shared, surv_a, surv_b,
            &shared->surv2_count, dim, hidden_dtype, logit_softcap
        );
        refine_plane_v2_kernel<3><<<kV2PersistentBlocks, kV2RefineWarps * 32, smem_refine, on>>>(
            plane2, reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
            base_buf, d0_buf, d1_buf, d2_buf, q_bp_lo, q_bp_hi, shared, surv_b, surv_a,
            &shared->surv3_count, dim, hidden_dtype, logit_softcap
        );
        refine_plane_v2_kernel<4><<<kV2PersistentBlocks, kV2RefineWarps * 32, smem_refine, on>>>(
            plane3, reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
            base_buf, d0_buf, d1_buf, d2_buf, q_bp_lo, q_bp_hi, shared, surv_a, surv_b,
            &shared->surv4_count, dim, hidden_dtype, logit_softcap
        );
    }

    // Step 5: Exact native verification of final survivors in surv_b
    verify_exact_v2_kernel<<<kV2PersistentBlocks, kExactThreads, 0, on>>>(
        head, head_scales, head_zeros, hidden, surv_b, cand_keys, shared, dim, top_k,
        weight_format, hidden_dtype, scale_dtype, group_size, zp_offset, global_scale,
        logit_softcap
    );

    // Step 6: Finalize exact top-k
    finalize_topk_v2_kernel<<<1, 1, 0, on>>>(cand_keys, shared, out_ids, out_vals, vocab, top_k);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}
