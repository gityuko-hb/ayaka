/*
 * Universal Multi-Precision Exact PrunedHead (B = 1..4):
 *   - 2-Stage Strided Block-RHT (H_256 x 2) flattening per-coordinate query & residual outliers
 *   - Adaptive precision: split q_int8/q_int16 for H < 4096 (1-MMA Pass 1/2), full q_int16 across
 *     all 4 planes for H >= 4096 (single-read plane0, zero Stage-4 plane0/plane1 re-reads)
 *   - Shared lane-swizzled plane0..3 layout across b1 XOR+POPC (SM80..90a) & s8 (SM100/120 Blackwell)
 *   - Tier-0 hot-vocab exact seed before Pass 1 + Stage-3 3-bit re-seed before Stage 4
 *   - Warp-per-row vectorized uint4 Stage-5 verifier for all 9 ExpertWeightFormat encodings
 *     (FP32 matches float_gemv.cu reduction order bit-for-bit!)
 *   - Parallel 256-thread SMEM bitonic finalize_topk (k = 1..64) & exact min_p (top_k == 0)
 *   - Native llguidance token_bitmask fast-path (skips masked tokens directly in Pass 1 & seeds)
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#include <cuda_fp8.h>
#endif

#include "ayaka_arch.cuh"
#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

namespace {

constexpr int32_t kThreads = 256;
constexpr int32_t kWarps = kThreads / 32;  // 8 warps/block
constexpr int32_t kPass1Warps = 4;
constexpr int32_t kRowsPerWarpMma = 16;
constexpr int32_t kRowsPerBlockMma = kPass1Warps * kRowsPerWarpMma;  // 64 rows/block
constexpr int32_t kSeedBlocks = 128;
constexpr int32_t kMaxTier0 = 512;
constexpr int32_t kPersistentBlocks = 128;
constexpr int32_t kMaxDimWords = 1024;  // supports dim up to 32,768

// Deterministic Rademacher sign vectors shared bit-for-bit with Python index construction.
constexpr uint32_t kRhtSeed1 = 0x13579BDFu;
constexpr uint32_t kRhtSeed2 = 0x2468ACE1u;

struct alignas(16) SharedV3 {
    float mean_dot;          // [0] mu . h
    float q8_scale;          // [1] max(|q_rot|) / 127.0f
    float q_hat8_norm;       // [2] ||q_rot_hat8||
    float hidden_norm;       // [3] ||h||
    int32_t best_exact;      // [4] ordered exact threshold logit
    int32_t survivors;       // [5] Pass-5 exact rows read (matches v1/v2 contract!)
    float q_dq8_norm;        // [6] ||q_rot - q_rot_hat8||
    float q16_scale;         // [7] max(|q_rot|) / 32639.0f
    int32_t surv1_count;     // [8]
    int32_t surv2_count;     // [9]
    int32_t surv3_count;     // [10]
    int32_t surv4_count;     // [11]
    int32_t beat_count;      // [12]
    int32_t overflow;        // [13] 1 if min_p candidates exceeded out_width
    float q_hat16_norm;      // [14] ||q_rot_hat16||
    float q_dq16_norm;       // [15] ||q_rot - q_rot_hat16||
    int32_t tier0_exact;     // [16] ordered Tier-0 threshold before Pass 1
    float minp_delta;        // [17] T * log(min_p) - slack (<= 0; 0 in top_k mode)
    int32_t reseed_count;    // [18] number of Stage-3 re-seed rows evaluated
    float q_diff_8_16_norm;  // [19] ||q_rot_hat16 - q_rot_hat8||
    uint64_t winner;         // [20..21] best exact (val, ~row) key
    uint64_t topk_keys[AYAKA_PRUNED_HEAD_MAX_TOPK];  // [22..149]
    uint8_t _pad_tail[AYAKA_PRUNED_HEAD_ROW_STATE_BYTES - 20 * 4 - 8 - AYAKA_PRUNED_HEAD_MAX_TOPK * 8];
};
static_assert(sizeof(SharedV3) == AYAKA_PRUNED_HEAD_ROW_STATE_BYTES, "SharedV3 size mismatch");

// ---------------------------------------------------------------------------
// Ordering, rounding, bitmask, and RHT helpers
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

__device__ __forceinline__ float effective_edge(
    int32_t ordered_thresh, float minp_delta, float logit_softcap, int32_t hidden_dtype
) {
    const float base = from_ordered(ordered_thresh);
    if (!isfinite(base)) {
        return base;
    }
    return softcap_raw_edge(base + minp_delta, logit_softcap, hidden_dtype);
}

__device__ __forceinline__ bool is_token_allowed(const uint32_t* mask_row, int32_t row) {
    return (mask_row == nullptr) || (((mask_row[row >> 5] >> (row & 31)) & 1u) != 0u);
}

__device__ __forceinline__ float rht_sign(uint32_t seed, int32_t k) {
    uint32_t h = (static_cast<uint32_t>(k) * 0x9E3779B1u) ^ seed;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void fwht_256(float* s, int32_t tid) {
    float v = s[tid];
    #pragma unroll
    for (int32_t stride = 1; stride < 32; stride <<= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
        v = (tid & stride) ? (other - v) : (v + other);
    }
    s[tid] = v;
    __syncthreads();
    #pragma unroll
    for (int32_t stride = 32; stride < 256; stride <<= 1) {
        const float a = s[tid];
        const float b = s[tid ^ stride];
        __syncthreads();
        s[tid] = (tid & stride) ? (b - a) : (a + b);
        __syncthreads();
    }
    s[tid] *= 0.0625f;
    __syncthreads();
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* scratch) {
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    v = warp_sum(v);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float tot = 0.0f;
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int32_t i = 0; i < kWarps; ++i) tot += scratch[i];
    }
    return tot;
}

// Unpack 4 bits starting at `sh` of `w` into 4 signed int8 in {-1, +1} (exact 2*b - 1, no carry).
__device__ __forceinline__ uint32_t unpack4_pm1(uint32_t w, int32_t sh) {
    const uint32_t p = (((w >> sh) & 0xFu) * 0x00204081u) & 0x01010101u;
    return __vsub4(p << 1, 0x01010101u);
}

// Parallel 256-thread descending bitonic sort on uint64_t keys[0..n-1] (n <= 1024).
__device__ __forceinline__ void bitonic_sort_u64_desc(uint64_t* keys, int32_t n) {
    if (n <= 1) return;
    int32_t pow2 = 1;
    while (pow2 < n) pow2 <<= 1;
    for (int32_t i = static_cast<int32_t>(threadIdx.x) + n; i < pow2; i += kThreads) {
        keys[i] = 0ULL;
    }
    __syncthreads();
    for (int32_t k = 2; k <= pow2; k <<= 1) {
        for (int32_t j_shift = 31 - __clz(k >> 1); j_shift >= 0; --j_shift) {
            const int32_t j = 1 << j_shift;
            const int32_t j_mask = j - 1;
            for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < (pow2 >> 1); idx += kThreads) {
                const int32_t blk = idx >> j_shift;
                const int32_t off = idx & j_mask;
                const int32_t i = (blk << (j_shift + 1)) | off;
                const int32_t ixj = i | j;
                const bool asc = (i & k) != 0;
                const uint64_t a = keys[i];
                const uint64_t b = keys[ixj];
                if (asc ? (a > b) : (a < b)) {
                    keys[i] = b;
                    keys[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// Warp-Per-Row Vectorized uint4 Native Exact Dot Product (All 9 Formats)
// Note: AYAKA_WFMT_FP32 + AYAKA_DTYPE_FP32 reproduces float_gemv.cu bit-for-bit!
// ---------------------------------------------------------------------------

__device__ __forceinline__ float decode_e4m3(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    return __half2float(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3));
#else
    const uint32_t m = b & 0x7Fu;
    if (m == 0x7Fu) return 0.0f;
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
    if (sc == 0) return ldexpf(1.0f, -127);
    if (sc == 255) return ldexpf(1.0f, 128);
    return __uint_as_float(static_cast<uint32_t>(sc) << 23);
}

__device__ __forceinline__ const void* hidden_row_ptr(
    const void* hidden, int32_t b, int32_t dim, int32_t hidden_dtype
) {
    const int64_t elem_bytes = (hidden_dtype == AYAKA_DTYPE_FP32) ? 4 : 2;
    return reinterpret_cast<const uint8_t*>(hidden) + static_cast<int64_t>(b) * dim * elem_bytes;
}

// Warp-level exact dot product of head[row] . hidden_row, returned on lane 0.
__device__ __forceinline__ float warp_exact_logit_fmt(
    const void* __restrict__ head,
    const void* __restrict__ head_scales,
    const uint8_t* __restrict__ head_zeros,
    const void* __restrict__ h_row,
    int32_t row,
    int32_t dim,
    int32_t weight_format,
    int32_t hidden_dtype,
    int32_t scale_dtype,
    int32_t group_size,
    int32_t zp_offset,
    float global_scale
) {
    const int32_t lane = threadIdx.x & 31;
    float sum = 0.0f;

    if (weight_format == AYAKA_WFMT_FP32 && hidden_dtype == AYAKA_DTYPE_FP32) {
        // Exact match with float_gemv_1row_kernel (csrc/gemm/float_gemv.cu) for PR #372 invariance!
        const float* w = reinterpret_cast<const float*>(head) + static_cast<int64_t>(row) * dim;
        const float* h = reinterpret_cast<const float*>(h_row);
        for (int32_t k = lane * 4; k < dim; k += 32 * 4) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w + k);
            const uint4 xv = *reinterpret_cast<const uint4*>(h + k);
            const float* wf = reinterpret_cast<const float*>(&wv);
            const float* xf = reinterpret_cast<const float*>(&xv);
            float p = wf[0] * xf[0];
            p = fmaf(wf[1], xf[1], p);
            p = fmaf(wf[2], xf[2], p);
            p = fmaf(wf[3], xf[3], p);
            sum += p;
        }
    } else if (weight_format == AYAKA_WFMT_BF16 && hidden_dtype == AYAKA_DTYPE_BF16) {
        const __nv_bfloat16* w =
            reinterpret_cast<const __nv_bfloat16*>(head) + static_cast<int64_t>(row) * dim;
        const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(h_row);
        for (int32_t k = lane * 8; k < dim; k += 32 * 8) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w + k);
            const uint4 hv = *reinterpret_cast<const uint4*>(h + k);
            const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const auto* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const float2 wf = __bfloat1622float2(w2[i]);
                const float2 hf = __bfloat1622float2(h2[i]);
                sum = fmaf(wf.x, hf.x, sum);
                sum = fmaf(wf.y, hf.y, sum);
            }
        }
    } else if (weight_format == AYAKA_WFMT_FP16 && hidden_dtype == AYAKA_DTYPE_FP16) {
        const __half* w = reinterpret_cast<const __half*>(head) + static_cast<int64_t>(row) * dim;
        const __half* h = reinterpret_cast<const __half*>(h_row);
        for (int32_t k = lane * 8; k < dim; k += 32 * 8) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w + k);
            const uint4 hv = *reinterpret_cast<const uint4*>(h + k);
            const auto* w2 = reinterpret_cast<const __half2*>(&wv);
            const auto* h2 = reinterpret_cast<const __half2*>(&hv);
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const float2 wf = __half22float2(w2[i]);
                const float2 hf = __half22float2(h2[i]);
                sum = fmaf(wf.x, hf.x, sum);
                sum = fmaf(wf.y, hf.y, sum);
            }
        }
    } else if (weight_format == AYAKA_WFMT_FP32) {
        const float* w = reinterpret_cast<const float*>(head) + static_cast<int64_t>(row) * dim;
        for (int32_t k = lane * 4; k < dim; k += 32 * 4) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w + k);
            const float* wf = reinterpret_cast<const float*>(&wv);
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                sum = fmaf(wf[i], ayaka::load_as_f32(h_row, k + i, hidden_dtype), sum);
            }
        }
    } else if (weight_format == AYAKA_WFMT_BF16) {
        const __nv_bfloat16* w =
            reinterpret_cast<const __nv_bfloat16*>(head) + static_cast<int64_t>(row) * dim;
        for (int32_t k = lane * 8; k < dim; k += 32 * 8) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w + k);
            const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const float2 wf = __bfloat1622float2(w2[i]);
                sum = fmaf(wf.x, ayaka::load_as_f32(h_row, k + 2 * i, hidden_dtype), sum);
                sum = fmaf(wf.y, ayaka::load_as_f32(h_row, k + 2 * i + 1, hidden_dtype), sum);
            }
        }
    } else if (weight_format == AYAKA_WFMT_FP16) {
        const __half* w = reinterpret_cast<const __half*>(head) + static_cast<int64_t>(row) * dim;
        for (int32_t k = lane * 8; k < dim; k += 32 * 8) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w + k);
            const auto* w2 = reinterpret_cast<const __half2*>(&wv);
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const float2 wf = __half22float2(w2[i]);
                sum = fmaf(wf.x, ayaka::load_as_f32(h_row, k + 2 * i, hidden_dtype), sum);
                sum = fmaf(wf.y, ayaka::load_as_f32(h_row, k + 2 * i + 1, hidden_dtype), sum);
            }
        }
    } else if (weight_format == AYAKA_WFMT_FP8_BLOCK128) {
        // Vectorized 16-byte uint4 loads (fixes 1-byte scalar reads in v2; 1 scale per 16-byte lane!).
        const uint8_t* w =
            reinterpret_cast<const uint8_t*>(head) + static_cast<int64_t>(row) * dim;
        const int32_t k_blks = (dim + 127) / 128;
        const int64_t sc_base = static_cast<int64_t>(row / 128) * k_blks;
        for (int32_t k = lane * 16; k < dim; k += 32 * 16) {
            const uint4 raw = *reinterpret_cast<const uint4*>(w + k);
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
            const float sc = ayaka::load_as_f32(head_scales, sc_base + (k >> 7), scale_dtype);
            float blk = 0.0f;
            #pragma unroll
            for (int32_t i = 0; i < 16; ++i) {
                blk = fmaf(decode_e4m3(bytes[i]), ayaka::load_as_f32(h_row, k + i, hidden_dtype), blk);
            }
            sum = fmaf(blk, sc, sum);
        }
    } else if (weight_format == AYAKA_WFMT_FP8_CHANNEL) {
        const uint8_t* w =
            reinterpret_cast<const uint8_t*>(head) + static_cast<int64_t>(row) * dim;
        const float row_sc = ayaka::load_as_f32(head_scales, row, scale_dtype);
        for (int32_t k = lane * 16; k < dim; k += 32 * 16) {
            const uint4 raw = *reinterpret_cast<const uint4*>(w + k);
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
            #pragma unroll
            for (int32_t i = 0; i < 16; ++i) {
                sum = fmaf(decode_e4m3(bytes[i]), ayaka::load_as_f32(h_row, k + i, hidden_dtype), sum);
            }
        }
        sum *= row_sc;
    } else if (weight_format == AYAKA_WFMT_INT4_G128_SYM ||
               weight_format == AYAKA_WFMT_INT4_G128_ASYM) {
        const int32_t words_k = dim >> 3;
        const int32_t num_g = dim / group_size;
        const uint32_t* qw =
            reinterpret_cast<const uint32_t*>(head) + static_cast<int64_t>(row) * words_k;
        const int64_t s_base = static_cast<int64_t>(row) * num_g;
        const uint8_t* zp_row =
            (weight_format == AYAKA_WFMT_INT4_G128_ASYM) ? (head_zeros + s_base) : nullptr;
        for (int32_t widx = lane * 4; widx < words_k; widx += 32 * 4) {
            const uint4 raw = *reinterpret_cast<const uint4*>(qw + widx);
            const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                const int32_t k0 = (widx + wi) << 3;
                const int32_t g = k0 / group_size;
                const float sc = ayaka::load_as_f32(head_scales, s_base + g, scale_dtype);
                const float zp = zp_row
                    ? static_cast<float>(static_cast<int32_t>(zp_row[g]) + zp_offset)
                    : 8.0f;
                const uint32_t word = ws[wi];
                float p = 0.0f;
                #pragma unroll
                for (int32_t j = 0; j < 8; ++j) {
                    const float q = static_cast<float>((word >> (j * 4)) & 0xFu) - zp;
                    p = fmaf(q, ayaka::load_as_f32(h_row, k0 + j, hidden_dtype), p);
                }
                sum = fmaf(p, sc, sum);
            }
        }
    } else if (weight_format == AYAKA_WFMT_MXFP4_BLK32) {
        // 16 bytes = 32 FP4 elements = 1 complete MXFP4 block per uint4 load!
        const int32_t k_bytes = dim >> 1;
        const int32_t k_blks = dim >> 5;
        const uint8_t* bp =
            reinterpret_cast<const uint8_t*>(head) + static_cast<int64_t>(row) * k_bytes;
        const uint8_t* sp =
            reinterpret_cast<const uint8_t*>(head_scales) + static_cast<int64_t>(row) * k_blks;
        for (int32_t bi = lane * 16; bi < k_bytes; bi += 32 * 16) {
            const uint4 raw = *reinterpret_cast<const uint4*>(bp + bi);
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
            const int32_t k0 = bi << 1;
            const float sc = decode_ue8m0(sp[k0 >> 5]);
            float blk = 0.0f;
            #pragma unroll
            for (int32_t i = 0; i < 16; ++i) {
                const uint8_t b = bytes[i];
                blk = fmaf(decode_e2m1(b & 0xFu), ayaka::load_as_f32(h_row, k0 + 2 * i, hidden_dtype), blk);
                blk = fmaf(decode_e2m1(b >> 4), ayaka::load_as_f32(h_row, k0 + 2 * i + 1, hidden_dtype), blk);
            }
            sum = fmaf(blk, sc, sum);
        }
    } else if (weight_format == AYAKA_WFMT_NVFP4_BLK16) {
        // 16 bytes = 32 FP4 elements = 2 NVFP4 blocks per uint4 load!
        const int32_t k_bytes = dim >> 1;
        const int32_t k_blks = dim >> 4;
        const uint8_t* bp =
            reinterpret_cast<const uint8_t*>(head) + static_cast<int64_t>(row) * k_bytes;
        const uint8_t* sp =
            reinterpret_cast<const uint8_t*>(head_scales) + static_cast<int64_t>(row) * k_blks;
        for (int32_t bi = lane * 16; bi < k_bytes; bi += 32 * 16) {
            const uint4 raw = *reinterpret_cast<const uint4*>(bp + bi);
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
            const int32_t k0 = bi << 1;
            const float sc0 = decode_e4m3(sp[k0 >> 4]);
            const float sc1 = decode_e4m3(sp[(k0 >> 4) + 1]);
            float blk0 = 0.0f, blk1 = 0.0f;
            #pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const uint8_t b0 = bytes[i];
                blk0 = fmaf(decode_e2m1(b0 & 0xFu), ayaka::load_as_f32(h_row, k0 + 2 * i, hidden_dtype), blk0);
                blk0 = fmaf(decode_e2m1(b0 >> 4), ayaka::load_as_f32(h_row, k0 + 2 * i + 1, hidden_dtype), blk0);
                const uint8_t b1 = bytes[i + 8];
                blk1 = fmaf(decode_e2m1(b1 & 0xFu), ayaka::load_as_f32(h_row, k0 + 16 + 2 * i, hidden_dtype), blk1);
                blk1 = fmaf(decode_e2m1(b1 >> 4), ayaka::load_as_f32(h_row, k0 + 16 + 2 * i + 1, hidden_dtype), blk1);
            }
            sum = fmaf(blk0, sc0, sum);
            sum = fmaf(blk1, sc1, sum);
        }
        sum *= global_scale;
    }
    return warp_sum(sum);
}

// ---------------------------------------------------------------------------
// Step 0: Project + Residual + 2-Stage Block-RHT + Split q_int8/q_int16 Pack
// ---------------------------------------------------------------------------

__global__ void project_v3_kernel(
    const void* __restrict__ hidden,
    const float* __restrict__ basis,
    float* __restrict__ projected,
    int32_t dim,
    int32_t rank,
    int32_t hidden_dtype
) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    __shared__ float scratch[kWarps];
    const void* h_row = hidden_row_ptr(hidden, b, dim, hidden_dtype);
    const float* dir = basis + static_cast<int64_t>(r) * dim;
    float sum = 0.0f;
    for (int32_t k = static_cast<int32_t>(threadIdx.x); k < dim; k += kThreads) {
        sum = fmaf(dir[k], ayaka::load_as_f32(h_row, k, hidden_dtype), sum);
    }
    sum = block_sum_256(sum, scratch);
    if (threadIdx.x == 0) {
        projected[static_cast<int64_t>(b) * rank + r] = sum;
    }
}

__global__ void residual_rht_quant_v3_kernel(
    const void* __restrict__ hidden,
    const float* __restrict__ basis,
    const float* __restrict__ mean,
    const float* __restrict__ projected,
    float* __restrict__ query_buf,
    float* __restrict__ rht_tmp,
    uint32_t* __restrict__ q_bp8,
    uint32_t* __restrict__ q_bp16_lo,
    uint32_t* __restrict__ q_bp16_hi,
    int8_t* __restrict__ q_i8,
    int8_t* __restrict__ q_i16_hi,
    int8_t* __restrict__ q_i16_lo,
    const float* __restrict__ temperature,
    const float* __restrict__ min_p,
    SharedV3* __restrict__ states,
    int32_t dim,
    int32_t rank,
    int32_t top_k,
    int32_t hidden_dtype,
    int32_t use_rht
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t words = dim >> 5;

    __shared__ float s_proj[64];
    __shared__ float s_rht[256];
    __shared__ float s_scratch[kWarps];
    __shared__ float s_mean_dot, s_h_sq, s_q_sq, s_qmax;

    const void* h_row = hidden_row_ptr(hidden, b, dim, hidden_dtype);
    const float* proj_b = projected + static_cast<int64_t>(b) * rank;
    float* q_b = query_buf + static_cast<int64_t>(b) * dim;
    float* tmp_b = rht_tmp + static_cast<int64_t>(b) * dim;

    if (tid < rank) s_proj[tid] = proj_b[tid];
    __syncthreads();

    // 1. Compute residual q = h - P^T (P h), mean_dot, ||h||^2, ||q||^2.
    float md = 0.0f, h_sq = 0.0f, q_sq = 0.0f;
    for (int32_t k = tid; k < dim; k += kThreads) {
        const float h = ayaka::load_as_f32(h_row, k, hidden_dtype);
        float inside = 0.0f;
        for (int32_t r = 0; r < rank; ++r) {
            inside = fmaf(basis[static_cast<int64_t>(r) * dim + k], s_proj[r], inside);
        }
        const float q = h - inside;
        q_b[k] = q;
        md = fmaf(mean[k], h, md);
        h_sq = fmaf(h, h, h_sq);
        q_sq = fmaf(q, q, q_sq);
    }
    md = block_sum_256(md, s_scratch);
    __syncthreads();
    h_sq = block_sum_256(h_sq, s_scratch);
    __syncthreads();
    q_sq = block_sum_256(q_sq, s_scratch);
    if (tid == 0) {
        s_mean_dot = md;
        s_h_sq = h_sq;
        s_q_sq = q_sq;
    }
    __syncthreads();

    // 2. Optional 2-Stage Strided Block-RHT (H_256 x 2) when dim >= 256 and dim % 256 == 0.
    if (use_rht != 0 && dim >= 256 && (dim & 255) == 0) {
        const int32_t n_blks = dim >> 8;
        if (n_blks == 1) {
            s_rht[tid] = q_b[tid] * rht_sign(kRhtSeed1, tid);
            __syncthreads();
            fwht_256(s_rht, tid);
            q_b[tid] = s_rht[tid];
        } else {
            // Stage 1: block-local H_256 with s1, writing transposed into tmp_b[j * n_blks + blk].
            for (int32_t blk = 0; blk < n_blks; ++blk) {
                const int32_t idx = (blk << 8) + tid;
                s_rht[tid] = q_b[idx] * rht_sign(kRhtSeed1, idx);
                __syncthreads();
                fwht_256(s_rht, tid);
                tmp_b[tid * n_blks + blk] = s_rht[tid];
            }
            __syncthreads();
            // Stage 2: strided H_256 with s2 across all blocks, writing back into q_b.
            for (int32_t blk = 0; blk < n_blks; ++blk) {
                const int32_t idx = (blk << 8) + tid;
                s_rht[tid] = tmp_b[idx] * rht_sign(kRhtSeed2, idx);
                __syncthreads();
                fwht_256(s_rht, tid);
                q_b[idx] = s_rht[tid];
            }
        }
        __syncthreads();
    }

    // 3. Find max(|q_rot|) for exact q_int8 and q_int16 quantization.
    float qm = 0.0f;
    for (int32_t k = tid; k < dim; k += kThreads) {
        const float a = fabsf(q_b[k]);
        if (a > qm || !(a == a)) qm = a;
    }
    #pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        const float o = __shfl_down_sync(0xFFFFFFFFu, qm, off);
        if (o > qm || !(o == o)) qm = o;
    }
    if (lane == 0) s_scratch[warp] = qm;
    __syncthreads();
    if (tid == 0) {
        float best = s_scratch[0];
        #pragma unroll
        for (int32_t i = 1; i < kWarps; ++i) {
            if (s_scratch[i] > best || !(s_scratch[i] == s_scratch[i])) best = s_scratch[i];
        }
        s_qmax = best;
    }
    __syncthreads();

    const float qmax = s_qmax;
    const bool valid_scale = (qmax > 0.0f) && isfinite(qmax) && isfinite(s_q_sq);
    const float q8_scale = valid_scale ? (qmax / 127.0f) : 0.0f;
    const float inv_q8 = valid_scale ? (127.0f / qmax) : 0.0f;
    // Clamp q16 to [-32639, +32639] so 2-limb signed s8 split hi=(q+128)>>8, lo=q-(hi<<8) fits int8!
    const float q16_scale = valid_scale ? (qmax / 32639.0f) : 0.0f;
    const float inv_q16 = valid_scale ? (32639.0f / qmax) : 0.0f;

    uint32_t* bp8_b = q_bp8 + static_cast<int64_t>(b) * 8 * words;
    uint32_t* bp16_lo_b = q_bp16_lo + static_cast<int64_t>(b) * 8 * words;
    uint32_t* bp16_hi_b = q_bp16_hi + static_cast<int64_t>(b) * 8 * words;
    int8_t* qi8_b = q_i8 + static_cast<int64_t>(b) * dim;
    int8_t* qi16_hi_b = q_i16_hi + static_cast<int64_t>(b) * dim;
    int8_t* qi16_lo_b = q_i16_lo + static_cast<int64_t>(b) * dim;

    float qh8_sq = 0.0f, dq8_sq = 0.0f;
    float qh16_sq = 0.0f, dq16_sq = 0.0f, qdiff_sq = 0.0f;
    for (int32_t w = warp; w < words; w += kWarps) {
        const int32_t idx = (w << 5) + lane;
        const float qv = q_b[idx];
        int32_t qi8 = 0, qi16 = 0;
        if (valid_scale) {
            qi8 = max(-127, min(127, __float2int_rn(qv * inv_q8)));
            qi16 = max(-32639, min(32639, __float2int_rn(qv * inv_q16)));
        }
        const float qh8 = static_cast<float>(qi8) * q8_scale;
        const float dq8 = qv - qh8;
        qh8_sq = fmaf(qh8, qh8, qh8_sq);
        dq8_sq = fmaf(dq8, dq8, dq8_sq);

        const float qh16 = static_cast<float>(qi16) * q16_scale;
        const float dq16 = qv - qh16;
        const float qdiff = qh16 - qh8;
        qh16_sq = fmaf(qh16, qh16, qh16_sq);
        dq16_sq = fmaf(dq16, dq16, dq16_sq);
        qdiff_sq = fmaf(qdiff, qdiff, qdiff_sq);

        qi8_b[idx] = static_cast<int8_t>(qi8);
        const int32_t qhi = (qi16 + 128) >> 8;
        const int32_t qlo = qi16 - (qhi << 8);
        qi16_hi_b[idx] = static_cast<int8_t>(qhi);
        qi16_lo_b[idx] = static_cast<int8_t>(qlo);

        const uint32_t u8 = static_cast<uint32_t>(qi8 + 128);
        const uint32_t u16 = static_cast<uint32_t>(qi16 + 32768);
        #pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
            const uint32_t m8 = __ballot_sync(0xFFFFFFFFu, (u8 >> j) & 1u);
            const uint32_t m16_lo = __ballot_sync(0xFFFFFFFFu, (u16 >> j) & 1u);
            const uint32_t m16_hi = __ballot_sync(0xFFFFFFFFu, (u16 >> (j + 8)) & 1u);
            if (lane == 0) {
                bp8_b[j * words + w] = m8;
                bp16_lo_b[j * words + w] = m16_lo;
                bp16_hi_b[j * words + w] = m16_hi;
            }
        }
    }

    qh8_sq = block_sum_256(qh8_sq, s_scratch);
    __syncthreads();
    dq8_sq = block_sum_256(dq8_sq, s_scratch);
    __syncthreads();
    qh16_sq = block_sum_256(qh16_sq, s_scratch);
    __syncthreads();
    dq16_sq = block_sum_256(dq16_sq, s_scratch);
    __syncthreads();
    qdiff_sq = block_sum_256(qdiff_sq, s_scratch);

    if (tid == 0) {
        SharedV3* st = &states[b];
        const float lost = static_cast<float>(dim) * FLT_MIN;
        const float q_norm = isfinite(s_q_sq) ? sqrtf(s_q_sq + lost) : INFINITY;
        const float h_norm = isfinite(s_h_sq) ? sqrtf(s_h_sq + lost) : INFINITY;
        st->mean_dot = s_mean_dot;
        st->q8_scale = q8_scale;
        st->q16_scale = q16_scale;
        st->hidden_norm = h_norm;
        // Add tiny 1e-5 * q_norm slack to cover FP32 butterfly rounding of 2-stage RHT.
        const float rht_slack = (use_rht != 0) ? (1e-5f * q_norm) : 0.0f;
        st->q_hat8_norm = valid_scale ? fmaxf(sqrtf(qh8_sq + lost), q_norm) : q_norm;
        st->q_dq8_norm = valid_scale ? (sqrtf(dq8_sq + lost) + rht_slack) : q_norm;
        st->q_hat16_norm = valid_scale ? fmaxf(sqrtf(qh16_sq + lost), q_norm) : q_norm;
        st->q_dq16_norm = valid_scale ? (sqrtf(dq16_sq + lost) + rht_slack) : q_norm;
        st->q_diff_8_16_norm = valid_scale ? sqrtf(qdiff_sq + lost) : 0.0f;
        st->best_exact = ordered(-INFINITY);
        st->tier0_exact = ordered(-INFINITY);
        st->survivors = 0;
        st->surv1_count = 0;
        st->surv2_count = 0;
        st->surv3_count = 0;
        st->surv4_count = 0;
        st->beat_count = 0;
        st->overflow = 0;
        st->reseed_count = 0;
        st->winner = 0ULL;
        float delta = 0.0f;
        if (top_k == 0) {
            delta = -INFINITY;
            if (temperature != nullptr && min_p != nullptr) {
                const float tv = temperature[b];
                const float mv = min_p[b];
                if (tv > 0.0f && mv > 0.0f && mv <= 1.0f) {
                    // Conservative slack ensures a strict superset of dense min_p;
                    // ayaka_fused_sample then applies the exact PR #372 min_p predicate.
                    delta = tv * logf(mv) - fmaxf(1e-2f * tv, 1e-2f);
                }
            }
        }
        st->minp_delta = delta;
        for (int32_t i = 0; i < AYAKA_PRUNED_HEAD_MAX_TOPK; ++i) {
            st->topk_keys[i] = 0ULL;
        }
    }
}

// ---------------------------------------------------------------------------
// Step 1: Tier-0 Hot-Vocab Exact Seed (Warp-Per-Row uint4, before Pass 1!)
// ---------------------------------------------------------------------------

__global__ void tier0_seed_eval_v3_kernel(
    const void* __restrict__ head,
    const void* __restrict__ head_scales,
    const uint8_t* __restrict__ head_zeros,
    const void* __restrict__ hidden,
    const int32_t* __restrict__ tier0_rows,
    int32_t num_tier0,
    const uint32_t* __restrict__ token_bitmask,
    int32_t mask_words,
    uint64_t* __restrict__ tier0_keys,
    float* __restrict__ tier0_logits,
    SharedV3* __restrict__ states,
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
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t warp_id = static_cast<int32_t>(blockIdx.x) * kWarps + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    if (warp_id >= num_tier0) return;

    const int32_t row = tier0_rows[warp_id];
    const uint32_t* mask_b = token_bitmask ? (token_bitmask + static_cast<int64_t>(b) * mask_words) : nullptr;
    uint64_t* keys_b = tier0_keys + static_cast<int64_t>(b) * kMaxTier0;
    float* logits_b = tier0_logits + static_cast<int64_t>(b) * kMaxTier0;

    if (!is_token_allowed(mask_b, row)) {
        if (lane == 0 && top_k > 1) {
            keys_b[warp_id] = 0ULL;
            logits_b[warp_id] = -INFINITY;
        }
        return;
    }

    const void* h_row = hidden_row_ptr(hidden, b, dim, hidden_dtype);
    const float raw = warp_exact_logit_fmt(
        head, head_scales, head_zeros, h_row, row, dim,
        weight_format, hidden_dtype, scale_dtype, group_size, zp_offset, global_scale
    );
    const float logit = apply_softcap(raw, logit_softcap);
    const int32_t cmp_dtype = (logit_softcap > 0.0f) ? AYAKA_DTYPE_FP32 : hidden_dtype;
    if (lane == 0) {
        if (logit == logit) {
            const uint64_t key = winner_key_dtype(logit, row, cmp_dtype);
            if (top_k <= 1) {
                const float best_v = (top_k == 0) ? key_to_logit(key) : logit;
                atomicMax(&states[b].best_exact, ordered(best_v));
                atomicMax(&states[b].tier0_exact, ordered(best_v));
                atomicMax(reinterpret_cast<unsigned long long*>(&states[b].winner),
                          static_cast<unsigned long long>(key));
            } else {
                keys_b[warp_id] = key;
                logits_b[warp_id] = logit;
            }
        } else if (top_k > 1) {
            keys_b[warp_id] = 0ULL;
            logits_b[warp_id] = -INFINITY;
        }
    }
}

__global__ void tier0_sort_v3_kernel(
    const uint64_t* __restrict__ tier0_keys,
    int32_t num_tier0,
    SharedV3* __restrict__ states,
    int32_t top_k
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    __shared__ uint64_t s_k[kMaxTier0];

    const uint64_t* keys_b = tier0_keys + static_cast<int64_t>(b) * kMaxTier0;
    for (int32_t i = tid; i < num_tier0; i += kThreads) {
        s_k[i] = keys_b[i];
    }
    __syncthreads();
    bitonic_sort_u64_desc(s_k, num_tier0);

    if (tid == 0) {
        int32_t keep = 0;
        int32_t prev_row = -1;
        float kth_logit = -INFINITY;
        for (int32_t i = 0; i < num_tier0 && keep < top_k; ++i) {
            const uint64_t key = s_k[i];
            if (key == 0ULL) break;
            const int32_t r = key_to_row(key);
            if (keep > 0 && r == prev_row) continue;
            states[b].topk_keys[keep] = key;
            kth_logit = key_to_logit(key);
            prev_row = r;
            ++keep;
        }
        if (keep > 0) states[b].winner = states[b].topk_keys[0];
        const int32_t ord_k = (keep >= top_k) ? ordered(kth_logit) : ordered(-INFINITY);
        states[b].best_exact = ord_k;
        states[b].tier0_exact = ord_k;
    }
}

// ---------------------------------------------------------------------------
// Step 2: Shared-plane0 Pass 1 (B = 1..4 reads plane0 & coords ONCE!)
// ---------------------------------------------------------------------------

// Fast path A (SM80..90a): 8-bit q_bp8 -> 1 mma_m16n8k256_b1_xor per query per k-tile!
template <int32_t B>
__global__ void pass1_plane0_b1_v3_kernel(
    const uint32_t* __restrict__ plane0_tiled,
    const int8_t* __restrict__ coords,
    const float4* __restrict__ meta1,
    const float* __restrict__ projected,
    const uint32_t* __restrict__ q_bp8,
    const uint32_t* __restrict__ token_bitmask,
    int32_t mask_words,
    const SharedV3* __restrict__ states,
    float* __restrict__ base_buf,
    float* __restrict__ d0_buf,
    float* __restrict__ upper1,
    float* __restrict__ block_est,
    int32_t* __restrict__ block_row,
    int32_t vocab,
    int32_t dim,
    int32_t rank,
    int32_t hidden_dtype,
    float logit_softcap
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1000)
    extern __shared__ uint32_t smem_raw[];
    const int32_t words = dim >> 5;
    const int32_t k_tiles = dim >> 8;
    // Pack q_bp8 for all B queries into [B][k_tiles][32] uint2 (half the SMEM of 16-bit v2!).
    uint2* s_q_u2 = reinterpret_cast<uint2*>(smem_raw);
    float* s_proj = reinterpret_cast<float*>(s_q_u2 + B * k_tiles * 32);
    float* s_best_est = s_proj + B * rank;
    int32_t* s_best_row = reinterpret_cast<int32_t*>(s_best_est + B * kPass1Warps);

    const int32_t total_q = B * k_tiles * 32;
    for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total_q; idx += static_cast<int32_t>(blockDim.x)) {
        const int32_t b = idx / (k_tiles * 32);
        const int32_t rem = idx - b * k_tiles * 32;
        const int32_t kt = rem >> 5;
        const int32_t ln = rem & 31;
        const int32_t lg = ln >> 2;
        const int32_t lt = ln & 3;
        const int32_t kw = kt * 8;
        const uint32_t* bp = q_bp8 + static_cast<int64_t>(b) * 8 * words;
        s_q_u2[idx] = make_uint2(bp[lg * words + kw + lt], bp[lg * words + kw + 4 + lt]);
    }
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < B * rank; i += static_cast<int32_t>(blockDim.x)) {
        s_proj[i] = projected[i];
    }
    __syncthreads();

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const int32_t tile16 = static_cast<int32_t>(blockIdx.x) * kPass1Warps + warp;
    const int32_t row_base = tile16 * 16;

    float warp_be[B];
    int32_t warp_br[B];
    #pragma unroll
    for (int32_t b = 0; b < B; ++b) {
        warp_be[b] = -INFINITY;
        warp_br[b] = -1;
    }

    if (row_base < vocab) {
        int32_t d0[B], d1[B], d2[B], d3[B];
        #pragma unroll
        for (int32_t b = 0; b < B; ++b) {
            d0[b] = d1[b] = d2[b] = d3[b] = 0;
        }
        int32_t pop0 = 0, pop1 = 0;
        const uint4* tile_u4 = reinterpret_cast<const uint4*>(plane0_tiled)
            + static_cast<int64_t>(tile16) * (static_cast<int64_t>(k_tiles) * 32);

        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            const uint4 a = ayaka::ptx::ld_global_evict_first_u4(&tile_u4[kt * 32 + lane]);
            pop0 += __popc(a.x) + __popc(a.z);
            pop1 += __popc(a.y) + __popc(a.w);
            #pragma unroll
            for (int32_t b = 0; b < B; ++b) {
                const uint2 q = s_q_u2[(b * k_tiles + kt) * 32 + lane];
                ayaka::ptx::mma_m16n8k256_b1_xor(d0[b], d1[b], d2[b], d3[b], a.x, a.y, a.z, a.w, q.x, q.y);
            }
        }

        const int32_t sh_e = 2 * t;
        const int32_t sh_o = 2 * t + 1;
        int32_t lo_r0[B], lo_r1[B];
        #pragma unroll
        for (int32_t b = 0; b < B; ++b) {
            lo_r0[b] = (d0[b] << sh_e) + (d1[b] << sh_o);
            lo_r1[b] = (d2[b] << sh_e) + (d3[b] << sh_o);
        }

        const int32_t r0 = row_base + g;
        const int32_t r1 = row_base + g + 8;
        float c0[B], c1[B];
        #pragma unroll
        for (int32_t b = 0; b < B; ++b) {
            c0[b] = 0.0f;
            c1[b] = 0.0f;
        }
        if (r0 < vocab) {
            const int8_t* cp0 = coords + static_cast<int64_t>(r0) * rank;
            for (int32_t k = t * 16; k < rank; k += 64) {
                const uint4 raw = *reinterpret_cast<const uint4*>(cp0 + k);
                const int8_t* p = reinterpret_cast<const int8_t*>(&raw);
                #pragma unroll
                for (int32_t b = 0; b < B; ++b) {
                    const float* sp = s_proj + b * rank + k;
                    #pragma unroll
                    for (int32_t i = 0; i < 16; ++i) {
                        c0[b] = fmaf(static_cast<float>(p[i]), sp[i], c0[b]);
                    }
                }
            }
        }
        if (r1 < vocab) {
            const int8_t* cp1 = coords + static_cast<int64_t>(r1) * rank;
            for (int32_t k = t * 16; k < rank; k += 64) {
                const uint4 raw = *reinterpret_cast<const uint4*>(cp1 + k);
                const int8_t* p = reinterpret_cast<const int8_t*>(&raw);
                #pragma unroll
                for (int32_t b = 0; b < B; ++b) {
                    const float* sp = s_proj + b * rank + k;
                    #pragma unroll
                    for (int32_t i = 0; i < 16; ++i) {
                        c1[b] = fmaf(static_cast<float>(p[i]), sp[i], c1[b]);
                    }
                }
            }
        }

        #pragma unroll
        for (int32_t mask = 2; mask >= 1; mask >>= 1) {
            pop0 += __shfl_xor_sync(0xFFFFFFFFu, pop0, mask);
            pop1 += __shfl_xor_sync(0xFFFFFFFFu, pop1, mask);
            #pragma unroll
            for (int32_t b = 0; b < B; ++b) {
                lo_r0[b] += __shfl_xor_sync(0xFFFFFFFFu, lo_r0[b], mask);
                lo_r1[b] += __shfl_xor_sync(0xFFFFFFFFu, lo_r1[b], mask);
                c0[b] += __shfl_xor_sync(0xFFFFFFFFu, c0[b], mask);
                c1[b] += __shfl_xor_sync(0xFFFFFFFFu, c1[b], mask);
            }
        }

        if (t == 0) {
            const float4 m0 = (r0 < vocab) ? meta1[r0] : make_float4(0, 0, 0, 0);
            const float4 m1 = (r1 < vocab) ? meta1[r1] : make_float4(0, 0, 0, 0);
            // Exact Pythagorean upper bound on rad0 = sqrt(rad1^2 + D * s1^2) from meta1 alone!
            const float rad0_0 = sqrtf(fmaf(m0.y * m0.y, static_cast<float>(dim), m0.z * m0.z)) * 1.002f;
            const float rad0_1 = sqrtf(fmaf(m1.y * m1.y, static_cast<float>(dim), m1.z * m1.z)) * 1.002f;

            #pragma unroll
            for (int32_t b = 0; b < B; ++b) {
                const SharedV3& st = states[b];
                const float edge0 = effective_edge(st.tier0_exact, st.minp_delta, logit_softcap, hidden_dtype);
                const uint32_t* mask_b =
                    token_bitmask ? (token_bitmask + static_cast<int64_t>(b) * mask_words) : nullptr;
                const int64_t v_off = static_cast<int64_t>(b) * vocab;

                if (r0 < vocab) {
                    if (is_token_allowed(mask_b, r0)) {
                        const float base = st.mean_dot + m0.x * c0[b];
                        const float dv = static_cast<float>(128 * dim - pop0 - lo_r0[b]) * st.q8_scale;
                        const float est1 = base + m0.y * dv;
                        const float up1 = est1 + m0.z * st.q_hat8_norm + rad0_0 * st.q_dq8_norm + m0.w * st.hidden_norm;
                        warp_be[b] = est1;
                        warp_br[b] = r0;
                        if (!(up1 < edge0)) {
                            base_buf[v_off + r0] = base;
                            d0_buf[v_off + r0] = dv;
                            upper1[v_off + r0] = up1;
                        } else {
                            upper1[v_off + r0] = -INFINITY;
                        }
                    } else {
                        upper1[v_off + r0] = -INFINITY;
                    }
                }
                if (r1 < vocab) {
                    if (is_token_allowed(mask_b, r1)) {
                        const float base = st.mean_dot + m1.x * c1[b];
                        const float dv = static_cast<float>(128 * dim - pop1 - lo_r1[b]) * st.q8_scale;
                        const float est1 = base + m1.y * dv;
                        const float up1 = est1 + m1.z * st.q_hat8_norm + rad0_1 * st.q_dq8_norm + m1.w * st.hidden_norm;
                        if (est1 > warp_be[b]) {
                            warp_be[b] = est1;
                            warp_br[b] = r1;
                        }
                        if (!(up1 < edge0)) {
                            base_buf[v_off + r1] = base;
                            d0_buf[v_off + r1] = dv;
                            upper1[v_off + r1] = up1;
                        } else {
                            upper1[v_off + r1] = -INFINITY;
                        }
                    } else {
                        upper1[v_off + r1] = -INFINITY;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int32_t b = 0; b < B; ++b) {
        #pragma unroll
        for (int32_t mask = 16; mask >= 4; mask >>= 1) {
            const float oe = __shfl_xor_sync(0xFFFFFFFFu, warp_be[b], mask);
            const int32_t orow = __shfl_xor_sync(0xFFFFFFFFu, warp_br[b], mask);
            if (oe > warp_be[b]) {
                warp_be[b] = oe;
                warp_br[b] = orow;
            }
        }
        if (lane == 0) {
            s_best_est[b * kPass1Warps + warp] = warp_be[b];
            s_best_row[b * kPass1Warps + warp] = warp_br[b];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int32_t scan_blocks = static_cast<int32_t>(gridDim.x);
        #pragma unroll
        for (int32_t b = 0; b < B; ++b) {
            float be = s_best_est[b * kPass1Warps + 0];
            int32_t br = s_best_row[b * kPass1Warps + 0];
            #pragma unroll
            for (int32_t i = 1; i < kPass1Warps; ++i) {
                if (s_best_est[b * kPass1Warps + i] > be) {
                    be = s_best_est[b * kPass1Warps + i];
                    br = s_best_row[b * kPass1Warps + i];
                }
            }
            block_est[static_cast<int64_t>(b) * scan_blocks + blockIdx.x] = be;
            block_row[static_cast<int64_t>(b) * scan_blocks + blockIdx.x] = br;
        }
    }
#endif
}

// Fast path A2 (SM80..90a, H >= 4096): full 16-bit q_bp16 Pass 1 (reads plane0 ONCE -> zero
// Stage-4 plane0/plane1 re-reads and zero q_diff_8_16 slack in fused23/Stage 3!).
template <int32_t B>
__global__ void pass1_plane0_b1_q16_kernel(
    const uint32_t* __restrict__ plane0_tiled,
    const int8_t* __restrict__ coords,
    const float4* __restrict__ meta1,
    const float* __restrict__ projected,
    const uint32_t* __restrict__ q_bp16_lo,
    const uint32_t* __restrict__ q_bp16_hi,
    const uint32_t* __restrict__ token_bitmask,
    int32_t mask_words,
    const SharedV3* __restrict__ states,
    float* __restrict__ base_buf,
    float* __restrict__ d0_buf,
    float* __restrict__ upper1,
    float* __restrict__ block_est,
    int32_t* __restrict__ block_row,
    int32_t vocab,
    int32_t dim,
    int32_t rank,
    int32_t hidden_dtype,
    float logit_softcap
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1000)
    extern __shared__ uint32_t smem_raw[];
    const int32_t b_base = (B == 1) ? static_cast<int32_t>(blockIdx.y) : 0;
    const int32_t words = dim >> 5;
    const int32_t k_tiles = dim >> 8;
    const int32_t lanes_per_b = k_tiles * 32;
    uint4* s_q_u4 = reinterpret_cast<uint4*>(smem_raw);
    float* s_proj = reinterpret_cast<float*>(s_q_u4 + B * lanes_per_b);
    float* s_best_est = s_proj + B * rank;
    int32_t* s_best_row = reinterpret_cast<int32_t*>(s_best_est + B * kPass1Warps);

    const int32_t total_q = B * lanes_per_b;
    for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total_q; idx += static_cast<int32_t>(blockDim.x)) {
        const int32_t bi = idx / lanes_per_b;
        const int32_t rem = idx - bi * lanes_per_b;
        const int32_t kt = rem >> 5;
        const int32_t ln = rem & 31;
        const int32_t lg = ln >> 2;
        const int32_t lt = ln & 3;
        const int32_t kw = kt * 8;
        const int32_t b = b_base + bi;
        const uint32_t* bplo = q_bp16_lo + static_cast<int64_t>(b) * 8 * words;
        const uint32_t* bphi = q_bp16_hi + static_cast<int64_t>(b) * 8 * words;
        s_q_u4[idx] = make_uint4(
            bplo[lg * words + kw + lt], bplo[lg * words + kw + 4 + lt],
            bphi[lg * words + kw + lt], bphi[lg * words + kw + 4 + lt]
        );
    }
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < B * rank; i += static_cast<int32_t>(blockDim.x)) {
        const int32_t bi = i / rank;
        const int32_t k = i - bi * rank;
        s_proj[i] = projected[static_cast<int64_t>(b_base + bi) * rank + k];
    }
    __syncthreads();

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const int32_t tile16 = static_cast<int32_t>(blockIdx.x) * kPass1Warps + warp;
    const int32_t row_base = tile16 * 16;

    float warp_be[B];
    int32_t warp_br[B];
    #pragma unroll
    for (int32_t bi = 0; bi < B; ++bi) {
        warp_be[bi] = -INFINITY;
        warp_br[bi] = -1;
    }

    if (row_base < vocab) {
        int32_t dlo0[B], dlo1[B], dlo2[B], dlo3[B];
        int32_t dhi0[B], dhi1[B], dhi2[B], dhi3[B];
        #pragma unroll
        for (int32_t bi = 0; bi < B; ++bi) {
            dlo0[bi] = dlo1[bi] = dlo2[bi] = dlo3[bi] = 0;
            dhi0[bi] = dhi1[bi] = dhi2[bi] = dhi3[bi] = 0;
        }
        int32_t pop0 = 0, pop1 = 0;
        const uint4* tile_u4 = reinterpret_cast<const uint4*>(plane0_tiled)
            + static_cast<int64_t>(tile16) * (static_cast<int64_t>(k_tiles) * 32);

        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            const uint4 a = ayaka::ptx::ld_global_evict_first_u4(&tile_u4[kt * 32 + lane]);
            pop0 += __popc(a.x) + __popc(a.z);
            pop1 += __popc(a.y) + __popc(a.w);
            #pragma unroll
            for (int32_t bi = 0; bi < B; ++bi) {
                const uint4 q = s_q_u4[bi * lanes_per_b + kt * 32 + lane];
                ayaka::ptx::mma_m16n8k256_b1_xor(
                    dlo0[bi], dlo1[bi], dlo2[bi], dlo3[bi], a.x, a.y, a.z, a.w, q.x, q.y
                );
                ayaka::ptx::mma_m16n8k256_b1_xor(
                    dhi0[bi], dhi1[bi], dhi2[bi], dhi3[bi], a.x, a.y, a.z, a.w, q.z, q.w
                );
            }
        }

        const int32_t sh_e = 2 * t;
        const int32_t sh_o = 2 * t + 1;
        int32_t lo_r0[B], lo_r1[B], hi_r0[B], hi_r1[B];
        #pragma unroll
        for (int32_t bi = 0; bi < B; ++bi) {
            lo_r0[bi] = (dlo0[bi] << sh_e) + (dlo1[bi] << sh_o);
            lo_r1[bi] = (dlo2[bi] << sh_e) + (dlo3[bi] << sh_o);
            hi_r0[bi] = (dhi0[bi] << sh_e) + (dhi1[bi] << sh_o);
            hi_r1[bi] = (dhi2[bi] << sh_e) + (dhi3[bi] << sh_o);
        }

        const int32_t r0 = row_base + g;
        const int32_t r1 = row_base + g + 8;
        float c0[B], c1[B];
        #pragma unroll
        for (int32_t bi = 0; bi < B; ++bi) {
            c0[bi] = 0.0f;
            c1[bi] = 0.0f;
        }
        if (r0 < vocab) {
            const int8_t* cp0 = coords + static_cast<int64_t>(r0) * rank;
            for (int32_t k = t * 16; k < rank; k += 64) {
                const uint4 raw = *reinterpret_cast<const uint4*>(cp0 + k);
                const int8_t* p = reinterpret_cast<const int8_t*>(&raw);
                #pragma unroll
                for (int32_t bi = 0; bi < B; ++bi) {
                    const float* sp = s_proj + bi * rank + k;
                    #pragma unroll
                    for (int32_t i = 0; i < 16; ++i) {
                        c0[bi] = fmaf(static_cast<float>(p[i]), sp[i], c0[bi]);
                    }
                }
            }
        }
        if (r1 < vocab) {
            const int8_t* cp1 = coords + static_cast<int64_t>(r1) * rank;
            for (int32_t k = t * 16; k < rank; k += 64) {
                const uint4 raw = *reinterpret_cast<const uint4*>(cp1 + k);
                const int8_t* p = reinterpret_cast<const int8_t*>(&raw);
                #pragma unroll
                for (int32_t bi = 0; bi < B; ++bi) {
                    const float* sp = s_proj + bi * rank + k;
                    #pragma unroll
                    for (int32_t i = 0; i < 16; ++i) {
                        c1[bi] = fmaf(static_cast<float>(p[i]), sp[i], c1[bi]);
                    }
                }
            }
        }

        #pragma unroll
        for (int32_t mask = 2; mask >= 1; mask >>= 1) {
            pop0 += __shfl_xor_sync(0xFFFFFFFFu, pop0, mask);
            pop1 += __shfl_xor_sync(0xFFFFFFFFu, pop1, mask);
            #pragma unroll
            for (int32_t bi = 0; bi < B; ++bi) {
                lo_r0[bi] += __shfl_xor_sync(0xFFFFFFFFu, lo_r0[bi], mask);
                lo_r1[bi] += __shfl_xor_sync(0xFFFFFFFFu, lo_r1[bi], mask);
                hi_r0[bi] += __shfl_xor_sync(0xFFFFFFFFu, hi_r0[bi], mask);
                hi_r1[bi] += __shfl_xor_sync(0xFFFFFFFFu, hi_r1[bi], mask);
                c0[bi] += __shfl_xor_sync(0xFFFFFFFFu, c0[bi], mask);
                c1[bi] += __shfl_xor_sync(0xFFFFFFFFu, c1[bi], mask);
            }
        }

        if (t == 0) {
            const float4 m0 = (r0 < vocab) ? meta1[r0] : make_float4(0, 0, 0, 0);
            const float4 m1 = (r1 < vocab) ? meta1[r1] : make_float4(0, 0, 0, 0);
            const float rad0_0 = sqrtf(fmaf(m0.y * m0.y, static_cast<float>(dim), m0.z * m0.z)) * 1.002f;
            const float rad0_1 = sqrtf(fmaf(m1.y * m1.y, static_cast<float>(dim), m1.z * m1.z)) * 1.002f;

            #pragma unroll
            for (int32_t bi = 0; bi < B; ++bi) {
                const int32_t b = b_base + bi;
                const SharedV3& st = states[b];
                const float edge0 = effective_edge(st.tier0_exact, st.minp_delta, logit_softcap, hidden_dtype);
                const uint32_t* mask_b =
                    token_bitmask ? (token_bitmask + static_cast<int64_t>(b) * mask_words) : nullptr;
                const int64_t v_off = static_cast<int64_t>(b) * vocab;

                if (r0 < vocab) {
                    if (is_token_allowed(mask_b, r0)) {
                        const float base = st.mean_dot + m0.x * c0[bi];
                        const float dv = static_cast<float>(32768 * dim - pop0 - lo_r0[bi] - (hi_r0[bi] << 8)) * st.q16_scale;
                        const float est1 = base + m0.y * dv;
                        const float up1 = est1 + m0.z * st.q_hat16_norm + rad0_0 * st.q_dq16_norm + m0.w * st.hidden_norm;
                        warp_be[bi] = est1;
                        warp_br[bi] = r0;
                        if (!(up1 < edge0)) {
                            base_buf[v_off + r0] = base;
                            d0_buf[v_off + r0] = dv;
                            upper1[v_off + r0] = up1;
                        } else {
                            upper1[v_off + r0] = -INFINITY;
                        }
                    } else {
                        upper1[v_off + r0] = -INFINITY;
                    }
                }
                if (r1 < vocab) {
                    if (is_token_allowed(mask_b, r1)) {
                        const float base = st.mean_dot + m1.x * c1[bi];
                        const float dv = static_cast<float>(32768 * dim - pop1 - lo_r1[bi] - (hi_r1[bi] << 8)) * st.q16_scale;
                        const float est1 = base + m1.y * dv;
                        const float up1 = est1 + m1.z * st.q_hat16_norm + rad0_1 * st.q_dq16_norm + m1.w * st.hidden_norm;
                        if (est1 > warp_be[bi]) {
                            warp_be[bi] = est1;
                            warp_br[bi] = r1;
                        }
                        if (!(up1 < edge0)) {
                            base_buf[v_off + r1] = base;
                            d0_buf[v_off + r1] = dv;
                            upper1[v_off + r1] = up1;
                        } else {
                            upper1[v_off + r1] = -INFINITY;
                        }
                    } else {
                        upper1[v_off + r1] = -INFINITY;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int32_t bi = 0; bi < B; ++bi) {
        #pragma unroll
        for (int32_t mask = 16; mask >= 4; mask >>= 1) {
            const float oe = __shfl_xor_sync(0xFFFFFFFFu, warp_be[bi], mask);
            const int32_t orow = __shfl_xor_sync(0xFFFFFFFFu, warp_br[bi], mask);
            if (oe > warp_be[bi]) {
                warp_be[bi] = oe;
                warp_br[bi] = orow;
            }
        }
        if (lane == 0) {
            s_best_est[bi * kPass1Warps + warp] = warp_be[bi];
            s_best_row[bi * kPass1Warps + warp] = warp_br[bi];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int32_t scan_blocks = static_cast<int32_t>(gridDim.x);
        #pragma unroll
        for (int32_t bi = 0; bi < B; ++bi) {
            float be = s_best_est[bi * kPass1Warps + 0];
            int32_t br = s_best_row[bi * kPass1Warps + 0];
            #pragma unroll
            for (int32_t i = 1; i < kPass1Warps; ++i) {
                if (s_best_est[bi * kPass1Warps + i] > be) {
                    be = s_best_est[bi * kPass1Warps + i];
                    br = s_best_row[bi * kPass1Warps + i];
                }
            }
            const int32_t b = b_base + bi;
            block_est[static_cast<int64_t>(b) * scan_blocks + blockIdx.x] = be;
            block_row[static_cast<int64_t>(b) * scan_blocks + blockIdx.x] = br;
        }
    }
#endif
}

// Fast path B (Blackwell SM100/120 & force_s8 on SM80+): 1 mma_m16n8k32_s8 computes ALL B=1..4 queries at once!
template <int32_t B>
__global__ void pass1_plane0_s8_v3_kernel(
    const uint32_t* __restrict__ plane0_tiled,
    const int8_t* __restrict__ coords,
    const float4* __restrict__ meta1,
    const float* __restrict__ projected,
    const int8_t* __restrict__ q_i8,
    const uint32_t* __restrict__ token_bitmask,
    int32_t mask_words,
    const SharedV3* __restrict__ states,
    float* __restrict__ base_buf,
    float* __restrict__ d0_buf,
    float* __restrict__ upper1,
    float* __restrict__ block_est,
    int32_t* __restrict__ block_row,
    int32_t vocab,
    int32_t dim,
    int32_t rank,
    int32_t hidden_dtype,
    float logit_softcap
) {
#if AYAKA_HAS_SM80
    extern __shared__ uint32_t smem_raw[];
    const int32_t q_u32_per_row = dim >> 2;
    const int32_t k_tiles = dim >> 8;
    uint32_t* s_q8 = smem_raw;  // [B][dim/4] uint32 (packed int8x4)
    float* s_proj = reinterpret_cast<float*>(s_q8 + B * q_u32_per_row);
    float* s_best_est = s_proj + B * rank;
    int32_t* s_best_row = reinterpret_cast<int32_t*>(s_best_est + B * kPass1Warps);

    const uint32_t* q_u32_in = reinterpret_cast<const uint32_t*>(q_i8);
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < B * q_u32_per_row; i += static_cast<int32_t>(blockDim.x)) {
        s_q8[i] = q_u32_in[i];
    }
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < B * rank; i += static_cast<int32_t>(blockDim.x)) {
        s_proj[i] = projected[i];
    }
    __syncthreads();

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t g = lane >> 2;  // 0..7
    const int32_t t = lane & 3;   // 0..3
    const int32_t tile16 = static_cast<int32_t>(blockIdx.x) * kPass1Warps + warp;
    const int32_t row_base = tile16 * 16;

    float warp_be[B];
    int32_t warp_br[B];
    #pragma unroll
    for (int32_t b = 0; b < B; ++b) {
        warp_be[b] = -INFINITY;
        warp_br[b] = -1;
    }

    if (row_base < vocab) {
        // One s8 MMA accumulator holds columns 0..7 -> queries b=0..B-1 fit in columns 0..B-1!
        // Lane (g, t=0) gets (col 0, col 1); lane (g, t=1) gets (col 2, col 3).
        int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        const uint4* tile_u4 = reinterpret_cast<const uint4*>(plane0_tiled)
            + static_cast<int64_t>(tile16) * (static_cast<int64_t>(k_tiles) * 32);

        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            const uint4 a_bits = ayaka::ptx::ld_global_evict_first_u4(&tile_u4[kt * 32 + lane]);
            const uint32_t* q_col = (g < B) ? (s_q8 + g * q_u32_per_row + kt * 64) : nullptr;
            #pragma unroll
            for (int32_t step = 0; step < 8; ++step) {
                const int32_t sh = step * 4;
                const uint32_t a0 = unpack4_pm1(a_bits.x, sh);
                const uint32_t a1 = unpack4_pm1(a_bits.y, sh);
                const uint32_t a2 = unpack4_pm1(a_bits.z, sh);
                const uint32_t a3 = unpack4_pm1(a_bits.w, sh);
                const uint32_t b0 = q_col ? q_col[t * 8 + step] : 0u;
                const uint32_t b1 = q_col ? q_col[(t + 4) * 8 + step] : 0u;
                ayaka::ptx::mma_m16n8k32_s8(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
        }

        // Gather all B dot results onto lane t == 0 (for B <= 2, already on t == 0; for B > 2, 1 shuffle from t == 1).
        int32_t dot_r0[B], dot_r1[B];
        dot_r0[0] = acc0;
        dot_r1[0] = acc2;
        if constexpr (B >= 2) {
            dot_r0[1] = acc1;
            dot_r1[1] = acc3;
        }
        if constexpr (B >= 3) {
            dot_r0[2] = __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
            dot_r1[2] = __shfl_xor_sync(0xFFFFFFFFu, acc2, 1);
        }
        if constexpr (B >= 4) {
            dot_r0[3] = __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
            dot_r1[3] = __shfl_xor_sync(0xFFFFFFFFu, acc3, 1);
        }

        const int32_t r0 = row_base + g;
        const int32_t r1 = row_base + g + 8;
        float c0[B], c1[B];
        #pragma unroll
        for (int32_t b = 0; b < B; ++b) {
            c0[b] = 0.0f;
            c1[b] = 0.0f;
        }
        if (r0 < vocab) {
            const int8_t* cp0 = coords + static_cast<int64_t>(r0) * rank;
            for (int32_t k = t * 16; k < rank; k += 64) {
                const uint4 raw = *reinterpret_cast<const uint4*>(cp0 + k);
                const int8_t* p = reinterpret_cast<const int8_t*>(&raw);
                #pragma unroll
                for (int32_t b = 0; b < B; ++b) {
                    const float* sp = s_proj + b * rank + k;
                    #pragma unroll
                    for (int32_t i = 0; i < 16; ++i) {
                        c0[b] = fmaf(static_cast<float>(p[i]), sp[i], c0[b]);
                    }
                }
            }
        }
        if (r1 < vocab) {
            const int8_t* cp1 = coords + static_cast<int64_t>(r1) * rank;
            for (int32_t k = t * 16; k < rank; k += 64) {
                const uint4 raw = *reinterpret_cast<const uint4*>(cp1 + k);
                const int8_t* p = reinterpret_cast<const int8_t*>(&raw);
                #pragma unroll
                for (int32_t b = 0; b < B; ++b) {
                    const float* sp = s_proj + b * rank + k;
                    #pragma unroll
                    for (int32_t i = 0; i < 16; ++i) {
                        c1[b] = fmaf(static_cast<float>(p[i]), sp[i], c1[b]);
                    }
                }
            }
        }
        #pragma unroll
        for (int32_t mask = 2; mask >= 1; mask >>= 1) {
            #pragma unroll
            for (int32_t b = 0; b < B; ++b) {
                c0[b] += __shfl_xor_sync(0xFFFFFFFFu, c0[b], mask);
                c1[b] += __shfl_xor_sync(0xFFFFFFFFu, c1[b], mask);
            }
        }

        if (t == 0) {
            const float4 m0 = (r0 < vocab) ? meta1[r0] : make_float4(0, 0, 0, 0);
            const float4 m1 = (r1 < vocab) ? meta1[r1] : make_float4(0, 0, 0, 0);
            const float rad0_0 = sqrtf(fmaf(m0.y * m0.y, static_cast<float>(dim), m0.z * m0.z)) * 1.002f;
            const float rad0_1 = sqrtf(fmaf(m1.y * m1.y, static_cast<float>(dim), m1.z * m1.z)) * 1.002f;

            #pragma unroll
            for (int32_t b = 0; b < B; ++b) {
                const SharedV3& st = states[b];
                const float edge0 = effective_edge(st.tier0_exact, st.minp_delta, logit_softcap, hidden_dtype);
                const uint32_t* mask_b =
                    token_bitmask ? (token_bitmask + static_cast<int64_t>(b) * mask_words) : nullptr;
                const int64_t v_off = static_cast<int64_t>(b) * vocab;

                if (r0 < vocab) {
                    if (is_token_allowed(mask_b, r0)) {
                        const float base = st.mean_dot + m0.x * c0[b];
                        const float dv = static_cast<float>(dot_r0[b]) * st.q8_scale;
                        const float est1 = base + m0.y * dv;
                        const float up1 = est1 + m0.z * st.q_hat8_norm + rad0_0 * st.q_dq8_norm + m0.w * st.hidden_norm;
                        warp_be[b] = est1;
                        warp_br[b] = r0;
                        if (!(up1 < edge0)) {
                            base_buf[v_off + r0] = base;
                            d0_buf[v_off + r0] = dv;
                            upper1[v_off + r0] = up1;
                        } else {
                            upper1[v_off + r0] = -INFINITY;
                        }
                    } else {
                        upper1[v_off + r0] = -INFINITY;
                    }
                }
                if (r1 < vocab) {
                    if (is_token_allowed(mask_b, r1)) {
                        const float base = st.mean_dot + m1.x * c1[b];
                        const float dv = static_cast<float>(dot_r1[b]) * st.q8_scale;
                        const float est1 = base + m1.y * dv;
                        const float up1 = est1 + m1.z * st.q_hat8_norm + rad0_1 * st.q_dq8_norm + m1.w * st.hidden_norm;
                        if (est1 > warp_be[b]) {
                            warp_be[b] = est1;
                            warp_br[b] = r1;
                        }
                        if (!(up1 < edge0)) {
                            base_buf[v_off + r1] = base;
                            d0_buf[v_off + r1] = dv;
                            upper1[v_off + r1] = up1;
                        } else {
                            upper1[v_off + r1] = -INFINITY;
                        }
                    } else {
                        upper1[v_off + r1] = -INFINITY;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int32_t b = 0; b < B; ++b) {
        #pragma unroll
        for (int32_t mask = 16; mask >= 4; mask >>= 1) {
            const float oe = __shfl_xor_sync(0xFFFFFFFFu, warp_be[b], mask);
            const int32_t orow = __shfl_xor_sync(0xFFFFFFFFu, warp_br[b], mask);
            if (oe > warp_be[b]) {
                warp_be[b] = oe;
                warp_br[b] = orow;
            }
        }
        if (lane == 0) {
            s_best_est[b * kPass1Warps + warp] = warp_be[b];
            s_best_row[b * kPass1Warps + warp] = warp_br[b];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int32_t scan_blocks = static_cast<int32_t>(gridDim.x);
        #pragma unroll
        for (int32_t b = 0; b < B; ++b) {
            float be = s_best_est[b * kPass1Warps + 0];
            int32_t br = s_best_row[b * kPass1Warps + 0];
            #pragma unroll
            for (int32_t i = 1; i < kPass1Warps; ++i) {
                if (s_best_est[b * kPass1Warps + i] > be) {
                    be = s_best_est[b * kPass1Warps + i];
                    br = s_best_row[b * kPass1Warps + i];
                }
            }
            block_est[static_cast<int64_t>(b) * scan_blocks + blockIdx.x] = be;
            block_row[static_cast<int64_t>(b) * scan_blocks + blockIdx.x] = br;
        }
    }
#endif
}

// Fast path B2 (Blackwell SM100/120 & force_s8, H >= 4096): packs ALL B <= 4 queries x 2 limbs
// = 8 columns into ONE single mma_m16n8k32_s8!
template <int32_t B>
__global__ void pass1_plane0_s8_q16_kernel(
    const uint32_t* __restrict__ plane0_tiled,
    const int8_t* __restrict__ coords,
    const float4* __restrict__ meta1,
    const float* __restrict__ projected,
    const int8_t* __restrict__ q_i16_hi,
    const int8_t* __restrict__ q_i16_lo,
    const uint32_t* __restrict__ token_bitmask,
    int32_t mask_words,
    const SharedV3* __restrict__ states,
    float* __restrict__ base_buf,
    float* __restrict__ d0_buf,
    float* __restrict__ upper1,
    float* __restrict__ block_est,
    int32_t* __restrict__ block_row,
    int32_t vocab,
    int32_t dim,
    int32_t rank,
    int32_t hidden_dtype,
    float logit_softcap
) {
#if AYAKA_HAS_SM80
    extern __shared__ uint32_t smem_raw[];
    const int32_t b_base = (B == 1) ? static_cast<int32_t>(blockIdx.y) : 0;
    const int32_t q_u32_per_row = dim >> 2;
    const int32_t k_tiles = dim >> 8;
    uint32_t* s_q = smem_raw;  // [2*B][dim/4]: col 2*bi = hi, col 2*bi+1 = lo
    float* s_proj = reinterpret_cast<float*>(s_q + 2 * B * q_u32_per_row);
    float* s_best_est = s_proj + B * rank;
    int32_t* s_best_row = reinterpret_cast<int32_t*>(s_best_est + B * kPass1Warps);

    for (int32_t bi = 0; bi < B; ++bi) {
        const int32_t b = b_base + bi;
        const uint32_t* src_hi = reinterpret_cast<const uint32_t*>(q_i16_hi + static_cast<int64_t>(b) * dim);
        const uint32_t* src_lo = reinterpret_cast<const uint32_t*>(q_i16_lo + static_cast<int64_t>(b) * dim);
        uint32_t* dst_hi = s_q + (2 * bi) * q_u32_per_row;
        uint32_t* dst_lo = s_q + (2 * bi + 1) * q_u32_per_row;
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < q_u32_per_row; i += static_cast<int32_t>(blockDim.x)) {
            dst_hi[i] = src_hi[i];
            dst_lo[i] = src_lo[i];
        }
    }
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < B * rank; i += static_cast<int32_t>(blockDim.x)) {
        const int32_t bi = i / rank;
        const int32_t k = i - bi * rank;
        s_proj[i] = projected[static_cast<int64_t>(b_base + bi) * rank + k];
    }
    __syncthreads();

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t g = lane >> 2;  // 0..7
    const int32_t t = lane & 3;   // 0..3 -> directly owns query bi = t!
    const int32_t tile16 = static_cast<int32_t>(blockIdx.x) * kPass1Warps + warp;
    const int32_t row_base = tile16 * 16;

    float my_be = -INFINITY;
    int32_t my_br = -1;

    if (row_base < vocab) {
        int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        const uint4* tile_u4 = reinterpret_cast<const uint4*>(plane0_tiled)
            + static_cast<int64_t>(tile16) * (static_cast<int64_t>(k_tiles) * 32);
        const uint32_t* q_col = (g < 2 * B) ? (s_q + g * q_u32_per_row) : nullptr;

        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            const uint4 a_bits = ayaka::ptx::ld_global_evict_first_u4(&tile_u4[kt * 32 + lane]);
            const uint32_t* qk = q_col ? (q_col + kt * 64) : nullptr;
            #pragma unroll
            for (int32_t step = 0; step < 8; ++step) {
                const int32_t sh = step * 4;
                const uint32_t a0 = unpack4_pm1(a_bits.x, sh);
                const uint32_t a1 = unpack4_pm1(a_bits.y, sh);
                const uint32_t a2 = unpack4_pm1(a_bits.z, sh);
                const uint32_t a3 = unpack4_pm1(a_bits.w, sh);
                const uint32_t b0 = qk ? qk[t * 8 + step] : 0u;
                const uint32_t b1 = qk ? qk[(t + 4) * 8 + step] : 0u;
                ayaka::ptx::mma_m16n8k32_s8(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
        }

        const int32_t r0 = row_base + g;
        const int32_t r1 = row_base + g + 8;
        float c0[B], c1[B];
        #pragma unroll
        for (int32_t bi = 0; bi < B; ++bi) {
            c0[bi] = 0.0f;
            c1[bi] = 0.0f;
        }
        if (r0 < vocab) {
            const int8_t* cp0 = coords + static_cast<int64_t>(r0) * rank;
            for (int32_t k = t * 16; k < rank; k += 64) {
                const uint4 raw = *reinterpret_cast<const uint4*>(cp0 + k);
                const int8_t* p = reinterpret_cast<const int8_t*>(&raw);
                #pragma unroll
                for (int32_t bi = 0; bi < B; ++bi) {
                    const float* sp = s_proj + bi * rank + k;
                    #pragma unroll
                    for (int32_t i = 0; i < 16; ++i) {
                        c0[bi] = fmaf(static_cast<float>(p[i]), sp[i], c0[bi]);
                    }
                }
            }
        }
        if (r1 < vocab) {
            const int8_t* cp1 = coords + static_cast<int64_t>(r1) * rank;
            for (int32_t k = t * 16; k < rank; k += 64) {
                const uint4 raw = *reinterpret_cast<const uint4*>(cp1 + k);
                const int8_t* p = reinterpret_cast<const int8_t*>(&raw);
                #pragma unroll
                for (int32_t bi = 0; bi < B; ++bi) {
                    const float* sp = s_proj + bi * rank + k;
                    #pragma unroll
                    for (int32_t i = 0; i < 16; ++i) {
                        c1[bi] = fmaf(static_cast<float>(p[i]), sp[i], c1[bi]);
                    }
                }
            }
        }
        #pragma unroll
        for (int32_t mask = 2; mask >= 1; mask >>= 1) {
            #pragma unroll
            for (int32_t bi = 0; bi < B; ++bi) {
                c0[bi] += __shfl_xor_sync(0xFFFFFFFFu, c0[bi], mask);
                c1[bi] += __shfl_xor_sync(0xFFFFFFFFu, c1[bi], mask);
            }
        }

        if (t < B) {
            const int32_t bi = t;
            const int32_t b = b_base + bi;
            const SharedV3& st = states[b];
            const float edge0 = effective_edge(st.tier0_exact, st.minp_delta, logit_softcap, hidden_dtype);
            const uint32_t* mask_b =
                token_bitmask ? (token_bitmask + static_cast<int64_t>(b) * mask_words) : nullptr;
            const int64_t v_off = static_cast<int64_t>(b) * vocab;
            const float4 m0 = (r0 < vocab) ? meta1[r0] : make_float4(0, 0, 0, 0);
            const float4 m1 = (r1 < vocab) ? meta1[r1] : make_float4(0, 0, 0, 0);
            const float rad0_0 = sqrtf(fmaf(m0.y * m0.y, static_cast<float>(dim), m0.z * m0.z)) * 1.002f;
            const float rad0_1 = sqrtf(fmaf(m1.y * m1.y, static_cast<float>(dim), m1.z * m1.z)) * 1.002f;

            if (r0 < vocab) {
                if (is_token_allowed(mask_b, r0)) {
                    const float base = st.mean_dot + m0.x * c0[bi];
                    const float dv = static_cast<float>((acc0 << 8) + acc1) * st.q16_scale;
                    const float est1 = base + m0.y * dv;
                    const float up1 = est1 + m0.z * st.q_hat16_norm + rad0_0 * st.q_dq16_norm + m0.w * st.hidden_norm;
                    my_be = est1;
                    my_br = r0;
                    if (!(up1 < edge0)) {
                        base_buf[v_off + r0] = base;
                        d0_buf[v_off + r0] = dv;
                        upper1[v_off + r0] = up1;
                    } else {
                        upper1[v_off + r0] = -INFINITY;
                    }
                } else {
                    upper1[v_off + r0] = -INFINITY;
                }
            }
            if (r1 < vocab) {
                if (is_token_allowed(mask_b, r1)) {
                    const float base = st.mean_dot + m1.x * c1[bi];
                    const float dv = static_cast<float>((acc2 << 8) + acc3) * st.q16_scale;
                    const float est1 = base + m1.y * dv;
                    const float up1 = est1 + m1.z * st.q_hat16_norm + rad0_1 * st.q_dq16_norm + m1.w * st.hidden_norm;
                    if (est1 > my_be) {
                        my_be = est1;
                        my_br = r1;
                    }
                    if (!(up1 < edge0)) {
                        base_buf[v_off + r1] = base;
                        d0_buf[v_off + r1] = dv;
                        upper1[v_off + r1] = up1;
                    } else {
                        upper1[v_off + r1] = -INFINITY;
                    }
                } else {
                    upper1[v_off + r1] = -INFINITY;
                }
            }
        }
    }

    #pragma unroll
    for (int32_t mask = 16; mask >= 4; mask >>= 1) {
        const float oe = __shfl_xor_sync(0xFFFFFFFFu, my_be, mask);
        const int32_t orow = __shfl_xor_sync(0xFFFFFFFFu, my_br, mask);
        if (oe > my_be) {
            my_be = oe;
            my_br = orow;
        }
    }
    if (g == 0 && t < B) {
        s_best_est[t * kPass1Warps + warp] = my_be;
        s_best_row[t * kPass1Warps + warp] = my_br;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int32_t scan_blocks = static_cast<int32_t>(gridDim.x);
        #pragma unroll
        for (int32_t bi = 0; bi < B; ++bi) {
            float be = s_best_est[bi * kPass1Warps + 0];
            int32_t br = s_best_row[bi * kPass1Warps + 0];
            #pragma unroll
            for (int32_t i = 1; i < kPass1Warps; ++i) {
                if (s_best_est[bi * kPass1Warps + i] > be) {
                    be = s_best_est[bi * kPass1Warps + i];
                    br = s_best_row[bi * kPass1Warps + i];
                }
            }
            const int32_t b = b_base + bi;
            block_est[static_cast<int64_t>(b) * scan_blocks + blockIdx.x] = be;
            block_row[static_cast<int64_t>(b) * scan_blocks + blockIdx.x] = br;
        }
    }
#endif
}

// Portable fallback for dim % 256 != 0 (uses 8-bit q_bp8 popc).
__device__ __forceinline__ float warp_bitplane_dot8(
    const uint32_t* __restrict__ b_row,
    const uint32_t* __restrict__ s_q8,
    int32_t words,
    int32_t q_stride,
    int32_t dim,
    float q8_scale
) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    int32_t pop_b = 0, sum_lo = 0;
    for (int32_t w = lane; w < words; w += 32) {
        const uint32_t bw = b_row[w];
        pop_b += __popc(bw);
        int32_t lo_w = 0;
        #pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
            lo_w += __popc(bw ^ s_q8[j * q_stride + w]) << j;
        }
        sum_lo += lo_w;
    }
    #pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        pop_b += __shfl_down_sync(0xFFFFFFFFu, pop_b, off);
        sum_lo += __shfl_down_sync(0xFFFFFFFFu, sum_lo, off);
    }
    return static_cast<float>(128 * dim - pop_b - sum_lo) * q8_scale;
}

__device__ __forceinline__ float warp_bitplane_dot16(
    const uint32_t* __restrict__ b_row,
    const uint32_t* __restrict__ s_q_lo,
    const uint32_t* __restrict__ s_q_hi,
    int32_t words,
    int32_t q_stride,
    int32_t dim,
    float q16_scale
) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    int32_t pop_b = 0, sum_lo = 0, sum_hi = 0;
    for (int32_t w = lane; w < words; w += 32) {
        const uint32_t bw = b_row[w];
        pop_b += __popc(bw);
        int32_t lo_w = 0, hi_w = 0;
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
    return static_cast<float>(32768 * dim - pop_b - sum_lo - (sum_hi << 8)) * q16_scale;
}

__global__ void pass1_plane0_popc_v3_kernel(
    const uint32_t* __restrict__ plane0,
    const int8_t* __restrict__ coords,
    const float4* __restrict__ meta1,
    const float* __restrict__ projected,
    const uint32_t* __restrict__ q_bp8,
    const uint32_t* __restrict__ token_bitmask,
    int32_t mask_words,
    const SharedV3* __restrict__ states,
    float* __restrict__ base_buf,
    float* __restrict__ d0_buf,
    float* __restrict__ upper1,
    float* __restrict__ block_est,
    int32_t* __restrict__ block_row,
    int32_t vocab,
    int32_t dim,
    int32_t rank,
    int32_t hidden_dtype,
    float logit_softcap
) {
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    extern __shared__ uint32_t smem_raw[];
    const int32_t words = dim >> 5;
    const int32_t q_stride = words + 1;
    uint32_t* s_q8 = smem_raw;
    float* s_proj = reinterpret_cast<float*>(s_q8 + 8 * q_stride);
    float* s_best_est = s_proj + rank;
    int32_t* s_best_row = reinterpret_cast<int32_t*>(s_best_est + kPass1Warps);

    const uint32_t* bp = q_bp8 + static_cast<int64_t>(b) * 8 * words;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < 8 * words; i += static_cast<int32_t>(blockDim.x)) {
        const int32_t j = i / words;
        const int32_t w = i - j * words;
        s_q8[j * q_stride + w] = bp[i];
    }
    const float* proj_b = projected + static_cast<int64_t>(b) * rank;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < rank; i += static_cast<int32_t>(blockDim.x)) {
        s_proj[i] = proj_b[i];
    }
    __syncthreads();

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t row_base = (static_cast<int32_t>(blockIdx.x) * kPass1Warps + warp) * kRowsPerWarpMma;
    const SharedV3& st = states[b];
    const float edge0 = effective_edge(st.tier0_exact, st.minp_delta, logit_softcap, hidden_dtype);
    const uint32_t* mask_b =
        token_bitmask ? (token_bitmask + static_cast<int64_t>(b) * mask_words) : nullptr;
    const int64_t v_off = static_cast<int64_t>(b) * vocab;

    float best_e = -INFINITY;
    int32_t best_r = -1;
    for (int32_t r = 0; r < kRowsPerWarpMma; ++r) {
        const int32_t row = row_base + r;
        if (row >= vocab) break;
        if (!is_token_allowed(mask_b, row)) {
            if (lane == 0) upper1[v_off + row] = -INFINITY;
            continue;
        }
        const float d0 = warp_bitplane_dot8(
            plane0 + static_cast<int64_t>(row) * words, s_q8, words, q_stride, dim, st.q8_scale
        );
        float c_sum = 0.0f;
        const int8_t* cp = coords + static_cast<int64_t>(row) * rank;
        for (int32_t k = lane; k < rank; k += 32) {
            c_sum = fmaf(static_cast<float>(cp[k]), s_proj[k], c_sum);
        }
        c_sum = warp_sum(c_sum);
        if (lane == 0) {
            const float4 m = meta1[row];
            const float rad0 = sqrtf(fmaf(m.y * m.y, static_cast<float>(dim), m.z * m.z)) * 1.002f;
            const float base = st.mean_dot + m.x * c_sum;
            const float est1 = base + m.y * d0;
            const float up1 = est1 + m.z * st.q_hat8_norm + rad0 * st.q_dq8_norm + m.w * st.hidden_norm;
            if (est1 > best_e) {
                best_e = est1;
                best_r = row;
            }
            if (!(up1 < edge0)) {
                base_buf[v_off + row] = base;
                d0_buf[v_off + row] = d0;
                upper1[v_off + row] = up1;
            } else {
                upper1[v_off + row] = -INFINITY;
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
        for (int32_t i = 1; i < kPass1Warps; ++i) {
            if (s_best_est[i] > be) {
                be = s_best_est[i];
                br = s_best_row[i];
            }
        }
        const int32_t scan_blocks = static_cast<int32_t>(gridDim.x);
        block_est[static_cast<int64_t>(b) * scan_blocks + blockIdx.x] = be;
        block_row[static_cast<int64_t>(b) * scan_blocks + blockIdx.x] = br;
    }
}

// ---------------------------------------------------------------------------
// Step 3: Dynamic Pass-1 Seeds (128 warps/row) + Merge with Tier-0 + Filter
// ---------------------------------------------------------------------------

__global__ void seed_eval_v3_kernel(
    const void* __restrict__ head,
    const void* __restrict__ head_scales,
    const uint8_t* __restrict__ head_zeros,
    const void* __restrict__ hidden,
    const float* __restrict__ block_est,
    const int32_t* __restrict__ block_row,
    uint64_t* __restrict__ seed_keys,
    SharedV3* __restrict__ states,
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
    // 16 blocks x 8 warps = 128 seed slots per batch row.
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t seed_id = static_cast<int32_t>(blockIdx.x) * kWarps + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    if (seed_id >= kSeedBlocks) return;

    const float* be_b = block_est + static_cast<int64_t>(b) * scan_blocks;
    const int32_t* br_b = block_row + static_cast<int64_t>(b) * scan_blocks;

    float best = -INFINITY;
    int32_t best_idx = -1;
    for (int32_t i = seed_id + lane * kSeedBlocks; i < scan_blocks; i += 32 * kSeedBlocks) {
        const float e = be_b[i];
        if (e > best) {
            best = e;
            best_idx = i;
        }
    }
    #pragma unroll
    for (int32_t mask = 16; mask > 0; mask >>= 1) {
        const float oe = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, mask);
        if (oe > best) {
            best = oe;
            best_idx = oi;
        }
    }
    const int32_t row = (best_idx < 0) ? -1 : br_b[best_idx];
    uint64_t* sk_b = seed_keys + static_cast<int64_t>(b) * kSeedBlocks;
    if (row < 0) {
        if (lane == 0 && top_k > 1) sk_b[seed_id] = 0ULL;
        return;
    }

    const void* h_row = hidden_row_ptr(hidden, b, dim, hidden_dtype);
    const float raw = warp_exact_logit_fmt(
        head, head_scales, head_zeros, h_row, row, dim,
        weight_format, hidden_dtype, scale_dtype, group_size, zp_offset, global_scale
    );
    const float logit = apply_softcap(raw, logit_softcap);
    const int32_t cmp_dtype = (logit_softcap > 0.0f) ? AYAKA_DTYPE_FP32 : hidden_dtype;
    if (lane == 0) {
        if (logit == logit) {
            const uint64_t key = winner_key_dtype(logit, row, cmp_dtype);
            if (top_k <= 1) {
                const float best_v = (top_k == 0) ? key_to_logit(key) : logit;
                atomicMax(&states[b].best_exact, ordered(best_v));
                atomicMax(reinterpret_cast<unsigned long long*>(&states[b].winner),
                          static_cast<unsigned long long>(key));
            } else {
                sk_b[seed_id] = key;
            }
        } else if (top_k > 1) {
            sk_b[seed_id] = 0ULL;
        }
    }
}

__global__ void seed_merge_v3_kernel(
    const uint64_t* __restrict__ seed_keys,
    SharedV3* __restrict__ states,
    int32_t top_k
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    __shared__ uint64_t s_k[256];
    const uint64_t* sk_b = seed_keys + static_cast<int64_t>(b) * kSeedBlocks;

    uint64_t v = 0ULL;
    if (tid < kSeedBlocks) {
        v = sk_b[tid];
    } else if (tid < kSeedBlocks + top_k) {
        v = states[b].topk_keys[tid - kSeedBlocks];
    }
    s_k[tid] = v;
    __syncthreads();
    bitonic_sort_u64_desc(s_k, 256);

    if (tid == 0) {
        int32_t keep = 0;
        int32_t prev_row = -1;
        float kth_logit = -INFINITY;
        for (int32_t i = 0; i < 256 && keep < top_k; ++i) {
            const uint64_t key = s_k[i];
            if (key == 0ULL) break;
            const int32_t r = key_to_row(key);
            if (keep > 0 && r == prev_row) continue;
            states[b].topk_keys[keep] = key;
            kth_logit = key_to_logit(key);
            prev_row = r;
            ++keep;
        }
        if (keep > 0) states[b].winner = states[b].topk_keys[0];
        states[b].best_exact = (keep >= top_k) ? ordered(kth_logit) : ordered(-INFINITY);
    }
}

__global__ void filter_pass1_v3_kernel(
    const float* __restrict__ upper1,
    const uint32_t* __restrict__ token_bitmask,
    int32_t mask_words,
    SharedV3* __restrict__ states,
    int32_t* __restrict__ surv1,
    uint32_t* __restrict__ active_mask,
    int32_t vocab,
    int32_t hidden_dtype,
    float logit_softcap
) {
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t row = static_cast<int32_t>(blockIdx.x) * kThreads + static_cast<int32_t>(threadIdx.x);
    const SharedV3& st = states[b];
    const float edge = effective_edge(st.best_exact, st.minp_delta, logit_softcap, hidden_dtype);
    const uint32_t* mask_b =
        token_bitmask ? (token_bitmask + static_cast<int64_t>(b) * mask_words) : nullptr;
    const bool allowed = (row < vocab) && is_token_allowed(mask_b, row);
    const bool keep = allowed && !(upper1[static_cast<int64_t>(b) * vocab + row] < edge);
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, keep);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t word_idx = (static_cast<int32_t>(blockIdx.x) * kWarps) + (static_cast<int32_t>(threadIdx.x) >> 5);
    if (lane == 0 && word_idx < mask_words) {
        active_mask[static_cast<int64_t>(b) * mask_words + word_idx] = ballot;
    }
    if (ballot == 0u) return;
    int32_t base = 0;
    if (lane == 0) {
        base = atomicAdd(&states[b].surv1_count, __popc(ballot));
    }
    base = __shfl_sync(0xFFFFFFFFu, base, 0);
    if (keep) {
        surv1[static_cast<int64_t>(b) * vocab + base + __popc(ballot & ((1u << lane) - 1u))] = row;
    }
}

// Coalesced fused Stage 2+3 kernel for heavy/flat queries (any row has surv1_count >= vocab / 4).
// Reads plane1 & plane2 ONCE via uint4 LDG.E.128 across ALL B = 1..4 queries simultaneously!
// Exits in 1 cycle when no row has surv1_count >= vocab / 4 (zero cost on sharp queries).
template <int32_t B>
__global__ void refine_fused23_b1_v3_kernel(
    const uint32_t* __restrict__ plane1,
    const uint32_t* __restrict__ plane2,
    const float4* __restrict__ meta1,
    const float4* __restrict__ meta234,
    const float* __restrict__ base_buf,
    const float* __restrict__ d0_buf,
    float* __restrict__ d1_buf,
    float* __restrict__ d2_buf,
    float* __restrict__ est3_buf,
    const uint32_t* __restrict__ q_bp16_lo,
    const uint32_t* __restrict__ q_bp16_hi,
    const uint32_t* __restrict__ active_mask,
    SharedV3* __restrict__ states,
    int32_t* __restrict__ out_surv3,
    int32_t vocab,
    int32_t dim,
    int32_t hidden_dtype,
    float logit_softcap,
    int32_t pass1_q16
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1000)
    const int32_t b_base = (B == 1) ? static_cast<int32_t>(blockIdx.y) : 0;
    uint32_t heavy_mask = 0u;
    #pragma unroll
    for (int32_t bi = 0; bi < B; ++bi) {
        if (states[b_base + bi].surv1_count >= (vocab >> 2)) {
            heavy_mask |= (1u << bi);
        }
    }
    if (heavy_mask == 0u) return;

    extern __shared__ uint32_t smem_raw[];
    const int32_t words = dim >> 5;
    const int32_t k_tiles = dim >> 8;
    const int32_t total_lanes = k_tiles * 32;
    uint4* s_q_u4 = reinterpret_cast<uint4*>(smem_raw);
    for (int32_t bi = 0; bi < B; ++bi) {
        if (((heavy_mask >> bi) & 1u) == 0u) continue;
        const int32_t b = b_base + bi;
        const uint32_t* bplo = q_bp16_lo + static_cast<int64_t>(b) * 8 * words;
        const uint32_t* bphi = q_bp16_hi + static_cast<int64_t>(b) * 8 * words;
        uint4* dst_q = s_q_u4 + bi * total_lanes;
        for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total_lanes; idx += kThreads) {
            const int32_t kt = idx >> 5, ln = idx & 31, lg = ln >> 2, lt = ln & 3, kw = kt * 8;
            dst_q[idx] = make_uint4(
                bplo[lg * words + kw + lt], bplo[lg * words + kw + 4 + lt],
                bphi[lg * words + kw + lt], bphi[lg * words + kw + 4 + lt]
            );
        }
    }
    __syncthreads();

    const int32_t warp_global = static_cast<int32_t>(blockIdx.x) * kWarps + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t total_warps = static_cast<int32_t>(gridDim.x) * kWarps;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const int32_t mask_words = (vocab + 31) >> 5;
    const float sqrt_dim = sqrtf(static_cast<float>(dim));
    const int32_t num_tiles16 = (vocab + 15) >> 4;
    const int32_t sh_e = 2 * t, sh_o = 2 * t + 1;

    float edges[B];
    #pragma unroll
    for (int32_t bi = 0; bi < B; ++bi) {
        const SharedV3& st = states[b_base + bi];
        edges[bi] = effective_edge(st.best_exact, st.minp_delta, logit_softcap, hidden_dtype);
    }

    for (int32_t tile = warp_global; tile < num_tiles16; tile += total_warps) {
        uint32_t m16_b[B];
        uint32_t any_m16 = 0u;
        #pragma unroll
        for (int32_t bi = 0; bi < B; ++bi) {
            if ((heavy_mask >> bi) & 1u) {
                const uint32_t mw = active_mask[static_cast<int64_t>(b_base + bi) * mask_words + (tile >> 1)];
                m16_b[bi] = (tile & 1) ? (mw >> 16) : (mw & 0xFFFFu);
                any_m16 |= m16_b[bi];
            } else {
                m16_b[bi] = 0u;
            }
        }
        if (any_m16 == 0u) continue;

        const uint4* p1_u4 = reinterpret_cast<const uint4*>(plane1)
            + static_cast<int64_t>(tile) * (static_cast<int64_t>(k_tiles) * 32);
        const uint4* p2_u4 = reinterpret_cast<const uint4*>(plane2)
            + static_cast<int64_t>(tile) * (static_cast<int64_t>(k_tiles) * 32);

        int32_t p1_lo0[B], p1_lo1[B], p1_lo2[B], p1_lo3[B];
        int32_t p1_hi0[B], p1_hi1[B], p1_hi2[B], p1_hi3[B];
        int32_t p2_lo0[B], p2_lo1[B], p2_lo2[B], p2_lo3[B];
        int32_t p2_hi0[B], p2_hi1[B], p2_hi2[B], p2_hi3[B];
        #pragma unroll
        for (int32_t bi = 0; bi < B; ++bi) {
            p1_lo0[bi] = p1_lo1[bi] = p1_lo2[bi] = p1_lo3[bi] = 0;
            p1_hi0[bi] = p1_hi1[bi] = p1_hi2[bi] = p1_hi3[bi] = 0;
            p2_lo0[bi] = p2_lo1[bi] = p2_lo2[bi] = p2_lo3[bi] = 0;
            p2_hi0[bi] = p2_hi1[bi] = p2_hi2[bi] = p2_hi3[bi] = 0;
        }
        int32_t pop1_0 = 0, pop1_1 = 0, pop2_0 = 0, pop2_1 = 0;

        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            const uint4 x = ayaka::ptx::ld_global_evict_first_u4(&p1_u4[kt * 32 + lane]);
            const uint4 y = ayaka::ptx::ld_global_evict_first_u4(&p2_u4[kt * 32 + lane]);
            pop1_0 += __popc(x.x) + __popc(x.z);
            pop1_1 += __popc(x.y) + __popc(x.w);
            pop2_0 += __popc(y.x) + __popc(y.z);
            pop2_1 += __popc(y.y) + __popc(y.w);
            #pragma unroll
            for (int32_t bi = 0; bi < B; ++bi) {
                if (m16_b[bi] != 0u) {
                    const uint4 q = s_q_u4[bi * total_lanes + kt * 32 + lane];
                    ayaka::ptx::mma_m16n8k256_b1_xor(
                        p1_lo0[bi], p1_lo1[bi], p1_lo2[bi], p1_lo3[bi], x.x, x.y, x.z, x.w, q.x, q.y
                    );
                    ayaka::ptx::mma_m16n8k256_b1_xor(
                        p1_hi0[bi], p1_hi1[bi], p1_hi2[bi], p1_hi3[bi], x.x, x.y, x.z, x.w, q.z, q.w
                    );
                    ayaka::ptx::mma_m16n8k256_b1_xor(
                        p2_lo0[bi], p2_lo1[bi], p2_lo2[bi], p2_lo3[bi], y.x, y.y, y.z, y.w, q.x, q.y
                    );
                    ayaka::ptx::mma_m16n8k256_b1_xor(
                        p2_hi0[bi], p2_hi1[bi], p2_hi2[bi], p2_hi3[bi], y.x, y.y, y.z, y.w, q.z, q.w
                    );
                }
            }
        }

        #pragma unroll
        for (int32_t mask = 2; mask >= 1; mask >>= 1) {
            pop1_0 += __shfl_xor_sync(0xFFFFFFFFu, pop1_0, mask);
            pop1_1 += __shfl_xor_sync(0xFFFFFFFFu, pop1_1, mask);
            pop2_0 += __shfl_xor_sync(0xFFFFFFFFu, pop2_0, mask);
            pop2_1 += __shfl_xor_sync(0xFFFFFFFFu, pop2_1, mask);
        }

        const int32_t row_base = tile << 4;
        const int32_t r0 = row_base + g;
        const int32_t r1 = row_base + g + 8;

        #pragma unroll
        for (int32_t bi = 0; bi < B; ++bi) {
            if (m16_b[bi] == 0u) continue;
            int32_t l1_0 = (p1_lo0[bi] << sh_e) + (p1_lo1[bi] << sh_o);
            int32_t h1_0 = (p1_hi0[bi] << sh_e) + (p1_hi1[bi] << sh_o);
            int32_t l1_1 = (p1_lo2[bi] << sh_e) + (p1_lo3[bi] << sh_o);
            int32_t h1_1 = (p1_hi2[bi] << sh_e) + (p1_hi3[bi] << sh_o);
            int32_t l2_0 = (p2_lo0[bi] << sh_e) + (p2_lo1[bi] << sh_o);
            int32_t h2_0 = (p2_hi0[bi] << sh_e) + (p2_hi1[bi] << sh_o);
            int32_t l2_1 = (p2_lo2[bi] << sh_e) + (p2_lo3[bi] << sh_o);
            int32_t h2_1 = (p2_hi2[bi] << sh_e) + (p2_hi3[bi] << sh_o);
            #pragma unroll
            for (int32_t mask = 2; mask >= 1; mask >>= 1) {
                l1_0 += __shfl_xor_sync(0xFFFFFFFFu, l1_0, mask);
                h1_0 += __shfl_xor_sync(0xFFFFFFFFu, h1_0, mask);
                l1_1 += __shfl_xor_sync(0xFFFFFFFFu, l1_1, mask);
                h1_1 += __shfl_xor_sync(0xFFFFFFFFu, h1_1, mask);
                l2_0 += __shfl_xor_sync(0xFFFFFFFFu, l2_0, mask);
                h2_0 += __shfl_xor_sync(0xFFFFFFFFu, h2_0, mask);
                l2_1 += __shfl_xor_sync(0xFFFFFFFFu, l2_1, mask);
                h2_1 += __shfl_xor_sync(0xFFFFFFFFu, h2_1, mask);
            }

            const int32_t b = b_base + bi;
            SharedV3& st = states[b];
            const int64_t v_off = static_cast<int64_t>(b) * vocab;
            const float edge = edges[bi];
            const bool a0_ok = ((m16_b[bi] >> g) & 1u) != 0u && r0 < vocab;
            const bool a1_ok = ((m16_b[bi] >> (g + 8)) & 1u) != 0u && r1 < vocab;

            auto check_p12 = [&](bool ok, int32_t row, int32_t p1v, int32_t l1v, int32_t h1v,
                                 int32_t p2v, int32_t l2v, int32_t h2v) -> bool {
                if (!ok) return false;
                const float d1 = static_cast<float>(32768 * dim - p1v - l1v - (h1v << 8)) * st.q16_scale;
                const float4 m_a = meta234[static_cast<int64_t>(row) * 2 + 0];
                const float4 m_b = meta234[static_cast<int64_t>(row) * 2 + 1];
                const float slack = meta1[row].w;
                const float base = base_buf[v_off + row];
                const float d0 = d0_buf[v_off + row];
                const float est2 = base + m_a.x * d0 + m_a.y * d1;
                const float err2_d0 =
                    (pass1_q16 != 0) ? 0.0f : (fabsf(m_a.x) * sqrt_dim * st.q_diff_8_16_norm);
                const float upper2 = est2 + m_a.z * st.q_hat16_norm +
                    m_b.w * st.q_dq16_norm + err2_d0 + slack * st.hidden_norm;
                if (upper2 < edge) return false;
                const float d2 = static_cast<float>(32768 * dim - p2v - l2v - (h2v << 8)) * st.q16_scale;
                const float est3 = base + m_a.w * (4.0f * d0 + 2.0f * d1 + d2);
                const float err3_d0 =
                    (pass1_q16 != 0) ? 0.0f : (4.0f * fabsf(m_a.w) * sqrt_dim * st.q_diff_8_16_norm);
                const float upper3 = est3 + m_b.x * st.q_hat16_norm +
                    m_b.w * st.q_dq16_norm + err3_d0 + slack * st.hidden_norm;
                if (upper3 < edge) return false;
                d1_buf[v_off + row] = d1;
                d2_buf[v_off + row] = d2;
                est3_buf[v_off + row] = est3;
                return true;
            };

            const bool keep0 = (t == 0) && check_p12(a0_ok, r0, pop1_0, l1_0, h1_0, pop2_0, l2_0, h2_0);
            const bool keep1 = (t == 0) && check_p12(a1_ok, r1, pop1_1, l1_1, h1_1, pop2_1, l2_1, h2_1);
            const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, keep0);
            const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, keep1);
            const int32_t n0 = __popc(m0), n1 = __popc(m1);
            if (n0 + n1 > 0) {
                int32_t dst = 0;
                if (lane == 0) dst = atomicAdd(&st.surv3_count, n0 + n1);
                dst = __shfl_sync(0xFFFFFFFFu, dst, 0);
                const uint32_t pre = (1u << lane) - 1u;
                int32_t* surv3_b = out_surv3 + v_off;
                if (keep0) surv3_b[dst + __popc(m0 & pre)] = r0;
                if (keep1) surv3_b[dst + n0 + __popc(m1 & pre)] = r1;
            }
        }
    }
#endif
}

// Blackwell SM100/120 (and force_s8): packs ALL B <= 4 queries x 2 limbs = 8 columns into ONE mma_m16n8k32_s8!
template <int32_t B>
__global__ void refine_fused23_s8_v3_kernel(
    const uint32_t* __restrict__ plane1,
    const uint32_t* __restrict__ plane2,
    const float4* __restrict__ meta1,
    const float4* __restrict__ meta234,
    const float* __restrict__ base_buf,
    const float* __restrict__ d0_buf,
    float* __restrict__ d1_buf,
    float* __restrict__ d2_buf,
    float* __restrict__ est3_buf,
    const int8_t* __restrict__ q_i16_hi,
    const int8_t* __restrict__ q_i16_lo,
    const uint32_t* __restrict__ active_mask,
    SharedV3* __restrict__ states,
    int32_t* __restrict__ out_surv3,
    int32_t vocab,
    int32_t dim,
    int32_t hidden_dtype,
    float logit_softcap,
    int32_t pass1_q16
) {
#if AYAKA_HAS_SM80
    const int32_t b_base = (B == 1) ? static_cast<int32_t>(blockIdx.y) : 0;
    uint32_t heavy_mask = 0u;
    #pragma unroll
    for (int32_t bi = 0; bi < B; ++bi) {
        if (states[b_base + bi].surv1_count >= (vocab >> 2)) {
            heavy_mask |= (1u << bi);
        }
    }
    if (heavy_mask == 0u) return;

    extern __shared__ uint32_t smem_raw[];
    const int32_t q_u32 = dim >> 2;
    const int32_t k_tiles = dim >> 8;
    // Column layout: col 2*bi = q_i16_hi[b_base+bi], col 2*bi+1 = q_i16_lo[b_base+bi] (up to 8 cols!).
    for (int32_t bi = 0; bi < B; ++bi) {
        const int32_t b = b_base + bi;
        const uint32_t* src_hi = reinterpret_cast<const uint32_t*>(q_i16_hi + static_cast<int64_t>(b) * dim);
        const uint32_t* src_lo = reinterpret_cast<const uint32_t*>(q_i16_lo + static_cast<int64_t>(b) * dim);
        uint32_t* dst_hi = smem_raw + (2 * bi) * q_u32;
        uint32_t* dst_lo = smem_raw + (2 * bi + 1) * q_u32;
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < q_u32; i += kThreads) {
            dst_hi[i] = src_hi[i];
            dst_lo[i] = src_lo[i];
        }
    }
    __syncthreads();

    const int32_t warp_global = static_cast<int32_t>(blockIdx.x) * kWarps + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t total_warps = static_cast<int32_t>(gridDim.x) * kWarps;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t g = lane >> 2;  // 0..7 -> directly selects column g = 2*bi or 2*bi+1!
    const int32_t t = lane & 3;   // 0..3 -> directly owns query bi = t!
    const int32_t mask_words = (vocab + 31) >> 5;
    const float sqrt_dim = sqrtf(static_cast<float>(dim));
    const int32_t num_tiles16 = (vocab + 15) >> 4;
    const uint32_t* q_col = (g < 2 * B) ? (smem_raw + g * q_u32) : nullptr;

    float edges[B];
    #pragma unroll
    for (int32_t bi = 0; bi < B; ++bi) {
        const SharedV3& st = states[b_base + bi];
        edges[bi] = effective_edge(st.best_exact, st.minp_delta, logit_softcap, hidden_dtype);
    }

    for (int32_t tile = warp_global; tile < num_tiles16; tile += total_warps) {
        uint32_t m16_b[B];
        uint32_t any_m16 = 0u;
        #pragma unroll
        for (int32_t bi = 0; bi < B; ++bi) {
            if ((heavy_mask >> bi) & 1u) {
                const uint32_t mw = active_mask[static_cast<int64_t>(b_base + bi) * mask_words + (tile >> 1)];
                m16_b[bi] = (tile & 1) ? (mw >> 16) : (mw & 0xFFFFu);
                any_m16 |= m16_b[bi];
            } else {
                m16_b[bi] = 0u;
            }
        }
        if (any_m16 == 0u) continue;

        const uint4* p1_u4 = reinterpret_cast<const uint4*>(plane1)
            + static_cast<int64_t>(tile) * (static_cast<int64_t>(k_tiles) * 32);
        const uint4* p2_u4 = reinterpret_cast<const uint4*>(plane2)
            + static_cast<int64_t>(tile) * (static_cast<int64_t>(k_tiles) * 32);

        int32_t p1_a0 = 0, p1_a1 = 0, p1_a2 = 0, p1_a3 = 0;
        int32_t p2_a0 = 0, p2_a1 = 0, p2_a2 = 0, p2_a3 = 0;

        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            const uint4 x = ayaka::ptx::ld_global_evict_first_u4(&p1_u4[kt * 32 + lane]);
            const uint4 y = ayaka::ptx::ld_global_evict_first_u4(&p2_u4[kt * 32 + lane]);
            const uint32_t* qk = q_col ? (q_col + kt * 64) : nullptr;
            #pragma unroll
            for (int32_t step = 0; step < 8; ++step) {
                const int32_t sh = step * 4;
                const uint32_t b0 = qk ? qk[t * 8 + step] : 0u;
                const uint32_t b1 = qk ? qk[(t + 4) * 8 + step] : 0u;
                ayaka::ptx::mma_m16n8k32_s8(
                    p1_a0, p1_a1, p1_a2, p1_a3,
                    unpack4_pm1(x.x, sh), unpack4_pm1(x.y, sh),
                    unpack4_pm1(x.z, sh), unpack4_pm1(x.w, sh), b0, b1
                );
                ayaka::ptx::mma_m16n8k32_s8(
                    p2_a0, p2_a1, p2_a2, p2_a3,
                    unpack4_pm1(y.x, sh), unpack4_pm1(y.y, sh),
                    unpack4_pm1(y.z, sh), unpack4_pm1(y.w, sh), b0, b1
                );
            }
        }

        // Magic of m16n8k32: thread (g, t) ALREADY holds (hi, lo) for query bi = t!
        const int32_t row_base = tile << 4;
        const int32_t r0 = row_base + g;
        const int32_t r1 = row_base + g + 8;

        auto check_p12 = [&](int32_t bi, int32_t row, int32_t h1, int32_t l1, int32_t h2, int32_t l2) -> bool {
            const int32_t b = b_base + bi;
            SharedV3& st = states[b];
            const int64_t v_off = static_cast<int64_t>(b) * vocab;
            const float d1 = static_cast<float>((h1 << 8) + l1) * st.q16_scale;
            const float4 m_a = meta234[static_cast<int64_t>(row) * 2 + 0];
            const float4 m_b = meta234[static_cast<int64_t>(row) * 2 + 1];
            const float slack = meta1[row].w;
            const float base = base_buf[v_off + row];
            const float d0 = d0_buf[v_off + row];
            const float est2 = base + m_a.x * d0 + m_a.y * d1;
            const float err2_d0 =
                (pass1_q16 != 0) ? 0.0f : (fabsf(m_a.x) * sqrt_dim * st.q_diff_8_16_norm);
            const float upper2 = est2 + m_a.z * st.q_hat16_norm +
                m_b.w * st.q_dq16_norm + err2_d0 + slack * st.hidden_norm;
            if (upper2 < edges[bi]) return false;
            const float d2 = static_cast<float>((h2 << 8) + l2) * st.q16_scale;
            const float est3 = base + m_a.w * (4.0f * d0 + 2.0f * d1 + d2);
            const float err3_d0 =
                (pass1_q16 != 0) ? 0.0f : (4.0f * fabsf(m_a.w) * sqrt_dim * st.q_diff_8_16_norm);
            const float upper3 = est3 + m_b.x * st.q_hat16_norm +
                m_b.w * st.q_dq16_norm + err3_d0 + slack * st.hidden_norm;
            if (upper3 < edges[bi]) return false;
            d1_buf[v_off + row] = d1;
            d2_buf[v_off + row] = d2;
            est3_buf[v_off + row] = est3;
            return true;
        };

        const bool my_ok0 = (t < B) && (((m16_b[t] >> g) & 1u) != 0u) && (r0 < vocab);
        const bool my_ok1 = (t < B) && (((m16_b[t] >> (g + 8)) & 1u) != 0u) && (r1 < vocab);
        const bool keep0 = my_ok0 && check_p12(t, r0, p1_a0, p1_a1, p2_a0, p2_a1);
        const bool keep1 = my_ok1 && check_p12(t, r1, p1_a2, p1_a3, p2_a2, p2_a3);

        #pragma unroll
        for (int32_t bi = 0; bi < B; ++bi) {
            if (m16_b[bi] == 0u) continue;
            const bool k0 = (t == bi) && keep0;
            const bool k1 = (t == bi) && keep1;
            const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, k0);
            const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, k1);
            const int32_t n0 = __popc(m0), n1 = __popc(m1);
            if (n0 + n1 > 0) {
                const int32_t b = b_base + bi;
                int32_t dst = 0;
                if (lane == 0) dst = atomicAdd(&states[b].surv3_count, n0 + n1);
                dst = __shfl_sync(0xFFFFFFFFu, dst, 0);
                const uint32_t pre = (1u << lane) - 1u;
                int32_t* surv3_b = out_surv3 + static_cast<int64_t>(b) * vocab;
                if (k0) surv3_b[dst + __popc(m0 & pre)] = r0;
                if (k1) surv3_b[dst + n0 + __popc(m1 & pre)] = r1;
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// Step 4: Progressive Refinement (Stage 2: q_int8, Stage 3 & 4: q_int16)
//         Supports b1 MMA (SM80..90a), s8 MMA (SM100/120 Blackwell / force_s8), & popc fallback.
// ---------------------------------------------------------------------------

template <int32_t STAGE, bool kPass1Q16>
__global__ void refine_plane_b1_v3_kernel(
    const uint32_t* __restrict__ plane,
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const float4* __restrict__ meta1,
    const float4* __restrict__ meta234,
    const float* __restrict__ base_buf,
    const float* __restrict__ d0_buf,
    float* __restrict__ d1_buf,
    float* __restrict__ d2_buf,
    float* __restrict__ est3_buf,
    const uint32_t* __restrict__ q_bp8,
    const uint32_t* __restrict__ q_bp16_lo,
    const uint32_t* __restrict__ q_bp16_hi,
    SharedV3* __restrict__ states,
    const int32_t* __restrict__ in_surv,
    int32_t* __restrict__ out_surv,
    int32_t vocab,
    int32_t dim,
    int32_t hidden_dtype,
    float logit_softcap
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1000)
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    SharedV3& st = states[b];
    if constexpr (STAGE == 2 || STAGE == 3) {
        if (st.surv1_count >= (vocab >> 2)) return;
    }
    const int32_t count =
        (STAGE == 2) ? st.surv1_count : ((STAGE == 3) ? st.surv2_count : st.surv3_count);
    if (count == 0) return;

    extern __shared__ uint32_t smem_raw[];
    const int32_t words = dim >> 5;
    const int32_t k_tiles = dim >> 8;
    const int32_t total_lanes = k_tiles * 32;

    if constexpr (STAGE == 2 && !kPass1Q16) {
        uint2* s_q_u2 = reinterpret_cast<uint2*>(smem_raw);
        const uint32_t* bp = q_bp8 + static_cast<int64_t>(b) * 8 * words;
        for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total_lanes; idx += kThreads) {
            const int32_t kt = idx >> 5, ln = idx & 31, lg = ln >> 2, lt = ln & 3, kw = kt * 8;
            s_q_u2[idx] = make_uint2(bp[lg * words + kw + lt], bp[lg * words + kw + 4 + lt]);
        }
    } else {
        uint4* s_q_u4 = reinterpret_cast<uint4*>(smem_raw);
        const uint32_t* bplo = q_bp16_lo + static_cast<int64_t>(b) * 8 * words;
        const uint32_t* bphi = q_bp16_hi + static_cast<int64_t>(b) * 8 * words;
        for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total_lanes; idx += kThreads) {
            const int32_t kt = idx >> 5, ln = idx & 31, lg = ln >> 2, lt = ln & 3, kw = kt * 8;
            s_q_u4[idx] = make_uint4(
                bplo[lg * words + kw + lt], bplo[lg * words + kw + 4 + lt],
                bphi[lg * words + kw + lt], bphi[lg * words + kw + 4 + lt]
            );
        }
    }
    __syncthreads();

    const int32_t warp_global = static_cast<int32_t>(blockIdx.x) * kWarps + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t total_warps = static_cast<int32_t>(gridDim.x) * kWarps;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const int64_t v_off = static_cast<int64_t>(b) * vocab;
    const int32_t* surv_in = in_surv + v_off;
    int32_t* surv_out = out_surv + v_off;
    int32_t* out_cnt_ptr = (STAGE == 2) ? &st.surv2_count : ((STAGE == 3) ? &st.surv3_count : &st.surv4_count);

    const float edge = effective_edge(st.best_exact, st.minp_delta, logit_softcap, hidden_dtype);
    const int64_t tile_stride = static_cast<int64_t>(k_tiles) * 128;
    const int32_t num_groups16 = (count + 15) >> 4;
    const int32_t sh_e = 2 * t, sh_o = 2 * t + 1;

    auto eval_plane_q16 = [&](const uint32_t* pl, int32_t r0, int32_t r1, float& out0, float& out1) {
        const uint32_t* p0 = (r0 >= 0)
            ? (pl + static_cast<int64_t>(r0 >> 4) * tile_stride + (((r0 & 7) << 2) + t) * 4 + ((r0 >> 3) & 1))
            : nullptr;
        const uint32_t* p1 = (r1 >= 0)
            ? (pl + static_cast<int64_t>(r1 >> 4) * tile_stride + (((r1 & 7) << 2) + t) * 4 + ((r1 >> 3) & 1))
            : nullptr;
        int32_t dlo0 = 0, dlo1 = 0, dlo2 = 0, dlo3 = 0;
        int32_t dhi0 = 0, dhi1 = 0, dhi2 = 0, dhi3 = 0;
        int32_t pop0 = 0, pop1 = 0;
        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            const int32_t off = kt * 128;
            const uint32_t a0 = p0 ? p0[off] : 0u;
            const uint32_t a2 = p0 ? p0[off + 2] : 0u;
            const uint32_t a1 = p1 ? p1[off] : 0u;
            const uint32_t a3 = p1 ? p1[off + 2] : 0u;
            pop0 += __popc(a0) + __popc(a2);
            pop1 += __popc(a1) + __popc(a3);
            const uint4 q = reinterpret_cast<const uint4*>(smem_raw)[kt * 32 + lane];
            ayaka::ptx::mma_m16n8k256_b1_xor(dlo0, dlo1, dlo2, dlo3, a0, a1, a2, a3, q.x, q.y);
            ayaka::ptx::mma_m16n8k256_b1_xor(dhi0, dhi1, dhi2, dhi3, a0, a1, a2, a3, q.z, q.w);
        }
        int32_t lo_r0 = (dlo0 << sh_e) + (dlo1 << sh_o);
        int32_t lo_r1 = (dlo2 << sh_e) + (dlo3 << sh_o);
        int32_t hi_r0 = (dhi0 << sh_e) + (dhi1 << sh_o);
        int32_t hi_r1 = (dhi2 << sh_e) + (dhi3 << sh_o);
        #pragma unroll
        for (int32_t mask = 2; mask >= 1; mask >>= 1) {
            pop0 += __shfl_xor_sync(0xFFFFFFFFu, pop0, mask);
            pop1 += __shfl_xor_sync(0xFFFFFFFFu, pop1, mask);
            lo_r0 += __shfl_xor_sync(0xFFFFFFFFu, lo_r0, mask);
            lo_r1 += __shfl_xor_sync(0xFFFFFFFFu, lo_r1, mask);
            hi_r0 += __shfl_xor_sync(0xFFFFFFFFu, hi_r0, mask);
            hi_r1 += __shfl_xor_sync(0xFFFFFFFFu, hi_r1, mask);
        }
        out0 = static_cast<float>(32768 * dim - pop0 - lo_r0 - (hi_r0 << 8)) * st.q16_scale;
        out1 = static_cast<float>(32768 * dim - pop1 - lo_r1 - (hi_r1 << 8)) * st.q16_scale;
    };

    for (int32_t grp = warp_global; grp < num_groups16; grp += total_warps) {
        const int32_t idx0 = (grp << 4) + g;
        const int32_t idx1 = idx0 + 8;
        const int32_t r0 = (idx0 < count) ? surv_in[idx0] : -1;
        const int32_t r1 = (idx1 < count) ? surv_in[idx1] : -1;

        float val0 = 0.0f, val1 = 0.0f;
        float d0_16_0 = 0.0f, d0_16_1 = 0.0f, d1_16_0 = 0.0f, d1_16_1 = 0.0f;
        if constexpr (STAGE == 2 && !kPass1Q16) {
            const uint32_t* p0 = (r0 >= 0)
                ? (plane + static_cast<int64_t>(r0 >> 4) * tile_stride + (((r0 & 7) << 2) + t) * 4 + ((r0 >> 3) & 1))
                : nullptr;
            const uint32_t* p1 = (r1 >= 0)
                ? (plane + static_cast<int64_t>(r1 >> 4) * tile_stride + (((r1 & 7) << 2) + t) * 4 + ((r1 >> 3) & 1))
                : nullptr;
            int32_t dlo0 = 0, dlo1 = 0, dlo2 = 0, dlo3 = 0;
            int32_t pop0 = 0, pop1 = 0;
            for (int32_t kt = 0; kt < k_tiles; ++kt) {
                const int32_t off = kt * 128;
                const uint32_t a0 = p0 ? p0[off] : 0u;
                const uint32_t a2 = p0 ? p0[off + 2] : 0u;
                const uint32_t a1 = p1 ? p1[off] : 0u;
                const uint32_t a3 = p1 ? p1[off + 2] : 0u;
                pop0 += __popc(a0) + __popc(a2);
                pop1 += __popc(a1) + __popc(a3);
                const uint2 q = reinterpret_cast<const uint2*>(smem_raw)[kt * 32 + lane];
                ayaka::ptx::mma_m16n8k256_b1_xor(dlo0, dlo1, dlo2, dlo3, a0, a1, a2, a3, q.x, q.y);
            }
            int32_t lo_r0 = (dlo0 << sh_e) + (dlo1 << sh_o);
            int32_t lo_r1 = (dlo2 << sh_e) + (dlo3 << sh_o);
            #pragma unroll
            for (int32_t mask = 2; mask >= 1; mask >>= 1) {
                pop0 += __shfl_xor_sync(0xFFFFFFFFu, pop0, mask);
                pop1 += __shfl_xor_sync(0xFFFFFFFFu, pop1, mask);
                lo_r0 += __shfl_xor_sync(0xFFFFFFFFu, lo_r0, mask);
                lo_r1 += __shfl_xor_sync(0xFFFFFFFFu, lo_r1, mask);
            }
            val0 = static_cast<float>(128 * dim - pop0 - lo_r0) * st.q8_scale;
            val1 = static_cast<float>(128 * dim - pop1 - lo_r1) * st.q8_scale;
        } else {
            eval_plane_q16(plane, r0, r1, val0, val1);
            if constexpr (STAGE == 4) {
                if constexpr (kPass1Q16) {
                    d0_16_0 = (r0 >= 0) ? d0_buf[v_off + r0] : 0.0f;
                    d0_16_1 = (r1 >= 0) ? d0_buf[v_off + r1] : 0.0f;
                    d1_16_0 = (r0 >= 0) ? d1_buf[v_off + r0] : 0.0f;
                    d1_16_1 = (r1 >= 0) ? d1_buf[v_off + r1] : 0.0f;
                } else {
                    eval_plane_q16(plane0, r0, r1, d0_16_0, d0_16_1);
                    if (st.surv1_count < (vocab >> 2)) {
                        eval_plane_q16(plane1, r0, r1, d1_16_0, d1_16_1);
                    } else {
                        d1_16_0 = (r0 >= 0) ? d1_buf[v_off + r0] : 0.0f;
                        d1_16_1 = (r1 >= 0) ? d1_buf[v_off + r1] : 0.0f;
                    }
                }
            }
        }

        auto check_row = [&](int32_t row, float d_cur, float d0_16, float d1_16) -> bool {
            if (row < 0) return false;
            const float4 m_a = meta234[static_cast<int64_t>(row) * 2 + 0];
            const float4 m_b = meta234[static_cast<int64_t>(row) * 2 + 1];
            const float slack = meta1[row].w;
            const float base = base_buf[v_off + row];
            float upper = 0.0f;
            if constexpr (STAGE == 2) {
                const float d0 = d0_buf[v_off + row];
                d1_buf[v_off + row] = d_cur;
                const float est2 = base + m_a.x * d0 + m_a.y * d_cur;
                if constexpr (kPass1Q16) {
                    upper = est2 + m_a.z * st.q_hat16_norm + m_b.w * st.q_dq16_norm + slack * st.hidden_norm;
                } else {
                    upper = est2 + m_a.z * st.q_hat8_norm + m_b.w * st.q_dq8_norm + slack * st.hidden_norm;
                }
            } else if constexpr (STAGE == 3) {
                const float d0 = d0_buf[v_off + row];
                const float d1 = d1_buf[v_off + row];
                d2_buf[v_off + row] = d_cur;
                const float est3 = base + m_a.w * (4.0f * d0 + 2.0f * d1 + d_cur);
                est3_buf[v_off + row] = est3;
                if constexpr (kPass1Q16) {
                    upper = est3 + m_b.x * st.q_hat16_norm + m_b.w * st.q_dq16_norm + slack * st.hidden_norm;
                } else {
                    upper = est3 + m_b.x * st.q_hat16_norm +
                            m_b.w * (st.q_dq16_norm + 2.0f * st.q_diff_8_16_norm) + slack * st.hidden_norm;
                }
            } else {
                const float d2 = d2_buf[v_off + row];
                const float est4 = base + m_b.y * (4.0f * d0_16 + 2.0f * d1_16 + d2 + 0.5f * d_cur);
                upper = est4 + m_b.z * st.q_hat16_norm + m_b.w * st.q_dq16_norm +
                        slack * st.hidden_norm;
            }
            return !(upper < edge);
        };

        const bool keep0 = (t == 0) && check_row(r0, val0, d0_16_0, d1_16_0);
        const bool keep1 = (t == 0) && check_row(r1, val1, d0_16_1, d1_16_1);
        const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, keep0);
        const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, keep1);
        const int32_t n0 = __popc(m0), n1 = __popc(m1);
        if (n0 + n1 > 0) {
            int32_t dst = 0;
            if (lane == 0) dst = atomicAdd(out_cnt_ptr, n0 + n1);
            dst = __shfl_sync(0xFFFFFFFFu, dst, 0);
            const uint32_t pre = (1u << lane) - 1u;
            if (keep0) surv_out[dst + __popc(m0 & pre)] = r0;
            if (keep1) surv_out[dst + n0 + __popc(m1 & pre)] = r1;
        }
    }
#endif
}

// Blackwell SM100/120 (and force_s8 on SM80+) refinement via mma_m16n8k32_s8!
// Stage 2 uses 1-limb q_i8; Stage 3 & 4 use 2-limb signed (q_i16_hi, q_i16_lo) in columns (0, 1) of ONE s8 MMA!
template <int32_t STAGE, bool kPass1Q16>
__global__ void refine_plane_s8_v3_kernel(
    const uint32_t* __restrict__ plane,
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const float4* __restrict__ meta1,
    const float4* __restrict__ meta234,
    const float* __restrict__ base_buf,
    const float* __restrict__ d0_buf,
    float* __restrict__ d1_buf,
    float* __restrict__ d2_buf,
    float* __restrict__ est3_buf,
    const int8_t* __restrict__ q_i8,
    const int8_t* __restrict__ q_i16_hi,
    const int8_t* __restrict__ q_i16_lo,
    SharedV3* __restrict__ states,
    const int32_t* __restrict__ in_surv,
    int32_t* __restrict__ out_surv,
    int32_t vocab,
    int32_t dim,
    int32_t hidden_dtype,
    float logit_softcap
) {
#if AYAKA_HAS_SM80
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    SharedV3& st = states[b];
    if constexpr (STAGE == 2 || STAGE == 3) {
        if (st.surv1_count >= (vocab >> 2)) return;
    }
    const int32_t count =
        (STAGE == 2) ? st.surv1_count : ((STAGE == 3) ? st.surv2_count : st.surv3_count);
    if (count == 0) return;

    extern __shared__ uint32_t smem_raw[];
    const int32_t q_u32 = dim >> 2;
    const int32_t k_tiles = dim >> 8;
    uint32_t* s_q0 = smem_raw;
    uint32_t* s_q1 = smem_raw + q_u32;

    if constexpr (STAGE == 2 && !kPass1Q16) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(q_i8 + static_cast<int64_t>(b) * dim);
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < q_u32; i += kThreads) s_q0[i] = src[i];
    } else {
        const uint32_t* src_hi = reinterpret_cast<const uint32_t*>(q_i16_hi + static_cast<int64_t>(b) * dim);
        const uint32_t* src_lo = reinterpret_cast<const uint32_t*>(q_i16_lo + static_cast<int64_t>(b) * dim);
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < q_u32; i += kThreads) {
            s_q0[i] = src_hi[i];
            s_q1[i] = src_lo[i];
        }
    }
    __syncthreads();

    const int32_t warp_global = static_cast<int32_t>(blockIdx.x) * kWarps + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t total_warps = static_cast<int32_t>(gridDim.x) * kWarps;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const int64_t v_off = static_cast<int64_t>(b) * vocab;
    const int32_t* surv_in = in_surv + v_off;
    int32_t* surv_out = out_surv + v_off;
    int32_t* out_cnt_ptr = (STAGE == 2) ? &st.surv2_count : ((STAGE == 3) ? &st.surv3_count : &st.surv4_count);

    const float edge = effective_edge(st.best_exact, st.minp_delta, logit_softcap, hidden_dtype);
    const int64_t tile_stride = static_cast<int64_t>(k_tiles) * 128;
    const int32_t num_groups16 = (count + 15) >> 4;
    const uint32_t* q_col = nullptr;
    if constexpr (STAGE == 2 && !kPass1Q16) {
        q_col = (g == 0) ? s_q0 : nullptr;
    } else {
        q_col = (g == 0) ? s_q0 : ((g == 1) ? s_q1 : nullptr);
    }

    auto eval_plane_s8 = [&](const uint32_t* pl, int32_t r0, int32_t r1, float& out0, float& out1) {
        const uint32_t* p0 = (r0 >= 0)
            ? (pl + static_cast<int64_t>(r0 >> 4) * tile_stride + (((r0 & 7) << 2) + t) * 4 + ((r0 >> 3) & 1))
            : nullptr;
        const uint32_t* p1 = (r1 >= 0)
            ? (pl + static_cast<int64_t>(r1 >> 4) * tile_stride + (((r1 & 7) << 2) + t) * 4 + ((r1 >> 3) & 1))
            : nullptr;
        int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            const int32_t off = kt * 128;
            const uint32_t w0 = p0 ? p0[off] : 0u;
            const uint32_t w2 = p0 ? p0[off + 2] : 0u;
            const uint32_t w1 = p1 ? p1[off] : 0u;
            const uint32_t w3 = p1 ? p1[off + 2] : 0u;
            const uint32_t* qk = q_col ? (q_col + kt * 64) : nullptr;
            #pragma unroll
            for (int32_t step = 0; step < 8; ++step) {
                const int32_t sh = step * 4;
                const uint32_t a0 = unpack4_pm1(w0, sh);
                const uint32_t a1 = unpack4_pm1(w1, sh);
                const uint32_t a2 = unpack4_pm1(w2, sh);
                const uint32_t a3 = unpack4_pm1(w3, sh);
                const uint32_t b0 = qk ? qk[t * 8 + step] : 0u;
                const uint32_t b1 = qk ? qk[(t + 4) * 8 + step] : 0u;
                ayaka::ptx::mma_m16n8k32_s8(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
        }
        if constexpr (STAGE == 2 && !kPass1Q16) {
            out0 = static_cast<float>(acc0) * st.q8_scale;
            out1 = static_cast<float>(acc2) * st.q8_scale;
        } else {
            out0 = static_cast<float>((acc0 << 8) + acc1) * st.q16_scale;
            out1 = static_cast<float>((acc2 << 8) + acc3) * st.q16_scale;
        }
    };

    for (int32_t grp = warp_global; grp < num_groups16; grp += total_warps) {
        const int32_t idx0 = (grp << 4) + g;
        const int32_t idx1 = idx0 + 8;
        const int32_t r0 = (idx0 < count) ? surv_in[idx0] : -1;
        const int32_t r1 = (idx1 < count) ? surv_in[idx1] : -1;

        float val0 = 0.0f, val1 = 0.0f;
        float d0_16_0 = 0.0f, d0_16_1 = 0.0f, d1_16_0 = 0.0f, d1_16_1 = 0.0f;
        eval_plane_s8(plane, r0, r1, val0, val1);
        if constexpr (STAGE == 4) {
            if constexpr (kPass1Q16) {
                d0_16_0 = (r0 >= 0) ? d0_buf[v_off + r0] : 0.0f;
                d0_16_1 = (r1 >= 0) ? d0_buf[v_off + r1] : 0.0f;
                d1_16_0 = (r0 >= 0) ? d1_buf[v_off + r0] : 0.0f;
                d1_16_1 = (r1 >= 0) ? d1_buf[v_off + r1] : 0.0f;
            } else {
                eval_plane_s8(plane0, r0, r1, d0_16_0, d0_16_1);
                if (st.surv1_count < (vocab >> 2)) {
                    eval_plane_s8(plane1, r0, r1, d1_16_0, d1_16_1);
                } else {
                    d1_16_0 = (r0 >= 0) ? d1_buf[v_off + r0] : 0.0f;
                    d1_16_1 = (r1 >= 0) ? d1_buf[v_off + r1] : 0.0f;
                }
            }
        }

        auto check_row = [&](int32_t row, float d_cur, float d0_16, float d1_16) -> bool {
            if (row < 0) return false;
            const float4 m_a = meta234[static_cast<int64_t>(row) * 2 + 0];
            const float4 m_b = meta234[static_cast<int64_t>(row) * 2 + 1];
            const float slack = meta1[row].w;
            const float base = base_buf[v_off + row];
            float upper = 0.0f;
            if constexpr (STAGE == 2) {
                const float d0 = d0_buf[v_off + row];
                d1_buf[v_off + row] = d_cur;
                const float est2 = base + m_a.x * d0 + m_a.y * d_cur;
                if constexpr (kPass1Q16) {
                    upper = est2 + m_a.z * st.q_hat16_norm + m_b.w * st.q_dq16_norm + slack * st.hidden_norm;
                } else {
                    upper = est2 + m_a.z * st.q_hat8_norm + m_b.w * st.q_dq8_norm + slack * st.hidden_norm;
                }
            } else if constexpr (STAGE == 3) {
                const float d0 = d0_buf[v_off + row];
                const float d1 = d1_buf[v_off + row];
                d2_buf[v_off + row] = d_cur;
                const float est3 = base + m_a.w * (4.0f * d0 + 2.0f * d1 + d_cur);
                est3_buf[v_off + row] = est3;
                if constexpr (kPass1Q16) {
                    upper = est3 + m_b.x * st.q_hat16_norm + m_b.w * st.q_dq16_norm + slack * st.hidden_norm;
                } else {
                    upper = est3 + m_b.x * st.q_hat16_norm +
                            m_b.w * (st.q_dq16_norm + 2.0f * st.q_diff_8_16_norm) + slack * st.hidden_norm;
                }
            } else {
                const float d2 = d2_buf[v_off + row];
                const float est4 = base + m_b.y * (4.0f * d0_16 + 2.0f * d1_16 + d2 + 0.5f * d_cur);
                upper = est4 + m_b.z * st.q_hat16_norm + m_b.w * st.q_dq16_norm +
                        slack * st.hidden_norm;
            }
            return !(upper < edge);
        };

        const bool keep0 = (t == 0) && check_row(r0, val0, d0_16_0, d1_16_0);
        const bool keep1 = (t == 0) && check_row(r1, val1, d0_16_1, d1_16_1);
        const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, keep0);
        const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, keep1);
        const int32_t n0 = __popc(m0), n1 = __popc(m1);
        if (n0 + n1 > 0) {
            int32_t dst = 0;
            if (lane == 0) dst = atomicAdd(out_cnt_ptr, n0 + n1);
            dst = __shfl_sync(0xFFFFFFFFu, dst, 0);
            const uint32_t pre = (1u << lane) - 1u;
            if (keep0) surv_out[dst + __popc(m0 & pre)] = r0;
            if (keep1) surv_out[dst + n0 + __popc(m1 & pre)] = r1;
        }
    }
#endif
}

// Portable refinement fallback for dim % 256 != 0.
template <int32_t STAGE>
__global__ void refine_plane_popc_v3_kernel(
    const uint32_t* __restrict__ plane,
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const float4* __restrict__ meta1,
    const float4* __restrict__ meta234,
    const float* __restrict__ base_buf,
    const float* __restrict__ d0_buf,
    float* __restrict__ d1_buf,
    float* __restrict__ d2_buf,
    float* __restrict__ est3_buf,
    const uint32_t* __restrict__ q_bp8,
    const uint32_t* __restrict__ q_bp16_lo,
    const uint32_t* __restrict__ q_bp16_hi,
    SharedV3* __restrict__ states,
    const int32_t* __restrict__ in_surv,
    int32_t* __restrict__ out_surv,
    int32_t vocab,
    int32_t dim,
    int32_t hidden_dtype,
    float logit_softcap
) {
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    SharedV3& st = states[b];
    const int32_t count =
        (STAGE == 2) ? st.surv1_count : ((STAGE == 3) ? st.surv2_count : st.surv3_count);
    if (count == 0) return;

    extern __shared__ uint32_t smem_raw[];
    const int32_t words = dim >> 5;
    const int32_t q_stride = words + 1;
    uint32_t* s_q_lo = smem_raw;
    uint32_t* s_q_hi = s_q_lo + 8 * q_stride;
    if constexpr (STAGE == 2) {
        const uint32_t* bp = q_bp8 + static_cast<int64_t>(b) * 8 * words;
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < 8 * words; i += kThreads) {
            const int32_t j = i / words, w = i - j * words;
            s_q_lo[j * q_stride + w] = bp[i];
        }
    } else {
        const uint32_t* bplo = q_bp16_lo + static_cast<int64_t>(b) * 8 * words;
        const uint32_t* bphi = q_bp16_hi + static_cast<int64_t>(b) * 8 * words;
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < 8 * words; i += kThreads) {
            const int32_t j = i / words, w = i - j * words;
            s_q_lo[j * q_stride + w] = bplo[i];
            s_q_hi[j * q_stride + w] = bphi[i];
        }
    }
    __syncthreads();

    const int32_t warp_global = static_cast<int32_t>(blockIdx.x) * kWarps + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t total_warps = static_cast<int32_t>(gridDim.x) * kWarps;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int64_t v_off = static_cast<int64_t>(b) * vocab;
    const int32_t* surv_in = in_surv + v_off;
    int32_t* surv_out = out_surv + v_off;
    int32_t* out_cnt_ptr = (STAGE == 2) ? &st.surv2_count : ((STAGE == 3) ? &st.surv3_count : &st.surv4_count);
    const float edge = effective_edge(st.best_exact, st.minp_delta, logit_softcap, hidden_dtype);

    constexpr int32_t kBuf = 16;
    int32_t lbuf[kBuf];
    int32_t ln = 0;

    for (int32_t idx = warp_global; idx < count; idx += total_warps) {
        const int32_t row = surv_in[idx];
        float d_cur = 0.0f, d0_16 = 0.0f, d1_16 = 0.0f;
        if constexpr (STAGE == 2) {
            d_cur = warp_bitplane_dot8(plane + static_cast<int64_t>(row) * words, s_q_lo, words, q_stride, dim, st.q8_scale);
        } else {
            d_cur = warp_bitplane_dot16(plane + static_cast<int64_t>(row) * words, s_q_lo, s_q_hi, words, q_stride, dim, st.q16_scale);
            if constexpr (STAGE == 4) {
                d0_16 = warp_bitplane_dot16(plane0 + static_cast<int64_t>(row) * words, s_q_lo, s_q_hi, words, q_stride, dim, st.q16_scale);
                d1_16 = warp_bitplane_dot16(plane1 + static_cast<int64_t>(row) * words, s_q_lo, s_q_hi, words, q_stride, dim, st.q16_scale);
            }
        }
        if (lane == 0) {
            const float4 m_a = meta234[static_cast<int64_t>(row) * 2 + 0];
            const float4 m_b = meta234[static_cast<int64_t>(row) * 2 + 1];
            const float slack = meta1[row].w;
            const float base = base_buf[v_off + row];
            float upper = 0.0f;
            if constexpr (STAGE == 2) {
                const float d0 = d0_buf[v_off + row];
                d1_buf[v_off + row] = d_cur;
                const float est2 = base + m_a.x * d0 + m_a.y * d_cur;
                upper = est2 + m_a.z * st.q_hat8_norm + m_b.w * st.q_dq8_norm + slack * st.hidden_norm;
            } else if constexpr (STAGE == 3) {
                const float d0 = d0_buf[v_off + row];
                const float d1 = d1_buf[v_off + row];
                d2_buf[v_off + row] = d_cur;
                const float est3 = base + m_a.w * (4.0f * d0 + 2.0f * d1 + d_cur);
                est3_buf[v_off + row] = est3;
                upper = est3 + m_b.x * st.q_hat16_norm +
                        m_b.w * (st.q_dq16_norm + 2.0f * st.q_diff_8_16_norm) + slack * st.hidden_norm;
            } else {
                const float d2 = d2_buf[v_off + row];
                const float est4 = base + m_b.y * (4.0f * d0_16 + 2.0f * d1_16 + d2 + 0.5f * d_cur);
                upper = est4 + m_b.z * st.q_hat16_norm + m_b.w * st.q_dq16_norm + slack * st.hidden_norm;
            }
            if (!(upper < edge)) {
                lbuf[ln++] = row;
                if (ln == kBuf) {
                    const int32_t dst = atomicAdd(out_cnt_ptr, kBuf);
                    #pragma unroll
                    for (int32_t j = 0; j < kBuf; ++j) surv_out[dst + j] = lbuf[j];
                    ln = 0;
                }
            }
        }
    }
    if (lane == 0 && ln > 0) {
        const int32_t dst = atomicAdd(out_cnt_ptr, ln);
        for (int32_t j = 0; j < ln; ++j) surv_out[dst + j] = lbuf[j];
    }
}

// ---------------------------------------------------------------------------
// Step 4b: Stage-3 Re-Seed (tightens best_exact using 3-bit est3 before Stage 4!)
// Exits in 1 cycle whenever surv3_count <= 64 (0 cost on easy steps).
// ---------------------------------------------------------------------------

__global__ void reseed_stage3_eval_v3_kernel(
    const void* __restrict__ head,
    const void* __restrict__ head_scales,
    const uint8_t* __restrict__ head_zeros,
    const void* __restrict__ hidden,
    const int32_t* __restrict__ surv3,
    const float* __restrict__ est3_buf,
    uint64_t* __restrict__ seed_keys,
    SharedV3* __restrict__ states,
    int32_t vocab,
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
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t count = states[b].surv3_count;
    if (count <= 64) return;
    const int32_t seed_id = static_cast<int32_t>(blockIdx.x) * kWarps + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    if (seed_id >= kSeedBlocks) return;

    const int64_t v_off = static_cast<int64_t>(b) * vocab;
    const int32_t* s3 = surv3 + v_off;
    const float* e3 = est3_buf + v_off;

    float best = -INFINITY;
    int32_t best_row = -1;
    for (int32_t i = seed_id + lane * kSeedBlocks; i < count; i += 32 * kSeedBlocks) {
        const int32_t r = s3[i];
        const float ev = e3[r];
        if (ev > best) {
            best = ev;
            best_row = r;
        }
    }
    #pragma unroll
    for (int32_t mask = 16; mask > 0; mask >>= 1) {
        const float oe = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
        const int32_t orow = __shfl_xor_sync(0xFFFFFFFFu, best_row, mask);
        if (oe > best) {
            best = oe;
            best_row = orow;
        }
    }
    uint64_t* sk_b = seed_keys + static_cast<int64_t>(b) * kSeedBlocks;
    if (best_row < 0) {
        if (lane == 0 && top_k > 1) sk_b[seed_id] = 0ULL;
        return;
    }

    const void* h_row = hidden_row_ptr(hidden, b, dim, hidden_dtype);
    const float raw = warp_exact_logit_fmt(
        head, head_scales, head_zeros, h_row, best_row, dim,
        weight_format, hidden_dtype, scale_dtype, group_size, zp_offset, global_scale
    );
    const float logit = apply_softcap(raw, logit_softcap);
    const int32_t cmp_dtype = (logit_softcap > 0.0f) ? AYAKA_DTYPE_FP32 : hidden_dtype;
    if (lane == 0) {
        if (seed_id == 0) states[b].reseed_count = 1;
        if (logit == logit) {
            const uint64_t key = winner_key_dtype(logit, best_row, cmp_dtype);
            if (top_k <= 1) {
                const float best_v = (top_k == 0) ? key_to_logit(key) : logit;
                atomicMax(&states[b].best_exact, ordered(best_v));
                atomicMax(reinterpret_cast<unsigned long long*>(&states[b].winner),
                          static_cast<unsigned long long>(key));
            } else {
                sk_b[seed_id] = key;
            }
        } else if (top_k > 1) {
            sk_b[seed_id] = 0ULL;
        }
    }
}

__global__ void reseed_stage3_merge_v3_kernel(
    const uint64_t* __restrict__ seed_keys,
    SharedV3* __restrict__ states,
    int32_t top_k
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (states[b].surv3_count <= 64) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    __shared__ uint64_t s_k[256];
    const uint64_t* sk_b = seed_keys + static_cast<int64_t>(b) * kSeedBlocks;

    uint64_t v = 0ULL;
    if (tid < kSeedBlocks) {
        v = sk_b[tid];
    } else if (tid < kSeedBlocks + top_k) {
        v = states[b].topk_keys[tid - kSeedBlocks];
    }
    s_k[tid] = v;
    __syncthreads();
    bitonic_sort_u64_desc(s_k, 256);

    if (tid == 0) {
        int32_t keep = 0;
        int32_t prev_row = -1;
        float kth_logit = -INFINITY;
        for (int32_t i = 0; i < 256 && keep < top_k; ++i) {
            const uint64_t key = s_k[i];
            if (key == 0ULL) break;
            const int32_t r = key_to_row(key);
            if (keep > 0 && r == prev_row) continue;
            states[b].topk_keys[keep] = key;
            kth_logit = key_to_logit(key);
            prev_row = r;
            ++keep;
        }
        if (keep > 0) states[b].winner = states[b].topk_keys[0];
        if (keep >= top_k) {
            atomicMax(&states[b].best_exact, ordered(kth_logit));
        }
    }
}

// ---------------------------------------------------------------------------
// Step 5: Warp-Per-Row uint4 Exact Native Stage-5 Verifier
// ---------------------------------------------------------------------------

__global__ void verify_exact_v3_kernel(
    const void* __restrict__ head,
    const void* __restrict__ head_scales,
    const uint8_t* __restrict__ head_zeros,
    const void* __restrict__ hidden,
    const int32_t* __restrict__ surv4,
    uint64_t* __restrict__ cand_keys,
    SharedV3* __restrict__ states,
    int32_t vocab,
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
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    SharedV3& st = states[b];
    const int32_t count = st.surv4_count;
    if (count == 0) return;

    const int32_t warp_global = static_cast<int32_t>(blockIdx.x) * kWarps + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t total_warps = static_cast<int32_t>(gridDim.x) * kWarps;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int64_t v_off = static_cast<int64_t>(b) * vocab;
    const int32_t* s4 = surv4 + v_off;
    uint64_t* ck_b = cand_keys + v_off;
    const void* h_row = hidden_row_ptr(hidden, b, dim, hidden_dtype);

    const uint64_t min_topk_key = (top_k > 1) ? st.topk_keys[top_k - 1] : 0ULL;
    const int32_t cmp_dtype = (logit_softcap > 0.0f) ? AYAKA_DTYPE_FP32 : hidden_dtype;
    const float minp_seed_cut = (top_k == 0)
        ? rounding_edge_dtype(from_ordered(st.best_exact) + st.minp_delta, cmp_dtype)
        : -INFINITY;
    uint64_t local_winner = 0ULL;

    for (int32_t i = warp_global; i < count; i += total_warps) {
        const int32_t row = s4[i];
        const float raw = warp_exact_logit_fmt(
            head, head_scales, head_zeros, h_row, row, dim,
            weight_format, hidden_dtype, scale_dtype, group_size, zp_offset, global_scale
        );
        const float logit = apply_softcap(raw, logit_softcap);
        if (lane == 0 && logit == logit) {
            const uint64_t key = winner_key_dtype(logit, row, cmp_dtype);
            if (top_k == 1) {
                if (key > local_winner) local_winner = key;
            } else if (top_k > 1) {
                if (key >= min_topk_key) {
                    ck_b[atomicAdd(&st.beat_count, 1)] = key;
                }
            } else {
                // Exact min_p mode (top_k == 0): track true rounded z_max & collect superset >= seed cut.
                const float r_logit = key_to_logit(key);
                if (key > local_winner) local_winner = key;
                atomicMax(&st.best_exact, ordered(r_logit));
                if (!(r_logit < minp_seed_cut)) {
                    ck_b[atomicAdd(&st.beat_count, 1)] = key;
                }
            }
        }
    }

    if (lane == 0) {
        if (warp_global == 0) st.survivors = count;
        if (top_k <= 1 && local_winner != 0ULL) {
            atomicMax(reinterpret_cast<unsigned long long*>(&st.winner),
                      static_cast<unsigned long long>(local_winner));
        }
    }
}

// ---------------------------------------------------------------------------
// Step 6: Parallel 256-Thread Finalize (Greedy, Exact Top-K <= 64, Exact min_p)
// ---------------------------------------------------------------------------

__global__ void finalize_v3_kernel(
    const uint64_t* __restrict__ cand_keys,
    SharedV3* __restrict__ states,
    int64_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int32_t vocab,
    int32_t top_k,
    int32_t out_width,
    int32_t cmp_dtype
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    SharedV3& st = states[b];
    int64_t* ids_b = out_ids + static_cast<int64_t>(b) * out_width;
    float* vals_b = out_vals ? (out_vals + static_cast<int64_t>(b) * out_width) : nullptr;

    if (top_k == 1) {
        if (tid == 0) {
            const uint64_t w = st.winner;
            if (w == 0ULL) {
                ids_b[0] = 0;
                if (vals_b) vals_b[0] = NAN;
            } else {
                ids_b[0] = static_cast<int64_t>(key_to_row(w));
                if (vals_b) vals_b[0] = key_to_logit(w);
            }
        }
        return;
    }

    __shared__ uint64_t s_buf[1024];
    __shared__ uint64_t s_best[AYAKA_PRUNED_HEAD_MAX_TOPK];
    __shared__ int32_t s_best_n;
    const uint64_t* ck_b = cand_keys + static_cast<int64_t>(b) * vocab;
    const int32_t beats = st.beat_count;

    if (top_k > 1) {
        // Chunked parallel 256-thread SMEM bitonic merge + dedup (handles any beat_count in O(N)).
        if (tid < top_k) s_best[tid] = st.topk_keys[tid];
        if (tid == 0) {
            int32_t n = 0;
            for (int32_t i = 0; i < top_k; ++i) {
                if (st.topk_keys[i] != 0ULL) s_best[n++] = st.topk_keys[i];
            }
            s_best_n = n;
        }
        __syncthreads();

        constexpr int32_t kChunk = 512;
        for (int32_t c0 = 0; c0 < beats; c0 += kChunk) {
            const int32_t cn = (beats - c0) < kChunk ? (beats - c0) : kChunk;
            const int32_t cur_n = s_best_n;
            const int32_t tot = cur_n + cn;
            for (int32_t i = tid; i < tot; i += kThreads) {
                s_buf[i] = (i < cur_n) ? s_best[i] : ck_b[c0 + (i - cur_n)];
            }
            __syncthreads();
            bitonic_sort_u64_desc(s_buf, tot);
            if (tid == 0) {
                int32_t keep = 0;
                int32_t prev_row = -1;
                for (int32_t i = 0; i < tot && keep < top_k; ++i) {
                    const uint64_t key = s_buf[i];
                    if (key == 0ULL) break;
                    const int32_t r = key_to_row(key);
                    if (keep > 0 && r == prev_row) continue;
                    s_best[keep++] = key;
                    prev_row = r;
                }
                s_best_n = keep;
            }
            __syncthreads();
        }

        const int32_t final_n = s_best_n;
        if (tid < top_k) {
            if (tid < final_n) {
                ids_b[tid] = static_cast<int64_t>(key_to_row(s_best[tid]));
                if (vals_b) vals_b[tid] = key_to_logit(s_best[tid]);
            } else {
                ids_b[tid] = static_cast<int64_t>(tid < vocab ? tid : 0);
                if (vals_b) vals_b[tid] = (final_n > 0) ? -INFINITY : NAN;
            }
        }
        return;
    }

    // Exact min_p mode (top_k == 0): filter against TRUE final z_max + minp_delta (dtype-safe), dedup & sort.
    const float final_cut = rounding_edge_dtype(from_ordered(st.best_exact) + st.minp_delta, cmp_dtype);
    if (tid == 0) s_best_n = 0;
    __syncthreads();
    // Always include st.winner first so rank 0 is guaranteed present even if Stage 5 had 0 beats.
    if (tid == 0 && st.winner != 0ULL) {
        s_buf[0] = st.winner;
        s_best_n = 1;
    }
    __syncthreads();

    for (int32_t i = tid; i < beats; i += kThreads) {
        const uint64_t key = ck_b[i];
        if (key != 0ULL && !(key_to_logit(key) < final_cut)) {
            const int32_t pos = atomicAdd(&s_best_n, 1);
            if (pos < 1024) s_buf[pos] = key;
        }
    }
    __syncthreads();

    const int32_t collected = s_best_n;
    if (collected > 1024) {
        if (tid == 0) st.overflow = 1;
        return;
    }
    bitonic_sort_u64_desc(s_buf, collected);

    if (tid == 0) {
        int32_t uniq = 0;
        int32_t prev_row = -1;
        for (int32_t i = 0; i < collected; ++i) {
            const uint64_t key = s_buf[i];
            if (key == 0ULL) break;
            const int32_t r = key_to_row(key);
            if (uniq > 0 && r == prev_row) continue;
            if (uniq < out_width) {
                s_buf[uniq] = key;
            }
            ++uniq;
            prev_row = r;
        }
        if (uniq > out_width) {
            st.overflow = 1;
            s_best_n = out_width;
        } else {
            s_best_n = uniq;
        }
    }
    __syncthreads();

    const int32_t n_out = s_best_n;
    for (int32_t i = tid; i < out_width; i += kThreads) {
        if (i < n_out) {
            ids_b[i] = static_cast<int64_t>(key_to_row(s_buf[i]));
            if (vals_b) vals_b[i] = key_to_logit(s_buf[i]);
        } else {
            ids_b[i] = 0;
            if (vals_b) vals_b[i] = -INFINITY;
        }
    }
}

inline int64_t align16_i64(int64_t n) {
    return (n + 15) & ~static_cast<int64_t>(15);
}

inline bool device_uses_s8_mma() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        return false;
    }
    return major >= 10;  // Blackwell SM100/SM120 (no b1 XOR+POPC MMA; uses s8 MMA)
}

}  // namespace

extern "C" AYAKA_API int64_t ayaka_pruned_head_work_bytes(
    int32_t vocab, int32_t dim, int32_t rank, int32_t max_batch
) {
    if (vocab <= 0 || dim <= 0 || dim % 32 != 0 || rank <= 0 || rank % 64 != 0 ||
        max_batch <= 0 || max_batch > AYAKA_PRUNED_HEAD_MAX_BATCH) {
        return -1;
    }
    const int64_t B = max_batch;
    const int64_t words = dim / 32;
    const int64_t scan_blocks = (static_cast<int64_t>(vocab) + kRowsPerBlockMma - 1) / kRowsPerBlockMma;
    int64_t off = 0;
    off = align16_i64(off + B * dim * 4);              // query_buf
    off = align16_i64(off + B * dim * 4);              // rht_tmp
    off = align16_i64(off + B * rank * 4);             // projected
    off = align16_i64(off + B * 8 * words * 4);        // q_bp8
    off = align16_i64(off + B * 8 * words * 4);        // q_bp16_lo
    off = align16_i64(off + B * 8 * words * 4);        // q_bp16_hi
    off = align16_i64(off + B * dim);                  // q_i8
    off = align16_i64(off + B * dim);                  // q_i16_hi
    off = align16_i64(off + B * dim);                  // q_i16_lo
    off = align16_i64(off + B * vocab * 4);            // base_buf
    off = align16_i64(off + B * vocab * 4);            // d0_buf
    off = align16_i64(off + B * vocab * 4);            // d1_buf
    off = align16_i64(off + B * vocab * 4);            // d2_buf
    off = align16_i64(off + B * vocab * 4);            // upper1 (reused as est3_buf after Pass 1!)
    off = align16_i64(off + B * scan_blocks * 4);      // block_est
    off = align16_i64(off + B * scan_blocks * 4);      // block_row
    off = align16_i64(off + B * kMaxTier0 * 8);        // tier0_keys
    off = align16_i64(off + B * kMaxTier0 * 4);        // tier0_logits
    off = align16_i64(off + B * kSeedBlocks * 8);      // seed_keys
    off = align16_i64(off + B * vocab * 4);            // surv_a
    off = align16_i64(off + B * vocab * 4);            // surv_b
    off = align16_i64(off + B * vocab * 8);            // cand_keys
    off = align16_i64(off + B * ((vocab + 31) / 32) * 4);  // active_mask
    return off;
}

extern "C" AYAKA_API int32_t ayaka_pruned_head(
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
    const int32_t* tier0_rows,
    int32_t num_tier0,
    const uint32_t* token_bitmask,
    const float* temperature,
    const float* min_p,
    void* work,
    void* state,
    int64_t* out_ids,
    float* out_vals,
    int32_t batch,
    int32_t vocab,
    int32_t dim,
    int32_t rank,
    int32_t top_k,
    int32_t out_width,
    int32_t weight_format,
    int32_t hidden_dtype,
    int32_t scale_dtype,
    int32_t group_size,
    int32_t zp_offset,
    float global_scale,
    int32_t planes_tiled,
    int32_t use_rht,
    int32_t force_s8,
    float logit_softcap,
    void* stream
) {
    if (!hidden || !head || !plane0 || !plane1 || !plane2 || !plane3 || !coords || !meta1 ||
        !meta234 || !basis || !mean || !work || !state || !out_ids ||
        batch <= 0 || batch > AYAKA_PRUNED_HEAD_MAX_BATCH ||
        vocab <= 0 || dim <= 0 || dim % 32 != 0 || (dim >> 5) > kMaxDimWords ||
        rank <= 0 || rank % 64 != 0 || rank > dim ||
        top_k < 0 || top_k > AYAKA_PRUNED_HEAD_MAX_TOPK || top_k > vocab ||
        out_width <= 0 || (top_k > 0 && out_width < top_k) ||
        (top_k == 0 && (out_width > AYAKA_PRUNED_HEAD_MINP_MAX_CANDS || !temperature || !min_p)) ||
        weight_format < 0 || weight_format > AYAKA_WFMT_NVFP4_BLK16 ||
        hidden_dtype < 0 || hidden_dtype > AYAKA_DTYPE_FP32 ||
        num_tier0 < 0 || num_tier0 > kMaxTier0) {
        return -1;
    }
    if (weight_format >= AYAKA_WFMT_FP8_BLOCK128 && !head_scales) return -1;
    if (weight_format == AYAKA_WFMT_INT4_G128_ASYM && !head_zeros) return -1;
    if ((weight_format == AYAKA_WFMT_INT4_G128_SYM ||
         weight_format == AYAKA_WFMT_INT4_G128_ASYM) &&
        (group_size <= 0 || dim % group_size != 0)) {
        return -1;
    }

    const auto on = reinterpret_cast<cudaStream_t>(stream);
    auto* states = reinterpret_cast<SharedV3*>(state);
    auto* base_ptr = reinterpret_cast<uint8_t*>(work);
    const int64_t B = batch;
    const int64_t words = dim / 32;
    const int32_t scan_blocks = (vocab + kRowsPerBlockMma - 1) / kRowsPerBlockMma;
    const int32_t mask_words = (vocab + 31) / 32;

    int64_t off = 0;
    auto alloc = [&](int64_t bytes) -> void* {
        void* p = base_ptr + off;
        off = align16_i64(off + bytes);
        return p;
    };
    auto* query_buf = reinterpret_cast<float*>(alloc(B * dim * 4));
    auto* rht_tmp = reinterpret_cast<float*>(alloc(B * dim * 4));
    auto* projected = reinterpret_cast<float*>(alloc(B * rank * 4));
    auto* q_bp8 = reinterpret_cast<uint32_t*>(alloc(B * 8 * words * 4));
    auto* q_bp16_lo = reinterpret_cast<uint32_t*>(alloc(B * 8 * words * 4));
    auto* q_bp16_hi = reinterpret_cast<uint32_t*>(alloc(B * 8 * words * 4));
    auto* q_i8 = reinterpret_cast<int8_t*>(alloc(B * dim));
    auto* q_i16_hi = reinterpret_cast<int8_t*>(alloc(B * dim));
    auto* q_i16_lo = reinterpret_cast<int8_t*>(alloc(B * dim));
    auto* base_buf = reinterpret_cast<float*>(alloc(B * vocab * 4));
    auto* d0_buf = reinterpret_cast<float*>(alloc(B * vocab * 4));
    auto* d1_buf = reinterpret_cast<float*>(alloc(B * vocab * 4));
    auto* d2_buf = reinterpret_cast<float*>(alloc(B * vocab * 4));
    auto* upper1 = reinterpret_cast<float*>(alloc(B * vocab * 4));  // also reused as est3_buf after Pass 1!
    auto* block_est = reinterpret_cast<float*>(alloc(B * scan_blocks * 4));
    auto* block_row = reinterpret_cast<int32_t*>(alloc(B * scan_blocks * 4));
    auto* tier0_keys = reinterpret_cast<uint64_t*>(alloc(B * kMaxTier0 * 8));
    auto* tier0_logits = reinterpret_cast<float*>(alloc(B * kMaxTier0 * 4));
    auto* seed_keys = reinterpret_cast<uint64_t*>(alloc(B * kSeedBlocks * 8));
    auto* surv_a = reinterpret_cast<int32_t*>(alloc(B * vocab * 4));
    auto* surv_b = reinterpret_cast<int32_t*>(alloc(B * vocab * 4));
    auto* cand_keys = reinterpret_cast<uint64_t*>(alloc(B * vocab * 8));
    auto* active_mask = reinterpret_cast<uint32_t*>(alloc(B * mask_words * 4));

    // Step 0: Project + Residual + 2-Stage Block-RHT + Split q_int8/q_int16 packing
    project_v3_kernel<<<dim3(rank, batch), kThreads, 0, on>>>(
        hidden, basis, projected, dim, rank, hidden_dtype
    );
    residual_rht_quant_v3_kernel<<<batch, kThreads, 0, on>>>(
        hidden, basis, mean, projected, query_buf, rht_tmp,
        q_bp8, q_bp16_lo, q_bp16_hi, q_i8, q_i16_hi, q_i16_lo,
        temperature, min_p, states, dim, rank, top_k, hidden_dtype, use_rht
    );

    // Step 1: Tier-0 Hot-Vocab Exact Seed before Pass 1
    if (tier0_rows != nullptr && num_tier0 > 0) {
        tier0_seed_eval_v3_kernel<<<dim3((num_tier0 + kWarps - 1) / kWarps, batch), kThreads, 0, on>>>(
            head, head_scales, head_zeros, hidden, tier0_rows, num_tier0,
            token_bitmask, mask_words, tier0_keys, tier0_logits, states,
            dim, top_k, weight_format, hidden_dtype, scale_dtype, group_size, zp_offset,
            global_scale, logit_softcap
        );
        if (top_k > 1) {
            tier0_sort_v3_kernel<<<batch, kThreads, 0, on>>>(tier0_keys, num_tier0, states, top_k);
        }
    }

    // Step 2: Shared-plane0 Pass 1 (q_int16 at H >= 4096 eliminates Stage-4 plane0/1 re-reads;
    // q_int8 at H < 4096 keeps 1-MMA Pass 1 throughput!)
    const bool can_tiled = (planes_tiled != 0) && (dim % 256 == 0);
    const bool use_s8 = can_tiled && ((force_s8 != 0) || device_uses_s8_mma());
    const bool use_b1 = can_tiled && !use_s8;
    const int32_t k_tiles = dim >> 8;
    const size_t smem_p1_q16_per_b = static_cast<size_t>(2 * dim + rank * 4 + kPass1Warps * 8);
    const bool pass1_q16 = can_tiled && (dim >= 4096) && (smem_p1_q16_per_b <= 45056u);

    if (use_b1) {
        if (pass1_q16) {
            const bool share_p1 = (static_cast<size_t>(batch) * smem_p1_q16_per_b) <= 45056u;
            auto launch_b1_q16 = [&](auto b_tag, dim3 g_p1, size_t sm) {
                constexpr int32_t kB = decltype(b_tag)::value;
                pass1_plane0_b1_q16_kernel<kB><<<g_p1, kPass1Warps * 32, sm, on>>>(
                    plane0, coords, reinterpret_cast<const float4*>(meta1), projected,
                    q_bp16_lo, q_bp16_hi, token_bitmask, mask_words, states, base_buf, d0_buf, upper1,
                    block_est, block_row, vocab, dim, rank, hidden_dtype, logit_softcap
                );
            };
            if (!share_p1 || batch == 1) {
                launch_b1_q16(std::integral_constant<int32_t, 1>{}, dim3(scan_blocks, batch), smem_p1_q16_per_b);
            } else if (batch == 2) {
                launch_b1_q16(std::integral_constant<int32_t, 2>{}, dim3(scan_blocks, 1), 2 * smem_p1_q16_per_b);
            } else if (batch == 3) {
                launch_b1_q16(std::integral_constant<int32_t, 3>{}, dim3(scan_blocks, 1), 3 * smem_p1_q16_per_b);
            } else {
                launch_b1_q16(std::integral_constant<int32_t, 4>{}, dim3(scan_blocks, 1), 4 * smem_p1_q16_per_b);
            }
        } else {
            const size_t smem_b1 = static_cast<size_t>(
                batch * k_tiles * 32 * 8 + batch * rank * 4 + batch * kPass1Warps * 8
            );
            auto launch_b1 = [&](auto b_tag) {
                constexpr int32_t kB = decltype(b_tag)::value;
                pass1_plane0_b1_v3_kernel<kB><<<scan_blocks, kPass1Warps * 32, smem_b1, on>>>(
                    plane0, coords, reinterpret_cast<const float4*>(meta1), projected, q_bp8,
                    token_bitmask, mask_words, states, base_buf, d0_buf, upper1,
                    block_est, block_row, vocab, dim, rank, hidden_dtype, logit_softcap
                );
            };
            if (batch == 1) launch_b1(std::integral_constant<int32_t, 1>{});
            else if (batch == 2) launch_b1(std::integral_constant<int32_t, 2>{});
            else if (batch == 3) launch_b1(std::integral_constant<int32_t, 3>{});
            else launch_b1(std::integral_constant<int32_t, 4>{});
        }
    } else if (use_s8) {
        if (pass1_q16) {
            const bool share_p1 = (static_cast<size_t>(batch) * smem_p1_q16_per_b) <= 45056u;
            auto launch_s8_q16 = [&](auto b_tag, dim3 g_p1, size_t sm) {
                constexpr int32_t kB = decltype(b_tag)::value;
                pass1_plane0_s8_q16_kernel<kB><<<g_p1, kPass1Warps * 32, sm, on>>>(
                    plane0, coords, reinterpret_cast<const float4*>(meta1), projected,
                    q_i16_hi, q_i16_lo, token_bitmask, mask_words, states, base_buf, d0_buf, upper1,
                    block_est, block_row, vocab, dim, rank, hidden_dtype, logit_softcap
                );
            };
            if (!share_p1 || batch == 1) {
                launch_s8_q16(std::integral_constant<int32_t, 1>{}, dim3(scan_blocks, batch), smem_p1_q16_per_b);
            } else if (batch == 2) {
                launch_s8_q16(std::integral_constant<int32_t, 2>{}, dim3(scan_blocks, 1), 2 * smem_p1_q16_per_b);
            } else if (batch == 3) {
                launch_s8_q16(std::integral_constant<int32_t, 3>{}, dim3(scan_blocks, 1), 3 * smem_p1_q16_per_b);
            } else {
                launch_s8_q16(std::integral_constant<int32_t, 4>{}, dim3(scan_blocks, 1), 4 * smem_p1_q16_per_b);
            }
        } else {
            const size_t smem_s8 = static_cast<size_t>(
                batch * dim + batch * rank * 4 + batch * kPass1Warps * 8
            );
            auto launch_s8 = [&](auto b_tag) {
                constexpr int32_t kB = decltype(b_tag)::value;
                pass1_plane0_s8_v3_kernel<kB><<<scan_blocks, kPass1Warps * 32, smem_s8, on>>>(
                    plane0, coords, reinterpret_cast<const float4*>(meta1), projected, q_i8,
                    token_bitmask, mask_words, states, base_buf, d0_buf, upper1,
                    block_est, block_row, vocab, dim, rank, hidden_dtype, logit_softcap
                );
            };
            if (batch == 1) launch_s8(std::integral_constant<int32_t, 1>{});
            else if (batch == 2) launch_s8(std::integral_constant<int32_t, 2>{});
            else if (batch == 3) launch_s8(std::integral_constant<int32_t, 3>{});
            else launch_s8(std::integral_constant<int32_t, 4>{});
        }
    } else {
        const int64_t q_stride = words + 1;
        const size_t smem_popc = static_cast<size_t>((8 * q_stride + rank + 2 * kPass1Warps) * 4);
        pass1_plane0_popc_v3_kernel<<<dim3(scan_blocks, batch), kPass1Warps * 32, smem_popc, on>>>(
            plane0, coords, reinterpret_cast<const float4*>(meta1), projected, q_bp8,
            token_bitmask, mask_words, states, base_buf, d0_buf, upper1,
            block_est, block_row, vocab, dim, rank, hidden_dtype, logit_softcap
        );
    }

    // Step 3: Dynamic Pass-1 Seeds (128 warps/row) + Merge with Tier-0 + Filter Pass 1
    seed_eval_v3_kernel<<<dim3(kSeedBlocks / kWarps, batch), kThreads, 0, on>>>(
        head, head_scales, head_zeros, hidden, block_est, block_row, seed_keys, states,
        scan_blocks, dim, top_k, weight_format, hidden_dtype, scale_dtype, group_size, zp_offset,
        global_scale, logit_softcap
    );
    if (top_k > 1) {
        seed_merge_v3_kernel<<<batch, kThreads, 0, on>>>(seed_keys, states, top_k);
    }
    filter_pass1_v3_kernel<<<dim3((vocab + kThreads - 1) / kThreads, batch), kThreads, 0, on>>>(
        upper1, token_bitmask, mask_words, states, surv_a, active_mask, vocab, hidden_dtype, logit_softcap
    );

    // Step 4: Progressive Bit-Plane Cascade (shared-plane coalesced fused23 when surv1>=vocab/4!)
    const dim3 refine_grid(kPersistentBlocks, batch);
    if (use_b1) {
        const size_t smem_q8 = static_cast<size_t>(k_tiles * 32 * 8);
        const size_t smem_q16 = static_cast<size_t>(k_tiles * 32 * 16);
        const bool can_share_b = (static_cast<size_t>(batch) * smem_q16) <= 45056u;
        const int32_t p1q16 = pass1_q16 ? 1 : 0;
        auto launch_f23_b1 = [&](auto b_tag, dim3 g_f23, size_t sm) {
            constexpr int32_t kB = decltype(b_tag)::value;
            refine_fused23_b1_v3_kernel<kB><<<g_f23, kThreads, sm, on>>>(
                plane1, plane2, reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
                base_buf, d0_buf, d1_buf, d2_buf, upper1, q_bp16_lo, q_bp16_hi, active_mask,
                states, surv_a, vocab, dim, hidden_dtype, logit_softcap, p1q16
            );
        };
        if (!can_share_b || batch == 1) {
            launch_f23_b1(std::integral_constant<int32_t, 1>{}, refine_grid, smem_q16);
        } else if (batch == 2) {
            launch_f23_b1(std::integral_constant<int32_t, 2>{}, dim3(kPersistentBlocks, 1), 2 * smem_q16);
        } else if (batch == 3) {
            launch_f23_b1(std::integral_constant<int32_t, 3>{}, dim3(kPersistentBlocks, 1), 3 * smem_q16);
        } else {
            launch_f23_b1(std::integral_constant<int32_t, 4>{}, dim3(kPersistentBlocks, 1), 4 * smem_q16);
        }
        auto launch_refine_b1 = [&](auto q16_tag) {
            constexpr bool kQ16 = decltype(q16_tag)::value;
            refine_plane_b1_v3_kernel<2, kQ16><<<refine_grid, kThreads, kQ16 ? smem_q16 : smem_q8, on>>>(
                plane1, plane0, plane1, reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
                base_buf, d0_buf, d1_buf, d2_buf, upper1, q_bp8, q_bp16_lo, q_bp16_hi,
                states, surv_a, surv_b, vocab, dim, hidden_dtype, logit_softcap
            );
            refine_plane_b1_v3_kernel<3, kQ16><<<refine_grid, kThreads, smem_q16, on>>>(
                plane2, plane0, plane1, reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
                base_buf, d0_buf, d1_buf, d2_buf, upper1, q_bp8, q_bp16_lo, q_bp16_hi,
                states, surv_b, surv_a, vocab, dim, hidden_dtype, logit_softcap
            );
            reseed_stage3_eval_v3_kernel<<<dim3(kSeedBlocks / kWarps, batch), kThreads, 0, on>>>(
                head, head_scales, head_zeros, hidden, surv_a, upper1, seed_keys, states,
                vocab, dim, top_k, weight_format, hidden_dtype, scale_dtype, group_size, zp_offset,
                global_scale, logit_softcap
            );
            if (top_k > 1) {
                reseed_stage3_merge_v3_kernel<<<batch, kThreads, 0, on>>>(seed_keys, states, top_k);
            }
            refine_plane_b1_v3_kernel<4, kQ16><<<refine_grid, kThreads, smem_q16, on>>>(
                plane3, plane0, plane1, reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
                base_buf, d0_buf, d1_buf, d2_buf, upper1, q_bp8, q_bp16_lo, q_bp16_hi,
                states, surv_a, surv_b, vocab, dim, hidden_dtype, logit_softcap
            );
        };
        if (pass1_q16) launch_refine_b1(std::true_type{});
        else launch_refine_b1(std::false_type{});
    } else if (use_s8) {
        const size_t smem_s8_1 = static_cast<size_t>(dim);
        const size_t smem_s8_2 = static_cast<size_t>(2 * dim);
        const bool can_share_b = (static_cast<size_t>(batch) * smem_s8_2) <= 45056u;
        const int32_t p1q16 = pass1_q16 ? 1 : 0;
        auto launch_f23_s8 = [&](auto b_tag, dim3 g_f23, size_t sm) {
            constexpr int32_t kB = decltype(b_tag)::value;
            refine_fused23_s8_v3_kernel<kB><<<g_f23, kThreads, sm, on>>>(
                plane1, plane2, reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
                base_buf, d0_buf, d1_buf, d2_buf, upper1, q_i16_hi, q_i16_lo, active_mask,
                states, surv_a, vocab, dim, hidden_dtype, logit_softcap, p1q16
            );
        };
        if (!can_share_b || batch == 1) {
            launch_f23_s8(std::integral_constant<int32_t, 1>{}, refine_grid, smem_s8_2);
        } else if (batch == 2) {
            launch_f23_s8(std::integral_constant<int32_t, 2>{}, dim3(kPersistentBlocks, 1), 2 * smem_s8_2);
        } else if (batch == 3) {
            launch_f23_s8(std::integral_constant<int32_t, 3>{}, dim3(kPersistentBlocks, 1), 3 * smem_s8_2);
        } else {
            launch_f23_s8(std::integral_constant<int32_t, 4>{}, dim3(kPersistentBlocks, 1), 4 * smem_s8_2);
        }
        auto launch_refine_s8 = [&](auto q16_tag) {
            constexpr bool kQ16 = decltype(q16_tag)::value;
            refine_plane_s8_v3_kernel<2, kQ16><<<refine_grid, kThreads, kQ16 ? smem_s8_2 : smem_s8_1, on>>>(
                plane1, plane0, plane1, reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
                base_buf, d0_buf, d1_buf, d2_buf, upper1, q_i8, q_i16_hi, q_i16_lo,
                states, surv_a, surv_b, vocab, dim, hidden_dtype, logit_softcap
            );
            refine_plane_s8_v3_kernel<3, kQ16><<<refine_grid, kThreads, smem_s8_2, on>>>(
                plane2, plane0, plane1, reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
                base_buf, d0_buf, d1_buf, d2_buf, upper1, q_i8, q_i16_hi, q_i16_lo,
                states, surv_b, surv_a, vocab, dim, hidden_dtype, logit_softcap
            );
            reseed_stage3_eval_v3_kernel<<<dim3(kSeedBlocks / kWarps, batch), kThreads, 0, on>>>(
                head, head_scales, head_zeros, hidden, surv_a, upper1, seed_keys, states,
                vocab, dim, top_k, weight_format, hidden_dtype, scale_dtype, group_size, zp_offset,
                global_scale, logit_softcap
            );
            if (top_k > 1) {
                reseed_stage3_merge_v3_kernel<<<batch, kThreads, 0, on>>>(seed_keys, states, top_k);
            }
            refine_plane_s8_v3_kernel<4, kQ16><<<refine_grid, kThreads, smem_s8_2, on>>>(
                plane3, plane0, plane1, reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
                base_buf, d0_buf, d1_buf, d2_buf, upper1, q_i8, q_i16_hi, q_i16_lo,
                states, surv_a, surv_b, vocab, dim, hidden_dtype, logit_softcap
            );
        };
        if (pass1_q16) launch_refine_s8(std::true_type{});
        else launch_refine_s8(std::false_type{});
    } else {
        const int64_t q_stride = words + 1;
        const size_t smem_p8 = static_cast<size_t>(8 * q_stride * 4);
        const size_t smem_p16 = static_cast<size_t>(16 * q_stride * 4);
        refine_plane_popc_v3_kernel<2><<<refine_grid, kThreads, smem_p8, on>>>(
            plane1, plane0, plane1, reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
            base_buf, d0_buf, d1_buf, d2_buf, upper1, q_bp8, q_bp16_lo, q_bp16_hi,
            states, surv_a, surv_b, vocab, dim, hidden_dtype, logit_softcap
        );
        refine_plane_popc_v3_kernel<3><<<refine_grid, kThreads, smem_p16, on>>>(
            plane2, plane0, plane1, reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
            base_buf, d0_buf, d1_buf, d2_buf, upper1, q_bp8, q_bp16_lo, q_bp16_hi,
            states, surv_b, surv_a, vocab, dim, hidden_dtype, logit_softcap
        );
        reseed_stage3_eval_v3_kernel<<<dim3(kSeedBlocks / kWarps, batch), kThreads, 0, on>>>(
            head, head_scales, head_zeros, hidden, surv_a, upper1, seed_keys, states,
            vocab, dim, top_k, weight_format, hidden_dtype, scale_dtype, group_size, zp_offset,
            global_scale, logit_softcap
        );
        if (top_k > 1) {
            reseed_stage3_merge_v3_kernel<<<batch, kThreads, 0, on>>>(seed_keys, states, top_k);
        }
        refine_plane_popc_v3_kernel<4><<<refine_grid, kThreads, smem_p16, on>>>(
            plane3, plane0, plane1, reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
            base_buf, d0_buf, d1_buf, d2_buf, upper1, q_bp8, q_bp16_lo, q_bp16_hi,
            states, surv_a, surv_b, vocab, dim, hidden_dtype, logit_softcap
        );
    }

    // Step 5: Warp-Per-Row uint4 Exact Native Stage-5 Verification
    verify_exact_v3_kernel<<<dim3(64, batch), kThreads, 0, on>>>(
        head, head_scales, head_zeros, hidden, surv_b, cand_keys, states,
        vocab, dim, top_k, weight_format, hidden_dtype, scale_dtype, group_size, zp_offset,
        global_scale, logit_softcap
    );

    // Step 6: Parallel 256-Thread Finalize (Greedy, Top-K <= 64, or Exact min_p)
    const int32_t cmp_dtype = (logit_softcap > 0.0f) ? AYAKA_DTYPE_FP32 : hidden_dtype;
    finalize_v3_kernel<<<batch, kThreads, 0, on>>>(
        cand_keys, states, out_ids, out_vals, vocab, top_k, out_width, cmp_dtype
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}
