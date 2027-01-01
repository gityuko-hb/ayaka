/*
 * High-Batch PrunedHead (Regime 2: B = 5..512+):
 *   - Reuses the exact same 4-bit unified lane-swizzled plane0..3 index as PrunedHead v3 (0 duplication!)
 *   - Single-Pass Fused W4A8 Tensor Core scan (mma.m16n8k32.s8, 1-limb q_i8 after 2-Stage Block-RHT)
 *     with 2-stage cp.async.cg.16 pipeline & L2-reuse grid order (blockIdx.x = batch_tile, blockIdx.y = vocab_tile)
 *   - In-Register Epilogue Prune + Certified Lower-Bound Dynamic Raising + Per-Row Overflow Valve
 *     (0 byte est[B, V] HBM buffer!)
 *   - Inverted Row-Grouped Stage-5 Verifier across all 9 ExpertWeightFormat encodings:
 *     groups surviving (b, v) pairs by vocab row v and reads each surviving W[v] ONCE per 8 batch rows!
 *     (Self-resetting vocab_deg/vocab_cur counters -> 0 cudaMemsetAsync, 100% CUDA-Graph-safe!)
 */

#include <cub/block/block_scan.cuh>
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
constexpr int32_t kMaxTier0 = 512;
constexpr int32_t kSeedParts = 32;  // 32 vocab partitions for 1-bit plane0 pre-seed at H >= 4096
constexpr int32_t kSurvCap = AYAKA_PRUNED_HEAD_BATCHED_SURV_CAP;  // 4096 post-filter Stage-5 cap/row
constexpr int32_t kRawSurvCap = 12288;  // pre-filter W4A8/W4A16 survivor buffer/row
constexpr int32_t kScanBlocks = 64;
constexpr int32_t kBatchChunk = 8;  // batch rows accumulated per single W[v] read in Stage 5 & Tier-0
constexpr int32_t kMaxDimWords = 1024;  // supports dim up to 32,768

// Deterministic Rademacher sign seeds shared bit-for-bit with pruned_head.cu and pruned.py.
constexpr uint32_t kRhtSeed1 = 0x13579BDFu;
constexpr uint32_t kRhtSeed2 = 0x2468ACE1u;

struct alignas(16) SharedBatched {
    float mean_dot;          // [0] mu . h
    float q8_scale;          // [1] max(|q_rot|) / 127.0f
    float q_hat8_norm;       // [2] max(||q_hat8||, ||q||)
    float hidden_norm;       // [3] ||h||
    int32_t best_exact;      // [4] ordered exact threshold logit (monotonic)
    int32_t survivors;       // [5] exact rows verified in Stage 5 for this row
    float q_dq8_norm;        // [6] ||q_rot - q_hat8|| + rht_slack
    float proj16_scale;      // [7] max(|proj|) / 32639.0f
    float proj_dq16_norm;    // [8] ||proj - proj_hat16||
    int32_t dyn_thresh;      // [9] dynamic certified lower bound (ordered)
    int32_t surv_cnt;        // [10] raw W4A8 survivors written (capped at kSurvCap)
    int32_t beat_count;      // [11] Stage-5 candidates collected into cand_keys
    int32_t q8_sum;          // [12] sum_k q_i8[k] (or q_i16_hi[k] in W4A16 mode)
    int32_t overflow;        // [13] 1 if row overflowed kSurvCap or min_p out_width or degenerate
    float minp_delta;        // [14] T * log(min_p) - slack (<= 0; 0 in top_k mode)
    int32_t unique_vocab;    // [15] written on states[0]: total unique W[v] rows read in Stage 5
    uint64_t winner;         // [16..17] best exact (val, ~row) key
    uint64_t best_est_key;   // [18..19] best W4A8/W4A16 est4 (est4, ~row) key for post-scan polish
    uint64_t topk_keys[AYAKA_PRUNED_HEAD_MAX_TOPK];  // [20..147]
    float hist_base;                                 // [148] lower4 histogram base (top_k > 1)
    float hist_step;                                 // [149] lower4 histogram bin width (>0 active)
    int32_t lower_hist[64];                          // [150..213] certified lower4 bin counts
    int32_t q_lo_sum;                                // [214] sum_k q_i16_lo[k] in W4A16 mode (0 in W4A8)
    uint8_t _pad_tail[
        AYAKA_PRUNED_HEAD_BATCHED_ROW_STATE_BYTES - 16 * 4 - 16
        - AYAKA_PRUNED_HEAD_MAX_TOPK * 8 - 8 - 64 * 4 - 4
    ];
};
static_assert(
    sizeof(SharedBatched) == AYAKA_PRUNED_HEAD_BATCHED_ROW_STATE_BYTES,
    "SharedBatched size mismatch"
);

struct alignas(16) GlobalBatchedState {
    int32_t num_unique_v;
    int32_t total_pairs;
    int32_t _pad[2];
    int32_t block_totals[kScanBlocks];
};

// ---------------------------------------------------------------------------
// Ordering, rounding, bitmask, RHT, and 4-bit unpack helpers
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

__device__ __forceinline__ uint64_t est_key_f32(float est, int32_t row) {
    const uint32_t high = static_cast<uint32_t>(ordered(est)) ^ 0x80000000u;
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

__device__ __noinline__ float apply_softcap_slow(float z, float softcap) {
    const double c = static_cast<double>(softcap);
    return static_cast<float>(tanh(static_cast<double>(z) / c) * c);
}

__device__ __forceinline__ float apply_softcap(float z, float softcap) {
    if (__builtin_expect(!(softcap > 0.0f), 1)) {
        return z;
    }
    return apply_softcap_slow(z, softcap);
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

// Unpack 4 bits from 1-bit plane0 into {0, 1} bytes for fast 1-bit s8 MMA pre-seed.
__device__ __forceinline__ uint32_t unpack4_w1_u1(uint32_t w0, int32_t sh) {
    return (((w0 >> sh) & 0xFu) * 0x00204081u) & 0x01010101u;
}

// Reconstruct 4 unsigned 4-bit codes in {0..15} (valid positive signed int8!) from (w0=MSB .. w3=LSB).
// dot(2*code - 15, q_i8) = 2 * dot(code, q_i8) - 15 * sum(q_i8) -> zero NOT, zero *0xF0, zero __vsub4!
__device__ __forceinline__ uint32_t unpack4_w4_u4(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int32_t sh
) {
    const uint32_t p3 = (((w0 >> sh) & 0xFu) * 0x01020408u) & 0x08080808u;
    const uint32_t p2 = (((w1 >> sh) & 0xFu) * 0x00810204u) & 0x04040404u;
    const uint32_t p1 = (((w2 >> sh) & 0xFu) * 0x00408102u) & 0x02020202u;
    const uint32_t p0 = (((w3 >> sh) & 0xFu) * 0x00204081u) & 0x01010101u;
    return p3 | p2 | p1 | p0;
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

// ---------------------------------------------------------------------------
// Row-Grouped Multi-Query Exact Native Dot Product (1 read of W[row] -> up to 8 batch queries!)
// Preserves exact float_gemv.cu FMA order for AYAKA_WFMT_FP32 + AYAKA_DTYPE_FP32!
// ---------------------------------------------------------------------------

__device__ __forceinline__ void warp_exact_logit_chunk8_fmt(
    const void* __restrict__ head,
    const void* __restrict__ head_scales,
    const uint8_t* __restrict__ head_zeros,
    const void* const (&h_rows)[kBatchChunk],
    int32_t cnt,
    int32_t row,
    int32_t dim,
    int32_t weight_format,
    int32_t hidden_dtype,
    int32_t scale_dtype,
    int32_t group_size,
    int32_t zp_offset,
    float global_scale,
    float (&out_sums)[kBatchChunk]
) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    float acc[kBatchChunk];
    #pragma unroll
    for (int32_t c = 0; c < kBatchChunk; ++c) acc[c] = 0.0f;

    if (weight_format == AYAKA_WFMT_FP32 && hidden_dtype == AYAKA_DTYPE_FP32) {
        const float* w = reinterpret_cast<const float*>(head) + static_cast<int64_t>(row) * dim;
        for (int32_t k = lane * 4; k < dim; k += 32 * 4) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w + k);
            const float* wf = reinterpret_cast<const float*>(&wv);
            for (int32_t c = 0; c < cnt; ++c) {
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    reinterpret_cast<const float*>(h_rows[c]) + k
                );
                const float* xf = reinterpret_cast<const float*>(&xv);
                float p = wf[0] * xf[0];
                p = fmaf(wf[1], xf[1], p);
                p = fmaf(wf[2], xf[2], p);
                p = fmaf(wf[3], xf[3], p);
                acc[c] += p;
            }
        }
    } else if (weight_format == AYAKA_WFMT_BF16 && hidden_dtype == AYAKA_DTYPE_BF16) {
        const __nv_bfloat16* w =
            reinterpret_cast<const __nv_bfloat16*>(head) + static_cast<int64_t>(row) * dim;
        for (int32_t k = lane * 8; k < dim; k += 32 * 8) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w + k);
            const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) wf[i] = __bfloat1622float2(w2[i]);
            for (int32_t c = 0; c < cnt; ++c) {
                const uint4 hv = *reinterpret_cast<const uint4*>(
                    reinterpret_cast<const __nv_bfloat16*>(h_rows[c]) + k
                );
                const auto* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
                float s = acc[c];
                #pragma unroll
                for (int32_t i = 0; i < 4; ++i) {
                    const float2 hf = __bfloat1622float2(h2[i]);
                    s = fmaf(wf[i].x, hf.x, s);
                    s = fmaf(wf[i].y, hf.y, s);
                }
                acc[c] = s;
            }
        }
    } else if (weight_format == AYAKA_WFMT_FP16 && hidden_dtype == AYAKA_DTYPE_FP16) {
        const __half* w = reinterpret_cast<const __half*>(head) + static_cast<int64_t>(row) * dim;
        for (int32_t k = lane * 8; k < dim; k += 32 * 8) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w + k);
            const auto* w2 = reinterpret_cast<const __half2*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) wf[i] = __half22float2(w2[i]);
            for (int32_t c = 0; c < cnt; ++c) {
                const uint4 hv = *reinterpret_cast<const uint4*>(
                    reinterpret_cast<const __half*>(h_rows[c]) + k
                );
                const auto* h2 = reinterpret_cast<const __half2*>(&hv);
                float s = acc[c];
                #pragma unroll
                for (int32_t i = 0; i < 4; ++i) {
                    const float2 hf = __half22float2(h2[i]);
                    s = fmaf(wf[i].x, hf.x, s);
                    s = fmaf(wf[i].y, hf.y, s);
                }
                acc[c] = s;
            }
        }
    } else if (weight_format == AYAKA_WFMT_FP32) {
        const float* w = reinterpret_cast<const float*>(head) + static_cast<int64_t>(row) * dim;
        for (int32_t k = lane * 4; k < dim; k += 32 * 4) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w + k);
            const float* wf = reinterpret_cast<const float*>(&wv);
            for (int32_t c = 0; c < cnt; ++c) {
                float s = acc[c];
                #pragma unroll
                for (int32_t i = 0; i < 4; ++i) {
                    s = fmaf(wf[i], ayaka::load_as_f32(h_rows[c], k + i, hidden_dtype), s);
                }
                acc[c] = s;
            }
        }
    } else if (weight_format == AYAKA_WFMT_BF16) {
        const __nv_bfloat16* w =
            reinterpret_cast<const __nv_bfloat16*>(head) + static_cast<int64_t>(row) * dim;
        for (int32_t k = lane * 8; k < dim; k += 32 * 8) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w + k);
            const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) wf[i] = __bfloat1622float2(w2[i]);
            for (int32_t c = 0; c < cnt; ++c) {
                float s = acc[c];
                #pragma unroll
                for (int32_t i = 0; i < 4; ++i) {
                    s = fmaf(wf[i].x, ayaka::load_as_f32(h_rows[c], k + 2 * i, hidden_dtype), s);
                    s = fmaf(wf[i].y, ayaka::load_as_f32(h_rows[c], k + 2 * i + 1, hidden_dtype), s);
                }
                acc[c] = s;
            }
        }
    } else if (weight_format == AYAKA_WFMT_FP16) {
        const __half* w = reinterpret_cast<const __half*>(head) + static_cast<int64_t>(row) * dim;
        for (int32_t k = lane * 8; k < dim; k += 32 * 8) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w + k);
            const auto* w2 = reinterpret_cast<const __half2*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) wf[i] = __half22float2(w2[i]);
            for (int32_t c = 0; c < cnt; ++c) {
                float s = acc[c];
                #pragma unroll
                for (int32_t i = 0; i < 4; ++i) {
                    s = fmaf(wf[i].x, ayaka::load_as_f32(h_rows[c], k + 2 * i, hidden_dtype), s);
                    s = fmaf(wf[i].y, ayaka::load_as_f32(h_rows[c], k + 2 * i + 1, hidden_dtype), s);
                }
                acc[c] = s;
            }
        }
    } else if (weight_format == AYAKA_WFMT_FP8_BLOCK128) {
        const uint8_t* w =
            reinterpret_cast<const uint8_t*>(head) + static_cast<int64_t>(row) * dim;
        const int32_t k_blks = (dim + 127) / 128;
        const int64_t sc_base = static_cast<int64_t>(row / 128) * k_blks;
        for (int32_t k = lane * 16; k < dim; k += 32 * 16) {
            const uint4 raw = *reinterpret_cast<const uint4*>(w + k);
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
            const float sc = ayaka::load_as_f32(head_scales, sc_base + (k >> 7), scale_dtype);
            float wf[16];
            #pragma unroll
            for (int32_t i = 0; i < 16; ++i) wf[i] = decode_e4m3(bytes[i]);
            for (int32_t c = 0; c < cnt; ++c) {
                float blk = 0.0f;
                #pragma unroll
                for (int32_t i = 0; i < 16; ++i) {
                    blk = fmaf(wf[i], ayaka::load_as_f32(h_rows[c], k + i, hidden_dtype), blk);
                }
                acc[c] = fmaf(blk, sc, acc[c]);
            }
        }
    } else if (weight_format == AYAKA_WFMT_FP8_CHANNEL) {
        const uint8_t* w =
            reinterpret_cast<const uint8_t*>(head) + static_cast<int64_t>(row) * dim;
        const float row_sc = ayaka::load_as_f32(head_scales, row, scale_dtype);
        for (int32_t k = lane * 16; k < dim; k += 32 * 16) {
            const uint4 raw = *reinterpret_cast<const uint4*>(w + k);
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
            float wf[16];
            #pragma unroll
            for (int32_t i = 0; i < 16; ++i) wf[i] = decode_e4m3(bytes[i]);
            for (int32_t c = 0; c < cnt; ++c) {
                float s = acc[c];
                #pragma unroll
                for (int32_t i = 0; i < 16; ++i) {
                    s = fmaf(wf[i], ayaka::load_as_f32(h_rows[c], k + i, hidden_dtype), s);
                }
                acc[c] = s;
            }
        }
        for (int32_t c = 0; c < cnt; ++c) acc[c] *= row_sc;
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
                float qf[8];
                #pragma unroll
                for (int32_t j = 0; j < 8; ++j) {
                    qf[j] = static_cast<float>((word >> (j * 4)) & 0xFu) - zp;
                }
                for (int32_t c = 0; c < cnt; ++c) {
                    float p = 0.0f;
                    #pragma unroll
                    for (int32_t j = 0; j < 8; ++j) {
                        p = fmaf(qf[j], ayaka::load_as_f32(h_rows[c], k0 + j, hidden_dtype), p);
                    }
                    acc[c] = fmaf(p, sc, acc[c]);
                }
            }
        }
    } else if (weight_format == AYAKA_WFMT_MXFP4_BLK32) {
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
            float wf[32];
            #pragma unroll
            for (int32_t i = 0; i < 16; ++i) {
                const uint8_t bv = bytes[i];
                wf[2 * i] = decode_e2m1(bv & 0xFu);
                wf[2 * i + 1] = decode_e2m1(bv >> 4);
            }
            for (int32_t c = 0; c < cnt; ++c) {
                float blk = 0.0f;
                #pragma unroll
                for (int32_t i = 0; i < 32; ++i) {
                    blk = fmaf(wf[i], ayaka::load_as_f32(h_rows[c], k0 + i, hidden_dtype), blk);
                }
                acc[c] = fmaf(blk, sc, acc[c]);
            }
        }
    } else if (weight_format == AYAKA_WFMT_NVFP4_BLK16) {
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
            float wf0[16], wf1[16];
            #pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const uint8_t b0 = bytes[i];
                wf0[2 * i] = decode_e2m1(b0 & 0xFu);
                wf0[2 * i + 1] = decode_e2m1(b0 >> 4);
                const uint8_t b1 = bytes[i + 8];
                wf1[2 * i] = decode_e2m1(b1 & 0xFu);
                wf1[2 * i + 1] = decode_e2m1(b1 >> 4);
            }
            for (int32_t c = 0; c < cnt; ++c) {
                float blk0 = 0.0f, blk1 = 0.0f;
                #pragma unroll
                for (int32_t i = 0; i < 16; ++i) {
                    blk0 = fmaf(wf0[i], ayaka::load_as_f32(h_rows[c], k0 + i, hidden_dtype), blk0);
                    blk1 = fmaf(wf1[i], ayaka::load_as_f32(h_rows[c], k0 + 16 + i, hidden_dtype), blk1);
                }
                acc[c] = fmaf(blk0, sc0, acc[c]);
                acc[c] = fmaf(blk1, sc1, acc[c]);
            }
        }
        for (int32_t c = 0; c < cnt; ++c) acc[c] *= global_scale;
    }

    for (int32_t c = 0; c < cnt; ++c) {
        out_sums[c] = warp_sum(acc[c]);
    }
}

// ---------------------------------------------------------------------------
// Step 0: Batched Projection + Residual + 2-Stage Block-RHT + q_i8 & proj_i16
// ---------------------------------------------------------------------------

__global__ void project_batched_kernel(
    const void* __restrict__ hidden,
    const float* __restrict__ basis,
    float* __restrict__ projected,
    int32_t dim,
    int32_t rank,
    int32_t hidden_dtype
) {
    // 8 warps/block -> each warp computes 1 rank entry for batch row b!
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t r = static_cast<int32_t>(blockIdx.x) * kWarps + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    if (r >= rank) return;

    const void* h_row = hidden_row_ptr(hidden, b, dim, hidden_dtype);
    const float* dir = basis + static_cast<int64_t>(r) * dim;
    float sum = 0.0f;
    for (int32_t k = lane; k < dim; k += 32) {
        sum = fmaf(dir[k], ayaka::load_as_f32(h_row, k, hidden_dtype), sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        projected[static_cast<int64_t>(b) * rank + r] = sum;
    }
}

__global__ void residual_rht_q8_batched_kernel(
    const void* __restrict__ hidden,
    const float* __restrict__ basis,
    const float* __restrict__ mean,
    const float* __restrict__ projected,
    float* __restrict__ query_buf,
    float* __restrict__ rht_tmp,
    int8_t* __restrict__ q_i8,
    int8_t* __restrict__ q_i16_lo,
    int8_t* __restrict__ proj_i16_hi,
    int8_t* __restrict__ proj_i16_lo,
    const float* __restrict__ temperature,
    const float* __restrict__ min_p,
    SharedBatched* __restrict__ states,
    GlobalBatchedState* __restrict__ gstate,
    uint64_t* __restrict__ part_seed_keys,
    int32_t dim,
    int32_t rank,
    int32_t top_k,
    int32_t hidden_dtype,
    int32_t use_rht,
    int32_t use_w4a16
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    if (b == 0 && tid == 0) {
        gstate->num_unique_v = 0;
        gstate->total_pairs = 0;
    }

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

    // 2. Optional 2-Stage Strided Block-RHT (H_256 x 2).
    if (use_rht != 0 && dim >= 256 && (dim & 255) == 0) {
        const int32_t n_blks = dim >> 8;
        if (n_blks == 1) {
            s_rht[tid] = q_b[tid] * rht_sign(kRhtSeed1, tid);
            __syncthreads();
            fwht_256(s_rht, tid);
            q_b[tid] = s_rht[tid];
        } else {
            for (int32_t blk = 0; blk < n_blks; ++blk) {
                const int32_t idx = (blk << 8) + tid;
                s_rht[tid] = q_b[idx] * rht_sign(kRhtSeed1, idx);
                __syncthreads();
                fwht_256(s_rht, tid);
                tmp_b[tid * n_blks + blk] = s_rht[tid];
            }
            __syncthreads();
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

    // 3. Find max(|q_rot|) for q_i8 quantization.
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
    const bool valid_scale =
        (qmax > 0.0f) && isfinite(qmax) && isfinite(s_q_sq) && isfinite(s_h_sq) && isfinite(s_mean_dot);
    const float q_max_code = (use_w4a16 != 0) ? 32639.0f : 127.0f;
    const float q8_scale = valid_scale ? (qmax / q_max_code) : 0.0f;
    const float inv_q8 = valid_scale ? (q_max_code / qmax) : 0.0f;

    int8_t* qi8_b = q_i8 + static_cast<int64_t>(b) * dim;
    int8_t* qlo_b = q_i16_lo + static_cast<int64_t>(b) * dim;
    float qh8_sq = 0.0f, dq8_sq = 0.0f;
    int32_t q8_sum_l = 0;
    int32_t qlo_sum_l = 0;
    if (use_w4a16 != 0) {
        for (int32_t k = tid; k < dim; k += kThreads) {
            const float qv = q_b[k];
            const int32_t qi = valid_scale ? max(-32639, min(32639, __float2int_rn(qv * inv_q8))) : 0;
            const int32_t hi = (qi + 128) >> 8;
            const int32_t lo = qi - (hi << 8);
            const float qh = static_cast<float>(qi) * q8_scale;
            const float dq = qv - qh;
            qh8_sq = fmaf(qh, qh, qh8_sq);
            dq8_sq = fmaf(dq, dq, dq8_sq);
            q8_sum_l += hi;
            qlo_sum_l += lo;
            qi8_b[k] = static_cast<int8_t>(hi);
            qlo_b[k] = static_cast<int8_t>(lo);
        }
    } else {
        for (int32_t k = tid; k < dim; k += kThreads) {
            const float qv = q_b[k];
            const int32_t qi = valid_scale ? max(-127, min(127, __float2int_rn(qv * inv_q8))) : 0;
            const float qh = static_cast<float>(qi) * q8_scale;
            const float dq = qv - qh;
            qh8_sq = fmaf(qh, qh, qh8_sq);
            dq8_sq = fmaf(dq, dq, dq8_sq);
            q8_sum_l += qi;
            qi8_b[k] = static_cast<int8_t>(qi);
        }
    }
    qh8_sq = block_sum_256(qh8_sq, s_scratch);
    __syncthreads();
    dq8_sq = block_sum_256(dq8_sq, s_scratch);
    __syncthreads();
    #pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        q8_sum_l += __shfl_down_sync(0xFFFFFFFFu, q8_sum_l, off);
        qlo_sum_l += __shfl_down_sync(0xFFFFFFFFu, qlo_sum_l, off);
    }
    __shared__ int32_t s_qsum_w[kWarps];
    __shared__ int32_t s_qlosum_w[kWarps];
    if ((tid & 31) == 0) {
        s_qsum_w[tid >> 5] = q8_sum_l;
        s_qlosum_w[tid >> 5] = qlo_sum_l;
    }
    __syncthreads();
    int32_t q8_sum_tot = 0;
    int32_t qlo_sum_tot = 0;
    if (tid == 0) {
        #pragma unroll
        for (int32_t w = 0; w < kWarps; ++w) {
            q8_sum_tot += s_qsum_w[w];
            qlo_sum_tot += s_qlosum_w[w];
        }
    }

    // 4. Quantize projected[b, 0..rank-1] into 2-limb signed int8 (hi, lo) for exact s8 MMA coords dot.
    if (tid == 0) {
        float pmax = 0.0f;
        for (int32_t r = 0; r < rank; ++r) {
            const float a = fabsf(s_proj[r]);
            if (a > pmax || !(a == a)) pmax = a;
        }
        const bool p_valid = (pmax > 0.0f) && isfinite(pmax);
        const float p16_scale = p_valid ? (pmax / 32639.0f) : 0.0f;
        const float inv_p16 = p_valid ? (32639.0f / pmax) : 0.0f;
        int8_t* phi_b = proj_i16_hi + static_cast<int64_t>(b) * rank;
        int8_t* plo_b = proj_i16_lo + static_cast<int64_t>(b) * rank;
        float pdq_sq = 0.0f;
        for (int32_t r = 0; r < rank; ++r) {
            const int32_t pi = p_valid ? max(-32639, min(32639, __float2int_rn(s_proj[r] * inv_p16))) : 0;
            const int32_t hi = (pi + 128) >> 8;
            const int32_t lo = pi - (hi << 8);
            phi_b[r] = static_cast<int8_t>(hi);
            plo_b[r] = static_cast<int8_t>(lo);
            const float dp = s_proj[r] - static_cast<float>(pi) * p16_scale;
            pdq_sq = fmaf(dp, dp, pdq_sq);
        }

        SharedBatched* st = &states[b];
        const float lost = static_cast<float>(dim) * FLT_MIN;
        const float q_norm = isfinite(s_q_sq) ? sqrtf(s_q_sq + lost) : INFINITY;
        const float h_norm = isfinite(s_h_sq) ? sqrtf(s_h_sq + lost) : INFINITY;
        const float rht_slack = (use_rht != 0) ? (1e-5f * q_norm) : 0.0f;

        st->mean_dot = s_mean_dot;
        st->q8_scale = q8_scale;
        st->q_hat8_norm = valid_scale ? fmaxf(sqrtf(qh8_sq + lost), q_norm) : q_norm;
        st->q_dq8_norm = valid_scale ? (sqrtf(dq8_sq + lost) + rht_slack) : q_norm;
        st->hidden_norm = h_norm;
        st->proj16_scale = p16_scale;
        st->proj_dq16_norm = p_valid ? sqrtf(pdq_sq + static_cast<float>(rank) * FLT_MIN) : 0.0f;
        st->best_exact = ordered(-INFINITY);
        st->dyn_thresh = ordered(-INFINITY);
        st->survivors = 0;
        st->surv_cnt = 0;
        st->beat_count = 0;
        st->q8_sum = q8_sum_tot;
        st->q_lo_sum = qlo_sum_tot;
        st->unique_vocab = 0;
        // Degenerate inputs (zero, NaN, Inf hidden state) cleanly trip overflow valve -> Regime 3 exact!
        st->overflow = valid_scale ? 0 : 1;
        st->winner = 0ULL;
        st->best_est_key = 0ULL;

        float delta = 0.0f;
        if (top_k == 0) {
            delta = -INFINITY;
            if (temperature != nullptr && min_p != nullptr) {
                const float tv = temperature[b];
                const float mv = min_p[b];
                if (tv > 0.0f && mv > 0.0f && mv <= 1.0f) {
                    delta = tv * logf(mv) - fmaxf(1e-2f * tv, 1e-2f);
                }
            }
        }
        st->minp_delta = delta;
        st->hist_base = 0.0f;
        st->hist_step = 0.0f;
    }
    if (tid < AYAKA_PRUNED_HEAD_MAX_TOPK) {
        states[b].topk_keys[tid] = 0ULL;
        states[b].lower_hist[tid] = 0;
    }
    if (tid < kSeedParts) {
        part_seed_keys[static_cast<int64_t>(b) * kSeedParts + tid] = 0ULL;
    }
}

// ---------------------------------------------------------------------------
// Step 1b: 1-Bit plane0 + Rank-64 Batched Pre-Seed for H >= 4096 (~0.55 ms on L4!)
// Scans only plane0 (4x smaller than plane0..3) with 1-limb s8 MMA over q_hi and picks the
// best est1 row per vocab partition (32 partitions/row), then evaluates exact logits on those
// 32 seeds so W4A16 starts with best_exact == true top-1 (eliminating wave-0 overflows!).
// ---------------------------------------------------------------------------

template <int32_t kNSub, bool kEvictWeights>
__global__ void __launch_bounds__(128, 2) plane0_seed_batched_kernel(
    const uint32_t* __restrict__ plane0,
    const int8_t* __restrict__ coords,
    const float4* __restrict__ meta1,
    const int8_t* __restrict__ q_hi,
    const int8_t* __restrict__ proj_i16_hi,
    const int8_t* __restrict__ proj_i16_lo,
    const uint32_t* __restrict__ token_bitmask,
    int32_t mask_words,
    const SharedBatched* __restrict__ states,
    uint64_t* __restrict__ part_seed_keys,
    int32_t batch,
    int32_t vocab,
    int32_t dim,
    int32_t rank
) {
#if AYAKA_HAS_SM80
    constexpr int32_t kTileWarps = 4;
    constexpr int32_t kTileThreads = 128;
    constexpr int32_t kBN = kNSub * 8;
    constexpr int32_t kVecIters = kNSub >> 1;

    __shared__ __align__(16) uint32_t s_q[2][kBN][32];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const int32_t sw = (g & 1) << 2;

    const int32_t b_base = static_cast<int32_t>(blockIdx.x) * kBN;
    const int32_t tile16 = static_cast<int32_t>(blockIdx.y) * kTileWarps + warp;
    const int32_t row_base = tile16 * 16;
    const int32_t k_tiles = dim >> 8;

    auto prefetch_q = [&](int32_t kt, int32_t half, int32_t buf) {
        const int32_t kt_byte = kt << 8;
        #pragma unroll
        for (int32_t i = 0; i < kVecIters; ++i) {
            const int32_t v = tid + i * kTileThreads;
            const int32_t b_local = v >> 3;
            const int32_t vec = v & 7;
            const int32_t vec_swiz = vec ^ ((b_local & 1) << 2);
            const int32_t b_idx = b_base + b_local;
            const bool ok = (b_idx < batch);
            const int32_t k_off = kt_byte + (((vec << 1) | half) << 4);
            const int64_t g_off = ok ? (static_cast<int64_t>(b_idx) * dim + k_off) : 0LL;
            ayaka::ptx::cp_async_cg_16(&s_q[buf][b_local][vec_swiz << 2], q_hi + g_off, ok);
        }
        ayaka::ptx::cp_async_commit();
    };

    prefetch_q(0, 0, 0);
    int32_t buf = 0;

    int32_t acc[kNSub][4];
    #pragma unroll
    for (int32_t ns = 0; ns < kNSub; ++ns) {
        acc[ns][0] = acc[ns][1] = acc[ns][2] = acc[ns][3] = 0;
    }

    const bool tile_valid = (row_base < vocab);
    const int64_t tile_off = static_cast<int64_t>(tile16) * (static_cast<int64_t>(k_tiles) * 32);
    const uint4* p0_u4 = reinterpret_cast<const uint4*>(plane0) + tile_off;
    const int32_t q_off0 = (t ^ sw) << 2;
    const int32_t q_off1 = ((t + 4) ^ sw) << 2;

    auto mma_half = [&](const uint4 (&a)[4], int32_t cur_buf) {
        #pragma unroll
        for (int32_t ns = 0; ns < kNSub; ++ns) {
            const uint4 b0 = *reinterpret_cast<const uint4*>(&s_q[cur_buf][ns * 8 + g][q_off0]);
            const uint4 b1 = *reinterpret_cast<const uint4*>(&s_q[cur_buf][ns * 8 + g][q_off1]);
            ayaka::ptx::mma_m16n8k32_s8(acc[ns][0], acc[ns][1], acc[ns][2], acc[ns][3], a[0].x, a[0].y, a[0].z, a[0].w, b0.x, b1.x);
            ayaka::ptx::mma_m16n8k32_s8(acc[ns][0], acc[ns][1], acc[ns][2], acc[ns][3], a[1].x, a[1].y, a[1].z, a[1].w, b0.y, b1.y);
            ayaka::ptx::mma_m16n8k32_s8(acc[ns][0], acc[ns][1], acc[ns][2], acc[ns][3], a[2].x, a[2].y, a[2].z, a[2].w, b0.z, b1.z);
            ayaka::ptx::mma_m16n8k32_s8(acc[ns][0], acc[ns][1], acc[ns][2], acc[ns][3], a[3].x, a[3].y, a[3].z, a[3].w, b0.w, b1.w);
        }
    };

    for (int32_t kt = 0; kt < k_tiles; ++kt) {
        prefetch_q(kt, 1, buf ^ 1);
        ayaka::ptx::cp_async_wait<1>();
        __syncthreads();

        uint4 w0;
        if (tile_valid) {
            if constexpr (kEvictWeights) {
                w0 = ayaka::ptx::ld_global_evict_first_u4(&p0_u4[kt * 32 + lane]);
            } else {
                w0 = __ldg(&p0_u4[kt * 32 + lane]);
            }
            uint4 a[4];
            #pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                const int32_t sh = s * 4;
                a[s].x = unpack4_w1_u1(w0.x, sh);
                a[s].y = unpack4_w1_u1(w0.y, sh);
                a[s].z = unpack4_w1_u1(w0.z, sh);
                a[s].w = unpack4_w1_u1(w0.w, sh);
            }
            mma_half(a, buf);
        }
        buf ^= 1;
        __syncthreads();

        if (kt + 1 < k_tiles) {
            prefetch_q(kt + 1, 0, buf ^ 1);
            ayaka::ptx::cp_async_wait<1>();
        } else {
            ayaka::ptx::cp_async_wait<0>();
        }
        __syncthreads();

        if (tile_valid) {
            uint4 a[4];
            #pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                const int32_t sh = 16 + s * 4;
                a[s].x = unpack4_w1_u1(w0.x, sh);
                a[s].y = unpack4_w1_u1(w0.y, sh);
                a[s].z = unpack4_w1_u1(w0.z, sh);
                a[s].w = unpack4_w1_u1(w0.w, sh);
            }
            mma_half(a, buf);
        }
        buf ^= 1;
        __syncthreads();
    }

    struct SeedBatchCache {
        float mean_dot;
        float qhi_scale;
        float proj16_scale;
        int32_t q_hi_sum;
        int32_t overflow;
    };
    const int32_t rank_u32 = rank >> 2;
    uint32_t* s_phi = &s_q[0][0][0];
    uint32_t* s_plo = s_phi + kBN * rank_u32;
    auto* s_bc = reinterpret_cast<SeedBatchCache*>(s_plo + kBN * rank_u32);

    const uint32_t* phi_u32 = reinterpret_cast<const uint32_t*>(proj_i16_hi);
    const uint32_t* plo_u32 = reinterpret_cast<const uint32_t*>(proj_i16_lo);
    for (int32_t idx = tid; idx < kBN * rank_u32; idx += kTileThreads) {
        const int32_t bl = idx / rank_u32;
        const int32_t k4 = idx - bl * rank_u32;
        const int32_t b_idx = b_base + bl;
        if (b_idx < batch) {
            s_phi[idx] = phi_u32[static_cast<int64_t>(b_idx) * rank_u32 + k4];
            s_plo[idx] = plo_u32[static_cast<int64_t>(b_idx) * rank_u32 + k4];
        } else {
            s_phi[idx] = 0u;
            s_plo[idx] = 0u;
        }
    }
    if (tid < kBN) {
        const int32_t b_idx = b_base + tid;
        if (b_idx < batch) {
            const SharedBatched& st = states[b_idx];
            s_bc[tid] = {st.mean_dot, st.q8_scale * 256.0f, st.proj16_scale, st.q8_sum, st.overflow};
        } else {
            s_bc[tid].overflow = 1;
        }
    }
    __syncthreads();

    if (!tile_valid) return;

    const int32_t r0 = row_base + g;
    const int32_t r1 = row_base + g + 8;
    const bool r0_ok = (r0 < vocab);
    const bool r1_ok = (r1 < vocab);
    const float4 m1_0 = r0_ok ? meta1[r0] : make_float4(0, 0, 0, 0);
    const float4 m1_1 = r1_ok ? meta1[r1] : make_float4(0, 0, 0, 0);

    const uint32_t* c_r0 = r0_ok ? reinterpret_cast<const uint32_t*>(coords + static_cast<int64_t>(r0) * rank) : nullptr;
    const uint32_t* c_r1 = r1_ok ? reinterpret_cast<const uint32_t*>(coords + static_cast<int64_t>(r1) * rank) : nullptr;
    uint32_t ca0[2], ca1[2], ca2[2], ca3[2];
    const int32_t rank_steps = rank >> 5;
    for (int32_t ks = 0; ks < rank_steps; ++ks) {
        const int32_t k4 = ks * 8;
        ca0[ks] = c_r0 ? c_r0[k4 + t] : 0u;
        ca2[ks] = c_r0 ? c_r0[k4 + 4 + t] : 0u;
        ca1[ks] = c_r1 ? c_r1[k4 + t] : 0u;
        ca3[ks] = c_r1 ? c_r1[k4 + 4 + t] : 0u;
    }

    const int32_t part_id = static_cast<int32_t>(
        (static_cast<int64_t>(blockIdx.y) * kSeedParts) / static_cast<int64_t>(gridDim.y)
    );

    auto make_key = [&](int32_t row, const float4& m1, int32_t b_idx, const SeedBatchCache& bc,
                        int32_t dot_p0, int32_t c_hi, int32_t c_lo) -> uint64_t {
        if (bc.overflow != 0) return 0ULL;
        const uint32_t* mask_b =
            token_bitmask ? (token_bitmask + static_cast<int64_t>(b_idx) * mask_words) : nullptr;
        if (!is_token_allowed(mask_b, row)) return 0ULL;
        const float c_dot = static_cast<float>((c_hi << 8) + c_lo) * bc.proj16_scale;
        const float dot_pm1 = static_cast<float>((dot_p0 << 1) - bc.q_hi_sum);
        const float est1 = fmaf(m1.y * bc.qhi_scale, dot_pm1, fmaf(m1.x, c_dot, bc.mean_dot));
        return est_key_f32(est1, row);
    };

    #pragma unroll
    for (int32_t ns = 0; ns < kNSub; ++ns) {
        if (b_base + ns * 8 >= batch) break;
        int32_t ch0 = 0, ch1 = 0, ch2 = 0, ch3 = 0;
        int32_t cl0 = 0, cl1 = 0, cl2 = 0, cl3 = 0;
        const uint32_t* phi_col = s_phi + (ns * 8 + g) * rank_u32;
        const uint32_t* plo_col = s_plo + (ns * 8 + g) * rank_u32;
        for (int32_t ks = 0; ks < rank_steps; ++ks) {
            const int32_t k4 = ks * 8;
            ayaka::ptx::mma_m16n8k32_s8(
                ch0, ch1, ch2, ch3, ca0[ks], ca1[ks], ca2[ks], ca3[ks],
                phi_col[k4 + t], phi_col[k4 + 4 + t]
            );
            ayaka::ptx::mma_m16n8k32_s8(
                cl0, cl1, cl2, cl3, ca0[ks], ca1[ks], ca2[ks], ca3[ks],
                plo_col[k4 + t], plo_col[k4 + 4 + t]
            );
        }
        const int32_t bl0 = ns * 8 + 2 * t;
        const int32_t bl1 = bl0 + 1;
        const int32_t bi0 = b_base + bl0;
        const int32_t bi1 = b_base + bl1;
        const SeedBatchCache bc0 = s_bc[bl0];
        const SeedBatchCache bc1 = s_bc[bl1];
        uint64_t k0 = 0ULL, k1 = 0ULL;
        if (r0_ok) {
            if (bi0 < batch) k0 = max(k0, make_key(r0, m1_0, bi0, bc0, acc[ns][0], ch0, cl0));
            if (bi1 < batch) k1 = max(k1, make_key(r0, m1_0, bi1, bc1, acc[ns][1], ch1, cl1));
        }
        if (r1_ok) {
            if (bi0 < batch) k0 = max(k0, make_key(r1, m1_1, bi0, bc0, acc[ns][2], ch2, cl2));
            if (bi1 < batch) k1 = max(k1, make_key(r1, m1_1, bi1, bc1, acc[ns][3], ch3, cl3));
        }
        // Reduce across the 8 row-groups g=0..7 within the warp (same t => same batch cols bi0/bi1)!
        #pragma unroll
        for (int32_t off = 16; off >= 4; off >>= 1) {
            const uint64_t o0 = __shfl_xor_sync(0xFFFFFFFFu, k0, off);
            const uint64_t o1 = __shfl_xor_sync(0xFFFFFFFFu, k1, off);
            if (o0 > k0) k0 = o0;
            if (o1 > k1) k1 = o1;
        }
        if (g == 0) {
            if (bi0 < batch && k0 != 0ULL) {
                atomicMax(
                    reinterpret_cast<unsigned long long*>(&part_seed_keys[static_cast<int64_t>(bi0) * kSeedParts + part_id]),
                    static_cast<unsigned long long>(k0)
                );
            }
            if (bi1 < batch && k1 != 0ULL) {
                atomicMax(
                    reinterpret_cast<unsigned long long*>(&part_seed_keys[static_cast<int64_t>(bi1) * kSeedParts + part_id]),
                    static_cast<unsigned long long>(k1)
                );
            }
        }
    }
#endif
}

__global__ void eval_part_seeds_batched_kernel(
    const void* __restrict__ head,
    const void* __restrict__ head_scales,
    const uint8_t* __restrict__ head_zeros,
    const void* __restrict__ hidden,
    uint64_t* __restrict__ part_seed_keys,
    SharedBatched* __restrict__ states,
    int32_t batch,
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
    const int32_t p = static_cast<int32_t>(blockIdx.x) * kWarps + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    if (b >= batch || p >= kSeedParts || states[b].overflow != 0) return;

    const int64_t slot = static_cast<int64_t>(b) * kSeedParts + p;
    const uint64_t ek = part_seed_keys[slot];
    if (ek == 0ULL) return;

    const int32_t row = key_to_row(ek);
    const void* h_ptr = hidden_row_ptr(hidden, b, dim, hidden_dtype);
    const void* h_rows[kBatchChunk] = {h_ptr, h_ptr, h_ptr, h_ptr, h_ptr, h_ptr, h_ptr, h_ptr};
    float raw[kBatchChunk];
    warp_exact_logit_chunk8_fmt(
        head, head_scales, head_zeros, h_rows, 1, row, dim,
        weight_format, hidden_dtype, scale_dtype, group_size, zp_offset, global_scale, raw
    );
    if (lane == 0) {
        const float logit = apply_softcap(raw[0], logit_softcap);
        const int32_t cmp_dtype = (logit_softcap > 0.0f) ? AYAKA_DTYPE_FP32 : hidden_dtype;
        if (logit == logit) {
            const uint64_t key = winner_key_dtype(logit, row, cmp_dtype);
            if (top_k <= 1) {
                const float best_v = (top_k == 0) ? key_to_logit(key) : logit;
                const int32_t ord = ordered(best_v);
                atomicMax(&states[b].best_exact, ord);
                atomicMax(&states[b].dyn_thresh, ord);
                atomicMax(reinterpret_cast<unsigned long long*>(&states[b].winner),
                          static_cast<unsigned long long>(key));
            } else {
                part_seed_keys[slot] = key;
            }
        } else if (top_k > 1) {
            part_seed_keys[slot] = 0ULL;
        }
    }
}

__global__ void merge_part_seeds_topk_kernel(
    const uint64_t* __restrict__ part_seed_keys,
    SharedBatched* __restrict__ states,
    int32_t top_k
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (states[b].overflow != 0) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    __shared__ uint64_t s_k[128];

    uint64_t v = 0ULL;
    if (tid < top_k) {
        v = states[b].topk_keys[tid];
    } else if (tid < top_k + kSeedParts) {
        v = part_seed_keys[static_cast<int64_t>(b) * kSeedParts + (tid - top_k)];
    }
    if (tid < 128) s_k[tid] = v;
    __syncthreads();
    bitonic_sort_u64_desc(s_k, 128);

    if (tid == 0) {
        int32_t keep = 0;
        int32_t prev_row = -1;
        float kth_logit = -INFINITY;
        for (int32_t i = 0; i < 128 && keep < top_k; ++i) {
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
        states[b].dyn_thresh = ord_k;
        if (keep >= top_k && isfinite(kth_logit)) {
            const float top0 = key_to_logit(states[b].topk_keys[0]);
            const float span = fmaxf(2.0f, (top0 - kth_logit) * 1.5f);
            states[b].hist_base = kth_logit;
            states[b].hist_step = span * (1.0f / 63.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// Step 1: Row-Grouped Tier-0 Exact Seed (reads each W[tier0_row] ONCE per 8 batch rows!)
// ---------------------------------------------------------------------------

__global__ void tier0_seed_batched_kernel(
    const void* __restrict__ head,
    const void* __restrict__ head_scales,
    const uint8_t* __restrict__ head_zeros,
    const void* __restrict__ hidden,
    const int32_t* __restrict__ tier0_rows,
    int32_t num_tier0,
    const uint32_t* __restrict__ token_bitmask,
    int32_t mask_words,
    uint64_t* __restrict__ tier0_keys,
    SharedBatched* __restrict__ states,
    int32_t batch,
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
    const int32_t warp_id = static_cast<int32_t>(blockIdx.x) * kWarps + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    if (warp_id >= num_tier0) return;

    const int32_t row = tier0_rows[warp_id];
    const int32_t b_base = static_cast<int32_t>(blockIdx.y) * kBatchChunk;
    const int32_t cnt = min(kBatchChunk, batch - b_base);
    if (cnt <= 0) return;

    const void* h_rows[kBatchChunk];
    bool allowed[kBatchChunk];
    bool any_active = false;
    #pragma unroll
    for (int32_t c = 0; c < kBatchChunk; ++c) {
        if (c < cnt) {
            const int32_t b = b_base + c;
            h_rows[c] = hidden_row_ptr(hidden, b, dim, hidden_dtype);
            const uint32_t* mb = token_bitmask ? (token_bitmask + static_cast<int64_t>(b) * mask_words) : nullptr;
            allowed[c] = (states[b].overflow == 0) && is_token_allowed(mb, row);
            if (allowed[c]) any_active = true;
        } else {
            h_rows[c] = h_rows[0];
            allowed[c] = false;
        }
    }

    if (!any_active) {
        if (lane == 0 && top_k > 1) {
            for (int32_t c = 0; c < cnt; ++c) {
                tier0_keys[static_cast<int64_t>(b_base + c) * kMaxTier0 + warp_id] = 0ULL;
            }
        }
        return;
    }

    float raws[kBatchChunk];
    warp_exact_logit_chunk8_fmt(
        head, head_scales, head_zeros, h_rows, cnt, row, dim,
        weight_format, hidden_dtype, scale_dtype, group_size, zp_offset, global_scale, raws
    );

    if (lane == 0) {
        const int32_t cmp_dtype = (logit_softcap > 0.0f) ? AYAKA_DTYPE_FP32 : hidden_dtype;
        for (int32_t c = 0; c < cnt; ++c) {
            const int32_t b = b_base + c;
            if (!allowed[c]) {
                if (top_k > 1) tier0_keys[static_cast<int64_t>(b) * kMaxTier0 + warp_id] = 0ULL;
                continue;
            }
            const float logit = apply_softcap(raws[c], logit_softcap);
            if (logit == logit) {
                const uint64_t key = winner_key_dtype(logit, row, cmp_dtype);
                if (top_k <= 1) {
                    const float best_v = (top_k == 0) ? key_to_logit(key) : logit;
                    const int32_t ord = ordered(best_v);
                    atomicMax(&states[b].best_exact, ord);
                    atomicMax(&states[b].dyn_thresh, ord);
                    atomicMax(reinterpret_cast<unsigned long long*>(&states[b].winner),
                              static_cast<unsigned long long>(key));
                } else {
                    tier0_keys[static_cast<int64_t>(b) * kMaxTier0 + warp_id] = key;
                }
            } else if (top_k > 1) {
                tier0_keys[static_cast<int64_t>(b) * kMaxTier0 + warp_id] = 0ULL;
            }
        }
    }
}

__global__ void tier0_sort_batched_kernel(
    const uint64_t* __restrict__ tier0_keys,
    int32_t num_tier0,
    SharedBatched* __restrict__ states,
    int32_t top_k
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (states[b].overflow != 0) return;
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
        states[b].dyn_thresh = ord_k;
        if (keep >= top_k && isfinite(kth_logit)) {
            const float top0 = key_to_logit(states[b].topk_keys[0]);
            const float span = fmaxf(2.0f, (top0 - kth_logit) * 1.5f);
            states[b].hist_base = kth_logit;
            states[b].hist_step = span * (1.0f / 63.0f);
        } else {
            states[b].hist_base = 0.0f;
            states[b].hist_step = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Step 2: Single-Pass Fused W4A8 Tensor Core Scan (0 byte est[B, V] HBM!)
// Grid: blockIdx.x = batch_tile (BN=kNSub*8), blockIdx.y = vocab_tile (BM=64) -> PR #370 L2 order!
// Specialized for kNSub in {2, 4, 8} + L2-cached plane0..3 at B > 64 + zero-conflict LDS.128!
// ---------------------------------------------------------------------------

template <int32_t kNSub, bool kEvictWeights>
__global__ void w4a8_scan_tiled_kernel(
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const uint32_t* __restrict__ plane2,
    const uint32_t* __restrict__ plane3,
    const int8_t* __restrict__ coords,
    const float4* __restrict__ meta1,
    const float4* __restrict__ meta234,
    const int8_t* __restrict__ q_i8,
    const int8_t* __restrict__ proj_i16_hi,
    const int8_t* __restrict__ proj_i16_lo,
    const uint32_t* __restrict__ token_bitmask,
    int32_t mask_words,
    SharedBatched* __restrict__ states,
    int32_t* __restrict__ surv_rows,
    float* __restrict__ surv_uppers,
    int32_t batch,
    int32_t vocab,
    int32_t dim,
    int32_t rank,
    int32_t top_k,
    int32_t hidden_dtype,
    float logit_softcap
) {
#if AYAKA_HAS_SM80
    constexpr int32_t kTileWarps = 4;        // 4 warps = 128 threads -> 64 vocab rows/CTA
    constexpr int32_t kTileThreads = 128;
    constexpr int32_t kBN = kNSub * 8;       // 16, 32, or 64 batch rows/CTA
    constexpr int32_t kQRowStride = 68;      // +16 B pad: 16B aligned & zero-conflict LDS.128!

    __shared__ __align__(16) uint32_t s_q[2][kBN][kQRowStride];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t g = lane >> 2;  // 0..7
    const int32_t t = lane & 3;   // 0..3

    // PR #370 L2 order: all batch tiles for the same vocab tile run together -> plane0..3 stays hot in L2!
    const int32_t b_base = static_cast<int32_t>(blockIdx.x) * kBN;
    const int32_t tile16 = static_cast<int32_t>(blockIdx.y) * kTileWarps + warp;
    const int32_t row_base = tile16 * 16;
    const int32_t k_tiles = dim >> 8;

    // 2-stage cp.async.cg.16 pipeline over k_tiles (kBN * 16 uint4s = kNSub loads/thread).
    auto prefetch_q = [&](int32_t kt, int32_t buf) {
        const int32_t k_byte_off = kt << 8;
        #pragma unroll
        for (int32_t i = 0; i < kNSub; ++i) {
            const int32_t v = tid + i * kTileThreads;
            const int32_t b_local = v >> 4;
            const int32_t vec = v & 15;
            const int32_t b_idx = b_base + b_local;
            const bool ok = (b_idx < batch);
            const int8_t* src = ok ? (q_i8 + static_cast<int64_t>(b_idx) * dim + k_byte_off + (vec << 4))
                                   : q_i8;
            ayaka::ptx::cp_async_cg_16(&s_q[buf][b_local][vec * 4], src, ok);
        }
        ayaka::ptx::cp_async_commit();
    };

    prefetch_q(0, 0);
    int32_t buf = 0;

    int32_t acc[kNSub][4];
    #pragma unroll
    for (int32_t ns = 0; ns < kNSub; ++ns) {
        acc[ns][0] = acc[ns][1] = acc[ns][2] = acc[ns][3] = 0;
    }

    const bool tile_valid = (row_base < vocab);
    const int64_t tile_off = static_cast<int64_t>(tile16) * (static_cast<int64_t>(k_tiles) * 32);
    const uint4* p0_u4 = reinterpret_cast<const uint4*>(plane0) + tile_off;
    const uint4* p1_u4 = reinterpret_cast<const uint4*>(plane1) + tile_off;
    const uint4* p2_u4 = reinterpret_cast<const uint4*>(plane2) + tile_off;
    const uint4* p3_u4 = reinterpret_cast<const uint4*>(plane3) + tile_off;

    for (int32_t kt = 0; kt < k_tiles; ++kt) {
        if (kt + 1 < k_tiles) {
            prefetch_q(kt + 1, buf ^ 1);
            ayaka::ptx::cp_async_wait<1>();
        } else {
            ayaka::ptx::cp_async_wait<0>();
        }
        __syncthreads();

        if (tile_valid) {
            uint4 w0, w1, w2, w3;
            if constexpr (kEvictWeights) {
                w0 = ayaka::ptx::ld_global_evict_first_u4(&p0_u4[kt * 32 + lane]);
                w1 = ayaka::ptx::ld_global_evict_first_u4(&p1_u4[kt * 32 + lane]);
                w2 = ayaka::ptx::ld_global_evict_first_u4(&p2_u4[kt * 32 + lane]);
                w3 = ayaka::ptx::ld_global_evict_first_u4(&p3_u4[kt * 32 + lane]);
            } else {
                w0 = __ldg(&p0_u4[kt * 32 + lane]);
                w1 = __ldg(&p1_u4[kt * 32 + lane]);
                w2 = __ldg(&p2_u4[kt * 32 + lane]);
                w3 = __ldg(&p3_u4[kt * 32 + lane]);
            }

            // Process 4 steps (128 K) at a time with zero-conflict LDS.128 on s_q!
            #pragma unroll
            for (int32_t half = 0; half < 2; ++half) {
                const int32_t sh0 = half * 16;
                uint32_t a0[4], a1[4], a2[4], a3[4];
                #pragma unroll
                for (int32_t s = 0; s < 4; ++s) {
                    const int32_t sh = sh0 + s * 4;
                    a0[s] = unpack4_w4_u4(w0.x, w1.x, w2.x, w3.x, sh);
                    a1[s] = unpack4_w4_u4(w0.y, w1.y, w2.y, w3.y, sh);
                    a2[s] = unpack4_w4_u4(w0.z, w1.z, w2.z, w3.z, sh);
                    a3[s] = unpack4_w4_u4(w0.w, w1.w, w2.w, w3.w, sh);
                }
                const int32_t q_off0 = t * 8 + half * 4;
                const int32_t q_off1 = (t + 4) * 8 + half * 4;

                // Quad-interleaved (4 ns columns at a time) eliminates all acc[ns] RAW stalls
                // and overlaps LDS.128 latency across 4 independent accumulators!
                if constexpr (kNSub >= 4) {
                    #pragma unroll
                    for (int32_t ns0 = 0; ns0 < kNSub; ns0 += 4) {
                        uint4 b0v[4], b1v[4];
                        #pragma unroll
                        for (int32_t j = 0; j < 4; ++j) {
                            b0v[j] = *reinterpret_cast<const uint4*>(&s_q[buf][(ns0 + j) * 8 + g][q_off0]);
                            b1v[j] = *reinterpret_cast<const uint4*>(&s_q[buf][(ns0 + j) * 8 + g][q_off1]);
                        }
                        #pragma unroll
                        for (int32_t j = 0; j < 4; ++j) {
                            ayaka::ptx::mma_m16n8k32_s8(acc[ns0 + j][0], acc[ns0 + j][1], acc[ns0 + j][2], acc[ns0 + j][3], a0[0], a1[0], a2[0], a3[0], b0v[j].x, b1v[j].x);
                        }
                        #pragma unroll
                        for (int32_t j = 0; j < 4; ++j) {
                            ayaka::ptx::mma_m16n8k32_s8(acc[ns0 + j][0], acc[ns0 + j][1], acc[ns0 + j][2], acc[ns0 + j][3], a0[1], a1[1], a2[1], a3[1], b0v[j].y, b1v[j].y);
                        }
                        #pragma unroll
                        for (int32_t j = 0; j < 4; ++j) {
                            ayaka::ptx::mma_m16n8k32_s8(acc[ns0 + j][0], acc[ns0 + j][1], acc[ns0 + j][2], acc[ns0 + j][3], a0[2], a1[2], a2[2], a3[2], b0v[j].z, b1v[j].z);
                        }
                        #pragma unroll
                        for (int32_t j = 0; j < 4; ++j) {
                            ayaka::ptx::mma_m16n8k32_s8(acc[ns0 + j][0], acc[ns0 + j][1], acc[ns0 + j][2], acc[ns0 + j][3], a0[3], a1[3], a2[3], a3[3], b0v[j].w, b1v[j].w);
                        }
                    }
                } else {
                    uint4 b0v[kNSub], b1v[kNSub];
                    #pragma unroll
                    for (int32_t ns = 0; ns < kNSub; ++ns) {
                        b0v[ns] = *reinterpret_cast<const uint4*>(&s_q[buf][ns * 8 + g][q_off0]);
                        b1v[ns] = *reinterpret_cast<const uint4*>(&s_q[buf][ns * 8 + g][q_off1]);
                    }
                    #pragma unroll
                    for (int32_t ns = 0; ns < kNSub; ++ns) {
                        ayaka::ptx::mma_m16n8k32_s8(acc[ns][0], acc[ns][1], acc[ns][2], acc[ns][3], a0[0], a1[0], a2[0], a3[0], b0v[ns].x, b1v[ns].x);
                    }
                    #pragma unroll
                    for (int32_t ns = 0; ns < kNSub; ++ns) {
                        ayaka::ptx::mma_m16n8k32_s8(acc[ns][0], acc[ns][1], acc[ns][2], acc[ns][3], a0[1], a1[1], a2[1], a3[1], b0v[ns].y, b1v[ns].y);
                    }
                    #pragma unroll
                    for (int32_t ns = 0; ns < kNSub; ++ns) {
                        ayaka::ptx::mma_m16n8k32_s8(acc[ns][0], acc[ns][1], acc[ns][2], acc[ns][3], a0[2], a1[2], a2[2], a3[2], b0v[ns].z, b1v[ns].z);
                    }
                    #pragma unroll
                    for (int32_t ns = 0; ns < kNSub; ++ns) {
                        ayaka::ptx::mma_m16n8k32_s8(acc[ns][0], acc[ns][1], acc[ns][2], acc[ns][3], a0[3], a1[3], a2[3], a3[3], b0v[ns].w, b1v[ns].w);
                    }
                }
            }
        }
        buf ^= 1;
        __syncthreads();
    }

    // Reuse s_q SMEM for 2-limb proj_i16 + cached per-batch state scalars -> 0 extra SMEM!
    struct BatchCache {
        float mean_dot;
        float q8_scale;
        float q_hat8_norm;
        float q_dq8_norm;
        float hidden_norm;
        float proj16_scale;
        float proj_dq16_norm;
        float edge;
        float hist_base;
        float hist_step;
        float inv_hist_step;
        int32_t q8_sum;
        int32_t dyn_thresh;
        int32_t overflow;
    };
    const int32_t rank_u32 = rank >> 2;
    uint32_t* s_phi = &s_q[0][0][0];
    uint32_t* s_plo = s_phi + kBN * rank_u32;
    auto* s_bc = reinterpret_cast<BatchCache*>(s_plo + kBN * rank_u32);

    const uint32_t* phi_u32 = reinterpret_cast<const uint32_t*>(proj_i16_hi);
    const uint32_t* plo_u32 = reinterpret_cast<const uint32_t*>(proj_i16_lo);
    for (int32_t idx = tid; idx < kBN * rank_u32; idx += kTileThreads) {
        const int32_t bl = idx / rank_u32;
        const int32_t k4 = idx - bl * rank_u32;
        const int32_t b_idx = b_base + bl;
        if (b_idx < batch) {
            s_phi[idx] = phi_u32[static_cast<int64_t>(b_idx) * rank_u32 + k4];
            s_plo[idx] = plo_u32[static_cast<int64_t>(b_idx) * rank_u32 + k4];
        } else {
            s_phi[idx] = 0u;
            s_plo[idx] = 0u;
        }
    }
    if (tid < kBN) {
        const int32_t b_idx = b_base + tid;
        if (b_idx < batch) {
            const SharedBatched& st = states[b_idx];
            const int32_t dt = __ldcg(&states[b_idx].dyn_thresh);
            const float hs = st.hist_step;
            s_bc[tid] = {
                st.mean_dot, st.q8_scale, st.q_hat8_norm, st.q_dq8_norm, st.hidden_norm,
                st.proj16_scale, st.proj_dq16_norm,
                effective_edge(dt, st.minp_delta, logit_softcap, hidden_dtype),
                st.hist_base, hs, (hs > 0.0f ? (1.0f / hs) : 0.0f),
                st.q8_sum, dt, __ldcg(&states[b_idx].overflow)
            };
        } else {
            s_bc[tid].overflow = 1;
        }
    }
    __syncthreads();

    if (!tile_valid) return;

    const int32_t r0 = row_base + g;
    const int32_t r1 = row_base + g + 8;
    const bool r0_ok = (r0 < vocab);
    const bool r1_ok = (r1 < vocab);

    const float4 m1_0 = r0_ok ? meta1[r0] : make_float4(0, 0, 0, 0);
    const float4 m1_1 = r1_ok ? meta1[r1] : make_float4(0, 0, 0, 0);
    const float4 mb_0 = r0_ok ? meta234[static_cast<int64_t>(r0) * 2 + 1] : make_float4(0, 0, 0, 0);
    const float4 mb_1 = r1_ok ? meta234[static_cast<int64_t>(r1) * 2 + 1] : make_float4(0, 0, 0, 0);

    const uint32_t* c_r0 = r0_ok ? reinterpret_cast<const uint32_t*>(coords + static_cast<int64_t>(r0) * rank) : nullptr;
    const uint32_t* c_r1 = r1_ok ? reinterpret_cast<const uint32_t*>(coords + static_cast<int64_t>(r1) * rank) : nullptr;
    uint32_t ca0[2], ca1[2], ca2[2], ca3[2];
    const int32_t rank_steps = rank >> 5;
    for (int32_t ks = 0; ks < rank_steps; ++ks) {
        const int32_t k4 = ks * 8;
        ca0[ks] = c_r0 ? c_r0[k4 + t] : 0u;
        ca2[ks] = c_r0 ? c_r0[k4 + 4 + t] : 0u;
        ca1[ks] = c_r1 ? c_r1[k4 + t] : 0u;
        ca3[ks] = c_r1 ? c_r1[k4 + 4 + t] : 0u;
    }

    auto emit_pair = [&](int32_t row, const float4& m1, const float4& mb,
                         int32_t b_idx, const BatchCache& bc,
                         int32_t dot_w4, int32_t c_hi, int32_t c_lo) {
        if (bc.overflow != 0) return;
        const float c_dot = static_cast<float>((c_hi << 8) + c_lo) * bc.proj16_scale;
        const int32_t dot_pm15 = (dot_w4 << 1) - 15 * bc.q8_sum;
        const float est4 = fmaf(
            0.5f * mb.y * bc.q8_scale,
            static_cast<float>(dot_pm15),
            fmaf(m1.x, c_dot, bc.mean_dot)
        );
        const float rad = fmaf(
            mb.z, bc.q_hat8_norm,
            fmaf(mb.w, bc.q_dq8_norm, fmaf(m1.w, bc.hidden_norm, (1016.0f * m1.x) * bc.proj_dq16_norm))
        );
        const float upper = est4 + rad;
        // Fast-reject 99.95% of all (b, v) pairs BEFORE bitmask/softcap/atomics!
        if (upper < bc.edge) return;

        const uint32_t* mask_b =
            token_bitmask ? (token_bitmask + static_cast<int64_t>(b_idx) * mask_words) : nullptr;
        if (!is_token_allowed(mask_b, row)) return;

        if (top_k <= 1) {
            const float lower = est4 - rad;
            const float lower_cap = apply_softcap(lower, logit_softcap);
            const int32_t ord_lo = ordered(lower_cap);
            if (ord_lo > bc.dyn_thresh) {
                atomicMax(&states[b_idx].dyn_thresh, ord_lo);
            }
            atomicMax(reinterpret_cast<unsigned long long*>(&states[b_idx].best_est_key),
                      static_cast<unsigned long long>(est_key_f32(est4, row)));
        } else if (bc.hist_step > 0.0f) {
            // Certified 64-bin lower-bound histogram raises dyn_thresh in-flight for top_k > 1!
            const float lower_cap = apply_softcap(est4 - rad, logit_softcap);
            const float diff = lower_cap - bc.hist_base;
            if (diff > 0.0f) {
                int32_t bin = static_cast<int32_t>(diff * bc.inv_hist_step);
                if (bin > 63) bin = 63;
                if (bin > 0 && lower_cap < bc.hist_base + static_cast<float>(bin) * bc.hist_step) {
                    --bin;
                }
                if (bin > 0) {
                    const int32_t prev = atomicAdd(&states[b_idx].lower_hist[bin], 1);
                    if (prev < top_k) {
                        int32_t acc_cnt = 0;
                        for (int32_t j = 63; j >= bin; --j) {
                            acc_cnt += states[b_idx].lower_hist[j];
                            if (acc_cnt >= top_k) {
                                const int32_t ord_f = ordered(bc.hist_base + static_cast<float>(j) * bc.hist_step);
                                if (ord_f > bc.dyn_thresh) {
                                    atomicMax(&states[b_idx].dyn_thresh, ord_f);
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }

        const int32_t pos = atomicAdd(&states[b_idx].surv_cnt, 1);
        if (pos < kRawSurvCap) {
            const int64_t slot = static_cast<int64_t>(b_idx) * kRawSurvCap + pos;
            surv_rows[slot] = row;
            surv_uppers[slot] = upper;
        } else {
            states[b_idx].overflow = 1;
        }
    };

    #pragma unroll
    for (int32_t ns = 0; ns < kNSub; ++ns) {
        if (b_base + ns * 8 >= batch) break;
        int32_t ch0 = 0, ch1 = 0, ch2 = 0, ch3 = 0;
        int32_t cl0 = 0, cl1 = 0, cl2 = 0, cl3 = 0;
        const uint32_t* phi_col = s_phi + (ns * 8 + g) * rank_u32;
        const uint32_t* plo_col = s_plo + (ns * 8 + g) * rank_u32;
        for (int32_t ks = 0; ks < rank_steps; ++ks) {
            const int32_t k4 = ks * 8;
            ayaka::ptx::mma_m16n8k32_s8(
                ch0, ch1, ch2, ch3, ca0[ks], ca1[ks], ca2[ks], ca3[ks],
                phi_col[k4 + t], phi_col[k4 + 4 + t]
            );
            ayaka::ptx::mma_m16n8k32_s8(
                cl0, cl1, cl2, cl3, ca0[ks], ca1[ks], ca2[ks], ca3[ks],
                plo_col[k4 + t], plo_col[k4 + 4 + t]
            );
        }
        const int32_t bl0 = ns * 8 + 2 * t;
        const int32_t bl1 = bl0 + 1;
        const int32_t bi0 = b_base + bl0;
        const int32_t bi1 = b_base + bl1;
        // Hoist BatchCache once per pair (reused across both r0 and r1 -> 2x fewer SMEM loads!).
        const BatchCache bc0 = s_bc[bl0];
        const BatchCache bc1 = s_bc[bl1];
        if (r0_ok) {
            if (bi0 < batch) emit_pair(r0, m1_0, mb_0, bi0, bc0, acc[ns][0], ch0, cl0);
            if (bi1 < batch) emit_pair(r0, m1_0, mb_0, bi1, bc1, acc[ns][1], ch1, cl1);
        }
        if (r1_ok) {
            if (bi0 < batch) emit_pair(r1, m1_1, mb_1, bi0, bc0, acc[ns][2], ch2, cl2);
            if (bi1 < batch) emit_pair(r1, m1_1, mb_1, bi1, bc1, acc[ns][3], ch3, cl3);
        }
    }
#endif
}

// High-Batch BN=128 specialization (B > 64): amortizes every 4-bit weight unpack across 16 MMAs
// (128 batch rows!) with 32 KB double-buffered K_sub=128 XOR-swizzled SMEM (zero bank conflicts!).
__global__ void __launch_bounds__(128, 2) w4a8_scan_bn128_kernel(
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const uint32_t* __restrict__ plane2,
    const uint32_t* __restrict__ plane3,
    const int8_t* __restrict__ coords,
    const float4* __restrict__ meta1,
    const float4* __restrict__ meta234,
    const int8_t* __restrict__ q_i8,
    const int8_t* __restrict__ proj_i16_hi,
    const int8_t* __restrict__ proj_i16_lo,
    const uint32_t* __restrict__ token_bitmask,
    int32_t mask_words,
    SharedBatched* __restrict__ states,
    int32_t* __restrict__ surv_rows,
    float* __restrict__ surv_uppers,
    int32_t batch,
    int32_t vocab,
    int32_t dim,
    int32_t rank,
    int32_t top_k,
    int32_t hidden_dtype,
    float logit_softcap
) {
#if AYAKA_HAS_SM80
    constexpr int32_t kTileWarps = 4;
    constexpr int32_t kTileThreads = 128;
    constexpr int32_t kBN = 128;
    constexpr int32_t kNSub = 16;

    // 2 * 128 * 32 * 4 = 32,768 bytes (32.0 KB) -> fits default 48 KB SMEM, 2 CTAs/SM on L4!
    __shared__ __align__(16) uint32_t s_q[2][kBN][32];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const int32_t sw = (g & 1) << 2;  // XOR bit 2 for odd rows -> zero-conflict LDS.128!

    const int32_t b_base = static_cast<int32_t>(blockIdx.x) * kBN;
    const int32_t tile16 = static_cast<int32_t>(blockIdx.y) * kTileWarps + warp;
    const int32_t row_base = tile16 * 16;
    const int32_t k_tiles = dim >> 8;

    auto prefetch_q = [&](int32_t kt, int32_t half, int32_t buf) {
        const int32_t kt_byte = kt << 8;
        #pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const int32_t v = tid + i * kTileThreads;  // 0..1023
            const int32_t b_local = v >> 3;            // 0..127
            const int32_t vec = v & 7;                 // 0..7
            const int32_t vec_swiz = vec ^ ((b_local & 1) << 2);
            const int32_t b_idx = b_base + b_local;
            const bool ok = (b_idx < batch);
            const int32_t k_off = kt_byte + (((vec << 1) | half) << 4);
            const int8_t* src = ok ? (q_i8 + static_cast<int64_t>(b_idx) * dim + k_off) : q_i8;
            ayaka::ptx::cp_async_cg_16(&s_q[buf][b_local][vec_swiz << 2], src, ok);
        }
        ayaka::ptx::cp_async_commit();
    };

    prefetch_q(0, 0, 0);
    int32_t buf = 0;

    int32_t acc[kNSub][4];
    #pragma unroll
    for (int32_t ns = 0; ns < kNSub; ++ns) {
        acc[ns][0] = acc[ns][1] = acc[ns][2] = acc[ns][3] = 0;
    }

    const bool tile_valid = (row_base < vocab);
    const int64_t tile_off = static_cast<int64_t>(tile16) * (static_cast<int64_t>(k_tiles) * 32);
    const uint4* p0_u4 = reinterpret_cast<const uint4*>(plane0) + tile_off;
    const uint4* p1_u4 = reinterpret_cast<const uint4*>(plane1) + tile_off;
    const uint4* p2_u4 = reinterpret_cast<const uint4*>(plane2) + tile_off;
    const uint4* p3_u4 = reinterpret_cast<const uint4*>(plane3) + tile_off;

    const int32_t q_off0 = (t ^ sw) << 2;
    const int32_t q_off1 = ((t + 4) ^ sw) << 2;

    for (int32_t kt = 0; kt < k_tiles; ++kt) {
        // Half 0 (prefetch half 1 concurrently)
        prefetch_q(kt, 1, buf ^ 1);
        ayaka::ptx::cp_async_wait<1>();
        __syncthreads();

        uint4 w0, w1, w2, w3;
        if (tile_valid) {
            w0 = __ldg(&p0_u4[kt * 32 + lane]);
            w1 = __ldg(&p1_u4[kt * 32 + lane]);
            w2 = __ldg(&p2_u4[kt * 32 + lane]);
            w3 = __ldg(&p3_u4[kt * 32 + lane]);

            uint4 a[4];
            #pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                const int32_t sh = s * 4;
                a[s].x = unpack4_w4_u4(w0.x, w1.x, w2.x, w3.x, sh);
                a[s].y = unpack4_w4_u4(w0.y, w1.y, w2.y, w3.y, sh);
                a[s].z = unpack4_w4_u4(w0.z, w1.z, w2.z, w3.z, sh);
                a[s].w = unpack4_w4_u4(w0.w, w1.w, w2.w, w3.w, sh);
            }
            #pragma unroll
            for (int32_t ns0 = 0; ns0 < kNSub; ns0 += 4) {
                uint4 b0v[4], b1v[4];
                #pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    b0v[j] = *reinterpret_cast<const uint4*>(&s_q[buf][(ns0 + j) * 8 + g][q_off0]);
                    b1v[j] = *reinterpret_cast<const uint4*>(&s_q[buf][(ns0 + j) * 8 + g][q_off1]);
                }
                #pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    ayaka::ptx::mma_m16n8k32_s8(acc[ns0 + j][0], acc[ns0 + j][1], acc[ns0 + j][2], acc[ns0 + j][3], a[0].x, a[0].y, a[0].z, a[0].w, b0v[j].x, b1v[j].x);
                }
                #pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    ayaka::ptx::mma_m16n8k32_s8(acc[ns0 + j][0], acc[ns0 + j][1], acc[ns0 + j][2], acc[ns0 + j][3], a[1].x, a[1].y, a[1].z, a[1].w, b0v[j].y, b1v[j].y);
                }
                #pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    ayaka::ptx::mma_m16n8k32_s8(acc[ns0 + j][0], acc[ns0 + j][1], acc[ns0 + j][2], acc[ns0 + j][3], a[2].x, a[2].y, a[2].z, a[2].w, b0v[j].z, b1v[j].z);
                }
                #pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    ayaka::ptx::mma_m16n8k32_s8(acc[ns0 + j][0], acc[ns0 + j][1], acc[ns0 + j][2], acc[ns0 + j][3], a[3].x, a[3].y, a[3].z, a[3].w, b0v[j].w, b1v[j].w);
                }
            }
        }
        buf ^= 1;
        __syncthreads();

        // Half 1 (prefetch next kt half 0 concurrently; reuses w0..w3 already in registers!)
        if (kt + 1 < k_tiles) {
            prefetch_q(kt + 1, 0, buf ^ 1);
            ayaka::ptx::cp_async_wait<1>();
        } else {
            ayaka::ptx::cp_async_wait<0>();
        }
        __syncthreads();

        if (tile_valid) {
            uint4 a[4];
            #pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                const int32_t sh = 16 + s * 4;
                a[s].x = unpack4_w4_u4(w0.x, w1.x, w2.x, w3.x, sh);
                a[s].y = unpack4_w4_u4(w0.y, w1.y, w2.y, w3.y, sh);
                a[s].z = unpack4_w4_u4(w0.z, w1.z, w2.z, w3.z, sh);
                a[s].w = unpack4_w4_u4(w0.w, w1.w, w2.w, w3.w, sh);
            }
            #pragma unroll
            for (int32_t ns0 = 0; ns0 < kNSub; ns0 += 4) {
                uint4 b0v[4], b1v[4];
                #pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    b0v[j] = *reinterpret_cast<const uint4*>(&s_q[buf][(ns0 + j) * 8 + g][q_off0]);
                    b1v[j] = *reinterpret_cast<const uint4*>(&s_q[buf][(ns0 + j) * 8 + g][q_off1]);
                }
                #pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    ayaka::ptx::mma_m16n8k32_s8(acc[ns0 + j][0], acc[ns0 + j][1], acc[ns0 + j][2], acc[ns0 + j][3], a[0].x, a[0].y, a[0].z, a[0].w, b0v[j].x, b1v[j].x);
                }
                #pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    ayaka::ptx::mma_m16n8k32_s8(acc[ns0 + j][0], acc[ns0 + j][1], acc[ns0 + j][2], acc[ns0 + j][3], a[1].x, a[1].y, a[1].z, a[1].w, b0v[j].y, b1v[j].y);
                }
                #pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    ayaka::ptx::mma_m16n8k32_s8(acc[ns0 + j][0], acc[ns0 + j][1], acc[ns0 + j][2], acc[ns0 + j][3], a[2].x, a[2].y, a[2].z, a[2].w, b0v[j].z, b1v[j].z);
                }
                #pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    ayaka::ptx::mma_m16n8k32_s8(acc[ns0 + j][0], acc[ns0 + j][1], acc[ns0 + j][2], acc[ns0 + j][3], a[3].x, a[3].y, a[3].z, a[3].w, b0v[j].w, b1v[j].w);
                }
            }
        }
        buf ^= 1;
        __syncthreads();
    }

    // Reuse 32 KB s_q SMEM for 2-limb proj_i16 (16 KB) + BatchCache (7.2 KB) = 23.2 KB <= 32 KB!
    struct BatchCache {
        float mean_dot;
        float q8_scale;
        float q_hat8_norm;
        float q_dq8_norm;
        float hidden_norm;
        float proj16_scale;
        float proj_dq16_norm;
        float edge;
        float hist_base;
        float hist_step;
        float inv_hist_step;
        int32_t q8_sum;
        int32_t dyn_thresh;
        int32_t overflow;
    };
    const int32_t rank_u32 = rank >> 2;
    uint32_t* s_phi = &s_q[0][0][0];
    uint32_t* s_plo = s_phi + kBN * rank_u32;
    auto* s_bc = reinterpret_cast<BatchCache*>(s_plo + kBN * rank_u32);

    const uint32_t* phi_u32 = reinterpret_cast<const uint32_t*>(proj_i16_hi);
    const uint32_t* plo_u32 = reinterpret_cast<const uint32_t*>(proj_i16_lo);
    for (int32_t idx = tid; idx < kBN * rank_u32; idx += kTileThreads) {
        const int32_t bl = idx / rank_u32;
        const int32_t k4 = idx - bl * rank_u32;
        const int32_t b_idx = b_base + bl;
        if (b_idx < batch) {
            s_phi[idx] = phi_u32[static_cast<int64_t>(b_idx) * rank_u32 + k4];
            s_plo[idx] = plo_u32[static_cast<int64_t>(b_idx) * rank_u32 + k4];
        } else {
            s_phi[idx] = 0u;
            s_plo[idx] = 0u;
        }
    }
    {
        const int32_t b_idx = b_base + tid;
        if (b_idx < batch) {
            const SharedBatched& st = states[b_idx];
            const int32_t dt = __ldcg(&states[b_idx].dyn_thresh);
            const float hs = st.hist_step;
            s_bc[tid] = {
                st.mean_dot, st.q8_scale, st.q_hat8_norm, st.q_dq8_norm, st.hidden_norm,
                st.proj16_scale, st.proj_dq16_norm,
                effective_edge(dt, st.minp_delta, logit_softcap, hidden_dtype),
                st.hist_base, hs, (hs > 0.0f ? (1.0f / hs) : 0.0f),
                st.q8_sum, dt, __ldcg(&states[b_idx].overflow)
            };
        } else {
            s_bc[tid].overflow = 1;
        }
    }
    __syncthreads();

    if (!tile_valid) return;

    const int32_t r0 = row_base + g;
    const int32_t r1 = row_base + g + 8;
    const bool r0_ok = (r0 < vocab);
    const bool r1_ok = (r1 < vocab);

    const float4 m1_0 = r0_ok ? meta1[r0] : make_float4(0, 0, 0, 0);
    const float4 m1_1 = r1_ok ? meta1[r1] : make_float4(0, 0, 0, 0);
    const float4 mb_0 = r0_ok ? meta234[static_cast<int64_t>(r0) * 2 + 1] : make_float4(0, 0, 0, 0);
    const float4 mb_1 = r1_ok ? meta234[static_cast<int64_t>(r1) * 2 + 1] : make_float4(0, 0, 0, 0);

    const uint32_t* c_r0 = r0_ok ? reinterpret_cast<const uint32_t*>(coords + static_cast<int64_t>(r0) * rank) : nullptr;
    const uint32_t* c_r1 = r1_ok ? reinterpret_cast<const uint32_t*>(coords + static_cast<int64_t>(r1) * rank) : nullptr;
    uint32_t ca0[2], ca1[2], ca2[2], ca3[2];
    const int32_t rank_steps = rank >> 5;
    for (int32_t ks = 0; ks < rank_steps; ++ks) {
        const int32_t k4 = ks * 8;
        ca0[ks] = c_r0 ? c_r0[k4 + t] : 0u;
        ca2[ks] = c_r0 ? c_r0[k4 + 4 + t] : 0u;
        ca1[ks] = c_r1 ? c_r1[k4 + t] : 0u;
        ca3[ks] = c_r1 ? c_r1[k4 + 4 + t] : 0u;
    }

    auto emit_pair = [&](int32_t row, const float4& m1, const float4& mb,
                         int32_t b_idx, const BatchCache& bc,
                         int32_t dot_w4, int32_t c_hi, int32_t c_lo) {
        if (bc.overflow != 0) return;
        const float c_dot = static_cast<float>((c_hi << 8) + c_lo) * bc.proj16_scale;
        const int32_t dot_pm15 = (dot_w4 << 1) - 15 * bc.q8_sum;
        const float est4 = fmaf(
            0.5f * mb.y * bc.q8_scale,
            static_cast<float>(dot_pm15),
            fmaf(m1.x, c_dot, bc.mean_dot)
        );
        const float rad = fmaf(
            mb.z, bc.q_hat8_norm,
            fmaf(mb.w, bc.q_dq8_norm, fmaf(m1.w, bc.hidden_norm, (1016.0f * m1.x) * bc.proj_dq16_norm))
        );
        const float upper = est4 + rad;
        if (upper < bc.edge) return;

        const uint32_t* mask_b =
            token_bitmask ? (token_bitmask + static_cast<int64_t>(b_idx) * mask_words) : nullptr;
        if (!is_token_allowed(mask_b, row)) return;

        if (top_k <= 1) {
            const float lower = est4 - rad;
            const float lower_cap = apply_softcap(lower, logit_softcap);
            const int32_t ord_lo = ordered(lower_cap);
            if (ord_lo > bc.dyn_thresh) {
                atomicMax(&states[b_idx].dyn_thresh, ord_lo);
            }
            atomicMax(reinterpret_cast<unsigned long long*>(&states[b_idx].best_est_key),
                      static_cast<unsigned long long>(est_key_f32(est4, row)));
        } else if (bc.hist_step > 0.0f) {
            const float lower_cap = apply_softcap(est4 - rad, logit_softcap);
            const float diff = lower_cap - bc.hist_base;
            if (diff > 0.0f) {
                int32_t bin = static_cast<int32_t>(diff * bc.inv_hist_step);
                if (bin > 63) bin = 63;
                if (bin > 0 && lower_cap < bc.hist_base + static_cast<float>(bin) * bc.hist_step) {
                    --bin;
                }
                if (bin > 0) {
                    const int32_t prev = atomicAdd(&states[b_idx].lower_hist[bin], 1);
                    if (prev < top_k) {
                        int32_t acc_cnt = 0;
                        for (int32_t j = 63; j >= bin; --j) {
                            acc_cnt += states[b_idx].lower_hist[j];
                            if (acc_cnt >= top_k) {
                                const int32_t ord_f = ordered(bc.hist_base + static_cast<float>(j) * bc.hist_step);
                                if (ord_f > bc.dyn_thresh) {
                                    atomicMax(&states[b_idx].dyn_thresh, ord_f);
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }

        const int32_t pos = atomicAdd(&states[b_idx].surv_cnt, 1);
        if (pos < kRawSurvCap) {
            const int64_t slot = static_cast<int64_t>(b_idx) * kRawSurvCap + pos;
            surv_rows[slot] = row;
            surv_uppers[slot] = upper;
        } else {
            states[b_idx].overflow = 1;
        }
    };

    #pragma unroll
    for (int32_t ns = 0; ns < kNSub; ++ns) {
        if (b_base + ns * 8 >= batch) break;
        int32_t ch0 = 0, ch1 = 0, ch2 = 0, ch3 = 0;
        int32_t cl0 = 0, cl1 = 0, cl2 = 0, cl3 = 0;
        const uint32_t* phi_col = s_phi + (ns * 8 + g) * rank_u32;
        const uint32_t* plo_col = s_plo + (ns * 8 + g) * rank_u32;
        for (int32_t ks = 0; ks < rank_steps; ++ks) {
            const int32_t k4 = ks * 8;
            ayaka::ptx::mma_m16n8k32_s8(
                ch0, ch1, ch2, ch3, ca0[ks], ca1[ks], ca2[ks], ca3[ks],
                phi_col[k4 + t], phi_col[k4 + 4 + t]
            );
            ayaka::ptx::mma_m16n8k32_s8(
                cl0, cl1, cl2, cl3, ca0[ks], ca1[ks], ca2[ks], ca3[ks],
                plo_col[k4 + t], plo_col[k4 + 4 + t]
            );
        }
        const int32_t bl0 = ns * 8 + 2 * t;
        const int32_t bl1 = bl0 + 1;
        const int32_t bi0 = b_base + bl0;
        const int32_t bi1 = b_base + bl1;
        const BatchCache bc0 = s_bc[bl0];
        const BatchCache bc1 = s_bc[bl1];
        if (r0_ok) {
            if (bi0 < batch) emit_pair(r0, m1_0, mb_0, bi0, bc0, acc[ns][0], ch0, cl0);
            if (bi1 < batch) emit_pair(r0, m1_0, mb_0, bi1, bc1, acc[ns][1], ch1, cl1);
        }
        if (r1_ok) {
            if (bi0 < batch) emit_pair(r1, m1_1, mb_1, bi0, bc0, acc[ns][2], ch2, cl2);
            if (bi1 < batch) emit_pair(r1, m1_1, mb_1, bi1, bc1, acc[ns][3], ch3, cl3);
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// Step 2b: Single-Pass Fused W4A16 (2-limb int8 hi+lo) Tensor Core Scan for H >= 4096!
// Cuts activation quantization error by ~193x (eliminates Qwen3.8-27B B=16..64 overflows)
// with ZERO extra weight HBM traffic and ZERO extra 4-bit unpack instructions!
// Half-tile K_sub=128 XOR-swizzled double-buffered SMEM: 8/16/32 KB for BN=16/32/64.
// ---------------------------------------------------------------------------

template <int32_t kNSub, bool kEvictWeights>
__global__ void __launch_bounds__(128, 2) w4a16_scan_tiled_kernel(
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const uint32_t* __restrict__ plane2,
    const uint32_t* __restrict__ plane3,
    const int8_t* __restrict__ coords,
    const float4* __restrict__ meta1,
    const float4* __restrict__ meta234,
    const int8_t* __restrict__ q_hi,
    const int8_t* __restrict__ q_lo,
    const int8_t* __restrict__ proj_i16_hi,
    const int8_t* __restrict__ proj_i16_lo,
    const uint32_t* __restrict__ token_bitmask,
    int32_t mask_words,
    SharedBatched* __restrict__ states,
    int32_t* __restrict__ surv_rows,
    float* __restrict__ surv_uppers,
    int32_t batch,
    int32_t vocab,
    int32_t dim,
    int32_t rank,
    int32_t top_k,
    int32_t hidden_dtype,
    float logit_softcap
) {
#if AYAKA_HAS_SM80
    constexpr int32_t kTileWarps = 4;
    constexpr int32_t kTileThreads = 128;
    constexpr int32_t kBN = kNSub * 8;  // 16, 32, or 64
    constexpr int32_t kVecIters = kNSub >> 1;  // (kBN * 8) / 128 = 1, 2, or 4

    __shared__ __align__(16) uint32_t s_q_hi[2][kBN][32];
    __shared__ __align__(16) uint32_t s_q_lo[2][kBN][32];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const int32_t sw = (g & 1) << 2;

    const int32_t b_base = static_cast<int32_t>(blockIdx.x) * kBN;
    const int32_t tile16 = static_cast<int32_t>(blockIdx.y) * kTileWarps + warp;
    const int32_t row_base = tile16 * 16;
    const int32_t k_tiles = dim >> 8;

    auto prefetch_q16 = [&](int32_t kt, int32_t half, int32_t buf) {
        const int32_t kt_byte = kt << 8;
        #pragma unroll
        for (int32_t i = 0; i < kVecIters; ++i) {
            const int32_t v = tid + i * kTileThreads;
            const int32_t b_local = v >> 3;
            const int32_t vec = v & 7;
            const int32_t vec_swiz = vec ^ ((b_local & 1) << 2);
            const int32_t b_idx = b_base + b_local;
            const bool ok = (b_idx < batch);
            const int32_t k_off = kt_byte + (((vec << 1) | half) << 4);
            const int64_t g_off = ok ? (static_cast<int64_t>(b_idx) * dim + k_off) : 0LL;
            ayaka::ptx::cp_async_cg_16(&s_q_hi[buf][b_local][vec_swiz << 2], q_hi + g_off, ok);
            ayaka::ptx::cp_async_cg_16(&s_q_lo[buf][b_local][vec_swiz << 2], q_lo + g_off, ok);
        }
        ayaka::ptx::cp_async_commit();
    };

    prefetch_q16(0, 0, 0);
    int32_t buf = 0;

    int32_t acc_hi[kNSub][4];
    int32_t acc_lo[kNSub][4];
    #pragma unroll
    for (int32_t ns = 0; ns < kNSub; ++ns) {
        acc_hi[ns][0] = acc_hi[ns][1] = acc_hi[ns][2] = acc_hi[ns][3] = 0;
        acc_lo[ns][0] = acc_lo[ns][1] = acc_lo[ns][2] = acc_lo[ns][3] = 0;
    }

    const bool tile_valid = (row_base < vocab);
    const int64_t tile_off = static_cast<int64_t>(tile16) * (static_cast<int64_t>(k_tiles) * 32);
    const uint4* p0_u4 = reinterpret_cast<const uint4*>(plane0) + tile_off;
    const uint4* p1_u4 = reinterpret_cast<const uint4*>(plane1) + tile_off;
    const uint4* p2_u4 = reinterpret_cast<const uint4*>(plane2) + tile_off;
    const uint4* p3_u4 = reinterpret_cast<const uint4*>(plane3) + tile_off;

    const int32_t q_off0 = (t ^ sw) << 2;
    const int32_t q_off1 = ((t + 4) ^ sw) << 2;

    auto mma_half = [&](const uint4 (&a)[4], int32_t cur_buf) {
        #pragma unroll
        for (int32_t ns = 0; ns < kNSub; ++ns) {
            const uint4 bh0 = *reinterpret_cast<const uint4*>(&s_q_hi[cur_buf][ns * 8 + g][q_off0]);
            const uint4 bh1 = *reinterpret_cast<const uint4*>(&s_q_hi[cur_buf][ns * 8 + g][q_off1]);
            const uint4 bl0 = *reinterpret_cast<const uint4*>(&s_q_lo[cur_buf][ns * 8 + g][q_off0]);
            const uint4 bl1 = *reinterpret_cast<const uint4*>(&s_q_lo[cur_buf][ns * 8 + g][q_off1]);
            ayaka::ptx::mma_m16n8k32_s8(acc_hi[ns][0], acc_hi[ns][1], acc_hi[ns][2], acc_hi[ns][3], a[0].x, a[0].y, a[0].z, a[0].w, bh0.x, bh1.x);
            ayaka::ptx::mma_m16n8k32_s8(acc_lo[ns][0], acc_lo[ns][1], acc_lo[ns][2], acc_lo[ns][3], a[0].x, a[0].y, a[0].z, a[0].w, bl0.x, bl1.x);
            ayaka::ptx::mma_m16n8k32_s8(acc_hi[ns][0], acc_hi[ns][1], acc_hi[ns][2], acc_hi[ns][3], a[1].x, a[1].y, a[1].z, a[1].w, bh0.y, bh1.y);
            ayaka::ptx::mma_m16n8k32_s8(acc_lo[ns][0], acc_lo[ns][1], acc_lo[ns][2], acc_lo[ns][3], a[1].x, a[1].y, a[1].z, a[1].w, bl0.y, bl1.y);
            ayaka::ptx::mma_m16n8k32_s8(acc_hi[ns][0], acc_hi[ns][1], acc_hi[ns][2], acc_hi[ns][3], a[2].x, a[2].y, a[2].z, a[2].w, bh0.z, bh1.z);
            ayaka::ptx::mma_m16n8k32_s8(acc_lo[ns][0], acc_lo[ns][1], acc_lo[ns][2], acc_lo[ns][3], a[2].x, a[2].y, a[2].z, a[2].w, bl0.z, bl1.z);
            ayaka::ptx::mma_m16n8k32_s8(acc_hi[ns][0], acc_hi[ns][1], acc_hi[ns][2], acc_hi[ns][3], a[3].x, a[3].y, a[3].z, a[3].w, bh0.w, bh1.w);
            ayaka::ptx::mma_m16n8k32_s8(acc_lo[ns][0], acc_lo[ns][1], acc_lo[ns][2], acc_lo[ns][3], a[3].x, a[3].y, a[3].z, a[3].w, bl0.w, bl1.w);
        }
    };

    for (int32_t kt = 0; kt < k_tiles; ++kt) {
        prefetch_q16(kt, 1, buf ^ 1);
        ayaka::ptx::cp_async_wait<1>();
        __syncthreads();

        uint4 w0, w1, w2, w3;
        if (tile_valid) {
            if constexpr (kEvictWeights) {
                w0 = ayaka::ptx::ld_global_evict_first_u4(&p0_u4[kt * 32 + lane]);
                w1 = ayaka::ptx::ld_global_evict_first_u4(&p1_u4[kt * 32 + lane]);
                w2 = ayaka::ptx::ld_global_evict_first_u4(&p2_u4[kt * 32 + lane]);
                w3 = ayaka::ptx::ld_global_evict_first_u4(&p3_u4[kt * 32 + lane]);
            } else {
                w0 = __ldg(&p0_u4[kt * 32 + lane]);
                w1 = __ldg(&p1_u4[kt * 32 + lane]);
                w2 = __ldg(&p2_u4[kt * 32 + lane]);
                w3 = __ldg(&p3_u4[kt * 32 + lane]);
            }
            uint4 a[4];
            #pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                const int32_t sh = s * 4;
                a[s].x = unpack4_w4_u4(w0.x, w1.x, w2.x, w3.x, sh);
                a[s].y = unpack4_w4_u4(w0.y, w1.y, w2.y, w3.y, sh);
                a[s].z = unpack4_w4_u4(w0.z, w1.z, w2.z, w3.z, sh);
                a[s].w = unpack4_w4_u4(w0.w, w1.w, w2.w, w3.w, sh);
            }
            mma_half(a, buf);
        }
        buf ^= 1;
        __syncthreads();

        if (kt + 1 < k_tiles) {
            prefetch_q16(kt + 1, 0, buf ^ 1);
            ayaka::ptx::cp_async_wait<1>();
        } else {
            ayaka::ptx::cp_async_wait<0>();
        }
        __syncthreads();

        if (tile_valid) {
            uint4 a[4];
            #pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                const int32_t sh = 16 + s * 4;
                a[s].x = unpack4_w4_u4(w0.x, w1.x, w2.x, w3.x, sh);
                a[s].y = unpack4_w4_u4(w0.y, w1.y, w2.y, w3.y, sh);
                a[s].z = unpack4_w4_u4(w0.z, w1.z, w2.z, w3.z, sh);
                a[s].w = unpack4_w4_u4(w0.w, w1.w, w2.w, w3.w, sh);
            }
            mma_half(a, buf);
        }
        buf ^= 1;
        __syncthreads();
    }

    // Reuse s_q_hi SMEM for 2-limb proj_i16 + BatchCache (fits in s_q_hi alone for BN=16/32/64!).
    struct BatchCache16 {
        float mean_dot;
        float q16_scale;
        float q_hat16_norm;
        float q_dq16_norm;
        float hidden_norm;
        float proj16_scale;
        float proj_dq16_norm;
        float edge;
        float hist_base;
        float hist_step;
        float inv_hist_step;
        int32_t q_hi_sum;
        int32_t q_lo_sum;
        int32_t dyn_thresh;
        int32_t overflow;
    };
    const int32_t rank_u32 = rank >> 2;
    uint32_t* s_phi = &s_q_hi[0][0][0];
    uint32_t* s_plo = s_phi + kBN * rank_u32;
    auto* s_bc = reinterpret_cast<BatchCache16*>(s_plo + kBN * rank_u32);

    const uint32_t* phi_u32 = reinterpret_cast<const uint32_t*>(proj_i16_hi);
    const uint32_t* plo_u32 = reinterpret_cast<const uint32_t*>(proj_i16_lo);
    for (int32_t idx = tid; idx < kBN * rank_u32; idx += kTileThreads) {
        const int32_t bl = idx / rank_u32;
        const int32_t k4 = idx - bl * rank_u32;
        const int32_t b_idx = b_base + bl;
        if (b_idx < batch) {
            s_phi[idx] = phi_u32[static_cast<int64_t>(b_idx) * rank_u32 + k4];
            s_plo[idx] = plo_u32[static_cast<int64_t>(b_idx) * rank_u32 + k4];
        } else {
            s_phi[idx] = 0u;
            s_plo[idx] = 0u;
        }
    }
    if (tid < kBN) {
        const int32_t b_idx = b_base + tid;
        if (b_idx < batch) {
            const SharedBatched& st = states[b_idx];
            const int32_t dt = __ldcg(&states[b_idx].dyn_thresh);
            const float hs = st.hist_step;
            s_bc[tid] = {
                st.mean_dot, st.q8_scale, st.q_hat8_norm, st.q_dq8_norm, st.hidden_norm,
                st.proj16_scale, st.proj_dq16_norm,
                effective_edge(dt, st.minp_delta, logit_softcap, hidden_dtype),
                st.hist_base, hs, (hs > 0.0f ? (1.0f / hs) : 0.0f),
                st.q8_sum, st.q_lo_sum, dt, __ldcg(&states[b_idx].overflow)
            };
        } else {
            s_bc[tid].overflow = 1;
        }
    }
    __syncthreads();

    if (!tile_valid) return;

    const int32_t r0 = row_base + g;
    const int32_t r1 = row_base + g + 8;
    const bool r0_ok = (r0 < vocab);
    const bool r1_ok = (r1 < vocab);

    const float4 m1_0 = r0_ok ? meta1[r0] : make_float4(0, 0, 0, 0);
    const float4 m1_1 = r1_ok ? meta1[r1] : make_float4(0, 0, 0, 0);
    const float4 mb_0 = r0_ok ? meta234[static_cast<int64_t>(r0) * 2 + 1] : make_float4(0, 0, 0, 0);
    const float4 mb_1 = r1_ok ? meta234[static_cast<int64_t>(r1) * 2 + 1] : make_float4(0, 0, 0, 0);

    const uint32_t* c_r0 = r0_ok ? reinterpret_cast<const uint32_t*>(coords + static_cast<int64_t>(r0) * rank) : nullptr;
    const uint32_t* c_r1 = r1_ok ? reinterpret_cast<const uint32_t*>(coords + static_cast<int64_t>(r1) * rank) : nullptr;
    uint32_t ca0[2], ca1[2], ca2[2], ca3[2];
    const int32_t rank_steps = rank >> 5;
    for (int32_t ks = 0; ks < rank_steps; ++ks) {
        const int32_t k4 = ks * 8;
        ca0[ks] = c_r0 ? c_r0[k4 + t] : 0u;
        ca2[ks] = c_r0 ? c_r0[k4 + 4 + t] : 0u;
        ca1[ks] = c_r1 ? c_r1[k4 + t] : 0u;
        ca3[ks] = c_r1 ? c_r1[k4 + 4 + t] : 0u;
    }

    auto emit_pair16 = [&](int32_t row, const float4& m1, const float4& mb,
                           int32_t b_idx, const BatchCache16& bc,
                           int32_t dot_hi, int32_t dot_lo, int32_t c_hi, int32_t c_lo) {
        if (bc.overflow != 0) return;
        const float c_dot = static_cast<float>((c_hi << 8) + c_lo) * bc.proj16_scale;
        const int64_t dhi_pm15 = (static_cast<int64_t>(dot_hi) << 1) - 15LL * bc.q_hi_sum;
        const int64_t dlo_pm15 = (static_cast<int64_t>(dot_lo) << 1) - 15LL * bc.q_lo_sum;
        const float dot_pm15_f = static_cast<float>((dhi_pm15 << 8) + dlo_pm15);
        const float est4 = fmaf(
            0.5f * mb.y * bc.q16_scale,
            dot_pm15_f,
            fmaf(m1.x, c_dot, bc.mean_dot)
        );
        const float rad = fmaf(
            mb.z, bc.q_hat16_norm,
            fmaf(mb.w, bc.q_dq16_norm, fmaf(m1.w, bc.hidden_norm, (1016.0f * m1.x) * bc.proj_dq16_norm))
        );
        const float upper = est4 + rad;
        if (upper < bc.edge) return;

        const uint32_t* mask_b =
            token_bitmask ? (token_bitmask + static_cast<int64_t>(b_idx) * mask_words) : nullptr;
        if (!is_token_allowed(mask_b, row)) return;

        if (top_k <= 1) {
            const float lower = est4 - rad;
            const float lower_cap = apply_softcap(lower, logit_softcap);
            const int32_t ord_lo = ordered(lower_cap);
            if (ord_lo > bc.dyn_thresh) {
                atomicMax(&states[b_idx].dyn_thresh, ord_lo);
            }
            atomicMax(reinterpret_cast<unsigned long long*>(&states[b_idx].best_est_key),
                      static_cast<unsigned long long>(est_key_f32(est4, row)));
        } else if (bc.hist_step > 0.0f) {
            const float lower_cap = apply_softcap(est4 - rad, logit_softcap);
            const float diff = lower_cap - bc.hist_base;
            if (diff > 0.0f) {
                int32_t bin = static_cast<int32_t>(diff * bc.inv_hist_step);
                if (bin > 63) bin = 63;
                if (bin > 0 && lower_cap < bc.hist_base + static_cast<float>(bin) * bc.hist_step) {
                    --bin;
                }
                if (bin > 0) {
                    const int32_t prev = atomicAdd(&states[b_idx].lower_hist[bin], 1);
                    if (prev < top_k) {
                        int32_t acc_cnt = 0;
                        for (int32_t j = 63; j >= bin; --j) {
                            acc_cnt += states[b_idx].lower_hist[j];
                            if (acc_cnt >= top_k) {
                                const int32_t ord_f = ordered(bc.hist_base + static_cast<float>(j) * bc.hist_step);
                                if (ord_f > bc.dyn_thresh) {
                                    atomicMax(&states[b_idx].dyn_thresh, ord_f);
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }

        const int32_t pos = atomicAdd(&states[b_idx].surv_cnt, 1);
        if (pos < kRawSurvCap) {
            const int64_t slot = static_cast<int64_t>(b_idx) * kRawSurvCap + pos;
            surv_rows[slot] = row;
            surv_uppers[slot] = upper;
        } else {
            states[b_idx].overflow = 1;
        }
    };

    #pragma unroll
    for (int32_t ns = 0; ns < kNSub; ++ns) {
        if (b_base + ns * 8 >= batch) break;
        int32_t ch0 = 0, ch1 = 0, ch2 = 0, ch3 = 0;
        int32_t cl0 = 0, cl1 = 0, cl2 = 0, cl3 = 0;
        const uint32_t* phi_col = s_phi + (ns * 8 + g) * rank_u32;
        const uint32_t* plo_col = s_plo + (ns * 8 + g) * rank_u32;
        for (int32_t ks = 0; ks < rank_steps; ++ks) {
            const int32_t k4 = ks * 8;
            ayaka::ptx::mma_m16n8k32_s8(
                ch0, ch1, ch2, ch3, ca0[ks], ca1[ks], ca2[ks], ca3[ks],
                phi_col[k4 + t], phi_col[k4 + 4 + t]
            );
            ayaka::ptx::mma_m16n8k32_s8(
                cl0, cl1, cl2, cl3, ca0[ks], ca1[ks], ca2[ks], ca3[ks],
                plo_col[k4 + t], plo_col[k4 + 4 + t]
            );
        }
        const int32_t bl0 = ns * 8 + 2 * t;
        const int32_t bl1 = bl0 + 1;
        const int32_t bi0 = b_base + bl0;
        const int32_t bi1 = b_base + bl1;
        const BatchCache16 bc0 = s_bc[bl0];
        const BatchCache16 bc1 = s_bc[bl1];
        if (r0_ok) {
            if (bi0 < batch) emit_pair16(r0, m1_0, mb_0, bi0, bc0, acc_hi[ns][0], acc_lo[ns][0], ch0, cl0);
            if (bi1 < batch) emit_pair16(r0, m1_0, mb_0, bi1, bc1, acc_hi[ns][1], acc_lo[ns][1], ch1, cl1);
        }
        if (r1_ok) {
            if (bi0 < batch) emit_pair16(r1, m1_1, mb_1, bi0, bc0, acc_hi[ns][2], acc_lo[ns][2], ch2, cl2);
            if (bi1 < batch) emit_pair16(r1, m1_1, mb_1, bi1, bc1, acc_hi[ns][3], acc_lo[ns][3], ch3, cl3);
        }
    }
#endif
}

// Portable scalar/dp4a fallback for dim % 256 != 0 (raw row-major plane0..3).
__global__ void w4a8_scan_scalar_kernel(
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const uint32_t* __restrict__ plane2,
    const uint32_t* __restrict__ plane3,
    const int8_t* __restrict__ coords,
    const float4* __restrict__ meta1,
    const float4* __restrict__ meta234,
    const int8_t* __restrict__ q_i8,
    const int8_t* __restrict__ q_i16_lo,
    const float* __restrict__ projected,
    const uint32_t* __restrict__ token_bitmask,
    int32_t mask_words,
    SharedBatched* __restrict__ states,
    int32_t* __restrict__ surv_rows,
    float* __restrict__ surv_uppers,
    int32_t batch,
    int32_t vocab,
    int32_t dim,
    int32_t rank,
    int32_t top_k,
    int32_t hidden_dtype,
    float logit_softcap,
    int32_t use_w4a16
) {
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    SharedBatched& st = states[b];
    if (st.overflow != 0) return;

    const int32_t warp_id = static_cast<int32_t>(blockIdx.x) * kWarps + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t row = warp_id;
    if (row >= vocab) return;

    const uint32_t* mask_b =
        token_bitmask ? (token_bitmask + static_cast<int64_t>(b) * mask_words) : nullptr;
    if (!is_token_allowed(mask_b, row)) return;

    const int32_t words = dim >> 5;
    const int64_t r_off = static_cast<int64_t>(row) * words;
    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(q_i8 + static_cast<int64_t>(b) * dim);
    const uint32_t* qlo_u32 = reinterpret_cast<const uint32_t*>(q_i16_lo + static_cast<int64_t>(b) * dim);

    int32_t dot_w4 = 0;
    int32_t dot_lo = 0;
    for (int32_t w = lane; w < words; w += 32) {
        const uint32_t w0 = plane0[r_off + w];
        const uint32_t w1 = plane1[r_off + w];
        const uint32_t w2 = plane2[r_off + w];
        const uint32_t w3 = plane3[r_off + w];
        #pragma unroll
        for (int32_t step = 0; step < 8; ++step) {
            const uint32_t a4 = unpack4_w4_u4(w0, w1, w2, w3, step * 4);
            const uint32_t q4 = q_u32[w * 8 + step];
            dot_w4 = __dp4a(static_cast<int32_t>(a4), static_cast<int32_t>(q4), dot_w4);
            if (use_w4a16 != 0) {
                const uint32_t ql4 = qlo_u32[w * 8 + step];
                dot_lo = __dp4a(static_cast<int32_t>(a4), static_cast<int32_t>(ql4), dot_lo);
            }
        }
    }
    #pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        dot_w4 += __shfl_down_sync(0xFFFFFFFFu, dot_w4, off);
        dot_lo += __shfl_down_sync(0xFFFFFFFFu, dot_lo, off);
    }

    float c_sum = 0.0f;
    const int8_t* cp = coords + static_cast<int64_t>(row) * rank;
    const float* pb = projected + static_cast<int64_t>(b) * rank;
    for (int32_t k = lane; k < rank; k += 32) {
        c_sum = fmaf(static_cast<float>(cp[k]), pb[k], c_sum);
    }
    c_sum = warp_sum(c_sum);

    if (lane == 0) {
        const float4 m1 = meta1[row];
        const float4 mb = meta234[static_cast<int64_t>(row) * 2 + 1];
        const float base = st.mean_dot + m1.x * c_sum;
        float dot_pm15_f = 0.0f;
        if (use_w4a16 != 0) {
            const int64_t dhi = (static_cast<int64_t>(dot_w4) << 1) - 15LL * st.q8_sum;
            const int64_t dlo = (static_cast<int64_t>(dot_lo) << 1) - 15LL * st.q_lo_sum;
            dot_pm15_f = static_cast<float>((dhi << 8) + dlo);
        } else {
            dot_pm15_f = static_cast<float>((dot_w4 << 1) - 15 * st.q8_sum);
        }
        const float est4 = base + (0.5f * mb.y * st.q8_scale) * dot_pm15_f;
        const float rad = mb.z * st.q_hat8_norm + mb.w * st.q_dq8_norm + m1.w * st.hidden_norm;
        const float upper = est4 + rad;
        const int32_t dt = __ldcg(&st.dyn_thresh);
        const float edge = effective_edge(dt, st.minp_delta, logit_softcap, hidden_dtype);

        if (top_k <= 1) {
            const float lower = apply_softcap(est4 - rad, logit_softcap);
            const int32_t ord_lo = ordered(lower);
            if (ord_lo > dt) atomicMax(&st.dyn_thresh, ord_lo);
            if (!(upper < edge)) {
                atomicMax(reinterpret_cast<unsigned long long*>(&st.best_est_key),
                          static_cast<unsigned long long>(est_key_f32(est4, row)));
            }
        }
        if (!(upper < edge)) {
            const int32_t pos = atomicAdd(&st.surv_cnt, 1);
            if (pos < kRawSurvCap) {
                const int64_t slot = static_cast<int64_t>(b) * kRawSurvCap + pos;
                surv_rows[slot] = row;
                surv_uppers[slot] = upper;
            } else {
                st.overflow = 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Step 3: Post-W4A8 Best-Estimate Polish + Inverted Row-Grouping by Vocab Row v
// ---------------------------------------------------------------------------

__global__ void polish_best_est_batched_kernel(
    const void* __restrict__ head,
    const void* __restrict__ head_scales,
    const uint8_t* __restrict__ head_zeros,
    const void* __restrict__ hidden,
    SharedBatched* __restrict__ states,
    int32_t batch,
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
    // 1 warp per batch row b -> evaluates the 1 exact top-est4 row to tighten best_exact before Stage 5!
    const int32_t b = static_cast<int32_t>(blockIdx.x) * kWarps + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    if (b >= batch) return;
    SharedBatched& st = states[b];
    if (st.overflow != 0 || st.best_est_key == 0ULL) return;

    const int32_t row = key_to_row(st.best_est_key);
    const void* h_rows[kBatchChunk];
    h_rows[0] = hidden_row_ptr(hidden, b, dim, hidden_dtype);
    float raws[kBatchChunk];
    warp_exact_logit_chunk8_fmt(
        head, head_scales, head_zeros, h_rows, 1, row, dim,
        weight_format, hidden_dtype, scale_dtype, group_size, zp_offset, global_scale, raws
    );
    if (lane == 0) {
        const float logit = apply_softcap(raws[0], logit_softcap);
        if (logit == logit) {
            const int32_t cmp_dtype = (logit_softcap > 0.0f) ? AYAKA_DTYPE_FP32 : hidden_dtype;
            const uint64_t key = winner_key_dtype(logit, row, cmp_dtype);
            const float best_v = (top_k == 0) ? key_to_logit(key) : logit;
            const int32_t ord = ordered(best_v);
            atomicMax(&st.best_exact, ord);
            atomicMax(&st.dyn_thresh, ord);
            atomicMax(reinterpret_cast<unsigned long long*>(&st.winner),
                      static_cast<unsigned long long>(key));
        }
    }
}

__global__ void filter_and_count_vocab_kernel(
    const int32_t* __restrict__ surv_rows,
    const float* __restrict__ surv_uppers,
    SharedBatched* __restrict__ states,
    GlobalBatchedState* __restrict__ gstate,
    int32_t* __restrict__ vocab_deg,
    int32_t* __restrict__ unique_v,
    int32_t* __restrict__ pairs_v,
    uint16_t* __restrict__ pairs_b,
    int32_t batch,
    int32_t hidden_dtype,
    float logit_softcap
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch) return;
    SharedBatched& st = states[b];
    if (st.overflow != 0) return;

    const int32_t n = min(st.surv_cnt, kRawSurvCap);
    if (n <= 0) return;
    const int32_t thr = max(st.best_exact, st.dyn_thresh);
    const float edge = effective_edge(thr, st.minp_delta, logit_softcap, hidden_dtype);
    const int64_t s_off = static_cast<int64_t>(b) * kRawSurvCap;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    // Phase 1: count post-filter survivors before touching vocab_deg/pairs_v so > kSurvCap rows trip overflow cleanly!
    int32_t local_kept = 0;
    for (int32_t i = tid; i < n; i += kThreads) {
        if (!(surv_uppers[s_off + i] < edge)) ++local_kept;
    }
    #pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        local_kept += __shfl_down_sync(0xFFFFFFFFu, local_kept, off);
    }
    __shared__ int32_t s_w[kWarps];
    __shared__ int32_t s_tot;
    if ((tid & 31) == 0) s_w[tid >> 5] = local_kept;
    __syncthreads();
    if (tid == 0) {
        int32_t sum = 0;
        #pragma unroll
        for (int32_t w = 0; w < kWarps; ++w) sum += s_w[w];
        s_tot = sum;
        if (sum > kSurvCap) {
            st.overflow = 1;
        } else {
            st.survivors = sum;
        }
    }
    __syncthreads();
    if (s_tot == 0 || s_tot > kSurvCap) return;

    // Phase 2: scatter post-filter survivors (guaranteed <= kSurvCap per row -> never overflows pairs_v!).
    for (int32_t i = tid; i < n; i += kThreads) {
        if (!(surv_uppers[s_off + i] < edge)) {
            const int32_t v = surv_rows[s_off + i];
            const int32_t prev_deg = atomicAdd(&vocab_deg[v], 1);
            if (prev_deg == 0) {
                const int32_t u_pos = atomicAdd(&gstate->num_unique_v, 1);
                unique_v[u_pos] = v;
            }
            const int32_t p_pos = atomicAdd(&gstate->total_pairs, 1);
            pairs_v[p_pos] = v;
            pairs_b[p_pos] = static_cast<uint16_t>(b);
        }
    }
}

__global__ void scan_unique_v_pass1_kernel(
    const int32_t* __restrict__ unique_v,
    const int32_t* __restrict__ vocab_deg,
    int32_t* __restrict__ vocab_off,
    GlobalBatchedState* __restrict__ gstate
) {
    const int32_t U = gstate->num_unique_v;
    const int32_t blk = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (U <= 0) {
        if (tid == 0) gstate->block_totals[blk] = 0;
        return;
    }
    const int32_t chunk = (U + kScanBlocks - 1) / kScanBlocks;
    const int32_t start = blk * chunk;
    const int32_t end = min(U, start + chunk);

    using BlockScan = cub::BlockScan<int32_t, kThreads>;
    __shared__ typename BlockScan::TempStorage tmp;
    int32_t running = 0;
    for (int32_t base = start; base < end; base += kThreads) {
        const int32_t idx = base + tid;
        const int32_t v = (idx < end) ? unique_v[idx] : -1;
        const int32_t deg = (v >= 0) ? vocab_deg[v] : 0;
        int32_t excl = 0, blk_sum = 0;
        BlockScan(tmp).ExclusiveSum(deg, excl, blk_sum);
        __syncthreads();
        if (v >= 0) vocab_off[v] = running + excl;
        running += blk_sum;
    }
    if (tid == 0) gstate->block_totals[blk] = running;
}

__global__ void scan_unique_v_pass2_kernel(GlobalBatchedState* __restrict__ gstate) {
    // 64 threads exclusive-scan block_totals[0..63]
    using BlockScan = cub::BlockScan<int32_t, kScanBlocks>;
    __shared__ typename BlockScan::TempStorage tmp;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t val = gstate->block_totals[tid];
    int32_t excl = 0;
    BlockScan(tmp).ExclusiveSum(val, excl);
    gstate->block_totals[tid] = excl;
}

__global__ void scan_unique_v_pass3_kernel(
    const int32_t* __restrict__ unique_v,
    int32_t* __restrict__ vocab_off,
    int32_t* __restrict__ vocab_cur,
    const GlobalBatchedState* __restrict__ gstate
) {
    const int32_t U = gstate->num_unique_v;
    if (U <= 0) return;
    const int32_t blk = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t chunk = (U + kScanBlocks - 1) / kScanBlocks;
    const int32_t start = blk * chunk;
    const int32_t end = min(U, start + chunk);
    const int32_t add = gstate->block_totals[blk];
    for (int32_t idx = start + tid; idx < end; idx += kThreads) {
        const int32_t v = unique_v[idx];
        vocab_off[v] += add;
        vocab_cur[v] = 0;
    }
}

__global__ void scatter_grouped_pairs_kernel(
    const int32_t* __restrict__ pairs_v,
    const uint16_t* __restrict__ pairs_b,
    const int32_t* __restrict__ vocab_off,
    int32_t* __restrict__ vocab_cur,
    uint16_t* __restrict__ grouped_b,
    const GlobalBatchedState* __restrict__ gstate
) {
    const int32_t total = gstate->total_pairs;
    if (total <= 0) return;
    const int32_t stride = static_cast<int32_t>(gridDim.x) * kThreads;
    for (int32_t i = static_cast<int32_t>(blockIdx.x) * kThreads + static_cast<int32_t>(threadIdx.x);
         i < total;
         i += stride) {
        const int32_t v = pairs_v[i];
        const int32_t dst = vocab_off[v] + atomicAdd(&vocab_cur[v], 1);
        grouped_b[dst] = pairs_b[i];
    }
}

// ---------------------------------------------------------------------------
// Step 4: Inverted Row-Grouped Stage-5 Verifier (Reads each W[v] ONCE per 8 batch rows!)
// Self-resets vocab_deg[v] = 0 and vocab_cur[v] = 0 -> 0 cudaMemsetAsync across graph replays!
// ---------------------------------------------------------------------------

__global__ void verify_row_grouped_kernel(
    const void* __restrict__ head,
    const void* __restrict__ head_scales,
    const uint8_t* __restrict__ head_zeros,
    const void* __restrict__ hidden,
    const int32_t* __restrict__ unique_v,
    int32_t* __restrict__ vocab_deg,
    const int32_t* __restrict__ vocab_off,
    int32_t* __restrict__ vocab_cur,
    const uint16_t* __restrict__ grouped_b,
    uint64_t* __restrict__ cand_keys,
    SharedBatched* __restrict__ states,
    const GlobalBatchedState* __restrict__ gstate,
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
    const int32_t U = gstate->num_unique_v;
    const int32_t warp_global = static_cast<int32_t>(blockIdx.x) * kWarps + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t total_warps = static_cast<int32_t>(gridDim.x) * kWarps;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;

    if (warp_global == 0 && lane == 0) {
        states[0].unique_vocab = U;
    }
    if (U <= 0) return;

    const int32_t cmp_dtype = (logit_softcap > 0.0f) ? AYAKA_DTYPE_FP32 : hidden_dtype;

    for (int32_t u = warp_global; u < U; u += total_warps) {
        const int32_t v = unique_v[u];
        const int32_t deg = vocab_deg[v];
        const int32_t off = vocab_off[v];
        // Self-reset counters for this unique vocab row (100% CUDA-Graph-safe, 0 memset!).
        if (lane == 0) {
            vocab_deg[v] = 0;
            vocab_cur[v] = 0;
        }

        for (int32_t p = 0; p < deg; p += kBatchChunk) {
            const int32_t cnt = min(kBatchChunk, deg - p);
            int32_t bs[kBatchChunk];
            const void* h_rows[kBatchChunk];
            #pragma unroll
            for (int32_t c = 0; c < kBatchChunk; ++c) {
                const int32_t b = (c < cnt) ? static_cast<int32_t>(grouped_b[off + p + c]) : bs[0];
                bs[c] = b;
                h_rows[c] = hidden_row_ptr(hidden, b, dim, hidden_dtype);
            }

            float raws[kBatchChunk];
            warp_exact_logit_chunk8_fmt(
                head, head_scales, head_zeros, h_rows, cnt, v, dim,
                weight_format, hidden_dtype, scale_dtype, group_size, zp_offset, global_scale, raws
            );

            if (lane == 0) {
                for (int32_t c = 0; c < cnt; ++c) {
                    const int32_t b = bs[c];
                    const float logit = apply_softcap(raws[c], logit_softcap);
                    if (!(logit == logit)) continue;
                    const uint64_t key = winner_key_dtype(logit, v, cmp_dtype);
                    SharedBatched& st = states[b];
                    if (top_k == 1) {
                        atomicMax(reinterpret_cast<unsigned long long*>(&st.winner),
                                  static_cast<unsigned long long>(key));
                    } else if (top_k > 1) {
                        if (key >= st.topk_keys[top_k - 1]) {
                            const int32_t dst = atomicAdd(&st.beat_count, 1);
                            if (dst < kSurvCap) {
                                cand_keys[static_cast<int64_t>(b) * kSurvCap + dst] = key;
                            }
                        }
                    } else {
                        const float r_logit = key_to_logit(key);
                        atomicMax(reinterpret_cast<unsigned long long*>(&st.winner),
                                  static_cast<unsigned long long>(key));
                        atomicMax(&st.best_exact, ordered(r_logit));
                        const int32_t dst = atomicAdd(&st.beat_count, 1);
                        if (dst < kSurvCap) {
                            cand_keys[static_cast<int64_t>(b) * kSurvCap + dst] = key;
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Step 5: Parallel 256-Thread Finalize + Overflow Flag Output
// ---------------------------------------------------------------------------

__global__ void finalize_batched_kernel(
    const uint64_t* __restrict__ cand_keys,
    SharedBatched* __restrict__ states,
    uint8_t* __restrict__ overflow_flags,
    int64_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int32_t vocab,
    int32_t top_k,
    int32_t out_width,
    int32_t cmp_dtype
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    SharedBatched& st = states[b];

    if (st.overflow != 0) {
        if (tid == 0) overflow_flags[b] = 1u;
        return;
    }

    int64_t* ids_b = out_ids + static_cast<int64_t>(b) * out_width;
    float* vals_b = out_vals ? (out_vals + static_cast<int64_t>(b) * out_width) : nullptr;

    if (top_k == 1) {
        if (tid == 0) {
            const uint64_t w = st.winner;
            if (w == 0ULL) {
                overflow_flags[b] = 1u;
                st.overflow = 1;
            } else {
                overflow_flags[b] = 0u;
                ids_b[0] = static_cast<int64_t>(key_to_row(w));
                if (vals_b) vals_b[0] = key_to_logit(w);
            }
        }
        return;
    }

    __shared__ uint64_t s_buf[1024];
    __shared__ uint64_t s_best[AYAKA_PRUNED_HEAD_MAX_TOPK];
    __shared__ int32_t s_best_n;
    const uint64_t* ck_b = cand_keys + static_cast<int64_t>(b) * kSurvCap;
    const int32_t beats = min(st.beat_count, kSurvCap);

    if (top_k > 1) {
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
            const int32_t cn = min(kChunk, beats - c0);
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
        if (tid == 0) overflow_flags[b] = (final_n > 0) ? 0u : 1u;
        if (final_n == 0) {
            if (tid == 0) st.overflow = 1;
            return;
        }
        if (tid < top_k) {
            if (tid < final_n) {
                ids_b[tid] = static_cast<int64_t>(key_to_row(s_best[tid]));
                if (vals_b) vals_b[tid] = key_to_logit(s_best[tid]);
            } else {
                ids_b[tid] = static_cast<int64_t>(tid < vocab ? tid : 0);
                if (vals_b) vals_b[tid] = -INFINITY;
            }
        }
        return;
    }

    // Exact min_p mode (top_k == 0)
    const float final_cut = rounding_edge_dtype(from_ordered(st.best_exact) + st.minp_delta, cmp_dtype);
    if (tid == 0) s_best_n = 0;
    __syncthreads();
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
    if (collected <= 0 || collected > 1024) {
        if (tid == 0) {
            st.overflow = 1;
            overflow_flags[b] = 1u;
        }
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
            if (uniq < out_width) s_buf[uniq] = key;
            ++uniq;
            prev_row = r;
        }
        if (uniq > out_width) {
            st.overflow = 1;
            overflow_flags[b] = 1u;
            s_best_n = out_width;
        } else {
            overflow_flags[b] = 0u;
            s_best_n = uniq;
        }
    }
    __syncthreads();
    if (st.overflow != 0) return;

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

}  // namespace

extern "C" AYAKA_API int64_t ayaka_pruned_head_batched_work_bytes(
    int32_t vocab, int32_t dim, int32_t rank, int32_t max_batch
) {
    if (vocab <= 0 || dim <= 0 || dim % 32 != 0 || rank <= 0 || rank % 64 != 0 ||
        max_batch <= 0 || max_batch > 65535) {
        return -1;
    }
    const int64_t B = max_batch;
    const int64_t max_raw_pairs = B * kRawSurvCap;
    const int64_t max_pairs = B * kSurvCap;
    const int64_t max_uniq = (vocab < max_pairs) ? vocab : max_pairs;
    int64_t off = 0;
    off = align16_i64(off + sizeof(GlobalBatchedState));
    off = align16_i64(off + static_cast<int64_t>(vocab) * 4);  // vocab_deg (fixed offset, self-resetting!)
    off = align16_i64(off + static_cast<int64_t>(vocab) * 4);  // vocab_off (fixed offset)
    off = align16_i64(off + static_cast<int64_t>(vocab) * 4);  // vocab_cur (fixed offset, self-resetting!)
    off = align16_i64(off + B * dim * 4);              // query_buf
    off = align16_i64(off + B * dim * 4);              // rht_tmp
    off = align16_i64(off + B * rank * 4);             // projected
    off = align16_i64(off + B * dim);                  // q_i8 (or q_i16_hi in W4A16)
    off = align16_i64(off + B * dim);                  // q_i16_lo (W4A16 at dim >= 4096)
    off = align16_i64(off + B * rank);                 // proj_i16_hi
    off = align16_i64(off + B * rank);                 // proj_i16_lo
    off = align16_i64(off + B * kMaxTier0 * 8);        // tier0_keys
    off = align16_i64(off + B * kSeedParts * 8);       // part_seed_keys (H >= 4096 1-bit pre-seed)
    off = align16_i64(off + max_raw_pairs * 4);        // surv_rows
    off = align16_i64(off + max_raw_pairs * 4);        // surv_uppers (kRawSurvCap=8192/row)
    off = align16_i64(off + max_uniq * 4);             // unique_v
    off = align16_i64(off + max_pairs * 4);            // pairs_v
    off = align16_i64(off + max_pairs * 2);            // pairs_b (uint16)
    off = align16_i64(off + max_pairs * 2);            // grouped_b (uint16)
    off = align16_i64(off + max_pairs * 8);            // cand_keys
    return off;
}

extern "C" AYAKA_API int32_t ayaka_pruned_head_batched(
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
    uint8_t* overflow_flags,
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
    float logit_softcap,
    void* stream
) {
    if (!hidden || !head || !plane0 || !plane1 || !plane2 || !plane3 || !coords || !meta1 ||
        !meta234 || !basis || !mean || !work || !state || !overflow_flags || !out_ids ||
        batch <= 0 || batch > 65535 || vocab <= 0 || dim <= 0 || dim % 32 != 0 ||
        (dim >> 5) > kMaxDimWords || rank <= 0 || rank % 64 != 0 || rank > 64 || rank > dim ||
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
    auto* states = reinterpret_cast<SharedBatched*>(state);
    auto* base_ptr = reinterpret_cast<uint8_t*>(work);
    const int64_t B = batch;
    const int64_t max_raw_pairs = B * kRawSurvCap;
    const int64_t max_pairs = B * kSurvCap;
    const int64_t max_uniq = (vocab < max_pairs) ? vocab : max_pairs;
    const int32_t mask_words = (vocab + 31) / 32;

    int64_t off = 0;
    auto alloc = [&](int64_t bytes) -> void* {
        void* p = base_ptr + off;
        off = align16_i64(off + bytes);
        return p;
    };
    auto* gstate = reinterpret_cast<GlobalBatchedState*>(alloc(sizeof(GlobalBatchedState)));
    auto* vocab_deg = reinterpret_cast<int32_t*>(alloc(static_cast<int64_t>(vocab) * 4));
    auto* vocab_off = reinterpret_cast<int32_t*>(alloc(static_cast<int64_t>(vocab) * 4));
    auto* vocab_cur = reinterpret_cast<int32_t*>(alloc(static_cast<int64_t>(vocab) * 4));
    auto* query_buf = reinterpret_cast<float*>(alloc(B * dim * 4));
    auto* rht_tmp = reinterpret_cast<float*>(alloc(B * dim * 4));
    auto* projected = reinterpret_cast<float*>(alloc(B * rank * 4));
    auto* q_i8 = reinterpret_cast<int8_t*>(alloc(B * dim));
    auto* q_i16_lo = reinterpret_cast<int8_t*>(alloc(B * dim));
    auto* proj_i16_hi = reinterpret_cast<int8_t*>(alloc(B * rank));
    auto* proj_i16_lo = reinterpret_cast<int8_t*>(alloc(B * rank));
    auto* tier0_keys = reinterpret_cast<uint64_t*>(alloc(B * kMaxTier0 * 8));
    auto* part_seed_keys = reinterpret_cast<uint64_t*>(alloc(B * kSeedParts * 8));
    auto* surv_rows = reinterpret_cast<int32_t*>(alloc(max_raw_pairs * 4));
    auto* surv_uppers = reinterpret_cast<float*>(alloc(max_raw_pairs * 4));
    auto* unique_v = reinterpret_cast<int32_t*>(alloc(max_uniq * 4));
    auto* pairs_v = reinterpret_cast<int32_t*>(alloc(max_pairs * 4));
    auto* pairs_b = reinterpret_cast<uint16_t*>(alloc(max_pairs * 2));
    auto* grouped_b = reinterpret_cast<uint16_t*>(alloc(max_pairs * 2));
    auto* cand_keys = reinterpret_cast<uint64_t*>(alloc(max_pairs * 8));

    // Use 2-limb W4A16 (q_i16_hi + q_i16_lo) + 1-bit plane0 pre-seed at H >= 4096 to cut
    // activation quant error ~193x and seed true top-1 before W4A16 scans wide-hidden heads.
    const int32_t use_w4a16 = (dim >= 4096) ? 1 : 0;

    // Step 0: Project + Residual + 2-Stage Block-RHT + q_i8/q_i16 & 2-limb proj_i16
    project_batched_kernel<<<dim3((rank + kWarps - 1) / kWarps, batch), kThreads, 0, on>>>(
        hidden, basis, projected, dim, rank, hidden_dtype
    );
    residual_rht_q8_batched_kernel<<<batch, kThreads, 0, on>>>(
        hidden, basis, mean, projected, query_buf, rht_tmp, q_i8, q_i16_lo, proj_i16_hi, proj_i16_lo,
        temperature, min_p, states, gstate, part_seed_keys, dim, rank, top_k, hidden_dtype, use_rht, use_w4a16
    );

    // Step 1: Row-Grouped Tier-0 Exact Seed + (at H >= 4096) 1-Bit plane0 32-Partition Pre-Seed
    if (tier0_rows != nullptr && num_tier0 > 0) {
        tier0_seed_batched_kernel<<<
            dim3((num_tier0 + kWarps - 1) / kWarps, (batch + kBatchChunk - 1) / kBatchChunk),
            kThreads, 0, on>>>(
            head, head_scales, head_zeros, hidden, tier0_rows, num_tier0,
            token_bitmask, mask_words, tier0_keys, states,
            batch, dim, top_k, weight_format, hidden_dtype, scale_dtype,
            group_size, zp_offset, global_scale, logit_softcap
        );
        if (top_k > 1) {
            tier0_sort_batched_kernel<<<batch, kThreads, 0, on>>>(tier0_keys, num_tier0, states, top_k);
        }
    }

    if (use_w4a16 != 0 && planes_tiled != 0 && dim % 256 == 0) {
        const auto* m1_f4 = reinterpret_cast<const float4*>(meta1);
        const int32_t v_blocks = (vocab + 63) / 64;
        if (batch <= 16) {
            plane0_seed_batched_kernel<2, true><<<dim3(1, v_blocks), 128, 0, on>>>(
                plane0, coords, m1_f4, q_i8, proj_i16_hi, proj_i16_lo, token_bitmask, mask_words,
                states, part_seed_keys, batch, vocab, dim, rank
            );
        } else if (batch <= 32) {
            plane0_seed_batched_kernel<4, true><<<dim3(1, v_blocks), 128, 0, on>>>(
                plane0, coords, m1_f4, q_i8, proj_i16_hi, proj_i16_lo, token_bitmask, mask_words,
                states, part_seed_keys, batch, vocab, dim, rank
            );
        } else if (batch <= 64) {
            plane0_seed_batched_kernel<8, true><<<dim3(1, v_blocks), 128, 0, on>>>(
                plane0, coords, m1_f4, q_i8, proj_i16_hi, proj_i16_lo, token_bitmask, mask_words,
                states, part_seed_keys, batch, vocab, dim, rank
            );
        } else {
            plane0_seed_batched_kernel<8, false><<<dim3((batch + 63) / 64, v_blocks), 128, 0, on>>>(
                plane0, coords, m1_f4, q_i8, proj_i16_hi, proj_i16_lo, token_bitmask, mask_words,
                states, part_seed_keys, batch, vocab, dim, rank
            );
        }
        eval_part_seeds_batched_kernel<<<dim3((kSeedParts + kWarps - 1) / kWarps, batch), kThreads, 0, on>>>(
            head, head_scales, head_zeros, hidden, part_seed_keys, states,
            batch, dim, top_k, weight_format, hidden_dtype, scale_dtype,
            group_size, zp_offset, global_scale, logit_softcap
        );
        if (top_k > 1) {
            merge_part_seeds_topk_kernel<<<batch, kThreads, 0, on>>>(part_seed_keys, states, top_k);
        }
    }

    // Step 2: Single-Pass Fused W4A8 (H < 4096) or W4A16 2-Limb (H >= 4096) Tensor Core Scan
    if (planes_tiled != 0 && dim % 256 == 0) {
        const auto* m1_f4 = reinterpret_cast<const float4*>(meta1);
        const auto* m2_f4 = reinterpret_cast<const float4*>(meta234);
        const int32_t v_blocks = (vocab + 63) / 64;
        if (use_w4a16 != 0) {
            if (batch <= 16) {
                w4a16_scan_tiled_kernel<2, true><<<dim3(1, v_blocks), 128, 0, on>>>(
                    plane0, plane1, plane2, plane3, coords, m1_f4, m2_f4,
                    q_i8, q_i16_lo, proj_i16_hi, proj_i16_lo, token_bitmask, mask_words,
                    states, surv_rows, surv_uppers,
                    batch, vocab, dim, rank, top_k, hidden_dtype, logit_softcap
                );
            } else if (batch <= 32) {
                w4a16_scan_tiled_kernel<4, true><<<dim3(1, v_blocks), 128, 0, on>>>(
                    plane0, plane1, plane2, plane3, coords, m1_f4, m2_f4,
                    q_i8, q_i16_lo, proj_i16_hi, proj_i16_lo, token_bitmask, mask_words,
                    states, surv_rows, surv_uppers,
                    batch, vocab, dim, rank, top_k, hidden_dtype, logit_softcap
                );
            } else if (batch <= 64) {
                w4a16_scan_tiled_kernel<8, true><<<dim3(1, v_blocks), 128, 0, on>>>(
                    plane0, plane1, plane2, plane3, coords, m1_f4, m2_f4,
                    q_i8, q_i16_lo, proj_i16_hi, proj_i16_lo, token_bitmask, mask_words,
                    states, surv_rows, surv_uppers,
                    batch, vocab, dim, rank, top_k, hidden_dtype, logit_softcap
                );
            } else {
                w4a16_scan_tiled_kernel<8, false><<<dim3((batch + 63) / 64, v_blocks), 128, 0, on>>>(
                    plane0, plane1, plane2, plane3, coords, m1_f4, m2_f4,
                    q_i8, q_i16_lo, proj_i16_hi, proj_i16_lo, token_bitmask, mask_words,
                    states, surv_rows, surv_uppers,
                    batch, vocab, dim, rank, top_k, hidden_dtype, logit_softcap
                );
            }
        } else if (batch <= 16) {
            w4a8_scan_tiled_kernel<2, true><<<dim3(1, v_blocks), 128, 0, on>>>(
                plane0, plane1, plane2, plane3, coords, m1_f4, m2_f4,
                q_i8, proj_i16_hi, proj_i16_lo, token_bitmask, mask_words,
                states, surv_rows, surv_uppers,
                batch, vocab, dim, rank, top_k, hidden_dtype, logit_softcap
            );
        } else if (batch <= 32) {
            w4a8_scan_tiled_kernel<4, true><<<dim3(1, v_blocks), 128, 0, on>>>(
                plane0, plane1, plane2, plane3, coords, m1_f4, m2_f4,
                q_i8, proj_i16_hi, proj_i16_lo, token_bitmask, mask_words,
                states, surv_rows, surv_uppers,
                batch, vocab, dim, rank, top_k, hidden_dtype, logit_softcap
            );
        } else if (batch <= 64) {
            w4a8_scan_tiled_kernel<8, true><<<dim3(1, v_blocks), 128, 0, on>>>(
                plane0, plane1, plane2, plane3, coords, m1_f4, m2_f4,
                q_i8, proj_i16_hi, proj_i16_lo, token_bitmask, mask_words,
                states, surv_rows, surv_uppers,
                batch, vocab, dim, rank, top_k, hidden_dtype, logit_softcap
            );
        } else {
            w4a8_scan_bn128_kernel<<<dim3((batch + 127) / 128, v_blocks), 128, 0, on>>>(
                plane0, plane1, plane2, plane3, coords, m1_f4, m2_f4,
                q_i8, proj_i16_hi, proj_i16_lo, token_bitmask, mask_words,
                states, surv_rows, surv_uppers,
                batch, vocab, dim, rank, top_k, hidden_dtype, logit_softcap
            );
        }
    } else {
        w4a8_scan_scalar_kernel<<<dim3((vocab + kWarps - 1) / kWarps, batch), kThreads, 0, on>>>(
            plane0, plane1, plane2, plane3, coords,
            reinterpret_cast<const float4*>(meta1), reinterpret_cast<const float4*>(meta234),
            q_i8, q_i16_lo, projected, token_bitmask, mask_words,
            states, surv_rows, surv_uppers,
            batch, vocab, dim, rank, top_k, hidden_dtype, logit_softcap, use_w4a16
        );
    }

    // Step 3: Post-W4A8 Seed Polish (top_k <= 1) + Inverted Row-Grouping by Vocab Row v
    if (top_k <= 1) {
        polish_best_est_batched_kernel<<<(batch + kWarps - 1) / kWarps, kThreads, 0, on>>>(
            head, head_scales, head_zeros, hidden, states,
            batch, dim, top_k, weight_format, hidden_dtype, scale_dtype,
            group_size, zp_offset, global_scale, logit_softcap
        );
    }
    filter_and_count_vocab_kernel<<<batch, kThreads, 0, on>>>(
        surv_rows, surv_uppers, states, gstate, vocab_deg, unique_v, pairs_v, pairs_b,
        batch, hidden_dtype, logit_softcap
    );
    scan_unique_v_pass1_kernel<<<kScanBlocks, kThreads, 0, on>>>(unique_v, vocab_deg, vocab_off, gstate);
    scan_unique_v_pass2_kernel<<<1, kScanBlocks, 0, on>>>(gstate);
    scan_unique_v_pass3_kernel<<<kScanBlocks, kThreads, 0, on>>>(unique_v, vocab_off, vocab_cur, gstate);
    const int32_t sms = ayaka::cached_sm_count();
    const int32_t scatter_blocks = min(sms * 4, static_cast<int32_t>((max_pairs + kThreads - 1) / kThreads));
    scatter_grouped_pairs_kernel<<<max(1, scatter_blocks), kThreads, 0, on>>>(
        pairs_v, pairs_b, vocab_off, vocab_cur, grouped_b, gstate
    );

    // Step 4: Inverted Row-Grouped Stage-5 Verifier (reads each surviving W[v] ONCE per 8 queries!)
    const int32_t verify_blocks = max(1, sms * 4);
    verify_row_grouped_kernel<<<verify_blocks, kThreads, 0, on>>>(
        head, head_scales, head_zeros, hidden,
        unique_v, vocab_deg, vocab_off, vocab_cur, grouped_b,
        cand_keys, states, gstate,
        dim, top_k, weight_format, hidden_dtype, scale_dtype,
        group_size, zp_offset, global_scale, logit_softcap
    );

    // Step 5: Parallel 256-Thread Finalize + Per-Row Overflow Flags
    const int32_t cmp_dtype = (logit_softcap > 0.0f) ? AYAKA_DTYPE_FP32 : hidden_dtype;
    finalize_batched_kernel<<<batch, kThreads, 0, on>>>(
        cand_keys, states, overflow_flags, out_ids, out_vals, vocab, top_k, out_width, cmp_dtype
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}
