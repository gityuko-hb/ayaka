/*
 * Native CUDA RelativeAttentionOps decode kernels for Inkling 2:
 *   1. ayaka_rel_attn_window_decode:
 *        in-place ring write + 4-warp vectorized FP32 online-softmax decode with
 *        learned relative position bias and per-query sinks over sliding-window ring.
 *   2. ayaka_rel_attn_paged_decode:
 *        Split-KV FlashDecoding (1-stage when num_splits == 1, 2-stage Split-KV +
 *        FP32 reduce when num_splits > 1) with block-inner coalesced vectorized loads
 *        and branchless 2-instruction FP8 E4M3FN decode over paged KV cache (NHD or HND,
 *        raw BF16/FP16/FP32 or FP8 E4M3FN) with learned relative bias (zero for dist >= extent)
 *        and per-query sinks.
 *
 *   3. ayaka_rel_attn_window_prefill:
 *        consecutive rows of one request over the ring and the keys of the step itself, then the ring write.
 *
 * Supports any head_dim in [1, 256], BF16/FP16/FP32, zero host sync, 100% CUDA-Graph safe.
 */

#include <float.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"

namespace {

constexpr int kRelWarps = 4;
constexpr int kMaxHeadDim = 256;
constexpr int kElemsPerLane = kMaxHeadDim / 32;  // 8

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Bit-exact branchless FP8 E4M3FN -> FP32 (including all 14 subnormals; NaN maps to NaN).
__device__ __forceinline__ float e4m3_fast_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    return __half2float(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3));
#else
    const uint32_t m = b & 0x7Fu;
    if (m == 0x7Fu) {
        return __uint_as_float(0x7FC00000u);
    }
    const uint16_t h_bits = static_cast<uint16_t>(((b & 0x80u) << 8) | (m << 7));
    return __half2float(__ushort_as_half(h_bits)) * 256.0f;
#endif
}

template <typename T>
__device__ __forceinline__ float4 load4_raw_f32(const T* ptr);

template <>
__device__ __forceinline__ float4 load4_raw_f32<__nv_bfloat16>(const __nv_bfloat16* ptr) {
    const uint2 u = *reinterpret_cast<const uint2*>(ptr);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

template <>
__device__ __forceinline__ float4 load4_raw_f32<__half>(const __half* ptr) {
    const uint2 u = *reinterpret_cast<const uint2*>(ptr);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

template <>
__device__ __forceinline__ float4 load4_raw_f32<float>(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

__device__ __forceinline__ float4 load4_fp8_f32(const uint8_t* ptr, float scale) {
    const uint32_t u = *reinterpret_cast<const uint32_t*>(ptr);
    return make_float4(
        e4m3_fast_f32(static_cast<uint8_t>(u & 0xFFu)) * scale,
        e4m3_fast_f32(static_cast<uint8_t>((u >> 8) & 0xFFu)) * scale,
        e4m3_fast_f32(static_cast<uint8_t>((u >> 16) & 0xFFu)) * scale,
        e4m3_fast_f32(static_cast<uint8_t>((u >> 24) & 0xFFu)) * scale
    );
}

// =========================================================================
// 1. Sliding-Window Relative Attention Decode (ring write + 4-warp attend)
// =========================================================================

template <typename T>
__global__ void rel_window_write_ring_kernel(
    const T* __restrict__ kv,
    T* __restrict__ ring,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    int32_t two_kv_heads,
    int32_t window,
    int32_t head_dim
) {
    const int32_t b = blockIdx.y;
    const int32_t h = blockIdx.x;
    const int32_t slot = slots[b];
    const int32_t pos = positions[b];
    int32_t entry = pos % window;
    if (entry < 0) {
        entry += window;
    }
    const T* src = kv + (static_cast<int64_t>(b) * two_kv_heads + h) * head_dim;
    T* dst = ring + ((static_cast<int64_t>(slot) * two_kv_heads + h) * window + entry) * head_dim;
    for (int32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = src[d];
    }
}

template <typename T, bool VEC4>
__global__ void rel_window_attend_decode_kernel(
    const T* __restrict__ q,
    const float* __restrict__ bias,
    const float* __restrict__ sinks,
    const T* __restrict__ ring,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    T* __restrict__ out,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t window,
    int32_t extent,
    int32_t head_dim,
    float scale
) {
    const int32_t b = blockIdx.y;
    const int32_t h = blockIdx.x;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;

    const int32_t slot = slots[b];
    const int32_t pos = positions[b];
    const int32_t kv_head = (h * num_kv_heads) / num_heads;
    const int32_t two_kv_heads = 2 * num_kv_heads;

    const T* q_ptr = q + (static_cast<int64_t>(b) * num_heads + h) * head_dim;
    const float* bias_ptr = bias + (static_cast<int64_t>(b) * num_heads + h) * extent;
    const T* k_ring = ring + (static_cast<int64_t>(slot) * two_kv_heads + kv_head) * window * head_dim;
    const T* v_ring = k_ring + static_cast<int64_t>(num_kv_heads) * window * head_dim;

    float q_reg[kElemsPerLane];
    float o_reg[kElemsPerLane];
    if constexpr (VEC4) {
        const int32_t d0 = lane * 4;
        const int32_t d1 = (lane + 32) * 4;
        float4 q0 = (d0 < head_dim) ? load4_raw_f32<T>(q_ptr + d0) : make_float4(0, 0, 0, 0);
        float4 q1 = (d1 < head_dim) ? load4_raw_f32<T>(q_ptr + d1) : make_float4(0, 0, 0, 0);
        q_reg[0] = q0.x; q_reg[1] = q0.y; q_reg[2] = q0.z; q_reg[3] = q0.w;
        q_reg[4] = q1.x; q_reg[5] = q1.y; q_reg[6] = q1.z; q_reg[7] = q1.w;
    } else {
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const int32_t d = lane + i * 32;
            q_reg[i] = (d < head_dim) ? ayaka::to_float<T>(q_ptr[d]) : 0.0f;
        }
    }
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        o_reg[i] = 0.0f;
    }

    float m_w = (warp == 0) ? sinks[static_cast<int64_t>(b) * num_heads + h] : -FLT_MAX;
    float l_w = (warp == 0) ? 1.0f : 0.0f;

    for (int32_t entry = warp; entry < window; entry += kRelWarps) {
        int32_t dist = (pos - entry) % window;
        if (dist < 0) {
            dist += window;
        }
        // Past the extent lie the spare entries: a draft row after this one, or a refused one.
        if (dist > pos || dist >= extent) {
            continue;
        }
        const T* k_ptr = k_ring + static_cast<int64_t>(entry) * head_dim;
        const T* v_ptr = v_ring + static_cast<int64_t>(entry) * head_dim;
        float dot = 0.0f;
        if constexpr (VEC4) {
            const int32_t d0 = lane * 4;
            const int32_t d1 = (lane + 32) * 4;
            if (d0 < head_dim) {
                const float4 k0 = load4_raw_f32<T>(k_ptr + d0);
                dot = fmaf(q_reg[0], k0.x, dot);
                dot = fmaf(q_reg[1], k0.y, dot);
                dot = fmaf(q_reg[2], k0.z, dot);
                dot = fmaf(q_reg[3], k0.w, dot);
            }
            if (d1 < head_dim) {
                const float4 k1 = load4_raw_f32<T>(k_ptr + d1);
                dot = fmaf(q_reg[4], k1.x, dot);
                dot = fmaf(q_reg[5], k1.y, dot);
                dot = fmaf(q_reg[6], k1.z, dot);
                dot = fmaf(q_reg[7], k1.w, dot);
            }
        } else {
#pragma unroll
            for (int i = 0; i < kElemsPerLane; ++i) {
                const int32_t d = lane + i * 32;
                if (d < head_dim) {
                    dot = fmaf(q_reg[i], ayaka::to_float<T>(k_ptr[d]), dot);
                }
            }
        }
        dot = warp_sum(dot);
        const float logit = fmaf(dot, scale, bias_ptr[dist]);

        float carry = 0.0f;
        float w = 1.0f;
        if (l_w == 0.0f) {
            m_w = logit;
            l_w = 1.0f;
        } else {
            const float new_m = fmaxf(m_w, logit);
            carry = expf(m_w - new_m);
            w = expf(logit - new_m);
            l_w = fmaf(l_w, carry, w);
            m_w = new_m;
        }

        if constexpr (VEC4) {
            const int32_t d0 = lane * 4;
            const int32_t d1 = (lane + 32) * 4;
            if (d0 < head_dim) {
                const float4 v0 = load4_raw_f32<T>(v_ptr + d0);
                o_reg[0] = fmaf(o_reg[0], carry, w * v0.x);
                o_reg[1] = fmaf(o_reg[1], carry, w * v0.y);
                o_reg[2] = fmaf(o_reg[2], carry, w * v0.z);
                o_reg[3] = fmaf(o_reg[3], carry, w * v0.w);
            }
            if (d1 < head_dim) {
                const float4 v1 = load4_raw_f32<T>(v_ptr + d1);
                o_reg[4] = fmaf(o_reg[4], carry, w * v1.x);
                o_reg[5] = fmaf(o_reg[5], carry, w * v1.y);
                o_reg[6] = fmaf(o_reg[6], carry, w * v1.z);
                o_reg[7] = fmaf(o_reg[7], carry, w * v1.w);
            }
        } else {
#pragma unroll
            for (int i = 0; i < kElemsPerLane; ++i) {
                const int32_t d = lane + i * 32;
                if (d < head_dim) {
                    o_reg[i] = fmaf(o_reg[i], carry, w * ayaka::to_float<T>(v_ptr[d]));
                }
            }
        }
    }

    __shared__ float smem_m[kRelWarps];
    __shared__ float smem_l[kRelWarps];
    __shared__ float smem_o[kRelWarps][kMaxHeadDim];

    if (lane == 0) {
        smem_m[warp] = m_w;
        smem_l[warp] = l_w;
    }
    if constexpr (VEC4) {
        const int32_t d0 = lane * 4;
        const int32_t d1 = (lane + 32) * 4;
        if (d0 < head_dim) {
            smem_o[warp][d0 + 0] = o_reg[0];
            smem_o[warp][d0 + 1] = o_reg[1];
            smem_o[warp][d0 + 2] = o_reg[2];
            smem_o[warp][d0 + 3] = o_reg[3];
        }
        if (d1 < head_dim) {
            smem_o[warp][d1 + 0] = o_reg[4];
            smem_o[warp][d1 + 1] = o_reg[5];
            smem_o[warp][d1 + 2] = o_reg[6];
            smem_o[warp][d1 + 3] = o_reg[7];
        }
    } else {
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const int32_t d = lane + i * 32;
            if (d < head_dim) {
                smem_o[warp][d] = o_reg[i];
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        float m_tot = smem_m[0];
#pragma unroll
        for (int w = 1; w < kRelWarps; ++w) {
            if (smem_l[w] > 0.0f) {
                m_tot = fmaxf(m_tot, smem_m[w]);
            }
        }
        float l_tot = 0.0f;
        float alpha[kRelWarps];
#pragma unroll
        for (int w = 0; w < kRelWarps; ++w) {
            if (smem_l[w] > 0.0f) {
                alpha[w] = expf(smem_m[w] - m_tot);
                l_tot = fmaf(smem_l[w], alpha[w], l_tot);
            } else {
                alpha[w] = 0.0f;
            }
        }
        const float inv_l = 1.0f / l_tot;
        T* out_ptr = out + (static_cast<int64_t>(b) * num_heads + h) * head_dim;
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const int32_t d = lane + i * 32;
            if (d < head_dim) {
                float acc = 0.0f;
#pragma unroll
                for (int w = 0; w < kRelWarps; ++w) {
                    if (alpha[w] != 0.0f) {
                        acc = fmaf(smem_o[w][d], alpha[w], acc);
                    }
                }
                out_ptr[d] = ayaka::from_float<T>(acc * inv_l);
            }
        }
    }
}

// =========================================================================
// 1b. Sliding-Window Relative Attention Prefill (many rows of one request)
// =========================================================================

constexpr int kPrefillWarps = 8;

// The part of a vector one lane holds: four consecutive elements per register group, or every 32nd element.
template <typename T, bool VEC4, int REGS>
__device__ __forceinline__ void load_lane(const T* ptr, int32_t lane, int32_t head_dim, float (&r)[REGS]) {
    if constexpr (VEC4) {
#pragma unroll
        for (int g = 0; g < REGS / 4; ++g) {
            const int32_t d = (lane + g * 32) * 4;
            const float4 v = d < head_dim ? load4_raw_f32<T>(ptr + d) : make_float4(0, 0, 0, 0);
            r[4 * g] = v.x; r[4 * g + 1] = v.y; r[4 * g + 2] = v.z; r[4 * g + 3] = v.w;
        }
    } else {
#pragma unroll
        for (int i = 0; i < REGS; ++i) {
            const int32_t d = lane + i * 32;
            r[i] = d < head_dim ? ayaka::to_float<T>(ptr[d]) : 0.0f;
        }
    }
}

// A warp takes one (row, head) and walks its keys, oldest first. The warps of a block have the same KV head and
// neighbouring rows, so they walk nearly the same keys and find them in L1.
template <typename T, bool VEC4, int REGS>
__global__ void rel_window_attend_prefill_kernel(
    const T* __restrict__ q,
    const T* __restrict__ kv,
    const float* __restrict__ bias,
    const float* __restrict__ sinks,
    const T* __restrict__ ring,
    T* __restrict__ out,
    int32_t rows,
    int32_t start,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t entries,
    int32_t extent,
    int32_t head_dim,
    float scale
) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t group = num_heads / num_kv_heads;
    const int32_t kv_head = blockIdx.x;
    const int32_t query = blockIdx.y * kPrefillWarps + (threadIdx.x >> 5);
    if (query >= rows * group) {
        return;
    }
    const int32_t row = query / group;
    const int32_t at = row * num_heads + kv_head * group + query % group;
    const int32_t position = start + row;
    const float* bias_row = bias + static_cast<int64_t>(at) * extent;
    const T* old_keys = ring + static_cast<int64_t>(kv_head) * entries * head_dim;
    const T* old_values = old_keys + static_cast<int64_t>(num_kv_heads) * entries * head_dim;
    const T* new_keys = kv + static_cast<int64_t>(kv_head) * head_dim;
    const T* new_values = new_keys + static_cast<int64_t>(num_kv_heads) * head_dim;
    const int64_t new_stride = 2 * static_cast<int64_t>(num_kv_heads) * head_dim;

    float query_regs[REGS];
    load_lane<T, VEC4>(q + static_cast<int64_t>(at) * head_dim, lane, head_dim, query_regs);
#pragma unroll
    for (int i = 0; i < REGS; ++i) {
        query_regs[i] *= scale;
    }
    float acc[REGS] = {};
    float top = sinks[at];  // the sink is the first key: weight 1, value zero
    float total = 1.0f;
    const int32_t oldest = max(0, position - extent + 1);
    for (int32_t p = oldest; p <= position; ++p) {
        const bool old = p < start;
        const int64_t offset = old ? static_cast<int64_t>(p % entries) * head_dim
                                   : static_cast<int64_t>(p - start) * new_stride;
        float key[REGS];
        load_lane<T, VEC4>((old ? old_keys : new_keys) + offset, lane, head_dim, key);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < REGS; ++i) {
            dot = fmaf(query_regs[i], key[i], dot);
        }
        const float logit = warp_sum(dot) + bias_row[position - p];
        const float new_top = fmaxf(top, logit);
        const float carry = expf(top - new_top);
        const float weight = expf(logit - new_top);
        top = new_top;
        total = fmaf(total, carry, weight);
        float value[REGS];
        load_lane<T, VEC4>((old ? old_values : new_values) + offset, lane, head_dim, value);
#pragma unroll
        for (int i = 0; i < REGS; ++i) {
            acc[i] = fmaf(acc[i], carry, weight * value[i]);
        }
    }
    const float inverse = 1.0f / total;
    T* target = out + static_cast<int64_t>(at) * head_dim;
#pragma unroll
    for (int i = 0; i < REGS; ++i) {
        const int32_t d = VEC4 ? (lane + (i >> 2) * 32) * 4 + (i & 3) : lane + i * 32;
        if (d < head_dim) {
            target[d] = ayaka::from_float<T>(acc[i] * inverse);
        }
    }
}

// The last min(rows, entries) rows of a step, at their positions.
template <typename T>
__global__ void rel_window_append_ring_kernel(
    const T* __restrict__ kv,
    T* __restrict__ ring,
    int32_t rows,
    int32_t start,
    int32_t two_kv_heads,
    int32_t entries,
    int32_t head_dim
) {
    const int32_t row = rows - 1 - static_cast<int32_t>(blockIdx.y);
    const int32_t h = blockIdx.x;
    const T* src = kv + (static_cast<int64_t>(row) * two_kv_heads + h) * head_dim;
    T* dst = ring + (static_cast<int64_t>(h) * entries + (start + row) % entries) * head_dim;
    for (int32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = src[d];
    }
}

template <typename T, bool VEC4, int REGS>
void launch_rel_window_attend_prefill(
    const T* q, const T* kv, const float* bias, const float* sinks, const T* ring, T* out, int32_t rows,
    int32_t start, int32_t num_heads, int32_t num_kv_heads, int32_t entries, int32_t extent, int32_t head_dim,
    float scale, cudaStream_t st
) {
    const int32_t queries = rows * (num_heads / num_kv_heads);
    const dim3 grid(num_kv_heads, (queries + kPrefillWarps - 1) / kPrefillWarps);
    rel_window_attend_prefill_kernel<T, VEC4, REGS><<<grid, kPrefillWarps * 32, 0, st>>>(
        q, kv, bias, sinks, ring, out, rows, start, num_heads, num_kv_heads, entries, extent, head_dim, scale
    );
}

template <typename T>
int32_t launch_rel_window_prefill(
    const void* q_ptr, const void* kv_ptr, const float* bias, const float* sinks, void* ring_ptr, void* out_ptr,
    int32_t slot, int32_t rows, int32_t start, int32_t num_heads, int32_t num_kv_heads, int32_t entries,
    int32_t extent, int32_t head_dim, float scale, cudaStream_t st
) {
    const T* q = static_cast<const T*>(q_ptr);
    const T* kv = static_cast<const T*>(kv_ptr);
    T* out = static_cast<T*>(out_ptr);
    T* ring = static_cast<T*>(ring_ptr) + static_cast<int64_t>(slot) * 2 * num_kv_heads * entries * head_dim;
    const auto aligned = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    const bool vec4 = head_dim % 4 == 0 && aligned(q) && aligned(kv) && aligned(ring);
    const auto attend = vec4 ? (head_dim <= 128 ? launch_rel_window_attend_prefill<T, true, 4>
                                                : launch_rel_window_attend_prefill<T, true, 8>)
                             : launch_rel_window_attend_prefill<T, false, 8>;
    attend(
        q, kv, bias, sinks, ring, out, rows, start, num_heads, num_kv_heads, entries, extent, head_dim, scale, st
    );
    rel_window_append_ring_kernel<T><<<dim3(2 * num_kv_heads, rows < entries ? rows : entries), 64, 0, st>>>(
        kv, ring, rows, start, 2 * num_kv_heads, entries, head_dim
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

// =========================================================================
// 2. Full Paged Relative Attention Decode (Split-KV + block-coalesced VEC4)
// =========================================================================

template <typename T, bool IS_FP8, int LAYOUT, bool VEC4, bool SPLIT_KV>
__global__ void rel_paged_attend_decode_kernel(
    const T* __restrict__ q,
    const float* __restrict__ bias,
    const float* __restrict__ sinks,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ kv_lengths,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    T* __restrict__ out,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t extent,
    float scale,
    float k_scale,
    float v_scale
) {
    const int32_t h = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t split = SPLIT_KV ? blockIdx.z : 0;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;

    const int32_t kv_len = kv_lengths[b];
    const int32_t max_len = max_blocks * block_size;
    const int32_t eff_len = (kv_len < max_len) ? kv_len : max_len;
    const int32_t total_blks = (eff_len + block_size - 1) / block_size;
    const int32_t blk_start = SPLIT_KV ? ((total_blks * split) / num_splits) : 0;
    const int32_t blk_end = SPLIT_KV ? ((total_blks * (split + 1)) / num_splits) : total_blks;

    if constexpr (SPLIT_KV) {
        if (blk_start >= blk_end) {
            if (threadIdx.x == 0) {
                const int64_t bh_s = (static_cast<int64_t>(b) * num_heads + h) * num_splits + split;
                partial_m[bh_s] = -FLT_MAX;
                partial_l[bh_s] = 0.0f;
            }
            return;
        }
    }

    const int32_t kv_head = (h * num_kv_heads) / num_heads;
    const T* q_ptr = q + (static_cast<int64_t>(b) * num_heads + h) * head_dim;
    const float* bias_ptr =
        (extent > 0) ? (bias + (static_cast<int64_t>(b) * num_heads + h) * extent) : nullptr;
    const int32_t* bt_row = block_table + static_cast<int64_t>(b) * max_blocks;

    float q_reg[kElemsPerLane];
    float o_reg[kElemsPerLane];
    if constexpr (VEC4) {
        const int32_t d0 = lane * 4;
        const int32_t d1 = (lane + 32) * 4;
        float4 q0 = (d0 < head_dim) ? load4_raw_f32<T>(q_ptr + d0) : make_float4(0, 0, 0, 0);
        float4 q1 = (d1 < head_dim) ? load4_raw_f32<T>(q_ptr + d1) : make_float4(0, 0, 0, 0);
        q_reg[0] = q0.x; q_reg[1] = q0.y; q_reg[2] = q0.z; q_reg[3] = q0.w;
        q_reg[4] = q1.x; q_reg[5] = q1.y; q_reg[6] = q1.z; q_reg[7] = q1.w;
    } else {
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const int32_t d = lane + i * 32;
            q_reg[i] = (d < head_dim) ? ayaka::to_float<T>(q_ptr[d]) : 0.0f;
        }
    }
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        o_reg[i] = 0.0f;
    }

    // In non-split mode, warp 0 seeds the sink directly; in Split-KV mode, stage 2 seeds the sink.
    float m_w = (!SPLIT_KV && warp == 0) ? sinks[static_cast<int64_t>(b) * num_heads + h] : -FLT_MAX;
    float l_w = (!SPLIT_KV && warp == 0) ? 1.0f : 0.0f;

    const T* k_raw = reinterpret_cast<const T*>(k_cache);
    const T* v_raw = reinterpret_cast<const T*>(v_cache);
    const uint8_t* k_fp8 = reinterpret_cast<const uint8_t*>(k_cache);
    const uint8_t* v_fp8 = reinterpret_cast<const uint8_t*>(v_cache);

    const int64_t nhd_tok_stride = static_cast<int64_t>(num_kv_heads) * head_dim;

    for (int32_t blk_idx = blk_start + warp; blk_idx < blk_end; blk_idx += kRelWarps) {
        const int32_t phys = bt_row[blk_idx];
        const int32_t t0 = blk_idx * block_size;
        const int32_t n_toks = ((eff_len - t0) < block_size) ? (eff_len - t0) : block_size;

        int64_t blk_base;
        int64_t tok_stride;
        if constexpr (LAYOUT == AYAKA_LAYOUT_NHD) {
            blk_base = (static_cast<int64_t>(phys) * block_size * num_kv_heads + kv_head) * head_dim;
            tok_stride = nhd_tok_stride;
        } else {
            blk_base = (static_cast<int64_t>(phys) * num_kv_heads + kv_head) * block_size * head_dim;
            tok_stride = head_dim;
        }

        for (int32_t off = 0; off < n_toks; ++off) {
            const int64_t base = blk_base + static_cast<int64_t>(off) * tok_stride;
            float dot = 0.0f;
            if constexpr (VEC4) {
                const int32_t d0 = lane * 4;
                const int32_t d1 = (lane + 32) * 4;
                if (d0 < head_dim) {
                    const float4 k0 = IS_FP8
                        ? load4_fp8_f32(k_fp8 + base + d0, k_scale)
                        : load4_raw_f32<T>(k_raw + base + d0);
                    dot = fmaf(q_reg[0], k0.x, dot);
                    dot = fmaf(q_reg[1], k0.y, dot);
                    dot = fmaf(q_reg[2], k0.z, dot);
                    dot = fmaf(q_reg[3], k0.w, dot);
                }
                if (d1 < head_dim) {
                    const float4 k1 = IS_FP8
                        ? load4_fp8_f32(k_fp8 + base + d1, k_scale)
                        : load4_raw_f32<T>(k_raw + base + d1);
                    dot = fmaf(q_reg[4], k1.x, dot);
                    dot = fmaf(q_reg[5], k1.y, dot);
                    dot = fmaf(q_reg[6], k1.z, dot);
                    dot = fmaf(q_reg[7], k1.w, dot);
                }
            } else {
#pragma unroll
                for (int i = 0; i < kElemsPerLane; ++i) {
                    const int32_t d = lane + i * 32;
                    if (d < head_dim) {
                        const float kv_val = IS_FP8
                            ? (e4m3_fast_f32(k_fp8[base + d]) * k_scale)
                            : ayaka::to_float<T>(k_raw[base + d]);
                        dot = fmaf(q_reg[i], kv_val, dot);
                    }
                }
            }
            dot = warp_sum(dot);
            const int32_t dist = eff_len - 1 - (t0 + off);
            const float rel_b = (dist < extent && bias_ptr != nullptr) ? bias_ptr[dist] : 0.0f;
            const float logit = fmaf(dot, scale, rel_b);

            float carry = 0.0f;
            float w = 1.0f;
            if (l_w == 0.0f) {
                m_w = logit;
                l_w = 1.0f;
            } else {
                const float new_m = fmaxf(m_w, logit);
                carry = expf(m_w - new_m);
                w = expf(logit - new_m);
                l_w = fmaf(l_w, carry, w);
                m_w = new_m;
            }

            if constexpr (VEC4) {
                const int32_t d0 = lane * 4;
                const int32_t d1 = (lane + 32) * 4;
                if (d0 < head_dim) {
                    const float4 v0 = IS_FP8
                        ? load4_fp8_f32(v_fp8 + base + d0, v_scale)
                        : load4_raw_f32<T>(v_raw + base + d0);
                    o_reg[0] = fmaf(o_reg[0], carry, w * v0.x);
                    o_reg[1] = fmaf(o_reg[1], carry, w * v0.y);
                    o_reg[2] = fmaf(o_reg[2], carry, w * v0.z);
                    o_reg[3] = fmaf(o_reg[3], carry, w * v0.w);
                }
                if (d1 < head_dim) {
                    const float4 v1 = IS_FP8
                        ? load4_fp8_f32(v_fp8 + base + d1, v_scale)
                        : load4_raw_f32<T>(v_raw + base + d1);
                    o_reg[4] = fmaf(o_reg[4], carry, w * v1.x);
                    o_reg[5] = fmaf(o_reg[5], carry, w * v1.y);
                    o_reg[6] = fmaf(o_reg[6], carry, w * v1.z);
                    o_reg[7] = fmaf(o_reg[7], carry, w * v1.w);
                }
            } else {
#pragma unroll
                for (int i = 0; i < kElemsPerLane; ++i) {
                    const int32_t d = lane + i * 32;
                    if (d < head_dim) {
                        const float vv = IS_FP8
                            ? (e4m3_fast_f32(v_fp8[base + d]) * v_scale)
                            : ayaka::to_float<T>(v_raw[base + d]);
                        o_reg[i] = fmaf(o_reg[i], carry, w * vv);
                    }
                }
            }
        }
    }

    __shared__ float smem_m[kRelWarps];
    __shared__ float smem_l[kRelWarps];
    __shared__ float smem_o[kRelWarps][kMaxHeadDim];

    if (lane == 0) {
        smem_m[warp] = m_w;
        smem_l[warp] = l_w;
    }
    if constexpr (VEC4) {
        const int32_t d0 = lane * 4;
        const int32_t d1 = (lane + 32) * 4;
        if (d0 < head_dim) {
            smem_o[warp][d0 + 0] = o_reg[0];
            smem_o[warp][d0 + 1] = o_reg[1];
            smem_o[warp][d0 + 2] = o_reg[2];
            smem_o[warp][d0 + 3] = o_reg[3];
        }
        if (d1 < head_dim) {
            smem_o[warp][d1 + 0] = o_reg[4];
            smem_o[warp][d1 + 1] = o_reg[5];
            smem_o[warp][d1 + 2] = o_reg[6];
            smem_o[warp][d1 + 3] = o_reg[7];
        }
    } else {
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const int32_t d = lane + i * 32;
            if (d < head_dim) {
                smem_o[warp][d] = o_reg[i];
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        float m_tot = -FLT_MAX;
        bool any = false;
#pragma unroll
        for (int w = 0; w < kRelWarps; ++w) {
            if (smem_l[w] > 0.0f) {
                m_tot = any ? fmaxf(m_tot, smem_m[w]) : smem_m[w];
                any = true;
            }
        }
        if constexpr (SPLIT_KV) {
            const int64_t bh_s = (static_cast<int64_t>(b) * num_heads + h) * num_splits + split;
            if (!any) {
                if (lane == 0) {
                    partial_m[bh_s] = -FLT_MAX;
                    partial_l[bh_s] = 0.0f;
                }
                return;
            }
            float l_tot = 0.0f;
            float alpha[kRelWarps];
#pragma unroll
            for (int w = 0; w < kRelWarps; ++w) {
                if (smem_l[w] > 0.0f) {
                    alpha[w] = expf(smem_m[w] - m_tot);
                    l_tot = fmaf(smem_l[w], alpha[w], l_tot);
                } else {
                    alpha[w] = 0.0f;
                }
            }
            if (lane == 0) {
                partial_m[bh_s] = m_tot;
                partial_l[bh_s] = l_tot;
            }
            float* po_ptr = partial_o + bh_s * head_dim;
#pragma unroll
            for (int i = 0; i < kElemsPerLane; ++i) {
                const int32_t d = lane + i * 32;
                if (d < head_dim) {
                    float acc = 0.0f;
#pragma unroll
                    for (int w = 0; w < kRelWarps; ++w) {
                        if (alpha[w] != 0.0f) {
                            acc = fmaf(smem_o[w][d], alpha[w], acc);
                        }
                    }
                    po_ptr[d] = acc;
                }
            }
        } else {
            float l_tot = 0.0f;
            float alpha[kRelWarps];
#pragma unroll
            for (int w = 0; w < kRelWarps; ++w) {
                if (smem_l[w] > 0.0f) {
                    alpha[w] = expf(smem_m[w] - m_tot);
                    l_tot = fmaf(smem_l[w], alpha[w], l_tot);
                } else {
                    alpha[w] = 0.0f;
                }
            }
            const float inv_l = 1.0f / l_tot;
            T* out_ptr = out + (static_cast<int64_t>(b) * num_heads + h) * head_dim;
#pragma unroll
            for (int i = 0; i < kElemsPerLane; ++i) {
                const int32_t d = lane + i * 32;
                if (d < head_dim) {
                    float acc = 0.0f;
#pragma unroll
                    for (int w = 0; w < kRelWarps; ++w) {
                        if (alpha[w] != 0.0f) {
                            acc = fmaf(smem_o[w][d], alpha[w], acc);
                        }
                    }
                    out_ptr[d] = ayaka::from_float<T>(acc * inv_l);
                }
            }
        }
    }
}

template <typename T>
__global__ void rel_paged_splitkv_reduce_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ sinks,
    T* __restrict__ out,
    int32_t num_heads,
    int32_t head_dim,
    int32_t num_splits
) {
    const int32_t h = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t lane = threadIdx.x;
    const int64_t bh = static_cast<int64_t>(b) * num_heads + h;
    const int64_t base_s = bh * num_splits;

    float m_tot = sinks[bh];
    for (int32_t s = 0; s < num_splits; ++s) {
        if (partial_l[base_s + s] > 0.0f) {
            m_tot = fmaxf(m_tot, partial_m[base_s + s]);
        }
    }
    float l_tot = expf(sinks[bh] - m_tot);
    float o_acc[kElemsPerLane];
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        o_acc[i] = 0.0f;
    }
    for (int32_t s = 0; s < num_splits; ++s) {
        const float ls = partial_l[base_s + s];
        if (ls <= 0.0f) {
            continue;
        }
        const float alpha = expf(partial_m[base_s + s] - m_tot);
        l_tot = fmaf(ls, alpha, l_tot);
        const float* po_ptr = partial_o + (base_s + s) * head_dim;
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const int32_t d = lane + i * 32;
            if (d < head_dim) {
                o_acc[i] = fmaf(po_ptr[d], alpha, o_acc[i]);
            }
        }
    }
    const float inv_l = 1.0f / l_tot;
    T* out_ptr = out + bh * head_dim;
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        const int32_t d = lane + i * 32;
        if (d < head_dim) {
            out_ptr[d] = ayaka::from_float<T>(o_acc[i] * inv_l);
        }
    }
}

template <typename T>
int32_t launch_rel_window_decode(
    const void* q,
    const void* kv,
    const float* bias,
    const float* sinks,
    void* ring,
    const int32_t* slots,
    const int32_t* positions,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t window,
    int32_t extent,
    int32_t head_dim,
    float scale,
    cudaStream_t st
) {
    const int32_t write_threads = (head_dim <= 64) ? 64 : ((head_dim <= 128) ? 128 : 256);
    rel_window_write_ring_kernel<T><<<dim3(2 * num_kv_heads, batch), write_threads, 0, st>>>(
        reinterpret_cast<const T*>(kv),
        reinterpret_cast<T*>(ring),
        slots,
        positions,
        2 * num_kv_heads,
        window,
        head_dim
    );
    const bool use_vec4 = (head_dim % 4 == 0)
        && ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(ring) & 15u) == 0u);
    if (use_vec4) {
        rel_window_attend_decode_kernel<T, true><<<dim3(num_heads, batch), kRelWarps * 32, 0, st>>>(
            reinterpret_cast<const T*>(q), bias, sinks, reinterpret_cast<const T*>(ring),
            slots, positions, reinterpret_cast<T*>(out),
            num_heads, num_kv_heads, window, extent, head_dim, scale
        );
    } else {
        rel_window_attend_decode_kernel<T, false><<<dim3(num_heads, batch), kRelWarps * 32, 0, st>>>(
            reinterpret_cast<const T*>(q), bias, sinks, reinterpret_cast<const T*>(ring),
            slots, positions, reinterpret_cast<T*>(out),
            num_heads, num_kv_heads, window, extent, head_dim, scale
        );
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

template <typename T, bool IS_FP8, int LAYOUT, bool VEC4>
void dispatch_rel_paged_split(
    const void* q,
    const float* bias,
    const float* sinks,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t extent,
    float scale,
    float k_scale,
    float v_scale,
    cudaStream_t st
) {
    if (num_splits > 1) {
        rel_paged_attend_decode_kernel<T, IS_FP8, LAYOUT, VEC4, true>
            <<<dim3(num_heads, batch, num_splits), kRelWarps * 32, 0, st>>>(
                reinterpret_cast<const T*>(q), bias, sinks, k_cache, v_cache,
                block_table, kv_lengths, partial_o, partial_m, partial_l,
                reinterpret_cast<T*>(out),
                num_heads, num_kv_heads, head_dim, block_size, max_blocks, num_splits,
                extent, scale, k_scale, v_scale
            );
        rel_paged_splitkv_reduce_kernel<T><<<dim3(num_heads, batch), 32, 0, st>>>(
            partial_o, partial_m, partial_l, sinks, reinterpret_cast<T*>(out),
            num_heads, head_dim, num_splits
        );
    } else {
        rel_paged_attend_decode_kernel<T, IS_FP8, LAYOUT, VEC4, false>
            <<<dim3(num_heads, batch), kRelWarps * 32, 0, st>>>(
                reinterpret_cast<const T*>(q), bias, sinks, k_cache, v_cache,
                block_table, kv_lengths, partial_o, partial_m, partial_l,
                reinterpret_cast<T*>(out),
                num_heads, num_kv_heads, head_dim, block_size, max_blocks, 1,
                extent, scale, k_scale, v_scale
            );
    }
}

template <typename T>
int32_t launch_rel_paged_decode(
    const void* q,
    const float* bias,
    const float* sinks,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t extent,
    int32_t layout,
    int32_t is_fp8_cache,
    float scale,
    float k_scale,
    float v_scale,
    cudaStream_t st
) {
    const bool use_vec4 = (head_dim % 4 == 0)
        && ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(k_cache) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(v_cache) & 15u) == 0u);

#define DISPATCH_RP(FP8_B, LAY_V, VEC_B)                                                     \
    dispatch_rel_paged_split<T, FP8_B, LAY_V, VEC_B>(                                        \
        q, bias, sinks, k_cache, v_cache, block_table, kv_lengths,                           \
        partial_o, partial_m, partial_l, out, batch, num_heads, num_kv_heads, head_dim,      \
        block_size, max_blocks, num_splits, extent, scale, k_scale, v_scale, st              \
    )

    if (is_fp8_cache) {
        if (layout == AYAKA_LAYOUT_NHD) {
            if (use_vec4) { DISPATCH_RP(true, AYAKA_LAYOUT_NHD, true); }
            else          { DISPATCH_RP(true, AYAKA_LAYOUT_NHD, false); }
        } else {
            if (use_vec4) { DISPATCH_RP(true, AYAKA_LAYOUT_HND, true); }
            else          { DISPATCH_RP(true, AYAKA_LAYOUT_HND, false); }
        }
    } else {
        if (layout == AYAKA_LAYOUT_NHD) {
            if (use_vec4) { DISPATCH_RP(false, AYAKA_LAYOUT_NHD, true); }
            else          { DISPATCH_RP(false, AYAKA_LAYOUT_NHD, false); }
        } else {
            if (use_vec4) { DISPATCH_RP(false, AYAKA_LAYOUT_HND, true); }
            else          { DISPATCH_RP(false, AYAKA_LAYOUT_HND, false); }
        }
    }
#undef DISPATCH_RP
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_rel_attn_ring_decode(
    const void* q,
    const void* kv,
    const float* bias,
    const float* sinks,
    void* ring,
    const int32_t* slots,
    const int32_t* positions,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t window,
    int32_t extent,
    int32_t head_dim,
    int32_t dtype_code,
    float scale,
    void* stream
) {
    if (batch == 0) return 0;
    if (!q || !kv || !bias || !sinks || !ring || !slots || !positions || !out ||
        batch < 0 || num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0 ||
        extent <= 0 || window < extent || head_dim <= 0) {
        return -1;
    }
    if (head_dim > kMaxHeadDim) {
        return -2;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == AYAKA_DTYPE_BF16) {
        return launch_rel_window_decode<__nv_bfloat16>(
            q, kv, bias, sinks, ring, slots, positions, out,
            batch, num_heads, num_kv_heads, window, extent, head_dim, scale, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP16) {
        return launch_rel_window_decode<__half>(
            q, kv, bias, sinks, ring, slots, positions, out,
            batch, num_heads, num_kv_heads, window, extent, head_dim, scale, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP32) {
        return launch_rel_window_decode<float>(
            q, kv, bias, sinks, ring, slots, positions, out,
            batch, num_heads, num_kv_heads, window, extent, head_dim, scale, st
        );
    }
    return -2;
}

AYAKA_API int32_t ayaka_rel_attn_window_decode(
    const void* q,
    const void* kv,
    const float* bias,
    const float* sinks,
    void* ring,
    const int32_t* slots,
    const int32_t* positions,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t window,
    int32_t head_dim,
    int32_t dtype_code,
    float scale,
    void* stream
) {
    return ayaka_rel_attn_ring_decode(
        q, kv, bias, sinks, ring, slots, positions, out, batch, num_heads, num_kv_heads, window,
        window, head_dim, dtype_code, scale, stream
    );
}

AYAKA_API int32_t ayaka_rel_attn_window_prefill(
    const void* q,
    const void* kv,
    const float* bias,
    const float* sinks,
    void* ring,
    void* out,
    int32_t slot,
    int32_t rows,
    int32_t start,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t entries,
    int32_t extent,
    int32_t head_dim,
    int32_t dtype_code,
    float scale,
    void* stream
) {
    if (!q || !kv || !bias || !sinks || !ring || !out || slot < 0 || rows <= 0 || start < 0 || num_heads <= 0 ||
        num_kv_heads <= 0 || num_heads % num_kv_heads != 0 || extent <= 0 || entries < extent || head_dim <= 0 ||
        start > INT32_MAX - rows ||
        static_cast<int64_t>(rows) * (num_heads / num_kv_heads) > static_cast<int64_t>(65535) * kPrefillWarps) {
        return -1;
    }
    if (head_dim > kMaxHeadDim) {
        return -2;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    switch (dtype_code) {
        case AYAKA_DTYPE_BF16:
            return launch_rel_window_prefill<__nv_bfloat16>(
                q, kv, bias, sinks, ring, out, slot, rows, start, num_heads, num_kv_heads, entries, extent, head_dim,
                scale, st);
        case AYAKA_DTYPE_FP16:
            return launch_rel_window_prefill<__half>(
                q, kv, bias, sinks, ring, out, slot, rows, start, num_heads, num_kv_heads, entries, extent, head_dim,
                scale, st);
        case AYAKA_DTYPE_FP32:
            return launch_rel_window_prefill<float>(
                q, kv, bias, sinks, ring, out, slot, rows, start, num_heads, num_kv_heads, entries, extent, head_dim,
                scale, st);
        default:
            return -2;
    }
}

AYAKA_API int32_t ayaka_rel_attn_paged_decode(
    const void* q,
    const float* bias,
    const float* sinks,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t extent,
    int32_t layout,
    int32_t dtype_code,
    int32_t is_fp8_cache,
    float scale,
    float k_scale,
    float v_scale,
    void* stream
) {
    if (batch == 0) return 0;
    if (!q || !sinks || !k_cache || !v_cache || !block_table || !kv_lengths || !out ||
        (extent > 0 && !bias) ||
        (num_splits > 1 && (!partial_o || !partial_m || !partial_l)) ||
        batch < 0 || num_heads <= 0 || num_kv_heads <= 0 ||
        (num_heads % num_kv_heads) != 0 || head_dim <= 0 || block_size <= 0 ||
        max_blocks < 0 || num_splits <= 0 || extent < 0 ||
        (layout != AYAKA_LAYOUT_NHD && layout != AYAKA_LAYOUT_HND)) {
        return -1;
    }
    if (head_dim > kMaxHeadDim) {
        return -2;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == AYAKA_DTYPE_BF16) {
        return launch_rel_paged_decode<__nv_bfloat16>(
            q, bias, sinks, k_cache, v_cache, block_table, kv_lengths,
            partial_o, partial_m, partial_l, out,
            batch, num_heads, num_kv_heads, head_dim, block_size, max_blocks, num_splits, extent,
            layout, is_fp8_cache, scale, k_scale, v_scale, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP16) {
        return launch_rel_paged_decode<__half>(
            q, bias, sinks, k_cache, v_cache, block_table, kv_lengths,
            partial_o, partial_m, partial_l, out,
            batch, num_heads, num_kv_heads, head_dim, block_size, max_blocks, num_splits, extent,
            layout, is_fp8_cache, scale, k_scale, v_scale, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP32) {
        return launch_rel_paged_decode<float>(
            q, bias, sinks, k_cache, v_cache, block_table, kv_lengths,
            partial_o, partial_m, partial_l, out,
            batch, num_heads, num_kv_heads, head_dim, block_size, max_blocks, num_splits, extent,
            layout, is_fp8_cache, scale, k_scale, v_scale, st
        );
    }
    return -2;
}

}  // extern "C"
