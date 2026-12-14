/*
 * Ayaka Wave P1 — 1-Launch Fused QKV Split + Optional Head QK-RMSNorm + RoPE + KV Cache Store.
 *
 * Collapses 7 separate kernel launches + 5 intermediate HBM round-trips per Transformer layer
 * (3x contiguous QKV splits, Q-RMSNorm, K-RMSNorm, RoPE, reshape_and_cache) into ONE single
 * CUDA-Graph-safe launch (saving 216 launches/step on Qwen3-8B).
 *
 * Supports:
 *   - BF16, FP16, FP32 compute dtypes
 *   - Optional head-wise Q/K RMSNorm (q_norm_w / k_norm_w nullable)
 *   - Optional RoPE (cos_sin_cache [max_pos, rotary_dim] FP32, NeoX or interleaved, partial RoPE)
 *   - Raw (BF16/FP16/FP32) or FP8 E4M3FN KV cache in NHD or HND layout
 *   - Negative slot_mapping[row] < 0 safely skipped (compatible with SealKV raw ring & padding!)
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

namespace {

constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;
constexpr int kMaxHeadDim = 256;

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    }
    return v;
}

__device__ __forceinline__ uint8_t to_fp8_e4m3_sat(float val) {
    __nv_fp8_e4m3 fp8_val(val);
    return *reinterpret_cast<const uint8_t*>(&fp8_val);
}

__global__ void fused_qkv_qknorm_rope_store_kernel(
    const void* __restrict__ qkv,
    const void* __restrict__ q_norm_w,
    const void* __restrict__ k_norm_w,
    const float* __restrict__ cos_sin_cache,
    const int64_t* __restrict__ positions,
    const int64_t* __restrict__ slot_mapping,
    void* __restrict__ q_out,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    int32_t num_rows,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t interleaved,
    int32_t block_size,
    int32_t layout,
    int32_t dtype,
    int32_t is_fp8_cache,
    float eps,
    float inv_k_scale,
    float inv_v_scale
) {
    __shared__ float smem[kWarpsPerBlock][kMaxHeadDim];

    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t total_heads = num_heads + 2 * num_kv_heads;
    const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_in_cta;
    const int64_t total_warps = static_cast<int64_t>(num_rows) * total_heads;
    if (global_warp >= total_warps) {
        return;
    }

    const int32_t row = static_cast<int32_t>(global_warp / total_heads);
    const int32_t h_idx = static_cast<int32_t>(global_warp % total_heads);
    const int64_t qkv_row_base = static_cast<int64_t>(row) * total_heads * head_dim;
    const int64_t src_base = qkv_row_base + static_cast<int64_t>(h_idx) * head_dim;

    // Fast path for V heads: skip if slot < 0, otherwise stream directly into v_cache
    if (h_idx >= num_heads + num_kv_heads) {
        const int64_t slot = slot_mapping[row];
        if (slot < 0) {
            return;
        }
        const int32_t kv_h = h_idx - num_heads - num_kv_heads;
        const int64_t blk_id = slot / block_size;
        const int64_t tok_off = slot % block_size;
        int64_t dst_base;
        if (layout == AYAKA_LAYOUT_NHD) {
            dst_base = ((blk_id * block_size + tok_off) * num_kv_heads + kv_h) * head_dim;
        } else {
            dst_base = ((blk_id * num_kv_heads + kv_h) * block_size + tok_off) * head_dim;
        }
        for (int d = lane; d < head_dim; d += 32) {
            float v = ayaka::load_as_f32(qkv, src_base + d, dtype);
            if (is_fp8_cache) {
                reinterpret_cast<uint8_t*>(v_cache)[dst_base + d] = to_fp8_e4m3_sat(v * inv_v_scale);
            } else {
                ayaka::store_from_f32(v_cache, dst_base + d, v, dtype);
            }
        }
        return;
    }

    const bool is_q = (h_idx < num_heads);
    const int64_t slot = is_q ? 0LL : slot_mapping[row];
    if (!is_q && slot < 0) {
        return;
    }

    // 1. Load Q or K head into per-warp SMEM and accumulate sum-of-squares for optional QK-norm
    float* buf = smem[warp_in_cta];
    float ss = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float val = ayaka::load_as_f32(qkv, src_base + d, dtype);
        buf[d] = val;
        ss = fmaf(val, val, ss);
    }

    // 2. Optional head-wise RMSNorm (Qwen3 / Gemma / etc.)
    const void* norm_w = is_q ? q_norm_w : k_norm_w;
    if (norm_w != nullptr) {
        float inv_rms = rsqrtf(warp_sum_f32(ss) / static_cast<float>(head_dim) + eps);
        for (int d = lane; d < head_dim; d += 32) {
            float w = ayaka::load_as_f32(norm_w, d, dtype);
            buf[d] = buf[d] * inv_rms * w;
        }
    }
    __syncwarp();

    // 3. Optional RoPE rotation in-place inside SMEM (NeoX or interleaved, supports partial RoPE)
    if (cos_sin_cache != nullptr && rotary_dim >= 2) {
        const int32_t half_rot = rotary_dim >> 1;
        const int64_t pos = positions[row];
        const float* cos_ptr = cos_sin_cache + pos * rotary_dim;
        const float* sin_ptr = cos_ptr + half_rot;
        for (int p = lane; p < half_rot; p += 32) {
            const float c = cos_ptr[p];
            const float s = sin_ptr[p];
            const int i0 = interleaved ? (p << 1) : p;
            const int i1 = interleaved ? ((p << 1) + 1) : (p + half_rot);
            const float x0 = buf[i0];
            const float x1 = buf[i1];
            buf[i0] = x0 * c - x1 * s;
            buf[i1] = x1 * c + x0 * s;
        }
    }
    __syncwarp();

    // 4. Write finalized Q to q_out, or finalized K directly into k_cache[slot]
    if (is_q) {
        const int64_t dst_base = (static_cast<int64_t>(row) * num_heads + h_idx) * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            ayaka::store_from_f32(q_out, dst_base + d, buf[d], dtype);
        }
    } else {
        const int32_t kv_h = h_idx - num_heads;
        const int64_t blk_id = slot / block_size;
        const int64_t tok_off = slot % block_size;
        int64_t dst_base;
        if (layout == AYAKA_LAYOUT_NHD) {
            dst_base = ((blk_id * block_size + tok_off) * num_kv_heads + kv_h) * head_dim;
        } else {
            dst_base = ((blk_id * num_kv_heads + kv_h) * block_size + tok_off) * head_dim;
        }
        for (int d = lane; d < head_dim; d += 32) {
            float val = buf[d];
            if (is_fp8_cache) {
                reinterpret_cast<uint8_t*>(k_cache)[dst_base + d] = to_fp8_e4m3_sat(val * inv_k_scale);
            } else {
                ayaka::store_from_f32(k_cache, dst_base + d, val, dtype);
            }
        }
    }
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_fused_qkv_qknorm_rope_store(
    const void* qkv,
    const void* q_norm_w,
    const void* k_norm_w,
    const float* cos_sin_cache,
    const int64_t* positions,
    const int64_t* slot_mapping,
    void* q_out,
    void* k_cache,
    void* v_cache,
    int32_t num_rows,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t interleaved,
    int32_t block_size,
    int32_t layout,
    int32_t dtype,
    int32_t is_fp8_cache,
    float eps,
    float k_scale,
    float v_scale,
    void* stream
) {
    if (num_rows <= 0) {
        return 0;
    }
    if (!qkv || !slot_mapping || !q_out || !k_cache || !v_cache) {
        return -1;
    }
    if (cos_sin_cache && !positions) {
        return -1;
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > kMaxHeadDim ||
        rotary_dim < 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0 || block_size <= 0) {
        return -2;
    }
    if (layout != AYAKA_LAYOUT_NHD && layout != AYAKA_LAYOUT_HND) {
        return -2;
    }
    const int64_t total_warps = static_cast<int64_t>(num_rows) * (num_heads + 2 * num_kv_heads);
    const int blocks = static_cast<int>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock);
    const float inv_k = (k_scale != 0.0f) ? (1.0f / k_scale) : 1.0f;
    const float inv_v = (v_scale != 0.0f) ? (1.0f / v_scale) : 1.0f;
    fused_qkv_qknorm_rope_store_kernel<<<blocks, kThreadsPerBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        qkv, q_norm_w, k_norm_w, cos_sin_cache, positions, slot_mapping,
        q_out, k_cache, v_cache,
        num_rows, num_heads, num_kv_heads, head_dim, rotary_dim, interleaved,
        block_size, layout, dtype, is_fp8_cache, eps, inv_k, inv_v
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // extern "C"
