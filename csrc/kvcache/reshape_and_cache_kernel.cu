#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

namespace {

constexpr float kFp8Max = 448.0f;

template <int LAYOUT, bool IS_FP8>
__global__ void reshape_and_cache_kernel(
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    const int64_t* __restrict__ slot_mapping,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t dtype,
    float inv_k_scale,
    float inv_v_scale
) {
    int token_idx = blockIdx.x;
    if (token_idx >= num_tokens) {
        return;
    }
    int64_t slot = slot_mapping[token_idx];
    if (slot < 0) {
        return;
    }
    int64_t block_id = slot / block_size;
    int64_t block_offset = slot % block_size;
    int32_t elems_per_token = num_kv_heads * head_dim;
    int64_t in_token_base = static_cast<int64_t>(token_idx) * elems_per_token;

    for (int idx = threadIdx.x; idx < elems_per_token; idx += blockDim.x) {
        int head = idx / head_dim;
        int d = idx % head_dim;
        int64_t dst_idx;
        if constexpr (LAYOUT == AYAKA_LAYOUT_NHD) {
            // [num_blocks, block_size, num_kv_heads, head_dim]
            dst_idx = ((block_id * block_size + block_offset) * num_kv_heads + head) * head_dim + d;
        } else {
            // [num_blocks, num_kv_heads, block_size, head_dim]
            dst_idx = ((block_id * num_kv_heads + head) * block_size + block_offset) * head_dim + d;
        }
        int64_t src_idx = in_token_base + idx;
        if constexpr (IS_FP8) {
            float kv = ayaka::load_as_f32(k_in, src_idx, dtype) * inv_k_scale;
            float vv = ayaka::load_as_f32(v_in, src_idx, dtype) * inv_v_scale;
            kv = fminf(fmaxf(kv, -kFp8Max), kFp8Max);
            vv = fminf(fmaxf(vv, -kFp8Max), kFp8Max);
            reinterpret_cast<uint8_t*>(k_cache)[dst_idx] = ayaka::f32_to_fp8_e4m3fn(kv);
            reinterpret_cast<uint8_t*>(v_cache)[dst_idx] = ayaka::f32_to_fp8_e4m3fn(vv);
        } else {
            if (dtype == AYAKA_DTYPE_BF16) {
                reinterpret_cast<__nv_bfloat16*>(k_cache)[dst_idx] =
                    reinterpret_cast<const __nv_bfloat16*>(k_in)[src_idx];
                reinterpret_cast<__nv_bfloat16*>(v_cache)[dst_idx] =
                    reinterpret_cast<const __nv_bfloat16*>(v_in)[src_idx];
            } else if (dtype == AYAKA_DTYPE_FP16) {
                reinterpret_cast<__half*>(k_cache)[dst_idx] =
                    reinterpret_cast<const __half*>(k_in)[src_idx];
                reinterpret_cast<__half*>(v_cache)[dst_idx] =
                    reinterpret_cast<const __half*>(v_in)[src_idx];
            } else {
                reinterpret_cast<float*>(k_cache)[dst_idx] =
                    reinterpret_cast<const float*>(k_in)[src_idx];
                reinterpret_cast<float*>(v_cache)[dst_idx] =
                    reinterpret_cast<const float*>(v_in)[src_idx];
            }
        }
    }
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_reshape_and_cache(
    const void* k_in,
    const void* v_in,
    void* k_cache,
    void* v_cache,
    const int64_t* slot_mapping,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t layout,
    int32_t dtype,
    int32_t is_fp8_cache,
    float k_scale,
    float v_scale,
    void* stream
) {
    if (num_tokens <= 0) {
        return 0;
    }
    if (k_in == nullptr || v_in == nullptr || k_cache == nullptr || v_cache == nullptr ||
        slot_mapping == nullptr) {
        return -1;
    }
    int elems = num_kv_heads * head_dim;
    int threads = (elems < 512) ? ((elems + 31) / 32) * 32 : 512;
    if (threads < 32) {
        threads = 32;
    }
    float inv_k = (k_scale > 0.0f) ? (1.0f / k_scale) : 1.0f;
    float inv_v = (v_scale > 0.0f) ? (1.0f / v_scale) : 1.0f;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    if (layout == AYAKA_LAYOUT_NHD) {
        if (is_fp8_cache) {
            reshape_and_cache_kernel<AYAKA_LAYOUT_NHD, true><<<num_tokens, threads, 0, cu_stream>>>(
                k_in, v_in, k_cache, v_cache, slot_mapping,
                num_tokens, num_kv_heads, head_dim, block_size, dtype, inv_k, inv_v);
        } else {
            reshape_and_cache_kernel<AYAKA_LAYOUT_NHD, false><<<num_tokens, threads, 0, cu_stream>>>(
                k_in, v_in, k_cache, v_cache, slot_mapping,
                num_tokens, num_kv_heads, head_dim, block_size, dtype, inv_k, inv_v);
        }
    } else if (layout == AYAKA_LAYOUT_HND) {
        if (is_fp8_cache) {
            reshape_and_cache_kernel<AYAKA_LAYOUT_HND, true><<<num_tokens, threads, 0, cu_stream>>>(
                k_in, v_in, k_cache, v_cache, slot_mapping,
                num_tokens, num_kv_heads, head_dim, block_size, dtype, inv_k, inv_v);
        } else {
            reshape_and_cache_kernel<AYAKA_LAYOUT_HND, false><<<num_tokens, threads, 0, cu_stream>>>(
                k_in, v_in, k_cache, v_cache, slot_mapping,
                num_tokens, num_kv_heads, head_dim, block_size, dtype, inv_k, inv_v);
        }
    } else {
        return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // extern "C"
