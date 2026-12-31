/*
 * Ayaka Wave P1/P2 — 1-Launch Fused QKV Split + Optional Head QK-RMSNorm + RoPE + KV Cache Store.
 *
 * Includes:
 *   - Zero-SMEM, register-only fast path for head_dim 64, 128, 192 and 256 with NeoX RoPE over a multiple of 64 channels
 *   - Direct int32 positions entrypoint (eliminates 36x int32->int64 casts/step)
 *   - General SMEM path supporting arbitrary head_dim <= 256, partial/interleaved RoPE, BF16/FP16/FP32,
 *     Raw & FP8 E4M3FN KV caches in NHD or HND layout.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_arch.cuh"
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

/* Zero-SMEM in-register fast path for NeoX halves (interleaved == 0). Lane l holds the channels l, l + 32, l + 64, ...
 * The two channels of a RoPE pair are rotary_dim / 2 apart, a multiple of 32, so they stay in the registers of one lane.
 * PARTIAL: rotary_dim is smaller than HEAD_DIM, and the channels behind it stay as they are.
 */
template <typename PosT, typename T, int LAYOUT, bool IS_FP8, int HEAD_DIM, bool PARTIAL>
__global__ void fused_qkv_neox_kernel(
    const T* __restrict__ qkv,
    const T* __restrict__ q_norm_w,
    const T* __restrict__ k_norm_w,
    const float* __restrict__ cos_sin_cache,
    const PosT* __restrict__ positions,
    const int64_t* __restrict__ slot_mapping,
    T* __restrict__ q_out,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    int32_t num_rows,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t rotary_dim,
    int32_t block_size,
    float eps,
    float inv_k_scale,
    float inv_v_scale
) {
    ayaka::ptx::pdl_enter();
    constexpr int R = HEAD_DIM / 32;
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
    const int64_t src_base = (static_cast<int64_t>(row) * total_heads + h_idx) * HEAD_DIM;

    // Where the channels of a key or value go in the cache.
    const auto cache_base = [&](int64_t slot, int32_t kv_h) {
        const int64_t blk_id = slot / block_size;
        const int64_t tok_off = slot % block_size;
        if constexpr (LAYOUT == AYAKA_LAYOUT_NHD) {
            return ((blk_id * block_size + tok_off) * num_kv_heads + kv_h) * HEAD_DIM;
        } else {
            return ((blk_id * num_kv_heads + kv_h) * block_size + tok_off) * HEAD_DIM;
        }
    };

    // Fast path for V heads
    if (h_idx >= num_heads + num_kv_heads) {
        const int64_t slot = slot_mapping[row];
        if (slot < 0) {
            return;
        }
        const int64_t dst_base = cache_base(slot, h_idx - num_heads - num_kv_heads);
        const T* src = qkv + src_base;
        if constexpr (IS_FP8) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(v_cache) + dst_base;
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                int d = lane + j * 32;
                dst[d] = ayaka::f32_to_fp8_e4m3fn(ayaka::to_float<T>(src[d]) * inv_v_scale);
            }
        } else {
            // Coalesced 64-bit (4x BF16/FP16) copy
            const uint2* src64 = reinterpret_cast<const uint2*>(src);
            uint2* dst64 = reinterpret_cast<uint2*>(reinterpret_cast<T*>(v_cache) + dst_base);
            for (int i = lane; i < HEAD_DIM / 4; i += 32) {
                dst64[i] = src64[i];
            }
        }
        return;
    }

    const bool is_q = (h_idx < num_heads);
    const int64_t slot = is_q ? 0LL : slot_mapping[row];
    if (!is_q && slot < 0) {
        return;
    }

    const T* src = qkv + src_base;
    float v[R];
    #pragma unroll
    for (int j = 0; j < R; ++j) {
        v[j] = ayaka::to_float<T>(src[lane + j * 32]);
    }

    // Optional QK-RMSNorm entirely in registers
    const T* norm_w = is_q ? q_norm_w : k_norm_w;
    if (norm_w != nullptr) {
        float ss = v[R - 1] * v[R - 1];
        #pragma unroll
        for (int j = R - 2; j >= 0; --j) {
            ss = fmaf(v[j], v[j], ss);
        }
        const float inv_rms = rsqrtf(warp_sum_f32(ss) * (1.0f / HEAD_DIM) + eps);
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            v[j] = v[j] * inv_rms * ayaka::to_float<T>(norm_w[lane + j * 32]);
        }
    }

    // NeoX RoPE: channel d turns with channel d + rotary_dim / 2.
    if (cos_sin_cache != nullptr) {
        const int rotary = PARTIAL ? rotary_dim : HEAD_DIM;
        const float* cos_ptr = cos_sin_cache + static_cast<int64_t>(positions[row]) * rotary;
        const float* sin_ptr = cos_ptr + rotary / 2;
        #pragma unroll
        for (int half = PARTIAL ? 1 : R / 2; half <= R / 2; ++half) {
            if (rotary == half * 64) {
                #pragma unroll
                for (int j = 0; j < half; ++j) {
                    const float c = cos_ptr[lane + j * 32];
                    const float s = sin_ptr[lane + j * 32];
                    const float x0 = v[j];
                    const float x1 = v[j + half];
                    v[j] = x0 * c - x1 * s;
                    v[j + half] = x1 * c + x0 * s;
                }
            }
        }
    }

    if (is_q) {
        T* dst = q_out + (static_cast<int64_t>(row) * num_heads + h_idx) * HEAD_DIM;
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            dst[lane + j * 32] = ayaka::from_float<T>(v[j]);
        }
    } else {
        const int64_t dst_base = cache_base(slot, h_idx - num_heads);
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            if constexpr (IS_FP8) {
                reinterpret_cast<uint8_t*>(k_cache)[dst_base + lane + j * 32] =
                    ayaka::f32_to_fp8_e4m3fn(v[j] * inv_k_scale);
            } else {
                reinterpret_cast<T*>(k_cache)[dst_base + lane + j * 32] = ayaka::from_float<T>(v[j]);
            }
        }
    }
}

template <typename PosT>
__global__ void fused_qkv_qknorm_rope_store_kernel(
    const void* __restrict__ qkv,
    const void* __restrict__ q_norm_w,
    const void* __restrict__ k_norm_w,
    const float* __restrict__ cos_sin_cache,
    const PosT* __restrict__ positions,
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
    ayaka::ptx::pdl_enter();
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
                reinterpret_cast<uint8_t*>(v_cache)[dst_base + d] =
                    ayaka::f32_to_fp8_e4m3fn(v * inv_v_scale);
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

    float* buf = smem[warp_in_cta];
    float ss = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float val = ayaka::load_as_f32(qkv, src_base + d, dtype);
        buf[d] = val;
        ss = fmaf(val, val, ss);
    }

    const void* norm_w = is_q ? q_norm_w : k_norm_w;
    if (norm_w != nullptr) {
        float inv_rms = rsqrtf(warp_sum_f32(ss) / static_cast<float>(head_dim) + eps);
        for (int d = lane; d < head_dim; d += 32) {
            float w = ayaka::load_as_f32(norm_w, d, dtype);
            buf[d] = buf[d] * inv_rms * w;
        }
    }
    __syncwarp();

    if (cos_sin_cache != nullptr && rotary_dim >= 2) {
        const int32_t half_rot = rotary_dim >> 1;
        const int64_t pos = static_cast<int64_t>(positions[row]);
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
                reinterpret_cast<uint8_t*>(k_cache)[dst_base + d] =
                    ayaka::f32_to_fp8_e4m3fn(val * inv_k_scale);
            } else {
                ayaka::store_from_f32(k_cache, dst_base + d, val, dtype);
            }
        }
    }
}

// What a launch of the fast path passes on, after its types and widths are known.
template <typename PosT>
struct FastArgs {
    const void* qkv;
    const void* q_norm_w;
    const void* k_norm_w;
    const float* cos_sin_cache;
    const PosT* positions;
    const int64_t* slot_mapping;
    void* q_out;
    void* k_cache;
    void* v_cache;
    int32_t num_rows;
    int32_t num_heads;
    int32_t num_kv_heads;
    int32_t rotary_dim;
    int32_t block_size;
    float eps;
    float inv_k;
    float inv_v;
    int blocks;
    cudaStream_t stream;
};

template <typename PosT, typename T, int LAYOUT, bool IS_FP8, int HEAD_DIM, bool PARTIAL>
void launch_fast(const FastArgs<PosT>& a) {
    ayaka::launch(fused_qkv_neox_kernel<PosT, T, LAYOUT, IS_FP8, HEAD_DIM, PARTIAL>, a.blocks, kThreadsPerBlock, a.stream,
        reinterpret_cast<const T*>(a.qkv), reinterpret_cast<const T*>(a.q_norm_w),
        reinterpret_cast<const T*>(a.k_norm_w), a.cos_sin_cache, a.positions, a.slot_mapping,
        reinterpret_cast<T*>(a.q_out), a.k_cache, a.v_cache, a.num_rows, a.num_heads, a.num_kv_heads, a.rotary_dim,
        a.block_size, a.eps, a.inv_k, a.inv_v);
}

template <typename PosT, typename T, int LAYOUT, bool IS_FP8, int HEAD_DIM>
void launch_fast(const FastArgs<PosT>& a) {
    if constexpr (HEAD_DIM > 64) {
        if (a.cos_sin_cache != nullptr && a.rotary_dim < HEAD_DIM) {
            return launch_fast<PosT, T, LAYOUT, IS_FP8, HEAD_DIM, true>(a);
        }
    }
    launch_fast<PosT, T, LAYOUT, IS_FP8, HEAD_DIM, false>(a);
}

template <typename PosT, typename T, int HEAD_DIM>
void launch_fast(const FastArgs<PosT>& a, bool nhd, bool fp8) {
    if (nhd) {
        fp8 ? launch_fast<PosT, T, AYAKA_LAYOUT_NHD, true, HEAD_DIM>(a)
            : launch_fast<PosT, T, AYAKA_LAYOUT_NHD, false, HEAD_DIM>(a);
    } else {
        fp8 ? launch_fast<PosT, T, AYAKA_LAYOUT_HND, true, HEAD_DIM>(a)
            : launch_fast<PosT, T, AYAKA_LAYOUT_HND, false, HEAD_DIM>(a);
    }
}

template <typename PosT, typename T>
void launch_fast(const FastArgs<PosT>& a, int32_t head_dim, bool nhd, bool fp8) {
    switch (head_dim) {
        case 64:
            return launch_fast<PosT, T, 64>(a, nhd, fp8);
        case 128:
            return launch_fast<PosT, T, 128>(a, nhd, fp8);
        case 192:
            return launch_fast<PosT, T, 192>(a, nhd, fp8);
        default:
            return launch_fast<PosT, T, 256>(a, nhd, fp8);
    }
}

template <typename PosT>
int32_t launch_qkv_fused(
    const void* qkv,
    const void* q_norm_w,
    const void* k_norm_w,
    const float* cos_sin_cache,
    const PosT* positions,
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
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    const bool fast = (head_dim == 64 || head_dim == 128 || head_dim == 192 || head_dim == 256) &&
                      (cos_sin_cache == nullptr || (rotary_dim >= 64 && rotary_dim % 64 == 0 && interleaved == 0)) &&
                      (dtype == AYAKA_DTYPE_BF16 || dtype == AYAKA_DTYPE_FP16);

    if (fast) {
        const FastArgs<PosT> args = {
            qkv, q_norm_w, k_norm_w, cos_sin_cache, positions, slot_mapping, q_out, k_cache, v_cache, num_rows,
            num_heads, num_kv_heads, rotary_dim, block_size, eps, inv_k, inv_v, blocks, cu_stream};
        if (dtype == AYAKA_DTYPE_BF16) {
            launch_fast<PosT, __nv_bfloat16>(args, head_dim, layout == AYAKA_LAYOUT_NHD, is_fp8_cache != 0);
        } else {
            launch_fast<PosT, __half>(args, head_dim, layout == AYAKA_LAYOUT_NHD, is_fp8_cache != 0);
        }
    } else {
        ayaka::launch(fused_qkv_qknorm_rope_store_kernel<PosT>, blocks, kThreadsPerBlock, cu_stream,
            qkv, q_norm_w, k_norm_w, cos_sin_cache, positions, slot_mapping,
            q_out, k_cache, v_cache,
            num_rows, num_heads, num_kv_heads, head_dim, rotary_dim, interleaved,
            block_size, layout, dtype, is_fp8_cache, eps, inv_k, inv_v
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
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
    return launch_qkv_fused<int64_t>(
        qkv, q_norm_w, k_norm_w, cos_sin_cache, positions, slot_mapping,
        q_out, k_cache, v_cache, num_rows, num_heads, num_kv_heads,
        head_dim, rotary_dim, interleaved, block_size, layout, dtype, is_fp8_cache,
        eps, k_scale, v_scale, stream);
}

AYAKA_API int32_t ayaka_fused_qkv_qknorm_rope_store_i32pos(
    const void* qkv,
    const void* q_norm_w,
    const void* k_norm_w,
    const float* cos_sin_cache,
    const int32_t* positions,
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
    return launch_qkv_fused<int32_t>(
        qkv, q_norm_w, k_norm_w, cos_sin_cache, positions, slot_mapping,
        q_out, k_cache, v_cache, num_rows, num_heads, num_kv_heads,
        head_dim, rotary_dim, interleaved, block_size, layout, dtype, is_fp8_cache,
        eps, k_scale, v_scale, stream);
}

}  // extern "C"
