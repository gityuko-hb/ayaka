#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

namespace {

constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    }
    return v;
}

__device__ __forceinline__ float load_kv_elem(
    const void* cache,
    int64_t idx,
    int32_t dtype,
    bool is_fp8,
    float kv_scale
) {
    if (is_fp8) {
        return ayaka::fp8_e4m3fn_to_f32(reinterpret_cast<const uint8_t*>(cache)[idx]) * kv_scale;
    }
    return ayaka::load_as_f32(cache, idx, dtype);
}

template <int HEAD_DIM, int LAYOUT, bool IS_FP8, bool WRITE_FINAL>
__global__ void paged_decode_splitkv_stage1_kernel(
    const void* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ kv_lengths,
    const float* __restrict__ sinks,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    void* __restrict__ out,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t block_size,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t dtype,
    float scale,
    float k_scale,
    float v_scale,
    int32_t window_size
) {
    constexpr int R = HEAD_DIM / 32;  // 2 for 64, 4 for 128, 6 for 192, 8 for 256
    int h = blockIdx.x;
    int b = blockIdx.y;
    int split_id = blockIdx.z;

    int kv_len = kv_lengths[b];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    if (kv_len <= 0) {
        if constexpr (WRITE_FINAL) {
            int64_t out_base = (static_cast<int64_t>(b) * num_heads + h) * HEAD_DIM;
            for (int d = tid; d < HEAD_DIM; d += kThreadsPerBlock) {
                ayaka::store_from_f32(out, out_base + d, 0.0f, dtype);
            }
        } else {
            int64_t p_idx = (static_cast<int64_t>(b) * num_heads + h) * num_splits + split_id;
            if (tid == 0) {
                partial_m[p_idx] = -FLT_MAX;
                partial_l[p_idx] = 0.0f;
            }
            float* po = partial_o + p_idx * HEAD_DIM;
            for (int d = tid; d < HEAD_DIM; d += kThreadsPerBlock) {
                po[d] = 0.0f;
            }
        }
        return;
    }

    int win_start = (window_size > 0 && kv_len > window_size) ? (kv_len - window_size) : 0;
    int active_len = kv_len - win_start;
    int tokens_per_split = (active_len + num_splits - 1) / num_splits;
    int tok_start = win_start + split_id * tokens_per_split;
    int tok_end = tok_start + tokens_per_split;
    if (tok_end > kv_len) {
        tok_end = kv_len;
    }

    int group_size = num_heads / num_kv_heads;
    int kv_h = h / group_size;

    // Load Q slice into registers (each lane holds R elements strided by 32)
    int64_t q_base = (static_cast<int64_t>(b) * num_heads + h) * HEAD_DIM;
    float q_reg[R];
    #pragma unroll
    for (int j = 0; j < R; ++j) {
        int d = lane + j * 32;
        q_reg[j] = ayaka::load_as_f32(q, q_base + d, dtype) * scale;
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float o_reg[R];
    #pragma unroll
    for (int j = 0; j < R; ++j) {
        o_reg[j] = 0.0f;
    }

    const int32_t* req_blocks = block_table + static_cast<int64_t>(b) * max_blocks;

    // Each warp steps through tokens strided by kWarpsPerBlock
    for (int pos = tok_start + warp_id; pos < tok_end; pos += kWarpsPerBlock) {
        int blk_idx = pos / block_size;
        int blk_off = pos % block_size;
        int64_t phys_blk = req_blocks[blk_idx];

        int64_t kv_base;
        if constexpr (LAYOUT == AYAKA_LAYOUT_NHD) {
            kv_base = ((phys_blk * block_size + blk_off) * num_kv_heads + kv_h) * HEAD_DIM;
        } else {
            kv_base = ((phys_blk * num_kv_heads + kv_h) * block_size + blk_off) * HEAD_DIM;
        }

        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            int d = lane + j * 32;
            float k_val = load_kv_elem(k_cache, kv_base + d, dtype, IS_FP8, k_scale);
            dot += q_reg[j] * k_val;
        }
        float score = warp_reduce_sum(dot);

        float new_m = fmaxf(m_w, score);
        float alpha = (m_w == -FLT_MAX) ? 0.0f : __expf(m_w - new_m);
        float weight = __expf(score - new_m);

        #pragma unroll
        for (int j = 0; j < R; ++j) {
            int d = lane + j * 32;
            float v_val = load_kv_elem(v_cache, kv_base + d, dtype, IS_FP8, v_scale);
            o_reg[j] = o_reg[j] * alpha + weight * v_val;
        }
        l_w = l_w * alpha + weight;
        m_w = new_m;
    }

    // Reduce the 4 warps in shared memory
    __shared__ float smem_m[kWarpsPerBlock];
    __shared__ float smem_l[kWarpsPerBlock];
    __shared__ float smem_o[kWarpsPerBlock][HEAD_DIM];

    if (lane == 0) {
        smem_m[warp_id] = m_w;
        smem_l[warp_id] = l_w;
    }
    #pragma unroll
    for (int j = 0; j < R; ++j) {
        smem_o[warp_id][lane + j * 32] = o_reg[j];
    }
    __syncthreads();

    // Compute combined (m_all, l_all) across warps
    __shared__ float smem_m_all;
    __shared__ float smem_l_all;
    __shared__ float smem_w_scale[kWarpsPerBlock];
    if (tid == 0) {
        float m_all = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            m_all = fmaxf(m_all, smem_m[w]);
        }
        if constexpr (WRITE_FINAL) {
            if (sinks != nullptr) {
                m_all = fmaxf(m_all, sinks[h]);
            }
        }
        float l_all = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            float sc = (smem_l[w] > 0.0f && m_all > -FLT_MAX) ? __expf(smem_m[w] - m_all) : 0.0f;
            smem_w_scale[w] = sc;
            l_all += smem_l[w] * sc;
        }
        if constexpr (WRITE_FINAL) {
            if (sinks != nullptr && m_all > -FLT_MAX) {
                l_all += __expf(sinks[h] - m_all);
            }
        }
        smem_m_all = m_all;
        smem_l_all = l_all;
    }
    __syncthreads();

    if constexpr (WRITE_FINAL) {
        float inv_l = (smem_l_all > 0.0f) ? (1.0f / smem_l_all) : 0.0f;
        int64_t out_base = (static_cast<int64_t>(b) * num_heads + h) * HEAD_DIM;
        for (int d = tid; d < HEAD_DIM; d += kThreadsPerBlock) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                acc += smem_o[w][d] * smem_w_scale[w];
            }
            ayaka::store_from_f32(out, out_base + d, acc * inv_l, dtype);
        }
    } else {
        int64_t p_idx = (static_cast<int64_t>(b) * num_heads + h) * num_splits + split_id;
        if (tid == 0) {
            partial_m[p_idx] = smem_m_all;
            partial_l[p_idx] = smem_l_all;
        }
        float* po = partial_o + p_idx * HEAD_DIM;
        for (int d = tid; d < HEAD_DIM; d += kThreadsPerBlock) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                acc += smem_o[w][d] * smem_w_scale[w];
            }
            po[d] = acc;
        }
    }
}

__global__ void paged_decode_splitkv_reduce_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const int32_t* __restrict__ kv_lengths,
    const float* __restrict__ sinks,
    void* __restrict__ out,
    int32_t num_heads,
    int32_t head_dim,
    int32_t num_splits,
    int32_t dtype
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int64_t out_base = (static_cast<int64_t>(b) * num_heads + h) * head_dim;

    if (kv_lengths[b] <= 0) {
        for (int d = tid; d < head_dim; d += blockDim.x) {
            ayaka::store_from_f32(out, out_base + d, 0.0f, dtype);
        }
        return;
    }

    int64_t base_split = (static_cast<int64_t>(b) * num_heads + h) * num_splits;

    __shared__ float m_global;
    __shared__ float l_global;
    if (tid == 0) {
        float mg = -FLT_MAX;
        for (int s = 0; s < num_splits; ++s) {
            if (partial_l[base_split + s] > 0.0f) {
                mg = fmaxf(mg, partial_m[base_split + s]);
            }
        }
        if (sinks != nullptr) {
            mg = fmaxf(mg, sinks[h]);
        }
        float lg = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float ls = partial_l[base_split + s];
            if (ls > 0.0f && mg > -FLT_MAX) {
                lg += ls * __expf(partial_m[base_split + s] - mg);
            }
        }
        if (sinks != nullptr && mg > -FLT_MAX) {
            lg += __expf(sinks[h] - mg);
        }
        m_global = mg;
        l_global = lg;
    }
    __syncthreads();

    float mg = m_global;
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float ls = partial_l[base_split + s];
            if (ls > 0.0f && mg > -FLT_MAX) {
                float sc = __expf(partial_m[base_split + s] - mg);
                acc += partial_o[(base_split + s) * head_dim + d] * sc;
            }
        }
        ayaka::store_from_f32(out, out_base + d, acc * inv_l, dtype);
    }
}

template <int HEAD_DIM, int LAYOUT, bool IS_FP8>
void launch_splitkv(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const float* sinks,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t block_size,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t dtype,
    float scale,
    float k_scale,
    float v_scale,
    int32_t window_size,
    cudaStream_t stream
) {
    dim3 grid(num_heads, batch, num_splits);
    if (num_splits == 1) {
        paged_decode_splitkv_stage1_kernel<HEAD_DIM, LAYOUT, IS_FP8, true>
            <<<grid, kThreadsPerBlock, 0, stream>>>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, out,
                num_heads, num_kv_heads, block_size, max_blocks, 1,
                dtype, scale, k_scale, v_scale, window_size);
    } else {
        paged_decode_splitkv_stage1_kernel<HEAD_DIM, LAYOUT, IS_FP8, false>
            <<<grid, kThreadsPerBlock, 0, stream>>>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, out,
                num_heads, num_kv_heads, block_size, max_blocks, num_splits,
                dtype, scale, k_scale, v_scale, window_size);
        dim3 red_grid(num_heads, batch, 1);
        int red_threads = (HEAD_DIM < 256) ? HEAD_DIM : 256;
        paged_decode_splitkv_reduce_kernel<<<red_grid, red_threads, 0, stream>>>(
            partial_o, partial_m, partial_l, kv_lengths, sinks, out,
            num_heads, HEAD_DIM, num_splits, dtype);
    }
}

template <int HEAD_DIM>
int32_t dispatch_layout_fp8(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const float* sinks,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t block_size,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t layout,
    int32_t dtype,
    int32_t is_fp8_cache,
    float scale,
    float k_scale,
    float v_scale,
    int32_t window_size,
    cudaStream_t stream
) {
    if (layout == AYAKA_LAYOUT_NHD) {
        if (is_fp8_cache) {
            launch_splitkv<HEAD_DIM, AYAKA_LAYOUT_NHD, true>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, out,
                batch, num_heads, num_kv_heads, block_size, max_blocks, num_splits,
                dtype, scale, k_scale, v_scale, window_size, stream);
        } else {
            launch_splitkv<HEAD_DIM, AYAKA_LAYOUT_NHD, false>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, out,
                batch, num_heads, num_kv_heads, block_size, max_blocks, num_splits,
                dtype, scale, k_scale, v_scale, window_size, stream);
        }
    } else if (layout == AYAKA_LAYOUT_HND) {
        if (is_fp8_cache) {
            launch_splitkv<HEAD_DIM, AYAKA_LAYOUT_HND, true>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, out,
                batch, num_heads, num_kv_heads, block_size, max_blocks, num_splits,
                dtype, scale, k_scale, v_scale, window_size, stream);
        } else {
            launch_splitkv<HEAD_DIM, AYAKA_LAYOUT_HND, false>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, out,
                batch, num_heads, num_kv_heads, block_size, max_blocks, num_splits,
                dtype, scale, k_scale, v_scale, window_size, stream);
        }
    } else {
        return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_paged_decode_splitkv(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const float* sinks,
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
    int32_t layout,
    int32_t dtype,
    int32_t is_fp8_cache,
    float scale,
    float k_scale,
    float v_scale,
    int32_t window_size,
    void* stream
) {
    if (batch <= 0 || num_heads <= 0) {
        return 0;
    }
    if (q == nullptr || k_cache == nullptr || v_cache == nullptr ||
        block_table == nullptr || kv_lengths == nullptr || out == nullptr) {
        return -1;
    }
    if (num_splits < 1) {
        num_splits = 1;
    }
    if (num_splits > 1 && (partial_o == nullptr || partial_m == nullptr || partial_l == nullptr)) {
        return -1;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (head_dim) {
        case 64:
            return dispatch_layout_fp8<64>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, out,
                batch, num_heads, num_kv_heads, block_size, max_blocks, num_splits,
                layout, dtype, is_fp8_cache, scale, k_scale, v_scale, window_size, cu_stream);
        case 128:
            return dispatch_layout_fp8<128>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, out,
                batch, num_heads, num_kv_heads, block_size, max_blocks, num_splits,
                layout, dtype, is_fp8_cache, scale, k_scale, v_scale, window_size, cu_stream);
        case 192:
            return dispatch_layout_fp8<192>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, out,
                batch, num_heads, num_kv_heads, block_size, max_blocks, num_splits,
                layout, dtype, is_fp8_cache, scale, k_scale, v_scale, window_size, cu_stream);
        case 256:
            return dispatch_layout_fp8<256>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, out,
                batch, num_heads, num_kv_heads, block_size, max_blocks, num_splits,
                layout, dtype, is_fp8_cache, scale, k_scale, v_scale, window_size, cu_stream);
        default:
            return -2;
    }
}

}  // extern "C"
