#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "ayaka_arch.cuh"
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

template <int HEAD_DIM>
__device__ __forceinline__ void stage1_arrive_and_reduce(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    int32_t* __restrict__ counters,
    const float* __restrict__ sinks,
    void* __restrict__ out,
    int b,
    int h,
    int kv_len,
    int32_t num_heads,
    int32_t num_splits,
    int32_t dtype,
    int tid
) {
    __shared__ int s_arrived;
    const int tile_id = b * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        s_arrived = atomicAdd(&counters[tile_id], 1) + 1;
    }
    __syncthreads();
    if (s_arrived != num_splits) {
        return;
    }
    __threadfence();
    if (tid == 0) {
        counters[tile_id] = 0;
    }
    int64_t out_base = (static_cast<int64_t>(b) * num_heads + h) * HEAD_DIM;
    if (kv_len <= 0) {
        for (int d = tid; d < HEAD_DIM; d += kThreadsPerBlock) {
            ayaka::store_from_f32(out, out_base + d, 0.0f, dtype);
        }
        return;
    }
    int64_t base_split = (static_cast<int64_t>(b) * num_heads + h) * num_splits;
    __shared__ float s_mg;
    __shared__ float s_inv_l;
    __shared__ float s_sc[16];
    if (tid == 0) {
        float mg = -FLT_MAX;
        for (int s = 0; s < num_splits; ++s) {
            if (ayaka::ptx::ld_global_cg_f32(partial_l + base_split + s) > 0.0f) {
                mg = fmaxf(mg, ayaka::ptx::ld_global_cg_f32(partial_m + base_split + s));
            }
        }
        if (sinks != nullptr) {
            mg = fmaxf(mg, sinks[h]);
        }
        float lg = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float ls = ayaka::ptx::ld_global_cg_f32(partial_l + base_split + s);
            float sc = 0.0f;
            if (ls > 0.0f && mg > -FLT_MAX) {
                sc = __expf(ayaka::ptx::ld_global_cg_f32(partial_m + base_split + s) - mg);
                lg += ls * sc;
            }
            if (s < 16) {
                s_sc[s] = sc;
            }
        }
        if (sinks != nullptr && mg > -FLT_MAX) {
            lg += __expf(sinks[h] - mg);
        }
        s_mg = mg;
        s_inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    }
    __syncthreads();
    float mg = s_mg;
    float inv_l = s_inv_l;
    for (int d = tid; d < HEAD_DIM; d += kThreadsPerBlock) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float sc = (s < 16)
                ? s_sc[s]
                : ((ayaka::ptx::ld_global_cg_f32(partial_l + base_split + s) > 0.0f && mg > -FLT_MAX)
                    ? __expf(ayaka::ptx::ld_global_cg_f32(partial_m + base_split + s) - mg)
                    : 0.0f);
            if (sc != 0.0f) {
                acc += ayaka::ptx::ld_global_cg_f32(partial_o + (base_split + s) * HEAD_DIM + d) * sc;
            }
        }
        ayaka::store_from_f32(out, out_base + d, acc * inv_l, dtype);
    }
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
    int32_t* __restrict__ counters,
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
            if (counters != nullptr) {
                stage1_arrive_and_reduce<HEAD_DIM>(
                    partial_o, partial_m, partial_l, counters, sinks, out,
                    b, h, kv_len, num_heads, num_splits, dtype, tid);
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
        if (counters != nullptr) {
            stage1_arrive_and_reduce<HEAD_DIM>(
                partial_o, partial_m, partial_l, counters, sinks, out,
                b, h, kv_len, num_heads, num_splits, dtype, tid);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The same stage for BF16 and FP16 queries, one block for all query heads that share keys and values.
// ---------------------------------------------------------------------------------------------------------------

constexpr int kLaneValues = 8;  // of a vector of HEAD_DIM values, so that one 16-byte read fills a lane

template <typename T>
__device__ __forceinline__ float2 pair_to_f32(uint32_t bits);

template <>
__device__ __forceinline__ float2 pair_to_f32<__nv_bfloat16>(uint32_t bits) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
}

template <>
__device__ __forceinline__ float2 pair_to_f32<__half>(uint32_t bits) {
    return __half22float2(*reinterpret_cast<const __half2*>(&bits));
}

// Eight values of the cache. FP8 (E4M3) comes out 256 times too small: its bits at the same place of an FP16 number
// are that number with another exponent bias. kFp8Factor belongs into the scale.
constexpr float kFp8Factor = 256.0f;

template <typename T, bool IS_FP8>
struct CacheRead {
    uint4 raw;
    __device__ __forceinline__ void load(const void* cache, int64_t at) {
        raw = *reinterpret_cast<const uint4*>(static_cast<const T*>(cache) + at);
    }
    __device__ __forceinline__ void unpack(float (&v)[kLaneValues]) const {
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 p = pair_to_f32<T>(words[i]);
            v[2 * i] = p.x;
            v[2 * i + 1] = p.y;
        }
    }
};

template <typename T>
struct CacheRead<T, true> {
    uint2 raw;
    __device__ __forceinline__ void load(const void* cache, int64_t at) {
        raw = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(cache) + at);
    }
    __device__ __forceinline__ void unpack(float (&v)[kLaneValues]) const {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t bytes = (i < 2 ? raw.x : raw.y) >> (16 * (i & 1));
            const uint32_t two = (bytes & 0xFFu) | ((bytes & 0xFF00u) << 8);
            const float2 p = pair_to_f32<__half>(((two & 0x007F007Fu) << 7) | ((two & 0x00800080u) << 8));
            v[2 * i] = p.x;
            v[2 * i + 1] = p.y;
        }
    }
};

// A softmax over part of the tokens: the largest score, the sum of the weights relative to it, and the weighted sum of
// the values. HEADS of them, one per query head.
template <int HEADS>
struct Partial {
    float m[HEADS];
    float l[HEADS];
    float o[HEADS][kLaneValues];
};

// One block: one request, one split of its tokens, and up to HEADS query heads of one key/value head. A group of
// HEAD_DIM / 8 lanes takes kChunkTokens tokens at a time and reads their keys and values together.
template <typename T, bool IS_FP8, int HEAD_DIM, int HEADS>
__global__ void paged_decode_group_kernel(
    const T* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ kv_lengths,
    const float* __restrict__ sinks,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int32_t* __restrict__ counters,
    T* __restrict__ out,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t layout,
    int32_t block_size,
    int32_t block_shift,
    int32_t max_blocks,
    int32_t num_splits,
    float scale,
    float k_scale,
    float v_scale,
    int32_t window_size
) {
    // Tokens a group takes at a time. More of them update the maximum less often, which pays once heads share the reads;
    // a single head is bound by memory.
    constexpr int kChunkTokens = HEADS == 1 ? 1 : 4;
    constexpr int kLanes = HEAD_DIM / kLaneValues;
    constexpr int kGroups = 32 / kLanes;  // of a warp
    constexpr int kBlockGroups = kGroups * kWarpsPerBlock;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.y;
    const int split = blockIdx.z;
    const int per_kv = num_heads / num_kv_heads;
    const int tiles = (per_kv + HEADS - 1) / HEADS;
    const int kv_h = blockIdx.x / tiles;
    const int first_head = kv_h * per_kv + (blockIdx.x % tiles) * HEADS;
    const int heads = min(HEADS, (kv_h + 1) * per_kv - first_head);
    const int kv_len = kv_lengths[b];
    const int64_t first_out = static_cast<int64_t>(b) * num_heads + first_head;

    __shared__ float s_m[kWarpsPerBlock][HEADS];
    __shared__ float s_l[kWarpsPerBlock][HEADS];
    __shared__ float s_o[kWarpsPerBlock][HEADS][HEAD_DIM];

    Partial<HEADS> p;
    #pragma unroll
    for (int h = 0; h < HEADS; ++h) {
        p.m[h] = -FLT_MAX;
        p.l[h] = 0.0f;
        #pragma unroll
        for (int i = 0; i < kLaneValues; ++i) {
            p.o[h][i] = 0.0f;
        }
    }

    if (kv_len > 0) {
        const int start = (window_size > 0 && kv_len > window_size) ? kv_len - window_size : 0;
        const int per_split = (kv_len - start + num_splits - 1) / num_splits;
        const int tok_start = start + split * per_split;
        const int tok_end = min(tok_start + per_split, kv_len);
        const int value = lane % kLanes * kLaneValues;

        float qv[HEADS][kLaneValues];
        const float q_scale = scale * (IS_FP8 ? k_scale * kFp8Factor : 1.0f);
        #pragma unroll
        for (int h = 0; h < HEADS; ++h) {
            CacheRead<T, false> read;  // heads past the end repeat the first one and are not written
            read.load(q, (first_out + (h < heads ? h : 0)) * HEAD_DIM + value);
            read.unpack(qv[h]);
            #pragma unroll
            for (int i = 0; i < kLaneValues; ++i) {
                qv[h][i] *= q_scale;
            }
        }

        const int32_t* req_blocks = block_table + static_cast<int64_t>(b) * max_blocks;
        const int64_t block_stride = static_cast<int64_t>(block_size) * num_kv_heads * HEAD_DIM;
        const int token_stride = (layout == AYAKA_LAYOUT_NHD ? num_kv_heads : 1) * HEAD_DIM;
        const int head_at = kv_h * (layout == AYAKA_LAYOUT_NHD ? 1 : block_size) * HEAD_DIM + value;

        // All lanes of a warp stay in the loop until its first group is done: the others may run out of tokens in the
        // last turn. Tokens past the end read the last one again and get no weight.
        for (int turn = tok_start + warp * kGroups * kChunkTokens; turn < tok_end; turn += kBlockGroups * kChunkTokens) {
            const int first = turn + lane / kLanes * kChunkTokens;
            CacheRead<T, IS_FP8> keys[kChunkTokens];
            CacheRead<T, IS_FP8> values[kChunkTokens];
            #pragma unroll
            for (int t = 0; t < kChunkTokens; ++t) {
                const int pos = min(first + t, tok_end - 1);
                const int block = block_shift >= 0 ? pos >> block_shift : pos / block_size;
                const int64_t at = req_blocks[block] * block_stride +
                                   static_cast<int64_t>(pos - block * block_size) * token_stride + head_at;
                keys[t].load(k_cache, at);
                values[t].load(v_cache, at);
            }

            float score[HEADS][kChunkTokens];
            #pragma unroll
            for (int t = 0; t < kChunkTokens; ++t) {
                float k[kLaneValues];
                keys[t].unpack(k);
                #pragma unroll
                for (int h = 0; h < HEADS; ++h) {
                    float dot = qv[h][0] * k[0];
                    #pragma unroll
                    for (int i = 1; i < kLaneValues; ++i) {
                        dot = fmaf(qv[h][i], k[i], dot);
                    }
                    score[h][t] = dot;
                }
            }
            #pragma unroll
            for (int off = kLanes / 2; off > 0; off >>= 1) {
                #pragma unroll
                for (int h = 0; h < HEADS; ++h) {
                    #pragma unroll
                    for (int t = 0; t < kChunkTokens; ++t) {
                        score[h][t] += __shfl_xor_sync(0xFFFFFFFFu, score[h][t], off);
                    }
                }
            }

            float keep[HEADS];
            #pragma unroll
            for (int h = 0; h < HEADS; ++h) {
                float m = p.m[h];
                #pragma unroll
                for (int t = 0; t < kChunkTokens; ++t) {
                    m = first + t < tok_end ? fmaxf(m, score[h][t]) : m;
                }
                keep[h] = p.l[h] > 0.0f ? __expf(p.m[h] - m) : 0.0f;
                p.l[h] *= keep[h];
                p.m[h] = m;
                #pragma unroll
                for (int t = 0; t < kChunkTokens; ++t) {
                    score[h][t] = first + t < tok_end ? __expf(score[h][t] - m) : 0.0f;
                    p.l[h] += score[h][t];
                }
            }
            #pragma unroll
            for (int t = 0; t < kChunkTokens; ++t) {
                float v[kLaneValues];
                values[t].unpack(v);
                #pragma unroll
                for (int h = 0; h < HEADS; ++h) {
                    #pragma unroll
                    for (int i = 0; i < kLaneValues; ++i) {
                        p.o[h][i] = fmaf(score[h][t], v[i], t == 0 ? p.o[h][i] * keep[h] : p.o[h][i]);
                    }
                }
            }
        }

        // Join the groups of the warp, then hand its result to the block.
        #pragma unroll
        for (int off = kLanes; off < 32; off <<= 1) {
            #pragma unroll
            for (int h = 0; h < HEADS; ++h) {
                const float other_m = __shfl_xor_sync(0xFFFFFFFFu, p.m[h], off);
                const float other_l = __shfl_xor_sync(0xFFFFFFFFu, p.l[h], off);
                const float m = fmaxf(p.m[h], other_m);
                const float mine = p.l[h] > 0.0f ? __expf(p.m[h] - m) : 0.0f;
                const float theirs = other_l > 0.0f ? __expf(other_m - m) : 0.0f;
                #pragma unroll
                for (int i = 0; i < kLaneValues; ++i) {
                    const float other = __shfl_xor_sync(0xFFFFFFFFu, p.o[h][i], off);
                    p.o[h][i] = p.o[h][i] * mine + other * theirs;
                }
                p.l[h] = p.l[h] * mine + other_l * theirs;
                p.m[h] = m;
            }
        }
        if (lane < kLanes) {
            #pragma unroll
            for (int h = 0; h < HEADS; ++h) {
                if (lane == 0) {
                    s_m[warp][h] = p.m[h];
                    s_l[warp][h] = p.l[h];
                }
                #pragma unroll
                for (int i = 0; i < kLaneValues; ++i) {
                    s_o[warp][h][value + i] = p.o[h][i];
                }
            }
        }
    }
    __syncthreads();

    const float o_scale = IS_FP8 ? v_scale * kFp8Factor : 1.0f;
    constexpr int kDimVec4 = HEAD_DIM / 4;
    float4* po4_out = reinterpret_cast<float4*>(partial_o);
    #pragma unroll 1
    for (int at = tid; at < heads * kDimVec4; at += kThreadsPerBlock) {
        const int h = at / kDimVec4;
        const int d4 = at % kDimVec4;
        const int d = d4 * 4;
        const int64_t head = first_out + h;
        float m = -FLT_MAX;
        float l = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        if (kv_len > 0) {
            #pragma unroll
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                m = fmaxf(m, s_m[w][h]);
            }
            const bool with_sink = num_splits == 1 && sinks != nullptr;
            const float sink = with_sink ? sinks[first_head + h] : -FLT_MAX;
            m = fmaxf(m, sink);
            #pragma unroll
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                const float weight = s_l[w][h] > 0.0f ? __expf(s_m[w][h] - m) : 0.0f;
                l += s_l[w][h] * weight;
                o0 += s_o[w][h][d + 0] * weight;
                o1 += s_o[w][h][d + 1] * weight;
                o2 += s_o[w][h][d + 2] * weight;
                o3 += s_o[w][h][d + 3] * weight;
            }
            l += with_sink ? __expf(sink - m) : 0.0f;
        }
        if (num_splits == 1) {
            const float inv = l > 0.0f ? o_scale / l : 0.0f;
            T pack[4] = {
                ayaka::from_float<T>(o0 * inv),
                ayaka::from_float<T>(o1 * inv),
                ayaka::from_float<T>(o2 * inv),
                ayaka::from_float<T>(o3 * inv),
            };
            *reinterpret_cast<uint2*>(out + head * HEAD_DIM + d) = *reinterpret_cast<const uint2*>(pack);
        } else {
            const int64_t part = head * num_splits + split;
            po4_out[part * kDimVec4 + d4] = make_float4(o0 * o_scale, o1 * o_scale, o2 * o_scale, o3 * o_scale);
            if (d4 == 0) {
                partial_m[part] = m;
                partial_l[part] = l;
            }
        }
    }

    if (num_splits > 1 && counters != nullptr) {
        __shared__ int s_arrived;
        const int tile_id = b * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            s_arrived = ayaka::ptx::atomic_add_acquire(&counters[tile_id], 1) + 1;
        }
        __syncthreads();
        if (s_arrived != num_splits) {
            return;
        }
        if (tid == 0) {
            counters[tile_id] = 0;
        }
        if (kv_len <= 0) {
            const T zero = ayaka::from_float<T>(0.0f);
            for (int at = tid; at < heads * HEAD_DIM; at += kThreadsPerBlock) {
                const int h = at / HEAD_DIM;
                const int d = at % HEAD_DIM;
                out[(first_out + h) * HEAD_DIM + d] = zero;
            }
            return;
        }
        // Reuse dead s_o[0..2] and s_l[0]: parallel load of all (pm, pl), then float4 ld.global.cg reduction.
        constexpr int kDimVec4 = HEAD_DIM / 4;
        if (num_splits <= HEAD_DIM) {
            for (int idx = tid; idx < heads * num_splits; idx += kThreadsPerBlock) {
                const int h = idx / num_splits;
                const int s = idx % num_splits;
                const int64_t p = (first_out + h) * num_splits + s;
                s_o[1][h][s] = ayaka::ptx::ld_global_cg_f32(partial_m + p);
                s_o[2][h][s] = ayaka::ptx::ld_global_cg_f32(partial_l + p);
            }
            __syncthreads();
            if (tid < heads) {
                const int h = tid;
                float mg = -FLT_MAX;
                for (int s = 0; s < num_splits; ++s) {
                    if (s_o[2][h][s] > 0.0f) {
                        mg = fmaxf(mg, s_o[1][h][s]);
                    }
                }
                if (sinks != nullptr) {
                    mg = fmaxf(mg, sinks[first_head + h]);
                }
                float lg = 0.0f;
                for (int s = 0; s < num_splits; ++s) {
                    const float ls = s_o[2][h][s];
                    float sc = 0.0f;
                    if (ls > 0.0f && mg > -FLT_MAX) {
                        sc = __expf(s_o[1][h][s] - mg);
                        lg += ls * sc;
                    }
                    s_o[0][h][s] = sc;
                }
                if (sinks != nullptr && mg > -FLT_MAX) {
                    lg += __expf(sinks[first_head + h] - mg);
                }
                s_l[0][h] = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
            }
            __syncthreads();
            const float4* po4 = reinterpret_cast<const float4*>(partial_o);
            #pragma unroll 1
            for (int at = tid; at < heads * kDimVec4; at += kThreadsPerBlock) {
                const int h = at / kDimVec4;
                const int d4 = at % kDimVec4;
                const int64_t head = first_out + h;
                const int64_t base_split = head * num_splits;
                const float inv_l = s_l[0][h];
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int s = 0; s < num_splits; ++s) {
                    const float sc = s_o[0][h][s];
                    if (sc != 0.0f) {
                        const float4 v = ayaka::ptx::ld_global_cg(po4 + (base_split + s) * kDimVec4 + d4);
                        a0 += v.x * sc;
                        a1 += v.y * sc;
                        a2 += v.z * sc;
                        a3 += v.w * sc;
                    }
                }
                T pack[4] = {
                    ayaka::from_float<T>(a0 * inv_l),
                    ayaka::from_float<T>(a1 * inv_l),
                    ayaka::from_float<T>(a2 * inv_l),
                    ayaka::from_float<T>(a3 * inv_l),
                };
                *reinterpret_cast<uint2*>(out + head * HEAD_DIM + d4 * 4) = *reinterpret_cast<const uint2*>(pack);
            }
        } else {
            if (tid < heads) {
                const int h = tid;
                const int64_t base_split = (first_out + h) * num_splits;
                float mg = -FLT_MAX;
                for (int s = 0; s < num_splits; ++s) {
                    if (ayaka::ptx::ld_global_cg_f32(partial_l + base_split + s) > 0.0f) {
                        mg = fmaxf(mg, ayaka::ptx::ld_global_cg_f32(partial_m + base_split + s));
                    }
                }
                if (sinks != nullptr) {
                    mg = fmaxf(mg, sinks[first_head + h]);
                }
                float lg = 0.0f;
                for (int s = 0; s < num_splits; ++s) {
                    const float ls = ayaka::ptx::ld_global_cg_f32(partial_l + base_split + s);
                    if (ls > 0.0f && mg > -FLT_MAX) {
                        lg += ls * __expf(ayaka::ptx::ld_global_cg_f32(partial_m + base_split + s) - mg);
                    }
                }
                if (sinks != nullptr && mg > -FLT_MAX) {
                    lg += __expf(sinks[first_head + h] - mg);
                }
                s_m[0][h] = mg;
                s_l[0][h] = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
            }
            __syncthreads();
            #pragma unroll 1
            for (int at = tid; at < heads * HEAD_DIM; at += kThreadsPerBlock) {
                const int h = at / HEAD_DIM;
                const int d = at % HEAD_DIM;
                const int64_t head = first_out + h;
                const int64_t base_split = head * num_splits;
                const float mg = s_m[0][h];
                const float inv_l = s_l[0][h];
                float acc = 0.0f;
                for (int s = 0; s < num_splits; ++s) {
                    const float ls = ayaka::ptx::ld_global_cg_f32(partial_l + base_split + s);
                    if (ls > 0.0f && mg > -FLT_MAX) {
                        const float sc = __expf(ayaka::ptx::ld_global_cg_f32(partial_m + base_split + s) - mg);
                        acc += ayaka::ptx::ld_global_cg_f32(partial_o + (base_split + s) * HEAD_DIM + d) * sc;
                    }
                }
                out[head * HEAD_DIM + d] = ayaka::from_float<T>(acc * inv_l);
            }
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

// What a launch of paged_decode_group_kernel needs, apart from the types.
struct GroupArgs {
    const void* q;
    const void* k_cache;
    const void* v_cache;
    const int32_t* block_table;
    const int32_t* kv_lengths;
    const float* sinks;
    float* partial_o;
    float* partial_m;
    float* partial_l;
    int32_t* counters;
    void* out;
    int32_t batch;
    int32_t num_heads;
    int32_t num_kv_heads;
    int32_t layout;
    int32_t block_size;
    int32_t max_blocks;
    int32_t num_splits;
    float scale;
    float k_scale;
    float v_scale;
    int32_t window_size;
    cudaStream_t stream;
};

template <typename T, bool IS_FP8, int HEAD_DIM, int HEADS>
void launch_group(const GroupArgs& a) {
    int32_t shift = -1;
    for (int32_t s = 0; s < 31; ++s) {
        if (a.block_size == 1 << s) {
            shift = s;
        }
    }
    const int32_t tiles = (a.num_heads / a.num_kv_heads + HEADS - 1) / HEADS;
    const dim3 grid(a.num_kv_heads * tiles, a.batch, a.num_splits);
    paged_decode_group_kernel<T, IS_FP8, HEAD_DIM, HEADS><<<grid, kThreadsPerBlock, 0, a.stream>>>(
        static_cast<const T*>(a.q), a.k_cache, a.v_cache, a.block_table, a.kv_lengths, a.sinks,
        a.partial_o, a.partial_m, a.partial_l, a.counters, static_cast<T*>(a.out),
        a.num_heads, a.num_kv_heads, a.layout, a.block_size, shift, a.max_blocks, a.num_splits,
        a.scale, a.k_scale, a.v_scale, a.window_size);
}

template <typename T, bool IS_FP8, int HEAD_DIM>
void launch_group_heads(const GroupArgs& a) {
    const int32_t per_kv = a.num_heads / a.num_kv_heads;
    if (per_kv == 1) {
        launch_group<T, IS_FP8, HEAD_DIM, 1>(a);
    } else if (per_kv == 2) {
        launch_group<T, IS_FP8, HEAD_DIM, 2>(a);
    } else if (per_kv <= 4) {
        launch_group<T, IS_FP8, HEAD_DIM, 4>(a);
    } else {
        launch_group<T, IS_FP8, HEAD_DIM, 8>(a);
    }
}

template <typename T, bool IS_FP8>
bool launch_group_dim(const GroupArgs& a, int32_t head_dim) {
    switch (head_dim) {
        case 64:
            launch_group_heads<T, IS_FP8, 64>(a);
            return true;
        case 128:
            launch_group_heads<T, IS_FP8, 128>(a);
            return true;
        case 256:
            launch_group_heads<T, IS_FP8, 256>(a);
            return true;
        default:
            return false;
    }
}

bool aligned(const void* pointer, uintptr_t bytes) {
    return (reinterpret_cast<uintptr_t>(pointer) & (bytes - 1)) == 0;
}

// False when the step needs the other kernel: FP32, 192 values per head, or tensors that are not aligned.
bool launch_groups(const GroupArgs& a, int32_t head_dim, int32_t dtype, bool is_fp8) {
    const uintptr_t cache_bytes = is_fp8 ? 8 : 16;
    if (!aligned(a.q, 16) || !aligned(a.k_cache, cache_bytes) || !aligned(a.v_cache, cache_bytes)) {
        return false;
    }
    if (dtype == AYAKA_DTYPE_BF16) {
        return is_fp8 ? launch_group_dim<__nv_bfloat16, true>(a, head_dim)
                      : launch_group_dim<__nv_bfloat16, false>(a, head_dim);
    }
    if (dtype == AYAKA_DTYPE_FP16) {
        return is_fp8 ? launch_group_dim<__half, true>(a, head_dim) : launch_group_dim<__half, false>(a, head_dim);
    }
    return false;
}

void launch_reduce(const GroupArgs& a, int32_t head_dim, int32_t dtype) {
    const dim3 grid(a.num_heads, a.batch, 1);
    paged_decode_splitkv_reduce_kernel<<<grid, min(head_dim, 256), 0, a.stream>>>(
        a.partial_o, a.partial_m, a.partial_l, a.kv_lengths, a.sinks, a.out,
        a.num_heads, head_dim, a.num_splits, dtype);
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
    int32_t* counters,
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
                partial_o, partial_m, partial_l, nullptr, out,
                num_heads, num_kv_heads, block_size, max_blocks, 1,
                dtype, scale, k_scale, v_scale, window_size);
    } else if (counters != nullptr) {
        paged_decode_splitkv_stage1_kernel<HEAD_DIM, LAYOUT, IS_FP8, false>
            <<<grid, kThreadsPerBlock, 0, stream>>>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, counters, out,
                num_heads, num_kv_heads, block_size, max_blocks, num_splits,
                dtype, scale, k_scale, v_scale, window_size);
    } else {
        paged_decode_splitkv_stage1_kernel<HEAD_DIM, LAYOUT, IS_FP8, false>
            <<<grid, kThreadsPerBlock, 0, stream>>>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, nullptr, out,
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
    int32_t* counters,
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
                partial_o, partial_m, partial_l, counters, out,
                batch, num_heads, num_kv_heads, block_size, max_blocks, num_splits,
                dtype, scale, k_scale, v_scale, window_size, stream);
        } else {
            launch_splitkv<HEAD_DIM, AYAKA_LAYOUT_NHD, false>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, counters, out,
                batch, num_heads, num_kv_heads, block_size, max_blocks, num_splits,
                dtype, scale, k_scale, v_scale, window_size, stream);
        }
    } else if (layout == AYAKA_LAYOUT_HND) {
        if (is_fp8_cache) {
            launch_splitkv<HEAD_DIM, AYAKA_LAYOUT_HND, true>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, counters, out,
                batch, num_heads, num_kv_heads, block_size, max_blocks, num_splits,
                dtype, scale, k_scale, v_scale, window_size, stream);
        } else {
            launch_splitkv<HEAD_DIM, AYAKA_LAYOUT_HND, false>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, counters, out,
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

AYAKA_API int32_t ayaka_paged_decode_splitkv_ex(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const float* sinks,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    int32_t* counters,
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
    const GroupArgs groups{q, k_cache, v_cache, block_table, kv_lengths, sinks, partial_o, partial_m, partial_l,
                           counters, out, batch, num_heads, num_kv_heads, layout, block_size, max_blocks, num_splits,
                           scale, k_scale, v_scale, window_size, cu_stream};
    if ((layout == AYAKA_LAYOUT_NHD || layout == AYAKA_LAYOUT_HND) &&
        launch_groups(groups, head_dim, dtype, is_fp8_cache != 0)) {
        if (num_splits > 1 && counters == nullptr) {
            launch_reduce(groups, head_dim, dtype);
        }
        return cudaGetLastError() == cudaSuccess ? 0 : -3;
    }
    switch (head_dim) {
        case 64:
            return dispatch_layout_fp8<64>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, counters, out,
                batch, num_heads, num_kv_heads, block_size, max_blocks, num_splits,
                layout, dtype, is_fp8_cache, scale, k_scale, v_scale, window_size, cu_stream);
        case 128:
            return dispatch_layout_fp8<128>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, counters, out,
                batch, num_heads, num_kv_heads, block_size, max_blocks, num_splits,
                layout, dtype, is_fp8_cache, scale, k_scale, v_scale, window_size, cu_stream);
        case 192:
            return dispatch_layout_fp8<192>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, counters, out,
                batch, num_heads, num_kv_heads, block_size, max_blocks, num_splits,
                layout, dtype, is_fp8_cache, scale, k_scale, v_scale, window_size, cu_stream);
        case 256:
            return dispatch_layout_fp8<256>(
                q, k_cache, v_cache, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, counters, out,
                batch, num_heads, num_kv_heads, block_size, max_blocks, num_splits,
                layout, dtype, is_fp8_cache, scale, k_scale, v_scale, window_size, cu_stream);
        default:
            return -2;
    }
}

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
    return ayaka_paged_decode_splitkv_ex(
        q, k_cache, v_cache, block_table, kv_lengths, sinks,
        partial_o, partial_m, partial_l, nullptr, out,
        batch, num_heads, num_kv_heads, head_dim, block_size, max_blocks, num_splits,
        layout, dtype, is_fp8_cache, scale, k_scale, v_scale, window_size, stream);
}

}  // extern "C"
