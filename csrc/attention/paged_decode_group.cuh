#pragma once

// The part of decode attention over paged keys and values that does not depend on how its blocks share the work: how a
// warp reads tokens, and the softmax over them for all query heads that share these keys.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"

namespace ayaka {
namespace decode {

constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;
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

// Where the keys and values of one head of a request are.
struct PagedTokens {
    const void* k_cache;
    const void* v_cache;
    const int32_t* blocks;  // of the request
    int64_t block_stride;   // in values, like the two below
    int token_stride;
    int head_at;            // of this lane's values within a token
    int block_size;
    int block_shift;        // log2 of block_size, or -1
};

template <int HEADS>
__device__ __forceinline__ void clear(Partial<HEADS>& p) {
    #pragma unroll
    for (int h = 0; h < HEADS; ++h) {
        p.m[h] = -FLT_MAX;
        p.l[h] = 0.0f;
        #pragma unroll
        for (int i = 0; i < kLaneValues; ++i) {
            p.o[h][i] = 0.0f;
        }
    }
}

// Adds the tokens [tok_start, tok_end) to p, which is then the result of this warp. A group of HEAD_DIM / 8 lanes takes
// kChunkTokens tokens at a time and reads their keys and values together.
template <typename T, bool IS_FP8, int HEAD_DIM, int HEADS>
__device__ __forceinline__ void attend_tokens(
    Partial<HEADS>& p, const float (&qv)[HEADS][kLaneValues], const PagedTokens& from, int tok_start, int tok_end
) {
    // Tokens a group takes at a time. More of them update the maximum less often, which pays once heads share the reads;
    // a single head is bound by memory.
    constexpr int kChunkTokens = HEADS == 1 ? 1 : 4;
    constexpr int kLanes = HEAD_DIM / kLaneValues;
    constexpr int kGroups = 32 / kLanes;  // of a warp
    constexpr int kBlockGroups = kGroups * kWarpsPerBlock;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // All lanes of a warp stay in the loop until its first group is done: the others may run out of tokens in the
    // last turn. Tokens past the end read the last one again and get no weight.
    for (int turn = tok_start + warp * kGroups * kChunkTokens; turn < tok_end; turn += kBlockGroups * kChunkTokens) {
        const int first = turn + lane / kLanes * kChunkTokens;
        CacheRead<T, IS_FP8> keys[kChunkTokens];
        CacheRead<T, IS_FP8> values[kChunkTokens];
        #pragma unroll
        for (int t = 0; t < kChunkTokens; ++t) {
            const int pos = min(first + t, tok_end - 1);
            const int block = from.block_shift >= 0 ? pos >> from.block_shift : pos / from.block_size;
            const int64_t at = from.blocks[block] * from.block_stride +
                               static_cast<int64_t>(pos - block * from.block_size) * from.token_stride + from.head_at;
            keys[t].load(from.k_cache, at);
            values[t].load(from.v_cache, at);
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

    // Join the groups of the warp.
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
}

}  // namespace decode
}  // namespace ayaka
