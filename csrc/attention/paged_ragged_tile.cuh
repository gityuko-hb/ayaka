#pragma once
/*
 * Attention on Tensor Cores for steps with several query rows per request, over keys and values in cache blocks.
 *
 * One block of the grid takes a tile of queries: some neighbouring rows, and the query heads that share a key/value
 * head. Row and head together are a slot; a warp owns 16 of them and keeps their queries and outputs in registers. The
 * block walks once along the cached tokens, so a key is read once for all slots of the tile.
 *
 * The rows of a tile may belong to several requests. The block then walks along the tokens of one request after the
 * other, without a pause between them, and the slots of the others get no weight. The grid therefore depends on the number of rows only, and a CUDA
 * graph can replay it for any distribution of the rows.
 *
 * Tokens are taken in stages of 16, counted from the first token of the request. One stage is copied by cp.async while
 * the block works on the one before. A row gives no weight to tokens it must not see, and that changes no bit of its
 * sums, so its result does not depend on the rows next to it unless the tile is split.
 */

#include <float.h>
#include <math.h>

#include <type_traits>

#include "ayaka_arch.cuh"
#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

namespace ayaka::ragged {

using namespace ayaka::ptx;

struct TileArgs {
    const void* q;
    const void* k_cache;
    const void* v_cache;
    const int32_t* block_table;
    const int32_t* kv_lengths;
    const int32_t* request_of_row;
    const int32_t* row_positions;
    const float* sinks;
    void* out;
    float4* sums;       // [tiles, splits, vectors of a thread, threads], only for split tiles
    int32_t* counters;  // [tiles], zero before the launch and after it
    int32_t total_rows;
    int32_t num_heads;
    int32_t num_kv_heads;
    int32_t max_blocks;
    int32_t layout;
    int32_t block_size;
    int32_t block_shift;  // log2(block_size), or -1
    int32_t window_size;  // 0 for none
    int32_t tile_heads;
    int32_t tile_rows;
    int32_t splits;
    float k_factor;  // of a score
    float v_factor;  // of an output
};

// Measured on an L4: longer stages and more buffers were slower, for few rows and for many.
constexpr int kStageTokens = 16;
constexpr int kBuffers = 2;

constexpr int kMaxSplits = 8;
constexpr int kSplitStages = 4;  // the least a block of a split tile does

// Below every score, and far enough above -FLT_MAX that exp(-FLT_MAX - kNoScore) is zero.
constexpr float kNoScore = -1e30f;

template <typename T>
__device__ __forceinline__ uint32_t pack_pair(float a, float b);
template <>
__device__ __forceinline__ uint32_t pack_pair<__nv_bfloat16>(float a, float b) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}
template <>
__device__ __forceinline__ uint32_t pack_pair<__half>(float a, float b) {
    const __half2 p = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}

// Two E4M3 values, in the low byte of each half, as FP16 numbers 256 times too small: the same bits at the place FP16
// has them, with another exponent bias. kFp8Factor belongs into the scale.
constexpr float kFp8Factor = 256.0f;
__device__ __forceinline__ uint32_t fp8_low(uint32_t r) {
    return ((r & 0x007F007Fu) << 7) | ((r & 0x00800080u) << 8);
}
__device__ __forceinline__ uint32_t fp8_high(uint32_t r) {
    return ((r & 0x7F007F00u) >> 1) | (r & 0x80008000u);
}

// Sum and maximum over the 4 lanes that hold the scores of a slot.
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v + __shfl_xor_sync(0xFFFFFFFFu, v, 2);
}

// T is the type of the queries and the output. Keys and values have it too, or they are E4M3 and are multiplied as
// FP16. Inside a fragment the channels of E4M3 are ordered by the byte that a register keeps them in; the output undoes
// that.
template <typename T, bool IS_FP8, int HEAD_DIM, int WARPS>
__global__ void paged_ragged_tile_kernel(const TileArgs a) {
#if AYAKA_HAS_SM80
    using M = std::conditional_t<IS_FP8, __half, T>;
    constexpr int kThreads = WARPS * 32;
    constexpr int kSlots = WARPS * 16;
    constexpr int kGroups = HEAD_DIM / 8;  // of 8 channels
    constexpr int kValueBytes = IS_FP8 ? 1 : 2;
    constexpr int kVecs = HEAD_DIM * kValueBytes / 16;  // 16-byte words of a token
    constexpr int kCopies = (kStageTokens * kVecs + kThreads - 1) / kThreads;
    // 16 spare bytes: the 8 rows that ldmatrix reads together lie on different banks.
    constexpr int kPitch = HEAD_DIM * kValueBytes + 16;

    __shared__ __align__(16) uint8_t s_kv[2][kBuffers][kStageTokens][kPitch];
    __shared__ int s_request[kSlots];
    __shared__ int s_cached[kSlots];
    __shared__ int s_first[kSlots];
    __shared__ int s_last[kSlots];
    // Of the rows of one request, at the index of the first of them: the row after the last one, and the first and
    // last stage any of them sees.
    __shared__ int s_to[kSlots];
    __shared__ int s_lowest[kSlots];
    __shared__ int s_highest[kSlots];
    __shared__ int64_t s_at[kSlots];  // where the vector of a slot starts, or -1. Too long-lived for a register

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int per_kv = a.num_heads / a.num_kv_heads;
    const int head_tiles = (per_kv + a.tile_heads - 1) / a.tile_heads;
    // Blocks start in the order of x. The last rows see the most tokens and come first; all rows of a key/value head
    // follow each other, while its keys are still in L2.
    const int first_row = static_cast<int>(gridDim.x - 1 - blockIdx.x) * a.tile_rows;
    const int rows = min(a.tile_rows, a.total_rows - first_row);
    const int kv_h = blockIdx.y / head_tiles;
    const int first_head = kv_h * per_kv + blockIdx.y % head_tiles * a.tile_heads;
    const int heads = min(a.tile_heads, (kv_h + 1) * per_kv - first_head);

    // The tokens every row sees, first to last.
    if (tid < rows) {
        const int request = a.request_of_row[first_row + tid];
        const int cached = a.kv_lengths[request];
        const int last = min(a.row_positions[first_row + tid], cached - 1);
        s_request[tid] = request;
        s_cached[tid] = cached;
        s_last[tid] = last;
        s_first[tid] = a.window_size > 0 && last >= a.window_size ? last - a.window_size + 1 : 0;
    }

    // This lane works on slots g and g + 8 of its warp.
    int row_of[2];
    bool used[2];
    int64_t at[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int slot = warp * 16 + i * 8 + g;
        const int head = slot % a.tile_heads;
        row_of[i] = slot / a.tile_heads;
        used[i] = row_of[i] < rows && head < heads;
        const int64_t row = static_cast<int64_t>(first_row) + row_of[i];
        at[i] = used[i] ? (row * a.num_heads + first_head + head) * HEAD_DIM : 0;
        if (c == 0) {
            s_at[slot] = used[i] ? at[i] : -1;
        }
    }
    uint32_t q[HEAD_DIM / 16][4];
    #pragma unroll
    for (int s = 0; s < HEAD_DIM / 16; ++s) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            if constexpr (IS_FP8) {
                const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const T*>(a.q) + at[i] + s * 16 + c * 4);
                const T* v = reinterpret_cast<const T*>(&raw);
                q[s][i] = used[i] ? pack_pair<M>(to_float(v[0]), to_float(v[2])) : 0u;
                q[s][i + 2] = used[i] ? pack_pair<M>(to_float(v[1]), to_float(v[3])) : 0u;
            } else {
                const T* v = static_cast<const T*>(a.q) + at[i] + s * 16 + c * 2;
                q[s][i] = used[i] ? *reinterpret_cast<const uint32_t*>(v) : 0u;
                q[s][i + 2] = used[i] ? *reinterpret_cast<const uint32_t*>(v + 8) : 0u;
            }
        }
    }
    __syncthreads();

    if (tid < rows && (tid == 0 || s_request[tid] != s_request[tid - 1])) {
        int to = tid + 1;
        int lowest = s_first[tid];
        int highest = s_last[tid];
        #pragma unroll 1
        for (; to < rows && s_request[to] == s_request[tid]; ++to) {
            lowest = min(lowest, s_first[to]);
            highest = max(highest, s_last[to]);
        }
        s_to[tid] = to;
        s_lowest[tid] = lowest / kStageTokens;
        s_highest[tid] = highest < 0 ? lowest / kStageTokens - 1 : highest / kStageTokens;
    }
    __syncthreads();

    // The stages of all requests in a row. A tile over few tokens uses fewer splits than there are blocks for it: to
    // meet costs more than it saves. The blocks of a tile all come to the same number.
    int stages = 0;
    #pragma unroll 1
    for (int from = 0; from < rows; from = s_to[from]) {
        stages += s_highest[from] - s_lowest[from] + 1;
    }
    const int splits = max(1, min(a.splits, stages / kSplitStages));
    if (static_cast<int>(blockIdx.z) >= splits) {
        return;
    }
    const int per_split = (stages + splits - 1) / splits;

    // The next stage this block copies: one of the request whose rows start at `from`, with `left` stages to go.
    struct Walk {
        int from;
        int stage;
        int left;
        int highest;  // stage of the request
        int cached;   // tokens of the request
        int blocks;   // where its row of the block table starts
    };
    // 256 channels leave no registers for the last two, which are read again for every stage.
    constexpr bool kReadAgain = HEAD_DIM > 192;
    Walk next = {0, s_lowest[0], stages, s_highest[0], s_cached[0], s_request[0] * a.max_blocks};
    const auto skip = [&](int by) {
        next.left -= by;
        next.stage += by;
        #pragma unroll 1
        while (next.left > 0 && next.stage > next.highest) {
            by = next.stage - next.highest - 1;
            next.from = s_to[next.from];
            next.stage = s_lowest[next.from] + by;
            next.highest = s_highest[next.from];
            next.cached = s_cached[next.from];
            next.blocks = s_request[next.from] * a.max_blocks;
        }
    };

    float m[2] = {kNoScore, kNoScore};
    float l[2] = {0.0f, 0.0f};
    float o[kGroups][4];
    #pragma unroll
    for (int i = 0; i < kGroups * 4; ++i) {
        o[i / 4][i % 4] = 0.0f;
    }

    const int token_stride = (a.layout == AYAKA_LAYOUT_NHD ? a.num_kv_heads : 1) * HEAD_DIM;

    int64_t place = 0;  // of the first token of that stage in the cache
    const auto look_up = [&]() {
        if (next.left > 0) {
            const int token = next.stage * kStageTokens;
            const int block = a.block_shift >= 0 ? token >> a.block_shift : token / a.block_size;
            const int blocks = kReadAgain ? s_request[next.from] * a.max_blocks : next.blocks;
            const int64_t cache_block = a.block_table[blocks + block];
            const int head_at = kv_h * (a.layout == AYAKA_LAYOUT_NHD ? 1 : a.block_size) * HEAD_DIM;
            place = cache_block * (a.block_size * a.num_kv_heads * HEAD_DIM) +
                    ((token - block * a.block_size) * token_stride + head_at);
        }
    };
    const auto copy_next = [&](int buf) {
        // Tokens that are not cached yet become zero: old memory may hold anything, also NaN.
        const int cached = (kReadAgain ? s_cached[next.from] : next.cached) - next.stage * kStageTokens;
        #pragma unroll
        for (int i = 0; i < kCopies; ++i) {
            const int v = tid + i * kThreads;
            if (kStageTokens * kVecs % kThreads == 0 || v < kStageTokens * kVecs) {
                const int token = v / kVecs;
                const int byte = v % kVecs * 16;
                const int64_t source = (place + token * token_stride) * kValueBytes + byte;
                cp_async_cg_16(
                    &s_kv[0][buf][token][byte], static_cast<const uint8_t*>(a.k_cache) + source, token < cached
                );
                cp_async_cg_16(
                    &s_kv[1][buf][token][byte], static_cast<const uint8_t*>(a.v_cache) + source, token < cached
                );
            }
        }
        cp_async_commit();
        skip(1);
        look_up();  // one stage ahead of the copy
    };

    skip(static_cast<int>(blockIdx.z) * per_split);
    next.left = min(next.left, per_split);
    look_up();
    int buf = 0;
    int seen_from = -1;  // the request see_first and see_last are about
    bool busy = false;
    int see_first[2];
    int see_last[2];
    // The stage that is worked on while the next one is copied.
    bool more = next.left > 0;
    int from = next.from;
    int stage = next.stage;
    if (more) {
        copy_next(0);
    }
    #pragma unroll 1
    while (more) {
        cp_async_wait<0>();
        // One barrier for two things: this stage is visible, and nobody still reads the other buffer.
        __syncthreads();
        more = next.left > 0;
        const int then_from = next.from;
        const int then_stage = next.stage;
        if (more) {
            copy_next(buf ^ 1);
        }
        if (from != seen_from) {
            seen_from = from;
            const int to = s_to[from];
            busy = warp * 16 / a.tile_heads < to && (warp * 16 + 15) / a.tile_heads >= from;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const bool mine = used[i] && row_of[i] >= from && row_of[i] < to;
                see_first[i] = mine ? s_first[row_of[i]] : 0;
                see_last[i] = mine ? s_last[row_of[i]] : -1;
            }
        }
        if (busy) {
            // Scores of 8 tokens each, as an MMA leaves them: slot g with tokens 2c and 2c + 1, then slot g + 8.
            float score[2][4];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                score[i / 4][i % 4] = 0.0f;
            }
            if constexpr (IS_FP8) {
                const int line = (lane & 7) + ((lane >> 3) & 1) * 8;
                const int byte = (lane >> 4) * 16;
                #pragma unroll
                for (int s = 0; s < HEAD_DIM / 32; ++s) {
                    uint32_t k[4];
                    ldmatrix_x4(k, &s_kv[0][buf][line][byte + s * 32]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t(&qs)[4] = q[s * 2 + i / 2];
                        float(&d)[4] = score[i % 2];
                        mma_m16n8k16<M>(
                            d[0], d[1], d[2], d[3], qs[0], qs[1], qs[2], qs[3], fp8_low(k[i]), fp8_high(k[i])
                        );
                    }
                }
            } else {
                const int line = (lane & 7) + (lane >> 4) * 8;
                const int byte = ((lane >> 3) & 1) * 16;
                #pragma unroll
                for (int s = 0; s < HEAD_DIM / 16; ++s) {
                    uint32_t k[4];
                    ldmatrix_x4(k, &s_kv[0][buf][line][byte + s * 32]);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float(&d)[4] = score[i];
                        mma_m16n8k16<M>(
                            d[0], d[1], d[2], d[3], q[s][0], q[s][1], q[s][2], q[s][3], k[2 * i], k[2 * i + 1]
                        );
                    }
                }
            }

            float top[2] = {m[0], m[1]};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int token = stage * kStageTokens + i / 4 * 8 + 2 * c + (i & 1);
                const int slot = (i >> 1) & 1;
                const bool seen = token >= see_first[slot] && token <= see_last[slot];
                float& s = score[i / 4][i % 4];
                s = seen ? s * a.k_factor : -FLT_MAX;
                top[slot] = fmaxf(top[slot], s);
            }
            float keep[2];
            float sum[2] = {0.0f, 0.0f};
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                top[i] = quad_max(top[i]);
                keep[i] = __expf(m[i] - top[i]);
                m[i] = top[i];
            }
            uint32_t w[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int slot = i & 1;
                float(&pair)[4] = score[i / 2];
                const float w0 = __expf(pair[slot * 2] - m[slot]);
                const float w1 = __expf(pair[slot * 2 + 1] - m[slot]);
                sum[slot] += w0 + w1;
                w[i] = pack_pair<M>(w0, w1);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                l[i] = l[i] * keep[i] + quad_sum(sum[i]);
            }
            #pragma unroll
            for (int i = 0; i < kGroups * 4; ++i) {
                o[i / 4][i % 4] *= keep[(i >> 1) & 1];
            }

            const int line = (lane & 7) + ((lane >> 3) & 1) * 8;
            const int byte = (lane >> 4) * 16;
            #pragma unroll
            for (int s = 0; s < kVecs / 2; ++s) {
                uint32_t v[4];
                ldmatrix_x4_trans(v, &s_kv[1][buf][line][byte + s * 32]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if constexpr (IS_FP8) {  // even, then odd channels of 16
                        float(&d)[4] = o[s * 4 + i];
                        const uint32_t v0 = v[i / 2 * 2];
                        const uint32_t v1 = v[i / 2 * 2 + 1];
                        mma_m16n8k16<M>(
                            d[0], d[1], d[2], d[3], w[0], w[1], w[2], w[3],
                            i & 1 ? fp8_high(v0) : fp8_low(v0), i & 1 ? fp8_high(v1) : fp8_low(v1)
                        );
                    } else if (i < 2) {
                        float(&d)[4] = o[s * 2 + i];
                        mma_m16n8k16<M>(d[0], d[1], d[2], d[3], w[0], w[1], w[2], w[3], v[2 * i], v[2 * i + 1]);
                    }
                }
            }
        }
        from = then_from;
        stage = then_stage;
        buf ^= 1;
    }

    if (splits > 1) {
        __shared__ int s_arrived;
        const int tile = blockIdx.y * gridDim.x + blockIdx.x;  // few enough that 32 bits count their vectors
        const auto vector = [&](int split, int i) {
            return a.sums + ((tile * a.splits + split) * (kGroups + 1) + i) * kThreads + tid;
        };
        #pragma unroll
        for (int i = 0; i < kGroups; ++i) {
            *vector(blockIdx.z, i) = make_float4(o[i][0], o[i][1], o[i][2], o[i][3]);
        }
        if (c == 0) {  // the 4 lanes of a slot agree on these
            *vector(blockIdx.z, kGroups) = make_float4(m[0], m[1], l[0], l[1]);
        }
        __threadfence();  // the sums of this block are visible before it counts itself
        __syncthreads();
        if (tid == 0) {
            s_arrived = atomicAdd(&a.counters[tile], 1) + 1;
        }
        __syncthreads();
        if (s_arrived != splits) {
            return;
        }
        __threadfence();
        if (tid == 0) {
            a.counters[tile] = 0;
        }
        // Always in the order of the tokens. The buffers of the keys are free by now.
        float4* s_ends = reinterpret_cast<float4*>(s_kv);
        static_assert(sizeof(s_kv) >= sizeof(float4) * WARPS * 8 * kMaxSplits);
        const int ends = warp * 8 + g;
        if (c == 0) {
            #pragma unroll 1
            for (int split = 0; split < splits; ++split) {
                s_ends[split * WARPS * 8 + ends] = ld_global_cg(vector(split, kGroups));
            }
        }
        __syncwarp();
        m[0] = m[1] = kNoScore;
        #pragma unroll 1
        for (int split = 0; split < splits; ++split) {
            const float4 end = s_ends[split * WARPS * 8 + ends];
            m[0] = fmaxf(m[0], end.x);
            m[1] = fmaxf(m[1], end.y);
        }
        l[0] = l[1] = 0.0f;
        #pragma unroll
        for (int i = 0; i < kGroups * 4; ++i) {
            o[i / 4][i % 4] = 0.0f;
        }
        #pragma unroll 1
        for (int split = 0; split < splits; ++split) {
            const float4 end = s_ends[split * WARPS * 8 + ends];
            const float keep[2] = {__expf(end.x - m[0]), __expf(end.y - m[1])};
            l[0] = fmaf(end.z, keep[0], l[0]);
            l[1] = fmaf(end.w, keep[1], l[1]);
            #pragma unroll
            for (int i = 0; i < kGroups; ++i) {
                const float4 part = ld_global_cg(vector(split, i));
                o[i][0] = fmaf(part.x, keep[0], o[i][0]);
                o[i][1] = fmaf(part.y, keep[0], o[i][1]);
                o[i][2] = fmaf(part.z, keep[1], o[i][2]);
                o[i][3] = fmaf(part.w, keep[1], o[i][3]);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int slot = warp * 16 + i * 8 + g;
        if (s_at[slot] < 0) {
            continue;
        }
        float weights = l[i];
        float keep = 1.0f;
        if (a.sinks != nullptr) {
            const float sink = a.sinks[s_at[slot] / HEAD_DIM % a.num_heads];
            const float top = fmaxf(m[i], sink);
            keep = __expf(m[i] - top);
            weights = weights * keep + __expf(sink - top);
        }
        const float factor = l[i] > 0.0f ? a.v_factor * keep / weights : 0.0f;
        T* out = static_cast<T*>(a.out) + s_at[slot];
        if constexpr (IS_FP8) {
            #pragma unroll
            for (int s = 0; s < kGroups; s += 2) {
                const float(&even)[4] = o[s];
                const float(&odd)[4] = o[s + 1];
                uint2 four;
                four.x = pack_pair<T>(even[i * 2] * factor, odd[i * 2] * factor);
                four.y = pack_pair<T>(even[i * 2 + 1] * factor, odd[i * 2 + 1] * factor);
                *reinterpret_cast<uint2*>(out + s * 8 + c * 4) = four;
            }
        } else {
            #pragma unroll
            for (int s = 0; s < kGroups; ++s) {
                *reinterpret_cast<uint32_t*>(out + s * 8 + c * 2) =
                    pack_pair<T>(o[s][i * 2] * factor, o[s][i * 2 + 1] * factor);
            }
        }
    }
#endif
}

// How the rows and heads of a step are cut into tiles. It depends on the shape and the GPU only: a CUDA graph and an
// eager step with the same number of rows add in the same order.
struct TilePlan {
    int warps = 1;
    int tile_heads = 1;
    int tile_rows = 1;
    int row_tiles = 0;
    int kv_tiles = 0;
    int splits = 1;
};

// Blocks of split tiles that a GPU is given at a time.
inline int split_blocks() {
    return 4 * cached_sm_count();
}

inline int64_t split_counter_bytes() {
    return (static_cast<int64_t>(split_blocks()) * 4 + 127) / 128 * 128;
}

inline TilePlan plan_tiles(int total_rows, int num_requests, int num_heads, int num_kv_heads, int head_dim) {
    TilePlan plan;
    const int per_kv = num_heads / num_kv_heads;
    plan.tile_heads = min(per_kv, 16);
    const int slots = total_rows * plan.tile_heads;
    // Measured on an L4. Wide tiles read the keys less often, which pays for a long chunk. Few rows, or the rows of many
    // requests, leave most of a wide tile idle. A single warp needs too many registers for 256 channels.
    if (slots <= 16 && head_dim <= 192) {
        plan.warps = 1;
    } else if (slots < 256 || total_rows < 16 * num_requests) {
        plan.warps = 2;
    } else {
        plan.warps = 4;
    }
    plan.tile_rows = plan.warps * 16 / plan.tile_heads;
    plan.row_tiles = (total_rows + plan.tile_rows - 1) / plan.tile_rows;
    plan.kv_tiles = num_kv_heads * ((per_kv + plan.tile_heads - 1) / plan.tile_heads);
    const int64_t tiles = static_cast<int64_t>(plan.row_tiles) * plan.kv_tiles;
    while (plan.splits < kMaxSplits && tiles * plan.splits * 2 <= split_blocks()) {
        plan.splits *= 2;
    }
    return plan;
}

inline bool has_tiles(int num_heads, int num_kv_heads, int head_dim, int block_size, int dtype) {
    return num_heads > 0 && num_kv_heads > 0 && num_heads % num_kv_heads == 0 &&
           (head_dim == 64 || head_dim == 128 || head_dim == 192 || head_dim == 256) && block_size > 0 &&
           block_size % 16 == 0 && (dtype == AYAKA_DTYPE_BF16 || dtype == AYAKA_DTYPE_FP16);
}

}  // namespace ayaka::ragged
