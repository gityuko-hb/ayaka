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
 *
 * Sealed SealKV blocks hold rotated keys and values with 2 or 4 bits a channel. The kernel for them rotates the queries
 * once, works on rotated numbers, and rotates the outputs back at the end. A stage is one cache block then: its record
 * is decoded, or its raw keys and values are rotated, once for all slots of the tile.
 *
 * Requests that start with the same prompt point to the same cache blocks. For decode steps there is a variant that
 * walks along such tokens once for all requests of the tile that have them, and then along the rest of each request.
 * A row adds its tokens in the same order as without it.
 */

#include <float.h>
#include <math.h>

#include <type_traits>

#include "ayaka_arch.cuh"
#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"
#include "ayaka_pairs.cuh"
#include "ayaka_sealkv.cuh"

namespace ayaka::ragged {

using namespace ayaka::ptx;

struct TileArgs {
    const void* q;
    const void* k_cache;
    const void* v_cache;
    const uint8_t* sealed_k;  // these three only for a cache with sealed blocks
    const uint8_t* sealed_v;
    const float* signs;
    const int32_t* block_table;
    const int32_t* kv_lengths;
    const int32_t* request_of_row;
    const int32_t* row_positions;
    const int32_t* groups;  // [3, rows], only for shared tokens: see paged_ragged_tile_kernel
    const float* sinks;
    void* out;
    float4* sums;       // [tiles, splits, vectors of a thread, threads], only for split tiles
    int32_t* counters;  // [tiles], zero before the launch and after it
    int32_t total_rows;
    int32_t num_heads;
    int32_t num_kv_heads;
    int32_t max_blocks;
    int32_t layout;
    int32_t dtype;  // of the queries, the raw keys and values, and the output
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

// The same for a type that is only known when the kernel runs. A selection, because a branch for every value costs more
// than the rotations around it.
__device__ __forceinline__ float2 unpack_pair(uint32_t bits, bool bf16) {
    const float2 h = __half22float2(*reinterpret_cast<const __half2*>(&bits));
    return make_float2(
        bf16 ? __uint_as_float(bits << 16) : h.x, bf16 ? __uint_as_float(bits & 0xFFFF0000u) : h.y
    );
}
__device__ __forceinline__ uint32_t pack_pair(float a, float b, bool bf16) {
    const uint32_t h = pack_pair<__half>(a, b);
    return bf16 ? pack_pair<__nv_bfloat16>(a, b) : h;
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

// What the cache holds. MmaType is what the Tensor Cores multiply.
//
// Raw keys are bound by memory, so a tile over them gains nothing from more than 8 splits. Sealed ones are 4 times
// smaller and bound by the work on them.
template <typename T>
struct RawCache {
    static constexpr int kMaxSplits = 8;
    using MmaType = T;
    static constexpr bool kFp8 = false;
    static constexpr bool kSealed = false;
};
struct Fp8Cache {
    static constexpr int kMaxSplits = 8;
    using MmaType = __half;
    static constexpr bool kFp8 = true;
    static constexpr bool kSealed = false;
};
// Raw and sealed blocks. A format is the number of bits of a channel, plus 100 if two channels share a code.
template <int K_FORMAT, int V_FORMAT>
struct SealedCache {
    static constexpr int kMaxSplits = 16;
    using MmaType = __half;
    static constexpr bool kFp8 = false;
    static constexpr bool kSealed = true;
    static constexpr int kKeys = K_FORMAT;
    static constexpr int kValues = V_FORMAT;
};
enum StageKind { kNothing, kRawStage, kSealedStage };

// The channels a lane holds of a vector while it is rotated: in chunk n, R neighbours from lane * R on. Rotations of 64
// or a power of two of channels are done on their own, 192 channels are three of 64.
template <int HEAD_DIM>
struct LaneShare {
    static constexpr int kChunks = HEAD_DIM == 192 ? 3 : 1;
    static constexpr int R = HEAD_DIM / kChunks / 32;
    static constexpr int kCount = kChunks * R;
    __device__ __forceinline__ static int channel(int i, int lane) { return i / R * 32 * R + lane * R + i % R; }
};

// The orthonormal rotation of SealKV on N vectors at a time, so that they wait for their shuffles together.
template <int HEAD_DIM, int N>
__device__ __forceinline__ void rotate(float (&v)[N][LaneShare<HEAD_DIM>::kCount], int lane) {
    using Share = LaneShare<HEAD_DIM>;
    #pragma unroll
    for (int stride = 1; stride < Share::R; stride <<= 1) {
        #pragma unroll
        for (int i = 0; i < N * Share::kCount; ++i) {
            const int j = i % Share::kCount;
            if ((j & stride) == 0) {
                const float a = v[i / Share::kCount][j];
                const float b = v[i / Share::kCount][j + stride];
                v[i / Share::kCount][j] = a + b;
                v[i / Share::kCount][j + stride] = a - b;
            }
        }
    }
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float sign = (lane & mask) != 0 ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < N * Share::kCount; ++i) {
            float& x = v[i / Share::kCount][i % Share::kCount];
            x = fmaf(x, sign, __shfl_xor_sync(0xFFFFFFFFu, x, mask));
        }
    }
    const float norm = rsqrtf(static_cast<float>(32 * Share::R));
    #pragma unroll
    for (int i = 0; i < N * Share::kCount; ++i) {
        v[i / Share::kCount][i % Share::kCount] *= norm;
    }
}

// 8 channels of a row of codes. All lanes of a warp call it together, each with a table entry of its own in `lut`.
template <int FORMAT>
__device__ __forceinline__ void decode_codes(const uint8_t* row, uint32_t lut, int group, float (&z)[8]) {
    if constexpr (FORMAT >= 100) {
        sealkv::load_pairs<FORMAT % 100>(row, lut, group * 8, z);
    } else {
        const uint32_t codes = FORMAT == 4 ? reinterpret_cast<const uint32_t*>(row)[group]
                                           : reinterpret_cast<const uint16_t*>(row)[group];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            z[j] = __uint_as_float(__shfl_sync(0xFFFFFFFFu, lut, codes >> (j * FORMAT) & ((1 << FORMAT) - 1)));
        }
    }
}
template <int FORMAT>
__device__ __forceinline__ uint32_t table_entry(int lane) {
    if constexpr (FORMAT >= 100) {
        return FORMAT == 104 ? sealkv::octant32[lane] : sealkv::free16[lane & 15];
    } else {
        return __float_as_uint(FORMAT == 4 ? sealkv::kLloydMax4[lane & 15] : sealkv::kLloydMax2[lane & 3]);
    }
}

template <typename Cache, int HEAD_DIM>
__host__ __device__ constexpr int record_bytes(int which) {
    if constexpr (Cache::kSealed) {
        // Codes and scales of 16 tokens, and the mean of the block: see block_total_bytes.
        const int bits = (which == 0 ? Cache::kKeys : Cache::kValues) % 100;
        return (16 * (HEAD_DIM * bits / 8) + 32 + HEAD_DIM / 2 + 2 + 15) / 16 * 16;
    } else {
        return 0;
    }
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

// A sealed block as FP16: scale of the token * code + mean of the channel.
template <int FORMAT, int HEAD_DIM, int THREADS, int UNROLL, int PITCH>
__device__ __forceinline__ void decode_record(const uint8_t* record, uint8_t (&lines)[kStageTokens][PITCH], int tid) {
    constexpr int kBits = FORMAT % 100;
    constexpr int kRowBytes = HEAD_DIM * kBits / 8;
    constexpr int kScales = kStageTokens * kRowBytes;
    constexpr int kMeans = kScales + kStageTokens * 2;
    constexpr int kMeanScale = kMeans + HEAD_DIM / 2;
    constexpr int kGroups = HEAD_DIM / 8;  // of 8 channels
    static_assert(kStageTokens * kGroups % THREADS == 0);
    // A thread keeps to the same channels if it can, and reads their mean once, if there are registers for it.
    constexpr bool kKeeps = THREADS % kGroups == 0 && HEAD_DIM <= 128;
    const uint32_t lut = table_entry<FORMAT>(tid & 31);
    const float mean_scale = __half2float(*reinterpret_cast<const __half*>(record + kMeanScale));
    const auto mean_of = [&](uint32_t means, int j) {
        return mean_scale * static_cast<float>(static_cast<int>(means >> (4 * j) & 15u) - 8);
    };
    float mean[8];
    if (kKeeps) {
        const uint32_t means = reinterpret_cast<const uint32_t*>(record + kMeans)[tid % kGroups];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            mean[j] = mean_of(means, j);
        }
    }
    #pragma unroll UNROLL
    for (int at = tid; at < kStageTokens * kGroups; at += THREADS) {
        const int token = at / kGroups;
        const int group = at % kGroups;
        const uint32_t means = kKeeps ? 0u : reinterpret_cast<const uint32_t*>(record + kMeans)[group];
        float z[8];
        decode_codes<FORMAT>(record + token * kRowBytes, lut, group, z);
        const float scale = __half2float(reinterpret_cast<const __half*>(record + kScales)[token]);
        uint32_t pairs[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            pairs[j] = pack_pair<__half>(
                fmaf(z[2 * j], scale, kKeeps ? mean[2 * j] : mean_of(means, 2 * j)),
                fmaf(z[2 * j + 1], scale, kKeeps ? mean[2 * j + 1] : mean_of(means, 2 * j + 1))
            );
        }
        reinterpret_cast<uint4*>(lines[token])[group] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
    }
}

// T is the type of the queries and the output, except for a cache with sealed blocks, which reads it from the arguments.
// Inside a fragment the channels of E4M3 are ordered by the byte that a register keeps them in; the output undoes that.
//
// SHARED: a decode step, one row per request, in which groups of requests begin with the same cache blocks. Three
// numbers belong to each place in the grid: the row that is worked on there, or -1 for none, the place where its group
// begins, and the stages that all of the group have in common. The places of a group follow each other.
template <typename T, typename Cache, int HEAD_DIM, int WARPS, bool SHARED = false>
__global__ void paged_ragged_tile_kernel(const TileArgs a) {
#if AYAKA_HAS_SM80
    using M = typename Cache::MmaType;
    constexpr bool IS_FP8 = Cache::kFp8;
    constexpr bool kSealed = Cache::kSealed;
    constexpr int kThreads = WARPS * 32;
    constexpr int kSlots = WARPS * 16;
    constexpr int kGroups = HEAD_DIM / 8;  // of 8 channels
    constexpr int kValueBytes = IS_FP8 ? 1 : 2;
    constexpr int kVecs = HEAD_DIM * kValueBytes / 16;  // 16-byte words of a token
    constexpr int kCopies = (kStageTokens * kVecs + kThreads - 1) / kThreads;
    // 16 spare bytes: the 8 rows that ldmatrix reads together lie on different banks.
    constexpr int kPitch = HEAD_DIM * kValueBytes + 16;

    __shared__ __align__(16) uint8_t s_kv[2][kBuffers][kStageTokens][kPitch];
    // Records of sealed blocks, before they are decoded into s_kv. `if constexpr` cannot declare shared memory.
    constexpr int kKeyBytes = record_bytes<Cache, HEAD_DIM>(0);
    constexpr int kRecordBytes = kKeyBytes + record_bytes<Cache, HEAD_DIM>(1);
    __shared__ __align__(16) uint8_t s_record[kBuffers][kSealed ? kRecordBytes : 16];
    using Share = LaneShare<HEAD_DIM>;
    const bool bf16 = a.dtype == AYAKA_DTYPE_BF16;
    __shared__ int s_request[kSlots];
    __shared__ int s_cached[kSlots];
    __shared__ int s_first[kSlots];
    __shared__ int s_last[kSlots];
    // A run is some stages that the rows [from, to) of the tile see. The rows of one request are a run, at the index of
    // the first of them: the row after the last one, and the first and last stage any of them sees. With shared tokens
    // row n has two runs: 2n for what its group has in common, if it is the first of them in the tile, and 2n + 1 for
    // its own tokens.
    constexpr int kRuns = SHARED ? 2 * kSlots : kSlots;
    __shared__ int s_to[kSlots];
    __shared__ int s_lowest[kRuns];
    __shared__ int s_highest[kRuns];
    const auto row_from = [&](int run) { return SHARED ? run >> 1 : run; };
    const auto row_to = [&](int run) { return SHARED && (run & 1) ? (run >> 1) + 1 : s_to[row_from(run)]; };
    const auto run_after = [&](int run) { return SHARED ? run + 1 : s_to[run]; };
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
    const auto row_at = [&](int place) { return SHARED ? a.groups[first_row + place] : first_row + place; };

    // The tokens every row sees, first to last.
    if (SHARED && tid < rows) {
        const int request = row_at(tid);
        const int cached = request < 0 ? 0 : a.kv_lengths[request];
        s_request[tid] = request;
        s_cached[tid] = cached;
        s_last[tid] = cached - 1;
        s_first[tid] = 0;
    } else if (tid < rows) {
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
        used[i] = row_of[i] < rows && head < heads && (!SHARED || row_at(row_of[i]) >= 0);
        const int64_t row = SHARED && used[i] ? row_at(row_of[i]) : static_cast<int64_t>(first_row) + row_of[i];
        at[i] = used[i] ? (row * a.num_heads + first_head + head) * HEAD_DIM : 0;
        if (c == 0) {
            s_at[slot] = used[i] ? at[i] : -1;
        }
    }
    uint32_t q[HEAD_DIM / 16][4];
    float signs[Share::kCount];
    const auto read_signs = [&](float (&into)[Share::kCount]) {
        #pragma unroll
        for (int i = 0; i < Share::kCount; ++i) {
            into[i] = a.signs[Share::channel(i, lane)];
        }
    };
    if constexpr (kSealed) {
        read_signs(signs);
        // The buffers of the keys have room for the rotated queries.
        __half* s_q = reinterpret_cast<__half*>(s_kv) + warp * 16 * HEAD_DIM;
        constexpr int kBatch = 8;
        #pragma unroll 1
        for (int first = 0; first < 16; first += kBatch) {
            float v[kBatch][Share::kCount];
            #pragma unroll
            for (int n = 0; n < kBatch; ++n) {
                const int slot = warp * 16 + first + n;
                const int head = slot % a.tile_heads;
                const int row = slot / a.tile_heads;
                const bool mine = row < rows && head < heads;
                const int64_t from =
                    mine ? ((static_cast<int64_t>(first_row) + row) * a.num_heads + first_head + head) * HEAD_DIM : 0;
                #pragma unroll
                for (int i = 0; i < Share::kCount; i += 2) {
                    const uint16_t* pair = static_cast<const uint16_t*>(a.q) + from + Share::channel(i, lane);
                    const float2 x = unpack_pair(mine ? *reinterpret_cast<const uint32_t*>(pair) : 0u, bf16);
                    v[n][i] = x.x * signs[i];
                    v[n][i + 1] = x.y * signs[i + 1];
                }
            }
            rotate<HEAD_DIM>(v, lane);
            #pragma unroll
            for (int i = 0; i < kBatch * Share::kCount; i += 2) {
                const float* x = &v[i / Share::kCount][i % Share::kCount];
                __half* pair = s_q + (first + i / Share::kCount) * HEAD_DIM + Share::channel(i % Share::kCount, lane);
                *reinterpret_cast<uint32_t*>(pair) = pack_pair<__half>(x[0], x[1]);
            }
        }
        __syncwarp();
        #pragma unroll
        for (int s = 0; s < HEAD_DIM / 16; ++s) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half* v = s_q + ((i & 1) * 8 + g) * HEAD_DIM + s * 16 + (i >> 1) * 8 + c * 2;
                q[s][i] = *reinterpret_cast<const uint32_t*>(v);
            }
        }
    } else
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

    if (SHARED) {
        if (tid < rows) {
            const int first = max(0, a.groups[a.total_rows + first_row + tid] - first_row);  // of the group in the tile
            int to = tid + 1;
            #pragma unroll 1
            while (to < rows && a.groups[a.total_rows + first_row + to] == a.groups[a.total_rows + first_row + tid]) {
                ++to;
            }
            s_to[tid] = to;
            const int shared = to - first > 1 ? a.groups[2 * a.total_rows + first_row + tid] : 0;
            s_lowest[2 * tid] = 0;
            s_highest[2 * tid] = tid == first ? shared - 1 : -1;
            s_lowest[2 * tid + 1] = shared;
            s_highest[2 * tid + 1] = s_last[tid] < 0 ? shared - 1 : s_last[tid] / kStageTokens;
        }
    } else if (tid < rows && (tid == 0 || s_request[tid] != s_request[tid - 1])) {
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
    for (int run = 0; row_from(run) < rows; run = run_after(run)) {
        stages += s_highest[run] - s_lowest[run] + 1;
    }
    const int splits = max(1, min(a.splits, stages / kSplitStages));
    if (static_cast<int>(blockIdx.z) >= splits) {
        return;
    }
    const int per_split = (stages + splits - 1) / splits;

    // The next stage this block copies: one of a run, with `left` stages to go.
    struct Walk {
        int run;
        int stage;
        int left;
        int highest;  // stage of the request
        int cached;   // tokens of the request
        int blocks;   // where its row of the block table starts
    };
    // 256 channels leave no registers for the last two and the signs, which are read again when they are needed.
    constexpr bool kReadAgain = HEAD_DIM > 192;
    Walk next = {0, s_lowest[0], stages, s_highest[0], s_cached[0], s_request[0] * a.max_blocks};
    const auto skip = [&](int by) {
        next.left -= by;
        next.stage += by;
        #pragma unroll 1
        while (next.left > 0 && next.stage > next.highest) {
            by = next.stage - next.highest - 1;
            next.run = run_after(next.run);
            next.stage = s_lowest[next.run] + by;
            next.highest = s_highest[next.run];
            next.cached = s_cached[row_from(next.run)];
            next.blocks = s_request[row_from(next.run)] * a.max_blocks;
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

    int64_t place = 0;  // of the first token of that stage in the cache, or of its record
    StageKind kind = kNothing;
    const auto look_up = [&]() {
        if (next.left > 0) {
            const int token = next.stage * kStageTokens;
            const int block = a.block_shift >= 0 ? token >> a.block_shift : token / a.block_size;
            const int blocks = kReadAgain ? s_request[row_from(next.run)] * a.max_blocks : next.blocks;
            const int64_t cache_block = a.block_table[blocks + block];
            if constexpr (kSealed) {
                kind = cache_block > 0 ? kRawStage : cache_block < 0 ? kSealedStage : kNothing;
                if (kind == kSealedStage) {
                    place = -cache_block * a.num_kv_heads + kv_h;
                    return;
                }
            }
            const int head_at = kv_h * (a.layout == AYAKA_LAYOUT_NHD ? 1 : a.block_size) * HEAD_DIM;
            place = cache_block * (a.block_size * a.num_kv_heads * HEAD_DIM) +
                    ((token - block * a.block_size) * token_stride + head_at);
        }
    };
    const auto copy_next = [&](int buf) {
        // Tokens that are not cached yet become zero: old memory may hold anything, also NaN.
        if constexpr (kSealed) {
            if (kind == kSealedStage) {
                const uint8_t* keys = a.sealed_k + place * kKeyBytes;
                const uint8_t* values = a.sealed_v + place * (kRecordBytes - kKeyBytes);
                #pragma unroll 1
                for (int byte = tid * 16; byte < kRecordBytes; byte += kThreads * 16) {
                    cp_async_cg_16(
                        &s_record[buf][byte], byte < kKeyBytes ? keys + byte : values + byte - kKeyBytes, true
                    );
                }
                cp_async_commit();
                skip(1);
                look_up();
                return;
            }
        }
        const int cached = (kReadAgain ? s_cached[row_from(next.run)] : next.cached) - next.stage * kStageTokens;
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
    int seen_run = -1;  // what see_first and see_last are about
    bool busy = false;
    int see_first[2];
    int see_last[2];
    // The stage that is worked on while the next one is copied.
    bool more = next.left > 0;
    int run = next.run;
    int stage = next.stage;
    StageKind now = kind;
    if (more) {
        copy_next(0);
    }
    #pragma unroll 1
    while (more) {
        cp_async_wait<0>();
        // One barrier for two things: this stage is visible, and nobody still reads the other buffer.
        __syncthreads();
        more = next.left > 0;
        const int then_run = next.run;
        const int then_stage = next.stage;
        const StageKind then = kind;
        if (more) {
            copy_next(buf ^ 1);
        }
        if constexpr (kSealed) {
            if (now == kSealedStage) {
                constexpr int kUnroll = HEAD_DIM <= 128 ? 4 : 1;
                decode_record<Cache::kKeys, HEAD_DIM, kThreads, kUnroll>(s_record[buf], s_kv[0][buf], tid);
                decode_record<Cache::kValues, HEAD_DIM, kThreads, kUnroll>(s_record[buf] + kKeyBytes, s_kv[1][buf], tid);
            } else if (now == kRawStage) {
                // Keys, then values. The more of them wait for their shuffles together the better, if registers allow.
                constexpr int kBatch = HEAD_DIM <= 128 ? 4 : 1;
                if (kReadAgain) {
                    read_signs(signs);
                }
                #pragma unroll 1
                for (int first = warp * kBatch; first < 2 * kStageTokens; first += WARPS * kBatch) {
                    float v[kBatch][Share::kCount];
                    const auto pair_of = [&](int i) {
                        const int line = first + i / Share::kCount;
                        uint8_t* channels = s_kv[line / kStageTokens][buf][line % kStageTokens];
                        return reinterpret_cast<uint32_t*>(channels + 2 * Share::channel(i % Share::kCount, lane));
                    };
                    #pragma unroll
                    for (int i = 0; i < kBatch * Share::kCount; i += 2) {
                        const float2 x = unpack_pair(*pair_of(i), bf16);
                        v[i / Share::kCount][i % Share::kCount] = x.x * signs[i % Share::kCount];
                        v[i / Share::kCount][i % Share::kCount + 1] = x.y * signs[i % Share::kCount + 1];
                    }
                    rotate<HEAD_DIM>(v, lane);
                    #pragma unroll
                    for (int i = 0; i < kBatch * Share::kCount; i += 2) {
                        const float* x = &v[i / Share::kCount][i % Share::kCount];
                        *pair_of(i) = pack_pair<__half>(x[0], x[1]);
                    }
                }
            }
            __syncthreads();
        }
        if (run != seen_run) {
            seen_run = run;
            const int from = row_from(run);
            const int to = row_to(run);
            busy = warp * 16 / a.tile_heads < to && (warp * 16 + 15) / a.tile_heads >= from;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const bool mine = used[i] && row_of[i] >= from && row_of[i] < to;
                see_first[i] = mine ? s_first[row_of[i]] : 0;
                see_last[i] = mine ? s_last[row_of[i]] : -1;
            }
        }
        if (busy && (!kSealed || now != kNothing)) {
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
            bool risen = false;
            float keep[2];
            float sum[2] = {0.0f, 0.0f};
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                top[i] = quad_max(top[i]);
                keep[i] = __expf(m[i] - top[i]);
                risen |= m[i] != top[i];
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
            if (__any_sync(0xFFFFFFFFu, risen)) {  // after some stages that is rare, and a factor of 1 changes nothing
                #pragma unroll
                for (int i = 0; i < kGroups * 4; ++i) {
                    o[i / 4][i % 4] *= keep[(i >> 1) & 1];
                }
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
        run = then_run;
        stage = then_stage;
        now = then;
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
        static_assert(sizeof(s_kv) >= sizeof(float4) * WARPS * 8 * Cache::kMaxSplits);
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

    if constexpr (kSealed) {
        if (kReadAgain) {
            read_signs(signs);
        }
        __syncthreads();  // another warp may still read keys where this one puts its outputs
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int slot = warp * 16 + i * 8 + g;
        if (!kSealed && s_at[slot] < 0) {
            continue;
        }
        float weights = l[i];
        float keep = 1.0f;
        if (a.sinks != nullptr && s_at[slot] >= 0) {
            const float sink = a.sinks[s_at[slot] / HEAD_DIM % a.num_heads];
            const float top = fmaxf(m[i], sink);
            keep = __expf(m[i] - top);
            weights = weights * keep + __expf(sink - top);
        }
        const float factor = l[i] > 0.0f ? a.v_factor * keep / weights : 0.0f;
        T* out = static_cast<T*>(a.out) + s_at[slot];
        if constexpr (kSealed) {
            // 8 slots of a warp at a time go back through shared memory, where the keys were.
            float* s_o = reinterpret_cast<float*>(s_kv) + warp * 8 * HEAD_DIM;
            #pragma unroll
            for (int s = 0; s < kGroups; ++s) {
                s_o[g * HEAD_DIM + s * 8 + c * 2] = o[s][i * 2] * factor;
                s_o[g * HEAD_DIM + s * 8 + c * 2 + 1] = o[s][i * 2 + 1] * factor;
            }
            __syncwarp();
            constexpr int kBatch = 8;
            float v[kBatch][Share::kCount];
            #pragma unroll
            for (int j = 0; j < kBatch * Share::kCount; ++j) {
                v[j / Share::kCount][j % Share::kCount] =
                    s_o[j / Share::kCount * HEAD_DIM + Share::channel(j % Share::kCount, lane)];
            }
            rotate<HEAD_DIM>(v, lane);
            #pragma unroll
            for (int n = 0; n < kBatch; ++n) {
                const int64_t to = s_at[warp * 16 + i * 8 + n];
                #pragma unroll
                for (int j = 0; j < Share::kCount; j += 2) {
                    if (to >= 0) {
                        uint16_t* pair = static_cast<uint16_t*>(a.out) + to + Share::channel(j, lane);
                        *reinterpret_cast<uint32_t*>(pair) =
                            pack_pair(v[n][j] * signs[j], v[n][j + 1] * signs[j + 1], bf16);
                    }
                }
            }
            __syncwarp();
        } else if constexpr (IS_FP8) {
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

inline TilePlan plan_tiles(
    int total_rows, int num_requests, int num_heads, int num_kv_heads, int head_dim, bool sealed = false
) {
    TilePlan plan;
    const int per_kv = num_heads / num_kv_heads;
    plan.tile_heads = min(per_kv, 16);
    const int slots = total_rows * plan.tile_heads;
    // Measured on an L4. Wide tiles read the keys less often, which pays for a long chunk. Few rows, or the rows of many
    // requests, leave most of a wide tile idle. A single warp needs too many registers for 256 channels, and too long to
    // decode a sealed block.
    if (slots <= 16 && head_dim <= 192 && !sealed) {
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
    const int most = sealed ? SealedCache<4, 4>::kMaxSplits : Fp8Cache::kMaxSplits;
    while (plan.splits < most && tiles * plan.splits * 2 <= split_blocks()) {
        plan.splits *= 2;
    }
    return plan;
}

// Scratch memory in which the blocks of split tiles meet: first the counters, then the sums. 0 for a step that is not
// split.
inline int64_t workspace_bytes(const TilePlan& plan, int head_dim) {
    if (plan.splits == 1) {
        return 0;
    }
    const int64_t blocks = static_cast<int64_t>(plan.row_tiles) * plan.kv_tiles * plan.splits;
    return split_counter_bytes() + blocks * plan.warps * 32 * (head_dim / 8 + 1) * sizeof(float4);
}

// Puts the plan into the arguments. Without enough scratch memory nothing is split.
inline void apply_plan(TileArgs& args, TilePlan& plan, int head_dim, void* workspace, int64_t bytes) {
    if (workspace == nullptr || bytes < workspace_bytes(plan, head_dim)) {
        plan.splits = 1;
    }
    if (plan.splits > 1) {
        args.counters = static_cast<int32_t*>(workspace);
        args.sums = reinterpret_cast<float4*>(static_cast<uint8_t*>(workspace) + split_counter_bytes());
    }
    args.tile_heads = plan.tile_heads;
    args.tile_rows = plan.tile_rows;
    args.splits = plan.splits;
}

inline bool has_tiles(int num_heads, int num_kv_heads, int head_dim, int block_size, int dtype) {
    return num_heads > 0 && num_kv_heads > 0 && num_heads % num_kv_heads == 0 &&
           (head_dim == 64 || head_dim == 128 || head_dim == 192 || head_dim == 256) && block_size > 0 &&
           block_size % 16 == 0 && (dtype == AYAKA_DTYPE_BF16 || dtype == AYAKA_DTYPE_FP16);
}

}  // namespace ayaka::ragged
