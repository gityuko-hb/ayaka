/*
 * Latent attention (MLA) over paged, compressed keys and values, on Tensor Cores.
 *
 * All query heads of a model share one latent vector `ckv` of 512 channels per token, which is key and value at once,
 * and one rotated key `kpe` of 64 channels:
 *     score = q_nope . ckv + q_pe . kpe        out = softmax(score) @ ckv
 *
 * A block takes a tile of 16 or 32 query vectors, heads of one row or of a few rows, and goes through the tokens of
 * their request in stages of 16. Shared memory holds a stage once: the scores read it by rows, the outputs by columns.
 * Four warps share every 16 vectors. For the scores each takes a quarter of the 576 channels, so the queries fit into
 * registers; for the outputs each takes a quarter of the 512 channels.
 *
 * SM 9.0 multiplies with four warps at once (wgmma). For it there is a tile of 64 query vectors that two such groups share,
 * with the tokens in the order wgmma reads them in and copied by the tensor copy engine. Other generations can run the
 * same tile with the instructions they have, so that its layout can be tested there.
 *
 * Few query vectors make few tiles. Then the tokens are split as well: every block leaves its part in scratch memory
 * and a second launch joins the parts, in parallel over all vectors.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdint.h>

#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "ayaka_arch.cuh"
#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"
#include "ayaka_tma.cuh"

namespace {

using namespace ayaka::ptx;

constexpr int kLatent = 512;
constexpr int kRotary = 64;
constexpr int kChannels = kLatent + kRotary;
constexpr int kPitch = kChannels + 8;  // of a token in shared memory: eight neighbours lie in different banks
constexpr int kStage = 16;             // tokens; twice as many were slower on an L4
constexpr int kKeyTiles = kStage / 16;
constexpr int kQuarters = 4;           // warps that share 16 query vectors
constexpr int kKeySteps = kChannels / 16 / kQuarters;
constexpr int kLatentSteps = kLatent / 16;
constexpr int kOutputSteps = kLatent / 16 / kQuarters;  // of two n8 tiles each
constexpr float kNoScore = -1e30f;  // below every score; exp(-FLT_MAX - kNoScore) is zero
constexpr float kFp8Factor = 256.0f;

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

template <typename T>
__device__ __forceinline__ float2 unpack_pair(uint32_t bits);
template <>
__device__ __forceinline__ float2 unpack_pair<__nv_bfloat16>(uint32_t bits) {
    return make_float2(__uint_as_float(bits << 16), __uint_as_float(bits & 0xFFFF0000u));
}
template <>
__device__ __forceinline__ float2 unpack_pair<__half>(uint32_t bits) {
    return __half22float2(*reinterpret_cast<const __half2*>(&bits));
}

// Two E4M3 values, in the low or high byte of each half, as FP16 numbers 256 times too small.
__device__ __forceinline__ uint32_t fp8_low(uint32_t r) {
    return ((r & 0x007F007Fu) << 7) | ((r & 0x00800080u) << 8);
}

__device__ __forceinline__ uint32_t fp8_pair(uint32_t two_bytes) {
    return fp8_low((two_bytes & 0xFFu) | ((two_bytes & 0xFF00u) << 8));
}

struct Args {
    const void* q_nope;
    const void* q_pe;
    const void* ckv;
    const void* kpe;
    const int32_t* block_table;
    const int32_t* kv_lengths;
    const int32_t* request_of_row;
    const int32_t* row_positions;
    void* out;
    float* sums;  // [vectors, splits, 512 + 2], only for split tiles
    int32_t rows;
    int32_t heads;
    int32_t max_blocks;
    int32_t block_size;
    int32_t tile_rows;
    int32_t tile_heads;
    int32_t splits;
    float nope_factor;  // of the two parts of a score, and of an output
    float pe_factor;
    float out_factor;
};

__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
}

__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v + __shfl_xor_sync(0xFFFFFFFFu, v, 2);
}

// The shared memory of a block. Given at launch: kernels can declare 48 KiB at most.
template <typename M, int GROUPS, int BUFFERS>
struct Shared {
    M tokens[BUFFERS][kStage][kPitch];
    float4 scores[GROUPS][kQuarters][32][2 * kKeyTiles];
    int limit[GROUPS * 16];    // tokens a query vector sees: [0, limit)
    int request[GROUPS * 16];
};

template <typename T, bool IS_FP8>
using Multiplied = std::conditional_t<IS_FP8, __half, T>;
template <bool IS_FP8>
constexpr int kBuffersOf = IS_FP8 ? 1 : 2;

// Grid: (tiles of heads, tiles of rows, splits). T is the type of the queries and the output, M what is multiplied.
template <typename T, bool IS_FP8, int GROUPS>
__global__ void mla_tile_kernel(Args a) {
    using M = Multiplied<T, IS_FP8>;
    constexpr int kThreads = GROUPS * kQuarters * 32;
    constexpr int kVectors = GROUPS * 16;
    constexpr int kBuffers = kBuffersOf<IS_FP8>;
    // A thread copies these parts of a stage, eight channels each: the latents of some tokens and a rotated key.
    constexpr int kLatentTurns = kStage * (kLatent / 8) / kThreads;
    constexpr int kRotaryParts = kStage * (kRotary / 8);
    constexpr int kRotaryTurns = (kRotaryParts + kThreads - 1) / kThreads;

    extern __shared__ __align__(16) char s_memory[];
    auto& shared = *reinterpret_cast<Shared<M, GROUPS, kBuffers>*>(s_memory);
    auto& s_tokens = shared.tokens;
    auto& s_scores = shared.scores;
    auto& s_limit = shared.limit;
    auto& s_request = shared.request;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int group = (tid >> 5) / kQuarters;
    const int quarter = (tid >> 5) % kQuarters;

    // Which row and head a vector of the tile is. -1 behind the last one.
    const int first_row = blockIdx.y * a.tile_rows;
    const int first_head = blockIdx.x * a.tile_heads;
    const auto row_of = [&](int vector) {
        const int row = first_row + vector / a.tile_heads;
        return vector < a.tile_rows * a.tile_heads && row < a.rows && first_head + vector % a.tile_heads < a.heads ? row : -1;
    };
    const auto index_of = [&](int vector, int row) {
        return static_cast<int64_t>(row) * a.heads + first_head + vector % a.tile_heads;
    };
    if (tid < kVectors) {
        const int row = row_of(tid);
        const int request = row < 0 ? -1 : a.request_of_row[row];
        s_request[tid] = request;
        s_limit[tid] = request < 0 || a.kv_lengths[request] <= 0 ? 0 : a.row_positions[row] + 1;
    }
    __syncthreads();

    // The two query vectors a lane has pairs of, in the layout of an MMA fragment: 16 vectors x 16 channels a step.
    const int vector[2] = {group * 16 + lane / 4, group * 16 + lane / 4 + 8};
    const int pair = lane % 4 * 2;
    const int rows[2] = {row_of(vector[0]), row_of(vector[1])};
    uint32_t query[kKeySteps][4];
    #pragma unroll
    for (int step = 0; step < kKeySteps; ++step) {
        const int channel = (quarter * kKeySteps + step) * 16;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = rows[i & 1];
            const int at = channel + (i >> 1) * 8 + pair;
            uint32_t bits = 0u;
            if (row >= 0) {
                const int64_t index = index_of(vector[i & 1], row);
                bits = channel < kLatent
                    ? *reinterpret_cast<const uint32_t*>(static_cast<const T*>(a.q_nope) + index * kLatent + at)
                    : *reinterpret_cast<const uint32_t*>(static_cast<const T*>(a.q_pe) + index * kRotary + at - kLatent);
            }
            if constexpr (!std::is_same_v<T, M>) {
                const float2 v = unpack_pair<T>(bits);
                bits = pack_pair<M>(v.x, v.y);
            }
            query[step][i] = bits;
        }
    }

    float top[2] = {kNoScore, kNoScore};
    float total[2] = {0.0f, 0.0f};
    float o[2 * kOutputSteps][4];
    #pragma unroll
    for (int n = 0; n < 2 * kOutputSteps; ++n) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            o[n][i] = 0.0f;
        }
    }

    // Rows next to each other mostly belong to one request. Where they do not, one request after the other.
    for (int owner = 0; owner < kVectors; owner += a.tile_heads) {
        const int request = s_request[owner];
        bool seen = request < 0;
        int end = 0;
        for (int v = 0; v < kVectors; ++v) {
            seen = seen || (v < owner && s_request[v] == request);
            end = s_request[v] == request ? max(end, s_limit[v]) : end;
        }
        if (seen || end == 0) {
            continue;
        }
        const int stages = (end + kStage - 1) / kStage;
        const int per_split = (stages + a.splits - 1) / a.splits;
        const int first_stage = blockIdx.z * per_split;
        const int end_stage = min(first_stage + per_split, stages);
        const int32_t* blocks = a.block_table + static_cast<int64_t>(request) * a.max_blocks;
        const int limit[2] = {
            s_request[vector[0]] == request ? s_limit[vector[0]] : 0,
            s_request[vector[1]] == request ? s_limit[vector[1]] : 0,
        };

        uint2 waiting[kLatentTurns + kRotaryTurns];  // FP8 keys wait in registers for their turn
        const auto fetch = [&](int stage) {
            const int first = stage * kStage;
            M (*into)[kPitch] = s_tokens[stage % kBuffers];
            #pragma unroll
            for (int n = 0; n < kLatentTurns + kRotaryTurns; ++n) {
                const bool latent = n < kLatentTurns;
                const int width = latent ? kLatent / 8 : kRotary / 8;
                const int turn = latent ? n : n - kLatentTurns;
                const int token = turn * (kThreads / width) + tid / width;
                const int channel = tid % width * 8;
                if (!latent && token >= kStage) {
                    break;
                }
                const int position = first + token;
                const int64_t slot =
                    static_cast<int64_t>(blocks[position / a.block_size]) * a.block_size + position % a.block_size;
                const int64_t at = slot * (latent ? kLatent : kRotary) + channel;
                const void* base = latent ? a.ckv : a.kpe;
                if constexpr (IS_FP8) {
                    waiting[n] = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(base) + at);
                } else {
                    cp_async_cg_16(&into[token][latent ? channel : kLatent + channel], static_cast<const T*>(base) + at, true);
                }
            }
            if constexpr (!IS_FP8) {
                cp_async_commit();
            }
        };

        if (first_stage < end_stage) {
            fetch(first_stage);
        }
        #pragma unroll 1
        for (int stage = first_stage; stage < end_stage; ++stage) {
            if constexpr (IS_FP8) {
                __syncthreads();  // nobody reads the stage before any more
                #pragma unroll
                for (int n = 0; n < kLatentTurns + kRotaryTurns; ++n) {
                    const bool latent = n < kLatentTurns;
                    const int width = latent ? kLatent / 8 : kRotary / 8;
                    const int token = (latent ? n : n - kLatentTurns) * (kThreads / width) + tid / width;
                    if (!latent && token >= kStage) {
                        break;
                    }
                    const uint2 r = waiting[n];
                    *reinterpret_cast<uint4*>(&s_tokens[0][token][(latent ? 0 : kLatent) + tid % width * 8]) =
                        make_uint4(fp8_pair(r.x), fp8_pair(r.x >> 16), fp8_pair(r.y), fp8_pair(r.y >> 16));
                }
                if (stage + 1 < end_stage) {
                    fetch(stage + 1);
                }
            } else if (stage + 1 < end_stage) {
                // The buffer it fills was read last in the stage before the current one.
                __syncthreads();
                fetch(stage + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            const M (*tokens)[kPitch] = s_tokens[stage % kBuffers];

            // Scores: a quarter of the channels here, then the sum of all four.
            float part[2 * kKeyTiles][4];
            #pragma unroll
            for (int n = 0; n < 2 * kKeyTiles; ++n) {
                part[n][0] = part[n][1] = part[n][2] = part[n][3] = 0.0f;
            }
            #pragma unroll
            for (int step = 0; step < kKeySteps; ++step) {
                // The last quarter ends with the rotated keys, whose FP8 values have another scale.
                if (IS_FP8 && step == kLatentSteps - (kQuarters - 1) * kKeySteps && quarter == kQuarters - 1) {
                    #pragma unroll
                    for (int n = 0; n < 2 * kKeyTiles; ++n) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            part[n][i] *= a.nope_factor / a.pe_factor;
                        }
                    }
                }
                const int at = (quarter * kKeySteps + step) * 16;
                #pragma unroll
                for (int tile = 0; tile < kKeyTiles; ++tile) {
                    uint32_t key[4];
                    ldmatrix_x4(key, &tokens[16 * tile + (lane & 16) / 2 + lane % 8][at + (lane & 8)]);
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        float (&d)[4] = part[2 * tile + n];
                        mma_m16n8k16<M>(
                            d[0], d[1], d[2], d[3], query[step][0], query[step][1], query[step][2], query[step][3],
                            key[2 * n], key[2 * n + 1]);
                    }
                }
            }
            const float factor = IS_FP8 && quarter == kQuarters - 1 ? a.pe_factor : a.nope_factor;
            #pragma unroll
            for (int n = 0; n < 2 * kKeyTiles; ++n) {
                s_scores[group][quarter][lane][n] =
                    make_float4(part[n][0] * factor, part[n][1] * factor, part[n][2] * factor, part[n][3] * factor);
            }
            __syncthreads();

            // Each row of the softmax lies in four lanes: lane / 4 and, in the other half of the fragment, 8 more.
            const int position = stage * kStage + pair;
            #pragma unroll
            for (int n = 0; n < 2 * kKeyTiles; ++n) {
                float4 sum = s_scores[group][0][lane][n];
                #pragma unroll
                for (int other = 1; other < kQuarters; ++other) {
                    const float4 more = s_scores[group][other][lane][n];
                    sum.x += more.x;
                    sum.y += more.y;
                    sum.z += more.z;
                    sum.w += more.w;
                }
                part[n][0] = position + 8 * n < limit[0] ? sum.x : -FLT_MAX;
                part[n][1] = position + 8 * n + 1 < limit[0] ? sum.y : -FLT_MAX;
                part[n][2] = position + 8 * n < limit[1] ? sum.z : -FLT_MAX;
                part[n][3] = position + 8 * n + 1 < limit[1] ? sum.w : -FLT_MAX;
            }
            float keep[2];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                float highest = top[r];
                #pragma unroll
                for (int n = 0; n < 2 * kKeyTiles; ++n) {
                    highest = fmaxf(highest, fmaxf(part[n][2 * r], part[n][2 * r + 1]));
                }
                highest = quad_max(highest);
                keep[r] = __expf(top[r] - highest);
                top[r] = highest;
            }
            uint32_t p[kKeyTiles][4];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                float sum = 0.0f;
                #pragma unroll
                for (int n = 0; n < 2 * kKeyTiles; ++n) {
                    const uint32_t two = pack_pair<M>(__expf(part[n][2 * r] - top[r]), __expf(part[n][2 * r + 1] - top[r]));
                    const float2 rounded = unpack_pair<M>(two);  // what the values are multiplied with
                    sum += rounded.x + rounded.y;
                    p[n / 2][n % 2 * 2 + r] = two;
                }
                total[r] = total[r] * keep[r] + quad_sum(sum);
            }
            if (__any_sync(0xFFFFFFFFu, keep[0] != 1.0f || keep[1] != 1.0f)) {
                #pragma unroll
                for (int n = 0; n < 2 * kOutputSteps; ++n) {
                    o[n][0] *= keep[0];
                    o[n][1] *= keep[0];
                    o[n][2] *= keep[1];
                    o[n][3] *= keep[1];
                }
            }
            #pragma unroll
            for (int step = 0; step < kOutputSteps; ++step) {
                const int channel = (quarter * kOutputSteps + step) * 16;
                #pragma unroll
                for (int tile = 0; tile < kKeyTiles; ++tile) {
                    uint32_t value[4];
                    ldmatrix_x4_trans(value, &tokens[16 * tile + (lane & 8) + lane % 8][channel + (lane & 16) / 2]);
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        float (&d)[4] = o[2 * step + n];
                        mma_m16n8k16<M>(
                            d[0], d[1], d[2], d[3], p[tile][0], p[tile][1], p[tile][2], p[tile][3], value[2 * n],
                            value[2 * n + 1]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (rows[r] < 0) {
            continue;
        }
        const int64_t index = index_of(vector[r], rows[r]);
        if (a.splits > 1) {
            float* to = a.sums + (index * a.splits + blockIdx.z) * (kLatent + 2);
            #pragma unroll
            for (int n = 0; n < 2 * kOutputSteps; ++n) {
                const int channel = quarter * (kLatent / kQuarters) + 8 * n + pair;
                *reinterpret_cast<float2*>(to + channel) = make_float2(o[n][2 * r], o[n][2 * r + 1]);
            }
            if (quarter == 0 && lane % 4 == 0) {
                *reinterpret_cast<float2*>(to + kLatent) = make_float2(top[r], total[r]);
            }
        } else {
            const float scale = total[r] > 0.0f ? a.out_factor / total[r] : 0.0f;
            T* to = static_cast<T*>(a.out) + index * kLatent;
            #pragma unroll
            for (int n = 0; n < 2 * kOutputSteps; ++n) {
                const int channel = quarter * (kLatent / kQuarters) + 8 * n + pair;
                *reinterpret_cast<uint32_t*>(to + channel) = pack_pair<T>(o[n][2 * r] * scale, o[n][2 * r + 1] * scale);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The tile for warpgroups.
// ---------------------------------------------------------------------------------------------------------------

constexpr int kGroupVectors = 64;
constexpr int kGroupThreads = 256;  // two warpgroups
constexpr int kPartChannels = 64;   // that lie next to each other in shared memory: 128 bytes, a swizzled line
constexpr int kParts = kChannels / kPartChannels;
constexpr int kGroupSteps = kChannels / 16 / 2;              // of 16 channels, for the scores of one warpgroup
constexpr int kGroupParts = kLatent / kPartChannels / 2;     // for its outputs
[[maybe_unused]] constexpr int kStageBytes = kParts * kStage * kPartChannels * 2;

struct GroupArgs {
    CUtensorMap ckv_map;  // both only for SM 9.0
    CUtensorMap kpe_map;
    Args a;
};

struct GroupShared {
    // [buffer, part, token]: matrices for wgmma start at a multiple of 1024 bytes.
    uint8_t tokens[2][kParts][kStage][kPartChannels * 2];
    float4 scores[2][kGroupThreads / 2][2];
    uint64_t arrived[2];
    int limit[kGroupVectors];  // tokens a query vector sees: [0, limit)
    int request[kGroupVectors];
};
static_assert(sizeof(GroupShared::tokens[0][0]) % 1024 == 0);

// Grid: (tiles of heads, tiles of rows, splits), like mla_tile_kernel, and the same sums for split tiles. Raw caches only.
template <typename T>
__global__ void mla_warpgroup_kernel(const __grid_constant__ GroupArgs given) {
    const Args& a = given.a;
    extern __shared__ __align__(1024) char s_group_memory[];
    auto& shared = *reinterpret_cast<GroupShared*>(s_group_memory);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int half = tid / (kGroupThreads / 2);  // the warpgroup
    const int first = (tid >> 5) % 4 * 16;       // of the 16 query vectors of this warp

    const int first_row = blockIdx.y * a.tile_rows;
    const int first_head = blockIdx.x * a.tile_heads;
    const auto row_of = [&](int vector) {
        const int row = first_row + vector / a.tile_heads;
        return vector < a.tile_rows * a.tile_heads && row < a.rows && first_head + vector % a.tile_heads < a.heads ? row : -1;
    };
    const auto index_of = [&](int vector, int row) {
        return static_cast<int64_t>(row) * a.heads + first_head + vector % a.tile_heads;
    };
    if (tid < kGroupVectors) {
        const int row = row_of(tid);
        const int request = row < 0 ? -1 : a.request_of_row[row];
        shared.request[tid] = request;
        shared.limit[tid] = request < 0 || a.kv_lengths[request] <= 0 ? 0 : a.row_positions[row] + 1;
    }
#if AYAKA_HAS_SM90A
    uint32_t phase[2] = {0u, 0u};
    if (tid == 0) {
        ayaka::tma::init_arrival(&shared.arrived[0]);
        ayaka::tma::init_arrival(&shared.arrived[1]);
        ayaka::tma::fence_async();
    }
#endif
    __syncthreads();

    // The queries stay in registers, as fragments of 16 vectors x 16 channels. Each warpgroup scores half the channels.
    const int vector[2] = {first + lane / 4, first + lane / 4 + 8};
    const int pair = lane % 4 * 2;
    const int rows[2] = {row_of(vector[0]), row_of(vector[1])};
    uint32_t query[kGroupSteps][4];
    #pragma unroll
    for (int step = 0; step < kGroupSteps; ++step) {
        const int channel = (half * kGroupSteps + step) * 16;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int at = channel + (i >> 1) * 8 + pair;
            uint32_t bits = 0u;
            if (rows[i & 1] >= 0) {
                const int64_t index = index_of(vector[i & 1], rows[i & 1]);
                bits = channel < kLatent
                    ? *reinterpret_cast<const uint32_t*>(static_cast<const T*>(a.q_nope) + index * kLatent + at)
                    : *reinterpret_cast<const uint32_t*>(static_cast<const T*>(a.q_pe) + index * kRotary + at - kLatent);
            }
            query[step][i] = bits;
        }
    }

    float top[2] = {kNoScore, kNoScore};
    float total[2] = {0.0f, 0.0f};
    float o[kGroupParts][8][4];
    #pragma unroll
    for (int n = 0; n < kGroupParts * 8 * 4; ++n) {
        o[n / 32][n / 4 % 8][n % 4] = 0.0f;
    }

    for (int owner = 0; owner < kGroupVectors; owner += a.tile_heads) {
        const int request = shared.request[owner];
        bool seen = request < 0;
        int end = 0;
        for (int v = 0; v < kGroupVectors; ++v) {
            seen = seen || (v < owner && shared.request[v] == request);
            end = shared.request[v] == request ? max(end, shared.limit[v]) : end;
        }
        if (seen || end == 0) {
            continue;
        }
        const int stages = (end + kStage - 1) / kStage;
        const int per_split = (stages + a.splits - 1) / a.splits;
        const int first_stage = blockIdx.z * per_split;
        const int end_stage = min(first_stage + per_split, stages);
        const int32_t* blocks = a.block_table + static_cast<int64_t>(request) * a.max_blocks;
        // What a vector sees of this request. The queries and outputs leave no register to keep it in.
        const auto limit_of = [&](int v) { return shared.request[v] == request ? shared.limit[v] : 0; };

        // A stage lies in one cache block, so its slots follow each other.
        const auto fetch = [&](int stage) {
            const int position = stage * kStage;
            const int slot = blocks[position / a.block_size] * a.block_size + position % a.block_size;
            auto& into = shared.tokens[stage % 2];
#if AYAKA_HAS_SM90A
            if (tid == 0) {
                uint64_t* arrived = &shared.arrived[stage % 2];
                ayaka::tma::expect(arrived, kStageBytes);
                #pragma unroll
                for (int part = 0; part < kLatent / kPartChannels; ++part) {
                    ayaka::tma::copy(into[part], &given.ckv_map, part * kPartChannels, slot, arrived);
                }
                ayaka::tma::copy(into[kParts - 1], &given.kpe_map, 0, slot, arrived);
            }
#else
            constexpr int kWords = kChannels / 8;  // of 16 bytes, in a token
            #pragma unroll 1
            for (int at = tid; at < kStage * kWords; at += kGroupThreads) {
                const int token = at / kWords;
                const int word = at % kWords;
                const bool latent = word < kLatent / 8;
                const int64_t from = static_cast<int64_t>(slot + token) * (latent ? kLatent : kRotary) +
                                     (latent ? word : word - kLatent / 8) * 8;
                cp_async_cg_16(
                    &into[word / 8][token][(word % 8 ^ token % 8) * 16], static_cast<const T*>(latent ? a.ckv : a.kpe) + from,
                    true);
            }
            cp_async_commit();
#endif
        };

        if (first_stage < end_stage) {
            fetch(first_stage);
        }
        #pragma unroll 1
        for (int stage = first_stage; stage < end_stage; ++stage) {
            if (stage + 1 < end_stage) {
                __syncthreads();  // the buffer it fills was read last in the stage before the current one
                fetch(stage + 1);
            }
#if AYAKA_HAS_SM90A
            ayaka::tma::wait(&shared.arrived[stage % 2], phase[stage % 2]);
            phase[stage % 2] ^= 1u;
#else
            if (stage + 1 < end_stage) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
#endif
            auto& tokens = shared.tokens[stage % 2];

            // Scores: half of the channels here, then the sum of both halves.
            float part[2][4];
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                part[n][0] = part[n][1] = part[n][2] = part[n][3] = 0.0f;
            }
#if AYAKA_HAS_SM90A
            wgmma_begin();
            #pragma unroll
            for (int step = 0; step < kGroupSteps; ++step) {
                const int at = half * kGroupSteps + step;
                wgmma_m64n16k16<T>(part, query[step], wgmma_matrix(&tokens[at / 4][0][at % 4 * 32]));
            }
            wgmma_end();
#else
            #pragma unroll
            for (int step = 0; step < kGroupSteps; ++step) {
                const int at = half * kGroupSteps + step;
                const int token = (lane & 16) / 2 + lane % 8;
                const int word = at % 4 * 2 + (lane >> 3 & 1);
                uint32_t key[4];
                ldmatrix_x4(key, &tokens[at / 4][token][(word ^ token % 8) * 16]);
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    mma_m16n8k16<T>(
                        part[n][0], part[n][1], part[n][2], part[n][3], query[step][0], query[step][1], query[step][2],
                        query[step][3], key[2 * n], key[2 * n + 1]);
                }
            }
#endif
            const int member = tid % (kGroupThreads / 2);
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                shared.scores[half][member][n] = make_float4(part[n][0], part[n][1], part[n][2], part[n][3]);
            }
            __syncthreads();

            const int position = stage * kStage + pair;
            const int limit[2] = {limit_of(vector[0]), limit_of(vector[1])};
            float highest[2] = {top[0], top[1]};
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const float4 x = shared.scores[0][member][n];
                const float4 y = shared.scores[1][member][n];
                part[n][0] = position + 8 * n < limit[0] ? (x.x + y.x) * a.nope_factor : -FLT_MAX;
                part[n][1] = position + 8 * n + 1 < limit[0] ? (x.y + y.y) * a.nope_factor : -FLT_MAX;
                part[n][2] = position + 8 * n < limit[1] ? (x.z + y.z) * a.nope_factor : -FLT_MAX;
                part[n][3] = position + 8 * n + 1 < limit[1] ? (x.w + y.w) * a.nope_factor : -FLT_MAX;
                highest[0] = fmaxf(highest[0], fmaxf(part[n][0], part[n][1]));
                highest[1] = fmaxf(highest[1], fmaxf(part[n][2], part[n][3]));
            }
            uint32_t weights[4];
            float keep[2];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                highest[r] = quad_max(highest[r]);
                keep[r] = __expf(top[r] - highest[r]);
                top[r] = highest[r];
                float sum = 0.0f;
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const uint32_t two = pack_pair<T>(__expf(part[n][2 * r] - top[r]), __expf(part[n][2 * r + 1] - top[r]));
                    const float2 rounded = unpack_pair<T>(two);  // what the values are multiplied with
                    sum += rounded.x + rounded.y;
                    weights[2 * n + r] = two;
                }
                total[r] = total[r] * keep[r] + quad_sum(sum);
            }
            if (__any_sync(0xFFFFFFFFu, keep[0] != 1.0f || keep[1] != 1.0f)) {
                #pragma unroll
                for (int n = 0; n < kGroupParts * 8 * 4; ++n) {
                    o[n / 32][n / 4 % 8][n % 4] *= keep[n >> 1 & 1];
                }
            }
#if AYAKA_HAS_SM90A
            wgmma_begin();
            #pragma unroll
            for (int p = 0; p < kGroupParts; ++p) {
                wgmma_m64n64k16<T>(o[p], weights, wgmma_matrix(tokens[half * kGroupParts + p]));
            }
            wgmma_end();
#else
            #pragma unroll
            for (int step = 0; step < kGroupParts * 4; ++step) {
                const int token = lane % 16;
                const int word = step % 4 * 2 + (lane >> 4);
                uint32_t value[4];
                ldmatrix_x4_trans(value, &tokens[half * kGroupParts + step / 4][token][(word ^ token % 8) * 16]);
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    float(&d)[4] = o[step / 4][step % 4 * 2 + n];
                    mma_m16n8k16<T>(
                        d[0], d[1], d[2], d[3], weights[0], weights[1], weights[2], weights[3], value[2 * n],
                        value[2 * n + 1]);
                }
            }
#endif
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (rows[r] < 0) {
            continue;
        }
        const int64_t index = index_of(vector[r], rows[r]);
        const float scale = total[r] > 0.0f ? 1.0f / total[r] : 0.0f;
        float* sums = a.splits > 1 ? a.sums + (index * a.splits + blockIdx.z) * (kLatent + 2) : nullptr;
        T* to = static_cast<T*>(a.out) + index * kLatent;
        #pragma unroll
        for (int n = 0; n < kGroupParts * 8; ++n) {
            const int channel = half * (kLatent / 2) + 8 * n + pair;
            const float(&d)[4] = o[n / 8][n % 8];
            if (sums != nullptr) {
                *reinterpret_cast<float2*>(sums + channel) = make_float2(d[2 * r], d[2 * r + 1]);
            } else {
                *reinterpret_cast<uint32_t*>(to + channel) = pack_pair<T>(d[2 * r] * scale, d[2 * r + 1] * scale);
            }
        }
        if (sums != nullptr && half == 0 && lane % 4 == 0) {
            *reinterpret_cast<float2*>(sums + kLatent) = make_float2(top[r], total[r]);
        }
    }
}

// Grid: query vectors. Joins the parts of each, a thread four channels of them.
template <typename T>
__global__ void mla_join_kernel(const float* __restrict__ sums, T* __restrict__ out, int32_t splits, float out_factor) {
    constexpr int kAhead = 4;
    const int tid = threadIdx.x;
    const float* parts = sums + static_cast<int64_t>(blockIdx.x) * splits * (kLatent + 2);
    __shared__ float s_weight[AYAKA_MLA_MAX_SPLITS];
    __shared__ float s_top;
    __shared__ float s_total;

    float2 part = make_float2(-FLT_MAX, 0.0f);
    if (tid < splits) {
        part = *reinterpret_cast<const float2*>(parts + tid * (kLatent + 2) + kLatent);
    }
    float top = part.y > 0.0f ? part.x : -FLT_MAX;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, off));
    }
    if (tid == 0) {  // splits fit into one warp
        s_top = top;
    }
    __syncthreads();
    if (tid < splits) {
        s_weight[tid] = part.y > 0.0f ? __expf(part.x - s_top) : 0.0f;
    }
    float total = tid < splits && part.y > 0.0f ? part.y * __expf(part.x - s_top) : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        total += __shfl_xor_sync(0xFFFFFFFFu, total, off);
    }
    if (tid == 0) {
        s_total = total;
    }
    __syncthreads();
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll 1
    for (int s = 0; s < splits; s += kAhead) {
        float4 v[kAhead];
        #pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const float* from = parts + min(s + i, splits - 1) * (kLatent + 2) + tid * 4;
            const float2 low = *reinterpret_cast<const float2*>(from);  // parts are not aligned to 16 bytes
            const float2 high = *reinterpret_cast<const float2*>(from + 2);
            v[i] = make_float4(low.x, low.y, high.x, high.y);
        }
        #pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const float weight = s + i < splits ? s_weight[s + i] : 0.0f;
            o.x = fmaf(v[i].x, weight, o.x);
            o.y = fmaf(v[i].y, weight, o.y);
            o.z = fmaf(v[i].z, weight, o.z);
            o.w = fmaf(v[i].w, weight, o.w);
        }
    }
    const float scale = s_total > 0.0f ? out_factor / s_total : 0.0f;
    *reinterpret_cast<uint2*>(out + static_cast<int64_t>(blockIdx.x) * kLatent + tid * 4) =
        make_uint2(pack_pair<T>(o.x * scale, o.y * scale), pack_pair<T>(o.z * scale, o.w * scale));
}

// Grid: rows. 144 vectors of four channels.
template <typename T, bool IS_FP8>
__global__ void mla_store_kernel(
    const T* __restrict__ ckv,
    const T* __restrict__ kpe,
    void* __restrict__ ckv_cache,
    void* __restrict__ kpe_cache,
    const int64_t* __restrict__ slot_mapping,
    float ckv_inverse,
    float kpe_inverse
) {
    const int64_t row = blockIdx.x;
    const int64_t slot = slot_mapping[row];
    const int channel = threadIdx.x * 4;
    const bool latent = channel < kLatent;
    const T* from = latent ? ckv + row * kLatent + channel : kpe + row * kRotary + channel - kLatent;
    void* cache = latent ? ckv_cache : kpe_cache;
    const int64_t to = latent ? slot * kLatent + channel : slot * kRotary + channel - kLatent;
    const uint2 bits = *reinterpret_cast<const uint2*>(from);
    if constexpr (IS_FP8) {
        const float inverse = latent ? ckv_inverse : kpe_inverse;
        const float2 a = unpack_pair<T>(bits.x);
        const float2 b = unpack_pair<T>(bits.y);
        const uint32_t packed = static_cast<uint32_t>(ayaka::f32_to_fp8_e4m3fn(a.x * inverse)) |
                                static_cast<uint32_t>(ayaka::f32_to_fp8_e4m3fn(a.y * inverse)) << 8 |
                                static_cast<uint32_t>(ayaka::f32_to_fp8_e4m3fn(b.x * inverse)) << 16 |
                                static_cast<uint32_t>(ayaka::f32_to_fp8_e4m3fn(b.y * inverse)) << 24;
        *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(cache) + to) = packed;
    } else {
        *reinterpret_cast<uint2*>(static_cast<T*>(cache) + to) = bits;
    }
}

template <typename T, bool IS_FP8, int GROUPS>
cudaError_t launch_tiles(const Args& a, const dim3& grid, cudaStream_t stream) {
    constexpr size_t kBytes = sizeof(Shared<Multiplied<T, IS_FP8>, GROUPS, kBuffersOf<IS_FP8>>);
    const auto kernel = mla_tile_kernel<T, IS_FP8, GROUPS>;
    if (kBytes > 48 * 1024) {
        const cudaError_t status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes);
        if (status != cudaSuccess) {
            return status;
        }
    }
    kernel<<<grid, GROUPS * kQuarters * 32, kBytes, stream>>>(a);
    return cudaGetLastError();
}

template <typename T, bool IS_FP8>
int32_t launch(const Args& args, cudaStream_t stream) {
    Args a = args;
    const bool wide = a.tile_heads * a.tile_rows > 16;
    const dim3 grid((a.heads + a.tile_heads - 1) / a.tile_heads, (a.rows + a.tile_rows - 1) / a.tile_rows, a.splits);
    const cudaError_t status = wide ? launch_tiles<T, IS_FP8, 2>(a, grid, stream) : launch_tiles<T, IS_FP8, 1>(a, grid, stream);
    if (status != cudaSuccess) {
        return -3;
    }
    if (a.splits > 1) {
        mla_join_kernel<T><<<a.rows * a.heads, 128, 0, stream>>>(a.sums, static_cast<T*>(a.out), a.splits, a.out_factor);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

// Whether steps with 64 query vectors or more use the tile for warpgroups: AYAKA_CUDA_WGMMA=1, on SM 9.0. Off by default
// until it has been measured on such a GPU. With AYAKA_CUDA_WGMMA=always every GPU takes it, for tests.
enum class Warpgroups { kNever, kPlain, kTensorCopies };
Warpgroups warpgroups() {
    static const int wanted = [] {
        const char* value = std::getenv("AYAKA_CUDA_WGMMA");
        return value == nullptr ? 0 : std::strcmp(value, "always") == 0 ? 2 : std::strcmp(value, "1") == 0 ? 1 : 0;
    }();
    int device = 0;
    int major = 0;
    int minor = 0;
    if (wanted == 0 || cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        return Warpgroups::kNever;
    }
    if (major == 9 && minor == 0) {
        return Warpgroups::kTensorCopies;
    }
    return wanted == 2 ? Warpgroups::kPlain : Warpgroups::kNever;
}

template <typename T>
int32_t launch_warpgroups(const Args& args, int64_t cache_tokens, Warpgroups how, cudaStream_t stream) {
    GroupArgs given{};
    given.a = args;
    Args& a = given.a;
    a.tile_heads = a.heads < kGroupVectors ? a.heads : kGroupVectors;
    a.tile_rows = kGroupVectors / a.tile_heads;
    constexpr bool kBf16 = std::is_same_v<T, __nv_bfloat16>;
    if (how == Warpgroups::kTensorCopies &&
        (!ayaka::tma::describe(given.ckv_map, a.ckv, kBf16, kLatent, cache_tokens, kPartChannels, kStage) ||
         !ayaka::tma::describe(given.kpe_map, a.kpe, kBf16, kRotary, cache_tokens, kPartChannels, kStage))) {
        return -2;
    }
    const auto kernel = mla_warpgroup_kernel<T>;
    if (sizeof(GroupShared) > 48 * 1024 &&
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(GroupShared)) != cudaSuccess) {
        return -3;
    }
    const dim3 grid((a.heads + a.tile_heads - 1) / a.tile_heads, (a.rows + a.tile_rows - 1) / a.tile_rows, a.splits);
    kernel<<<grid, kGroupThreads, sizeof(GroupShared), stream>>>(given);
    if (a.splits > 1) {
        mla_join_kernel<T><<<a.rows * a.heads, 128, 0, stream>>>(a.sums, static_cast<T*>(a.out), a.splits, a.out_factor);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

bool aligned(const void* pointer, uintptr_t bytes) {
    return (reinterpret_cast<uintptr_t>(pointer) & (bytes - 1)) == 0;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_mla_attention_ex(
    const void* q_nope,
    const void* q_pe,
    const void* ckv_cache,
    const void* kpe_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const int32_t* request_of_row,
    const int32_t* row_positions,
    void* out,
    float* sums,
    int32_t rows,
    int32_t heads,
    int32_t max_blocks,
    int32_t block_size,
    int32_t splits,
    int32_t tile_vectors,
    int32_t dtype,
    int32_t is_fp8_cache,
    float scale,
    float ckv_scale,
    float kpe_scale,
    int32_t cache_blocks,
    void* stream
) {
    if (rows <= 0 || heads <= 0) {
        return 0;
    }
    if (!q_nope || !q_pe || !ckv_cache || !kpe_cache || !block_table || !kv_lengths || !request_of_row ||
        !row_positions || !out || splits < 1 || splits > AYAKA_MLA_MAX_SPLITS || (splits > 1 && !sums)) {
        return -1;
    }
    const bool fp8 = is_fp8_cache != 0;
    const uintptr_t cache_bytes = fp8 ? 8 : 16;
    if (block_size <= 0 || block_size % 16 != 0 || (tile_vectors != 16 && tile_vectors != 32) ||
        !aligned(ckv_cache, cache_bytes) || !aligned(kpe_cache, cache_bytes) || !aligned(q_nope, 4) ||
        !aligned(q_pe, 4) || !aligned(out, 8) || !aligned(sums, 8)) {
        return -2;
    }
    const float factor = fp8 ? kFp8Factor : 1.0f;
    Args args{};
    args.q_nope = q_nope;
    args.q_pe = q_pe;
    args.ckv = ckv_cache;
    args.kpe = kpe_cache;
    args.block_table = block_table;
    args.kv_lengths = kv_lengths;
    args.request_of_row = request_of_row;
    args.row_positions = row_positions;
    args.out = out;
    args.sums = sums;
    args.rows = rows;
    args.heads = heads;
    args.max_blocks = max_blocks;
    args.block_size = block_size;
    args.tile_heads = heads < tile_vectors ? heads : tile_vectors;
    args.tile_rows = tile_vectors / args.tile_heads;
    args.splits = splits;
    args.nope_factor = scale * (fp8 ? ckv_scale * factor : 1.0f);
    args.pe_factor = scale * (fp8 ? kpe_scale * factor : 1.0f);
    args.out_factor = fp8 ? ckv_scale * factor : 1.0f;
    const auto on = reinterpret_cast<cudaStream_t>(stream);
    // The tile decides how a result is rounded, and a CUDA graph may hold more rows than a step has. So, like the splits,
    // it changes with the rows only between 8 and 9: there are 64 query vectors with any number of rows, or with 9.
    const bool fills = heads >= kGroupVectors || (rows > 8 && heads * 9 >= kGroupVectors);
    const Warpgroups how = warpgroups();
    if (how != Warpgroups::kNever && fills && !fp8 && cache_blocks > 0 &&
        (dtype == AYAKA_DTYPE_BF16 || dtype == AYAKA_DTYPE_FP16)) {
        const int64_t tokens = static_cast<int64_t>(cache_blocks) * block_size;
        const int32_t status = dtype == AYAKA_DTYPE_BF16 ? launch_warpgroups<__nv_bfloat16>(args, tokens, how, on)
                                                         : launch_warpgroups<__half>(args, tokens, how, on);
        if (status != -2) {
            return status;
        }
    }
    switch (dtype) {
        case AYAKA_DTYPE_BF16:
            return fp8 ? launch<__nv_bfloat16, true>(args, on) : launch<__nv_bfloat16, false>(args, on);
        case AYAKA_DTYPE_FP16:
            return fp8 ? launch<__half, true>(args, on) : launch<__half, false>(args, on);
        default:
            return -2;
    }
}

AYAKA_API int32_t ayaka_mla_attention(
    const void* q_nope,
    const void* q_pe,
    const void* ckv_cache,
    const void* kpe_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const int32_t* request_of_row,
    const int32_t* row_positions,
    void* out,
    float* sums,
    int32_t rows,
    int32_t heads,
    int32_t max_blocks,
    int32_t block_size,
    int32_t splits,
    int32_t tile_vectors,
    int32_t dtype,
    int32_t is_fp8_cache,
    float scale,
    float ckv_scale,
    float kpe_scale,
    void* stream
) {
    return ayaka_mla_attention_ex(
        q_nope, q_pe, ckv_cache, kpe_cache, block_table, kv_lengths, request_of_row, row_positions, out, sums, rows, heads,
        max_blocks, block_size, splits, tile_vectors, dtype, is_fp8_cache, scale, ckv_scale, kpe_scale, 0, stream);
}

AYAKA_API int32_t ayaka_mla_store(
    const void* ckv,
    const void* kpe,
    void* ckv_cache,
    void* kpe_cache,
    const int64_t* slot_mapping,
    int32_t rows,
    int32_t dtype,
    int32_t is_fp8_cache,
    float ckv_scale,
    float kpe_scale,
    void* stream
) {
    if (rows <= 0) {
        return 0;
    }
    if (!ckv || !kpe || !ckv_cache || !kpe_cache || !slot_mapping) {
        return -1;
    }
    if (!aligned(ckv, 8) || !aligned(kpe, 8) || !aligned(ckv_cache, 8) || !aligned(kpe_cache, 8)) {
        return -2;
    }
    const auto on = reinterpret_cast<cudaStream_t>(stream);
    constexpr int kThreads = kChannels / 4;
    const auto run = [&](auto type, auto fp8) {
        using T = decltype(type);
        mla_store_kernel<T, decltype(fp8)::value><<<rows, kThreads, 0, on>>>(
            static_cast<const T*>(ckv), static_cast<const T*>(kpe), ckv_cache, kpe_cache, slot_mapping,
            1.0f / ckv_scale, 1.0f / kpe_scale);
        return cudaGetLastError() == cudaSuccess ? 0 : -3;
    };
    switch (dtype) {
        case AYAKA_DTYPE_BF16:
            return is_fp8_cache ? run(__nv_bfloat16{}, std::true_type{}) : run(__nv_bfloat16{}, std::false_type{});
        case AYAKA_DTYPE_FP16:
            return is_fp8_cache ? run(__half{}, std::true_type{}) : run(__half{}, std::false_type{});
        default:
            return -2;
    }
}

}  // extern "C"
