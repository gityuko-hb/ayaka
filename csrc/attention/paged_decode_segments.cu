/*
 * Decode attention over paged keys and values whose result does not depend on how the work is shared out.
 *
 * The tokens a request sees are cut into segments by its own length alone. The softmax of each segment is joined with
 * the ones before it, in order. How many blocks compute the segments is a separate choice (`pieces`): one block joins
 * them as it goes, several leave them in `partials` for the last one to finish. The arithmetic is the same, so a
 * request gets the same bits alone, in a batch of any size, and in a CUDA graph with more rows than requests.
 *
 * ayaka_paged_decode_pieces chooses the blocks: enough to keep every SM busy, but not a few more than the GPU holds at
 * a time, because those would run after all others and leave it idle meanwhile.
 */

#include <atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdint.h>

#include "ayaka_arch.cuh"
#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"
#include "paged_decode_group.cuh"

namespace {

using namespace ayaka::decode;

constexpr int kSegmentTokens = 128;  // the least a segment has, except for the last one
constexpr int kMaxSegments = AYAKA_DECODE_SEGMENTS;
constexpr int kPrefetch = 4;         // segments the last block reads at a time

// The segments of a request.
struct Segments {
    int start;
    int tokens;  // of each
    int count;
    __device__ __forceinline__ Segments(int kv_len, int window_size) {
        start = window_size > 0 && kv_len > window_size ? kv_len - window_size : 0;
        const int seen = kv_len - start;
        const int wanted = min((seen + kSegmentTokens - 1) / kSegmentTokens, kMaxSegments);
        tokens = ((seen + wanted - 1) / wanted + 15) & ~15;
        count = (seen + tokens - 1) / tokens;
    }
};

// How much two softmaxes weigh in the one over the tokens of both: the largest score and the sum of weights of the first
// become those of both. Everything that joins segments goes through here, so that it always rounds the same way.
__device__ __forceinline__ void join(float& m, float& l, float other_m, float other_l, float& mine, float& theirs) {
    const float top = fmaxf(m, other_m);
    mine = l > 0.0f ? __expf(m - top) : 0.0f;
    theirs = other_l > 0.0f ? __expf(other_m - top) : 0.0f;
    l = __fadd_rn(__fmul_rn(l, mine), __fmul_rn(other_l, theirs));
    m = top;
}

__device__ __forceinline__ float4 join(const float4& o, const float4& other, float mine, float theirs) {
    return make_float4(
        __fadd_rn(__fmul_rn(o.x, mine), __fmul_rn(other.x, theirs)),
        __fadd_rn(__fmul_rn(o.y, mine), __fmul_rn(other.y, theirs)),
        __fadd_rn(__fmul_rn(o.z, mine), __fmul_rn(other.z, theirs)),
        __fadd_rn(__fmul_rn(o.w, mine), __fmul_rn(other.w, theirs)));
}

// Grid: (key/value heads x tiles of query heads, requests, pieces).
template <typename T, bool IS_FP8, int HEAD_DIM, int HEADS>
__global__ void paged_decode_segments_kernel(
    const T* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ kv_lengths,
    const float* __restrict__ sinks,
    float* __restrict__ partials,  // the outputs of every segment, then (m, l) of every segment
    int32_t* __restrict__ counters,
    T* __restrict__ out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t layout,
    int32_t block_size,
    int32_t block_shift,
    int32_t max_blocks,
    float scale,
    float k_scale,
    float v_scale,
    int32_t window_size
) {
    constexpr int kLanes = HEAD_DIM / kLaneValues;
    constexpr int kVectors = HEAD_DIM / 4;  // of four values

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.y;
    const int piece = blockIdx.z;
    const int per_kv = num_heads / num_kv_heads;
    const int tiles = (per_kv + HEADS - 1) / HEADS;
    const int kv_h = blockIdx.x / tiles;
    const int first_head = kv_h * per_kv + (blockIdx.x % tiles) * HEADS;
    const int heads = min(HEADS, (kv_h + 1) * per_kv - first_head);
    const int64_t first_out = static_cast<int64_t>(b) * num_heads + first_head;
    const int kv_len = kv_lengths[b];

    if (kv_len <= 0) {
        for (int at = tid; piece == 0 && at < heads * kVectors; at += kThreadsPerBlock) {
            const int64_t to = (first_out + at / kVectors) * HEAD_DIM + at % kVectors * 4;
            *reinterpret_cast<uint2*>(out + to) = make_uint2(0u, 0u);
        }
        return;
    }
    const Segments segments(kv_len, window_size);
    const int pieces = gridDim.z;
    const int first_segment = static_cast<int>(static_cast<int64_t>(piece) * segments.count / pieces);
    const int end_segment = static_cast<int>(static_cast<int64_t>(piece + 1) * segments.count / pieces);
    if (first_segment == end_segment) {
        return;
    }
    const bool alone = min(pieces, segments.count) == 1;

    __shared__ float s_m[kWarpsPerBlock][HEADS];
    __shared__ float s_l[kWarpsPerBlock][HEADS];
    __shared__ float s_o[kWarpsPerBlock][HEADS][HEAD_DIM];
    __shared__ int s_arrived;
    // The softmax over all segments so far. In registers it would take room from the loop over the tokens.
    __shared__ float s_all_m[HEADS];
    __shared__ float s_all_l[HEADS];
    __shared__ float s_mine[HEADS];
    __shared__ float s_theirs[HEADS];
    __shared__ float4 s_all_o[HEADS * kVectors];
    for (int at = tid; at < HEADS * kVectors; at += kThreadsPerBlock) {
        s_all_o[at] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (tid < HEADS) {
        s_all_m[tid] = -FLT_MAX;
        s_all_l[tid] = 0.0f;
    }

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
    const PagedTokens from{
        k_cache,
        v_cache,
        block_table + static_cast<int64_t>(b) * max_blocks,
        static_cast<int64_t>(block_size) * num_kv_heads * HEAD_DIM,
        (layout == AYAKA_LAYOUT_NHD ? num_kv_heads : 1) * HEAD_DIM,
        kv_h * (layout == AYAKA_LAYOUT_NHD ? 1 : block_size) * HEAD_DIM + value,
        block_size,
        block_shift,
    };

    // Segment s of head h of the whole launch. A head has its segments side by side: the last block reads them all.
    float4* outputs = reinterpret_cast<float4*>(partials);
    const int64_t all_segments = static_cast<int64_t>(batch) * num_heads * kMaxSegments;
    float2* weights = reinterpret_cast<float2*>(partials + all_segments * HEAD_DIM);
    const auto segment_of = [&](int h, int s) { return (first_out + h) * kMaxSegments + s; };

    #pragma unroll 1
    for (int s = first_segment; s < end_segment; ++s) {
        {
            Partial<HEADS> p;
            clear(p);
            const int tok_start = segments.start + s * segments.tokens;
            attend_tokens<T, IS_FP8, HEAD_DIM>(p, qv, from, tok_start, min(tok_start + segments.tokens, kv_len));
            __syncthreads();  // the block has read what the segment before left in shared memory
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
            __syncthreads();
        }
        // The weights first, one thread for each head.
        if (tid < heads) {
            const int h = tid;
            float m = s_m[0][h];
            #pragma unroll
            for (int w = 1; w < kWarpsPerBlock; ++w) {
                m = fmaxf(m, s_m[w][h]);
            }
            float l = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                const float weight = s_l[w][h] > 0.0f ? __expf(s_m[w][h] - m) : 0.0f;
                l += s_l[w][h] * weight;
                s_m[w][h] = weight;
            }
            if (alone) {
                join(s_all_m[h], s_all_l[h], m, l, s_mine[h], s_theirs[h]);
            } else {
                weights[segment_of(h, s)] = make_float2(m, l);
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int at = tid; at < heads * kVectors; at += kThreadsPerBlock) {
            const int h = at / kVectors;
            const int d = at % kVectors * 4;
            float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                const float weight = s_m[w][h];
                o.x += s_o[w][h][d + 0] * weight;
                o.y += s_o[w][h][d + 1] * weight;
                o.z += s_o[w][h][d + 2] * weight;
                o.w += s_o[w][h][d + 3] * weight;
            }
            if (alone) {
                s_all_o[at] = join(s_all_o[at], o, s_mine[h], s_theirs[h]);
            } else {
                outputs[segment_of(h, s) * kVectors + d / 4] = o;
            }
        }
    }

    if (!alone) {
        int32_t* counter = counters + static_cast<int64_t>(b) * gridDim.x + blockIdx.x;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            s_arrived = ayaka::ptx::atomic_add_acquire(counter, 1) + 1;
        }
        __syncthreads();
        if (s_arrived != min(pieces, segments.count)) {
            return;
        }
        if (tid == 0) {
            *counter = 0;
        }
        #pragma unroll 1
        for (int at = tid; at < heads * kVectors; at += kThreadsPerBlock) {
            const int h = at / kVectors;
            const int64_t first = segment_of(h, 0);
            float all_m = -FLT_MAX;
            float all_l = 0.0f;
            float4 all_o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll 1
            for (int s = 0; s < segments.count; s += kPrefetch) {
                float4 o[kPrefetch];
                float m[kPrefetch];
                float l[kPrefetch];
                #pragma unroll
                for (int i = 0; i < kPrefetch; ++i) {
                    const int64_t segment = first + min(s + i, segments.count - 1);
                    o[i] = ayaka::ptx::ld_global_cg(outputs + segment * kVectors + at % kVectors);
                    m[i] = ayaka::ptx::ld_global_cg_f32(&weights[segment].x);
                    l[i] = ayaka::ptx::ld_global_cg_f32(&weights[segment].y);
                }
                #pragma unroll
                for (int i = 0; i < kPrefetch; ++i) {
                    if (s + i < segments.count) {
                        float mine;
                        float theirs;
                        join(all_m, all_l, m[i], l[i], mine, theirs);
                        all_o = join(all_o, o[i], mine, theirs);
                    }
                }
            }
            s_all_o[at] = all_o;
            if (at % kVectors == 0) {
                s_all_m[h] = all_m;
                s_all_l[h] = all_l;
            }
        }
    }
    __syncthreads();

    if (tid < heads) {
        float mine = 1.0f;
        if (sinks != nullptr) {
            float theirs;
            join(s_all_m[tid], s_all_l[tid], sinks[first_head + tid], 1.0f, mine, theirs);
        }
        s_mine[tid] = s_all_l[tid] > 0.0f ? mine * ((IS_FP8 ? v_scale * kFp8Factor : 1.0f) / s_all_l[tid]) : 0.0f;
    }
    __syncthreads();
    #pragma unroll 1
    for (int at = tid; at < heads * kVectors; at += kThreadsPerBlock) {
        const float factor = s_mine[at / kVectors];
        const float4 o = s_all_o[at];
        const T pack[4] = {
            ayaka::from_float<T>(o.x * factor),
            ayaka::from_float<T>(o.y * factor),
            ayaka::from_float<T>(o.z * factor),
            ayaka::from_float<T>(o.w * factor),
        };
        const int64_t to = (first_out + at / kVectors) * HEAD_DIM + at % kVectors * 4;
        *reinterpret_cast<uint2*>(out + to) = *reinterpret_cast<const uint2*>(pack);
    }
}

struct Args {
    const void* q;
    const void* k_cache;
    const void* v_cache;
    const int32_t* block_table;
    const int32_t* kv_lengths;
    const float* sinks;
    float* partials;
    int32_t* counters;
    void* out;
    int32_t batch;
    int32_t num_heads;
    int32_t num_kv_heads;
    int32_t block_size;
    int32_t max_blocks;
    int32_t pieces;
    int32_t layout;
    float scale;
    float k_scale;
    float v_scale;
    int32_t window_size;
    cudaStream_t stream;
};

// Blocks of this kernel that the current GPU runs at the same time.
template <typename T, bool IS_FP8, int HEAD_DIM, int HEADS>
int blocks_at_once() {
    static std::atomic<int> known[64];
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device >= 64) {
        return 1;
    }
    int blocks = known[device].load(std::memory_order_relaxed);
    if (blocks == 0) {
        int sms = 1;
        int registers = 1;  // of an SM
        int shared = 1;
        cudaFuncAttributes kernel{};
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&registers, cudaDevAttrMaxRegistersPerMultiprocessor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device) != cudaSuccess ||
            cudaFuncGetAttributes(&kernel, paged_decode_segments_kernel<T, IS_FP8, HEAD_DIM, HEADS>) != cudaSuccess) {
            return 1;
        }
        const int by_registers = registers / ((kernel.numRegs + 7) / 8 * 8 * kThreadsPerBlock);
        const int by_shared = shared / static_cast<int>(kernel.sharedSizeBytes + 1);
        const int per_sm = by_registers < by_shared ? by_registers : by_shared;
        blocks = sms * (per_sm < 1 ? 1 : (per_sm > 16 ? 16 : per_sm));  // an SM has room for 2048 threads
        known[device].store(blocks, std::memory_order_relaxed);
    }
    return blocks;
}

// Either launches, or only says how many pieces to use.
template <typename T, bool IS_FP8, int HEAD_DIM, int HEADS>
int32_t run(const Args* args, int32_t batch, int32_t num_heads, int32_t num_kv_heads, int32_t segments) {
    const int32_t tiles = (num_heads / num_kv_heads + HEADS - 1) / HEADS;
    if (args == nullptr) {
        const int64_t at_once = blocks_at_once<T, IS_FP8, HEAD_DIM, HEADS>();
        const int64_t each = static_cast<int64_t>(batch) * num_kv_heads * tiles;
        // Rounds of blocks that run together, times the segments of one block.
        const auto time = [&](int32_t pieces) {
            return ((each * pieces + at_once - 1) / at_once) * ((segments + pieces - 1) / pieces);
        };
        int64_t best = time(1);
        for (int32_t pieces = 2; pieces <= segments; ++pieces) {
            best = time(pieces) < best ? time(pieces) : best;
        }
        // Blocks without a segment cost a little too, so the fewest that come close.
        int32_t pieces = 1;
        while (time(pieces) * 8 > best * 9) {
            ++pieces;
        }
        return pieces;
    }
    const Args& a = *args;
    int32_t shift = -1;
    for (int32_t s = 0; s < 31; ++s) {
        if (a.block_size == 1 << s) {
            shift = s;
        }
    }
    const dim3 grid(num_kv_heads * tiles, batch, a.pieces);
    paged_decode_segments_kernel<T, IS_FP8, HEAD_DIM, HEADS><<<grid, kThreadsPerBlock, 0, a.stream>>>(
        static_cast<const T*>(a.q), a.k_cache, a.v_cache, a.block_table, a.kv_lengths, a.sinks, a.partials, a.counters,
        static_cast<T*>(a.out), batch, num_heads, num_kv_heads, a.layout, a.block_size, shift, a.max_blocks, a.scale,
        a.k_scale, a.v_scale, a.window_size);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

template <typename T, bool IS_FP8, int HEAD_DIM>
int32_t run_heads(const Args* args, int32_t batch, int32_t num_heads, int32_t num_kv_heads, int32_t segments) {
    const int32_t per_kv = num_heads / num_kv_heads;
    if (per_kv == 1) {
        return run<T, IS_FP8, HEAD_DIM, 1>(args, batch, num_heads, num_kv_heads, segments);
    }
    if (per_kv == 2) {
        return run<T, IS_FP8, HEAD_DIM, 2>(args, batch, num_heads, num_kv_heads, segments);
    }
    if (per_kv <= 4) {
        return run<T, IS_FP8, HEAD_DIM, 4>(args, batch, num_heads, num_kv_heads, segments);
    }
    return run<T, IS_FP8, HEAD_DIM, 8>(args, batch, num_heads, num_kv_heads, segments);
}

template <typename T, bool IS_FP8>
int32_t run_width(
    const Args* args, int32_t batch, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim, int32_t segments
) {
    switch (head_dim) {
        case 64:
            return run_heads<T, IS_FP8, 64>(args, batch, num_heads, num_kv_heads, segments);
        case 128:
            return run_heads<T, IS_FP8, 128>(args, batch, num_heads, num_kv_heads, segments);
        case 256:
            return run_heads<T, IS_FP8, 256>(args, batch, num_heads, num_kv_heads, segments);
        default:
            return -2;
    }
}

int32_t run_type(
    const Args* args, int32_t batch, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim, int32_t dtype, bool fp8,
    int32_t segments
) {
    if (batch <= 0 || num_kv_heads <= 0 || num_heads <= 0 || num_heads % num_kv_heads != 0) {
        return -2;
    }
    if (dtype == AYAKA_DTYPE_BF16) {
        return fp8 ? run_width<__nv_bfloat16, true>(args, batch, num_heads, num_kv_heads, head_dim, segments)
                   : run_width<__nv_bfloat16, false>(args, batch, num_heads, num_kv_heads, head_dim, segments);
    }
    if (dtype == AYAKA_DTYPE_FP16) {
        return fp8 ? run_width<__half, true>(args, batch, num_heads, num_kv_heads, head_dim, segments)
                   : run_width<__half, false>(args, batch, num_heads, num_kv_heads, head_dim, segments);
    }
    return -2;
}

bool aligned(const void* pointer, uintptr_t bytes) {
    return (reinterpret_cast<uintptr_t>(pointer) & (bytes - 1)) == 0;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_paged_decode_pieces(
    int32_t batch, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim, int32_t dtype, int32_t is_fp8_cache,
    int64_t max_tokens
) {
    const int64_t segments = (max_tokens + kSegmentTokens - 1) / kSegmentTokens;
    return run_type(nullptr, batch, num_heads, num_kv_heads, head_dim, dtype, is_fp8_cache != 0,
                    segments < 1 ? 1 : (segments < kMaxSegments ? static_cast<int32_t>(segments) : kMaxSegments));
}

AYAKA_API int32_t ayaka_paged_decode_segments(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const float* sinks,
    float* partials,
    int32_t* counters,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks,
    int32_t pieces,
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
    if (q == nullptr || k_cache == nullptr || v_cache == nullptr || block_table == nullptr || kv_lengths == nullptr ||
        out == nullptr || block_size <= 0 || pieces < 1 ||
        (pieces > 1 && (partials == nullptr || counters == nullptr))) {
        return -1;
    }
    const uintptr_t cache_bytes = is_fp8_cache != 0 ? 8 : 16;
    if (!aligned(q, 16) || !aligned(k_cache, cache_bytes) || !aligned(v_cache, cache_bytes) || !aligned(out, 8) ||
        !aligned(partials, 16) || (layout != AYAKA_LAYOUT_NHD && layout != AYAKA_LAYOUT_HND)) {
        return -2;
    }
    const Args args{q, k_cache, v_cache, block_table, kv_lengths, sinks, partials, counters, out, batch, num_heads,
                    num_kv_heads, block_size, max_blocks, pieces < kMaxSegments ? pieces : kMaxSegments, layout, scale,
                    k_scale, v_scale, window_size, reinterpret_cast<cudaStream_t>(stream)};
    return run_type(&args, batch, num_heads, num_kv_heads, head_dim, dtype, is_fp8_cache != 0, kMaxSegments);
}

}  // extern "C"
