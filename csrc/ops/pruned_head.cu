/*
 * The most likely token of one hidden state, without reading the whole output head.
 *
 * A head of 248,320 x 2,048 in BF16 is 1 GB, and a greedy decode step reads all of it to keep one
 * row. Here a 4-bit copy of the head gives every row an estimate and a bound on its error, and only
 * the rows whose bound reaches the best exact logit found so far are read in full.
 *
 * With mu the mean row, P an orthonormal basis of `rank` directions and q = h - P (P^T h):
 *
 *     w_v . h  =  mu . h  +  coords_v . (P^T h)  +  residual_v . h
 *     estimate_v = mu . h + coords_v . (P^T h) + step_v * sum_k (code_vk - 7.5) q_k
 *     |w_v . h - estimate_v| <= radius_v |q| + slack_v |h|            (Cauchy-Schwarz)
 *
 * radius_v is the norm of what the codes miss. slack_v covers the rounding of the coordinates and of
 * the float32 sums; see ayaka.layers.embedding.pruned, which builds all of it.
 *
 * The answer is that of a dense BF16 head followed by ayaka_fused_argmax: exact products are summed
 * in float32 and rounded to BF16 before they are compared, and the smallest id wins a tie. How many
 * rows survive changes the time a step takes, never its token.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_kernels.h"

namespace {

constexpr int32_t kProjectThreads = 256;
constexpr int32_t kScanWarps = 4;
constexpr int32_t kScanRows = 2;  // rows of one warp
constexpr int32_t kRowsPerScanBlock = kScanWarps * kScanRows;
constexpr int32_t kSeedBlocks = 64;
constexpr int32_t kExactThreads = 256;

// Written by the kernels of one step for the ones after them.
struct Shared {
    float mean_dot;      // mu . h
    float code_shift;    // (1 + 7.5 / 16) * sum(q)
    float query_norm;    // |q|
    float hidden_norm;   // |h|
    int32_t best_exact;  // the largest exact logit of the seeds, see ordered()
    int32_t survivors;   // rows read in full, the seeds aside
    uint64_t winner;     // ordered BF16 logit in the high half, ~id in the low one
};
static_assert(sizeof(Shared) <= AYAKA_PRUNED_HEAD_STATE_BYTES, "the state buffer is too small");

// Floats as integers that compare the same way; -0 and +0 are one value.
__device__ __forceinline__ int32_t ordered(float value) {
    const int32_t bits = value == 0.0f ? 0 : __float_as_int(value);
    return bits >= 0 ? bits : static_cast<int32_t>(bits ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float from_ordered(int32_t key) {
    return __int_as_float(key >= 0 ? key : static_cast<int32_t>(key ^ 0x7FFFFFFF));
}

__device__ __forceinline__ uint64_t winner_key(float logit, int32_t row) {
    const float rounded = __bfloat162float(__float2bfloat16(logit));
    const uint32_t high = static_cast<uint32_t>(ordered(rounded)) ^ 0x80000000u;
    return (static_cast<uint64_t>(high) << 32) | static_cast<uint32_t>(~row);
}

// The smallest float32 that rounds to the BF16 value of `logit` or more. BF16 rounds to even, so the
// midpoint below that value counts too.
__device__ __forceinline__ float rounding_edge(float logit) {
    const float top = __bfloat162float(__float2bfloat16(logit));
    const float below = from_ordered(ordered(top) - 0x10000);
    return 0.5f * top + 0.5f * below;
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xFFFFFFFFu, value, offset);
    }
    return value;
}

// Sum over the kExactThreads threads of a block, returned to thread 0.
__device__ __forceinline__ float block_sum(float value, float* scratch) {
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    value = warp_sum(value);
    if (lane == 0) {
        scratch[warp] = value;
    }
    __syncthreads();
    float total = 0.0f;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int32_t i = 0; i < kExactThreads / 32; ++i) {
            total += scratch[i];
        }
    }
    return total;
}

// The exact logit of `row`, on thread 0.
__device__ __forceinline__ float exact_logit(
    const __nv_bfloat16* __restrict__ head,
    const __nv_bfloat16* __restrict__ hidden,
    int32_t row,
    int32_t dim,
    float* scratch
) {
    const __nv_bfloat162* w =
        reinterpret_cast<const __nv_bfloat162*>(head + static_cast<int64_t>(row) * dim);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(hidden);
    float sum = 0.0f;
    for (int32_t k = threadIdx.x * 4; k < dim / 2; k += kExactThreads * 4) {
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const float2 a = __bfloat1622float2(w[k + i]);
            const float2 b = __bfloat1622float2(h[k + i]);
            sum = fmaf(a.x, b.x, sum);
            sum = fmaf(a.y, b.y, sum);
        }
    }
    return block_sum(sum, scratch);
}

// P^T h: one block for each direction.
__global__ void project_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const float* __restrict__ basis,
    float* __restrict__ projected,
    int32_t dim
) {
    __shared__ float scratch[kProjectThreads / 32];
    const float* direction = basis + static_cast<int64_t>(blockIdx.x) * dim;
    float sum = 0.0f;
    for (int32_t k = threadIdx.x; k < dim; k += kProjectThreads) {
        sum = fmaf(direction[k], __bfloat162float(hidden[k]), sum);
    }
    sum = block_sum(sum, scratch);
    if (threadIdx.x == 0) {
        projected[blockIdx.x] = sum;
    }
}

// q = h - P (P^T h), the scalars of the step, and a clean state.
__global__ void residual_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const float* __restrict__ basis,
    const float* __restrict__ mean,
    const float* __restrict__ projected,
    float* __restrict__ query,
    Shared* __restrict__ state,
    int32_t dim,
    int32_t rank
) {
    __shared__ float scratch[kProjectThreads / 32];
    float mean_dot = 0.0f, sum = 0.0f, query_square = 0.0f, hidden_square = 0.0f;
    for (int32_t k = threadIdx.x; k < dim; k += kProjectThreads) {
        const float h = __bfloat162float(hidden[k]);
        float inside = 0.0f;
        for (int32_t r = 0; r < rank; ++r) {
            inside = fmaf(basis[static_cast<int64_t>(r) * dim + k], projected[r], inside);
        }
        const float q = h - inside;
        query[k] = q;
        mean_dot = fmaf(mean[k], h, mean_dot);
        sum += q;
        query_square = fmaf(q, q, query_square);
        hidden_square = fmaf(h, h, hidden_square);
    }
    mean_dot = block_sum(mean_dot, scratch);
    __syncthreads();
    sum = block_sum(sum, scratch);
    __syncthreads();
    query_square = block_sum(query_square, scratch);
    __syncthreads();
    hidden_square = block_sum(hidden_square, scratch);
    if (threadIdx.x == 0) {
        state->mean_dot = mean_dot;
        state->code_shift = (1.0f + 7.5f / 16.0f) * sum;
        // The build flushes numbers below FLT_MIN to zero: the squares of a tiny hidden state are
        // lost, and without this its rows would seem to have no error at all.
        const float lost = static_cast<float>(dim) * FLT_MIN;
        state->query_norm = sqrtf(query_square + lost);
        state->hidden_norm = sqrtf(hidden_square + lost);
        state->best_exact = INT32_MIN;
        state->survivors = 0;
        state->winner = 0;
    }
}

// Code j of a word as the float 1 + code / 16: its four bits become the top of the mantissa.
template <int J>
__device__ __forceinline__ float code_at(uint32_t word) {
    constexpr int32_t kShift = 19 - 4 * J;
    const uint32_t moved = kShift >= 0 ? word << (kShift & 31) : word >> ((-kShift) & 31);
    return __uint_as_float((moved & 0x00780000u) | 0x3F800000u);
}

__device__ __forceinline__ float dot_word(uint32_t word, const float4& a, const float4& b, float sum) {
    sum = fmaf(code_at<0>(word), a.x, sum);
    sum = fmaf(code_at<1>(word), a.y, sum);
    sum = fmaf(code_at<2>(word), a.z, sum);
    sum = fmaf(code_at<3>(word), a.w, sum);
    sum = fmaf(code_at<4>(word), b.x, sum);
    sum = fmaf(code_at<5>(word), b.y, sum);
    sum = fmaf(code_at<6>(word), b.z, sum);
    return fmaf(code_at<7>(word), b.w, sum);
}

// The upper bound of every row, and the best estimate of each block.
__global__ void scan_kernel(
    const uint8_t* __restrict__ codes,
    const __half* __restrict__ coords,
    const float4* __restrict__ rows,
    const float* __restrict__ query,
    const float* __restrict__ projected,
    const Shared* __restrict__ state,
    float* __restrict__ upper,
    float* __restrict__ block_estimate,
    int32_t* __restrict__ block_row,
    int32_t vocab,
    int32_t dim,
    int32_t rank
) {
    __shared__ float s_estimate[kRowsPerScanBlock];
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t first = blockIdx.x * kRowsPerScanBlock;
    const int32_t row0 = first + warp * kScanRows;
    const int32_t row_bytes = dim / 2;

    float code_sum[kScanRows];
    float coord_sum[kScanRows];
#pragma unroll
    for (int32_t r = 0; r < kScanRows; ++r) {
        code_sum[r] = 0.0f;
        coord_sum[r] = 0.0f;
    }
    if (row0 < vocab) {
        for (int32_t k = lane * 32; k < dim; k += 1024) {
            uint4 word[kScanRows];
#pragma unroll
            for (int32_t r = 0; r < kScanRows; ++r) {
                const int32_t row = min(row0 + r, vocab - 1);
                word[r] = *reinterpret_cast<const uint4*>(
                    codes + static_cast<int64_t>(row) * row_bytes + k / 2
                );
            }
            const float4* q = reinterpret_cast<const float4*>(query + k);
            const float4 q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
#pragma unroll
            for (int32_t r = 0; r < kScanRows; ++r) {
                code_sum[r] = dot_word(word[r].x, q0, q1, code_sum[r]);
                code_sum[r] = dot_word(word[r].y, q2, q3, code_sum[r]);
            }
            const float4 q4 = q[4], q5 = q[5], q6 = q[6], q7 = q[7];
#pragma unroll
            for (int32_t r = 0; r < kScanRows; ++r) {
                code_sum[r] = dot_word(word[r].z, q4, q5, code_sum[r]);
                code_sum[r] = dot_word(word[r].w, q6, q7, code_sum[r]);
            }
        }
        for (int32_t k = lane * 2; k < rank; k += 64) {
            const float2 p = *reinterpret_cast<const float2*>(projected + k);
#pragma unroll
            for (int32_t r = 0; r < kScanRows; ++r) {
                const int32_t row = min(row0 + r, vocab - 1);
                const float2 c = __half22float2(*reinterpret_cast<const __half2*>(
                    coords + static_cast<int64_t>(row) * rank + k
                ));
                coord_sum[r] = fmaf(c.x, p.x, coord_sum[r]);
                coord_sum[r] = fmaf(c.y, p.y, coord_sum[r]);
            }
        }
    }
#pragma unroll
    for (int32_t r = 0; r < kScanRows; ++r) {
        const float code_total = warp_sum(code_sum[r]);
        const float coord_total = warp_sum(coord_sum[r]);
        if (lane == 0) {
            const int32_t row = row0 + r;
            float estimate = -INFINITY;
            if (row < vocab) {
                const float4 of_row = rows[row];  // 16 * step, radius, slack, unused
                estimate = state->mean_dot + coord_total + of_row.x * (code_total - state->code_shift);
                upper[row] = estimate + of_row.y * state->query_norm + of_row.z * state->hidden_norm;
            }
            s_estimate[warp * kScanRows + r] = estimate;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t best = 0;
#pragma unroll
        for (int32_t i = 1; i < kRowsPerScanBlock; ++i) {
            if (s_estimate[i] > s_estimate[best]) {
                best = i;
            }
        }
        block_estimate[blockIdx.x] = s_estimate[best];
        block_row[blockIdx.x] = first + best;
    }
}

// Each block evaluates the row with the best estimate of its share of the vocabulary.
__global__ void seed_kernel(
    const __nv_bfloat16* __restrict__ head,
    const __nv_bfloat16* __restrict__ hidden,
    const float* __restrict__ block_estimate,
    const int32_t* __restrict__ block_row,
    Shared* __restrict__ state,
    int32_t scan_blocks,
    int32_t dim
) {
    __shared__ float scratch[kExactThreads / 32];
    __shared__ float s_value[kExactThreads / 32];
    __shared__ int32_t s_index[kExactThreads / 32];
    __shared__ int32_t s_row;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    float best = -INFINITY;
    int32_t index = -1;
    for (int32_t i = blockIdx.x + threadIdx.x * kSeedBlocks; i < scan_blocks;
         i += kExactThreads * kSeedBlocks) {
        if (block_estimate[i] > best) {
            best = block_estimate[i];
            index = i;
        }
    }
#pragma unroll
    for (int32_t mask = 16; mask > 0; mask >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
        const int32_t other_index = __shfl_xor_sync(0xFFFFFFFFu, index, mask);
        if (other > best) {
            best = other;
            index = other_index;
        }
    }
    if (lane == 0) {
        s_value[warp] = best;
        s_index[warp] = index;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int32_t i = 0; i < kExactThreads / 32; ++i) {
            if (s_value[i] > best) {
                best = s_value[i];
                index = s_index[i];
            }
        }
        s_row = index < 0 ? -1 : block_row[index];
    }
    __syncthreads();
    const int32_t row = s_row;
    if (row < 0) {
        return;
    }
    const float logit = exact_logit(head, hidden, row, dim, scratch);
    if (threadIdx.x == 0 && logit == logit) {
        atomicMax(&state->best_exact, ordered(logit));
        atomicMax(reinterpret_cast<unsigned long long*>(&state->winner),
                  static_cast<unsigned long long>(winner_key(logit, row)));
    }
}

// Reads in full every row whose bound reaches the best seed.
__global__ void verify_kernel(
    const __nv_bfloat16* __restrict__ head,
    const __nv_bfloat16* __restrict__ hidden,
    const float* __restrict__ upper,
    Shared* __restrict__ state,
    int32_t vocab,
    int32_t dim
) {
    __shared__ float scratch[kExactThreads / 32];
    __shared__ int32_t s_rows[kExactThreads];
    __shared__ int32_t s_count;
    const int32_t first = blockIdx.x * kExactThreads;
    if (threadIdx.x == 0) {
        s_count = 0;
    }
    __syncthreads();
    const int32_t mine = first + threadIdx.x;
    // Written so that a bound that is not a number keeps its row.
    if (mine < vocab && !(upper[mine] < rounding_edge(from_ordered(state->best_exact)))) {
        s_rows[atomicAdd(&s_count, 1)] = mine;
    }
    __syncthreads();
    const int32_t count = s_count;
    if (count == 0) {
        return;
    }
    uint64_t winner = 0;
    for (int32_t i = 0; i < count; ++i) {
        const int32_t row = s_rows[i];
        const float logit = exact_logit(head, hidden, row, dim, scratch);
        if (threadIdx.x == 0 && logit == logit) {
            const uint64_t key = winner_key(logit, row);
            winner = key > winner ? key : winner;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(&state->survivors, count);
        atomicMax(reinterpret_cast<unsigned long long*>(&state->winner),
                  static_cast<unsigned long long>(winner));
    }
}

__global__ void token_kernel(const Shared* __restrict__ state, int64_t* __restrict__ out) {
    // Nothing compares as larger than a NaN: a hidden state of NaNs gets token 0.
    *out = state->winner == 0 ? 0 : static_cast<int64_t>(~static_cast<uint32_t>(state->winner));
}

}  // namespace

extern "C" AYAKA_API int32_t ayaka_pruned_head_argmax(
    const void* hidden,
    const void* head,
    const uint8_t* codes,
    const void* coords,
    const float* rows,
    const float* basis,
    const float* mean,
    float* work,
    void* state,
    int64_t* out,
    int32_t vocab,
    int32_t dim,
    int32_t rank,
    void* stream
) {
    if (!hidden || !head || !codes || !coords || !rows || !basis || !mean || !work || !state ||
        !out || vocab <= 0 || dim <= 0 || dim % 32 != 0 || rank <= 0 || rank % 64 != 0 ||
        rank > dim) {
        return -1;
    }
    const uintptr_t aligned = reinterpret_cast<uintptr_t>(codes) |
                              reinterpret_cast<uintptr_t>(rows) | reinterpret_cast<uintptr_t>(work);
    if ((aligned & 15u) != 0 || (reinterpret_cast<uintptr_t>(state) & 7u) != 0) {
        return -1;
    }
    const auto on = reinterpret_cast<cudaStream_t>(stream);
    const auto* h = reinterpret_cast<const __nv_bfloat16*>(hidden);
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(head);
    auto* shared = reinterpret_cast<Shared*>(state);
    const int32_t scan_blocks = (vocab + kRowsPerScanBlock - 1) / kRowsPerScanBlock;
    // work: query [dim], projected [rank], upper [vocab], then the two arrays of the scan blocks.
    float* query = work;
    float* projected = query + dim;
    float* upper = projected + rank;
    float* block_estimate = upper + vocab;
    int32_t* block_row = reinterpret_cast<int32_t*>(block_estimate + scan_blocks);

    project_kernel<<<rank, kProjectThreads, 0, on>>>(h, basis, projected, dim);
    residual_kernel<<<1, kProjectThreads, 0, on>>>(
        h, basis, mean, projected, query, shared, dim, rank
    );
    scan_kernel<<<scan_blocks, kScanWarps * 32, 0, on>>>(
        codes, reinterpret_cast<const __half*>(coords), reinterpret_cast<const float4*>(rows), query,
        projected, shared, upper, block_estimate, block_row, vocab, dim, rank
    );
    seed_kernel<<<kSeedBlocks, kExactThreads, 0, on>>>(
        w, h, block_estimate, block_row, shared, scan_blocks, dim
    );
    verify_kernel<<<(vocab + kExactThreads - 1) / kExactThreads, kExactThreads, 0, on>>>(
        w, h, upper, shared, vocab, dim
    );
    token_kernel<<<1, 1, 0, on>>>(shared, out);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

extern "C" AYAKA_API int64_t ayaka_pruned_head_work_floats(int32_t vocab, int32_t dim, int32_t rank) {
    if (vocab <= 0 || dim <= 0 || rank <= 0) {
        return -1;
    }
    const int64_t scan_blocks = (static_cast<int64_t>(vocab) + kRowsPerScanBlock - 1) / kRowsPerScanBlock;
    return static_cast<int64_t>(dim) + rank + vocab + 2 * scan_blocks;
}
