#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

namespace {

// Each request has an independent fixed-size output. No host reads on replay.
// All 128 threads participate in scoring and parallel deterministic argmax
// (lowest index wins ties) with 1-hop successor co-fetch.
__global__ void select_signed(
    const void* queries, const void* raw, const void* sealed,
    const half* raw_radii, const half* sealed_radii, const int32_t* table,
    const int32_t* lengths, int32_t* indices, int32_t* counts,
    int width, int dim, int top_k, int sink, int local, int capacity,
    int dtype, int raw_size, int sealed_size, int rope_dim, bool cofetch, float beta,
    bool cache_q
) {
    extern __shared__ float smem[];
    float* scores = smem;
    auto* mask = reinterpret_cast<uint8_t*>(scores + width);
    float* s_q = cache_q
        ? reinterpret_cast<float*>(smem + width + ((width + 3) >> 2))
        : nullptr;

    __shared__ double s_rope_norm;
    __shared__ double s_nope_norm;
    __shared__ float w_score[4];
    __shared__ int w_idx[4];
    __shared__ int s_abort;
    __shared__ int s_left;
    __shared__ int s_done;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int n = lengths[b];
    const int64_t q = static_cast<int64_t>(b) * dim;

    for (int i = tid; i < capacity; i += blockDim.x) {
        indices[static_cast<int64_t>(b) * capacity + i] = -1;
    }
    if (n < 0 || n > width) {
        if (!tid) counts[b] = -2;
        return;
    }

    // Stage query into SMEM once and compute FP64 subspace norms ONCE per query.
    if (s_q) {
        for (int j = tid; j < dim; j += blockDim.x) {
            s_q[j] = ayaka::load_as_f32(queries, q + j, dtype);
        }
    }
    __syncthreads();

    if (tid == 0) {
        double rope_sq = 0.0;
        double nope_sq = 0.0;
        if (beta && (raw_radii || sealed_radii)) {
            for (int j = 0; j < dim; ++j) {
                double x = s_q ? static_cast<double>(s_q[j])
                               : static_cast<double>(ayaka::load_as_f32(queries, q + j, dtype));
                if (j < rope_dim) rope_sq += x * x;
                else nope_sq += x * x;
            }
        }
        s_rope_norm = rope_sq ? sqrt(rope_sq) : 0.0;
        s_nope_norm = nope_sq ? sqrt(nope_sq) : 0.0;
    }
    __syncthreads();

    const double q_rope_norm = s_rope_norm;
    const double q_nope_norm = s_nope_norm;

    for (int i = tid; i < n; i += blockDim.x) {
        const int64_t id = table[static_cast<int64_t>(b) * width + i];
        mask[i] = 0;
        if (id == 0) continue;
        const int64_t row = id < 0 ? -id : id;
        const void* pool = id < 0 ? sealed : raw;
        if (row >= (id < 0 ? sealed_size : raw_size) || !pool) {
            mask[i] = 3;
            continue;
        }
        double dot = 0.0;
        const half* radii = id < 0 ? sealed_radii : raw_radii;
        for (int j = 0; j < dim; ++j) {
            double x = s_q ? static_cast<double>(s_q[j])
                           : static_cast<double>(ayaka::load_as_f32(queries, q + j, dtype));
            dot += x * static_cast<double>(ayaka::load_as_f32(pool, row * dim + j, dtype));
        }
        if (radii && beta) {
            double margin = q_rope_norm ? q_rope_norm * __half2float(radii[row * 2]) : 0.0;
            if (q_nope_norm) margin += q_nope_norm * __half2float(radii[row * 2 + 1]);
            dot = __dadd_rn(dot, __dmul_rn(beta, margin));
        }
        scores[i] = static_cast<float>(dot);
        mask[i] = isnan(dot) ? 3 : 1;
    }
    __syncthreads();

    const int end = max(sink, n - local);
    if (tid == 0) {
        int mandatory = 0;
        int abort_code = 0;
        for (int i = 0; i < n; ++i) {
            if (mask[i] == 3) {
                abort_code = -2;
                break;
            }
            if (mask[i] && (i < sink || i >= end)) {
                mask[i] = 2;
                ++mandatory;
            }
        }
        if (!abort_code && mandatory > capacity) {
            abort_code = -1;
        }
        s_abort = abort_code;
        s_left = abort_code ? 0 : min(top_k, capacity - mandatory);
        s_done = 0;
    }
    __syncthreads();

    if (s_abort != 0) {
        if (!tid) counts[b] = s_abort;
        return;
    }

    // Parallel deterministic top-k selection with 1-hop successor co-fetch.
    const int lane = tid & 31;
    const int warp = tid >> 5;
    while (s_left > 0 && !s_done) {
        float best_s = -CUDART_INF_F;
        int best_i = -1;
        for (int i = sink + tid; i < end; i += blockDim.x) {
            if (mask[i] == 1) {
                float sc = scores[i];
                if (best_i < 0 || sc > best_s || (sc == best_s && i < best_i)) {
                    best_s = sc;
                    best_i = i;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float os = __shfl_down_sync(0xffffffffu, best_s, off);
            int oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (oi >= 0 && (best_i < 0 || os > best_s || (os == best_s && oi < best_i))) {
                best_s = os;
                best_i = oi;
            }
        }
        if (lane == 0) {
            w_score[warp] = best_s;
            w_idx[warp] = best_i;
        }
        __syncthreads();

        if (tid == 0) {
            float bs = -CUDART_INF_F;
            int bi = -1;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                int oi = w_idx[w];
                float os = w_score[w];
                if (oi >= 0 && (bi < 0 || os > bs || (os == bs && oi < bi))) {
                    bs = os;
                    bi = oi;
                }
            }
            if (bi < 0) {
                s_done = 1;
            } else {
                mask[bi] = 2;
                --s_left;
                if (cofetch && s_left && bi + 1 < end && mask[bi + 1] == 1) {
                    mask[bi + 1] = 2;
                    --s_left;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int written = 0;
        for (int i = 0; i < n; ++i) {
            if (mask[i] == 2) indices[static_cast<int64_t>(b) * capacity + written++] = i;
        }
        counts[b] = written;
    }
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_sphere_select_signed(
    const void* queries, const void* raw, const void* sealed,
    const void* raw_radii, const void* sealed_radii, const int32_t* table,
    const int32_t* lengths, int32_t* indices, int32_t* counts,
    int32_t batch, int32_t width, int32_t dim, int32_t top_k,
    int32_t sink, int32_t local, int32_t capacity, int32_t dtype,
    int32_t raw_size, int32_t sealed_size, int32_t rope_dim,
    int32_t cofetch, float beta, void* stream
) {
    if (batch == 0) return 0;
    if (batch < 0 || width < 0 || dim <= 0 || capacity < 0 || sink < 0 || local < 0 ||
        top_k < 0 || rope_dim < 0 || rope_dim > dim || beta < 0 || !queries ||
        !lengths || !counts || (width && !table) || (capacity && !indices)) return -1;
    constexpr size_t kMaxDynamicSmem = 47u * 1024u;  // leave headroom for static shared vars
    const size_t base_smem = static_cast<size_t>(width) * 4 + ((static_cast<size_t>(width) + 3) & ~size_t(3));
    if (static_cast<size_t>(width) * 5 > 48u * 1024u || base_smem > kMaxDynamicSmem) return -2;
    const size_t q_bytes = static_cast<size_t>(dim) * sizeof(float);
    const bool cache_q = (dim <= 512) && (base_smem + q_bytes <= kMaxDynamicSmem);
    const size_t smem = base_smem + (cache_q ? q_bytes : 0);
    select_signed<<<batch, 128, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
        queries, raw, sealed, static_cast<const half*>(raw_radii),
        static_cast<const half*>(sealed_radii), table, lengths, indices, counts,
        width, dim, top_k, sink, local, capacity, dtype, raw_size, sealed_size,
        rope_dim, cofetch != 0, beta, cache_q);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

AYAKA_API int32_t ayaka_sphere_topk_cofetch(
    const void* queries,
    const void* centroids,
    const int32_t* block_table,
    const int32_t* kv_num_blocks,
    int32_t* out_indices,
    int32_t* out_counts,
    int32_t batch,
    int32_t max_blocks,
    int32_t dim,
    int32_t top_k,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t max_selected,
    int32_t dtype,
    void* stream
) {
    return ayaka_sphere_select_signed(
        queries, centroids, nullptr, nullptr, nullptr, block_table, kv_num_blocks,
        out_indices, out_counts, batch, max_blocks, dim, top_k, sink_blocks,
        local_blocks, max_selected, dtype, INT32_MAX, 0, 0, 1, 0, stream);
}

}  // extern "C"
