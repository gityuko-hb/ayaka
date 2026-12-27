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

// -----------------------------------------------------------------------------
// FlashCore v2: 2-Stage Tiled Streaming SphereIndex Top-K (scales to 1M-4M+ tok)
// -----------------------------------------------------------------------------
constexpr int32_t kSphereTileBlocks = 2048;
constexpr int32_t kSphereMaxTileK = 256;
constexpr int32_t kSphereStage2MaxCands = 8192;
constexpr int32_t kSphereTileThreads = 256;
constexpr int32_t kSphereTileWarps = kSphereTileThreads / 32;

__device__ __forceinline__ float score_int4_centroid(
    const float* __restrict__ s_q_rot,
    const float* __restrict__ s_q_rope_norm,
    const float* __restrict__ s_q_nope_norm,
    const uint8_t* __restrict__ index_centroids_q4,
    const half* __restrict__ index_meta_fp16,
    int64_t phys_blk,
    int32_t idx_heads,
    int32_t head_dim,
    float beta,
    float inv_sqrt_d
) {
    const int32_t half_dim = head_dim >> 1;
    const uint8_t* c_blk = index_centroids_q4 + phys_blk * idx_heads * half_dim;
    const half* m_blk = index_meta_fp16 + phys_blk * idx_heads * 4;
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float* q_h = s_q_rot + h * head_dim;
        const uint8_t* c_h = c_blk + h * half_dim;
        const float m_hat = __half2float(m_blk[h * 4 + 0]);
        float dot = 0.0f;
        if (m_hat != 0.0f) {
            for (int byte_i = 0; byte_i < half_dim; ++byte_i) {
                uint8_t p = c_h[byte_i];
                int q0 = static_cast<int>(p & 0x0Fu) - 8;
                int q1 = static_cast<int>((p >> 4) & 0x0Fu) - 8;
                dot = fmaf(q_h[2 * byte_i], static_cast<float>(q0), dot);
                dot = fmaf(q_h[2 * byte_i + 1], static_cast<float>(q1), dot);
            }
            dot *= m_hat;
        }
        if (beta > 0.0f) {
            float r_rope = __half2float(m_blk[h * 4 + 1]);
            float r_nope = __half2float(m_blk[h * 4 + 2]);
            float margin = s_q_rope_norm[h] * r_rope + s_q_nope_norm[h] * r_nope;
            dot = fmaf(beta, margin, dot);
        }
        total += dot;
    }
    return (total / static_cast<float>(idx_heads)) * inv_sqrt_d;
}

__global__ void sphere_tiled_stage1_kernel(
    const void* __restrict__ q_rot,
    const uint8_t* __restrict__ index_centroids_q4,
    const half* __restrict__ index_meta_fp16,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ kv_num_blocks,
    const uint8_t* __restrict__ is_resident,
    const float* __restrict__ d_alpha,
    float* __restrict__ scratch_scores,
    int32_t* __restrict__ scratch_indices,
    int32_t width,
    int32_t pool_blocks,
    int32_t idx_heads,
    int32_t head_dim,
    int32_t rope_dim,
    int32_t tile_k,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t dtype,
    float beta,
    float tau_max
) {
    // Fixed small SMEM (~10.5 KiB): never exceeds 48 KiB regardless of context length!
    __shared__ float s_scores[kSphereTileBlocks];
    __shared__ uint8_t s_valid[kSphereTileBlocks];
    __shared__ float s_q[2048];       // supports up to idx_heads * head_dim <= 2048 (e.g. 8*256)
    __shared__ float s_q_rope[16];
    __shared__ float s_q_nope[16];
    __shared__ float s_w_sum[kSphereTileWarps];
    __shared__ float s_w_sq[kSphereTileWarps];
    __shared__ int32_t s_w_cnt[kSphereTileWarps];
    __shared__ float s_bonus;
    __shared__ float s_best_s[kSphereTileWarps];
    __shared__ int32_t s_best_i[kSphereTileWarps];

    const int32_t tile_id = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;

    const int32_t n = min(kv_num_blocks[b], width);
    const int32_t end_cand = max(sink_blocks, n - local_blocks);
    const int32_t tile_start = tile_id * kSphereTileBlocks;
    const int32_t tile_end = min(tile_start + kSphereTileBlocks, width);
    const int32_t tile_len = max(0, tile_end - tile_start);

    const int32_t num_tiles = gridDim.x;
    float* out_s = scratch_scores + (static_cast<int64_t>(b) * num_tiles + tile_id) * tile_k;
    int32_t* out_i = scratch_indices + (static_cast<int64_t>(b) * num_tiles + tile_id) * tile_k;

    for (int32_t k = tid; k < tile_k; k += kSphereTileThreads) {
        out_s[k] = -CUDART_INF_F;
        out_i[k] = -1;
    }
    if (tile_start >= end_cand || tile_end <= sink_blocks || tile_len == 0) {
        return;
    }

    const int32_t q_elems = idx_heads * head_dim;
    const int64_t q_base = static_cast<int64_t>(b) * q_elems;
    for (int32_t i = tid; i < q_elems; i += kSphereTileThreads) {
        s_q[i] = ayaka::load_as_f32(q_rot, q_base + i, dtype);
    }
    __syncthreads();

    if (tid < idx_heads) {
        float rq = 0.0f;
        float nq = 0.0f;
        const float* qh = s_q + tid * head_dim;
        if (rope_dim > 0 && rope_dim < head_dim) {
            for (int d = 0; d < rope_dim; ++d) rq += qh[d] * qh[d];
            for (int d = rope_dim; d < head_dim; ++d) nq += qh[d] * qh[d];
        } else {
            for (int d = 0; d < head_dim; ++d) rq += qh[d] * qh[d];
        }
        s_q_rope[tid] = sqrtf(rq);
        s_q_nope[tid] = sqrtf(nq);
    }
    __syncthreads();

    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    const int32_t* bt_row = block_table + static_cast<int64_t>(b) * width;
    const uint8_t* res_row = is_resident ? (is_resident + static_cast<int64_t>(b) * width) : nullptr;

    float l_sum = 0.0f;
    float l_sq = 0.0f;
    int32_t l_cnt = 0;

    for (int32_t local_i = tid; local_i < tile_len; local_i += kSphereTileThreads) {
        const int32_t logical = tile_start + local_i;
        uint8_t v = 0u;
        float sc = -CUDART_INF_F;
        if (logical >= sink_blocks && logical < end_cand) {
            int32_t entry = bt_row[logical];
            int32_t phys = (entry < 0) ? -entry : 0;  // sealed middle blocks have negative IDs
            if (phys > 0 && phys < pool_blocks) {
                sc = score_int4_centroid(
                    s_q, s_q_rope, s_q_nope, index_centroids_q4, index_meta_fp16,
                    static_cast<int64_t>(phys), idx_heads, head_dim, beta, inv_sqrt_d
                );
                if (!isnan(sc)) {
                    v = 1u;
                    l_sum += sc;
                    l_sq += sc * sc;
                    l_cnt += 1;
                }
            }
        }
        s_scores[local_i] = sc;
        s_valid[local_i] = v;
    }

    // Compute tile std sigma_tile for scale-normalized Adaptive Cache Bonus
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        l_sum += __shfl_down_sync(0xFFFFFFFFu, l_sum, off);
        l_sq += __shfl_down_sync(0xFFFFFFFFu, l_sq, off);
        l_cnt += __shfl_down_sync(0xFFFFFFFFu, l_cnt, off);
    }
    if (lane == 0) {
        s_w_sum[warp] = l_sum;
        s_w_sq[warp] = l_sq;
        s_w_cnt[warp] = l_cnt;
    }
    __syncthreads();

    if (tid == 0) {
        float tot_sum = 0.0f;
        float tot_sq = 0.0f;
        int32_t tot_cnt = 0;
        #pragma unroll
        for (int w = 0; w < kSphereTileWarps; ++w) {
            tot_sum += s_w_sum[w];
            tot_sq += s_w_sq[w];
            tot_cnt += s_w_cnt[w];
        }
        float bonus = 0.0f;
        if (res_row != nullptr && d_alpha != nullptr && tot_cnt > 1) {
            float alpha = *d_alpha;
            if (alpha > 0.0f) {
                float mean = tot_sum / static_cast<float>(tot_cnt);
                float var = fmaxf(tot_sq / static_cast<float>(tot_cnt) - mean * mean, 1e-8f);
                float sigma = sqrtf(var);
                bonus = fminf(alpha, tau_max) * sigma;
            }
        }
        s_bonus = bonus;
    }
    __syncthreads();

    const float bonus = s_bonus;
    if (bonus > 0.0f && res_row != nullptr) {
        for (int32_t local_i = tid; local_i < tile_len; local_i += kSphereTileThreads) {
            if (s_valid[local_i] == 1u && res_row[tile_start + local_i] != 0u) {
                s_scores[local_i] += bonus;
            }
        }
    }
    __syncthreads();

    // Deterministic top-tile_k reduction inside this tile (lowest logical index wins ties).
    for (int32_t k = 0; k < tile_k; ++k) {
        float bs = -CUDART_INF_F;
        int32_t bi = -1;
        for (int32_t local_i = tid; local_i < tile_len; local_i += kSphereTileThreads) {
            if (s_valid[local_i] == 1u) {
                float sc = s_scores[local_i];
                if (bi < 0 || sc > bs || (sc == bs && local_i < bi)) {
                    bs = sc;
                    bi = local_i;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float os = __shfl_down_sync(0xFFFFFFFFu, bs, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (oi >= 0 && (bi < 0 || os > bs || (os == bs && oi < bi))) {
                bs = os;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_best_s[warp] = bs;
            s_best_i[warp] = bi;
        }
        __syncthreads();

        if (tid == 0) {
            float g_bs = -CUDART_INF_F;
            int32_t g_bi = -1;
            #pragma unroll
            for (int w = 0; w < kSphereTileWarps; ++w) {
                int32_t oi = s_best_i[w];
                float os = s_best_s[w];
                if (oi >= 0 && (g_bi < 0 || os > g_bs || (os == g_bs && oi < g_bi))) {
                    g_bs = os;
                    g_bi = oi;
                }
            }
            if (g_bi >= 0) {
                s_valid[g_bi] = 0u;
                out_s[k] = g_bs;
                out_i[k] = tile_start + g_bi;
            } else {
                // No more valid elements in tile: leave sentinel -1 and keep barrier balanced
                out_s[k] = -CUDART_INF_F;
                out_i[k] = -1;
            }
        }
        __syncthreads();
    }
}

__global__ void sphere_tiled_stage2_kernel(
    const float* __restrict__ scratch_scores,
    const int32_t* __restrict__ scratch_indices,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ kv_num_blocks,
    int32_t* __restrict__ out_indices,
    int32_t* __restrict__ out_counts,
    int32_t width,
    int32_t num_tiles,
    int32_t tile_k,
    int32_t top_k,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t capacity,
    bool cofetch
) {
    const int32_t b = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t total_cands = num_tiles * tile_k;

    int32_t* out_row = out_indices + static_cast<int64_t>(b) * capacity;
    for (int32_t i = tid; i < capacity; i += kSphereTileThreads) {
        out_row[i] = -1;
    }

    const int32_t n = kv_num_blocks[b];
    if (n < 0 || n > width) {
        if (tid == 0) out_counts[b] = -2;
        return;
    }

    const int32_t* bt_row = block_table + static_cast<int64_t>(b) * width;
    const int32_t end_cand = max(sink_blocks, n - local_blocks);

    __shared__ int32_t s_written;
    __shared__ int32_t s_left;
    __shared__ int32_t s_abort;
    __shared__ float s_ws[kSphereTileWarps];
    __shared__ int32_t s_wi[kSphereTileWarps];
    // Track up to 2048 picked candidates (with cofetch) in SMEM for dedup + sort
    __shared__ int32_t s_sel_buf[2048];
    __shared__ uint8_t s_used[kSphereStage2MaxCands];

    for (int32_t i = tid; i < min(total_cands, kSphereStage2MaxCands); i += kSphereTileThreads) {
        s_used[i] = 0u;
    }

    if (tid == 0) {
        int32_t mandatory = 0;
        int32_t cap_lim = min(capacity, 2048);
        for (int32_t i = 0; i < min(sink_blocks, n); ++i) {
            if (bt_row[i] != 0) {
                if (mandatory < cap_lim) s_sel_buf[mandatory] = i;
                mandatory += 1;
            }
        }
        for (int32_t i = end_cand; i < n; ++i) {
            if (bt_row[i] != 0) {
                if (mandatory < cap_lim) s_sel_buf[mandatory] = i;
                mandatory += 1;
            }
        }
        if (mandatory > capacity) {
            s_abort = -1;
            s_written = 0;
            s_left = 0;
        } else {
            s_abort = 0;
            s_written = mandatory;
            s_left = min(top_k, capacity - mandatory);
        }
    }
    __syncthreads();

    if (s_abort != 0) {
        if (tid == 0) out_counts[b] = s_abort;
        return;
    }

    const float* sc_row = scratch_scores + static_cast<int64_t>(b) * total_cands;
    const int32_t* idx_row = scratch_indices + static_cast<int64_t>(b) * total_cands;
    const int32_t scan_limit = min(total_cands, kSphereStage2MaxCands);

    while (s_left > 0) {
        float bs = -CUDART_INF_F;
        int32_t bi = -1;
        int32_t b_logical = INT32_MAX;
        for (int32_t i = tid; i < scan_limit; i += kSphereTileThreads) {
            if (s_used[i] == 0u) {
                int32_t log_id = idx_row[i];
                if (log_id >= 0) {
                    float sc = sc_row[i];
                    if (bi < 0 || sc > bs || (sc == bs && log_id < b_logical)) {
                        bs = sc;
                        bi = i;
                        b_logical = log_id;
                    }
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float os = __shfl_down_sync(0xFFFFFFFFu, bs, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            int32_t ol = __shfl_down_sync(0xFFFFFFFFu, b_logical, off);
            if (oi >= 0 && (bi < 0 || os > bs || (os == bs && ol < b_logical))) {
                bs = os;
                bi = oi;
                b_logical = ol;
            }
        }
        if (lane == 0) {
            s_ws[warp] = bs;
            s_wi[warp] = bi;
        }
        __syncthreads();

        if (tid == 0) {
            float g_bs = -CUDART_INF_F;
            int32_t g_bi = -1;
            int32_t g_log = INT32_MAX;
            #pragma unroll
            for (int w = 0; w < kSphereTileWarps; ++w) {
                int32_t oi = s_wi[w];
                if (oi >= 0) {
                    float os = s_ws[w];
                    int32_t ol = idx_row[oi];
                    if (g_bi < 0 || os > g_bs || (os == g_bs && ol < g_log)) {
                        g_bs = os;
                        g_bi = oi;
                        g_log = ol;
                    }
                }
            }
            if (g_bi < 0) {
                s_left = 0;
            } else {
                s_used[g_bi] = 1u;
                // Deduplicate against already picked indices (e.g. from prior co-fetch)
                bool dup = false;
                for (int32_t j = 0; j < s_written; ++j) {
                    if (s_sel_buf[j] == g_log) {
                        dup = true;
                        break;
                    }
                }
                if (!dup && s_written < 2048) {
                    s_sel_buf[s_written++] = g_log;
                    s_left -= 1;
                    if (cofetch && s_left > 0 && g_log + 1 < end_cand && bt_row[g_log + 1] < 0) {
                        bool dup_nxt = false;
                        for (int32_t j = 0; j < s_written; ++j) {
                            if (s_sel_buf[j] == g_log + 1) {
                                dup_nxt = true;
                                break;
                            }
                        }
                        if (!dup_nxt && s_written < 2048) {
                            s_sel_buf[s_written++] = g_log + 1;
                            s_left -= 1;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // Sort selected logical indices ascending so output matches exact chronological block order.
    if (tid == 0) {
        int32_t cnt = s_written;
        for (int32_t i = 1; i < cnt; ++i) {
            int32_t key = s_sel_buf[i];
            int32_t j = i - 1;
            while (j >= 0 && s_sel_buf[j] > key) {
                s_sel_buf[j + 1] = s_sel_buf[j];
                --j;
            }
            s_sel_buf[j + 1] = key;
        }
        for (int32_t i = 0; i < cnt; ++i) {
            out_row[i] = s_sel_buf[i];
        }
        out_counts[b] = cnt;
    }
}

// -----------------------------------------------------------------------------
// FlashCore v2: In-Cache Reselection at Layer L (exact q_L_rot, alpha = 0.0f)
// -----------------------------------------------------------------------------
__global__ void sphere_reselect_in_cache_kernel(
    const void* __restrict__ q_rot,
    const uint8_t* __restrict__ index_centroids_q4,
    const half* __restrict__ index_meta_fp16,
    const int32_t* __restrict__ cand_logical,
    const int32_t* __restrict__ cand_index_ids,
    const int32_t* __restrict__ cand_phys_or_slot,
    const uint8_t* __restrict__ cand_is_uva,
    const int32_t* __restrict__ cand_counts,
    int32_t* __restrict__ hot_table_out,
    int32_t* __restrict__ cold_slots_out,
    int32_t* __restrict__ cold_offsets_out,
    int32_t* __restrict__ promo_logical_out,
    int32_t* __restrict__ promo_slots_out,
    int32_t* __restrict__ promo_counts_out,
    int32_t* __restrict__ d_survived_out,
    int32_t max_cands,
    int32_t pool_blocks,
    int32_t idx_heads,
    int32_t head_dim,
    int32_t rope_dim,
    int32_t top_k,
    int32_t hot_width,
    int32_t max_cold_per_req,
    int32_t dtype,
    float beta
) {
    constexpr int32_t kMaxLocalCands = 1024;
    __shared__ float s_scores[kMaxLocalCands];
    __shared__ uint8_t s_state[kMaxLocalCands];  // 0=invalid, 1=cand, 2=winner
    __shared__ float s_q[2048];
    __shared__ float s_q_rope[16];
    __shared__ float s_q_nope[16];
    __shared__ float s_ws[4];
    __shared__ int32_t s_wi[4];

    const int32_t b = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t n_cand = min(cand_counts[b], min(max_cands, kMaxLocalCands));

    const int32_t q_elems = idx_heads * head_dim;
    const int64_t q_base = static_cast<int64_t>(b) * q_elems;
    for (int32_t i = tid; i < q_elems; i += blockDim.x) {
        s_q[i] = ayaka::load_as_f32(q_rot, q_base + i, dtype);
    }
    __syncthreads();

    if (tid < idx_heads) {
        float rq = 0.0f;
        float nq = 0.0f;
        const float* qh = s_q + tid * head_dim;
        if (rope_dim > 0 && rope_dim < head_dim) {
            for (int d = 0; d < rope_dim; ++d) rq += qh[d] * qh[d];
            for (int d = rope_dim; d < head_dim; ++d) nq += qh[d] * qh[d];
        } else {
            for (int d = 0; d < head_dim; ++d) rq += qh[d] * qh[d];
        }
        s_q_rope[tid] = sqrtf(rq);
        s_q_nope[tid] = sqrtf(nq);
    }
    __syncthreads();

    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    const int64_t c_base = static_cast<int64_t>(b) * max_cands;
    for (int32_t i = tid; i < n_cand; i += blockDim.x) {
        int32_t idx_id = cand_index_ids[c_base + i];
        if (idx_id > 0 && idx_id < pool_blocks) {
            float sc = score_int4_centroid(
                s_q, s_q_rope, s_q_nope, index_centroids_q4, index_meta_fp16,
                static_cast<int64_t>(idx_id), idx_heads, head_dim, beta, inv_sqrt_d
            );
            s_scores[i] = isnan(sc) ? -CUDART_INF_F : sc;
            s_state[i] = isnan(sc) ? 0u : 1u;
        } else {
            s_scores[i] = -CUDART_INF_F;
            s_state[i] = 0u;
        }
    }
    __syncthreads();

    const int32_t k_lim = min(top_k, n_cand);
    for (int32_t k = 0; k < k_lim; ++k) {
        float bs = -CUDART_INF_F;
        int32_t bi = -1;
        for (int32_t i = tid; i < n_cand; i += blockDim.x) {
            if (s_state[i] == 1u) {
                float sc = s_scores[i];
                if (bi < 0 || sc > bs || (sc == bs && i < bi)) {
                    bs = sc;
                    bi = i;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float os = __shfl_down_sync(0xFFFFFFFFu, bs, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (oi >= 0 && (bi < 0 || os > bs || (os == bs && oi < bi))) {
                bs = os;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_ws[warp] = bs;
            s_wi[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float g_bs = -CUDART_INF_F;
            int32_t g_bi = -1;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                int32_t oi = s_wi[w];
                float os = s_ws[w];
                if (oi >= 0 && (g_bi < 0 || os > g_bs || (os == g_bs && oi < g_bi))) {
                    g_bs = os;
                    g_bi = oi;
                }
            }
            if (g_bi >= 0) {
                s_state[g_bi] = 2u;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int32_t cold_cnt = 0;
        int32_t promo_cnt = 0;
        int32_t* hot_row = hot_table_out ? (hot_table_out + static_cast<int64_t>(b) * hot_width) : nullptr;
        int32_t* cold_row = cold_slots_out + static_cast<int64_t>(b) * max_cold_per_req;
        int32_t* promo_l = promo_logical_out ? (promo_logical_out + static_cast<int64_t>(b) * max_cold_per_req) : nullptr;
        int32_t* promo_s = promo_slots_out ? (promo_slots_out + static_cast<int64_t>(b) * max_cold_per_req) : nullptr;

        for (int32_t i = 0; i < n_cand; ++i) {
            int32_t log_id = cand_logical[c_base + i];
            int32_t pos_or_slot = cand_phys_or_slot[c_base + i];
            uint8_t is_uva = cand_is_uva[c_base + i];
            if (s_state[i] == 2u) {
                if (is_uva != 0u) {
                    if (cold_cnt < max_cold_per_req) {
                        cold_row[cold_cnt++] = pos_or_slot;
                        if (promo_l && promo_s) {
                            promo_l[promo_cnt] = log_id;
                            promo_s[promo_cnt] = pos_or_slot;
                            promo_cnt += 1;
                        }
                    }
                } else if (hot_row != nullptr && log_id >= 0 && log_id < hot_width) {
                    hot_row[log_id] = pos_or_slot;  // keep negative sealed physical ID
                }
            } else if (is_uva == 0u && hot_row != nullptr && log_id >= 0 && log_id < hot_width) {
                hot_row[log_id] = 0;  // prune non-winning sealed block from HBM block_table
            }
        }
        if (cold_offsets_out != nullptr) {
            cold_offsets_out[b] = cold_cnt;
        }
        if (promo_counts_out != nullptr) {
            promo_counts_out[b] = promo_cnt;
        }
        if (d_survived_out != nullptr) {
            atomicAdd(d_survived_out, cold_cnt);
        }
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

AYAKA_API int32_t ayaka_sphere_select_tiled(
    const void* q_rot,
    const uint8_t* index_centroids_q4,
    const void* index_meta_fp16,
    const int32_t* block_table,
    const int32_t* kv_num_blocks,
    const uint8_t* is_resident,
    const float* d_alpha,
    float* scratch_scores,
    int32_t* scratch_indices,
    int32_t* out_indices,
    int32_t* out_counts,
    int32_t batch,
    int32_t width,
    int32_t pool_blocks,
    int32_t idx_heads,
    int32_t head_dim,
    int32_t rope_dim,
    int32_t top_k,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t capacity,
    int32_t dtype,
    int32_t cofetch,
    float beta,
    float tau_max,
    void* stream
) {
    if (batch == 0) return 0;
    if (batch < 0 || width < 0 || pool_blocks <= 0 || idx_heads <= 0 || idx_heads > 16 ||
        head_dim <= 0 || idx_heads * head_dim > 2048 || top_k < 0 || sink_blocks < 0 ||
        local_blocks < 0 || capacity < 0 || rope_dim < 0 || rope_dim > head_dim ||
        !q_rot || !index_centroids_q4 || !index_meta_fp16 || !kv_num_blocks || !out_counts ||
        (width > 0 && (!block_table || !scratch_scores || !scratch_indices)) ||
        (capacity > 0 && !out_indices)) {
        return -1;
    }
    const int32_t num_tiles = (width > 0) ? ((width + kSphereTileBlocks - 1) / kSphereTileBlocks) : 1;
    const int32_t max_per_tile = max(1, kSphereStage2MaxCands / num_tiles);
    const int32_t tile_k = (top_k > 0) ? min(top_k, min(kSphereMaxTileK, max_per_tile)) : 1;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    if (width > 0 && top_k > 0) {
        dim3 grid1(num_tiles, batch, 1);
        sphere_tiled_stage1_kernel<<<grid1, kSphereTileThreads, 0, cu_stream>>>(
            q_rot, index_centroids_q4, static_cast<const half*>(index_meta_fp16),
            block_table, kv_num_blocks, is_resident, d_alpha,
            scratch_scores, scratch_indices,
            width, pool_blocks, idx_heads, head_dim, rope_dim, tile_k,
            sink_blocks, local_blocks, dtype, beta, tau_max
        );
    }
    sphere_tiled_stage2_kernel<<<batch, kSphereTileThreads, 0, cu_stream>>>(
        scratch_scores, scratch_indices, block_table, kv_num_blocks,
        out_indices, out_counts, width, num_tiles, tile_k,
        top_k, sink_blocks, local_blocks, capacity, cofetch != 0
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

AYAKA_API int32_t ayaka_sphere_reselect_in_cache(
    const void* q_rot,
    const uint8_t* index_centroids_q4,
    const void* index_meta_fp16,
    const int32_t* cand_logical,
    const int32_t* cand_index_ids,
    const int32_t* cand_phys_or_slot,
    const uint8_t* cand_is_uva,
    const int32_t* cand_counts,
    int32_t* hot_table_out,
    int32_t* cold_slots_out,
    int32_t* cold_offsets_out,
    int32_t* promo_logical_out,
    int32_t* promo_slots_out,
    int32_t* promo_counts_out,
    int32_t* d_survived_out,
    int32_t batch,
    int32_t max_cands,
    int32_t pool_blocks,
    int32_t idx_heads,
    int32_t head_dim,
    int32_t rope_dim,
    int32_t top_k,
    int32_t hot_width,
    int32_t max_cold_per_req,
    int32_t dtype,
    float beta,
    void* stream
) {
    if (batch == 0) return 0;
    if (batch < 0 || max_cands <= 0 || pool_blocks <= 0 || idx_heads <= 0 || idx_heads > 16 ||
        head_dim <= 0 || idx_heads * head_dim > 2048 || top_k < 0 || max_cold_per_req < 0 ||
        !q_rot || !index_centroids_q4 || !index_meta_fp16 || !cand_logical ||
        !cand_index_ids || !cand_phys_or_slot || !cand_is_uva || !cand_counts || !cold_slots_out) {
        return -1;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    sphere_reselect_in_cache_kernel<<<batch, 128, 0, cu_stream>>>(
        q_rot, index_centroids_q4, static_cast<const half*>(index_meta_fp16),
        cand_logical, cand_index_ids, cand_phys_or_slot, cand_is_uva, cand_counts,
        hot_table_out, cold_slots_out, cold_offsets_out,
        promo_logical_out, promo_slots_out, promo_counts_out, d_survived_out,
        max_cands, pool_blocks, idx_heads, head_dim, rope_dim, top_k,
        hot_width, max_cold_per_req, dtype, beta
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // extern "C"
