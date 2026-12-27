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
// FlashCore v2: Fast 2-Stage Coalesced Radix-Select SphereIndex Top-K (1M-4M+ tok)
// -----------------------------------------------------------------------------
constexpr int32_t kSphereTileBlocks = 256;
constexpr int32_t kSphereMaxTileK = 256;
constexpr int32_t kSphereStage2MaxCands = 8192;
constexpr int32_t kSphereTileThreads = 256;
constexpr int32_t kSphereTileWarps = kSphereTileThreads / 32;
constexpr int32_t kSphereMaxWinners = 512;

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    if (isnan(f)) return 0u;
    if (f == 0.0f) f = 0.0f;  // normalize -0.0f -> +0.0f
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    uint32_t key = u ^ mask;
    return (key == 0u) ? 1u : key;  // 0u is strictly reserved for invalid entries
}

// Coalesced 8-thread sub-warp INT4 rotated centroid scorer (zero byte-strided loads!).
// All 32 lanes of each warp MUST call this together (pass phys_blk = 0 for inactive sub-warps)
// so __shfl_xor_sync(0xFFFFFFFFu, ..., width=8) executes with uniform full-warp mask on SM 70-100!
__device__ __forceinline__ float score_int4_centroid_subwarp(
    const float* __restrict__ s_q_rot,
    const float* __restrict__ s_q_rope_norm,
    const float* __restrict__ s_q_nope_norm,
    const uint8_t* __restrict__ index_centroids_q4,
    const half* __restrict__ index_meta_fp16,
    int64_t phys_blk,
    int32_t idx_heads,
    int32_t head_dim,
    float beta,
    float inv_sqrt_d,
    int32_t sub_lane
) {
    const int32_t half_dim = head_dim >> 1;
    const int32_t n_words = half_dim >> 2;  // 4 bytes = 8 nibbles per uint32_t
    const bool valid_blk = (phys_blk > 0);
    const uint8_t* c_blk = valid_blk ? (index_centroids_q4 + phys_blk * idx_heads * half_dim) : nullptr;
    const half* m_blk = valid_blk ? (index_meta_fp16 + phys_blk * idx_heads * 4) : nullptr;
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float* q_h = s_q_rot + h * head_dim;
        const float m_hat = valid_blk ? __half2float(m_blk[h * 4 + 0]) : 0.0f;
        float partial = 0.0f;
        if (valid_blk && m_hat != 0.0f) {
            const uint32_t* c_w = reinterpret_cast<const uint32_t*>(c_blk + h * half_dim);
            for (int w = sub_lane; w < n_words; w += 8) {
                uint32_t word = c_w[w];
                const float* qw = q_h + (w << 3);
                partial = fmaf(qw[0], static_cast<float>(static_cast<int>(word & 0x0Fu) - 8), partial);
                partial = fmaf(qw[1], static_cast<float>(static_cast<int>((word >> 4) & 0x0Fu) - 8), partial);
                partial = fmaf(qw[2], static_cast<float>(static_cast<int>((word >> 8) & 0x0Fu) - 8), partial);
                partial = fmaf(qw[3], static_cast<float>(static_cast<int>((word >> 12) & 0x0Fu) - 8), partial);
                partial = fmaf(qw[4], static_cast<float>(static_cast<int>((word >> 16) & 0x0Fu) - 8), partial);
                partial = fmaf(qw[5], static_cast<float>(static_cast<int>((word >> 20) & 0x0Fu) - 8), partial);
                partial = fmaf(qw[6], static_cast<float>(static_cast<int>((word >> 24) & 0x0Fu) - 8), partial);
                partial = fmaf(qw[7], static_cast<float>(static_cast<int>((word >> 28) & 0x0Fu) - 8), partial);
            }
        }
        // Uniform full-warp 8-wide butterfly reduction (100% deadlock-free on SM 70-100!)
        partial += __shfl_xor_sync(0xFFFFFFFFu, partial, 4, 8);
        partial += __shfl_xor_sync(0xFFFFFFFFu, partial, 2, 8);
        partial += __shfl_xor_sync(0xFFFFFFFFu, partial, 1, 8);
        if (valid_blk && sub_lane == 0) {
            partial *= m_hat;
            if (beta > 0.0f) {
                float r_rope = __half2float(m_blk[h * 4 + 1]);
                float r_nope = __half2float(m_blk[h * 4 + 2]);
                float margin = s_q_rope_norm[h] * r_rope + s_q_nope_norm[h] * r_nope;
                partial = fmaf(beta, margin, partial);
            }
            total += partial;
        }
    }
    return valid_blk ? ((total / static_cast<float>(idx_heads)) * inv_sqrt_d) : -CUDART_INF_F;
}

// 4-pass 256-bin exact IEEE-754 Radix Select: finds the exact K-th largest non-zero key in
// keys[0..M) and outputs (threshold_out, tie_budget_out). Block must have 256 threads.
__device__ void block_radix_select_topk(
    const uint32_t* keys,
    int32_t M,
    int32_t K,
    uint32_t* s_hist,
    volatile uint32_t* s_shared_out,  // [4]: prefix, rem, done_flag, scratch
    uint32_t& threshold_out,
    int32_t& tie_budget_out
) {
    const int32_t tid = threadIdx.x;
    if (tid == 0) {
        s_shared_out[0] = 0u;
        s_shared_out[1] = static_cast<uint32_t>(K);
        s_shared_out[2] = 0u;
    }
    __syncthreads();

    // Pass 0..3: MSB byte -> LSB byte (volatile shared control prevents nvcc hoisting across passes!)
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        const uint32_t match_mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        const uint32_t prefix = s_shared_out[0];
        const bool active = (s_shared_out[2] == 0u);

        s_hist[tid] = 0u;
        __syncthreads();

        if (active) {
            for (int32_t i = tid; i < M; i += 256) {
                uint32_t k = keys[i];
                if (k != 0u && (k & match_mask) == prefix) {
                    atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();

        // Parallel 256-thread descending prefix scan of s_hist[255..0] (replaces 256-step tid==0 loop!)
        if (active) {
            const int32_t rev_bin = 255 - tid;
            const int32_t lane = tid & 31;
            const int32_t warp = tid >> 5;
            uint32_t c = s_hist[rev_bin];
            uint32_t inc = c;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t v = __shfl_up_sync(0xFFFFFFFFu, inc, off);
                if (lane >= off) inc += v;
            }
            // Reuse s_hist[0..7] after sync? Use tiny static warp array via caller or register!
            __shared__ uint32_t s_w_tot[8];
            if (lane == 31) s_w_tot[warp] = inc;
            __syncthreads();
            uint32_t w_off = 0u;
            if (warp == 0) {
                uint32_t wt = (lane < 8) ? s_w_tot[lane] : 0u;
                #pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    uint32_t v = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                    if (lane >= off) wt += v;
                }
                if (lane < 8) s_w_tot[lane] = wt;
            }
            __syncthreads();
            if (warp > 0) w_off = s_w_tot[warp - 1];
            uint32_t inclusive = w_off + inc;
            uint32_t exclusive = inclusive - c;
            uint32_t rem = s_shared_out[1];
            if (exclusive < rem && inclusive >= rem) {
                s_shared_out[0] = prefix | (static_cast<uint32_t>(rev_bin) << shift);
                s_shared_out[1] = rem - exclusive;
                s_shared_out[3] = 1u;  // found
            }
            if (tid == 255 && inclusive < rem) {
                s_shared_out[0] = 1u;
                s_shared_out[1] = static_cast<uint32_t>(M);
                s_shared_out[2] = 1u;  // done
            }
        }
        __syncthreads();
    }
    threshold_out = s_shared_out[0];
    tie_budget_out = static_cast<int32_t>(s_shared_out[1]);
}

// Parallel Bitonic Sort of power-of-two arrays (k DESC, idx ASC) for up to 512 elements.
__device__ void block_bitonic_sort_desc(
    uint32_t* __restrict__ s_k,
    int32_t* __restrict__ s_i,
    int32_t n_pow2
) {
    const int32_t tid = threadIdx.x;
    for (int32_t size = 2; size <= n_pow2; size <<= 1) {
        for (int32_t stride = size >> 1; stride > 0; stride >>= 1) {
            for (int32_t pos = tid; pos < (n_pow2 >> 1); pos += blockDim.x) {
                int32_t block = pos / stride;
                int32_t off = pos - block * stride;
                int32_t i = block * (stride << 1) + off;
                int32_t j = i + stride;
                bool asc_dir = ((i & size) == 0);
                uint32_t ki = s_k[i];
                uint32_t kj = s_k[j];
                int32_t ii = s_i[i];
                int32_t ij = s_i[j];
                // Desired order for asc_dir=true: (ki > kj) || (ki == kj && ii < ij)
                bool i_before_j = (ki > kj) || (ki == kj && ii < ij);
                if (asc_dir ? !i_before_j : i_before_j) {
                    s_k[i] = kj; s_k[j] = ki;
                    s_i[i] = ij; s_i[j] = ii;
                }
            }
            __syncthreads();
        }
    }
}

// Parallel Bitonic Sort ascending of int32 array (power-of-two up to 1024).
__device__ void block_bitonic_sort_i32_asc(
    int32_t* __restrict__ s_v,
    int32_t n_pow2
) {
    const int32_t tid = threadIdx.x;
    for (int32_t size = 2; size <= n_pow2; size <<= 1) {
        for (int32_t stride = size >> 1; stride > 0; stride >>= 1) {
            for (int32_t pos = tid; pos < (n_pow2 >> 1); pos += blockDim.x) {
                int32_t block = pos / stride;
                int32_t off = pos - block * stride;
                int32_t i = block * (stride << 1) + off;
                int32_t j = i + stride;
                bool asc_dir = ((i & size) == 0);
                int32_t vi = s_v[i];
                int32_t vj = s_v[j];
                if (asc_dir ? (vi > vj) : (vi < vj)) {
                    s_v[i] = vj;
                    s_v[j] = vi;
                }
            }
            __syncthreads();
        }
    }
}

// Helper: load pre-RHT q_rope_norm / q_nope_norm when supplied, else exact full ||q_rot||_2.
__device__ __forceinline__ void load_q_norms(
    const float* __restrict__ s_q,
    const float* __restrict__ q_rope_norm,
    const float* __restrict__ q_nope_norm,
    float* __restrict__ s_q_rope,
    float* __restrict__ s_q_nope,
    int32_t b,
    int32_t idx_heads,
    int32_t head_dim,
    int32_t tid
) {
    if (tid < idx_heads) {
        if (q_rope_norm != nullptr && q_nope_norm != nullptr) {
            s_q_rope[tid] = q_rope_norm[static_cast<int64_t>(b) * idx_heads + tid];
            s_q_nope[tid] = q_nope_norm[static_cast<int64_t>(b) * idx_heads + tid];
        } else {
            // Orthonormal RHT preserves full L2 norm; r_nope == 0 when rope_dim == 0.
            float rq = 0.0f;
            const float* qh = s_q + tid * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                rq = fmaf(qh[d], qh[d], rq);
            }
            s_q_rope[tid] = sqrtf(rq);
            s_q_nope[tid] = 0.0f;
        }
    }
}

__global__ void sphere_tiled_stage1_kernel(
    const void* __restrict__ q_rot,
    const float* __restrict__ q_rope_norm,
    const float* __restrict__ q_nope_norm,
    const uint8_t* __restrict__ index_centroids_q4,
    const half* __restrict__ index_meta_fp16,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ kv_num_blocks,
    const uint8_t* __restrict__ is_resident,
    float* __restrict__ scratch_scores,
    int32_t* __restrict__ scratch_indices,
    int32_t width,
    int32_t pool_blocks,
    int32_t idx_heads,
    int32_t head_dim,
    int32_t tile_k,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t dtype,
    float beta,
    bool passthrough_all
) {
    // Compact SMEM (~12.5 KiB): allows 4-6 concurrent CTAs per SM!
    __shared__ float s_scores[kSphereTileBlocks];
    __shared__ uint32_t s_keys[kSphereTileBlocks];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_rctl[4];
    __shared__ float s_q[2048];
    __shared__ float s_q_rope[16];
    __shared__ float s_q_nope[16];

    const int32_t tile_id = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t tid = threadIdx.x;
    const int32_t group_id = tid >> 3;   // 0..31 (32 sub-warps of 8 threads)
    const int32_t sub_lane = tid & 7;    // 0..7

    const int32_t n = min(kv_num_blocks[b], width);
    const int32_t end_cand = max(sink_blocks, n - local_blocks);
    const int32_t tile_start = tile_id * kSphereTileBlocks;
    const int32_t tile_end = min(tile_start + kSphereTileBlocks, width);
    const int32_t tile_len = max(0, tile_end - tile_start);

    const int32_t num_tiles = gridDim.x;
    float* out_s = scratch_scores + (static_cast<int64_t>(b) * num_tiles + tile_id) * tile_k;
    int32_t* out_i = scratch_indices + (static_cast<int64_t>(b) * num_tiles + tile_id) * tile_k;

    if (tile_start >= end_cand || tile_end <= sink_blocks || tile_len == 0) {
        for (int32_t k = tid; k < tile_k; k += kSphereTileThreads) {
            out_s[k] = -CUDART_INF_F;
            out_i[k] = -1;
        }
        return;
    }

    const int32_t q_elems = idx_heads * head_dim;
    const int64_t q_base = static_cast<int64_t>(b) * q_elems;
    for (int32_t i = tid; i < q_elems; i += kSphereTileThreads) {
        s_q[i] = ayaka::load_as_f32(q_rot, q_base + i, dtype);
    }
    __syncthreads();
    load_q_norms(s_q, q_rope_norm, q_nope_norm, s_q_rope, s_q_nope, b, idx_heads, head_dim, tid);
    __syncthreads();

    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    const int32_t* bt_row = block_table + static_cast<int64_t>(b) * width;

    // Coalesced 8-thread sub-warp scoring: round loop to 32-group boundary for uniform warp shuffle!
    const int32_t tile_len_32 = (tile_len + 31) & ~31;
    for (int32_t local_i = group_id; local_i < tile_len_32; local_i += 32) {
        const int32_t logical = tile_start + local_i;
        int32_t phys = 0;
        if (local_i < tile_len && logical >= sink_blocks && logical < end_cand) {
            int32_t entry = bt_row[logical];
            int32_t p = (entry < 0) ? -entry : 0;
            if (p > 0 && p < pool_blocks) {
                phys = p;
            }
        }
        float sc = score_int4_centroid_subwarp(
            s_q, s_q_rope, s_q_nope, index_centroids_q4, index_meta_fp16,
            static_cast<int64_t>(phys), idx_heads, head_dim, beta, inv_sqrt_d, sub_lane
        );
        if (sub_lane == 0 && local_i < tile_len) {
            s_scores[local_i] = sc;
            s_keys[local_i] = (phys > 0) ? float_to_sortable_u32(sc) : 0u;
        }
    }
    for (int32_t local_i = tile_len + tid; local_i < kSphereTileBlocks; local_i += kSphereTileThreads) {
        s_scores[local_i] = -CUDART_INF_F;
        s_keys[local_i] = 0u;
    }
    __syncthreads();

    // Fast path for width <= 8192 (up to 131K tokens): emit all raw scores directly, 0 pruning!
    if (passthrough_all) {
        for (int32_t local_i = tid; local_i < tile_k; local_i += kSphereTileThreads) {
            if (local_i < tile_len && s_keys[local_i] != 0u) {
                out_s[local_i] = s_scores[local_i];
                out_i[local_i] = tile_start + local_i;
            } else {
                out_s[local_i] = -CUDART_INF_F;
                out_i[local_i] = -1;
            }
        }
        return;
    }

    // Long context (> 131K tokens): 4-pass Radix Top-tile_k within this 256-block tile.
    // Preserves ascending logical index order inside out_i[0..tile_k).
    uint32_t thresh = 1u;
    int32_t tie_budget = tile_k;
    block_radix_select_topk(s_keys, tile_len, tile_k, s_hist, s_rctl, thresh, tie_budget);

    // Compact winners in ascending local_i order.
    if (tid == 0) {
        int32_t written = 0;
        int32_t ties_left = tie_budget;
        for (int32_t i = 0; i < tile_len && written < tile_k; ++i) {
            uint32_t k = s_keys[i];
            if (k > thresh) {
                out_s[written] = s_scores[i];
                out_i[written] = tile_start + i;
                ++written;
            } else if (k == thresh && k != 0u && ties_left > 0) {
                out_s[written] = s_scores[i];
                out_i[written] = tile_start + i;
                ++written;
                --ties_left;
            }
        }
        for (int32_t i = written; i < tile_k; ++i) {
            out_s[i] = -CUDART_INF_F;
            out_i[i] = -1;
        }
    }
    (void)is_resident;
}

__global__ void sphere_tiled_stage2_kernel(
    const float* __restrict__ scratch_scores,
    const int32_t* __restrict__ scratch_indices,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ kv_num_blocks,
    const uint8_t* __restrict__ is_resident,
    const float* __restrict__ d_alpha,
    int32_t* __restrict__ out_indices,
    int32_t* __restrict__ out_counts,
    int32_t width,
    int32_t num_tiles,
    int32_t tile_k,
    int32_t top_k,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t capacity,
    float tau_max,
    bool cofetch
) {
    const int32_t b = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t total_cands = num_tiles * tile_k;
    const int32_t scan_limit = min(total_cands, kSphereStage2MaxCands);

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
    const uint8_t* res_row = is_resident ? (is_resident + static_cast<int64_t>(b) * width) : nullptr;
    const int32_t end_cand = max(sink_blocks, n - local_blocks);

    // Total static SMEM: 32K + 1K + 2K + 2K + 4K + 1.2K = ~42.2 KiB (< 48 KiB on all SMs)
    __shared__ uint32_t s_keys[kSphereStage2MaxCands];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_rctl[4];
    __shared__ uint32_t s_win_k[kSphereMaxWinners];
    __shared__ int32_t s_win_i[kSphereMaxWinners];
    __shared__ int32_t s_sel_buf[1024];
    __shared__ float s_w_sum[kSphereTileWarps];
    __shared__ float s_w_sq[kSphereTileWarps];
    __shared__ int32_t s_w_cnt[kSphereTileWarps];
    __shared__ int32_t s_t_gt[kSphereTileThreads];
    __shared__ int32_t s_t_eq[kSphereTileThreads];
    __shared__ float s_bonus;
    __shared__ int32_t s_written;
    __shared__ int32_t s_left;
    __shared__ int32_t s_abort;
    __shared__ int32_t s_win_cnt;

    if (tid == 0) {
        int32_t mandatory = 0;
        int32_t cap_lim = min(capacity, 1024);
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
        s_bonus = 0.0f;
        s_win_cnt = 0;
    }
    __syncthreads();

    if (s_abort != 0) {
        if (tid == 0) out_counts[b] = s_abort;
        return;
    }

    const float* sc_row = scratch_scores + static_cast<int64_t>(b) * total_cands;
    const int32_t* idx_row = scratch_indices + static_cast<int64_t>(b) * total_cands;

    if (s_left > 0 && scan_limit > 0) {
        // 1. Compute global sigma uniformly across ALL candidates (no per-tile skew!)
        if (res_row != nullptr && d_alpha != nullptr) {
            float l_sum = 0.0f;
            float l_sq = 0.0f;
            int32_t l_cnt = 0;
            for (int32_t i = tid; i < scan_limit; i += kSphereTileThreads) {
                int32_t log_id = idx_row[i];
                if (log_id >= 0) {
                    float sc = sc_row[i];
                    if (!isnan(sc) && !isinf(sc)) {
                        l_sum += sc;
                        l_sq += sc * sc;
                        l_cnt += 1;
                    }
                }
            }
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
                float tot_sum = 0.0f, tot_sq = 0.0f;
                int32_t tot_cnt = 0;
                #pragma unroll
                for (int w = 0; w < kSphereTileWarps; ++w) {
                    tot_sum += s_w_sum[w];
                    tot_sq += s_w_sq[w];
                    tot_cnt += s_w_cnt[w];
                }
                float alpha = *d_alpha;
                if (alpha > 0.0f && tot_cnt > 1) {
                    float mean = tot_sum / static_cast<float>(tot_cnt);
                    float var = fmaxf(tot_sq / static_cast<float>(tot_cnt) - mean * mean, 1e-8f);
                    s_bonus = fminf(alpha, tau_max) * sqrtf(var);
                }
            }
            __syncthreads();
        }

        const float bonus = s_bonus;
        // 2. Build order-preserving uint32 keys in SMEM (applying uniform global bonus)
        for (int32_t i = tid; i < scan_limit; i += kSphereTileThreads) {
            int32_t log_id = idx_row[i];
            if (log_id >= 0 && log_id < width) {
                float sc = sc_row[i];
                if (bonus > 0.0f && res_row != nullptr && res_row[log_id] != 0u) {
                    sc += bonus;
                }
                s_keys[i] = float_to_sortable_u32(sc);
            } else {
                s_keys[i] = 0u;
            }
        }
        __syncthreads();

        // 3. Exact 4-pass 256-bin Radix Top-K (K = min(s_left, kSphereMaxWinners))
        const int32_t k_need = min(s_left, kSphereMaxWinners);
        uint32_t thresh = 1u;
        int32_t tie_budget = k_need;
        block_radix_select_topk(s_keys, scan_limit, k_need, s_hist, s_rctl, thresh, tie_budget);

        // 4. Deterministic compaction preserving lowest logical_idx for ties.
        // Contiguous chunking ensures ascending index order across threads 0..255!
        const int32_t chunk = (scan_limit + kSphereTileThreads - 1) / kSphereTileThreads;
        const int32_t c_start = tid * chunk;
        const int32_t c_end = min(c_start + chunk, scan_limit);
        int32_t my_gt = 0;
        int32_t my_eq = 0;
        for (int32_t i = c_start; i < c_end; ++i) {
            uint32_t k = s_keys[i];
            if (k > thresh) {
                ++my_gt;
            } else if (k == thresh && k != 0u) {
                ++my_eq;
            }
        }
        // Parallel 256-thread exclusive scan of my_gt and my_eq
        int32_t gt_inc = my_gt;
        int32_t eq_inc = my_eq;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int32_t vg = __shfl_up_sync(0xFFFFFFFFu, gt_inc, off);
            int32_t ve = __shfl_up_sync(0xFFFFFFFFu, eq_inc, off);
            if (lane >= off) { gt_inc += vg; eq_inc += ve; }
        }
        if (lane == 31) {
            s_t_gt[warp] = gt_inc;
            s_t_eq[warp] = eq_inc;
        }
        __syncthreads();
        if (warp == 0) {
            int32_t wg = (lane < 8) ? s_t_gt[lane] : 0;
            int32_t we = (lane < 8) ? s_t_eq[lane] : 0;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                int32_t vg = __shfl_up_sync(0xFFFFFFFFu, wg, off);
                int32_t ve = __shfl_up_sync(0xFFFFFFFFu, we, off);
                if (lane >= off) { wg += vg; we += ve; }
            }
            if (lane < 8) {
                s_t_gt[lane] = wg;
                s_t_eq[lane] = we;
            }
            if (lane == 7) {
                s_win_cnt = min(wg + min(we, tie_budget), k_need);
                s_rctl[3] = static_cast<uint32_t>(wg);
            }
        }
        __syncthreads();

        const int32_t total_gt = static_cast<int32_t>(s_rctl[3]);
        int32_t gt_pos = ((warp > 0) ? s_t_gt[warp - 1] : 0) + (gt_inc - my_gt);
        int32_t eq_pos = ((warp > 0) ? s_t_eq[warp - 1] : 0) + (eq_inc - my_eq);
        const int32_t eq_limit = min(tie_budget, k_need - total_gt);
        for (int32_t i = c_start; i < c_end; ++i) {
            uint32_t k = s_keys[i];
            if (k > thresh) {
                if (gt_pos < k_need) {
                    s_win_k[gt_pos] = k;
                    s_win_i[gt_pos] = idx_row[i];
                    ++gt_pos;
                }
            } else if (k == thresh && k != 0u) {
                if (eq_pos < eq_limit) {
                    int32_t out_p = total_gt + eq_pos;
                    if (out_p < k_need) {
                        s_win_k[out_p] = k;
                        s_win_i[out_p] = idx_row[i];
                    }
                    ++eq_pos;
                }
            }
        }
        __syncthreads();

        // 5. Parallel Bitonic Sort winners (score DESC, logical_idx ASC)
        int32_t win_n = s_win_cnt;
        int32_t win_pow2 = 1;
        while (win_pow2 < win_n) win_pow2 <<= 1;
        for (int32_t i = win_n + tid; i < win_pow2; i += kSphereTileThreads) {
            s_win_k[i] = 0u;
            s_win_i[i] = INT32_MAX;
        }
        // Clear 2048-slot O(1) dedup hash table in s_keys[0..2047] (s_keys is free now!)
        for (int32_t i = tid; i < 2048; i += kSphereTileThreads) {
            s_keys[i] = 0xFFFFFFFFu;
        }
        __syncthreads();
        if (win_pow2 > 1) {
            block_bitonic_sort_desc(s_win_k, s_win_i, win_pow2);
        }

        // 6. Emit winners + 1-hop successor co-fetch in exact descending score order (O(K) hash dedup!)
        if (tid == 0) {
            auto insert_unique = [&](int32_t val) -> bool {
                uint32_t key = static_cast<uint32_t>(val);
                uint32_t slot = (key * 2654435761u) & 2047u;
                while (true) {
                    uint32_t cur = s_keys[slot];
                    if (cur == key) return false;
                    if (cur == 0xFFFFFFFFu) {
                        s_keys[slot] = key;
                        return true;
                    }
                    slot = (slot + 1u) & 2047u;
                }
            };
            int32_t written = s_written;
            for (int32_t j = 0; j < written; ++j) {
                insert_unique(s_sel_buf[j]);
            }
            int32_t left = s_left;
            const int32_t cap_lim = min(capacity, 1024);
            for (int32_t wi = 0; wi < win_n && left > 0; ++wi) {
                int32_t g_log = s_win_i[wi];
                if (g_log < 0 || g_log >= width) continue;
                if (written < cap_lim && insert_unique(g_log)) {
                    s_sel_buf[written++] = g_log;
                    left -= 1;
                    if (cofetch && left > 0 && g_log + 1 < end_cand && bt_row[g_log + 1] < 0) {
                        if (written < cap_lim && insert_unique(g_log + 1)) {
                            s_sel_buf[written++] = g_log + 1;
                            left -= 1;
                        }
                    }
                }
            }
            s_written = written;
        }
        __syncthreads();
    }

    // 7. Parallel Bitonic Sort final selected logical indices ascending + write output
    const int32_t cnt = s_written;
    int32_t out_pow2 = 1;
    while (out_pow2 < cnt) out_pow2 <<= 1;
    for (int32_t i = cnt + tid; i < out_pow2; i += kSphereTileThreads) {
        s_sel_buf[i] = INT32_MAX;
    }
    __syncthreads();
    if (out_pow2 > 1) {
        block_bitonic_sort_i32_asc(s_sel_buf, out_pow2);
    }
    for (int32_t i = tid; i < cnt; i += kSphereTileThreads) {
        out_row[i] = s_sel_buf[i];
    }
    if (tid == 0) {
        out_counts[b] = cnt;
    }
}

// -----------------------------------------------------------------------------
// FlashCore v2: In-Cache Reselection at Layer L (exact q_L_rot, alpha = 0.0f)
// -----------------------------------------------------------------------------
__global__ void sphere_reselect_in_cache_kernel(
    const void* __restrict__ q_rot,
    const float* __restrict__ q_rope_norm,
    const float* __restrict__ q_nope_norm,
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
    int32_t top_k,
    int32_t hot_width,
    int32_t max_cold_per_req,
    int32_t dtype,
    float beta
) {
    constexpr int32_t kMaxLocalCands = 1024;
    __shared__ uint32_t s_keys[kMaxLocalCands];
    __shared__ uint8_t s_win[kMaxLocalCands];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_rctl[4];
    __shared__ float s_q[2048];
    __shared__ float s_q_rope[16];
    __shared__ float s_q_nope[16];

    const int32_t b = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const int32_t group_id = tid >> 3;  // 0..31 (256 threads = 32 sub-warps)
    const int32_t sub_lane = tid & 7;
    const int32_t n_cand = min(cand_counts[b], min(max_cands, kMaxLocalCands));

    const int32_t q_elems = idx_heads * head_dim;
    const int64_t q_base = static_cast<int64_t>(b) * q_elems;
    for (int32_t i = tid; i < q_elems; i += 256) {
        s_q[i] = ayaka::load_as_f32(q_rot, q_base + i, dtype);
    }
    __syncthreads();
    load_q_norms(s_q, q_rope_norm, q_nope_norm, s_q_rope, s_q_nope, b, idx_heads, head_dim, tid);
    __syncthreads();

    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    const int64_t c_base = static_cast<int64_t>(b) * max_cands;
    const int32_t n_cand_32 = (n_cand + 31) & ~31;
    for (int32_t i = group_id; i < n_cand_32; i += 32) {
        int32_t idx_id = 0;
        if (i < n_cand) {
            int32_t raw_id = cand_index_ids[c_base + i];
            if (raw_id > 0 && raw_id < pool_blocks) {
                idx_id = raw_id;
            }
        }
        float sc = score_int4_centroid_subwarp(
            s_q, s_q_rope, s_q_nope, index_centroids_q4, index_meta_fp16,
            static_cast<int64_t>(idx_id), idx_heads, head_dim, beta, inv_sqrt_d, sub_lane
        );
        if (sub_lane == 0 && i < n_cand) {
            s_keys[i] = (idx_id > 0) ? float_to_sortable_u32(sc) : 0u;
            s_win[i] = 0u;
        }
    }
    __syncthreads();

    const int32_t k_lim = min(top_k, n_cand);
    if (k_lim > 0 && n_cand > 0) {
        uint32_t thresh = 1u;
        int32_t tie_budget = k_lim;
        block_radix_select_topk(s_keys, n_cand, k_lim, s_hist, s_rctl, thresh, tie_budget);

        if (tid == 0) {
            int32_t picked = 0;
            int32_t ties_left = tie_budget;
            for (int32_t i = 0; i < n_cand && picked < k_lim; ++i) {
                uint32_t k = s_keys[i];
                if (k > thresh) {
                    s_win[i] = 1u;
                    ++picked;
                } else if (k == thresh && k != 0u && ties_left > 0) {
                    s_win[i] = 1u;
                    ++picked;
                    --ties_left;
                }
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
            if (s_win[i] != 0u) {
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
    const float* q_rope_norm,
    const float* q_nope_norm,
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
        head_dim <= 0 || (head_dim & 7) != 0 || idx_heads * head_dim > 2048 || top_k < 0 ||
        sink_blocks < 0 || local_blocks < 0 || capacity < 0 || rope_dim < 0 || rope_dim > head_dim ||
        !q_rot || !index_centroids_q4 || !index_meta_fp16 || !kv_num_blocks || !out_counts ||
        (width > 0 && (!block_table || !scratch_scores || !scratch_indices)) ||
        (capacity > 0 && !out_indices)) {
        return -1;
    }
    const int32_t num_tiles = (width > 0) ? ((width + kSphereTileBlocks - 1) / kSphereTileBlocks) : 1;
    const bool passthrough_all = (width > 0 && num_tiles * kSphereTileBlocks <= kSphereStage2MaxCands);
    const int32_t max_per_tile = max(1, kSphereStage2MaxCands / num_tiles);
    const int32_t tile_k = passthrough_all
        ? kSphereTileBlocks
        : ((top_k > 0) ? min(top_k, min(kSphereMaxTileK, max_per_tile)) : 1);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    if (width > 0 && top_k > 0) {
        dim3 grid1(num_tiles, batch, 1);
        sphere_tiled_stage1_kernel<<<grid1, kSphereTileThreads, 0, cu_stream>>>(
            q_rot, q_rope_norm, q_nope_norm,
            index_centroids_q4, static_cast<const half*>(index_meta_fp16),
            block_table, kv_num_blocks, is_resident,
            scratch_scores, scratch_indices,
            width, pool_blocks, idx_heads, head_dim, tile_k,
            sink_blocks, local_blocks, dtype, beta, passthrough_all
        );
    }
    sphere_tiled_stage2_kernel<<<batch, kSphereTileThreads, 0, cu_stream>>>(
        scratch_scores, scratch_indices, block_table, kv_num_blocks, is_resident, d_alpha,
        out_indices, out_counts, width, num_tiles, tile_k,
        top_k, sink_blocks, local_blocks, capacity, tau_max, cofetch != 0
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

AYAKA_API int32_t ayaka_sphere_reselect_in_cache(
    const void* q_rot,
    const float* q_rope_norm,
    const float* q_nope_norm,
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
        head_dim <= 0 || (head_dim & 7) != 0 || idx_heads * head_dim > 2048 || top_k < 0 ||
        max_cold_per_req < 0 || !q_rot || !index_centroids_q4 || !index_meta_fp16 ||
        !cand_logical || !cand_index_ids || !cand_phys_or_slot || !cand_is_uva ||
        !cand_counts || !cold_slots_out) {
        return -1;
    }
    (void)rope_dim;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    sphere_reselect_in_cache_kernel<<<batch, 256, 0, cu_stream>>>(
        q_rot, q_rope_norm, q_nope_norm,
        index_centroids_q4, static_cast<const half*>(index_meta_fp16),
        cand_logical, cand_index_ids, cand_phys_or_slot, cand_is_uva, cand_counts,
        hot_table_out, cold_slots_out, cold_offsets_out,
        promo_logical_out, promo_slots_out, promo_counts_out, d_survived_out,
        max_cands, pool_blocks, idx_heads, head_dim, top_k,
        hot_width, max_cold_per_req, dtype, beta
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // extern "C"
