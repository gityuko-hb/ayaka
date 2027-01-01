/*
 * Ayaka FlashCore v2 — On-GPU Zero-Sync Lookahead, Query Blend + RHT (with pre-RHT norms &
 * DeepSeek MLA head_dim=576), Mapped UVA Read Command Emitter (with full R_HBM U P_UVA
 * candidate union & cross-batch shared-prefix NVMe dedup), Online PI/EMA Controllers, and
 * Conditional UVA->HBM Ghost-Hit Promotion.
 *
 * All kernels are 100% CUDA-Graph-capture-safe (fixed addresses, 0 host sync, 0 malloc).
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "ayaka_io_daemon.h"
#include "ayaka_kernels.h"
#include "ayaka_sealkv.cuh"

static_assert(sizeof(AyakaLayerDoorbell) == 64, "AyakaLayerDoorbell stride mismatch");
static_assert(sizeof(AyakaLayerReadCmd) == 6208, "AyakaLayerReadCmd stride mismatch");

namespace {

using namespace ayaka::sealkv;

template <int HEAD_DIM, int BLOCK_W, int CHUNKS>
__global__ void flashcore_query_blend_rht_kernel(
    const void* __restrict__ q_est_pre,
    const float* __restrict__ q_prev_pre,
    const float* __restrict__ d_gamma,
    const float* __restrict__ signs,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slots,
    float* __restrict__ q_rot_out,
    float* __restrict__ q_rope_norm_out,
    float* __restrict__ q_nope_norm_out,
    int32_t batch,
    int32_t idx_heads,
    int32_t rotary_dim,
    int32_t max_prev_slots,
    int32_t dtype
) {
    constexpr int R = BLOCK_W / 32;
    const float inv_sqrt_block = rsqrtf(static_cast<float>(BLOCK_W));
    const int32_t h = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t lane = threadIdx.x & 31;
    if (h >= idx_heads || b >= batch) {
        return;
    }

    const float gamma = d_gamma ? fminf(fmaxf(*d_gamma, 0.0f), 1.0f) : 0.0f;
    const float one_minus_g = 1.0f - gamma;
    const int64_t base = (static_cast<int64_t>(b) * idx_heads + h) * HEAD_DIM;

    int32_t prev_slot = (req_slots != nullptr) ? req_slots[b] : b;
    const bool valid_prev = (q_prev_pre != nullptr) && (prev_slot >= 0) && (prev_slot < max_prev_slots);
    const int64_t prev_base = valid_prev ? (static_cast<int64_t>(prev_slot) * idx_heads + h) * HEAD_DIM : 0;

    __shared__ float s_pre[HEAD_DIM];
    for (int d = lane; d < HEAD_DIM; d += 32) {
        float est = ayaka::load_as_f32(q_est_pre, base + d, dtype);
        float prev = valid_prev ? q_prev_pre[prev_base + d] : est;
        s_pre[d] = fmaf(one_minus_g, est, gamma * prev);
    }
    __syncwarp();

    // Optional exact RoPE(pos_t) on pre-RoPE blended query before norm & RHT.
    if (cos_sin_cache != nullptr && positions != nullptr && rotary_dim > 0) {
        int32_t pos = positions[b];
        if (pos >= 0) {
            int32_t half_r = rotary_dim >> 1;
            const float* cs = cos_sin_cache + static_cast<int64_t>(pos) * rotary_dim;
            for (int i = lane; i < half_r; i += 32) {
                float c = cs[i];
                float s = cs[half_r + i];
                float x0 = s_pre[i];
                float x1 = s_pre[half_r + i];
                s_pre[i] = x0 * c - x1 * s;
                s_pre[half_r + i] = x1 * c + x0 * s;
            }
        }
        __syncwarp();
    }

    // Compute exact pre-RHT subspace norms ||q_rope||_2 and ||q_nope||_2 BEFORE FWHT mixes dims!
    if (q_rope_norm_out != nullptr && q_nope_norm_out != nullptr) {
        const int32_t rdim = (rotary_dim > 0 && rotary_dim < HEAD_DIM) ? rotary_dim : HEAD_DIM;
        float nr2 = 0.0f;
        float nn2 = 0.0f;
        for (int d = lane; d < HEAD_DIM; d += 32) {
            float v = s_pre[d];
            if (d < rdim) {
                nr2 += v * v;
            } else {
                nn2 += v * v;
            }
        }
        nr2 = warp_reduce_sum(nr2);
        nn2 = warp_reduce_sum(nn2);
        if (lane == 0) {
            const int64_t out_idx = static_cast<int64_t>(b) * idx_heads + h;
            q_rope_norm_out[out_idx] = sqrtf(nr2);
            q_nope_norm_out[out_idx] = sqrtf(nn2);
        }
    }

    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        float v[R];
        int chunk_off = c * BLOCK_W + lane * R;
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            int col = chunk_off + j;
            v[j] = s_pre[col] * signs[col];
        }
        fwht_warp_block<R>(v, lane);
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            q_rot_out[base + chunk_off + j] = v[j] * inv_sqrt_block;
        }
    }
}

constexpr int32_t kEmitThreads = 128;
constexpr int32_t kEmitWarps = kEmitThreads / 32;
constexpr int32_t kEmitMaxSelected = 1024;  // of a request; twice as many slots keep the probes short
constexpr uint32_t kEmitSetSlots = 2048;
constexpr uint32_t kEmitOffsetSlots = 1024;
constexpr int32_t kEmitLoads = 8;           // blocks a thread reads at a time
constexpr int32_t kEmitBatch = 512;         // selected blocks resolved at a time

// Adds a logical block to an open-addressed set in shared memory, empty slots are -1. Only one thread may add.
__device__ __forceinline__ bool block_set_add(int32_t* set, int32_t block) {
    uint32_t slot = (static_cast<uint32_t>(block) * 2654435761u) >> 21;
    while (set[slot] >= 0) {
        if (set[slot] == block) return false;
        slot = (slot + 1u) & (kEmitSetSlots - 1u);
    }
    set[slot] = block;
    return true;
}

__device__ __forceinline__ bool block_set_has(const int32_t* set, int32_t block) {
    uint32_t slot = (static_cast<uint32_t>(block) * 2654435761u) >> 21;
    while (set[slot] >= 0) {
        if (set[slot] == block) return true;
        slot = (slot + 1u) & (kEmitSetSlots - 1u);
    }
    return false;
}

/*
 * Emit fixed-address UVA AyakaLayerReadCmd[L] and build the full candidate set
 * U_L = R_HBM U P_UVA (up to max_cands per request) for genuine In-Cache Reselection!
 *
 * Also deduplicates identical arena_off across requests in the same batch so shared prefixes
 * issue only 1 NVMe read and reuse the same ring slot.
 *
 * Every step costs the same at any context length. Candidates come in a fixed order: the selected blocks as they were
 * selected, then the other resident blocks from the first one on.
 */
__global__ void flashcore_emit_read_cmd_kernel(
    const int32_t* __restrict__ selected_logical,
    const int32_t* __restrict__ selected_counts,
    const int32_t* __restrict__ index_block_table,
    const int32_t* __restrict__ hbm_block_table,
    const uint8_t* __restrict__ is_resident,
    const uint64_t* __restrict__ d_index_to_arena_off,
    AyakaLayerReadCmd* __restrict__ cmd_dev,
    int32_t* __restrict__ cand_logical_out,
    int32_t* __restrict__ cand_index_ids_out,
    int32_t* __restrict__ cand_phys_or_slot_out,
    uint8_t* __restrict__ cand_is_uva_out,
    int32_t* __restrict__ cand_counts_out,
    int32_t* __restrict__ d_issued_misses_out,
    int32_t batch,
    int32_t capacity,
    int32_t width,
    int32_t pool_blocks,
    int32_t max_cands,
    int32_t bank_slot_base,
    int32_t bank_slot_cap,
    uint32_t superpage_bytes
) {
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    __shared__ uint64_t s_issued[AYAKA_IO_MAX_MISSES_PER_CMD];  // arena offsets, in the order of their ring slots
    __shared__ int16_t s_issued_at[kEmitOffsetSlots];           // hash of an arena offset to its place in s_issued
    __shared__ int32_t s_set[kEmitSetSlots];                    // the selected blocks of one request
    // What the selected blocks point to. A block that is no candidate has index 0.
    __shared__ uint64_t s_off[kEmitBatch];
    __shared__ int32_t s_log[kEmitBatch];
    __shared__ int32_t s_idx[kEmitBatch];
    __shared__ int32_t s_pos[kEmitBatch];
    __shared__ uint8_t s_hbm[kEmitBatch];
    __shared__ int32_t s_found[kEmitWarps];
    __shared__ int32_t s_misses;
    __shared__ int32_t s_kept;
    __shared__ int32_t s_cands;

    for (int32_t i = tid; i < static_cast<int32_t>(kEmitOffsetSlots); i += kEmitThreads) {
        s_issued_at[i] = -1;
    }
    if (tid == 0) {
        s_misses = 0;
    }
    __syncthreads();

    const int32_t max_misses = min(bank_slot_cap, static_cast<int32_t>(AYAKA_IO_MAX_MISSES_PER_CMD));

    for (int32_t b = 0; b < batch; ++b) {
        for (int32_t i = tid; i < static_cast<int32_t>(kEmitSetSlots); i += kEmitThreads) {
            s_set[i] = -1;
        }
        if (tid == 0) {
            s_cands = 0;
        }
        __syncthreads();

        const int32_t n_sel = min(selected_counts[b], capacity);
        const int32_t* sel_row = selected_logical + static_cast<int64_t>(b) * capacity;
        const int32_t* idx_row = index_block_table + static_cast<int64_t>(b) * width;
        const int32_t* hbm_row = hbm_block_table + static_cast<int64_t>(b) * width;
        const uint8_t* res_row = is_resident ? (is_resident + static_cast<int64_t>(b) * width) : nullptr;

        int32_t* c_log = cand_logical_out + static_cast<int64_t>(b) * max_cands;
        int32_t* c_idx = cand_index_ids_out + static_cast<int64_t>(b) * max_cands;
        int32_t* c_pos = cand_phys_or_slot_out + static_cast<int64_t>(b) * max_cands;
        uint8_t* c_uva = cand_is_uva_out + static_cast<int64_t>(b) * max_cands;

        // Pass 1: the selected blocks. All threads read what they point to, then one thread gives out ring slots in
        // the order of the selection, from shared memory alone.
        for (int32_t first = 0; first < n_sel; first += kEmitBatch) {
            const int32_t count = min(kEmitBatch, n_sel - first);
            for (int32_t i = tid; i < count; i += kEmitThreads) {
                const int32_t log_id = sel_row[first + i];
                const bool known = log_id >= 0 && log_id < width;
                const int32_t entry = known ? idx_row[log_id] : 0;  // not negative: raw Sink/Window or padding
                const int32_t index_id = entry < 0 && -entry < pool_blocks ? -entry : 0;
                const int32_t phys = index_id > 0 ? hbm_row[log_id] : 0;
                const bool in_hbm = phys < 0 && (res_row == nullptr || res_row[log_id] != 0u);
                const bool on_disk = index_id > 0 && !in_hbm && d_index_to_arena_off != nullptr;
                s_log[i] = known ? log_id : -1;
                s_idx[i] = index_id;
                s_pos[i] = phys;
                s_hbm[i] = in_hbm;
                s_off[i] = on_disk ? d_index_to_arena_off[index_id] : UINT64_MAX;
            }
            __syncthreads();
            if (tid == 0) {
                int32_t kept = 0;
                int32_t misses = s_misses;
                for (int32_t i = 0; i < count; ++i) {
                    const int32_t log_id = s_log[i];
                    if (log_id < 0 || !block_set_add(s_set, log_id) || s_idx[i] == 0) {
                        continue;
                    }
                    int32_t pos = s_pos[i];
                    if (!s_hbm[i]) {
                        const uint64_t off = s_off[i];
                        if (off == UINT64_MAX) {
                            continue;
                        }
                        // An earlier request of the batch may have asked for the same superpage.
                        uint32_t slot = static_cast<uint32_t>((off >> 12) * 2654435761u) >> 22;
                        while (s_issued_at[slot] >= 0 && s_issued[s_issued_at[slot]] != off) {
                            slot = (slot + 1u) & (kEmitOffsetSlots - 1u);
                        }
                        if (s_issued_at[slot] < 0) {
                            if (misses >= max_misses) {
                                continue;
                            }
                            s_issued_at[slot] = static_cast<int16_t>(misses);
                            s_issued[misses++] = off;
                        }
                        pos = bank_slot_base + s_issued_at[slot];
                    }
                    s_log[kept] = log_id;
                    s_idx[kept] = s_idx[i];
                    s_pos[kept] = pos;
                    s_hbm[kept] = s_hbm[i];
                    ++kept;
                }
                s_misses = misses;
                s_kept = min(kept, max_cands - s_cands);
            }
            __syncthreads();
            const int32_t kept = s_kept;
            const int32_t at = s_cands;
            for (int32_t i = tid; i < kept; i += kEmitThreads) {
                c_log[at + i] = s_log[i];
                c_idx[at + i] = s_idx[i];
                c_pos[at + i] = s_pos[i];
                c_uva[at + i] = !s_hbm[i];
            }
            __syncthreads();
            if (tid == 0) {
                s_cands = at + kept;
            }
            __syncthreads();
        }

        // Pass 2: the other sealed blocks in HBM (R_HBM \ TopK_{L-d}), from the first one on, up to max_cands, so
        // In-Cache Reselection at Layer L genuinely evaluates U_L = R_HBM U P_UVA with real q_L and alpha=0!
        int32_t cands = s_cands;
        for (int32_t base = 0; base < width && cands < max_cands; base += kEmitThreads * kEmitLoads) {
            const int32_t start = base + tid * kEmitLoads;
            int32_t entry[kEmitLoads];
            int32_t phys[kEmitLoads];
            uint32_t found = 0u;
            #pragma unroll
            for (int j = 0; j < kEmitLoads; ++j) {
                entry[j] = start + j < width ? idx_row[start + j] : 0;
                phys[j] = start + j < width ? hbm_row[start + j] : 0;
            }
            #pragma unroll
            for (int j = 0; j < kEmitLoads; ++j) {
                if (entry[j] < 0 && -entry[j] < pool_blocks && phys[j] < 0 &&
                    (res_row == nullptr || res_row[start + j] != 0u) && !block_set_has(s_set, start + j)) {
                    found |= 1u << j;
                }
            }
            const int32_t mine = __popc(found);
            int32_t upto = mine;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int32_t v = __shfl_up_sync(0xFFFFFFFFu, upto, off);
                if (lane >= off) upto += v;
            }
            if (lane == 31) {
                s_found[warp] = upto;
            }
            __syncthreads();
            int32_t dst = cands + upto - mine;
            #pragma unroll
            for (int w = 0; w < kEmitWarps; ++w) {
                dst += w < warp ? s_found[w] : 0;
                cands += s_found[w];
            }
            #pragma unroll
            for (int j = 0; j < kEmitLoads; ++j) {
                if ((found >> j & 1u) != 0u) {
                    if (dst < max_cands) {
                        c_log[dst] = start + j;
                        c_idx[dst] = -entry[j];
                        c_pos[dst] = phys[j];
                        c_uva[dst] = 0u;
                    }
                    ++dst;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            cand_counts_out[b] = min(cands, max_cands);
        }
        __syncthreads();
    }

    const int32_t misses = s_misses;
    for (int32_t m = tid; m < misses; m += kEmitThreads) {
        cmd_dev->arena_offsets[m] = s_issued[m];
        cmd_dev->ring_slot_ids[m] = static_cast<uint32_t>(bank_slot_base + m);
    }
    if (tid == 0) {
        cmd_dev->miss_count = static_cast<uint32_t>(misses);
        cmd_dev->superpage_bytes = superpage_bytes;
        if (d_issued_misses_out != nullptr) {
            *d_issued_misses_out = misses;
        }
    }
    // Ensure all cmd fields are globally visible to host NativeIoDaemon before doorbell write!
    __threadfence_system();
}

__global__ void flashcore_update_controllers_kernel(
    const void* __restrict__ q_real_pre,
    const void* __restrict__ q_est_pre,
    float* __restrict__ q_prev_pre,
    const int32_t* __restrict__ req_slots,
    float* __restrict__ d_gamma,
    float* __restrict__ d_alpha,
    float* __restrict__ d_integral,
    int32_t* __restrict__ d_issued_misses,
    int32_t* __restrict__ d_survived,
    int64_t* __restrict__ d_reselect_swaps_total,
    int32_t batch,
    int32_t row_elems,
    int32_t max_prev_slots,
    int32_t dtype_real,
    int32_t dtype_est,
    float target_misses,
    float tau_max
) {
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;

    float dot_est = 0.0f;
    float dot_prev = 0.0f;
    float n_real = 0.0f;
    float n_est = 0.0f;
    float n_prev = 0.0f;

    const int64_t total_elems = static_cast<int64_t>(batch) * row_elems;
    if (q_real_pre != nullptr && q_prev_pre != nullptr && total_elems > 0) {
        for (int64_t idx = tid; idx < total_elems; idx += blockDim.x) {
            int32_t b = static_cast<int32_t>(idx / row_elems);
            int32_t col = static_cast<int32_t>(idx - static_cast<int64_t>(b) * row_elems);
            int32_t slot = (req_slots != nullptr) ? req_slots[b] : b;
            if (slot < 0 || slot >= max_prev_slots) {
                continue;
            }
            int64_t prev_off = static_cast<int64_t>(slot) * row_elems + col;
            float r = ayaka::load_as_f32(q_real_pre, idx, dtype_real);
            float p = q_prev_pre[prev_off];
            float e = q_est_pre ? ayaka::load_as_f32(q_est_pre, idx, dtype_est) : r;
            dot_est += r * e;
            dot_prev += r * p;
            n_real += r * r;
            n_est += e * e;
            n_prev += p * p;
            q_prev_pre[prev_off] = r;  // update per-request-slot pre-RoPE buffer for step t+1
        }
    }

    __shared__ float s_buf[5][4];
    float vals[5] = {dot_est, dot_prev, n_real, n_est, n_prev};
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        float v = warp_reduce_sum(vals[k]);
        if (lane == 0) s_buf[k][warp] = v;
    }
    __syncthreads();

    if (tid == 0) {
        // 1. Update online EMA temporal blend weight gamma_L in [0.15, 0.85]
        if (d_gamma != nullptr && q_real_pre != nullptr && q_prev_pre != nullptr && total_elems > 0) {
            float de = s_buf[0][0] + s_buf[0][1] + s_buf[0][2] + s_buf[0][3];
            float dp = s_buf[1][0] + s_buf[1][1] + s_buf[1][2] + s_buf[1][3];
            float nr = sqrtf(fmaxf(s_buf[2][0] + s_buf[2][1] + s_buf[2][2] + s_buf[2][3], 1e-8f));
            float ne = sqrtf(fmaxf(s_buf[3][0] + s_buf[3][1] + s_buf[3][2] + s_buf[3][3], 1e-8f));
            float np = sqrtf(fmaxf(s_buf[4][0] + s_buf[4][1] + s_buf[4][2] + s_buf[4][3], 1e-8f));
            float c_est = fmaxf(de / (nr * ne), 0.0f);
            float c_prev = fmaxf(dp / (nr * np), 0.0f);
            float target_g = c_prev / (c_prev + c_est + 1e-4f);
            float g = 0.95f * (*d_gamma) + 0.05f * target_g;
            *d_gamma = fminf(fmaxf(g, 0.15f), 0.85f);
        }

        // 2. Update Scale-Normalized PI Controller for Adaptive Cache Bonus alpha_L
        if (d_alpha != nullptr && d_integral != nullptr && d_issued_misses != nullptr) {
            int32_t issued_i = *d_issued_misses;
            int32_t surv_i = (d_survived != nullptr) ? *d_survived : issued_i;
            if (d_reselect_swaps_total != nullptr && issued_i > surv_i) {
                *d_reselect_swaps_total += static_cast<int64_t>(issued_i - surv_i);
            }
            float misses = static_cast<float>(issued_i);
            float r_tgt = fmaxf(target_misses, 1.0f);
            float err = (misses - r_tgt) / r_tgt;
            float integ = fminf(fmaxf(0.90f * (*d_integral) + err, -2.0f), 4.0f);
            float damp = 0.0f;
            if (d_survived != nullptr && misses > 0.0f) {
                float surv_rate = static_cast<float>(surv_i) / misses;
                if (surv_rate < 0.35f) {
                    damp = 0.05f;  // noisy lookahead layer -> slightly boost cache bonus
                }
            }
            float a = (*d_alpha) + 0.15f * err + 0.04f * integ + damp;
            *d_integral = integ;
            *d_alpha = fminf(fmaxf(a, 0.0f), tau_max);
            *d_issued_misses = 0;
            if (d_survived != nullptr) {
                *d_survived = 0;
            }
        }
    }
}

/*
 * Zero-sync conditional UVA->HBM promotion kernel for CMS Ghost Hits on _promote_stream.
 * Grid: (max_promos, batch), 128 threads/CTA.
 * For every valid item i < promo_counts[b] where admit_hbm_slots[b*max_promos + i] >= 0
 * (i.e. PureCache v2 admitted a ghost hit rather than returning -2 GHOST_BYPASS),
 * unpacks SuperPageV2 from UVA ring slot directly into sealed_k/sealed_v HBM slot (+1 for
 * 1-based SealKVPool block IDs). 100% CUDA-Graph-safe (0 host sync).
 */
__global__ void flashcore_promote_uva_slots_kernel(
    const uint8_t* __restrict__ uva_superpage_slab,
    const int32_t* __restrict__ promo_uva_slots,
    const int32_t* __restrict__ admit_hbm_slots,
    const int32_t* __restrict__ promo_counts,
    uint8_t* __restrict__ sealed_k_layer,
    uint8_t* __restrict__ sealed_v_layer,
    int32_t batch,
    int32_t max_promos,
    int32_t num_sealed_blocks,
    int32_t num_kv_heads,
    int32_t k_record_bytes,
    int32_t v_record_bytes,
    int32_t superpage_bytes,
    int32_t total_ring_slots
) {
    const int32_t p = blockIdx.x;
    const int32_t b = blockIdx.y;
    if (b >= batch || p >= max_promos) {
        return;
    }
    if (p >= promo_counts[b]) {
        return;
    }
    const int64_t flat = static_cast<int64_t>(b) * max_promos + p;
    const int32_t uva_slot = promo_uva_slots[flat];
    const int32_t cache_slot = admit_hbm_slots[flat];
    if (uva_slot < 0 || uva_slot >= total_ring_slots || cache_slot < 0) {
        return;
    }
    // SealKVPool reserves block 0 as padding; usable sealed IDs are 1..num_sealed_blocks-1.
    const int32_t dst_blk = 1 + (cache_slot % max(1, num_sealed_blocks - 1));
    if (dst_blk <= 0 || dst_blk >= num_sealed_blocks) {
        return;
    }

    const int32_t kv_stride = k_record_bytes + v_record_bytes;
    const uint8_t* src_page = uva_superpage_slab + static_cast<int64_t>(uva_slot) * superpage_bytes;
    uint8_t* dst_k_blk = sealed_k_layer + static_cast<int64_t>(dst_blk) * num_kv_heads * k_record_bytes;
    uint8_t* dst_v_blk = sealed_v_layer + static_cast<int64_t>(dst_blk) * num_kv_heads * v_record_bytes;

    for (int32_t h = 0; h < num_kv_heads; ++h) {
        const uint8_t* src_k = src_page + static_cast<int64_t>(h) * kv_stride;
        const uint8_t* src_v = src_k + k_record_bytes;
        uint8_t* dst_k = dst_k_blk + static_cast<int64_t>(h) * k_record_bytes;
        uint8_t* dst_v = dst_v_blk + static_cast<int64_t>(h) * v_record_bytes;

        const int32_t k_vec = k_record_bytes >> 4;
        for (int32_t i = threadIdx.x; i < k_vec; i += blockDim.x) {
            reinterpret_cast<uint4*>(dst_k)[i] = reinterpret_cast<const uint4*>(src_k)[i];
        }
        for (int32_t i = (k_vec << 4) + threadIdx.x; i < k_record_bytes; i += blockDim.x) {
            dst_k[i] = src_k[i];
        }

        const int32_t v_vec = v_record_bytes >> 4;
        for (int32_t i = threadIdx.x; i < v_vec; i += blockDim.x) {
            reinterpret_cast<uint4*>(dst_v)[i] = reinterpret_cast<const uint4*>(src_v)[i];
        }
        for (int32_t i = (v_vec << 4) + threadIdx.x; i < v_record_bytes; i += blockDim.x) {
            dst_v[i] = src_v[i];
        }
    }
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_flashcore_query_blend_rht(
    const void* q_est_pre,
    const float* q_prev_pre,
    const float* d_gamma,
    const float* signs,
    const float* cos_sin_cache,
    const int32_t* positions,
    const int32_t* req_slots,
    float* q_rot_out,
    float* q_rope_norm_out,
    float* q_nope_norm_out,
    int32_t batch,
    int32_t idx_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t max_prev_slots,
    int32_t dtype,
    void* stream
) {
    if (batch <= 0 || idx_heads <= 0) return 0;
    if (!q_est_pre || !signs || !q_rot_out) return -1;
    dim3 grid(idx_heads, batch, 1);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (head_dim) {
        case 64:
            flashcore_query_blend_rht_kernel<64, 64, 1><<<grid, 32, 0, cu_stream>>>(
                q_est_pre, q_prev_pre, d_gamma, signs, cos_sin_cache, positions, req_slots,
                q_rot_out, q_rope_norm_out, q_nope_norm_out,
                batch, idx_heads, rotary_dim, max_prev_slots, dtype
            );
            break;
        case 128:
            flashcore_query_blend_rht_kernel<128, 128, 1><<<grid, 32, 0, cu_stream>>>(
                q_est_pre, q_prev_pre, d_gamma, signs, cos_sin_cache, positions, req_slots,
                q_rot_out, q_rope_norm_out, q_nope_norm_out,
                batch, idx_heads, rotary_dim, max_prev_slots, dtype
            );
            break;
        case 192:
            flashcore_query_blend_rht_kernel<192, 64, 3><<<grid, 32, 0, cu_stream>>>(
                q_est_pre, q_prev_pre, d_gamma, signs, cos_sin_cache, positions, req_slots,
                q_rot_out, q_rope_norm_out, q_nope_norm_out,
                batch, idx_heads, rotary_dim, max_prev_slots, dtype
            );
            break;
        case 256:
            flashcore_query_blend_rht_kernel<256, 256, 1><<<grid, 32, 0, cu_stream>>>(
                q_est_pre, q_prev_pre, d_gamma, signs, cos_sin_cache, positions, req_slots,
                q_rot_out, q_rope_norm_out, q_nope_norm_out,
                batch, idx_heads, rotary_dim, max_prev_slots, dtype
            );
            break;
        case 576:
            flashcore_query_blend_rht_kernel<576, 64, 9><<<grid, 32, 0, cu_stream>>>(
                q_est_pre, q_prev_pre, d_gamma, signs, cos_sin_cache, positions, req_slots,
                q_rot_out, q_rope_norm_out, q_nope_norm_out,
                batch, idx_heads, rotary_dim, max_prev_slots, dtype
            );
            break;
        default:
            return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

AYAKA_API int32_t ayaka_flashcore_emit_read_cmd(
    const int32_t* selected_logical,
    const int32_t* selected_counts,
    const int32_t* index_block_table,
    const int32_t* hbm_block_table,
    const uint8_t* is_resident,
    const uint64_t* d_index_to_arena_off,
    uint64_t cmd_dev_addr,
    int32_t* cand_logical_out,
    int32_t* cand_index_ids_out,
    int32_t* cand_phys_or_slot_out,
    uint8_t* cand_is_uva_out,
    int32_t* cand_counts_out,
    int32_t* d_issued_misses_out,
    int32_t batch,
    int32_t capacity,
    int32_t width,
    int32_t pool_blocks,
    int32_t max_cands,
    int32_t bank_slot_base,
    int32_t bank_slot_cap,
    uint32_t superpage_bytes,
    void* stream
) {
    if (batch <= 0) return 0;
    if (!selected_logical || !selected_counts || !index_block_table || !hbm_block_table ||
        cmd_dev_addr == 0ULL || !cand_logical_out || !cand_index_ids_out ||
        !cand_phys_or_slot_out || !cand_is_uva_out || !cand_counts_out) {
        return -1;
    }
    if (capacity > kEmitMaxSelected) return -2;
    flashcore_emit_read_cmd_kernel<<<1, kEmitThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        selected_logical, selected_counts, index_block_table, hbm_block_table,
        is_resident, d_index_to_arena_off,
        reinterpret_cast<AyakaLayerReadCmd*>(static_cast<uintptr_t>(cmd_dev_addr)),
        cand_logical_out, cand_index_ids_out, cand_phys_or_slot_out, cand_is_uva_out,
        cand_counts_out, d_issued_misses_out,
        batch, capacity, width, pool_blocks, max_cands,
        bank_slot_base, bank_slot_cap, superpage_bytes
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

AYAKA_API int32_t ayaka_flashcore_update_controllers(
    const void* q_real_pre,
    const void* q_est_pre,
    float* q_prev_pre,
    const int32_t* req_slots,
    float* d_gamma,
    float* d_alpha,
    float* d_integral,
    int32_t* d_issued_misses,
    int32_t* d_survived,
    int64_t* d_reselect_swaps_total,
    int32_t batch,
    int32_t row_elems,
    int32_t max_prev_slots,
    int32_t dtype_real,
    int32_t dtype_est,
    float target_misses,
    float tau_max,
    void* stream
) {
    flashcore_update_controllers_kernel<<<1, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        q_real_pre, q_est_pre, q_prev_pre, req_slots,
        d_gamma, d_alpha, d_integral, d_issued_misses, d_survived, d_reselect_swaps_total,
        batch, row_elems, max_prev_slots, dtype_real, dtype_est, target_misses, tau_max
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

AYAKA_API int32_t ayaka_flashcore_promote_uva_slots(
    const uint8_t* uva_superpage_slab,
    const int32_t* promo_uva_slots,
    const int32_t* admit_hbm_slots,
    const int32_t* promo_counts,
    uint8_t* sealed_k_layer,
    uint8_t* sealed_v_layer,
    int32_t batch,
    int32_t max_promos,
    int32_t num_sealed_blocks,
    int32_t num_kv_heads,
    int32_t k_record_bytes,
    int32_t v_record_bytes,
    int32_t superpage_bytes,
    int32_t total_ring_slots,
    void* stream
) {
    if (batch <= 0 || max_promos <= 0) return 0;
    if (!uva_superpage_slab || !promo_uva_slots || !admit_hbm_slots || !promo_counts ||
        !sealed_k_layer || !sealed_v_layer) {
        return -1;
    }
    dim3 grid(max_promos, batch, 1);
    flashcore_promote_uva_slots_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        uva_superpage_slab, promo_uva_slots, admit_hbm_slots, promo_counts,
        sealed_k_layer, sealed_v_layer, batch, max_promos, num_sealed_blocks,
        num_kv_heads, k_record_bytes, v_record_bytes, superpage_bytes, total_ring_slots
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

__global__ void flashcore_guard_io_error_kernel(
    uint64_t doorbell_error_dev_ptr,
    int32_t* __restrict__ cold_counts,
    int32_t* __restrict__ promo_counts,
    int32_t batch
) {
    const volatile uint32_t* err_ptr =
        reinterpret_cast<const volatile uint32_t*>(static_cast<uintptr_t>(doorbell_error_dev_ptr));
    if (*err_ptr == 0u) {
        return;
    }
    const int32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < batch) {
        if (cold_counts != nullptr) {
            cold_counts[b] = 0;
        }
        if (promo_counts != nullptr) {
            promo_counts[b] = 0;
        }
    }
}

AYAKA_API int32_t ayaka_flashcore_guard_io_error(
    uint64_t doorbell_error_dev_ptr,
    int32_t* cold_counts,
    int32_t* promo_counts,
    int32_t batch,
    void* stream
) {
    if (batch <= 0) return 0;
    if (doorbell_error_dev_ptr == 0ull || (!cold_counts && !promo_counts)) {
        return -1;
    }
    const int32_t threads = 32;
    const int32_t blocks = (batch + threads - 1) / threads;
    flashcore_guard_io_error_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        doorbell_error_dev_ptr, cold_counts, promo_counts, batch
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // extern "C"
