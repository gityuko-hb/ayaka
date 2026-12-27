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

/*
 * Emit fixed-address UVA AyakaLayerReadCmd[L] and build the full candidate set
 * U_L = R_HBM U P_UVA (up to max_cands per request) for genuine In-Cache Reselection!
 *
 * Also deduplicates identical arena_off across requests in the same batch so shared prefixes
 * issue only 1 NVMe read and reuse the same ring slot.
 */
constexpr int kEmitSeenWords = 256;  // 8192 blocks = 131K tokens O(1) bitset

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
    __shared__ uint32_t s_seen[kEmitSeenWords];
    __shared__ uint64_t s_issued_offs[AYAKA_IO_MAX_MISSES_PER_CMD];
    __shared__ uint32_t s_issued_slots[AYAKA_IO_MAX_MISSES_PER_CMD];
    __shared__ uint32_t s_misses;
    __shared__ int32_t s_c_cnt;

    if (tid == 0) {
        s_misses = 0u;
    }
    __syncthreads();

    const uint32_t max_misses = min(
        static_cast<uint32_t>(bank_slot_cap), AYAKA_IO_MAX_MISSES_PER_CMD
    );

    for (int32_t b = 0; b < batch; ++b) {
        // Clear O(1) logical-block bitset in parallel
        for (int i = tid; i < kEmitSeenWords; i += blockDim.x) {
            s_seen[i] = 0u;
        }
        if (tid == 0) {
            s_c_cnt = 0;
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

        // Pass 1 (tid == 0): emit deterministic misses + selected HBM hits, deduplicating
        // identical arena_off across requests in the same batch (shared prefix optimization).
        if (tid == 0) {
            int32_t c_cnt = 0;
            uint32_t misses = s_misses;
            for (int32_t i = 0; i < n_sel; ++i) {
                int32_t log_id = sel_row[i];
                if (log_id < 0 || log_id >= width) {
                    continue;
                }
                if (log_id < kEmitSeenWords * 32) {
                    uint32_t w = static_cast<uint32_t>(log_id) >> 5;
                    uint32_t bit = 1u << (log_id & 31);
                    if (s_seen[w] & bit) {
                        continue;
                    }
                    s_seen[w] |= bit;
                }
                int32_t idx_entry = idx_row[log_id];
                if (idx_entry >= 0) {
                    continue;  // raw Sink/Window or padding; stays in HBM
                }
                int32_t index_id = -idx_entry;
                if (index_id <= 0 || index_id >= pool_blocks) {
                    continue;
                }
                int32_t hbm_entry = hbm_row[log_id];
                bool in_hbm = (hbm_entry < 0) && (res_row == nullptr || res_row[log_id] != 0u);
                if (in_hbm) {
                    if (c_cnt < max_cands) {
                        c_log[c_cnt] = log_id;
                        c_idx[c_cnt] = index_id;
                        c_pos[c_cnt] = hbm_entry;
                        c_uva[c_cnt] = 0u;
                        ++c_cnt;
                    }
                } else if (d_index_to_arena_off != nullptr) {
                    uint64_t arena_off = d_index_to_arena_off[index_id];
                    if (arena_off != UINT64_MAX) {
                        // Check if an earlier request in this batch already queued this arena_off
                        int32_t existing_slot = -1;
                        for (uint32_t m = 0; m < misses; ++m) {
                            if (s_issued_offs[m] == arena_off) {
                                existing_slot = static_cast<int32_t>(s_issued_slots[m]);
                                break;
                            }
                        }
                        if (existing_slot >= 0) {
                            if (c_cnt < max_cands) {
                                c_log[c_cnt] = log_id;
                                c_idx[c_cnt] = index_id;
                                c_pos[c_cnt] = existing_slot;
                                c_uva[c_cnt] = 1u;
                                ++c_cnt;
                            }
                        } else if (misses < max_misses) {
                            uint32_t ring_slot = static_cast<uint32_t>(bank_slot_base) + misses;
                            cmd_dev->arena_offsets[misses] = arena_off;
                            cmd_dev->ring_slot_ids[misses] = ring_slot;
                            s_issued_offs[misses] = arena_off;
                            s_issued_slots[misses] = ring_slot;
                            ++misses;
                            if (c_cnt < max_cands) {
                                c_log[c_cnt] = log_id;
                                c_idx[c_cnt] = index_id;
                                c_pos[c_cnt] = static_cast<int32_t>(ring_slot);
                                c_uva[c_cnt] = 1u;
                                ++c_cnt;
                            }
                        }
                    }
                }
            }
            s_c_cnt = c_cnt;
            s_misses = misses;
        }
        __syncthreads();

        // Pass 2 (parallel across 128 threads): append additional HBM-resident sealed blocks
        // (R_HBM \ TopK_{L-d}) up to max_cands so In-Cache Reselection at Layer L genuinely
        // evaluates U_L = R_HBM U P_UVA with real q_L and alpha=0!
        if (s_c_cnt < max_cands) {
            for (int32_t log_id = tid; log_id < width; log_id += blockDim.x) {
                if (s_c_cnt >= max_cands) {
                    break;
                }
                int32_t idx_entry = idx_row[log_id];
                if (idx_entry >= 0) {
                    continue;
                }
                int32_t hbm_entry = hbm_row[log_id];
                if (hbm_entry >= 0 || (res_row != nullptr && res_row[log_id] == 0u)) {
                    continue;
                }
                int32_t index_id = -idx_entry;
                if (index_id <= 0 || index_id >= pool_blocks) {
                    continue;
                }
                bool already_seen = false;
                if (log_id < kEmitSeenWords * 32) {
                    already_seen = ((s_seen[log_id >> 5] >> (log_id & 31)) & 1u) != 0u;
                } else {
                    for (int32_t k = 0; k < n_sel; ++k) {
                        if (sel_row[k] == log_id) {
                            already_seen = true;
                            break;
                        }
                    }
                }
                if (already_seen) {
                    continue;
                }
                int32_t dst = atomicAdd(&s_c_cnt, 1);
                if (dst < max_cands) {
                    c_log[dst] = log_id;
                    c_idx[dst] = index_id;
                    c_pos[dst] = hbm_entry;
                    c_uva[dst] = 0u;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            cand_counts_out[b] = min(s_c_cnt, max_cands);
        }
        __syncthreads();
    }

    if (tid == 0) {
        cmd_dev->miss_count = s_misses;
        cmd_dev->superpage_bytes = superpage_bytes;
        if (d_issued_misses_out != nullptr) {
            *d_issued_misses_out = static_cast<int32_t>(s_misses);
        }
        // Ensure all cmd fields are globally visible to host NativeIoDaemon before doorbell write!
        __threadfence_system();
    }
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
    flashcore_emit_read_cmd_kernel<<<1, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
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

}  // extern "C"
