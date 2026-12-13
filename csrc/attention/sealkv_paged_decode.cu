#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"
#include "ayaka_sealkv.cuh"

namespace {

using namespace ayaka::sealkv;

constexpr int kDecodeWarps = 4;
constexpr int kDecodeThreads = kDecodeWarps * 32;

// Decode R elements of a single chunk directly from packed 4-bit codes with coalesced loads.
template <int BLOCK_W, int R>
__device__ __forceinline__ void load_lm4_chunk(
    const uint8_t* __restrict__ row_codes,
    const float* __restrict__ smem_lm4,
    int c,
    int lane,
    float (&z)[R]
) {
    if constexpr (R == 2) {
        uint8_t p = row_codes[c * (BLOCK_W / 2) + lane];
        z[0] = smem_lm4[p & 0x0Fu];
        z[1] = smem_lm4[(p >> 4) & 0x0Fu];
    } else if constexpr (R == 4) {
        uint16_t p = reinterpret_cast<const uint16_t*>(row_codes + c * (BLOCK_W / 2))[lane];
        z[0] = smem_lm4[p & 0x0Fu];
        z[1] = smem_lm4[(p >> 4) & 0x0Fu];
        z[2] = smem_lm4[(p >> 8) & 0x0Fu];
        z[3] = smem_lm4[(p >> 12) & 0x0Fu];
    } else {
        uint32_t p = reinterpret_cast<const uint32_t*>(row_codes + c * (BLOCK_W / 2))[lane];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            z[j] = smem_lm4[(p >> (j * 4)) & 0x0Fu];
        }
    }
}

// Decode R elements of a single chunk directly from packed 2-bit codes with coalesced loads.
template <int BLOCK_W, int R>
__device__ __forceinline__ void load_lm2_chunk(
    const uint8_t* __restrict__ row_codes,
    const float* __restrict__ smem_lm2,
    int c,
    int lane,
    float (&z)[R]
) {
    if constexpr (R == 2) {
        uint8_t p = row_codes[c * (BLOCK_W / 4) + (lane >> 1)];
        int shift = (lane & 1) * 4;
        z[0] = smem_lm2[(p >> shift) & 0x03u];
        z[1] = smem_lm2[(p >> (shift + 2)) & 0x03u];
    } else if constexpr (R == 4) {
        uint8_t p = row_codes[c * (BLOCK_W / 4) + lane];
        z[0] = smem_lm2[p & 0x03u];
        z[1] = smem_lm2[(p >> 2) & 0x03u];
        z[2] = smem_lm2[(p >> 4) & 0x03u];
        z[3] = smem_lm2[(p >> 6) & 0x03u];
    } else {
        uint16_t p = reinterpret_cast<const uint16_t*>(row_codes + c * (BLOCK_W / 4))[lane];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            z[j] = smem_lm2[(p >> (j * 2)) & 0x03u];
        }
    }
}

// Load INT4 offset-binary mean chunk (scaled by m_hat) with coalesced loads.
template <int BLOCK_W, int R>
__device__ __forceinline__ void load_mean_chunk(
    const uint8_t* __restrict__ mean_codes,
    float m_hat,
    int c,
    int lane,
    float (&mu)[R]
) {
    if constexpr (R == 2) {
        uint8_t p = mean_codes[c * (BLOCK_W / 2) + lane];
        mu[0] = m_hat * static_cast<float>(static_cast<int>(p & 0x0Fu) - 8);
        mu[1] = m_hat * static_cast<float>(static_cast<int>((p >> 4) & 0x0Fu) - 8);
    } else if constexpr (R == 4) {
        uint16_t p = reinterpret_cast<const uint16_t*>(mean_codes + c * (BLOCK_W / 2))[lane];
        mu[0] = m_hat * static_cast<float>(static_cast<int>(p & 0x0Fu) - 8);
        mu[1] = m_hat * static_cast<float>(static_cast<int>((p >> 4) & 0x0Fu) - 8);
        mu[2] = m_hat * static_cast<float>(static_cast<int>((p >> 8) & 0x0Fu) - 8);
        mu[3] = m_hat * static_cast<float>(static_cast<int>((p >> 12) & 0x0Fu) - 8);
    } else {
        uint32_t p = reinterpret_cast<const uint32_t*>(mean_codes + c * (BLOCK_W / 2))[lane];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            mu[j] = m_hat * static_cast<float>(static_cast<int>((p >> (j * 4)) & 0x0Fu) - 8);
        }
    }
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int K_BITS, int V_BITS, int G_TILE, bool WRITE_FINAL>
__global__ void sealkv_paged_decode_stage1_kernel(
    const void* __restrict__ q,
    const void* __restrict__ raw_k,
    const void* __restrict__ raw_v,
    const uint8_t* __restrict__ sealed_k,
    const uint8_t* __restrict__ sealed_v,
    const float* __restrict__ signs,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ kv_lengths,
    const float* __restrict__ sinks,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    void* __restrict__ out,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t raw_layout,
    int32_t dtype,
    float scale,
    int32_t window_size
) {
    constexpr int R = BLOCK_W / 32;
    const float inv_sqrt_block = rsqrtf(static_cast<float>(BLOCK_W));
    const int32_t k_blk_bytes = block_total_bytes(HEAD_DIM, K_BITS);
    const int32_t k_scales_off = block_scales_offset(HEAD_DIM, K_BITS);
    const int32_t k_mean_codes_off = block_mean_codes_offset(HEAD_DIM, K_BITS);
    const int32_t k_mean_scale_off = block_mean_scale_offset(HEAD_DIM, K_BITS);
    const int32_t k_row_bytes = (HEAD_DIM * K_BITS) >> 3;

    const int32_t v_blk_bytes = block_total_bytes(HEAD_DIM, V_BITS);
    const int32_t v_scales_off = block_scales_offset(HEAD_DIM, V_BITS);
    const int32_t v_mean_codes_off = block_mean_codes_offset(HEAD_DIM, V_BITS);
    const int32_t v_mean_scale_off = block_mean_scale_offset(HEAD_DIM, V_BITS);
    const int32_t v_row_bytes = (HEAD_DIM * V_BITS) >> 3;

    int h_base = blockIdx.x * G_TILE;
    int b = blockIdx.y;
    int split_id = blockIdx.z;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int kv_len = kv_lengths[b];
    if (kv_len <= 0) {
        if constexpr (WRITE_FINAL) {
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                int64_t out_base = (static_cast<int64_t>(b) * num_heads + (h_base + g)) * HEAD_DIM;
                for (int d = tid; d < HEAD_DIM; d += kDecodeThreads) {
                    ayaka::store_from_f32(out, out_base + d, 0.0f, dtype);
                }
            }
        } else {
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                int64_t p_idx = (static_cast<int64_t>(b) * num_heads + (h_base + g)) * num_splits + split_id;
                if (tid == 0) {
                    partial_m[p_idx] = -FLT_MAX;
                    partial_l[p_idx] = 0.0f;
                }
                float* po = partial_o + p_idx * HEAD_DIM;
                for (int d = tid; d < HEAD_DIM; d += kDecodeThreads) {
                    po[d] = 0.0f;
                }
            }
        }
        return;
    }

    // 80-byte zero-bank-conflict SMEM Lloyd-Max LUTs (banks 0..15 / 0..3 -> 0 bank conflicts on ALL SMs).
    __shared__ float smem_lm4[16];
    __shared__ float smem_lm2[4];
    if constexpr (K_BITS == 4 || V_BITS == 4) {
        if (tid < 16) {
            smem_lm4[tid] = kLloydMax4[tid];
        }
    }
    if constexpr (K_BITS == 2 || V_BITS == 2) {
        if (tid < 4) {
            smem_lm2[tid] = kLloydMax2[tid];
        }
    }
    // Stage block scores in SMEM to prevent register spills across G_TILE query heads.
    __shared__ float smem_scores[kDecodeWarps][G_TILE][kBlockSize];
    __syncthreads();

    int win_start = (window_size > 0 && kv_len > window_size) ? (kv_len - window_size) : 0;
    int first_blk = win_start / kBlockSize;
    int last_blk = (kv_len - 1) / kBlockSize;
    int active_blks = last_blk - first_blk + 1;
    int blks_per_split = (active_blks + num_splits - 1) / num_splits;
    int blk_start = first_blk + split_id * blks_per_split;
    int blk_end = blk_start + blks_per_split;
    if (blk_end > last_blk + 1) {
        blk_end = last_blk + 1;
    }

    int group_size = num_heads / num_kv_heads;
    int kv_h = h_base / group_size;

    // Load G_TILE query heads ONCE into the unified rotated frame (eliminates q_raw & o_raw completely!).
    float q_rot[G_TILE][CHUNKS][R];
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        int64_t q_base = (static_cast<int64_t>(b) * num_heads + (h_base + g)) * HEAD_DIM;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            int chunk_off = c * BLOCK_W + lane * R;
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                int col = chunk_off + j;
                q_rot[g][c][j] = ayaka::load_as_f32(q, q_base + col, dtype) * scale * signs[col];
            }
            fwht_warp_block<R>(q_rot[g][c], lane);
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                q_rot[g][c][j] *= inv_sqrt_block;
            }
        }
    }

    float m_w[G_TILE];
    float l_w[G_TILE];
    float o_rot[G_TILE][CHUNKS][R];
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        m_w[g] = -FLT_MAX;
        l_w[g] = 0.0f;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                o_rot[g][c][j] = 0.0f;
            }
        }
    }

    const int32_t* req_blocks = block_table + static_cast<int64_t>(b) * max_blocks;

    // Each warp steps across logical 16-token blocks, sharing every KV load across G_TILE query heads!
    for (int blk_idx = blk_start + warp_id; blk_idx < blk_end; blk_idx += kDecodeWarps) {
        int32_t entry = req_blocks[blk_idx];
        if (entry == 0) {
            continue;
        }
        int blk_tok_base = blk_idx * kBlockSize;
        int tok_lo = (win_start > blk_tok_base) ? (win_start - blk_tok_base) : 0;
        int tok_hi = kv_len - blk_tok_base;
        if (tok_hi > kBlockSize) {
            tok_hi = kBlockSize;
        }
        if (tok_lo >= tok_hi) {
            continue;
        }

        float m_blk[G_TILE];
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            m_blk[g] = -FLT_MAX;
        }

        if (entry < 0) {
            // === HOT PATH: Sealed BMS + RHT compressed block ===
            int64_t phys_sealed = static_cast<int64_t>(-entry);
            const uint8_t* k_rec = sealed_k + (phys_sealed * num_kv_heads + kv_h) * k_blk_bytes;
            const uint8_t* v_rec = sealed_v + (phys_sealed * num_kv_heads + kv_h) * v_blk_bytes;

            // 1. Amortized key-mean inner product q'_g . mu_hat_k computed ONCE per 16 tokens for all G_TILE heads.
            float mk_hat = __half2float(*reinterpret_cast<const __half*>(k_rec + k_mean_scale_off));
            float q_dot_muk[G_TILE];
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                q_dot_muk[g] = 0.0f;
            }
            if (mk_hat != 0.0f) {
                const uint8_t* k_mean_codes = k_rec + k_mean_codes_off;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    float mu_k[R];
                    load_mean_chunk<BLOCK_W, R>(k_mean_codes, mk_hat, c, lane, mu_k);
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        #pragma unroll
                        for (int j = 0; j < R; ++j) {
                            q_dot_muk[g] += q_rot[g][c][j] * mu_k[j];
                        }
                    }
                }
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    q_dot_muk[g] = warp_reduce_sum(q_dot_muk[g]);
                }
            }

            // 2. Score all tokens in block: decode each K vector ONCE and dot with all G_TILE queries!
            const __half* k_scales = reinterpret_cast<const __half*>(k_rec + k_scales_off);
            #pragma unroll 1
            for (int t = tok_lo; t < tok_hi; ++t) {
                float a_k = __half2float(k_scales[t]);
                const uint8_t* row_codes = k_rec + t * k_row_bytes;
                float dots[G_TILE];
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    dots[g] = 0.0f;
                }
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    float z_k[R];
                    if constexpr (K_BITS == 4) {
                        load_lm4_chunk<BLOCK_W, R>(row_codes, smem_lm4, c, lane, z_k);
                    } else {
                        load_lm2_chunk<BLOCK_W, R>(row_codes, smem_lm2, c, lane, z_k);
                    }
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        #pragma unroll
                        for (int j = 0; j < R; ++j) {
                            dots[g] += q_rot[g][c][j] * z_k[j];
                        }
                    }
                }
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    float sc = a_k * warp_reduce_sum(dots[g]) + q_dot_muk[g];
                    if (lane == 0) {
                        smem_scores[warp_id][g][t] = sc;
                    }
                    m_blk[g] = fmaxf(m_blk[g], sc);
                }
            }
            __syncwarp();

            // 3. Single block-level online softmax rescale per head.
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                float new_m = fmaxf(m_w[g], m_blk[g]);
                float alpha = (m_w[g] == -FLT_MAX) ? 0.0f : __expf(m_w[g] - new_m);
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    #pragma unroll
                    for (int j = 0; j < R; ++j) {
                        o_rot[g][c][j] *= alpha;
                    }
                }
                l_w[g] *= alpha;
                m_w[g] = new_m;
            }

            // 4. Accumulate compressed V residuals (decoded ONCE per token for all G_TILE heads!) + rank-1 BMS V-mean.
            const __half* v_scales = reinterpret_cast<const __half*>(v_rec + v_scales_off);
            float p_blk_sum[G_TILE];
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                p_blk_sum[g] = 0.0f;
            }

            #pragma unroll 1
            for (int t = tok_lo; t < tok_hi; ++t) {
                float a_v = __half2float(v_scales[t]);
                float wa[G_TILE];
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    float w = __expf(smem_scores[warp_id][g][t] - m_w[g]);
                    p_blk_sum[g] += w;
                    wa[g] = w * a_v;
                }
                const uint8_t* row_codes = v_rec + t * v_row_bytes;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    float z_v[R];
                    if constexpr (V_BITS == 4) {
                        load_lm4_chunk<BLOCK_W, R>(row_codes, smem_lm4, c, lane, z_v);
                    } else {
                        load_lm2_chunk<BLOCK_W, R>(row_codes, smem_lm2, c, lane, z_v);
                    }
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        #pragma unroll
                        for (int j = 0; j < R; ++j) {
                            o_rot[g][c][j] += wa[g] * z_v[j];
                        }
                    }
                }
            }

            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                l_w[g] += p_blk_sum[g];
            }

            float mv_hat = __half2float(*reinterpret_cast<const __half*>(v_rec + v_mean_scale_off));
            if (mv_hat != 0.0f) {
                const uint8_t* v_mean_codes = v_rec + v_mean_codes_off;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    float mu_v[R];
                    load_mean_chunk<BLOCK_W, R>(v_mean_codes, mv_hat, c, lane, mu_v);
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        #pragma unroll
                        for (int j = 0; j < R; ++j) {
                            o_rot[g][c][j] += p_blk_sum[g] * mu_v[j];
                        }
                    }
                }
            }
        } else {
            // === COLD PATH: Raw BF16/FP16/FP32 Sink or Recent-Window block ===
            // Rotate loaded K and V ONCE into the unified rotated frame, shared across all G_TILE heads.
            int64_t phys_raw = static_cast<int64_t>(entry);
            for (int t = tok_lo; t < tok_hi; ++t) {
                int64_t kv_base = (raw_layout == AYAKA_LAYOUT_NHD)
                    ? (((phys_raw * kBlockSize + t) * num_kv_heads + kv_h) * HEAD_DIM)
                    : (((phys_raw * num_kv_heads + kv_h) * kBlockSize + t) * HEAD_DIM);
                float dots[G_TILE];
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    dots[g] = 0.0f;
                }
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    float k_rot[R];
                    int chunk_off = c * BLOCK_W + lane * R;
                    #pragma unroll
                    for (int j = 0; j < R; ++j) {
                        int col = chunk_off + j;
                        k_rot[j] = ayaka::load_as_f32(raw_k, kv_base + col, dtype) * signs[col];
                    }
                    fwht_warp_block<R>(k_rot, lane);
                    #pragma unroll
                    for (int j = 0; j < R; ++j) {
                        k_rot[j] *= inv_sqrt_block;
                    }
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        #pragma unroll
                        for (int j = 0; j < R; ++j) {
                            dots[g] += q_rot[g][c][j] * k_rot[j];
                        }
                    }
                }
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    float sc = warp_reduce_sum(dots[g]);
                    if (lane == 0) {
                        smem_scores[warp_id][g][t] = sc;
                    }
                    m_blk[g] = fmaxf(m_blk[g], sc);
                }
            }
            __syncwarp();

            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                float new_m = fmaxf(m_w[g], m_blk[g]);
                float alpha = (m_w[g] == -FLT_MAX) ? 0.0f : __expf(m_w[g] - new_m);
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    #pragma unroll
                    for (int j = 0; j < R; ++j) {
                        o_rot[g][c][j] *= alpha;
                    }
                }
                l_w[g] *= alpha;
                m_w[g] = new_m;
            }

            for (int t = tok_lo; t < tok_hi; ++t) {
                int64_t kv_base = (raw_layout == AYAKA_LAYOUT_NHD)
                    ? (((phys_raw * kBlockSize + t) * num_kv_heads + kv_h) * HEAD_DIM)
                    : (((phys_raw * num_kv_heads + kv_h) * kBlockSize + t) * HEAD_DIM);
                float ws[G_TILE];
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    float w = __expf(smem_scores[warp_id][g][t] - m_w[g]);
                    ws[g] = w;
                    l_w[g] += w;
                }
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    float v_rot[R];
                    int chunk_off = c * BLOCK_W + lane * R;
                    #pragma unroll
                    for (int j = 0; j < R; ++j) {
                        int col = chunk_off + j;
                        v_rot[j] = ayaka::load_as_f32(raw_v, kv_base + col, dtype) * signs[col];
                    }
                    fwht_warp_block<R>(v_rot, lane);
                    #pragma unroll
                    for (int j = 0; j < R; ++j) {
                        v_rot[j] *= inv_sqrt_block;
                    }
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        #pragma unroll
                        for (int j = 0; j < R; ++j) {
                            o_rot[g][c][j] += ws[g] * v_rot[j];
                        }
                    }
                }
            }
        }
    }

    // Apply ONE inverse RHT per head and reduce across the 4 warps reusing a single small smem_o[4][HEAD_DIM].
    __shared__ float smem_m[kDecodeWarps];
    __shared__ float smem_l[kDecodeWarps];
    __shared__ float smem_o[kDecodeWarps][HEAD_DIM];
    __shared__ float smem_m_all;
    __shared__ float smem_l_all;
    __shared__ float smem_w_scale[kDecodeWarps];

    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        int h = h_base + g;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            fwht_warp_block<R>(o_rot[g][c], lane);
            int chunk_off = c * BLOCK_W + lane * R;
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                int col = chunk_off + j;
                smem_o[warp_id][col] = (o_rot[g][c][j] * inv_sqrt_block) * signs[col];
            }
        }
        if (lane == 0) {
            smem_m[warp_id] = m_w[g];
            smem_l[warp_id] = l_w[g];
        }
        __syncthreads();

        if (tid == 0) {
            float m_all = -FLT_MAX;
            #pragma unroll
            for (int w = 0; w < kDecodeWarps; ++w) {
                m_all = fmaxf(m_all, smem_m[w]);
            }
            if constexpr (WRITE_FINAL) {
                if (sinks != nullptr) {
                    m_all = fmaxf(m_all, sinks[h]);
                }
            }
            float l_all = 0.0f;
            #pragma unroll
            for (int w = 0; w < kDecodeWarps; ++w) {
                float sc = (smem_l[w] > 0.0f && m_all > -FLT_MAX) ? __expf(smem_m[w] - m_all) : 0.0f;
                smem_w_scale[w] = sc;
                l_all += smem_l[w] * sc;
            }
            if constexpr (WRITE_FINAL) {
                if (sinks != nullptr && m_all > -FLT_MAX) {
                    l_all += __expf(sinks[h] - m_all);
                }
            }
            smem_m_all = m_all;
            smem_l_all = l_all;
        }
        __syncthreads();

        if constexpr (WRITE_FINAL) {
            float inv_l = (smem_l_all > 0.0f) ? (1.0f / smem_l_all) : 0.0f;
            int64_t out_base = (static_cast<int64_t>(b) * num_heads + h) * HEAD_DIM;
            for (int d = tid; d < HEAD_DIM; d += kDecodeThreads) {
                float acc = 0.0f;
                #pragma unroll
                for (int w = 0; w < kDecodeWarps; ++w) {
                    acc += smem_o[w][d] * smem_w_scale[w];
                }
                ayaka::store_from_f32(out, out_base + d, acc * inv_l, dtype);
            }
        } else {
            int64_t p_idx = (static_cast<int64_t>(b) * num_heads + h) * num_splits + split_id;
            if (tid == 0) {
                partial_m[p_idx] = smem_m_all;
                partial_l[p_idx] = smem_l_all;
            }
            float* po = partial_o + p_idx * HEAD_DIM;
            for (int d = tid; d < HEAD_DIM; d += kDecodeThreads) {
                float acc = 0.0f;
                #pragma unroll
                for (int w = 0; w < kDecodeWarps; ++w) {
                    acc += smem_o[w][d] * smem_w_scale[w];
                }
                po[d] = acc;
            }
        }
        if constexpr (G_TILE > 1) {
            __syncthreads();
        }
    }
}

__global__ void sealkv_decode_splitkv_reduce_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const int32_t* __restrict__ kv_lengths,
    const float* __restrict__ sinks,
    void* __restrict__ out,
    int32_t num_heads,
    int32_t head_dim,
    int32_t num_splits,
    int32_t dtype
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int64_t out_base = (static_cast<int64_t>(b) * num_heads + h) * head_dim;

    if (kv_lengths[b] <= 0) {
        for (int d = tid; d < head_dim; d += blockDim.x) {
            ayaka::store_from_f32(out, out_base + d, 0.0f, dtype);
        }
        return;
    }

    int64_t base_split = (static_cast<int64_t>(b) * num_heads + h) * num_splits;

    __shared__ float m_global;
    __shared__ float l_global;
    if (tid == 0) {
        float mg = -FLT_MAX;
        for (int s = 0; s < num_splits; ++s) {
            if (partial_l[base_split + s] > 0.0f) {
                mg = fmaxf(mg, partial_m[base_split + s]);
            }
        }
        if (sinks != nullptr) {
            mg = fmaxf(mg, sinks[h]);
        }
        float lg = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float ls = partial_l[base_split + s];
            if (ls > 0.0f && mg > -FLT_MAX) {
                lg += ls * __expf(partial_m[base_split + s] - mg);
            }
        }
        if (sinks != nullptr && mg > -FLT_MAX) {
            lg += __expf(sinks[h] - mg);
        }
        m_global = mg;
        l_global = lg;
    }
    __syncthreads();

    float mg = m_global;
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float ls = partial_l[base_split + s];
            if (ls > 0.0f && mg > -FLT_MAX) {
                float sc = __expf(partial_m[base_split + s] - mg);
                acc += partial_o[(base_split + s) * head_dim + d] * sc;
            }
        }
        ayaka::store_from_f32(out, out_base + d, acc * inv_l, dtype);
    }
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int K_BITS, int V_BITS, int G_TILE>
void launch_sealkv_splitkv(
    const void* q,
    const void* raw_k,
    const void* raw_v,
    const uint8_t* sealed_k,
    const uint8_t* sealed_v,
    const float* signs,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const float* sinks,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t raw_layout,
    int32_t dtype,
    float scale,
    int32_t window_size,
    cudaStream_t cu_stream
) {
    dim3 grid(num_heads / G_TILE, batch, num_splits);
    if (num_splits == 1) {
        sealkv_paged_decode_stage1_kernel<HEAD_DIM, BLOCK_W, CHUNKS, K_BITS, V_BITS, G_TILE, true>
            <<<grid, kDecodeThreads, 0, cu_stream>>>(
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, out,
                num_heads, num_kv_heads, max_blocks, 1, raw_layout, dtype, scale, window_size
            );
    } else {
        sealkv_paged_decode_stage1_kernel<HEAD_DIM, BLOCK_W, CHUNKS, K_BITS, V_BITS, G_TILE, false>
            <<<grid, kDecodeThreads, 0, cu_stream>>>(
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, out,
                num_heads, num_kv_heads, max_blocks, num_splits, raw_layout, dtype, scale, window_size
            );
        dim3 rgrid(num_heads, batch, 1);
        int rthreads = (HEAD_DIM < 256) ? HEAD_DIM : 256;
        sealkv_decode_splitkv_reduce_kernel<<<rgrid, rthreads, 0, cu_stream>>>(
            partial_o, partial_m, partial_l, kv_lengths, sinks, out,
            num_heads, HEAD_DIM, num_splits, dtype
        );
    }
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int K_BITS, int V_BITS>
void dispatch_gtile(
    const void* q,
    const void* raw_k,
    const void* raw_v,
    const uint8_t* sealed_k,
    const uint8_t* sealed_v,
    const float* signs,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const float* sinks,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t raw_layout,
    int32_t dtype,
    float scale,
    int32_t window_size,
    cudaStream_t cu_stream
) {
    int32_t group_size = num_heads / num_kv_heads;
    if constexpr (HEAD_DIM <= 128) {
        if ((group_size % 4) == 0) {
            launch_sealkv_splitkv<HEAD_DIM, BLOCK_W, CHUNKS, K_BITS, V_BITS, 4>(
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, out, batch, num_heads, num_kv_heads,
                max_blocks, num_splits, raw_layout, dtype, scale, window_size, cu_stream
            );
            return;
        }
    }
    if ((group_size % 2) == 0) {
        launch_sealkv_splitkv<HEAD_DIM, BLOCK_W, CHUNKS, K_BITS, V_BITS, 2>(
            q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
            partial_o, partial_m, partial_l, out, batch, num_heads, num_kv_heads,
            max_blocks, num_splits, raw_layout, dtype, scale, window_size, cu_stream
        );
        return;
    }
    launch_sealkv_splitkv<HEAD_DIM, BLOCK_W, CHUNKS, K_BITS, V_BITS, 1>(
        q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
        partial_o, partial_m, partial_l, out, batch, num_heads, num_kv_heads,
        max_blocks, num_splits, raw_layout, dtype, scale, window_size, cu_stream
    );
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS>
int32_t dispatch_bits(
    const void* q,
    const void* raw_k,
    const void* raw_v,
    const uint8_t* sealed_k,
    const uint8_t* sealed_v,
    const float* signs,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const float* sinks,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t raw_layout,
    int32_t dtype,
    int32_t k_bits,
    int32_t v_bits,
    float scale,
    int32_t window_size,
    cudaStream_t cu_stream
) {
    if (k_bits == 4 && v_bits == 4) {
        dispatch_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 4, 4>(
            q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
            partial_o, partial_m, partial_l, out, batch, num_heads, num_kv_heads,
            max_blocks, num_splits, raw_layout, dtype, scale, window_size, cu_stream
        );
        return 0;
    }
    if (k_bits == 4 && v_bits == 2) {
        dispatch_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 4, 2>(
            q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
            partial_o, partial_m, partial_l, out, batch, num_heads, num_kv_heads,
            max_blocks, num_splits, raw_layout, dtype, scale, window_size, cu_stream
        );
        return 0;
    }
    if (k_bits == 2 && v_bits == 2) {
        dispatch_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 2, 2>(
            q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
            partial_o, partial_m, partial_l, out, batch, num_heads, num_kv_heads,
            max_blocks, num_splits, raw_layout, dtype, scale, window_size, cu_stream
        );
        return 0;
    }
    return -2;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_sealkv_paged_decode_splitkv(
    const void* q,
    const void* raw_k,
    const void* raw_v,
    const uint8_t* sealed_k,
    const uint8_t* sealed_v,
    const float* signs,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const float* sinks,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t raw_layout,
    int32_t dtype,
    int32_t k_bits,
    int32_t v_bits,
    float scale,
    int32_t window_size,
    void* stream
) {
    if (batch <= 0 || num_heads <= 0) {
        return 0;
    }
    if (!q || !raw_k || !raw_v || !sealed_k || !sealed_v || !signs || !block_table || !kv_lengths || !out) {
        return -1;
    }
    if (num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0 || num_splits < 1) {
        return -2;
    }
    if (raw_layout != AYAKA_LAYOUT_NHD && raw_layout != AYAKA_LAYOUT_HND) {
        return -2;
    }
    if (num_splits > 1 && (!partial_o || !partial_m || !partial_l)) {
        return -1;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    int32_t rc = -2;
    switch (head_dim) {
        case 64:
            rc = dispatch_bits<64, 64, 1>(
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, out, batch, num_heads, num_kv_heads,
                max_blocks, num_splits, raw_layout, dtype, k_bits, v_bits, scale, window_size, cu_stream
            );
            break;
        case 128:
            rc = dispatch_bits<128, 128, 1>(
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, out, batch, num_heads, num_kv_heads,
                max_blocks, num_splits, raw_layout, dtype, k_bits, v_bits, scale, window_size, cu_stream
            );
            break;
        case 192:
            rc = dispatch_bits<192, 64, 3>(
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, out, batch, num_heads, num_kv_heads,
                max_blocks, num_splits, raw_layout, dtype, k_bits, v_bits, scale, window_size, cu_stream
            );
            break;
        case 256:
            rc = dispatch_bits<256, 256, 1>(
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, out, batch, num_heads, num_kv_heads,
                max_blocks, num_splits, raw_layout, dtype, k_bits, v_bits, scale, window_size, cu_stream
            );
            break;
        default:
            return -2;
    }
    if (rc != 0) {
        return rc;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // extern "C"
