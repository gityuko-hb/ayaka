#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"
#include "ayaka_sealkv.cuh"
#include "ayaka_pairs.cuh"
#include "paged_ragged_tile.cuh"

namespace {

using namespace ayaka::sealkv;

constexpr int kRaggedWarps = 4;
constexpr int kRaggedThreads = kRaggedWarps * 32;

template <int BLOCK_W, int R>
__device__ __forceinline__ void load_lm4_chunk_r(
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

template <int BLOCK_W, int R>
__device__ __forceinline__ void load_lm2_chunk_r(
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

template <int BLOCK_W, int R>
__device__ __forceinline__ void load_mean_chunk_r(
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

// Fused ragged PagedAttention for PREFILL, VERIFY, and MIXED steps over mixed Raw + Sealed VRAM blocks.
// Allows attending directly over prefix-cached sealed BMS blocks without ever unsealing them!
template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int KFormat, int VFormat, int G_TILE>
__global__ void sealkv_paged_ragged_kernel(
    const void* __restrict__ q,
    const void* __restrict__ raw_k,
    const void* __restrict__ raw_v,
    const uint8_t* __restrict__ sealed_k,
    const uint8_t* __restrict__ sealed_v,
    const float* __restrict__ signs,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ kv_lengths,
    const int32_t* __restrict__ request_of_row,
    const int32_t* __restrict__ row_positions,
    const float* __restrict__ sinks,
    void* __restrict__ out,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t max_blocks,
    int32_t raw_layout,
    int32_t dtype,
    float scale,
    int32_t window_size
) {
    constexpr int K_BITS = KFormat % 100;
    constexpr int V_BITS = VFormat % 100;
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
    int row = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    const uint32_t pair_k = octant32[lane];
    const uint32_t pair_v = free16[lane & 15];

    int req = request_of_row[row];
    int kv_len = kv_lengths[req];
    int q_pos = row_positions[row];
    int causal_end = q_pos + 1;
    if (causal_end > kv_len) {
        causal_end = kv_len;
    }

    if (kv_len <= 0 || causal_end <= 0) {
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            int64_t out_base = (static_cast<int64_t>(row) * num_heads + (h_base + g)) * HEAD_DIM;
            for (int d = tid; d < HEAD_DIM; d += kRaggedThreads) {
                ayaka::store_from_f32(out, out_base + d, 0.0f, dtype);
            }
        }
        return;
    }

    __shared__ float smem_lm4[16];
    __shared__ float smem_lm2[4];
    if constexpr (KFormat == 4 || VFormat == 4) {
        if (tid < 16) {
            smem_lm4[tid] = kLloydMax4[tid];
        }
    }
    if constexpr (KFormat == 2 || VFormat == 2) {
        if (tid < 4) {
            smem_lm2[tid] = kLloydMax2[tid];
        }
    }
    __shared__ float smem_scores[kRaggedWarps][G_TILE][kBlockSize];
    __syncthreads();

    int win_start = (window_size > 0 && causal_end > window_size) ? (causal_end - window_size) : 0;
    int first_blk = win_start / kBlockSize;
    int last_blk = (causal_end - 1) / kBlockSize;

    int group_size = num_heads / num_kv_heads;
    int kv_h = h_base / group_size;

    float q_rot[G_TILE][CHUNKS][R];
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        int64_t q_base = (static_cast<int64_t>(row) * num_heads + (h_base + g)) * HEAD_DIM;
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

    const int32_t* req_blocks = block_table + static_cast<int64_t>(req) * max_blocks;

    for (int blk_idx = first_blk + warp_id; blk_idx <= last_blk; blk_idx += kRaggedWarps) {
        int32_t entry = req_blocks[blk_idx];
        if (entry == 0) {
            continue;
        }
        int blk_tok_base = blk_idx * kBlockSize;
        int tok_lo = (win_start > blk_tok_base) ? (win_start - blk_tok_base) : 0;
        int tok_hi = causal_end - blk_tok_base;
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
            int64_t phys_sealed = static_cast<int64_t>(-entry);
            const uint8_t* k_rec = sealed_k + (phys_sealed * num_kv_heads + kv_h) * k_blk_bytes;
            const uint8_t* v_rec = sealed_v + (phys_sealed * num_kv_heads + kv_h) * v_blk_bytes;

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
                    load_mean_chunk_r<BLOCK_W, R>(k_mean_codes, mk_hat, c, lane, mu_k);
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

            const __half* k_scales = reinterpret_cast<const __half*>(k_rec + k_scales_off);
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
                    if constexpr (KFormat >= 100) {
                        load_pairs<K_BITS>(row_codes, pair_k, c * BLOCK_W + lane * R, z_k);
                    } else if constexpr (K_BITS == 4) {
                        load_lm4_chunk_r<BLOCK_W, R>(row_codes, smem_lm4, c, lane, z_k);
                    } else {
                        load_lm2_chunk_r<BLOCK_W, R>(row_codes, smem_lm2, c, lane, z_k);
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

            const __half* v_scales = reinterpret_cast<const __half*>(v_rec + v_scales_off);
            float p_blk_sum[G_TILE];
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                p_blk_sum[g] = 0.0f;
            }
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
                    if constexpr (VFormat >= 100) {
                        load_pairs<V_BITS>(row_codes, pair_v, c * BLOCK_W + lane * R, z_v);
                    } else if constexpr (V_BITS == 4) {
                        load_lm4_chunk_r<BLOCK_W, R>(row_codes, smem_lm4, c, lane, z_v);
                    } else {
                        load_lm2_chunk_r<BLOCK_W, R>(row_codes, smem_lm2, c, lane, z_v);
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
                    load_mean_chunk_r<BLOCK_W, R>(v_mean_codes, mv_hat, c, lane, mu_v);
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

    __shared__ float smem_m[kRaggedWarps];
    __shared__ float smem_l[kRaggedWarps];
    __shared__ float smem_o[kRaggedWarps][HEAD_DIM];
    __shared__ float smem_l_all;
    __shared__ float smem_w_scale[kRaggedWarps];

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
            for (int w = 0; w < kRaggedWarps; ++w) {
                m_all = fmaxf(m_all, smem_m[w]);
            }
            if (sinks != nullptr) {
                m_all = fmaxf(m_all, sinks[h]);
            }
            float l_all = 0.0f;
            #pragma unroll
            for (int w = 0; w < kRaggedWarps; ++w) {
                float sc = (smem_l[w] > 0.0f && m_all > -FLT_MAX) ? __expf(smem_m[w] - m_all) : 0.0f;
                smem_w_scale[w] = sc;
                l_all += smem_l[w] * sc;
            }
            if (sinks != nullptr && m_all > -FLT_MAX) {
                l_all += __expf(sinks[h] - m_all);
            }
            smem_l_all = l_all;
        }
        __syncthreads();

        float inv_l = (smem_l_all > 0.0f) ? (1.0f / smem_l_all) : 0.0f;
        int64_t out_base = (static_cast<int64_t>(row) * num_heads + h) * HEAD_DIM;
        for (int d = tid; d < HEAD_DIM; d += kRaggedThreads) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < kRaggedWarps; ++w) {
                acc += smem_o[w][d] * smem_w_scale[w];
            }
            ayaka::store_from_f32(out, out_base + d, acc * inv_l, dtype);
        }
        if constexpr (G_TILE > 1) {
            __syncthreads();
        }
    }
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int K_BITS, int V_BITS>
void dispatch_ragged_gtile(
    const void* q,
    const void* raw_k,
    const void* raw_v,
    const uint8_t* sealed_k,
    const uint8_t* sealed_v,
    const float* signs,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const int32_t* request_of_row,
    const int32_t* row_positions,
    const float* sinks,
    void* out,
    int32_t total_rows,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t max_blocks,
    int32_t raw_layout,
    int32_t dtype,
    float scale,
    int32_t window_size,
    cudaStream_t cu_stream
) {
    int32_t group_size = num_heads / num_kv_heads;
    if constexpr (HEAD_DIM <= 128) {
        if ((group_size % 4) == 0) {
            dim3 grid(num_heads / 4, total_rows, 1);
            sealkv_paged_ragged_kernel<HEAD_DIM, BLOCK_W, CHUNKS, K_BITS, V_BITS, 4>
                <<<grid, kRaggedThreads, 0, cu_stream>>>(
                    q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths,
                    request_of_row, row_positions, sinks, out,
                    num_heads, num_kv_heads, max_blocks, raw_layout, dtype, scale, window_size
                );
            return;
        }
    }
    if ((group_size % 2) == 0) {
        dim3 grid(num_heads / 2, total_rows, 1);
        sealkv_paged_ragged_kernel<HEAD_DIM, BLOCK_W, CHUNKS, K_BITS, V_BITS, 2>
            <<<grid, kRaggedThreads, 0, cu_stream>>>(
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths,
                request_of_row, row_positions, sinks, out,
                num_heads, num_kv_heads, max_blocks, raw_layout, dtype, scale, window_size
            );
        return;
    }
    dim3 grid(num_heads, total_rows, 1);
    sealkv_paged_ragged_kernel<HEAD_DIM, BLOCK_W, CHUNKS, K_BITS, V_BITS, 1>
        <<<grid, kRaggedThreads, 0, cu_stream>>>(
            q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths,
            request_of_row, row_positions, sinks, out,
            num_heads, num_kv_heads, max_blocks, raw_layout, dtype, scale, window_size
        );
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS>
int32_t dispatch_ragged_bits(
    const void* q,
    const void* raw_k,
    const void* raw_v,
    const uint8_t* sealed_k,
    const uint8_t* sealed_v,
    const float* signs,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const int32_t* request_of_row,
    const int32_t* row_positions,
    const float* sinks,
    void* out,
    int32_t total_rows,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t max_blocks,
    int32_t raw_layout,
    int32_t dtype,
    int32_t k_bits,
    int32_t v_bits,
    float scale,
    int32_t window_size,
    cudaStream_t cu_stream
) {
    if (k_bits == 4 && v_bits == 4) {
        dispatch_ragged_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 4, 4>(
            q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths,
            request_of_row, row_positions, sinks, out, total_rows, num_heads,
            num_kv_heads, max_blocks, raw_layout, dtype, scale, window_size, cu_stream
        );
        return 0;
    }
    if (k_bits == 4 && v_bits == 2) {
        dispatch_ragged_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 4, 2>(
            q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths,
            request_of_row, row_positions, sinks, out, total_rows, num_heads,
            num_kv_heads, max_blocks, raw_layout, dtype, scale, window_size, cu_stream
        );
        return 0;
    }
    if (k_bits == 104 && v_bits == 102) {
        dispatch_ragged_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 104, 102>(
            q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths,
            request_of_row, row_positions, sinks, out, total_rows, num_heads,
            num_kv_heads, max_blocks, raw_layout, dtype, scale, window_size, cu_stream
        );
        return 0;
    }
    if (k_bits == 2 && v_bits == 2) {
        dispatch_ragged_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 2, 2>(
            q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths,
            request_of_row, row_positions, sinks, out, total_rows, num_heads,
            num_kv_heads, max_blocks, raw_layout, dtype, scale, window_size, cu_stream
        );
        return 0;
    }
    return -2;
}

// ---------------------------------------------------------------------------------------------------------------
// The same attention on Tensor Cores, see paged_ragged_tile.cuh.
// ---------------------------------------------------------------------------------------------------------------

template <typename Cache, int HEAD_DIM>
void launch_tiles(const ayaka::ragged::TileArgs& args, const ayaka::ragged::TilePlan& plan, cudaStream_t stream) {
    using ayaka::ragged::paged_ragged_tile_kernel;
    const dim3 grid(plan.row_tiles, plan.kv_tiles, plan.splits);
    if (plan.warps == 2) {
        paged_ragged_tile_kernel<__half, Cache, HEAD_DIM, 2><<<grid, 64, 0, stream>>>(args);
    } else {
        paged_ragged_tile_kernel<__half, Cache, HEAD_DIM, 4><<<grid, 128, 0, stream>>>(args);
    }
}

template <int K_FORMAT, int V_FORMAT>
void launch_tiles(const ayaka::ragged::TileArgs& args, const ayaka::ragged::TilePlan& plan, int head_dim, cudaStream_t stream) {
    using Cache = ayaka::ragged::SealedCache<K_FORMAT, V_FORMAT>;
    switch (head_dim) {
        case 64:
            return launch_tiles<Cache, 64>(args, plan, stream);
        case 128:
            return launch_tiles<Cache, 128>(args, plan, stream);
        case 192:
            return launch_tiles<Cache, 192>(args, plan, stream);
        default:
            return launch_tiles<Cache, 256>(args, plan, stream);
    }
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_sealkv_paged_ragged_attention(
    const void* q,
    const void* raw_k,
    const void* raw_v,
    const uint8_t* sealed_k,
    const uint8_t* sealed_v,
    const float* signs,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const int32_t* request_of_row,
    const int32_t* row_positions,
    const float* sinks,
    void* out,
    int32_t total_rows,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_blocks,
    int32_t raw_layout,
    int32_t dtype,
    int32_t k_bits,
    int32_t v_bits,
    float scale,
    int32_t window_size,
    void* stream
) {
    if (total_rows <= 0 || num_heads <= 0) {
        return 0;
    }
    if (!q || !raw_k || !raw_v || !sealed_k || !sealed_v || !signs || !block_table ||
        !kv_lengths || !request_of_row || !row_positions || !out) {
        return -1;
    }
    if (num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0) {
        return -2;
    }
    if (raw_layout != AYAKA_LAYOUT_NHD && raw_layout != AYAKA_LAYOUT_HND) {
        return -2;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    int32_t rc = -2;
    switch (head_dim) {
        case 64:
            rc = dispatch_ragged_bits<64, 64, 1>(
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths,
                request_of_row, row_positions, sinks, out, total_rows, num_heads,
                num_kv_heads, max_blocks, raw_layout, dtype, k_bits, v_bits, scale, window_size, cu_stream
            );
            break;
        case 128:
            rc = dispatch_ragged_bits<128, 128, 1>(
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths,
                request_of_row, row_positions, sinks, out, total_rows, num_heads,
                num_kv_heads, max_blocks, raw_layout, dtype, k_bits, v_bits, scale, window_size, cu_stream
            );
            break;
        case 192:
            rc = dispatch_ragged_bits<192, 64, 3>(
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths,
                request_of_row, row_positions, sinks, out, total_rows, num_heads,
                num_kv_heads, max_blocks, raw_layout, dtype, k_bits, v_bits, scale, window_size, cu_stream
            );
            break;
        case 256:
            rc = dispatch_ragged_bits<256, 256, 1>(
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths,
                request_of_row, row_positions, sinks, out, total_rows, num_heads,
                num_kv_heads, max_blocks, raw_layout, dtype, k_bits, v_bits, scale, window_size, cu_stream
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

AYAKA_API int64_t ayaka_sealkv_paged_ragged_workspace_bytes(
    int32_t total_rows,
    int32_t num_requests,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t dtype,
    int64_t* counter_bytes
) {
    if (total_rows <= 0 || !ayaka::ragged::has_tiles(num_heads, num_kv_heads, head_dim, kBlockSize, dtype)) {
        return 0;
    }
    if (counter_bytes != nullptr) {
        *counter_bytes = ayaka::ragged::split_counter_bytes();
    }
    return ayaka::ragged::workspace_bytes(
        ayaka::ragged::plan_tiles(total_rows, num_requests, num_heads, num_kv_heads, head_dim, true), head_dim);
}

AYAKA_API int32_t ayaka_sealkv_paged_ragged_attention_ex(
    const void* q,
    const void* raw_k,
    const void* raw_v,
    const uint8_t* sealed_k,
    const uint8_t* sealed_v,
    const float* signs,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const int32_t* request_of_row,
    const int32_t* row_positions,
    const float* sinks,
    void* out,
    int32_t total_rows,
    int32_t num_requests,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_blocks,
    int32_t raw_layout,
    int32_t dtype,
    int32_t k_bits,
    int32_t v_bits,
    float scale,
    int32_t window_size,
    void* workspace,
    int64_t workspace_bytes,
    void* stream
) {
    const uintptr_t addresses = reinterpret_cast<uintptr_t>(raw_k) | reinterpret_cast<uintptr_t>(raw_v) |
                                reinterpret_cast<uintptr_t>(sealed_k) | reinterpret_cast<uintptr_t>(sealed_v);
    if (total_rows <= 0 || (addresses & 15) != 0 ||
        !ayaka::ragged::has_tiles(num_heads, num_kv_heads, head_dim, kBlockSize, dtype) ||
        (raw_layout != AYAKA_LAYOUT_NHD && raw_layout != AYAKA_LAYOUT_HND)) {
        return ayaka_sealkv_paged_ragged_attention(
            q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, request_of_row, row_positions, sinks,
            out, total_rows, num_heads, num_kv_heads, head_dim, max_blocks, raw_layout, dtype, k_bits, v_bits, scale,
            window_size, stream);
    }
    if (!q || !raw_k || !raw_v || !sealed_k || !sealed_v || !signs || !block_table || !kv_lengths ||
        !request_of_row || !row_positions || !out) {
        return -1;
    }
    ayaka::ragged::TilePlan plan =
        ayaka::ragged::plan_tiles(total_rows, num_requests, num_heads, num_kv_heads, head_dim, true);
    ayaka::ragged::TileArgs args = {};
    args.q = q;
    args.k_cache = raw_k;
    args.v_cache = raw_v;
    args.sealed_k = sealed_k;
    args.sealed_v = sealed_v;
    args.signs = signs;
    args.block_table = block_table;
    args.kv_lengths = kv_lengths;
    args.request_of_row = request_of_row;
    args.row_positions = row_positions;
    args.sinks = sinks;
    args.out = out;
    args.total_rows = total_rows;
    args.num_heads = num_heads;
    args.num_kv_heads = num_kv_heads;
    args.max_blocks = max_blocks;
    args.layout = raw_layout;
    args.dtype = dtype;
    args.block_size = kBlockSize;
    args.block_shift = 4;
    args.window_size = window_size;
    args.k_factor = scale;
    args.v_factor = 1.0f;
    ayaka::ragged::apply_plan(args, plan, head_dim, workspace, workspace_bytes);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if (k_bits == 4 && v_bits == 4) {
        launch_tiles<4, 4>(args, plan, head_dim, cu_stream);
    } else if (k_bits == 4 && v_bits == 2) {
        launch_tiles<4, 2>(args, plan, head_dim, cu_stream);
    } else if (k_bits == 104 && v_bits == 102) {
        launch_tiles<104, 102>(args, plan, head_dim, cu_stream);
    } else if (k_bits == 2 && v_bits == 2) {
        launch_tiles<2, 2>(args, plan, head_dim, cu_stream);
    } else {
        return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // extern "C"
