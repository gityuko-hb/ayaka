/*
 * SealKV Tiered Fused Per-KV-Head Cold Slab Attention & Exact FP32 Partial-Softmax Merger.
 *
 * 1. ayaka_sealkv_tiered_slab_decode_partial:
 *    Streams contiguous head-major staged cold slabs [batch, Hkv, G, 8 * rec_bytes] directly
 *    from GPU staging Slab A/B (or pinned UVA host memory) into registers, decodes both v1
 *    (Lloyd-Max 4/2-bit, zero SMEM LUT) and v2 (Octant-32 / Free-16 pairs) on the fly, shares
 *    every KV load across all warps, computes attention in rotated RHT space with amortized
 *    per-block mean inner products, applies 1 inverse RHT at the end, and writes unnormalized
 *    FP32 partial triples (u, m, l). Supports arbitrary GQA ratios including Hq=28, Hkv=4!
 *
 * 2. ayaka_sealkv_tiered_merge_partials:
 *    Merges arbitrary FP32 (u, m, l) partials (Hot BF16 + Cold Slab(s) + Tail + Fallback)
 *    plus optional per-head sinks into the final compute-dtype output in one launch.
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_arch.cuh"
#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"
#include "ayaka_pairs.cuh"
#include "ayaka_sealkv.cuh"
#include "ayaka_sealkv_tiered.cuh"

namespace {

using namespace ayaka::sealkv;
using namespace ayaka::sealkv_tiered;

constexpr int kV3Warps = 4;
constexpr int kV3Threads = kV3Warps * 32;

__device__ __forceinline__ float decode_lm2_v3(uint32_t code) {
    float mag = (((code ^ (code >> 1)) & 1u) != 0u) ? 0.4527800f : 1.5104176f;
    return ((code & 2u) != 0u) ? mag : -mag;
}

template <int BLOCK_W, int R>
__device__ __forceinline__ void v3_load_lm4(
    const uint8_t* __restrict__ row_codes,
    float lut4_reg,
    int c,
    int lane,
    float (&z)[R]
) {
    if constexpr (R == 2) {
        uint8_t p = row_codes[c * (BLOCK_W / 2) + lane];
        z[0] = dequantize_lm4(lut4_reg, p & 0x0Fu);
        z[1] = dequantize_lm4(lut4_reg, (p >> 4) & 0x0Fu);
    } else if constexpr (R == 4) {
        uint16_t p = reinterpret_cast<const uint16_t*>(row_codes + c * (BLOCK_W / 2))[lane];
        z[0] = dequantize_lm4(lut4_reg, p & 0x0Fu);
        z[1] = dequantize_lm4(lut4_reg, (p >> 4) & 0x0Fu);
        z[2] = dequantize_lm4(lut4_reg, (p >> 8) & 0x0Fu);
        z[3] = dequantize_lm4(lut4_reg, (p >> 12) & 0x0Fu);
    } else {
        uint32_t p = reinterpret_cast<const uint32_t*>(row_codes + c * (BLOCK_W / 2))[lane];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            z[j] = dequantize_lm4(lut4_reg, (p >> (j * 4)) & 0x0Fu);
        }
    }
}

template <int BLOCK_W, int R>
__device__ __forceinline__ void v3_load_lm2(
    const uint8_t* __restrict__ row_codes,
    int c,
    int lane,
    float (&z)[R]
) {
    if constexpr (R == 2) {
        uint8_t p = row_codes[c * (BLOCK_W / 4) + (lane >> 1)];
        int shift = (lane & 1) * 4;
        z[0] = decode_lm2_v3((p >> shift) & 0x03u);
        z[1] = decode_lm2_v3((p >> (shift + 2)) & 0x03u);
    } else if constexpr (R == 4) {
        uint8_t p = row_codes[c * (BLOCK_W / 4) + lane];
        z[0] = decode_lm2_v3(p & 0x03u);
        z[1] = decode_lm2_v3((p >> 2) & 0x03u);
        z[2] = decode_lm2_v3((p >> 4) & 0x03u);
        z[3] = decode_lm2_v3((p >> 6) & 0x03u);
    } else {
        uint16_t p = reinterpret_cast<const uint16_t*>(row_codes + c * (BLOCK_W / 4))[lane];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            z[j] = decode_lm2_v3((p >> (j * 2)) & 0x03u);
        }
    }
}

template <int BLOCK_W, int R>
__device__ __forceinline__ void v3_load_mean(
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

template <int K_BLK_BYTES, int V_BLK_BYTES>
__device__ __forceinline__ void v3_cp_async_block(
    uint8_t* dst, const uint8_t* k_src, const uint8_t* v_src, int lane
) {
    constexpr int kKVec4 = K_BLK_BYTES >> 4;
    constexpr int kVVec4 = V_BLK_BYTES >> 4;
    #pragma unroll
    for (int i = lane; i < kKVec4; i += 32) {
        ayaka::ptx::cp_async_cg_16(dst + (i << 4), k_src + (i << 4), true);
    }
    uint8_t* dst_v = dst + K_BLK_BYTES;
    #pragma unroll
    for (int i = lane; i < kVVec4; i += 32) {
        ayaka::ptx::cp_async_cg_16(dst_v + (i << 4), v_src + (i << 4), true);
    }
}

// One CTA per (query_head_tile, batch). Shares every cold slab KV read and decode across
// G_TILE query heads (including GQA=7 for Qwen 28/4 and GQA=8), with per-warp 2-stage
// cp.async.cg 16B double-buffering when slabs live in GPU memory (disabled for UVA host slabs).
template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int KFormat, int VFormat, int G_TILE, bool USE_CPASYNC>
__global__ void sealkv_tiered_slab_decode_partial_kernel(
    const void* __restrict__ q,
    const uint8_t* __restrict__ slab_k,
    const uint8_t* __restrict__ slab_v,
    const int32_t* __restrict__ group_tok_counts,
    const float* __restrict__ signs,
    float* __restrict__ out_u,
    float* __restrict__ out_m,
    float* __restrict__ out_l,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t num_groups,
    int32_t slab_batch,
    int32_t dtype,
    float scale
) {
    constexpr int K_BITS = KFormat % 100;
    constexpr int V_BITS = VFormat % 100;
    constexpr int R = BLOCK_W / 32;
    constexpr int32_t kKRowBytes = (HEAD_DIM * K_BITS) >> 3;
    constexpr int32_t kKScalesOff = kBlockSize * kKRowBytes;
    constexpr int32_t kKMeanCodesOff = kKScalesOff + kBlockSize * 2;
    constexpr int32_t kKMeanScaleOff = kKMeanCodesOff + (HEAD_DIM >> 1);
    constexpr int32_t kKBlkBytes = (kKMeanScaleOff + 2 + 15) & ~15;

    constexpr int32_t kVRowBytes = (HEAD_DIM * V_BITS) >> 3;
    constexpr int32_t kVScalesOff = kBlockSize * kVRowBytes;
    constexpr int32_t kVMeanCodesOff = kVScalesOff + kBlockSize * 2;
    constexpr int32_t kVMeanScaleOff = kVMeanCodesOff + (HEAD_DIM >> 1);
    constexpr int32_t kVBlkBytes = (kVMeanScaleOff + 2 + 15) & ~15;
    constexpr int32_t kStageBytes = kKBlkBytes + kVBlkBytes;
    const float inv_sqrt_block = rsqrtf(static_cast<float>(BLOCK_W));

    const int group_size = num_heads / num_kv_heads;
    const int tiles = (group_size + G_TILE - 1) / G_TILE;
    const int kv_h = static_cast<int>(blockIdx.x) / tiles;
    const int h_base = kv_h * group_size + (static_cast<int>(blockIdx.x) % tiles) * G_TILE;
    const int heads = min(G_TILE, (kv_h + 1) * group_size - h_base);
    const int b = static_cast<int>(blockIdx.y);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float lut4_reg = (lane < 16) ? kLloydMax4[lane] : 0.0f;
    const uint32_t pair_k = (K_BITS == 4) ? octant32[lane] : free16[lane & 15];
    const uint32_t pair_v = (V_BITS == 4) ? octant32[lane] : free16[lane & 15];

    __shared__ float smem_scores[kV3Warps][G_TILE][kBlockSize];
    __shared__ float smem_warp_m[kV3Warps];
    __shared__ float smem_warp_l[kV3Warps];
    __shared__ float smem_warp_o[kV3Warps][HEAD_DIM];
    __shared__ alignas(16) uint8_t smem_rec[kV3Warps][USE_CPASYNC ? 2 : 1][USE_CPASYNC ? kStageBytes : 16];

    // Each warp rotates its own G_TILE query heads directly into registers (0 SMEM for q_rot!)
    float q_rot[G_TILE][CHUNKS][R];
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        const int h = h_base + (g < heads ? g : 0);
        const int64_t q_base = (static_cast<int64_t>(b) * num_heads + h) * HEAD_DIM;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            int chunk_off = c * BLOCK_W + lane * R;
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                int col = chunk_off + j;
                q_rot[g][c][j] = ayaka::load_as_f32(q, q_base + col, dtype) * scale * __ldg(signs + col);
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

    const int64_t bh_kv_base = (static_cast<int64_t>(b) * num_kv_heads + kv_h) * num_groups;
    const int64_t slab_base = (static_cast<int64_t>(slab_batch == 1 ? 0 : b) * num_kv_heads + kv_h) * num_groups;
    const uint8_t* k_slab_head = slab_k + slab_base * (static_cast<int64_t>(kGroupBlocks) * kKBlkBytes);
    const uint8_t* v_slab_head = slab_v + slab_base * (static_cast<int64_t>(kGroupBlocks) * kVBlkBytes);
    const int32_t* counts_head = group_tok_counts + bh_kv_base;

    const int32_t total_blocks = num_groups * kGroupBlocks;

    int stage = 0;
    bool prefetched = false;
    if constexpr (USE_CPASYNC) {
        if (warp_id < total_blocks) {
            const int32_t g_toks0 = __ldg(counts_head + (warp_id >> 3));
            if (g_toks0 - ((warp_id & 7) << 4) > 0) {
                v3_cp_async_block<kKBlkBytes, kVBlkBytes>(
                    smem_rec[warp_id][0],
                    k_slab_head + static_cast<int64_t>(warp_id) * kKBlkBytes,
                    v_slab_head + static_cast<int64_t>(warp_id) * kVBlkBytes,
                    lane
                );
                ayaka::ptx::cp_async_commit();
                prefetched = true;
            }
        }
    }

    // Each warp steps over 16-token sealed blocks independently (0 inter-warp sync in inner loop!)
    for (int32_t blk_linear = warp_id; blk_linear < total_blocks; blk_linear += kV3Warps) {
        bool next_prefetched = false;
        if constexpr (USE_CPASYNC) {
            const int32_t nxt = blk_linear + kV3Warps;
            if (nxt < total_blocks) {
                const int32_t g_toks_n = __ldg(counts_head + (nxt >> 3));
                if (g_toks_n - ((nxt & 7) << 4) > 0) {
                    v3_cp_async_block<kKBlkBytes, kVBlkBytes>(
                        smem_rec[warp_id][stage ^ 1],
                        k_slab_head + static_cast<int64_t>(nxt) * kKBlkBytes,
                        v_slab_head + static_cast<int64_t>(nxt) * kVBlkBytes,
                        lane
                    );
                    ayaka::ptx::cp_async_commit();
                    next_prefetched = true;
                }
            }
            if (prefetched) {
                if (next_prefetched) {
                    ayaka::ptx::cp_async_wait<1>();
                } else {
                    ayaka::ptx::cp_async_wait<0>();
                }
                __syncwarp();
            }
        }

        const int32_t g_idx = blk_linear >> 3;
        const int32_t sub_blk = blk_linear & 7;
        const int32_t g_toks = __ldg(counts_head + g_idx);
        const int32_t tok_hi = g_toks - (sub_blk << 4);
        if (tok_hi > 0) {
            const int32_t n_valid = (tok_hi > kBlockSize) ? kBlockSize : tok_hi;
            const uint8_t* k_rec;
            const uint8_t* v_rec;
            if constexpr (USE_CPASYNC) {
                k_rec = smem_rec[warp_id][stage];
                v_rec = smem_rec[warp_id][stage] + kKBlkBytes;
            } else {
                k_rec = k_slab_head + static_cast<int64_t>(blk_linear) * kKBlkBytes;
                v_rec = v_slab_head + static_cast<int64_t>(blk_linear) * kVBlkBytes;
            }

            // 1. Amortized key-mean inner product q_rot . mu_k shared across all G_TILE heads
            const float mk_hat = load_fp16_at(k_rec + kKMeanScaleOff);
            float q_dot_muk[G_TILE];
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                q_dot_muk[g] = 0.0f;
            }
            if (mk_hat != 0.0f) {
                const uint8_t* k_mean_codes = k_rec + kKMeanCodesOff;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    float mu[R];
                    v3_load_mean<BLOCK_W, R>(k_mean_codes, mk_hat, c, lane, mu);
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        #pragma unroll
                        for (int j = 0; j < R; ++j) {
                            q_dot_muk[g] = fmaf(q_rot[g][c][j], mu[j], q_dot_muk[g]);
                        }
                    }
                }
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    q_dot_muk[g] = warp_reduce_sum(q_dot_muk[g]);
                }
            }

            // 2. Score each valid token t in [0..n_valid): decode K ONCE for all G_TILE heads!
            const uint8_t* k_scales_ptr = k_rec + kKScalesOff;
            float m_blk[G_TILE];
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                m_blk[g] = -FLT_MAX;
            }
            #pragma unroll 1
            for (int t = 0; t < n_valid; ++t) {
                const float sk = load_fp16_at(k_scales_ptr + t * 2);
                const uint8_t* row_c = k_rec + t * kKRowBytes;
                float dot_z[G_TILE];
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    dot_z[g] = 0.0f;
                }
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    float z[R];
                    if constexpr (KFormat >= 100) {
                        load_pairs<K_BITS>(row_c, pair_k, c * BLOCK_W + lane * R, z);
                    } else if constexpr (K_BITS == 4) {
                        v3_load_lm4<BLOCK_W, R>(row_c, lut4_reg, c, lane, z);
                    } else {
                        v3_load_lm2<BLOCK_W, R>(row_c, c, lane, z);
                    }
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        #pragma unroll
                        for (int j = 0; j < R; ++j) {
                            dot_z[g] = fmaf(q_rot[g][c][j], z[j], dot_z[g]);
                        }
                    }
                }
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    float score_t = q_dot_muk[g] + sk * warp_reduce_sum(dot_z[g]);
                    if (lane == 0) {
                        smem_scores[warp_id][g][t] = score_t;
                    }
                    m_blk[g] = fmaxf(m_blk[g], score_t);
                }
            }
            __syncwarp();

            // 3. Block-level online softmax rescale + warp-parallel __expf (1 SFU op per head!)
            const uint8_t* v_scales_ptr = v_rec + kVScalesOff;
            const float a_v_lane = (lane < n_valid) ? load_fp16_at(v_scales_ptr + lane * 2) : 0.0f;
            float wa_lane[G_TILE];
            float blk_p_sum[G_TILE];
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                const float mb = __shfl_sync(0xFFFFFFFFu, m_blk[g], 0);
                const float m_new = fmaxf(m_w[g], mb);
                const float alpha = (l_w[g] > 0.0f) ? __expf(m_w[g] - m_new) : 0.0f;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    #pragma unroll
                    for (int j = 0; j < R; ++j) {
                        o_rot[g][c][j] *= alpha;
                    }
                }
                l_w[g] *= alpha;
                m_w[g] = m_new;
                const float p_l = (lane < n_valid) ? __expf(smem_scores[warp_id][g][lane] - m_new) : 0.0f;
                blk_p_sum[g] = warp_reduce_sum(p_l);
                l_w[g] += blk_p_sum[g];
                wa_lane[g] = p_l * a_v_lane;
            }

            // 4. Decode V ONCE per token for all G_TILE heads + rank-1 amortized V-mean
            #pragma unroll 1
            for (int t = 0; t < n_valid; ++t) {
                float wa[G_TILE];
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    wa[g] = __shfl_sync(0xFFFFFFFFu, wa_lane[g], t);
                }
                const uint8_t* row_c = v_rec + t * kVRowBytes;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    float z[R];
                    if constexpr (VFormat >= 100) {
                        load_pairs<V_BITS>(row_c, pair_v, c * BLOCK_W + lane * R, z);
                    } else if constexpr (V_BITS == 4) {
                        v3_load_lm4<BLOCK_W, R>(row_c, lut4_reg, c, lane, z);
                    } else {
                        v3_load_lm2<BLOCK_W, R>(row_c, c, lane, z);
                    }
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        #pragma unroll
                        for (int j = 0; j < R; ++j) {
                            o_rot[g][c][j] = fmaf(wa[g], z[j], o_rot[g][c][j]);
                        }
                    }
                }
            }

            const float mv_hat = load_fp16_at(v_rec + kVMeanScaleOff);
            if (mv_hat != 0.0f) {
                const uint8_t* v_mean_codes = v_rec + kVMeanCodesOff;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    float mu_v[R];
                    v3_load_mean<BLOCK_W, R>(v_mean_codes, mv_hat, c, lane, mu_v);
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        #pragma unroll
                        for (int j = 0; j < R; ++j) {
                            o_rot[g][c][j] = fmaf(blk_p_sum[g], mu_v[j], o_rot[g][c][j]);
                        }
                    }
                }
            }
        }
        if constexpr (USE_CPASYNC) {
            stage ^= 1;
            prefetched = next_prefetched;
        }
    }
    if constexpr (USE_CPASYNC) {
        if (prefetched) {
            ayaka::ptx::cp_async_wait<0>();
        }
    }

    // Reduce the 4 warps in FP32 and apply ONE inverse RHT per active head in this tile
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        if (g >= heads) {
            break;
        }
        if (lane == 0) {
            smem_warp_m[warp_id] = m_w[g];
            smem_warp_l[warp_id] = l_w[g];
        }
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            int chunk_off = c * BLOCK_W + lane * R;
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                smem_warp_o[warp_id][chunk_off + j] = o_rot[g][c][j];
            }
        }
        __syncthreads();

        if (warp_id == 0) {
            float m_tot = -FLT_MAX;
            #pragma unroll
            for (int w = 0; w < kV3Warps; ++w) {
                if (smem_warp_l[w] > 0.0f) {
                    m_tot = fmaxf(m_tot, smem_warp_m[w]);
                }
            }
            float l_tot = 0.0f;
            float scales_w[kV3Warps];
            #pragma unroll
            for (int w = 0; w < kV3Warps; ++w) {
                float sc = (smem_warp_l[w] > 0.0f) ? __expf(smem_warp_m[w] - m_tot) : 0.0f;
                scales_w[w] = sc;
                l_tot += sc * smem_warp_l[w];
            }

            const int64_t bh_idx = static_cast<int64_t>(b) * num_heads + (h_base + g);
            if (lane == 0) {
                out_m[bh_idx] = (l_tot > 0.0f) ? m_tot : -INFINITY;
                out_l[bh_idx] = l_tot;
            }

            float* u_dst = out_u + bh_idx * HEAD_DIM;
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                float ov[R];
                int chunk_off = c * BLOCK_W + lane * R;
                #pragma unroll
                for (int j = 0; j < R; ++j) {
                    int col = chunk_off + j;
                    float acc = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < kV3Warps; ++w) {
                        acc = fmaf(scales_w[w], smem_warp_o[w][col], acc);
                    }
                    ov[j] = acc;
                }
                if (l_tot > 0.0f) {
                    fwht_warp_block<R>(ov, lane);
                    #pragma unroll
                    for (int j = 0; j < R; ++j) {
                        int col = chunk_off + j;
                        u_dst[col] = ov[j] * inv_sqrt_block * __ldg(signs + col);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < R; ++j) {
                        u_dst[chunk_off + j] = 0.0f;
                    }
                }
            }
        }
        if constexpr (G_TILE > 1) {
            __syncthreads();
        }
    }
}

// Merge stacked FP32 partials [num_parts, batch, num_heads, head_dim] + optional sinks -> out
__global__ void sealkv_tiered_merge_partials_kernel(
    const float* __restrict__ stacked_u,
    const float* __restrict__ stacked_m,
    const float* __restrict__ stacked_l,
    const float* __restrict__ sinks,
    void* __restrict__ out,
    int32_t num_parts,
    int32_t batch,
    int32_t num_heads,
    int32_t head_dim,
    int32_t dtype
) {
    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (h >= num_heads || b >= batch) {
        return;
    }
    const int64_t bh_total = static_cast<int64_t>(batch) * num_heads;
    const int64_t bh_idx = static_cast<int64_t>(b) * num_heads + h;

    float m_tot = -FLT_MAX;
    for (int p = 0; p < num_parts; ++p) {
        float lp = stacked_l[static_cast<int64_t>(p) * bh_total + bh_idx];
        float mp = stacked_m[static_cast<int64_t>(p) * bh_total + bh_idx];
        if (lp > 0.0f && isfinite(mp)) {
            m_tot = fmaxf(m_tot, mp);
        }
    }
    if (sinks != nullptr) {
        m_tot = fmaxf(m_tot, sinks[h]);
    }

    float l_tot = 0.0f;
    for (int p = 0; p < num_parts; ++p) {
        float lp = stacked_l[static_cast<int64_t>(p) * bh_total + bh_idx];
        float mp = stacked_m[static_cast<int64_t>(p) * bh_total + bh_idx];
        if (lp > 0.0f && isfinite(mp)) {
            l_tot += lp * expf(mp - m_tot);
        }
    }
    if (sinks != nullptr) {
        l_tot += expf(sinks[h] - m_tot);
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        if (l_tot > 0.0f) {
            for (int p = 0; p < num_parts; ++p) {
                float lp = stacked_l[static_cast<int64_t>(p) * bh_total + bh_idx];
                float mp = stacked_m[static_cast<int64_t>(p) * bh_total + bh_idx];
                if (lp > 0.0f && isfinite(mp)) {
                    float w = expf(mp - m_tot);
                    int64_t u_off = (static_cast<int64_t>(p) * bh_total + bh_idx) * head_dim + d;
                    acc = fmaf(w, stacked_u[u_off], acc);
                }
            }
        }
        ayaka::store_from_f32(out, bh_idx * head_dim + d, acc * inv_l, dtype);
    }
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int KFormat, int VFormat, int G_TILE>
void launch_slab_gtile(
    const void* q,
    const uint8_t* slab_k,
    const uint8_t* slab_v,
    const int32_t* group_tok_counts,
    const float* signs,
    float* out_u,
    float* out_m,
    float* out_l,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t num_groups,
    int32_t slab_batch,
    int32_t dtype,
    float scale,
    bool gpu_cpasync,
    cudaStream_t cu_stream
) {
    const int32_t group_size = num_heads / num_kv_heads;
    const int32_t tiles = (group_size + G_TILE - 1) / G_TILE;
    dim3 grid(num_kv_heads * tiles, batch, 1);
    dim3 block(kV3Threads, 1, 1);
    if (gpu_cpasync) {
        sealkv_tiered_slab_decode_partial_kernel<HEAD_DIM, BLOCK_W, CHUNKS, KFormat, VFormat, G_TILE, true>
            <<<grid, block, 0, cu_stream>>>(
                q, slab_k, slab_v, group_tok_counts, signs, out_u, out_m, out_l,
                num_heads, num_kv_heads, num_groups, slab_batch, dtype, scale
            );
    } else {
        sealkv_tiered_slab_decode_partial_kernel<HEAD_DIM, BLOCK_W, CHUNKS, KFormat, VFormat, G_TILE, false>
            <<<grid, block, 0, cu_stream>>>(
                q, slab_k, slab_v, group_tok_counts, signs, out_u, out_m, out_l,
                num_heads, num_kv_heads, num_groups, slab_batch, dtype, scale
            );
    }
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int KFormat, int VFormat>
void dispatch_slab_gtile(
    const void* q,
    const uint8_t* slab_k,
    const uint8_t* slab_v,
    const int32_t* group_tok_counts,
    const float* signs,
    float* out_u,
    float* out_m,
    float* out_l,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t num_groups,
    int32_t slab_batch,
    int32_t dtype,
    float scale,
    bool gpu_cpasync,
    cudaStream_t cu_stream
) {
    const int32_t group_size = num_heads / num_kv_heads;
    const int32_t sms = ayaka::cached_sm_count();
    auto fills_gpu = [&](int32_t gt) -> bool {
        const int32_t tiles = (group_size + gt - 1) / gt;
        return static_cast<int64_t>(batch) * num_kv_heads * tiles >= sms;
    };
    if constexpr (HEAD_DIM <= 128) {
        if (group_size >= 8 && fills_gpu(8)) {
            launch_slab_gtile<HEAD_DIM, BLOCK_W, CHUNKS, KFormat, VFormat, 8>(
                q, slab_k, slab_v, group_tok_counts, signs, out_u, out_m, out_l,
                batch, num_heads, num_kv_heads, num_groups, slab_batch, dtype, scale, gpu_cpasync, cu_stream
            );
            return;
        }
        if (group_size == 7 && fills_gpu(7)) {
            launch_slab_gtile<HEAD_DIM, BLOCK_W, CHUNKS, KFormat, VFormat, 7>(
                q, slab_k, slab_v, group_tok_counts, signs, out_u, out_m, out_l,
                batch, num_heads, num_kv_heads, num_groups, slab_batch, dtype, scale, gpu_cpasync, cu_stream
            );
            return;
        }
        if (group_size >= 4 && fills_gpu(4)) {
            launch_slab_gtile<HEAD_DIM, BLOCK_W, CHUNKS, KFormat, VFormat, 4>(
                q, slab_k, slab_v, group_tok_counts, signs, out_u, out_m, out_l,
                batch, num_heads, num_kv_heads, num_groups, slab_batch, dtype, scale, gpu_cpasync, cu_stream
            );
            return;
        }
    }
    if (group_size >= 2 && fills_gpu(2)) {
        launch_slab_gtile<HEAD_DIM, BLOCK_W, CHUNKS, KFormat, VFormat, 2>(
            q, slab_k, slab_v, group_tok_counts, signs, out_u, out_m, out_l,
            batch, num_heads, num_kv_heads, num_groups, slab_batch, dtype, scale, gpu_cpasync, cu_stream
        );
        return;
    }
    launch_slab_gtile<HEAD_DIM, BLOCK_W, CHUNKS, KFormat, VFormat, 1>(
        q, slab_k, slab_v, group_tok_counts, signs, out_u, out_m, out_l,
        batch, num_heads, num_kv_heads, num_groups, slab_batch, dtype, scale, gpu_cpasync, cu_stream
    );
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS>
int32_t dispatch_slab_formats(
    const void* q,
    const uint8_t* slab_k,
    const uint8_t* slab_v,
    const int32_t* group_tok_counts,
    const float* signs,
    float* out_u,
    float* out_m,
    float* out_l,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t num_groups,
    int32_t slab_batch,
    int32_t dtype,
    int32_t k_format,
    int32_t v_format,
    float scale,
    cudaStream_t cu_stream
) {
    cudaPointerAttributes attr_k{};
    cudaPointerAttributes attr_v{};
    const bool gpu_cpasync =
        ((reinterpret_cast<uintptr_t>(slab_k) | reinterpret_cast<uintptr_t>(slab_v)) & 15u) == 0u &&
        cudaPointerGetAttributes(&attr_k, slab_k) == cudaSuccess &&
        attr_k.type == cudaMemoryTypeDevice &&
        cudaPointerGetAttributes(&attr_v, slab_v) == cudaSuccess &&
        attr_v.type == cudaMemoryTypeDevice;
    (void)cudaGetLastError();  // Clear any non-fatal status from unregistered host pointers.
    if (k_format == 4 && v_format == 4) {
        dispatch_slab_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 4, 4>(
            q, slab_k, slab_v, group_tok_counts, signs, out_u, out_m, out_l,
            batch, num_heads, num_kv_heads, num_groups, slab_batch, dtype, scale, gpu_cpasync, cu_stream
        );
    } else if (k_format == 4 && v_format == 2) {
        dispatch_slab_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 4, 2>(
            q, slab_k, slab_v, group_tok_counts, signs, out_u, out_m, out_l,
            batch, num_heads, num_kv_heads, num_groups, slab_batch, dtype, scale, gpu_cpasync, cu_stream
        );
    } else if (k_format == 2 && v_format == 2) {
        dispatch_slab_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 2, 2>(
            q, slab_k, slab_v, group_tok_counts, signs, out_u, out_m, out_l,
            batch, num_heads, num_kv_heads, num_groups, slab_batch, dtype, scale, gpu_cpasync, cu_stream
        );
    } else if (k_format == 104 && v_format == 102) {
        dispatch_slab_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 104, 102>(
            q, slab_k, slab_v, group_tok_counts, signs, out_u, out_m, out_l,
            batch, num_heads, num_kv_heads, num_groups, slab_batch, dtype, scale, gpu_cpasync, cu_stream
        );
    } else {
        return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_sealkv_tiered_slab_decode_partial(
    const void* q,
    const uint8_t* slab_k,
    const uint8_t* slab_v,
    const int32_t* group_tok_counts,
    const float* signs,
    float* out_u,
    float* out_m,
    float* out_l,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t num_groups,
    int32_t slab_batch,
    int32_t dtype,
    int32_t k_format,
    int32_t v_format,
    float scale,
    void* stream
) {
    if (batch <= 0 || num_heads <= 0 || num_kv_heads <= 0) {
        return 0;
    }
    if (!q || !slab_k || !slab_v || !group_tok_counts || !signs || !out_u || !out_m || !out_l) {
        return -1;
    }
    if ((num_heads % num_kv_heads) != 0 || num_groups < 0 || (slab_batch != 1 && slab_batch != batch)) {
        return -2;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (head_dim) {
        case 64:
            return dispatch_slab_formats<64, 64, 1>(
                q, slab_k, slab_v, group_tok_counts, signs, out_u, out_m, out_l,
                batch, num_heads, num_kv_heads, num_groups, slab_batch, dtype, k_format, v_format, scale, cu_stream
            );
        case 128:
            return dispatch_slab_formats<128, 128, 1>(
                q, slab_k, slab_v, group_tok_counts, signs, out_u, out_m, out_l,
                batch, num_heads, num_kv_heads, num_groups, slab_batch, dtype, k_format, v_format, scale, cu_stream
            );
        case 192:
            return dispatch_slab_formats<192, 64, 3>(
                q, slab_k, slab_v, group_tok_counts, signs, out_u, out_m, out_l,
                batch, num_heads, num_kv_heads, num_groups, slab_batch, dtype, k_format, v_format, scale, cu_stream
            );
        case 256:
            return dispatch_slab_formats<256, 256, 1>(
                q, slab_k, slab_v, group_tok_counts, signs, out_u, out_m, out_l,
                batch, num_heads, num_kv_heads, num_groups, slab_batch, dtype, k_format, v_format, scale, cu_stream
            );
        default:
            return -2;
    }
}

AYAKA_API int32_t ayaka_sealkv_tiered_merge_partials(
    const float* stacked_u,
    const float* stacked_m,
    const float* stacked_l,
    const float* sinks,
    void* out,
    int32_t num_parts,
    int32_t batch,
    int32_t num_heads,
    int32_t head_dim,
    int32_t dtype,
    void* stream
) {
    if (batch <= 0 || num_heads <= 0 || num_parts <= 0) {
        return 0;
    }
    if (!stacked_u || !stacked_m || !stacked_l || !out) {
        return -1;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    dim3 grid(num_heads, batch, 1);
    dim3 block(head_dim <= 256 ? head_dim : 256, 1, 1);
    sealkv_tiered_merge_partials_kernel<<<grid, block, 0, cu_stream>>>(
        stacked_u, stacked_m, stacked_l, sinks, out,
        num_parts, batch, num_heads, head_dim, dtype
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // extern "C"
