/*
 * Ayaka FlashCore Breakthrough 1: Compute-in-Finish Zero-HBM Cold SealKV Attention.
 *
 * Reads 4 KiB-aligned SealKV Super-Pages directly from pinned Host/UVA staging slabs
 * (filled by UnifiedIoLink) straight into Shared Memory, decodes 4-bit/2-bit Lloyd-Max +
 * BMS in registers (0 bytes SMEM LUT), computes online-softmax FlashDecoding in rotated
 * RHT space, applies 1 inverse FWHT at the end, and optionally merges with VRAM Hot
 * Sink/Window attention (hot_o, hot_m, hot_l) — allocating ZERO bytes of HBM for cold KV!
 *
 * Universal SM 80 / 86 / 89 / 90+ compatible.
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"
#include "ayaka_pairs.cuh"
#include "ayaka_sealkv.cuh"

namespace {

using namespace ayaka::sealkv;

constexpr int kColdWarps = 4;
constexpr int kColdThreads = kColdWarps * 32;
// Max single-head record size is head_dim=256, bits=4: 16*128 + 32 + 128 + 2 = 2210 -> 2224 bytes.
constexpr int kMaxHeadRecBytes = 2304;

template <int BLOCK_W, int R>
__device__ __forceinline__ void cold_load_lm4(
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
__device__ __forceinline__ void cold_load_lm2(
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
__device__ __forceinline__ void cold_load_mean(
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

template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int K_BITS, int V_BITS>
__global__ void sealkv_cold_smem_attn_kernel(
    const void* __restrict__ q,
    const uint8_t* __restrict__ cold_k_slab,
    const uint8_t* __restrict__ cold_v_slab,
    const int32_t* __restrict__ cold_offsets,
    const float* __restrict__ signs,
    const float* __restrict__ hot_o,
    const float* __restrict__ hot_m,
    const float* __restrict__ hot_l,
    void* __restrict__ out,
    float* __restrict__ out_m,
    float* __restrict__ out_l,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t k_aligned_stride,
    int32_t v_aligned_stride,
    int32_t dtype,
    float scale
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

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int group_size = num_heads / num_kv_heads;
    const int kv_h = h / group_size;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) uint8_t smem_k[kMaxHeadRecBytes];
    __shared__ alignas(16) uint8_t smem_v[kMaxHeadRecBytes];
    __shared__ float smem_lm4[16];
    __shared__ float smem_lm2[4];
    __shared__ float smem_scores[kBlockSize];
    __shared__ float smem_probs[kBlockSize];
    __shared__ float smem_v_red[kColdWarps][HEAD_DIM];
    __shared__ float smem_q_rot[HEAD_DIM];

    if (tid < 16) {
        smem_lm4[tid] = kLloydMax4[tid];
    }
    if (tid < 4) {
        smem_lm2[tid] = kLloydMax2[tid];
    }

    // Rotate Q once in warp 0 and broadcast via SMEM to all warps
    const int64_t q_base = (static_cast<int64_t>(b) * num_heads + h) * HEAD_DIM;
    if (warp_id == 0) {
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            float qv[R];
            int chunk_off = c * BLOCK_W + lane * R;
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                int col = chunk_off + j;
                qv[j] = ayaka::load_as_f32(q, q_base + col, dtype) * signs[col];
            }
            fwht_warp_block<R>(qv, lane);
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                smem_q_rot[chunk_off + j] = qv[j] * inv_sqrt_block * scale;
            }
        }
    }
    __syncthreads();

    // Load scaled rotated Q into each warp's registers
    float q_rot[CHUNKS][R];
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int chunk_off = c * BLOCK_W + lane * R;
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            q_rot[c][j] = smem_q_rot[chunk_off + j];
        }
    }

    const int32_t blk_start = cold_offsets[b];
    const int32_t blk_end = cold_offsets[b + 1];

    float m_cold = -FLT_MAX;
    float l_cold = 0.0f;
    float o_rot[CHUNKS][R];
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            o_rot[c][j] = 0.0f;
        }
    }

    const int k_vec4 = k_blk_bytes >> 4;
    const int v_vec4 = v_blk_bytes >> 4;

    for (int32_t blk_i = blk_start; blk_i < blk_end; ++blk_i) {
        // 1. Stream 16-byte-aligned K & V records directly from pinned UVA staging -> SMEM
        const uint8_t* k_src = cold_k_slab
            + static_cast<int64_t>(blk_i) * k_aligned_stride
            + static_cast<int64_t>(kv_h) * k_blk_bytes;
        const uint8_t* v_src = cold_v_slab
            + static_cast<int64_t>(blk_i) * v_aligned_stride
            + static_cast<int64_t>(kv_h) * v_blk_bytes;

        const uint4* k_src4 = reinterpret_cast<const uint4*>(k_src);
        uint4* k_dst4 = reinterpret_cast<uint4*>(smem_k);
        for (int i = tid; i < k_vec4; i += kColdThreads) {
            k_dst4[i] = k_src4[i];
        }
        const uint4* v_src4 = reinterpret_cast<const uint4*>(v_src);
        uint4* v_dst4 = reinterpret_cast<uint4*>(smem_v);
        for (int i = tid; i < v_vec4; i += kColdThreads) {
            v_dst4[i] = v_src4[i];
        }
        __syncthreads();

        // 2. Decode K in registers & compute QK dot products for all 16 tokens across 4 warps
        const float k_m_hat = __half2float(
            *reinterpret_cast<const __half*>(smem_k + k_mean_scale_off)
        );
        const __half* k_scales = reinterpret_cast<const __half*>(smem_k + k_scales_off);
        const uint8_t* k_mean_codes = smem_k + k_mean_codes_off;

        float k_mu[CHUNKS][R];
        float q_dot_mu = 0.0f;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            cold_load_mean<BLOCK_W, R>(k_mean_codes, k_m_hat, c, lane, k_mu[c]);
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                q_dot_mu = fmaf(q_rot[c][j], k_mu[c][j], q_dot_mu);
            }
        }
        q_dot_mu = warp_reduce_sum(q_dot_mu);

        for (int t = warp_id; t < kBlockSize; t += kColdWarps) {
            const uint8_t* row_c = smem_k + t * k_row_bytes;
            const float s_k = __half2float(k_scales[t]);
            float dot_z = 0.0f;
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                float z[R];
                if constexpr (K_BITS == 4) {
                    cold_load_lm4<BLOCK_W, R>(row_c, smem_lm4, c, lane, z);
                } else {
                    cold_load_lm2<BLOCK_W, R>(row_c, smem_lm2, c, lane, z);
                }
                #pragma unroll
                for (int j = 0; j < R; ++j) {
                    dot_z = fmaf(q_rot[c][j], z[j], dot_z);
                }
            }
            dot_z = warp_reduce_sum(dot_z);
            if (lane == 0) {
                smem_scores[t] = q_dot_mu + s_k * dot_z;
            }
        }
        __syncthreads();

        // 3. Online softmax update for this 16-token block
        float m_blk = -FLT_MAX;
        #pragma unroll
        for (int t = 0; t < kBlockSize; ++t) {
            m_blk = fmaxf(m_blk, smem_scores[t]);
        }
        float m_new = fmaxf(m_cold, m_blk);
        float alpha = (l_cold > 0.0f) ? expf(m_cold - m_new) : 0.0f;
        float blk_sum_p = 0.0f;
        if (tid < kBlockSize) {
            smem_probs[tid] = expf(smem_scores[tid] - m_new);
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < kBlockSize; ++t) {
            blk_sum_p += smem_probs[t];
        }
        l_cold = l_cold * alpha + blk_sum_p;
        m_cold = m_new;

        // 4. Decode V in registers & accumulate weighted V_rot across the 4 warps
        const float v_m_hat = __half2float(
            *reinterpret_cast<const __half*>(smem_v + v_mean_scale_off)
        );
        const __half* v_scales = reinterpret_cast<const __half*>(smem_v + v_scales_off);
        const uint8_t* v_mean_codes = smem_v + v_mean_codes_off;

        float local_v[CHUNKS][R];
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                local_v[c][j] = 0.0f;
            }
        }

        for (int t = warp_id; t < kBlockSize; t += kColdWarps) {
            const float p_t = smem_probs[t];
            const float ps_v = p_t * __half2float(v_scales[t]);
            const uint8_t* row_c = smem_v + t * v_row_bytes;
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                float z[R];
                if constexpr (V_BITS == 4) {
                    cold_load_lm4<BLOCK_W, R>(row_c, smem_lm4, c, lane, z);
                } else {
                    cold_load_lm2<BLOCK_W, R>(row_c, smem_lm2, c, lane, z);
                }
                #pragma unroll
                for (int j = 0; j < R; ++j) {
                    local_v[c][j] = fmaf(ps_v, z[j], local_v[c][j]);
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            int chunk_off = c * BLOCK_W + lane * R;
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                smem_v_red[warp_id][chunk_off + j] = local_v[c][j];
            }
        }
        __syncthreads();

        // Warp 0 reduces the 4 warps' V_rot sums + adds blk_sum_p * v_mu and merges into o_rot
        if (warp_id == 0) {
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                float v_mu[R];
                cold_load_mean<BLOCK_W, R>(v_mean_codes, v_m_hat, c, lane, v_mu);
                int chunk_off = c * BLOCK_W + lane * R;
                #pragma unroll
                for (int j = 0; j < R; ++j) {
                    int col = chunk_off + j;
                    float sum_v = smem_v_red[0][col] + smem_v_red[1][col]
                                + smem_v_red[2][col] + smem_v_red[3][col];
                    o_rot[c][j] = fmaf(o_rot[c][j], alpha, sum_v + blk_sum_p * v_mu[j]);
                }
            }
        }
        __syncthreads();
    }

    // 5. Final inverse RHT once + optional exact online-softmax merge with Hot VRAM attention
    if (warp_id == 0) {
        const int64_t bh_idx = static_cast<int64_t>(b) * num_heads + h;
        const bool has_hot = (hot_o != nullptr && hot_m != nullptr && hot_l != nullptr);
        float m_hot = has_hot ? hot_m[bh_idx] : -FLT_MAX;
        float l_hot = has_hot ? hot_l[bh_idx] : 0.0f;
        float m_tot = fmaxf(m_hot, m_cold);
        float w_hot = (l_hot > 0.0f) ? expf(m_hot - m_tot) : 0.0f;
        float w_cold = (l_cold > 0.0f) ? expf(m_cold - m_tot) : 0.0f;
        float l_tot = l_hot * w_hot + l_cold * w_cold;
        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

        if (lane == 0) {
            if (out_m) out_m[bh_idx] = (l_tot > 0.0f) ? m_tot : -FLT_MAX;
            if (out_l) out_l[bh_idx] = l_tot;
        }

        const float* hot_vec = has_hot ? (hot_o + bh_idx * HEAD_DIM) : nullptr;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            float ov[R];
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                ov[j] = o_rot[c][j];
            }
            fwht_warp_block<R>(ov, lane);
            int chunk_off = c * BLOCK_W + lane * R;
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                int col = chunk_off + j;
                float cold_val = ov[j] * inv_sqrt_block * signs[col];
                float merged = has_hot
                    ? (hot_vec[col] * (l_hot * w_hot) + cold_val * w_cold) * inv_l
                    : (cold_val * inv_l);
                ayaka::store_from_f32(out, q_base + col, merged, dtype);
            }
        }
    }
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS>
int32_t dispatch_cold_bits(
    const void* q,
    const uint8_t* cold_k_slab,
    const uint8_t* cold_v_slab,
    const int32_t* cold_offsets,
    const float* signs,
    const float* hot_o,
    const float* hot_m,
    const float* hot_l,
    void* out,
    float* out_m,
    float* out_l,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t k_aligned_stride,
    int32_t v_aligned_stride,
    int32_t k_bits,
    int32_t v_bits,
    int32_t dtype,
    float scale,
    cudaStream_t cu_stream
) {
    dim3 grid(num_heads, batch, 1);
    dim3 block(kColdThreads, 1, 1);
    if (k_bits == 4 && v_bits == 4) {
        sealkv_cold_smem_attn_kernel<HEAD_DIM, BLOCK_W, CHUNKS, 4, 4><<<grid, block, 0, cu_stream>>>(
            q, cold_k_slab, cold_v_slab, cold_offsets, signs, hot_o, hot_m, hot_l,
            out, out_m, out_l, num_heads, num_kv_heads,
            k_aligned_stride, v_aligned_stride, dtype, scale
        );
    } else if (k_bits == 4 && v_bits == 2) {
        sealkv_cold_smem_attn_kernel<HEAD_DIM, BLOCK_W, CHUNKS, 4, 2><<<grid, block, 0, cu_stream>>>(
            q, cold_k_slab, cold_v_slab, cold_offsets, signs, hot_o, hot_m, hot_l,
            out, out_m, out_l, num_heads, num_kv_heads,
            k_aligned_stride, v_aligned_stride, dtype, scale
        );
    } else if (k_bits == 2 && v_bits == 2) {
        sealkv_cold_smem_attn_kernel<HEAD_DIM, BLOCK_W, CHUNKS, 2, 2><<<grid, block, 0, cu_stream>>>(
            q, cold_k_slab, cold_v_slab, cold_offsets, signs, hot_o, hot_m, hot_l,
            out, out_m, out_l, num_heads, num_kv_heads,
            k_aligned_stride, v_aligned_stride, dtype, scale
        );
    } else {
        return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

// -----------------------------------------------------------------------------
// FlashCore v2: GQA-Tiled, Register-Prefetched Double-Buffered Cold UVA Attention
// (0 cp.async on UVA host pointers, 0 SMEM LUT, v1 & v2 pairs, in-place merge!)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float cold_v2_decode_lm2_alu(uint32_t code) {
    float mag = (((code ^ (code >> 1)) & 1u) != 0u) ? 0.4527800f : 1.5104176f;
    return ((code & 2u) != 0u) ? mag : -mag;
}

template <int BLOCK_W, int R>
__device__ __forceinline__ void cold_v2_load_lm4_reg(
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
__device__ __forceinline__ void cold_v2_load_lm2_alu(
    const uint8_t* __restrict__ row_codes,
    int c,
    int lane,
    float (&z)[R]
) {
    if constexpr (R == 2) {
        uint8_t p = row_codes[c * (BLOCK_W / 4) + (lane >> 1)];
        int shift = (lane & 1) * 4;
        z[0] = cold_v2_decode_lm2_alu((p >> shift) & 0x03u);
        z[1] = cold_v2_decode_lm2_alu((p >> (shift + 2)) & 0x03u);
    } else if constexpr (R == 4) {
        uint8_t p = row_codes[c * (BLOCK_W / 4) + lane];
        z[0] = cold_v2_decode_lm2_alu(p & 0x03u);
        z[1] = cold_v2_decode_lm2_alu((p >> 2) & 0x03u);
        z[2] = cold_v2_decode_lm2_alu((p >> 4) & 0x03u);
        z[3] = cold_v2_decode_lm2_alu((p >> 6) & 0x03u);
    } else {
        uint16_t p = reinterpret_cast<const uint16_t*>(row_codes + c * (BLOCK_W / 4))[lane];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            z[j] = cold_v2_decode_lm2_alu((p >> (j * 2)) & 0x03u);
        }
    }
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int KFormat, int VFormat, int G_TILE>
__global__ void sealkv_cold_smem_attn_v2_kernel(
    const void* __restrict__ q,
    const uint8_t* __restrict__ cold_superpage_slab,
    const int32_t* __restrict__ cold_slot_ids,
    const int32_t* __restrict__ cold_counts,
    const float* __restrict__ signs,
    const void* __restrict__ hot_o,
    const float* __restrict__ hot_m,
    const float* __restrict__ hot_l,
    void* __restrict__ out,
    float* __restrict__ out_m,
    float* __restrict__ out_l,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t max_cold_per_req,
    int32_t superpage_bytes,
    int32_t dtype,
    float scale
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
    const int32_t kv_head_bytes = k_blk_bytes + v_blk_bytes;
    const int32_t kv_vec4 = kv_head_bytes >> 4;  // <= 278 uint4 (<= 3 per thread for 128 threads)

    const int h_base = blockIdx.x * G_TILE;
    const int b = blockIdx.y;
    const int group_size = num_heads / num_kv_heads;
    const int kv_h = h_base / group_size;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int32_t n_cold = min(cold_counts[b], max_cold_per_req);
    const bool has_hot = (hot_o != nullptr && hot_m != nullptr && hot_l != nullptr);

    // Fast-Exit (< 1 us) when 0 cold blocks for this request!
    if (n_cold <= 0) {
        if (has_hot) {
            const bool in_place = (hot_o == out);
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                int64_t bh_idx = static_cast<int64_t>(b) * num_heads + (h_base + g);
                if (tid == 0) {
                    if (out_m && out_m != hot_m) out_m[bh_idx] = hot_m[bh_idx];
                    if (out_l && out_l != hot_l) out_l[bh_idx] = hot_l[bh_idx];
                }
                if (!in_place) {
                    int64_t base = bh_idx * HEAD_DIM;
                    for (int d = tid; d < HEAD_DIM; d += kColdThreads) {
                        ayaka::store_from_f32(out, base + d, ayaka::load_as_f32(hot_o, base + d, dtype), dtype);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                int64_t bh_idx = static_cast<int64_t>(b) * num_heads + (h_base + g);
                if (tid == 0) {
                    if (out_m) out_m[bh_idx] = -FLT_MAX;
                    if (out_l) out_l[bh_idx] = 0.0f;
                }
                int64_t base = bh_idx * HEAD_DIM;
                for (int d = tid; d < HEAD_DIM; d += kColdThreads) {
                    ayaka::store_from_f32(out, base + d, 0.0f, dtype);
                }
            }
        }
        return;
    }

    // 2-stage double-buffered SMEM for interleaved (K_rec + V_rec) of this KV head (~8.9 KiB max).
    constexpr int kMaxHeadKVBytes = 4480;  // 2224 + 2224 = 4448 rounded up to 64B
    __shared__ alignas(16) uint8_t smem_kv[2][kMaxHeadKVBytes];
    __shared__ float smem_q_rot[G_TILE][HEAD_DIM];
    __shared__ float smem_scores[G_TILE][kBlockSize];
    __shared__ float smem_probs[G_TILE][kBlockSize];
    __shared__ float smem_v_red[kColdWarps][HEAD_DIM];

    const float lut4_reg = (lane < 16) ? kLloydMax4[lane] : 0.0f;
    const uint32_t pair_k = octant32[lane];
    const uint32_t pair_v = free16[lane & 15];

    // Rotate G_TILE query heads in parallel across the 4 warps!
    for (int g = warp_id; g < G_TILE; g += kColdWarps) {
        const int64_t q_base = (static_cast<int64_t>(b) * num_heads + (h_base + g)) * HEAD_DIM;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            float qv[R];
            int chunk_off = c * BLOCK_W + lane * R;
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                int col = chunk_off + j;
                qv[j] = ayaka::load_as_f32(q, q_base + col, dtype) * signs[col];
            }
            fwht_warp_block<R>(qv, lane);
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                smem_q_rot[g][chunk_off + j] = qv[j] * inv_sqrt_block * scale;
            }
        }
    }

    const int32_t* req_slots = cold_slot_ids + static_cast<int64_t>(b) * max_cold_per_req;

    // Prime stage 0 from UVA pinned SuperPageV2 slab (zero cp.async!)
    int32_t slot0 = req_slots[0];
    if (slot0 >= 0) {
        const uint4* src4 = reinterpret_cast<const uint4*>(
            cold_superpage_slab + static_cast<int64_t>(slot0) * superpage_bytes
            + static_cast<int64_t>(kv_h) * kv_head_bytes
        );
        uint4* dst4 = reinterpret_cast<uint4*>(smem_kv[0]);
        for (int i = tid; i < kv_vec4; i += kColdThreads) {
            dst4[i] = src4[i];
        }
    }
    __syncthreads();

    constexpr int kOwnedHeads = (G_TILE + kColdWarps - 1) / kColdWarps;
    float m_cold[G_TILE];
    float l_cold[G_TILE];
    float o_rot[kOwnedHeads][CHUNKS][R];
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        m_cold[g] = -FLT_MAX;
        l_cold[g] = 0.0f;
    }
    #pragma unroll
    for (int og = 0; og < kOwnedHeads; ++og) {
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                o_rot[og][c][j] = 0.0f;
            }
        }
    }

    constexpr int kMaxPrefetch = 3;  // ceil(278 / 128) = 3 uint4 per thread
    uint4 prefetch_buf[kMaxPrefetch];

    for (int32_t blk_i = 0; blk_i < n_cold; ++blk_i) {
        const int stage = blk_i & 1;
        const int32_t cur_slot = req_slots[blk_i];
        const int32_t next_slot = (blk_i + 1 < n_cold) ? req_slots[blk_i + 1] : -1;

        // Overlap PCIe UVA load of next block into registers while computing current block in SMEM!
        if (next_slot >= 0) {
            const uint4* nxt4 = reinterpret_cast<const uint4*>(
                cold_superpage_slab + static_cast<int64_t>(next_slot) * superpage_bytes
                + static_cast<int64_t>(kv_h) * kv_head_bytes
            );
            #pragma unroll
            for (int p = 0; p < kMaxPrefetch; ++p) {
                int wi = tid + p * kColdThreads;
                if (wi < kv_vec4) {
                    prefetch_buf[p] = nxt4[wi];
                }
            }
        }

        if (cur_slot >= 0) {
            const uint8_t* smem_k = smem_kv[stage];
            const uint8_t* smem_v = smem_kv[stage] + k_blk_bytes;

            // 1. Decode K mean ONCE and dot with all G_TILE query heads
            const float k_m_hat = __half2float(
                *reinterpret_cast<const __half*>(smem_k + k_mean_scale_off)
            );
            const __half* k_scales = reinterpret_cast<const __half*>(smem_k + k_scales_off);
            const uint8_t* k_mean_codes = smem_k + k_mean_codes_off;

            float q_dot_mu[G_TILE];
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                q_dot_mu[g] = 0.0f;
            }
            if (k_m_hat != 0.0f) {
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    float k_mu[R];
                    cold_load_mean<BLOCK_W, R>(k_mean_codes, k_m_hat, c, lane, k_mu);
                    int chunk_off = c * BLOCK_W + lane * R;
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        #pragma unroll
                        for (int j = 0; j < R; ++j) {
                            q_dot_mu[g] = fmaf(smem_q_rot[g][chunk_off + j], k_mu[j], q_dot_mu[g]);
                        }
                    }
                }
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    q_dot_mu[g] = warp_reduce_sum(q_dot_mu[g]);
                }
            }

            // 2. Decode each K token ONCE across 4 warps and score all G_TILE queries!
            for (int t = warp_id; t < kBlockSize; t += kColdWarps) {
                const uint8_t* row_c = smem_k + t * k_row_bytes;
                const float s_k = __half2float(k_scales[t]);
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
                        cold_v2_load_lm4_reg<BLOCK_W, R>(row_c, lut4_reg, c, lane, z);
                    } else {
                        cold_v2_load_lm2_alu<BLOCK_W, R>(row_c, c, lane, z);
                    }
                    int chunk_off = c * BLOCK_W + lane * R;
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        #pragma unroll
                        for (int j = 0; j < R; ++j) {
                            dot_z[g] = fmaf(smem_q_rot[g][chunk_off + j], z[j], dot_z[g]);
                        }
                    }
                }
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    float dz = warp_reduce_sum(dot_z[g]);
                    if (lane == 0) {
                        smem_scores[g][t] = q_dot_mu[g] + s_k * dz;
                    }
                }
            }
            __syncthreads();

            // 3. Online softmax per head in G_TILE
            float alpha[G_TILE];
            float blk_sum_p[G_TILE];
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                float m_blk = -FLT_MAX;
                #pragma unroll
                for (int t = 0; t < kBlockSize; ++t) {
                    m_blk = fmaxf(m_blk, smem_scores[g][t]);
                }
                float m_new = fmaxf(m_cold[g], m_blk);
                alpha[g] = (l_cold[g] > 0.0f) ? expf(m_cold[g] - m_new) : 0.0f;
                if (tid < kBlockSize) {
                    smem_probs[g][tid] = expf(smem_scores[g][tid] - m_new);
                }
                m_cold[g] = m_new;
            }
            __syncthreads();
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                float sp = 0.0f;
                #pragma unroll
                for (int t = 0; t < kBlockSize; ++t) {
                    sp += smem_probs[g][t];
                }
                blk_sum_p[g] = sp;
                l_cold[g] = l_cold[g] * alpha[g] + sp;
            }

            // 4. Decode each V token ONCE and accumulate weighted V_rot for all G_TILE heads
            const float v_m_hat = __half2float(
                *reinterpret_cast<const __half*>(smem_v + v_mean_scale_off)
            );
            const __half* v_scales = reinterpret_cast<const __half*>(smem_v + v_scales_off);
            const uint8_t* v_mean_codes = smem_v + v_mean_codes_off;

            float local_v[G_TILE][CHUNKS][R];
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    #pragma unroll
                    for (int j = 0; j < R; ++j) {
                        local_v[g][c][j] = 0.0f;
                    }
                }
            }
            for (int t = warp_id; t < kBlockSize; t += kColdWarps) {
                const float sv = __half2float(v_scales[t]);
                const uint8_t* row_c = smem_v + t * v_row_bytes;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    float z[R];
                    if constexpr (VFormat >= 100) {
                        load_pairs<V_BITS>(row_c, pair_v, c * BLOCK_W + lane * R, z);
                    } else if constexpr (V_BITS == 4) {
                        cold_v2_load_lm4_reg<BLOCK_W, R>(row_c, lut4_reg, c, lane, z);
                    } else {
                        cold_v2_load_lm2_alu<BLOCK_W, R>(row_c, c, lane, z);
                    }
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        float ps_v = smem_probs[g][t] * sv;
                        #pragma unroll
                        for (int j = 0; j < R; ++j) {
                            local_v[g][c][j] = fmaf(ps_v, z[j], local_v[g][c][j]);
                        }
                    }
                }
            }

            // Reduce across the 4 warps per head g into the owning warp (g % kColdWarps)
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    int chunk_off = c * BLOCK_W + lane * R;
                    #pragma unroll
                    for (int j = 0; j < R; ++j) {
                        smem_v_red[warp_id][chunk_off + j] = local_v[g][c][j];
                    }
                }
                __syncthreads();
                if (warp_id == (g & (kColdWarps - 1))) {
                    const int og = g / kColdWarps;
                    #pragma unroll
                    for (int c = 0; c < CHUNKS; ++c) {
                        float v_mu[R];
                        cold_load_mean<BLOCK_W, R>(v_mean_codes, v_m_hat, c, lane, v_mu);
                        int chunk_off = c * BLOCK_W + lane * R;
                        #pragma unroll
                        for (int j = 0; j < R; ++j) {
                            int col = chunk_off + j;
                            float sum_v = smem_v_red[0][col] + smem_v_red[1][col]
                                        + smem_v_red[2][col] + smem_v_red[3][col];
                            o_rot[og][c][j] = fmaf(o_rot[og][c][j], alpha[g], sum_v + blk_sum_p[g] * v_mu[j]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        // Flush register-prefetched next block into SMEM stage^1
        if (next_slot >= 0) {
            uint4* dst4 = reinterpret_cast<uint4*>(smem_kv[stage ^ 1]);
            #pragma unroll
            for (int p = 0; p < kMaxPrefetch; ++p) {
                int wi = tid + p * kColdThreads;
                if (wi < kv_vec4) {
                    dst4[wi] = prefetch_buf[p];
                }
            }
        }
        __syncthreads();
    }

    // 5. Parallel 4-warp inverse RHT + exact in-place online-softmax merge with Hot VRAM output!
    for (int g = warp_id; g < G_TILE; g += kColdWarps) {
        const int h = h_base + g;
        const int64_t bh_idx = static_cast<int64_t>(b) * num_heads + h;
        const int64_t q_base = bh_idx * HEAD_DIM;

        float m_hot = has_hot ? hot_m[bh_idx] : -FLT_MAX;
        float l_hot = has_hot ? hot_l[bh_idx] : 0.0f;
        float m_tot = fmaxf(m_hot, m_cold[g]);
        float w_hot = (l_hot > 0.0f) ? expf(m_hot - m_tot) : 0.0f;
        float w_cold = (l_cold[g] > 0.0f) ? expf(m_cold[g] - m_tot) : 0.0f;
        float l_tot = l_hot * w_hot + l_cold[g] * w_cold;
        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

        if (lane == 0) {
            if (out_m) out_m[bh_idx] = (l_tot > 0.0f) ? m_tot : -FLT_MAX;
            if (out_l) out_l[bh_idx] = l_tot;
        }

        const int og = g / kColdWarps;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            float ov[R];
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                ov[j] = o_rot[og][c][j];
            }
            fwht_warp_block<R>(ov, lane);
            int chunk_off = c * BLOCK_W + lane * R;
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                int col = chunk_off + j;
                float cold_val = ov[j] * inv_sqrt_block * signs[col];
                float merged;
                if (has_hot) {
                    float hot_val = ayaka::load_as_f32(hot_o, q_base + col, dtype);
                    merged = (hot_val * (l_hot * w_hot) + cold_val * w_cold) * inv_l;
                } else {
                    merged = cold_val * inv_l;
                }
                ayaka::store_from_f32(out, q_base + col, merged, dtype);
            }
        }
    }
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int KFormat, int VFormat>
void dispatch_cold_v2_gtile(
    const void* q,
    const uint8_t* cold_superpage_slab,
    const int32_t* cold_slot_ids,
    const int32_t* cold_counts,
    const float* signs,
    const void* hot_o,
    const float* hot_m,
    const float* hot_l,
    void* out,
    float* out_m,
    float* out_l,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t max_cold_per_req,
    int32_t superpage_bytes,
    int32_t dtype,
    float scale,
    cudaStream_t cu_stream
) {
    int32_t group_size = num_heads / num_kv_heads;
    dim3 block(kColdThreads, 1, 1);
    if ((group_size % 8) == 0) {
        dim3 grid(num_heads / 8, batch, 1);
        sealkv_cold_smem_attn_v2_kernel<HEAD_DIM, BLOCK_W, CHUNKS, KFormat, VFormat, 8>
            <<<grid, block, 0, cu_stream>>>(
                q, cold_superpage_slab, cold_slot_ids, cold_counts, signs,
                hot_o, hot_m, hot_l, out, out_m, out_l,
                num_heads, num_kv_heads, max_cold_per_req, superpage_bytes, dtype, scale
            );
    } else if ((group_size % 4) == 0) {
        dim3 grid(num_heads / 4, batch, 1);
        sealkv_cold_smem_attn_v2_kernel<HEAD_DIM, BLOCK_W, CHUNKS, KFormat, VFormat, 4>
            <<<grid, block, 0, cu_stream>>>(
                q, cold_superpage_slab, cold_slot_ids, cold_counts, signs,
                hot_o, hot_m, hot_l, out, out_m, out_l,
                num_heads, num_kv_heads, max_cold_per_req, superpage_bytes, dtype, scale
            );
    } else if ((group_size % 3) == 0) {
        dim3 grid(num_heads / 3, batch, 1);
        sealkv_cold_smem_attn_v2_kernel<HEAD_DIM, BLOCK_W, CHUNKS, KFormat, VFormat, 3>
            <<<grid, block, 0, cu_stream>>>(
                q, cold_superpage_slab, cold_slot_ids, cold_counts, signs,
                hot_o, hot_m, hot_l, out, out_m, out_l,
                num_heads, num_kv_heads, max_cold_per_req, superpage_bytes, dtype, scale
            );
    } else if ((group_size % 2) == 0) {
        dim3 grid(num_heads / 2, batch, 1);
        sealkv_cold_smem_attn_v2_kernel<HEAD_DIM, BLOCK_W, CHUNKS, KFormat, VFormat, 2>
            <<<grid, block, 0, cu_stream>>>(
                q, cold_superpage_slab, cold_slot_ids, cold_counts, signs,
                hot_o, hot_m, hot_l, out, out_m, out_l,
                num_heads, num_kv_heads, max_cold_per_req, superpage_bytes, dtype, scale
            );
    } else {
        dim3 grid(num_heads, batch, 1);
        sealkv_cold_smem_attn_v2_kernel<HEAD_DIM, BLOCK_W, CHUNKS, KFormat, VFormat, 1>
            <<<grid, block, 0, cu_stream>>>(
                q, cold_superpage_slab, cold_slot_ids, cold_counts, signs,
                hot_o, hot_m, hot_l, out, out_m, out_l,
                num_heads, num_kv_heads, max_cold_per_req, superpage_bytes, dtype, scale
            );
    }
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS>
int32_t dispatch_cold_v2_bits(
    const void* q,
    const uint8_t* cold_superpage_slab,
    const int32_t* cold_slot_ids,
    const int32_t* cold_counts,
    const float* signs,
    const void* hot_o,
    const float* hot_m,
    const float* hot_l,
    void* out,
    float* out_m,
    float* out_l,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t max_cold_per_req,
    int32_t superpage_bytes,
    int32_t k_format,
    int32_t v_format,
    int32_t dtype,
    float scale,
    cudaStream_t cu_stream
) {
    if (k_format == 4 && v_format == 4) {
        dispatch_cold_v2_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 4, 4>(
            q, cold_superpage_slab, cold_slot_ids, cold_counts, signs,
            hot_o, hot_m, hot_l, out, out_m, out_l, batch, num_heads, num_kv_heads,
            max_cold_per_req, superpage_bytes, dtype, scale, cu_stream
        );
    } else if (k_format == 4 && v_format == 2) {
        dispatch_cold_v2_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 4, 2>(
            q, cold_superpage_slab, cold_slot_ids, cold_counts, signs,
            hot_o, hot_m, hot_l, out, out_m, out_l, batch, num_heads, num_kv_heads,
            max_cold_per_req, superpage_bytes, dtype, scale, cu_stream
        );
    } else if (k_format == 104 && v_format == 102) {
        dispatch_cold_v2_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 104, 102>(
            q, cold_superpage_slab, cold_slot_ids, cold_counts, signs,
            hot_o, hot_m, hot_l, out, out_m, out_l, batch, num_heads, num_kv_heads,
            max_cold_per_req, superpage_bytes, dtype, scale, cu_stream
        );
    } else if (k_format == 2 && v_format == 2) {
        dispatch_cold_v2_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 2, 2>(
            q, cold_superpage_slab, cold_slot_ids, cold_counts, signs,
            hot_o, hot_m, hot_l, out, out_m, out_l, batch, num_heads, num_kv_heads,
            max_cold_per_req, superpage_bytes, dtype, scale, cu_stream
        );
    } else {
        return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_sealkv_cold_smem_attention(
    const void* q,
    const uint8_t* cold_k_slab,
    const uint8_t* cold_v_slab,
    const int32_t* cold_offsets,
    const float* signs,
    const float* hot_o,
    const float* hot_m,
    const float* hot_l,
    void* out,
    float* out_m,
    float* out_l,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t k_aligned_stride,
    int32_t v_aligned_stride,
    int32_t k_bits,
    int32_t v_bits,
    int32_t dtype,
    float scale,
    void* stream
) {
    if (batch <= 0 || num_heads <= 0 || num_kv_heads <= 0) {
        return 0;
    }
    if (!q || !cold_k_slab || !cold_v_slab || !cold_offsets || !signs || !out) {
        return -1;
    }
    if ((num_heads % num_kv_heads) != 0) {
        return -2;
    }
    // Automatically resolve pinned host pointers to UVA device pointers if needed (Zero-HBM!)
    const uint8_t* dev_k = cold_k_slab;
    const uint8_t* dev_v = cold_v_slab;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, cold_k_slab) == cudaSuccess && attr.type == cudaMemoryTypeHost) {
        void* p = nullptr;
        if (cudaHostGetDevicePointer(&p, const_cast<uint8_t*>(cold_k_slab), 0u) == cudaSuccess && p) {
            dev_k = reinterpret_cast<const uint8_t*>(p);
        }
    }
    if (cudaPointerGetAttributes(&attr, cold_v_slab) == cudaSuccess && attr.type == cudaMemoryTypeHost) {
        void* p = nullptr;
        if (cudaHostGetDevicePointer(&p, const_cast<uint8_t*>(cold_v_slab), 0u) == cudaSuccess && p) {
            dev_v = reinterpret_cast<const uint8_t*>(p);
        }
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (head_dim) {
        case 64:
            return dispatch_cold_bits<64, 64, 1>(
                q, dev_k, dev_v, cold_offsets, signs, hot_o, hot_m, hot_l,
                out, out_m, out_l, batch, num_heads, num_kv_heads,
                k_aligned_stride, v_aligned_stride, k_bits, v_bits, dtype, scale, cu_stream
            );
        case 128:
            return dispatch_cold_bits<128, 128, 1>(
                q, dev_k, dev_v, cold_offsets, signs, hot_o, hot_m, hot_l,
                out, out_m, out_l, batch, num_heads, num_kv_heads,
                k_aligned_stride, v_aligned_stride, k_bits, v_bits, dtype, scale, cu_stream
            );
        case 192:
            return dispatch_cold_bits<192, 64, 3>(
                q, dev_k, dev_v, cold_offsets, signs, hot_o, hot_m, hot_l,
                out, out_m, out_l, batch, num_heads, num_kv_heads,
                k_aligned_stride, v_aligned_stride, k_bits, v_bits, dtype, scale, cu_stream
            );
        case 256:
            return dispatch_cold_bits<256, 256, 1>(
                q, dev_k, dev_v, cold_offsets, signs, hot_o, hot_m, hot_l,
                out, out_m, out_l, batch, num_heads, num_kv_heads,
                k_aligned_stride, v_aligned_stride, k_bits, v_bits, dtype, scale, cu_stream
            );
        default:
            return -2;
    }
}

AYAKA_API int32_t ayaka_sealkv_cold_smem_attention_v2(
    const void* q,
    const uint8_t* cold_superpage_slab,
    const int32_t* cold_slot_ids,
    const int32_t* cold_counts,
    const float* signs,
    const void* hot_o,
    const float* hot_m,
    const float* hot_l,
    void* out,
    float* out_m,
    float* out_l,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_cold_per_req,
    int32_t superpage_bytes,
    int32_t k_format,
    int32_t v_format,
    int32_t dtype,
    float scale,
    void* stream
) {
    if (batch <= 0 || num_heads <= 0 || num_kv_heads <= 0) {
        return 0;
    }
    if (!q || !cold_superpage_slab || !cold_slot_ids || !cold_counts || !signs || !out) {
        return -1;
    }
    if ((num_heads % num_kv_heads) != 0 || max_cold_per_req < 0 || superpage_bytes <= 0) {
        return -2;
    }
    /* On 64-bit CUDA UVA, pinned mapped pointers are directly GPU-addressable (0 driver query). */
    const uint8_t* dev_slab = cold_superpage_slab;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (head_dim) {
        case 64:
            return dispatch_cold_v2_bits<64, 64, 1>(
                q, dev_slab, cold_slot_ids, cold_counts, signs, hot_o, hot_m, hot_l,
                out, out_m, out_l, batch, num_heads, num_kv_heads,
                max_cold_per_req, superpage_bytes, k_format, v_format, dtype, scale, cu_stream
            );
        case 128:
            return dispatch_cold_v2_bits<128, 128, 1>(
                q, dev_slab, cold_slot_ids, cold_counts, signs, hot_o, hot_m, hot_l,
                out, out_m, out_l, batch, num_heads, num_kv_heads,
                max_cold_per_req, superpage_bytes, k_format, v_format, dtype, scale, cu_stream
            );
        case 192:
            return dispatch_cold_v2_bits<192, 64, 3>(
                q, dev_slab, cold_slot_ids, cold_counts, signs, hot_o, hot_m, hot_l,
                out, out_m, out_l, batch, num_heads, num_kv_heads,
                max_cold_per_req, superpage_bytes, k_format, v_format, dtype, scale, cu_stream
            );
        case 256:
            return dispatch_cold_v2_bits<256, 256, 1>(
                q, dev_slab, cold_slot_ids, cold_counts, signs, hot_o, hot_m, hot_l,
                out, out_m, out_l, batch, num_heads, num_kv_heads,
                max_cold_per_req, superpage_bytes, k_format, v_format, dtype, scale, cu_stream
            );
        default:
            return -2;
    }
}

}  // extern "C"
