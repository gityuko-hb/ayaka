/*
 * SealKV Tiered GPU Resident Group Index Builder (IEEE-accurate conservative bounds).
 *
 * Compiled with --ftz=false;--prec-sqrt=true;--prec-div=true in CMakeLists.txt so
 * radius (r_k, r_v, eps_v) and UINT4 half-width box (hw_k_u4) upper bounds never
 * under-estimate due to fast_math approximations or subnormal flush-to-zero.
 *
 * One warp (32 threads) processes one (group, kv_head) pair directly from 8 sealed
 * SealKV blocks (supporting both v1 Lloyd-Max 4/2-bit and v2 Octant-32/Free-16 pairs),
 * avoiding any intermediate BF16 materialization in HBM.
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
#include "ayaka_sealkv_tiered.cuh"

namespace {

using namespace ayaka::sealkv;
using namespace ayaka::sealkv_tiered;

__device__ __forceinline__ float decode_lm2_exact(uint32_t code) {
    float mag = (((code ^ (code >> 1)) & 1u) != 0u) ? 0.4527800f : 1.5104176f;
    return ((code & 2u) != 0u) ? mag : -mag;
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int Format>
__device__ __forceinline__ void decode_sealed_token_to_orig(
    const uint8_t* __restrict__ rec,
    const float* __restrict__ signs,
    float lut4_reg,
    uint32_t pair_lut,
    int tok_in_blk,
    int lane,
    float (&out)[CHUNKS][BLOCK_W / 32]
) {
    constexpr int BITS = Format % 100;
    constexpr int R = BLOCK_W / 32;
    const float inv_sqrt_block = __frsqrt_rn(static_cast<float>(BLOCK_W));
    const int32_t scales_off = block_scales_offset(HEAD_DIM, BITS);
    const int32_t mean_codes_off = block_mean_codes_offset(HEAD_DIM, BITS);
    const int32_t mean_scale_off = block_mean_scale_offset(HEAD_DIM, BITS);
    const int32_t row_bytes = (HEAD_DIM * BITS) >> 3;

    const float m_hat = load_fp16_at(rec + mean_scale_off);
    const float a_hat = load_fp16_at(rec + scales_off + tok_in_blk * 2);
    const uint8_t* mean_codes = rec + mean_codes_off;
    const uint8_t* row_codes = rec + tok_in_blk * row_bytes;

    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        float mu[R];
        int mb = c * (BLOCK_W / 2) + lane * (R / 2);
        #pragma unroll
        for (int k = 0; k < R / 2; ++k) {
            uint8_t p = mean_codes[mb + k];
            mu[2 * k] = m_hat * static_cast<float>(static_cast<int>(p & 0x0Fu) - 8);
            mu[2 * k + 1] = m_hat * static_cast<float>(static_cast<int>((p >> 4) & 0x0Fu) - 8);
        }

        float v[R];
        if constexpr (Format >= 100) {
            load_pairs<BITS>(row_codes, pair_lut, c * BLOCK_W + lane * R, v);
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                v[j] = __fadd_rn(__fmul_rn(a_hat, v[j]), mu[j]);
            }
        } else if constexpr (BITS == 4) {
            #pragma unroll
            for (int k = 0; k < R / 2; ++k) {
                uint8_t p = row_codes[mb + k];
                float z0 = dequantize_lm4(lut4_reg, static_cast<int>(p & 0x0Fu));
                float z1 = dequantize_lm4(lut4_reg, static_cast<int>((p >> 4) & 0x0Fu));
                v[2 * k] = __fadd_rn(__fmul_rn(a_hat, z0), mu[2 * k]);
                v[2 * k + 1] = __fadd_rn(__fmul_rn(a_hat, z1), mu[2 * k + 1]);
            }
        } else {
            if constexpr (R == 2) {
                uint8_t p = row_codes[c * (BLOCK_W / 4) + (lane >> 1)];
                int shift = (lane & 1) * 4;
                v[0] = __fadd_rn(__fmul_rn(a_hat, decode_lm2_exact((p >> shift) & 0x03u)), mu[0]);
                v[1] = __fadd_rn(__fmul_rn(a_hat, decode_lm2_exact((p >> (shift + 2)) & 0x03u)), mu[1]);
            } else {
                int rb = c * (BLOCK_W / 4) + lane * (R / 4);
                #pragma unroll
                for (int k = 0; k < R / 4; ++k) {
                    uint8_t p = row_codes[rb + k];
                    v[4 * k + 0] = __fadd_rn(__fmul_rn(a_hat, decode_lm2_exact(p & 0x03u)), mu[4 * k + 0]);
                    v[4 * k + 1] = __fadd_rn(__fmul_rn(a_hat, decode_lm2_exact((p >> 2) & 0x03u)), mu[4 * k + 1]);
                    v[4 * k + 2] = __fadd_rn(__fmul_rn(a_hat, decode_lm2_exact((p >> 4) & 0x03u)), mu[4 * k + 2]);
                    v[4 * k + 3] = __fadd_rn(__fmul_rn(a_hat, decode_lm2_exact((p >> 6) & 0x03u)), mu[4 * k + 3]);
                }
            }
        }

        // Inverse orthonormal RHT back to original key/value coordinate space
        fwht_warp_block<R>(v, lane);
        int chunk_off = c * BLOCK_W + lane * R;
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            out[c][j] = v[j] * inv_sqrt_block * signs[chunk_off + j];
        }
    }
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int KFormat, int VFormat>
__global__ void sealkv_tiered_build_group_index_kernel(
    const uint8_t* __restrict__ sealed_k,
    const uint8_t* __restrict__ sealed_v,
    const float* __restrict__ signs,
    const int32_t* __restrict__ group_block_ids,
    const int32_t* __restrict__ dst_index_slots,
    const uint16_t* __restrict__ group_tok_counts,
    const int32_t* __restrict__ group_dca_chunks,
    uint8_t* __restrict__ index_entries,
    int32_t num_groups,
    int32_t num_kv_heads,
    int32_t max_slots,
    int32_t entry_bytes
) {
    constexpr int K_BITS = KFormat % 100;
    constexpr int V_BITS = VFormat % 100;
    constexpr int R = BLOCK_W / 32;
    constexpr int Q = HEAD_DIM / 2;

    const int32_t g = static_cast<int32_t>(blockIdx.x);
    const int32_t kv_h = static_cast<int32_t>(blockIdx.y);
    if (g >= num_groups || kv_h >= num_kv_heads) {
        return;
    }
    const int32_t dst_slot = dst_index_slots[g];
    if (dst_slot <= 0 || dst_slot >= max_slots) {
        return;
    }

    const int lane = threadIdx.x & 31;
    const float lut4_reg = (lane < 16) ? kLloydMax4[lane] : 0.0f;
    const uint32_t pair_k = (K_BITS == 4) ? octant32[lane] : free16[lane & 15];
    const uint32_t pair_v = (V_BITS == 4) ? octant32[lane] : free16[lane & 15];

    const int32_t k_blk_bytes = block_total_bytes(HEAD_DIM, K_BITS);
    const int32_t v_blk_bytes = block_total_bytes(HEAD_DIM, V_BITS);

    const uint16_t tok_count_u16 = group_tok_counts[g];
    const int32_t tok_count = (tok_count_u16 > kGroupTokens) ? kGroupTokens : static_cast<int32_t>(tok_count_u16);
    const float inv_n = (tok_count > 0) ? (1.0f / static_cast<float>(tok_count)) : 0.0f;

    const bool has_tail = (entry_bytes >= entry_bytes_tail(HEAD_DIM));
    const bool has_box4 = (entry_bytes >= entry_bytes_box4(HEAD_DIM));

    const int32_t* g_blks = group_block_ids + static_cast<int64_t>(g) * kGroupBlocks;

    // Pass 1: accumulate exact FP32 mean K and (if has_tail) mean V across valid tokens
    float k_sum[CHUNKS][R];
    float v_sum[CHUNKS][R];
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            k_sum[c][j] = 0.0f;
            v_sum[c][j] = 0.0f;
        }
    }

    for (int t = 0; t < tok_count; ++t) {
        int blk_idx = t >> 4;
        int tok_in_blk = t & 15;
        int32_t phys_blk = g_blks[blk_idx];
        if (phys_blk <= 0) {
            continue;
        }
        const uint8_t* k_rec = sealed_k + (static_cast<int64_t>(phys_blk) * num_kv_heads + kv_h) * k_blk_bytes;
        float kt[CHUNKS][R];
        decode_sealed_token_to_orig<HEAD_DIM, BLOCK_W, CHUNKS, KFormat>(
            k_rec, signs, lut4_reg, pair_k, tok_in_blk, lane, kt
        );
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                k_sum[c][j] += kt[c][j];
            }
        }
        if (has_tail) {
            const uint8_t* v_rec = sealed_v + (static_cast<int64_t>(phys_blk) * num_kv_heads + kv_h) * v_blk_bytes;
            float vt[CHUNKS][R];
            decode_sealed_token_to_orig<HEAD_DIM, BLOCK_W, CHUNKS, VFormat>(
                v_rec, signs, lut4_reg, pair_v, tok_in_blk, lane, vt
            );
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                #pragma unroll
                for (int j = 0; j < R; ++j) {
                    v_sum[c][j] += vt[c][j];
                }
            }
        }
    }

    uint8_t* dst = index_entries
        + (static_cast<int64_t>(kv_h) * max_slots + dst_slot) * entry_bytes;
    // Zero-init the full entry once to keep padding bytes deterministic
    for (int i = lane; i < entry_bytes; i += 32) {
        dst[i] = 0u;
    }
    __syncwarp();

    // Quantize center_k to symmetric INT4 [-7..7]+8 + FP16 scale and recover ck_rec
    float ck_amax = 0.0f;
    float ck_mean[CHUNKS][R];
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            ck_mean[c][j] = k_sum[c][j] * inv_n;
            ck_amax = fmaxf(ck_amax, fabsf(ck_mean[c][j]));
        }
    }
    ck_amax = warp_reduce_max(ck_amax);
    float ck_step_raw = fmaxf(ck_amax / 7.0f, 1e-6f);
    uint16_t ck_scale_bits = __half_as_ushort(__float2half(ck_step_raw));
    float ck_scale = __half2float(__ushort_as_half(ck_scale_bits));
    float inv_ck_scale = 1.0f / ck_scale;

    float ck_rec[CHUNKS][R];
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int ob = c * (BLOCK_W / 2) + lane * (R / 2);
        #pragma unroll
        for (int k = 0; k < R / 2; ++k) {
            float q0 = fminf(fmaxf(nearbyintf(ck_mean[c][2 * k] * inv_ck_scale), -7.0f), 7.0f);
            float q1 = fminf(fmaxf(nearbyintf(ck_mean[c][2 * k + 1] * inv_ck_scale), -7.0f), 7.0f);
            uint8_t u0 = static_cast<uint8_t>(static_cast<int>(q0) + 8) & 0x0Fu;
            uint8_t u1 = static_cast<uint8_t>(static_cast<int>(q1) + 8) & 0x0Fu;
            dst[ob + k] = static_cast<uint8_t>(u0 | (u1 << 4));
            ck_rec[c][2 * k] = ck_scale * static_cast<float>(static_cast<int>(u0) - 8);
            ck_rec[c][2 * k + 1] = ck_scale * static_cast<float>(static_cast<int>(u1) - 8);
        }
    }
    if (lane == 0) {
        store_u16_at(dst + Q, ck_scale_bits);
    }

    // Quantize mean_v and compute eps_v = ||v_true_mean - vm_rec||_2 if has_tail
    float vm_rec[CHUNKS][R];
    if (has_tail) {
        float vm_amax = 0.0f;
        float vm_mean[CHUNKS][R];
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                vm_mean[c][j] = v_sum[c][j] * inv_n;
                vm_amax = fmaxf(vm_amax, fabsf(vm_mean[c][j]));
            }
        }
        vm_amax = warp_reduce_max(vm_amax);
        float vm_step_raw = fmaxf(vm_amax / 7.0f, 1e-6f);
        uint16_t vm_scale_bits = __half_as_ushort(__float2half(vm_step_raw));
        float vm_scale = __half2float(__ushort_as_half(vm_scale_bits));
        float inv_vm_scale = 1.0f / vm_scale;

        float eps_v_sq = 0.0f;
        uint8_t* vm_dst = dst + (2 * Q + 16);
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            int ob = c * (BLOCK_W / 2) + lane * (R / 2);
            #pragma unroll
            for (int k = 0; k < R / 2; ++k) {
                float q0 = fminf(fmaxf(nearbyintf(vm_mean[c][2 * k] * inv_vm_scale), -7.0f), 7.0f);
                float q1 = fminf(fmaxf(nearbyintf(vm_mean[c][2 * k + 1] * inv_vm_scale), -7.0f), 7.0f);
                uint8_t u0 = static_cast<uint8_t>(static_cast<int>(q0) + 8) & 0x0Fu;
                uint8_t u1 = static_cast<uint8_t>(static_cast<int>(q1) + 8) & 0x0Fu;
                vm_dst[ob + k] = static_cast<uint8_t>(u0 | (u1 << 4));
                vm_rec[c][2 * k] = vm_scale * static_cast<float>(static_cast<int>(u0) - 8);
                vm_rec[c][2 * k + 1] = vm_scale * static_cast<float>(static_cast<int>(u1) - 8);
                float d0 = vm_mean[c][2 * k] - vm_rec[c][2 * k];
                float d1 = vm_mean[c][2 * k + 1] - vm_rec[c][2 * k + 1];
                eps_v_sq += d0 * d0 + d1 * d1;
            }
        }
        float eps_v = sqrtf(warp_reduce_sum(eps_v_sq));
        if (lane == 0) {
            store_u16_at(dst + (3 * Q + 16), vm_scale_bits);
            store_u16_at(dst + (3 * Q + 20), round_up_nonneg_fp16_bits(eps_v));
        }
    }

    // Pass 2: compute exact r_k, furthest anchor_k, per-dim hw_k, and r_v
    float max_dist_k = -1.0f;
    float max_dist_v = 0.0f;
    float anchor_k[CHUNKS][R];
    float hw_k[CHUNKS][R];
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            anchor_k[c][j] = 0.0f;
            hw_k[c][j] = 0.0f;
        }
    }

    for (int t = 0; t < tok_count; ++t) {
        int blk_idx = t >> 4;
        int tok_in_blk = t & 15;
        int32_t phys_blk = g_blks[blk_idx];
        if (phys_blk <= 0) {
            continue;
        }
        const uint8_t* k_rec = sealed_k + (static_cast<int64_t>(phys_blk) * num_kv_heads + kv_h) * k_blk_bytes;
        float kt[CHUNKS][R];
        decode_sealed_token_to_orig<HEAD_DIM, BLOCK_W, CHUNKS, KFormat>(
            k_rec, signs, lut4_reg, pair_k, tok_in_blk, lane, kt
        );
        float d2 = 0.0f;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                float df = kt[c][j] - ck_rec[c][j];
                d2 += df * df;
                if (has_box4) {
                    hw_k[c][j] = fmaxf(hw_k[c][j], fabsf(df));
                }
            }
        }
        float dist_k = sqrtf(warp_reduce_sum(d2));
        if (dist_k > max_dist_k) {
            max_dist_k = dist_k;
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                #pragma unroll
                for (int j = 0; j < R; ++j) {
                    anchor_k[c][j] = kt[c][j];
                }
            }
        }
        if (has_tail) {
            const uint8_t* v_rec = sealed_v + (static_cast<int64_t>(phys_blk) * num_kv_heads + kv_h) * v_blk_bytes;
            float vt[CHUNKS][R];
            decode_sealed_token_to_orig<HEAD_DIM, BLOCK_W, CHUNKS, VFormat>(
                v_rec, signs, lut4_reg, pair_v, tok_in_blk, lane, vt
            );
            float dv2 = 0.0f;
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                #pragma unroll
                for (int j = 0; j < R; ++j) {
                    float dfv = vt[c][j] - vm_rec[c][j];
                    dv2 += dfv * dfv;
                }
            }
            float dist_v = sqrtf(warp_reduce_sum(dv2));
            max_dist_v = fmaxf(max_dist_v, dist_v);
        }
    }

    // Pack anchor_k to INT4 + FP16 scale
    float ak_amax = 0.0f;
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            ak_amax = fmaxf(ak_amax, fabsf(anchor_k[c][j]));
        }
    }
    ak_amax = warp_reduce_max(ak_amax);
    float ak_step_raw = fmaxf(ak_amax / 7.0f, 1e-6f);
    uint16_t ak_scale_bits = __half_as_ushort(__float2half(ak_step_raw));
    float ak_scale = __half2float(__ushort_as_half(ak_scale_bits));
    float inv_ak_scale = 1.0f / ak_scale;

    uint8_t* ak_dst = dst + (Q + 2);
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int ob = c * (BLOCK_W / 2) + lane * (R / 2);
        #pragma unroll
        for (int k = 0; k < R / 2; ++k) {
            float q0 = fminf(fmaxf(nearbyintf(anchor_k[c][2 * k] * inv_ak_scale), -7.0f), 7.0f);
            float q1 = fminf(fmaxf(nearbyintf(anchor_k[c][2 * k + 1] * inv_ak_scale), -7.0f), 7.0f);
            uint8_t u0 = static_cast<uint8_t>(static_cast<int>(q0) + 8) & 0x0Fu;
            uint8_t u1 = static_cast<uint8_t>(static_cast<int>(q1) + 8) & 0x0Fu;
            ak_dst[ob + k] = static_cast<uint8_t>(u0 | (u1 << 4));
        }
    }

    // Pack conservative UINT4 half-width box (rounded UP) if has_box4
    if (has_box4) {
        float hw_amax = 0.0f;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                hw_amax = fmaxf(hw_amax, hw_k[c][j]);
            }
        }
        hw_amax = warp_reduce_max(hw_amax);
        float hw_step_raw = fmaxf(hw_amax / 15.0f, 1e-6f);
        uint16_t hw_scale_bits = round_up_nonneg_fp16_bits(hw_step_raw);
        float hw_scale = __half2float(__ushort_as_half(hw_scale_bits));

        uint8_t* hw_dst = dst + (3 * Q + 32);
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            int ob = c * (BLOCK_W / 2) + lane * (R / 2);
            #pragma unroll
            for (int k = 0; k < R / 2; ++k) {
                float c0 = ceilf(hw_k[c][2 * k] / hw_scale);
                float c1 = ceilf(hw_k[c][2 * k + 1] / hw_scale);
                uint8_t u0 = static_cast<uint8_t>(fminf(fmaxf(c0, 0.0f), 15.0f)) & 0x0Fu;
                uint8_t u1 = static_cast<uint8_t>(fminf(fmaxf(c1, 0.0f), 15.0f)) & 0x0Fu;
                hw_dst[ob + k] = static_cast<uint8_t>(u0 | (u1 << 4));
            }
        }
        if (lane == 0) {
            store_u16_at(dst + (3 * Q + 22), hw_scale_bits);
        }
    }

    if (lane == 0) {
        store_u16_at(dst + (2 * Q + 2), ak_scale_bits);
        store_u16_at(dst + (2 * Q + 4), round_up_nonneg_fp16_bits(fmaxf(max_dist_k, 0.0f)));
        store_u16_at(dst + (2 * Q + 6), static_cast<uint16_t>(tok_count));
        store_u32_at(dst + (2 * Q + 8), static_cast<uint32_t>(group_dca_chunks[g]));
        uint32_t flags = (has_tail ? kFlagHasTail : 0u) | (has_box4 ? kFlagHasBox4 : 0u);
        store_u32_at(dst + (2 * Q + 12), flags);
        if (has_tail) {
            store_u16_at(dst + (3 * Q + 18), round_up_nonneg_fp16_bits(max_dist_v));
        }
    }
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS>
int32_t dispatch_index_formats(
    const uint8_t* sealed_k,
    const uint8_t* sealed_v,
    const float* signs,
    const int32_t* group_block_ids,
    const int32_t* dst_index_slots,
    const uint16_t* group_tok_counts,
    const int32_t* group_dca_chunks,
    uint8_t* index_entries,
    int32_t num_groups,
    int32_t num_kv_heads,
    int32_t max_slots,
    int32_t k_format,
    int32_t v_format,
    int32_t entry_bytes,
    cudaStream_t cu_stream
) {
    dim3 grid(num_groups, num_kv_heads, 1);
    dim3 block(32, 1, 1);
    if (k_format == 4 && v_format == 4) {
        sealkv_tiered_build_group_index_kernel<HEAD_DIM, BLOCK_W, CHUNKS, 4, 4><<<grid, block, 0, cu_stream>>>(
            sealed_k, sealed_v, signs, group_block_ids, dst_index_slots,
            group_tok_counts, group_dca_chunks, index_entries,
            num_groups, num_kv_heads, max_slots, entry_bytes
        );
    } else if (k_format == 4 && v_format == 2) {
        sealkv_tiered_build_group_index_kernel<HEAD_DIM, BLOCK_W, CHUNKS, 4, 2><<<grid, block, 0, cu_stream>>>(
            sealed_k, sealed_v, signs, group_block_ids, dst_index_slots,
            group_tok_counts, group_dca_chunks, index_entries,
            num_groups, num_kv_heads, max_slots, entry_bytes
        );
    } else if (k_format == 2 && v_format == 2) {
        sealkv_tiered_build_group_index_kernel<HEAD_DIM, BLOCK_W, CHUNKS, 2, 2><<<grid, block, 0, cu_stream>>>(
            sealed_k, sealed_v, signs, group_block_ids, dst_index_slots,
            group_tok_counts, group_dca_chunks, index_entries,
            num_groups, num_kv_heads, max_slots, entry_bytes
        );
    } else if (k_format == 104 && v_format == 102) {
        sealkv_tiered_build_group_index_kernel<HEAD_DIM, BLOCK_W, CHUNKS, 104, 102><<<grid, block, 0, cu_stream>>>(
            sealed_k, sealed_v, signs, group_block_ids, dst_index_slots,
            group_tok_counts, group_dca_chunks, index_entries,
            num_groups, num_kv_heads, max_slots, entry_bytes
        );
    } else {
        return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_sealkv_tiered_available(void) {
    return 1;
}

AYAKA_API int32_t ayaka_sealkv_tiered_build_group_index(
    const uint8_t* sealed_k,
    const uint8_t* sealed_v,
    const float* signs,
    const int32_t* group_block_ids,
    const int32_t* dst_index_slots,
    const uint16_t* group_tok_counts,
    const int32_t* group_dca_chunks,
    uint8_t* index_entries,
    int32_t num_groups,
    int32_t num_kv_heads,
    int32_t max_slots,
    int32_t head_dim,
    int32_t k_format,
    int32_t v_format,
    int32_t entry_bytes,
    void* stream
) {
    if (num_groups <= 0 || num_kv_heads <= 0) {
        return 0;
    }
    if (!sealed_k || !sealed_v || !signs || !group_block_ids || !dst_index_slots
        || !group_tok_counts || !group_dca_chunks || !index_entries) {
        return -1;
    }
    if (entry_bytes != entry_bytes_compact(head_dim)
        && entry_bytes != entry_bytes_tail(head_dim)
        && entry_bytes != entry_bytes_box4(head_dim)) {
        return -2;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (head_dim) {
        case 64:
            return dispatch_index_formats<64, 64, 1>(
                sealed_k, sealed_v, signs, group_block_ids, dst_index_slots,
                group_tok_counts, group_dca_chunks, index_entries,
                num_groups, num_kv_heads, max_slots, k_format, v_format, entry_bytes, cu_stream
            );
        case 128:
            return dispatch_index_formats<128, 128, 1>(
                sealed_k, sealed_v, signs, group_block_ids, dst_index_slots,
                group_tok_counts, group_dca_chunks, index_entries,
                num_groups, num_kv_heads, max_slots, k_format, v_format, entry_bytes, cu_stream
            );
        case 192:
            return dispatch_index_formats<192, 64, 3>(
                sealed_k, sealed_v, signs, group_block_ids, dst_index_slots,
                group_tok_counts, group_dca_chunks, index_entries,
                num_groups, num_kv_heads, max_slots, k_format, v_format, entry_bytes, cu_stream
            );
        case 256:
            return dispatch_index_formats<256, 256, 1>(
                sealed_k, sealed_v, signs, group_block_ids, dst_index_slots,
                group_tok_counts, group_dca_chunks, index_entries,
                num_groups, num_kv_heads, max_slots, k_format, v_format, entry_bytes, cu_stream
            );
        default:
            return -2;
    }
}

}  // extern "C"
