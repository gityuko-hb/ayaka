#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"
#include "ayaka_sealkv.cuh"
#include "ayaka_pairs.cuh"
#include <type_traits>

namespace {

using namespace ayaka::sealkv;

constexpr int kSealWarpsPerBlock = 2;  // Max SMEM = 2 * 16 * 256 * 4 = 32 KiB (< 48 KiB on all SMs)

template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int LAYOUT, int Format>
__global__ void sealkv_seal_blocks_kernel(
    const void* __restrict__ raw_cache,
    const float* __restrict__ signs,
    const int32_t* __restrict__ src_block_ids,
    const int32_t* __restrict__ dst_block_ids,
    uint8_t* __restrict__ sealed_cache,
    int32_t num_seal,
    int32_t num_kv_heads,
    int32_t dtype,
    int64_t raw_layer_stride_elems,
    int64_t sealed_layer_stride_bytes
) {
    constexpr int BITS = Format % 100;
    constexpr int R = BLOCK_W / 32;
    const float inv_sqrt_block = rsqrtf(static_cast<float>(BLOCK_W));
    const int32_t blk_bytes = block_total_bytes(HEAD_DIM, BITS);
    const int32_t scales_off = block_scales_offset(HEAD_DIM, BITS);
    const int32_t mean_codes_off = block_mean_codes_offset(HEAD_DIM, BITS);
    const int32_t mean_scale_off = block_mean_scale_offset(HEAD_DIM, BITS);
    const int32_t row_code_bytes = (HEAD_DIM * BITS) >> 3;

    __shared__ float smem_rot[kSealWarpsPerBlock][kBlockSize][HEAD_DIM];

    const int32_t layer_id = static_cast<int32_t>(blockIdx.y);
    const int64_t raw_layer_off = static_cast<int64_t>(layer_id) * raw_layer_stride_elems;
    uint8_t* sealed_layer_base = sealed_cache
        + static_cast<int64_t>(layer_id) * sealed_layer_stride_bytes;

    int warp_in_cta = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t global_warp = static_cast<int64_t>(blockIdx.x) * kSealWarpsPerBlock + warp_in_cta;
    int64_t total_work = static_cast<int64_t>(num_seal) * num_kv_heads;
    if (global_warp >= total_work) {
        return;
    }

    int32_t item = static_cast<int32_t>(global_warp / num_kv_heads);
    int32_t kv_h = static_cast<int32_t>(global_warp % num_kv_heads);
    int32_t src_blk = src_block_ids[item];
    int32_t dst_blk = dst_block_ids[item];
    if (src_blk <= 0 || dst_blk <= 0) {
        return;
    }

    // 1. Load 16 tokens, apply orthonormal RHT, stage into per-warp SMEM.
    for (int t = 0; t < kBlockSize; ++t) {
        int64_t tok_base;
        if constexpr (LAYOUT == AYAKA_LAYOUT_NHD) {
            tok_base = raw_layer_off + ((static_cast<int64_t>(src_blk) * kBlockSize + t) * num_kv_heads + kv_h) * HEAD_DIM;
        } else {
            tok_base = raw_layer_off + ((static_cast<int64_t>(src_blk) * num_kv_heads + kv_h) * kBlockSize + t) * HEAD_DIM;
        }
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            float v[R];
            int chunk_off = c * BLOCK_W + lane * R;
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                int col = chunk_off + j;
                v[j] = ayaka::load_as_f32(raw_cache, tok_base + col, dtype) * signs[col];
            }
            fwht_warp_block<R>(v, lane);
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                smem_rot[warp_in_cta][t][chunk_off + j] = v[j] * inv_sqrt_block;
            }
        }
    }
    __syncwarp();

    uint8_t* out_rec = sealed_layer_base
        + (static_cast<int64_t>(dst_blk) * num_kv_heads + kv_h) * blk_bytes;

    // 2. Deterministic pairwise FP32 block-mean reduction across the 16 rotated tokens.
    float mu[CHUNKS][R];
    float local_amax = 0.0f;
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int chunk_off = c * BLOCK_W + lane * R;
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            int col = chunk_off + j;
            float vals[kBlockSize];
            #pragma unroll
            for (int t = 0; t < kBlockSize; ++t) {
                vals[t] = smem_rot[warp_in_cta][t][col];
            }
            float m_val = pairwise_mean_16(vals);
            mu[c][j] = m_val;
            local_amax = fmaxf(local_amax, fabsf(m_val));
        }
    }

    float amax = warp_reduce_max(local_amax);
    float m_raw = (amax > 0.0f) ? fminf(amax / 7.0f, 65504.0f) : 0.0f;
    uint16_t m_bits = __half_as_ushort(__float2half(m_raw));
    float m_hat = __half2float(__ushort_as_half(m_bits));
    float inv_m = (m_hat > 0.0f) ? __frcp_rn(fmaxf(m_hat, 1e-7f)) : 0.0f;

    // Quantize mean record to INT4 offset-binary (u in [0..15]) and reconstruct mu_hat.
    float mu_hat[CHUNKS][R];
    uint8_t* mean_codes_dst = out_rec + mean_codes_off;
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int out_byte_base = c * (BLOCK_W / 2) + lane * (R / 2);
        #pragma unroll
        for (int k = 0; k < R / 2; ++k) {
            uint8_t u0 = 8u;
            uint8_t u1 = 8u;
            if (m_hat > 0.0f) {
                float q0 = fminf(fmaxf(nearbyintf(mu[c][2 * k] * inv_m), -7.0f), 7.0f);
                float q1 = fminf(fmaxf(nearbyintf(mu[c][2 * k + 1] * inv_m), -7.0f), 7.0f);
                u0 = static_cast<uint8_t>(static_cast<int>(q0) + 8) & 0x0Fu;
                u1 = static_cast<uint8_t>(static_cast<int>(q1) + 8) & 0x0Fu;
            }
            mean_codes_dst[out_byte_base + k] = static_cast<uint8_t>(u0 | (u1 << 4));
            mu_hat[c][2 * k] = m_hat * static_cast<float>(static_cast<int>(u0) - 8);
            mu_hat[c][2 * k + 1] = m_hat * static_cast<float>(static_cast<int>(u1) - 8);
        }
    }

    if (lane == 0) {
        out_rec[mean_scale_off + 0] = static_cast<uint8_t>(m_bits & 0xFFu);
        out_rec[mean_scale_off + 1] = static_cast<uint8_t>((m_bits >> 8) & 0xFFu);
        // Zero-fill 16-byte alignment padding for bit-exact RDMA transfers.
        for (int p = mean_scale_off + 2; p < blk_bytes; ++p) {
            out_rec[p] = 0u;
        }
    }

    // 3. Subtract mu_hat, compute per-token population std, quantize residuals via Lloyd-Max.
    for (int t = 0; t < kBlockSize; ++t) {
        float e[CHUNKS][R];
        float local_sq = 0.0f;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            int chunk_off = c * BLOCK_W + lane * R;
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                float diff = smem_rot[warp_in_cta][t][chunk_off + j] - mu_hat[c][j];
                e[c][j] = diff;
                // Match the separate FP32 multiply and add in the reference.
                local_sq = __fadd_rn(local_sq, __fmul_rn(diff, diff));
            }
        }
        float sq_sum = warp_reduce_sum(local_sq);
        float rho = __fsqrt_rn(sq_sum * (1.0f / static_cast<float>(HEAD_DIM)));
        float a_raw = (rho > 0.0f) ? fminf(rho, 65504.0f) : 0.0f;
        uint16_t a_bits = __half_as_ushort(__float2half(a_raw));
        float a_hat = __half2float(__ushort_as_half(a_bits));
        // rcp.approx can flip a Lloyd-Max bin at a threshold (even at a
        // distance of one FP32 ULP). Keep fast math elsewhere in the kernel.
        float inv_a = (a_hat > 0.0f) ? __frcp_rn(fmaxf(a_hat, 1e-7f)) : 0.0f;

        if (lane == 0) {
            out_rec[scales_off + t * 2 + 0] = static_cast<uint8_t>(a_bits & 0xFFu);
            out_rec[scales_off + t * 2 + 1] = static_cast<uint8_t>((a_bits >> 8) & 0xFFu);
        }

        uint8_t* row_codes = out_rec + t * row_code_bytes;
        if constexpr (Format >= 100) {
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                int first = c * BLOCK_W + lane * R;
                uint32_t word = 0;
                #pragma unroll
                for (int j = 0; j < R; j += 2) {
                    uint32_t code = nearest_pair<BITS>(e[c][j] * inv_a, e[c][j+1] * inv_a);
                    word |= code << (j * BITS);
                }
                if constexpr (BITS == 2 && R == 2) {
                    int next = __shfl_xor_sync(0xffffffffu, word, 1);
                    if (!(lane & 1)) row_codes[first / 4] = word | (next << 4);
                } else {
                    #pragma unroll
                    for (int j = 0; j < R * BITS / 8; j++)
                        row_codes[first * BITS / 8 + j] = word >> (8 * j);
                }
            }
        } else if constexpr (BITS == 4) {
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                int out_byte_base = c * (BLOCK_W / 2) + lane * (R / 2);
                #pragma unroll
                for (int k = 0; k < R / 2; ++k) {
                    uint8_t u0 = quantize_lm4(e[c][2 * k] * inv_a);
                    uint8_t u1 = quantize_lm4(e[c][2 * k + 1] * inv_a);
                    row_codes[out_byte_base + k] = static_cast<uint8_t>((u0 & 0x0Fu) | ((u1 & 0x0Fu) << 4));
                }
            }
        } else {
            // BITS == 2: 4 values per byte (LSB-first: u0 | u1<<2 | u2<<4 | u3<<6)
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                if constexpr (R == 2) {
                    uint8_t u0 = quantize_lm2(e[c][0] * inv_a);
                    uint8_t u1 = quantize_lm2(e[c][1] * inv_a);
                    uint8_t pair = static_cast<uint8_t>((u0 & 0x03u) | ((u1 & 0x03u) << 2));
                    uint8_t partner = static_cast<uint8_t>(
                        __shfl_xor_sync(0xFFFFFFFFu, static_cast<int>(pair), 1)
                    );
                    if ((lane & 1) == 0) {
                        row_codes[c * (BLOCK_W / 4) + (lane >> 1)] =
                            static_cast<uint8_t>(pair | (partner << 4));
                    }
                } else {
                    int out_byte_base = c * (BLOCK_W / 4) + lane * (R / 4);
                    #pragma unroll
                    for (int k = 0; k < R / 4; ++k) {
                        uint8_t u0 = quantize_lm2(e[c][4 * k + 0] * inv_a);
                        uint8_t u1 = quantize_lm2(e[c][4 * k + 1] * inv_a);
                        uint8_t u2 = quantize_lm2(e[c][4 * k + 2] * inv_a);
                        uint8_t u3 = quantize_lm2(e[c][4 * k + 3] * inv_a);
                        row_codes[out_byte_base + k] = static_cast<uint8_t>(
                            (u0 & 0x03u) | ((u1 & 0x03u) << 2) | ((u2 & 0x03u) << 4) | ((u3 & 0x03u) << 6)
                        );
                    }
                }
            }
        }
    }
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int LAYOUT, int Format>
__global__ void sealkv_unseal_blocks_kernel(
    const uint8_t* __restrict__ sealed_cache,
    const float* __restrict__ signs,
    const int32_t* __restrict__ src_block_ids,
    const int32_t* __restrict__ dst_block_ids,
    void* __restrict__ raw_cache,
    int32_t num_unseal,
    int32_t num_kv_heads,
    int32_t dtype
) {
    constexpr int BITS = Format % 100;
    constexpr int R = BLOCK_W / 32;
    constexpr int kUnsealWarps = 4;
    const float inv_sqrt_block = rsqrtf(static_cast<float>(BLOCK_W));
    const int32_t blk_bytes = block_total_bytes(HEAD_DIM, BITS);
    const int32_t scales_off = block_scales_offset(HEAD_DIM, BITS);
    const int32_t mean_codes_off = block_mean_codes_offset(HEAD_DIM, BITS);
    const int32_t mean_scale_off = block_mean_scale_offset(HEAD_DIM, BITS);
    const int32_t row_code_bytes = (HEAD_DIM * BITS) >> 3;

    int warp_in_cta = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t global_warp = static_cast<int64_t>(blockIdx.x) * kUnsealWarps + warp_in_cta;
    int64_t total_work = static_cast<int64_t>(num_unseal) * num_kv_heads;
    if (global_warp >= total_work) {
        return;
    }

    int32_t item = static_cast<int32_t>(global_warp / num_kv_heads);
    int32_t kv_h = static_cast<int32_t>(global_warp % num_kv_heads);
    int32_t src_blk = src_block_ids[item];
    int32_t dst_blk = dst_block_ids[item];
    if (src_blk <= 0 || dst_blk <= 0) {
        return;
    }

    const uint32_t pairs = BITS == 4 ? octant32[lane] : free16[lane & 15];
    float lut4_reg = kLloydMax4[lane & 15];
    float lut2_reg = kLloydMax2[lane & 3];

    const uint8_t* rec = sealed_cache
        + (static_cast<int64_t>(src_blk) * num_kv_heads + kv_h) * blk_bytes;

    // Load block mean record once.
    float m_hat = load_fp16_at(rec + mean_scale_off);
    float mu_hat[CHUNKS][R];
    const uint8_t* mean_codes = rec + mean_codes_off;
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int in_byte_base = c * (BLOCK_W / 2) + lane * (R / 2);
        #pragma unroll
        for (int k = 0; k < R / 2; ++k) {
            uint8_t packed = mean_codes[in_byte_base + k];
            int q0 = static_cast<int>(packed & 0x0Fu) - 8;
            int q1 = static_cast<int>((packed >> 4) & 0x0Fu) - 8;
            mu_hat[c][2 * k] = m_hat * static_cast<float>(q0);
            mu_hat[c][2 * k + 1] = m_hat * static_cast<float>(q1);
        }
    }

    for (int t = 0; t < kBlockSize; ++t) {
        float a_hat = load_fp16_at(rec + scales_off + t * 2);
        const uint8_t* row_codes = rec + t * row_code_bytes;

        int64_t tok_base;
        if constexpr (LAYOUT == AYAKA_LAYOUT_NHD) {
            tok_base = ((static_cast<int64_t>(dst_blk) * kBlockSize + t) * num_kv_heads + kv_h) * HEAD_DIM;
        } else {
            tok_base = ((static_cast<int64_t>(dst_blk) * num_kv_heads + kv_h) * kBlockSize + t) * HEAD_DIM;
        }

        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            float v[R];
            if constexpr (Format >= 100) {
                load_pairs<BITS>(row_codes, pairs, c * BLOCK_W + lane * R, v);
                #pragma unroll
                for (int j = 0; j < R; ++j)
                    v[j] = __fadd_rn(__fmul_rn(a_hat, v[j]), mu_hat[c][j]);
            } else if constexpr (BITS == 4) {
                int in_byte_base = c * (BLOCK_W / 2) + lane * (R / 2);
                #pragma unroll
                for (int k = 0; k < R / 2; ++k) {
                    uint8_t packed = row_codes[in_byte_base + k];
                    float z0 = dequantize_lm4(lut4_reg, static_cast<int>(packed & 0x0Fu));
                    float z1 = dequantize_lm4(lut4_reg, static_cast<int>((packed >> 4) & 0x0Fu));
                    v[2 * k] = a_hat * z0 + mu_hat[c][2 * k];
                    v[2 * k + 1] = a_hat * z1 + mu_hat[c][2 * k + 1];
                }
            } else {
                if constexpr (R == 2) {
                    uint8_t packed = row_codes[c * (BLOCK_W / 4) + (lane >> 1)];
                    int shift = (lane & 1) * 4;
                    int c0 = static_cast<int>((packed >> shift) & 0x03u);
                    int c1 = static_cast<int>((packed >> (shift + 2)) & 0x03u);
                    v[0] = a_hat * dequantize_lm2(lut2_reg, c0) + mu_hat[c][0];
                    v[1] = a_hat * dequantize_lm2(lut2_reg, c1) + mu_hat[c][1];
                } else {
                    int in_byte_base = c * (BLOCK_W / 4) + lane * (R / 4);
                    #pragma unroll
                    for (int k = 0; k < R / 4; ++k) {
                        uint8_t packed = row_codes[in_byte_base + k];
                        v[4 * k + 0] = a_hat * dequantize_lm2(lut2_reg, static_cast<int>(packed & 0x03u)) + mu_hat[c][4 * k + 0];
                        v[4 * k + 1] = a_hat * dequantize_lm2(lut2_reg, static_cast<int>((packed >> 2) & 0x03u)) + mu_hat[c][4 * k + 1];
                        v[4 * k + 2] = a_hat * dequantize_lm2(lut2_reg, static_cast<int>((packed >> 4) & 0x03u)) + mu_hat[c][4 * k + 2];
                        v[4 * k + 3] = a_hat * dequantize_lm2(lut2_reg, static_cast<int>((packed >> 6) & 0x03u)) + mu_hat[c][4 * k + 3];
                    }
                }
            }
            fwht_warp_block<R>(v, lane);
            int chunk_off = c * BLOCK_W + lane * R;
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                int col = chunk_off + j;
                float restored = (v[j] * inv_sqrt_block) * signs[col];
                ayaka::store_from_f32(raw_cache, tok_base + col, restored, dtype);
            }
        }
    }
}

// Vectorized 16-byte coalesced RDMA slab gather (one CTA per block).
__global__ void sealkv_rdma_pack_kernel(
    const uint8_t* __restrict__ sealed_cache,
    const int32_t* __restrict__ block_ids,
    uint8_t* __restrict__ rdma_slab,
    int32_t num_blocks,
    int32_t block_stride_bytes,
    int32_t aligned_stride_bytes
) {
    int32_t idx = blockIdx.x;
    if (idx >= num_blocks) {
        return;
    }
    int32_t pid = block_ids[idx];
    uint8_t* dst = rdma_slab + static_cast<int64_t>(idx) * aligned_stride_bytes;
    if (pid <= 0) {
        for (int32_t b = threadIdx.x; b < aligned_stride_bytes; b += blockDim.x) {
            dst[b] = 0u;
        }
        return;
    }
    const uint8_t* src = sealed_cache + static_cast<int64_t>(pid) * block_stride_bytes;

    int32_t vec_copy = block_stride_bytes >> 4;
    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    uint4* dst_v = reinterpret_cast<uint4*>(dst);
    for (int32_t i = threadIdx.x; i < vec_copy; i += blockDim.x) {
        dst_v[i] = src_v[i];
    }
    for (int32_t b = (vec_copy << 4) + threadIdx.x; b < block_stride_bytes; b += blockDim.x) {
        dst[b] = src[b];
    }
    // Zero-pad tail to aligned_stride_bytes (e.g., 4 KiB page boundary for NVMe/RoCEv2).
    for (int32_t b = block_stride_bytes + threadIdx.x; b < aligned_stride_bytes; b += blockDim.x) {
        dst[b] = 0u;
    }
}

__global__ void sealkv_rdma_unpack_kernel(
    const uint8_t* __restrict__ rdma_slab,
    const int32_t* __restrict__ block_ids,
    uint8_t* __restrict__ sealed_cache,
    int32_t num_blocks,
    int32_t block_stride_bytes,
    int32_t aligned_stride_bytes
) {
    int32_t idx = blockIdx.x;
    if (idx >= num_blocks) {
        return;
    }
    int32_t pid = block_ids[idx];
    if (pid <= 0) {
        return;
    }
    const uint8_t* src = rdma_slab + static_cast<int64_t>(idx) * aligned_stride_bytes;
    uint8_t* dst = sealed_cache + static_cast<int64_t>(pid) * block_stride_bytes;

    int32_t vec_copy = block_stride_bytes >> 4;
    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    uint4* dst_v = reinterpret_cast<uint4*>(dst);
    for (int32_t i = threadIdx.x; i < vec_copy; i += blockDim.x) {
        dst_v[i] = src_v[i];
    }
    for (int32_t b = (vec_copy << 4) + threadIdx.x; b < block_stride_bytes; b += blockDim.x) {
        dst[b] = src[b];
    }
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int BITS>
void dispatch_seal_layout(
    const void* raw_cache,
    const float* signs,
    const int32_t* src_block_ids,
    const int32_t* dst_block_ids,
    uint8_t* sealed_cache,
    int32_t num_layers,
    int32_t num_seal,
    int32_t num_kv_heads,
    int32_t layout,
    int32_t dtype,
    int64_t raw_layer_stride_elems,
    int64_t sealed_layer_stride_bytes,
    cudaStream_t cu_stream
) {
    int64_t total_warps = static_cast<int64_t>(num_seal) * num_kv_heads;
    int blocks = static_cast<int>((total_warps + kSealWarpsPerBlock - 1) / kSealWarpsPerBlock);
    dim3 grid(blocks, num_layers, 1);
    int threads = kSealWarpsPerBlock * 32;
    if (layout == AYAKA_LAYOUT_NHD) {
        sealkv_seal_blocks_kernel<HEAD_DIM, BLOCK_W, CHUNKS, AYAKA_LAYOUT_NHD, BITS>
            <<<grid, threads, 0, cu_stream>>>(
                raw_cache, signs, src_block_ids, dst_block_ids, sealed_cache,
                num_seal, num_kv_heads, dtype,
                raw_layer_stride_elems, sealed_layer_stride_bytes
            );
    } else {
        sealkv_seal_blocks_kernel<HEAD_DIM, BLOCK_W, CHUNKS, AYAKA_LAYOUT_HND, BITS>
            <<<grid, threads, 0, cu_stream>>>(
                raw_cache, signs, src_block_ids, dst_block_ids, sealed_cache,
                num_seal, num_kv_heads, dtype,
                raw_layer_stride_elems, sealed_layer_stride_bytes
            );
    }
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int BITS>
void dispatch_unseal_layout(
    const uint8_t* sealed_cache,
    const float* signs,
    const int32_t* src_block_ids,
    const int32_t* dst_block_ids,
    void* raw_cache,
    int32_t num_unseal,
    int32_t num_kv_heads,
    int32_t layout,
    int32_t dtype,
    cudaStream_t cu_stream
) {
    constexpr int kUnsealWarps = 4;
    int64_t total_warps = static_cast<int64_t>(num_unseal) * num_kv_heads;
    int blocks = static_cast<int>((total_warps + kUnsealWarps - 1) / kUnsealWarps);
    int threads = kUnsealWarps * 32;
    if (layout == AYAKA_LAYOUT_NHD) {
        sealkv_unseal_blocks_kernel<HEAD_DIM, BLOCK_W, CHUNKS, AYAKA_LAYOUT_NHD, BITS>
            <<<blocks, threads, 0, cu_stream>>>(
                sealed_cache, signs, src_block_ids, dst_block_ids, raw_cache,
                num_unseal, num_kv_heads, dtype
            );
    } else {
        sealkv_unseal_blocks_kernel<HEAD_DIM, BLOCK_W, CHUNKS, AYAKA_LAYOUT_HND, BITS>
            <<<blocks, threads, 0, cu_stream>>>(
                sealed_cache, signs, src_block_ids, dst_block_ids, raw_cache,
                num_unseal, num_kv_heads, dtype
            );
    }
}

}  // namespace

extern "C" {

// Capability probe. Older libraries must never decode pair records as scalars.
AYAKA_API int32_t ayaka_sealkv_pair_v2() { return 1; }

AYAKA_API int32_t ayaka_sealkv_block_bytes(int32_t head_dim, int32_t bits) {
    if ((head_dim != 64 && head_dim != 128 && head_dim != 192 && head_dim != 256) ||
        (bits != 2 && bits != 4)) {
        return -1;
    }
    return ayaka::sealkv::block_total_bytes(head_dim, bits);
}

AYAKA_API int32_t ayaka_sealkv_seal_blocks_batched(
    const void* raw_cache,
    const float* signs,
    const int32_t* src_block_ids,
    const int32_t* dst_block_ids,
    uint8_t* sealed_cache,
    int32_t num_layers,
    int32_t num_seal,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t layout,
    int32_t dtype,
    int32_t bits,
    int64_t raw_layer_stride_elems,
    int64_t sealed_layer_stride_bytes,
    void* stream
) {
    if (num_seal <= 0 || num_layers <= 0) {
        return 0;
    }
    if (!raw_cache || !signs || !src_block_ids || !dst_block_ids || !sealed_cache) {
        return -1;
    }
    if (num_kv_heads <= 0 || (layout != AYAKA_LAYOUT_NHD && layout != AYAKA_LAYOUT_HND)) {
        return -2;
    }
    if (bits != 4 && bits != 2 && bits != 104 && bits != 102) {
        return -2;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    auto dispatch = [&](auto tag) -> int32_t {
        constexpr int format = decltype(tag)::value;
        switch (head_dim) {
            case 64:
                dispatch_seal_layout<64, 64, 1, format>(raw_cache, signs, src_block_ids, dst_block_ids, sealed_cache, num_layers, num_seal, num_kv_heads, layout, dtype, raw_layer_stride_elems, sealed_layer_stride_bytes, cu_stream);
                break;
            case 128:
                dispatch_seal_layout<128, 128, 1, format>(raw_cache, signs, src_block_ids, dst_block_ids, sealed_cache, num_layers, num_seal, num_kv_heads, layout, dtype, raw_layer_stride_elems, sealed_layer_stride_bytes, cu_stream);
                break;
            case 192:
                dispatch_seal_layout<192, 64, 3, format>(raw_cache, signs, src_block_ids, dst_block_ids, sealed_cache, num_layers, num_seal, num_kv_heads, layout, dtype, raw_layer_stride_elems, sealed_layer_stride_bytes, cu_stream);
                break;
            case 256:
                dispatch_seal_layout<256, 256, 1, format>(raw_cache, signs, src_block_ids, dst_block_ids, sealed_cache, num_layers, num_seal, num_kv_heads, layout, dtype, raw_layer_stride_elems, sealed_layer_stride_bytes, cu_stream);
                break;
            default:
                return -2;
        }
        return 0;
    };
    int status;
    switch (bits) {
        case 104: status = dispatch(std::integral_constant<int, 104>{}); break;
        case 102: status = dispatch(std::integral_constant<int, 102>{}); break;
        case 4: status = dispatch(std::integral_constant<int, 4>{}); break;
        default: status = dispatch(std::integral_constant<int, 2>{}); break;
    }
    if (status) return status;
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

AYAKA_API int32_t ayaka_sealkv_seal_blocks(
    const void* raw_cache,
    const float* signs,
    const int32_t* src_block_ids,
    const int32_t* dst_block_ids,
    uint8_t* sealed_cache,
    int32_t num_seal,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t layout,
    int32_t dtype,
    int32_t bits,
    void* stream
) {
    return ayaka_sealkv_seal_blocks_batched(
        raw_cache, signs, src_block_ids, dst_block_ids, sealed_cache,
        1, num_seal, num_kv_heads, head_dim, layout, dtype, bits,
        0, 0, stream
    );
}

AYAKA_API int32_t ayaka_sealkv_unseal_blocks(
    const uint8_t* sealed_cache,
    const float* signs,
    const int32_t* src_block_ids,
    const int32_t* dst_block_ids,
    void* raw_cache,
    int32_t num_unseal,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t layout,
    int32_t dtype,
    int32_t bits,
    void* stream
) {
    if (num_unseal <= 0) {
        return 0;
    }
    if (!sealed_cache || !signs || !src_block_ids || !dst_block_ids || !raw_cache) {
        return -1;
    }
    if (num_kv_heads <= 0 || (layout != AYAKA_LAYOUT_NHD && layout != AYAKA_LAYOUT_HND)) {
        return -2;
    }
    if (bits != 4 && bits != 2 && bits != 104 && bits != 102) {
        return -2;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    auto dispatch = [&](auto tag) -> int32_t {
        constexpr int format = decltype(tag)::value;
        switch (head_dim) {
            case 64:
                dispatch_unseal_layout<64, 64, 1, format>(sealed_cache, signs, src_block_ids, dst_block_ids, raw_cache, num_unseal, num_kv_heads, layout, dtype, cu_stream);
                break;
            case 128:
                dispatch_unseal_layout<128, 128, 1, format>(sealed_cache, signs, src_block_ids, dst_block_ids, raw_cache, num_unseal, num_kv_heads, layout, dtype, cu_stream);
                break;
            case 192:
                dispatch_unseal_layout<192, 64, 3, format>(sealed_cache, signs, src_block_ids, dst_block_ids, raw_cache, num_unseal, num_kv_heads, layout, dtype, cu_stream);
                break;
            case 256:
                dispatch_unseal_layout<256, 256, 1, format>(sealed_cache, signs, src_block_ids, dst_block_ids, raw_cache, num_unseal, num_kv_heads, layout, dtype, cu_stream);
                break;
            default:
                return -2;
        }
        return 0;
    };
    int status;
    switch (bits) {
        case 104: status = dispatch(std::integral_constant<int, 104>{}); break;
        case 102: status = dispatch(std::integral_constant<int, 102>{}); break;
        case 4: status = dispatch(std::integral_constant<int, 4>{}); break;
        default: status = dispatch(std::integral_constant<int, 2>{}); break;
    }
    if (status) return status;
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

AYAKA_API int32_t ayaka_sealkv_rdma_pack_blocks(
    const uint8_t* sealed_cache,
    const int32_t* block_ids,
    uint8_t* rdma_slab,
    int32_t num_blocks,
    int32_t block_stride_bytes,
    int32_t aligned_stride_bytes,
    void* stream
) {
    if (num_blocks <= 0) {
        return 0;
    }
    if (!sealed_cache || !block_ids || !rdma_slab) {
        return -1;
    }
    if (block_stride_bytes <= 0 || aligned_stride_bytes < block_stride_bytes) {
        return -2;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    sealkv_rdma_pack_kernel<<<num_blocks, 256, 0, cu_stream>>>(
        sealed_cache, block_ids, rdma_slab, num_blocks, block_stride_bytes, aligned_stride_bytes
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

AYAKA_API int32_t ayaka_sealkv_rdma_unpack_blocks(
    const uint8_t* rdma_slab,
    const int32_t* block_ids,
    uint8_t* sealed_cache,
    int32_t num_blocks,
    int32_t block_stride_bytes,
    int32_t aligned_stride_bytes,
    void* stream
) {
    if (num_blocks <= 0) {
        return 0;
    }
    if (!rdma_slab || !block_ids || !sealed_cache) {
        return -1;
    }
    if (block_stride_bytes <= 0 || aligned_stride_bytes < block_stride_bytes) {
        return -2;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    sealkv_rdma_unpack_kernel<<<num_blocks, 256, 0, cu_stream>>>(
        rdma_slab, block_ids, sealed_cache, num_blocks, block_stride_bytes, aligned_stride_bytes
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // extern "C"
