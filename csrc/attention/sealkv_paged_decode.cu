#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_arch.cuh"
#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"
#include "ayaka_sealkv.cuh"
#include "ayaka_pairs.cuh"

namespace {

using namespace ayaka::sealkv;

constexpr int kDecodeWarps = 4;
constexpr int kDecodeThreads = kDecodeWarps * 32;

// Decode R elements of a single chunk directly from packed 4-bit codes via register-shuffle LUT
// (zero SMEM, zero bank conflicts on all SMs).
template <int BLOCK_W, int R>
__device__ __forceinline__ void load_lm4_chunk(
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

// Decode R elements of a single chunk directly from packed 2-bit codes via branchless ALU select
// (zero SMEM, zero shuffle).
__device__ __forceinline__ float decode_lm2_alu(uint32_t code) {
    float mag = (((code ^ (code >> 1)) & 1u) != 0u) ? 0.4527800f : 1.5104176f;
    return ((code & 2u) != 0u) ? mag : -mag;
}

template <int BLOCK_W, int R>
__device__ __forceinline__ void load_lm2_chunk(
    const uint8_t* __restrict__ row_codes,
    int c,
    int lane,
    float (&z)[R]
) {
    if constexpr (R == 2) {
        uint8_t p = row_codes[c * (BLOCK_W / 4) + (lane >> 1)];
        int shift = (lane & 1) * 4;
        z[0] = decode_lm2_alu((p >> shift) & 0x03u);
        z[1] = decode_lm2_alu((p >> (shift + 2)) & 0x03u);
    } else if constexpr (R == 4) {
        uint8_t p = row_codes[c * (BLOCK_W / 4) + lane];
        z[0] = decode_lm2_alu(p & 0x03u);
        z[1] = decode_lm2_alu((p >> 2) & 0x03u);
        z[2] = decode_lm2_alu((p >> 4) & 0x03u);
        z[3] = decode_lm2_alu((p >> 6) & 0x03u);
    } else {
        uint16_t p = reinterpret_cast<const uint16_t*>(row_codes + c * (BLOCK_W / 4))[lane];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            z[j] = decode_lm2_alu((p >> (j * 2)) & 0x03u);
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

template <int K_BLK_BYTES, int V_BLK_BYTES>
__device__ __forceinline__ void sealkv_cp_async_block(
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

template <int R>
__device__ __forceinline__ void load_raw_vec(
    const void* __restrict__ ptr, int64_t idx, int32_t dtype, float (&dst)[R]
) {
    if (dtype == AYAKA_DTYPE_BF16) {
        const auto* p = reinterpret_cast<const __nv_bfloat16*>(ptr) + idx;
        if constexpr (R == 2) {
            const uint32_t raw = *reinterpret_cast<const uint32_t*>(p);
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
            dst[0] = f.x;
            dst[1] = f.y;
        } else if constexpr (R == 4) {
            const uint2 raw = *reinterpret_cast<const uint2*>(p);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            dst[0] = f0.x;
            dst[1] = f0.y;
            dst[2] = f1.x;
            dst[3] = f1.y;
        } else {
            const uint4 raw = *reinterpret_cast<const uint4*>(p);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
            dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
        }
        return;
    }
    if (dtype == AYAKA_DTYPE_FP16) {
        const auto* p = reinterpret_cast<const __half*>(ptr) + idx;
        if constexpr (R == 2) {
            const uint32_t raw = *reinterpret_cast<const uint32_t*>(p);
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&raw));
            dst[0] = f.x;
            dst[1] = f.y;
        } else if constexpr (R == 4) {
            const uint2 raw = *reinterpret_cast<const uint2*>(p);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            dst[0] = f0.x;
            dst[1] = f0.y;
            dst[2] = f1.x;
            dst[3] = f1.y;
        } else {
            const uint4 raw = *reinterpret_cast<const uint4*>(p);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
            dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
            dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
        }
        return;
    }
    const auto* p = reinterpret_cast<const float*>(ptr) + idx;
    #pragma unroll
    for (int j = 0; j < R; ++j) {
        dst[j] = p[j];
    }
}

// Single-launch atomic arrive + Last-CTA-Reduces for SealKV Split-KV.
// Called by every split CTA of (blockIdx.x, blockIdx.y) after its partial_o/m/l are written,
// including kv_len <= 0 and idle splits (blk_start >= blk_end), so the counter always reaches
// num_splits and is reset to 0 before the launch ends.
template <int HEAD_DIM, int G_TILE>
__device__ __forceinline__ void sealkv_arrive_and_reduce(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    int32_t* __restrict__ counters,
    const float* __restrict__ sinks,
    void* __restrict__ out,
    float* __restrict__ out_m,
    float* __restrict__ out_l,
    int b,
    int h_base,
    int heads,
    int kv_len,
    int32_t num_heads,
    int32_t num_splits,
    int32_t dtype,
    int tid
) {
    __shared__ int s_arrived;
    const int tile_id = b * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        s_arrived = ayaka::ptx::atomic_add_acquire(&counters[tile_id], 1) + 1;
    }
    __syncthreads();
    if (s_arrived != num_splits) {
        return;
    }
    if (tid == 0) {
        counters[tile_id] = 0;
    }
    if (kv_len <= 0) {
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            if (g >= heads) {
                break;
            }
            int64_t bh_idx = static_cast<int64_t>(b) * num_heads + (h_base + g);
            if (tid == 0) {
                if (out_m) out_m[bh_idx] = -FLT_MAX;
                if (out_l) out_l[bh_idx] = 0.0f;
            }
            int64_t out_base = bh_idx * HEAD_DIM;
            for (int d = tid; d < HEAD_DIM; d += kDecodeThreads) {
                ayaka::store_from_f32(out, out_base + d, 0.0f, dtype);
            }
        }
        return;
    }

    constexpr int kDimVec4 = HEAD_DIM / 4;
    constexpr int kMaxFastSplits = 16;
    __shared__ float s_pm[G_TILE][kMaxFastSplits];
    __shared__ float s_pl[G_TILE][kMaxFastSplits];
    __shared__ float s_sc[G_TILE][kMaxFastSplits];
    __shared__ float s_inv_l[G_TILE];
    if (num_splits <= kMaxFastSplits) {
        for (int idx = tid; idx < heads * num_splits; idx += kDecodeThreads) {
            const int g = idx / num_splits;
            const int s = idx % num_splits;
            const int64_t p = (static_cast<int64_t>(b) * num_heads + (h_base + g)) * num_splits + s;
            s_pm[g][s] = ayaka::ptx::ld_global_cg_f32(partial_m + p);
            s_pl[g][s] = ayaka::ptx::ld_global_cg_f32(partial_l + p);
        }
        __syncthreads();
        if (tid < heads) {
            const int g = tid;
            const int h = h_base + g;
            const int64_t bh_idx = static_cast<int64_t>(b) * num_heads + h;
            float mg = -FLT_MAX;
            for (int s = 0; s < num_splits; ++s) {
                if (s_pl[g][s] > 0.0f) {
                    mg = fmaxf(mg, s_pm[g][s]);
                }
            }
            if (sinks != nullptr) {
                mg = fmaxf(mg, sinks[h]);
            }
            float lg = 0.0f;
            for (int s = 0; s < num_splits; ++s) {
                const float ls = s_pl[g][s];
                float sc = 0.0f;
                if (ls > 0.0f && mg > -FLT_MAX) {
                    sc = __expf(s_pm[g][s] - mg);
                    lg += ls * sc;
                }
                s_sc[g][s] = sc;
            }
            if (sinks != nullptr && mg > -FLT_MAX) {
                lg += __expf(sinks[h] - mg);
            }
            s_inv_l[g] = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
            if (out_m) out_m[bh_idx] = (lg > 0.0f) ? mg : -FLT_MAX;
            if (out_l) out_l[bh_idx] = lg;
        }
        __syncthreads();
        const float4* po4 = reinterpret_cast<const float4*>(partial_o);
        for (int at = tid; at < heads * kDimVec4; at += kDecodeThreads) {
            const int g = at / kDimVec4;
            const int d4 = at % kDimVec4;
            const int64_t bh_idx = static_cast<int64_t>(b) * num_heads + (h_base + g);
            const int64_t base_split = bh_idx * num_splits;
            const float inv_l = s_inv_l[g];
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int s = 0; s < num_splits; ++s) {
                const float sc = s_sc[g][s];
                if (sc != 0.0f) {
                    const float4 v = ayaka::ptx::ld_global_cg(po4 + (base_split + s) * kDimVec4 + d4);
                    a0 += v.x * sc;
                    a1 += v.y * sc;
                    a2 += v.z * sc;
                    a3 += v.w * sc;
                }
            }
            const int64_t out_base = bh_idx * HEAD_DIM + d4 * 4;
            ayaka::store_from_f32(out, out_base + 0, a0 * inv_l, dtype);
            ayaka::store_from_f32(out, out_base + 1, a1 * inv_l, dtype);
            ayaka::store_from_f32(out, out_base + 2, a2 * inv_l, dtype);
            ayaka::store_from_f32(out, out_base + 3, a3 * inv_l, dtype);
        }
        return;
    }

    __shared__ float s_mg_fb;
    __shared__ float s_inv_l_fb;
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        if (g >= heads) {
            break;
        }
        int h = h_base + g;
        int64_t bh_idx = static_cast<int64_t>(b) * num_heads + h;
        int64_t base_split = bh_idx * num_splits;
        if (tid == 0) {
            float mg = -FLT_MAX;
            for (int s = 0; s < num_splits; ++s) {
                if (ayaka::ptx::ld_global_cg_f32(partial_l + base_split + s) > 0.0f) {
                    mg = fmaxf(mg, ayaka::ptx::ld_global_cg_f32(partial_m + base_split + s));
                }
            }
            if (sinks != nullptr) {
                mg = fmaxf(mg, sinks[h]);
            }
            float lg = 0.0f;
            for (int s = 0; s < num_splits; ++s) {
                float ls = ayaka::ptx::ld_global_cg_f32(partial_l + base_split + s);
                if (ls > 0.0f && mg > -FLT_MAX) {
                    lg += ls * __expf(ayaka::ptx::ld_global_cg_f32(partial_m + base_split + s) - mg);
                }
            }
            if (sinks != nullptr && mg > -FLT_MAX) {
                lg += __expf(sinks[h] - mg);
            }
            s_mg_fb = mg;
            s_inv_l_fb = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
            if (out_m) out_m[bh_idx] = (lg > 0.0f) ? mg : -FLT_MAX;
            if (out_l) out_l[bh_idx] = lg;
        }
        __syncthreads();
        float mg = s_mg_fb;
        float inv_l = s_inv_l_fb;
        int64_t out_base = bh_idx * HEAD_DIM;
        for (int d = tid; d < HEAD_DIM; d += kDecodeThreads) {
            float acc = 0.0f;
            for (int s = 0; s < num_splits; ++s) {
                float ls = ayaka::ptx::ld_global_cg_f32(partial_l + base_split + s);
                if (ls > 0.0f && mg > -FLT_MAX) {
                    float sc = __expf(ayaka::ptx::ld_global_cg_f32(partial_m + base_split + s) - mg);
                    acc += ayaka::ptx::ld_global_cg_f32(partial_o + (base_split + s) * HEAD_DIM + d) * sc;
                }
            }
            ayaka::store_from_f32(out, out_base + d, acc * inv_l, dtype);
        }
        if constexpr (G_TILE > 1) {
            __syncthreads();
        }
    }
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS, int KFormat, int VFormat, int G_TILE, bool WRITE_FINAL>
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
    int32_t* __restrict__ counters,
    void* __restrict__ out,
    float* __restrict__ out_m,
    float* __restrict__ out_l,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t raw_layout,
    int32_t dtype,
    float scale,
    int32_t window_size
) {
    ayaka::ptx::pdl_enter();
    constexpr int K_BITS = KFormat % 100;
    constexpr int V_BITS = VFormat % 100;
    constexpr int R = BLOCK_W / 32;
    constexpr int32_t k_row_bytes = (HEAD_DIM * K_BITS) >> 3;
    constexpr int32_t k_scales_off = kBlockSize * k_row_bytes;
    constexpr int32_t k_mean_codes_off = k_scales_off + kBlockSize * 2;
    constexpr int32_t k_mean_scale_off = k_mean_codes_off + (HEAD_DIM >> 1);
    constexpr int32_t k_blk_bytes = (k_mean_scale_off + 2 + 15) & ~15;

    constexpr int32_t v_row_bytes = (HEAD_DIM * V_BITS) >> 3;
    constexpr int32_t v_scales_off = kBlockSize * v_row_bytes;
    constexpr int32_t v_mean_codes_off = v_scales_off + kBlockSize * 2;
    constexpr int32_t v_mean_scale_off = v_mean_codes_off + (HEAD_DIM >> 1);
    constexpr int32_t v_blk_bytes = (v_mean_scale_off + 2 + 15) & ~15;
    constexpr int32_t kStageBytes = k_blk_bytes + v_blk_bytes;
    const float inv_sqrt_block = rsqrtf(static_cast<float>(BLOCK_W));

    const int group_size = num_heads / num_kv_heads;
    const int tiles = (group_size + G_TILE - 1) / G_TILE;
    const int kv_h = static_cast<int>(blockIdx.x) / tiles;
    const int h_base = kv_h * group_size + (static_cast<int>(blockIdx.x) % tiles) * G_TILE;
    const int heads = min(G_TILE, (kv_h + 1) * group_size - h_base);
    int b = blockIdx.y;
    int split_id = blockIdx.z;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    const uint32_t pair_k = octant32[lane];
    const uint32_t pair_v = free16[lane & 15];

    int kv_len = kv_lengths[b];
    if (kv_len <= 0) {
        if constexpr (WRITE_FINAL) {
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                if (g >= heads) {
                    break;
                }
                int64_t bh_idx = static_cast<int64_t>(b) * num_heads + (h_base + g);
                if (tid == 0) {
                    if (out_m) out_m[bh_idx] = -FLT_MAX;
                    if (out_l) out_l[bh_idx] = 0.0f;
                }
                int64_t out_base = bh_idx * HEAD_DIM;
                for (int d = tid; d < HEAD_DIM; d += kDecodeThreads) {
                    ayaka::store_from_f32(out, out_base + d, 0.0f, dtype);
                }
            }
        } else {
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                if (g >= heads) {
                    break;
                }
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
            if (counters != nullptr) {
                sealkv_arrive_and_reduce<HEAD_DIM, G_TILE>(
                    partial_o, partial_m, partial_l, counters, sinks, out, out_m, out_l,
                    b, h_base, heads, kv_len, num_heads, num_splits, dtype, tid
                );
            }
        }
        return;
    }

    // Register-resident 4-bit Lloyd-Max LUT (0 bytes SMEM, 0 bank conflicts).
    const float lut4_reg = (lane < 16) ? kLloydMax4[lane] : 0.0f;
    // Shared unrotated scaled queries (eliminates per-token FWHT on raw sink/window K blocks).
    __shared__ float smem_q_raw[G_TILE][HEAD_DIM];
    // Stage block scores in SMEM to prevent register spills across G_TILE query heads.
    __shared__ float smem_scores[kDecodeWarps][G_TILE][kBlockSize];
    // Per-warp 2-stage cp.async.cg double buffer for sealed (k_rec + v_rec) blocks.
    __shared__ alignas(16) uint8_t smem_rec[kDecodeWarps][2][kStageBytes];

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

    // Fast exit for idle splits when kv_len is shorter than num_splits blocks.
    if (blk_start >= blk_end) {
        if constexpr (!WRITE_FINAL) {
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                if (g >= heads) {
                    break;
                }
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
            if (counters != nullptr) {
                sealkv_arrive_and_reduce<HEAD_DIM, G_TILE>(
                    partial_o, partial_m, partial_l, counters, sinks, out, out_m, out_l,
                    b, h_base, heads, kv_len, num_heads, num_splits, dtype, tid
                );
            }
        }
        return;
    }

    // Load G_TILE query heads ONCE into both smem_q_raw (for zero-FWHT raw blocks) and q_rot.
    float q_rot[G_TILE][CHUNKS][R];
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        int h = h_base + (g < heads ? g : 0);
        int64_t q_base = (static_cast<int64_t>(b) * num_heads + h) * HEAD_DIM;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            int chunk_off = c * BLOCK_W + lane * R;
            float q_raw[R];
            load_raw_vec<R>(q, q_base + chunk_off, dtype, q_raw);
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                int col = chunk_off + j;
                float q_scaled = q_raw[j] * scale;
                if (warp_id == 0) {
                    smem_q_raw[g][col] = q_scaled;
                }
                q_rot[g][c][j] = q_scaled * __ldg(signs + col);
            }
            fwht_warp_block<R>(q_rot[g][c], lane);
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                q_rot[g][c][j] *= inv_sqrt_block;
            }
        }
    }
    __syncthreads();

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
    const bool can_cpasync =
        ((reinterpret_cast<uintptr_t>(sealed_k) | reinterpret_cast<uintptr_t>(sealed_v)) & 15u) == 0u;
    int stage = 0;
    bool prefetched = false;
    const int first_warp_blk = blk_start + warp_id;
    if (can_cpasync && first_warp_blk < blk_end) {
        int32_t e0 = __ldg(req_blocks + first_warp_blk);
        if (e0 < 0) {
            int64_t ps0 = static_cast<int64_t>(-e0);
            sealkv_cp_async_block<k_blk_bytes, v_blk_bytes>(
                smem_rec[warp_id][0],
                sealed_k + (ps0 * num_kv_heads + kv_h) * k_blk_bytes,
                sealed_v + (ps0 * num_kv_heads + kv_h) * v_blk_bytes,
                lane
            );
            ayaka::ptx::cp_async_commit();
            prefetched = true;
        }
    }

    // Each warp steps across logical 16-token blocks with 2-stage cp.async double-buffering!
    for (int blk_idx = first_warp_blk; blk_idx < blk_end; blk_idx += kDecodeWarps) {
        int32_t entry = __ldg(req_blocks + blk_idx);
        bool next_prefetched = false;
        const int next_blk = blk_idx + kDecodeWarps;
        if (can_cpasync && next_blk < blk_end) {
            int32_t e_next = __ldg(req_blocks + next_blk);
            if (e_next < 0) {
                int64_t ps_next = static_cast<int64_t>(-e_next);
                sealkv_cp_async_block<k_blk_bytes, v_blk_bytes>(
                    smem_rec[warp_id][stage ^ 1],
                    sealed_k + (ps_next * num_kv_heads + kv_h) * k_blk_bytes,
                    sealed_v + (ps_next * num_kv_heads + kv_h) * v_blk_bytes,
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

        int blk_tok_base = blk_idx * kBlockSize;
        int tok_lo = (win_start > blk_tok_base) ? (win_start - blk_tok_base) : 0;
        int tok_hi = kv_len - blk_tok_base;
        if (tok_hi > kBlockSize) {
            tok_hi = kBlockSize;
        }

        if (entry != 0 && tok_lo < tok_hi) {
            float m_blk[G_TILE];
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                m_blk[g] = -FLT_MAX;
            }

            if (entry < 0) {
                // === HOT PATH: Sealed BMS + RHT compressed block ===
                const uint8_t* k_rec;
                const uint8_t* v_rec;
                if (prefetched) {
                    k_rec = smem_rec[warp_id][stage];
                    v_rec = smem_rec[warp_id][stage] + k_blk_bytes;
                } else {
                    int64_t phys_sealed = static_cast<int64_t>(-entry);
                    k_rec = sealed_k + (phys_sealed * num_kv_heads + kv_h) * k_blk_bytes;
                    v_rec = sealed_v + (phys_sealed * num_kv_heads + kv_h) * v_blk_bytes;
                }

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
                    if constexpr (KFormat >= 100) {
                        load_pairs<K_BITS>(row_codes, pair_k, c * BLOCK_W + lane * R, z_k);
                    } else if constexpr (K_BITS == 4) {
                        load_lm4_chunk<BLOCK_W, R>(row_codes, lut4_reg, c, lane, z_k);
                    } else {
                        load_lm2_chunk<BLOCK_W, R>(row_codes, c, lane, z_k);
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

            // 3. Single block-level online softmax rescale + warp-parallel exp (1 SFU op per head!).
            const __half* v_scales = reinterpret_cast<const __half*>(v_rec + v_scales_off);
            float a_v_lane = (lane >= tok_lo && lane < tok_hi) ? __half2float(v_scales[lane]) : 0.0f;
            float wa_lane[G_TILE];
            float p_blk_sum[G_TILE];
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
                float w_l = (lane >= tok_lo && lane < tok_hi)
                    ? __expf(smem_scores[warp_id][g][lane] - new_m)
                    : 0.0f;
                p_blk_sum[g] = warp_reduce_sum(w_l);
                l_w[g] += p_blk_sum[g];
                wa_lane[g] = w_l * a_v_lane;
            }

            // 4. Accumulate compressed V residuals (decoded ONCE per token for all G_TILE heads!) + rank-1 BMS V-mean.
            #pragma unroll 1
            for (int t = tok_lo; t < tok_hi; ++t) {
                float wa[G_TILE];
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    wa[g] = __shfl_sync(0xFFFFFFFFu, wa_lane[g], t);
                }
                const uint8_t* row_codes = v_rec + t * v_row_bytes;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    float z_v[R];
                    if constexpr (VFormat >= 100) {
                        load_pairs<V_BITS>(row_codes, pair_v, c * BLOCK_W + lane * R, z_v);
                    } else if constexpr (V_BITS == 4) {
                        load_lm4_chunk<BLOCK_W, R>(row_codes, lut4_reg, c, lane, z_v);
                    } else {
                        load_lm2_chunk<BLOCK_W, R>(row_codes, c, lane, z_v);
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
            // Zero FWHT for raw K (dot directly with smem_q_raw); ONE FWHT per 16-token block for V!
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
                    int chunk_off = c * BLOCK_W + lane * R;
                    float k_val[R];
                    load_raw_vec<R>(raw_k, kv_base + chunk_off, dtype, k_val);
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        #pragma unroll
                        for (int j = 0; j < R; ++j) {
                            dots[g] += smem_q_raw[g][chunk_off + j] * k_val[j];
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

            float w_lane[G_TILE];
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
                float w_l = (lane >= tok_lo && lane < tok_hi)
                    ? __expf(smem_scores[warp_id][g][lane] - new_m)
                    : 0.0f;
                w_lane[g] = w_l;
                l_w[g] += warp_reduce_sum(w_l);
            }

            // Accumulate weighted raw V across the block per chunk, then rotate ONCE by linearity of RHT!
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                int chunk_off = c * BLOCK_W + lane * R;
                float v_acc[G_TILE][R];
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    #pragma unroll
                    for (int j = 0; j < R; ++j) {
                        v_acc[g][j] = 0.0f;
                    }
                }
                for (int t = tok_lo; t < tok_hi; ++t) {
                    int64_t kv_base = (raw_layout == AYAKA_LAYOUT_NHD)
                        ? (((phys_raw * kBlockSize + t) * num_kv_heads + kv_h) * HEAD_DIM)
                        : (((phys_raw * num_kv_heads + kv_h) * kBlockSize + t) * HEAD_DIM);
                    float v_val[R];
                    load_raw_vec<R>(raw_v, kv_base + chunk_off, dtype, v_val);
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        float w = __shfl_sync(0xFFFFFFFFu, w_lane[g], t);
                        #pragma unroll
                        for (int j = 0; j < R; ++j) {
                            v_acc[g][j] += w * v_val[j];
                        }
                    }
                }
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    #pragma unroll
                    for (int j = 0; j < R; ++j) {
                        v_acc[g][j] *= signs[chunk_off + j];
                    }
                    fwht_warp_block<R>(v_acc[g], lane);
                    #pragma unroll
                    for (int j = 0; j < R; ++j) {
                        o_rot[g][c][j] += v_acc[g][j] * inv_sqrt_block;
                    }
                }
            }
        }
        }  // if (entry != 0 && tok_lo < tok_hi)
        stage ^= 1;
        prefetched = next_prefetched;
    }
    if (prefetched) {
        ayaka::ptx::cp_async_wait<0>();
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
        if (g >= heads) {
            break;
        }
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
            int64_t bh_idx = static_cast<int64_t>(b) * num_heads + h;
            if (tid == 0) {
                if (out_m) out_m[bh_idx] = (smem_l_all > 0.0f) ? smem_m_all : -FLT_MAX;
                if (out_l) out_l[bh_idx] = smem_l_all;
            }
            int64_t out_base = bh_idx * HEAD_DIM;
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
    if constexpr (!WRITE_FINAL) {
        if (counters != nullptr) {
            sealkv_arrive_and_reduce<HEAD_DIM, G_TILE>(
                partial_o, partial_m, partial_l, counters, sinks, out, out_m, out_l,
                b, h_base, heads, kv_len, num_heads, num_splits, dtype, tid
            );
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
    float* __restrict__ out_m,
    float* __restrict__ out_l,
    int32_t num_heads,
    int32_t head_dim,
    int32_t num_splits,
    int32_t dtype
) {
    ayaka::ptx::pdl_enter();
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int64_t bh_idx = static_cast<int64_t>(b) * num_heads + h;
    int64_t out_base = bh_idx * head_dim;

    if (kv_lengths[b] <= 0) {
        if (tid == 0) {
            if (out_m) out_m[bh_idx] = -FLT_MAX;
            if (out_l) out_l[bh_idx] = 0.0f;
        }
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
        if (out_m) out_m[bh_idx] = (lg > 0.0f) ? mg : -FLT_MAX;
        if (out_l) out_l[bh_idx] = lg;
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
    int32_t* counters,
    void* out,
    float* out_m,
    float* out_l,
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
    const int32_t group_size = num_heads / num_kv_heads;
    const int32_t tiles = (group_size + G_TILE - 1) / G_TILE;
    dim3 grid(num_kv_heads * tiles, batch, num_splits);
    if (num_splits == 1) {
        ayaka::launch(sealkv_paged_decode_stage1_kernel<HEAD_DIM, BLOCK_W, CHUNKS, K_BITS, V_BITS, G_TILE, true>, grid, kDecodeThreads, cu_stream,
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, nullptr, out, out_m, out_l,
                num_heads, num_kv_heads, max_blocks, 1, raw_layout, dtype, scale, window_size
            );
    } else if (counters != nullptr) {
        ayaka::launch(sealkv_paged_decode_stage1_kernel<HEAD_DIM, BLOCK_W, CHUNKS, K_BITS, V_BITS, G_TILE, false>, grid, kDecodeThreads, cu_stream,
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, counters, out, out_m, out_l,
                num_heads, num_kv_heads, max_blocks, num_splits, raw_layout, dtype, scale, window_size
            );
    } else {
        ayaka::launch(sealkv_paged_decode_stage1_kernel<HEAD_DIM, BLOCK_W, CHUNKS, K_BITS, V_BITS, G_TILE, false>, grid, kDecodeThreads, cu_stream,
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, nullptr, out, nullptr, nullptr,
                num_heads, num_kv_heads, max_blocks, num_splits, raw_layout, dtype, scale, window_size
            );
        dim3 rgrid(num_heads, batch, 1);
        int rthreads = (HEAD_DIM < 256) ? HEAD_DIM : 256;
        ayaka::launch(sealkv_decode_splitkv_reduce_kernel, rgrid, rthreads, cu_stream,
            partial_o, partial_m, partial_l, kv_lengths, sinks, out, out_m, out_l,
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
    int32_t* counters,
    void* out,
    float* out_m,
    float* out_l,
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
    const int32_t group_size = num_heads / num_kv_heads;
    const int32_t sms = ayaka::cached_sm_count();
    auto fills_gpu = [&](int32_t gt) -> bool {
        const int32_t tiles = (group_size + gt - 1) / gt;
        return static_cast<int64_t>(batch) * num_kv_heads * tiles * num_splits >= sms;
    };
    if constexpr (HEAD_DIM <= 128) {
        if (group_size >= 4 && fills_gpu(4)) {
            launch_sealkv_splitkv<HEAD_DIM, BLOCK_W, CHUNKS, K_BITS, V_BITS, 4>(
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, counters, out, out_m, out_l, batch, num_heads, num_kv_heads,
                max_blocks, num_splits, raw_layout, dtype, scale, window_size, cu_stream
            );
            return;
        }
        if (group_size == 3 && fills_gpu(3)) {
            launch_sealkv_splitkv<HEAD_DIM, BLOCK_W, CHUNKS, K_BITS, V_BITS, 3>(
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, counters, out, out_m, out_l, batch, num_heads, num_kv_heads,
                max_blocks, num_splits, raw_layout, dtype, scale, window_size, cu_stream
            );
            return;
        }
    }
    if (group_size >= 2 && fills_gpu(2)) {
        launch_sealkv_splitkv<HEAD_DIM, BLOCK_W, CHUNKS, K_BITS, V_BITS, 2>(
            q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
            partial_o, partial_m, partial_l, counters, out, out_m, out_l, batch, num_heads, num_kv_heads,
            max_blocks, num_splits, raw_layout, dtype, scale, window_size, cu_stream
        );
        return;
    }
    launch_sealkv_splitkv<HEAD_DIM, BLOCK_W, CHUNKS, K_BITS, V_BITS, 1>(
        q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
        partial_o, partial_m, partial_l, counters, out, out_m, out_l, batch, num_heads, num_kv_heads,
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
    int32_t* counters,
    void* out,
    float* out_m,
    float* out_l,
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
            partial_o, partial_m, partial_l, counters, out, out_m, out_l, batch, num_heads, num_kv_heads,
            max_blocks, num_splits, raw_layout, dtype, scale, window_size, cu_stream
        );
        return 0;
    }
    if (k_bits == 4 && v_bits == 2) {
        dispatch_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 4, 2>(
            q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
            partial_o, partial_m, partial_l, counters, out, out_m, out_l, batch, num_heads, num_kv_heads,
            max_blocks, num_splits, raw_layout, dtype, scale, window_size, cu_stream
        );
        return 0;
    }
    if (k_bits == 104 && v_bits == 102) {
        dispatch_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 104, 102>(
            q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
            partial_o, partial_m, partial_l, counters, out, out_m, out_l, batch, num_heads, num_kv_heads,
            max_blocks, num_splits, raw_layout, dtype, scale, window_size, cu_stream
        );
        return 0;
    }
    if (k_bits == 2 && v_bits == 2) {
        dispatch_gtile<HEAD_DIM, BLOCK_W, CHUNKS, 2, 2>(
            q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
            partial_o, partial_m, partial_l, counters, out, out_m, out_l, batch, num_heads, num_kv_heads,
            max_blocks, num_splits, raw_layout, dtype, scale, window_size, cu_stream
        );
        return 0;
    }
    return -2;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_sealkv_paged_decode_splitkv_ml_ex(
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
    int32_t* counters,
    void* out,
    float* out_m,
    float* out_l,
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
                partial_o, partial_m, partial_l, counters, out, out_m, out_l, batch, num_heads, num_kv_heads,
                max_blocks, num_splits, raw_layout, dtype, k_bits, v_bits, scale, window_size, cu_stream
            );
            break;
        case 128:
            rc = dispatch_bits<128, 128, 1>(
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, counters, out, out_m, out_l, batch, num_heads, num_kv_heads,
                max_blocks, num_splits, raw_layout, dtype, k_bits, v_bits, scale, window_size, cu_stream
            );
            break;
        case 192:
            rc = dispatch_bits<192, 64, 3>(
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, counters, out, out_m, out_l, batch, num_heads, num_kv_heads,
                max_blocks, num_splits, raw_layout, dtype, k_bits, v_bits, scale, window_size, cu_stream
            );
            break;
        case 256:
            rc = dispatch_bits<256, 256, 1>(
                q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
                partial_o, partial_m, partial_l, counters, out, out_m, out_l, batch, num_heads, num_kv_heads,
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

AYAKA_API int32_t ayaka_sealkv_paged_decode_splitkv_ml(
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
    float* out_m,
    float* out_l,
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
    return ayaka_sealkv_paged_decode_splitkv_ml_ex(
        q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
        partial_o, partial_m, partial_l, nullptr, out, out_m, out_l, batch, num_heads, num_kv_heads,
        head_dim, max_blocks, num_splits, raw_layout, dtype, k_bits, v_bits, scale, window_size,
        stream
    );
}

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
    return ayaka_sealkv_paged_decode_splitkv_ml(
        q, raw_k, raw_v, sealed_k, sealed_v, signs, block_table, kv_lengths, sinks,
        partial_o, partial_m, partial_l, out, nullptr, nullptr, batch, num_heads, num_kv_heads,
        head_dim, max_blocks, num_splits, raw_layout, dtype, k_bits, v_bits, scale, window_size,
        stream
    );
}

}  // extern "C"
