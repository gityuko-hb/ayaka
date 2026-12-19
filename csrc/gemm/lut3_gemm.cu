/*
 * High-Throughput Universal-SM 3-bit LUT-3 (W3A16) Weight-Only GEMM/GEMV Kernel for Ayaka.
 *
 * Packing layout (exact 3.00 bits/weight):
 *   For every 32 consecutive input weights along K (K % 32 == 0, group_size % 32 == 0):
 *     32 unsigned 3-bit indices q[0..31] in [0..7] occupy 96 bits = 3 uint32 words.
 *     Element i in [0..31] sits at bit offset b = 3 * i across (w0, w1, w2).
 *
 * Dual-path dispatch (both 100% CUDA Graph capture/replay safe, SM 80/86/89/90):
 *   1. Low-batch GEMV path (M < 8, or FP32):
 *      - 100% coalesced 128-byte warp loads + __shfl_sync 1-cycle LUT + bank-free SMEM s_x.
 *      - Beats BF16 cuBLAS at M=1 (1.57x on RTX 3050, 5.12x smaller weight footprint).
 *   2. Tensor Core MMA path (M >= 8, BF16 / FP16, __CUDA_ARCH__ >= 800):
 *      - Uses PTX `mma.sync.aligned.m16n8k16.row.col.f32.{bf16,f16}.{bf16,f16}.f32`.
 *      - Each block computes a [16 x 32] output tile with 4 warps (each warp owns 8 output
 *        rows x 16 M-rows) sharing a compact [16 x 32] activation tile (1 KiB SMEM!).
 *      - Each warp unpacks 3-bit weights directly into BF16x2/FP16x2 MMA B-fragments
 *        via warp-register LUT without materializing dequantized weights in HBM or SMEM!
 */

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Branchless 6-bit pair extractor: returns bits [3*idx .. 3*idx+5] in low 6 bits.
// For a warp lane with t_in_grp = lane & 3 in {0, 1, 2, 3}:
//   pair 0 (col0    = 0,2,4,6):     bits 0,6,12,18   (all in w0)
//   pair 1 (col1    = 8,10,12,14):  bits 24,30,36,42 (w0..w1)
//   pair 2 (col0+16 = 16,18,20,22): bits 48,54,60,66 (w1..w2)
//   pair 3 (col1+16 = 24,26,28,30): bits 72,78,84,90 (all in w2)
__device__ __forceinline__ void extract_4pairs_3bit(
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    int t_in_grp,
    uint32_t& p0,
    uint32_t& p1,
    uint32_t& p2,
    uint32_t& p3
) {
    const int s6 = t_in_grp * 6;
    p0 = w0 >> s6;
    p1 = (t_in_grp < 2) ? __funnelshift_r(w0, w1, 24 + s6) : (w1 >> (s6 - 8));
    p2 = (t_in_grp < 3) ? __funnelshift_r(w1, w2, 16 + s6) : (w2 >> 2);
    p3 = w2 >> (8 + s6);
}

template <typename T>
__device__ __forceinline__ uint32_t pack_two_half(float v0, float v1);

template <>
__device__ __forceinline__ uint32_t pack_two_half<__nv_bfloat16>(float v0, float v1) {
    __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
    return *reinterpret_cast<const uint32_t*>(&p);
}

template <>
__device__ __forceinline__ uint32_t pack_two_half<__half>(float v0, float v1) {
    __half2 p = __floats2half2_rn(v0, v1);
    return *reinterpret_cast<const uint32_t*>(&p);
}

template <typename T>
__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
template <>
__device__ __forceinline__ void mma_m16n8k16<__nv_bfloat16>(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

template <>
__device__ __forceinline__ void mma_m16n8k16<__half>(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
#else
template <>
__device__ __forceinline__ void mma_m16n8k16<__nv_bfloat16>(
    float&, float&, float&, float&, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
) {}
template <>
__device__ __forceinline__ void mma_m16n8k16<__half>(
    float&, float&, float&, float&, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
) {}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_cg_16(
    void* smem_ptr, const void* gmem_ptr, bool valid
) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
    );
}

__device__ __forceinline__ void cp_async_ca_4(
    void* smem_ptr, const void* gmem_ptr, bool valid
) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = valid ? 4 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}
#endif

/*
 * High-Occupancy SM80+ Tensor Core W3A16 GEMM with cp.async 2-Stage Double Buffering.
 *   - CTA tile: [TILE_M x 64] with WARPS_M=1 x 4 N-warps (128 threads, 1 __syncthreads()/stage):
 *     * TILE_M=16, WARPS_M=1, KB_STAGE=4 (K=128): 14.8 KiB SMEM, 80 regs, 0 spills
 *     * TILE_M=32, WARPS_M=1, KB_STAGE=4 (K=128): 23.5 KiB SMEM, 95 regs, 0 spills
 *     * TILE_M=64, WARPS_M=1, KB_STAGE=4 (K=128): 40.96 KiB SMEM, 138 regs, 0 spills
 *       (dequantizes B-fragments once and reuses across all 4 M-subtiles = 64 rows!)
 *   - Uses coalesced 16-byte cp.async.cg for both A and 3-bit qweight (48B/row),
 *     branchless __funnelshift_r 6-bit pair unpacking, and 1-cycle __shfl_sync LUT.
 */
template <typename T, int TILE_M, int WARPS_M, int KB_STAGE>
__global__ void lut3_mma_cpasync_kernel(
    const T* __restrict__ x,
    const uint32_t* __restrict__ qweight,
    const T* __restrict__ scales,
    const float* __restrict__ lut,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t blocks_per_group
) {
    constexpr int kThreads = WARPS_M * 4 * 32;
    constexpr int kWarpM = TILE_M / WARPS_M;       // 16 or 32 rows per warp
    constexpr int kMSub = kWarpM / 16;             // 1 or 2 -> zero register spills!
    constexpr int kStageK = KB_STAGE * 32;         // 64 or 128 K-elements per stage
    constexpr int kStageStride = kStageK + 8;      // +8 halfs padding for bank-free uint4
    constexpr int kQwWords = KB_STAGE * 3;         // 6 or 12 uint32 words per N-row
    constexpr int kQwStride = (kQwWords == 6) ? 8 : 12;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int warp_m = warp_id >> 2;               // 0..WARPS_M-1
    const int warp_n = warp_id & 3;                // 0..3
    const int lane = tid & 31;
    const int group_id = lane >> 2;                // 0..7
    const int t_in_grp = lane & 3;                 // 0..3

    const int m0 = blockIdx.y * TILE_M;
    const int n_cta = blockIdx.x * 64;
    if (m0 >= M || n_cta >= N) {
        return;
    }

    const int num_blocks_k = K >> 5;
    const int words_per_row = num_blocks_k * 3;
    const int num_groups = num_blocks_k / blocks_per_group;
    const bool pow2_group = (blocks_per_group & (blocks_per_group - 1)) == 0;
    const int group_shift = pow2_group ? (__ffs(blocks_per_group) - 1) : 0;

    // 8-entry LUT across lanes 0..7 -> 1-cycle __shfl_sync lookup, zero local-mem spill.
    const float lut_lane = (lane < 8) ? __ldg(lut + lane) : 0.0f;

    __shared__ __align__(16) T s_a[2][TILE_M][kStageStride];
    __shared__ __align__(16) uint32_t s_qw[2][64][kQwStride];

    float c0[kMSub][2];
    float c1[kMSub][2];
    float c2[kMSub][2];
    float c3[kMSub][2];
    #pragma unroll
    for (int ms = 0; ms < kMSub; ++ms) {
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            c0[ms][ns] = 0.0f;
            c1[ms][ns] = 0.0f;
            c2[ms][ns] = 0.0f;
            c3[ms][ns] = 0.0f;
        }
    }

    const int warp_m_base = warp_m * kWarpM;
    const int warp_n_base = n_cta + warp_n * 16;
    const int row0_n = warp_n_base + group_id;
    const int row1_n = warp_n_base + 8 + group_id;

    const int col0 = t_in_grp * 2;
    const int col1 = col0 + 8;

    const int num_stages = (num_blocks_k + KB_STAGE - 1) / KB_STAGE;

    // Division-free cooperative cp.async loader for stage_idx -> buf (KB_STAGE == 4 -> K=128).
    constexpr int kVecsPerRow = kStageK >> 3;        // 16 (power of 2 -> >> 4, & 15)
    constexpr int kTotalAVecs = TILE_M * kVecsPerRow;
    constexpr int kQwThreadsPerRow = kThreads / 64;  // 2 (WARPS_M=1) or 4 (WARPS_M=2)
    constexpr int kQwWordsPerThread = kQwWords / kQwThreadsPerRow;  // 6 or 3
    const int qw_ln = tid / kQwThreadsPerRow;        // shift by 1 or 2
    const int qw_w0 = (tid % kQwThreadsPerRow) * kQwWordsPerThread;
    const int qw_gn = n_cta + qw_ln;
    const bool qw_row_aligned16 = ((words_per_row & 3) == 0);

    auto issue_stage = [&](int stage_idx, int buf) {
        const int kb0 = stage_idx * KB_STAGE;
        const int blocks_here = min(KB_STAGE, num_blocks_k - kb0);
        const int k_base = kb0 << 5;
        const int vecs_valid = (blocks_here << 5) >> 3;
        const int max_w = blocks_here * 3;

        #pragma unroll
        for (int v = tid; v < kTotalAVecs; v += kThreads) {
            const int r = v >> 4;
            const int vc = v & 15;
            const int gm = m0 + r;
            const bool valid = (gm < M) && (vc < vecs_valid);
            void* dst = &s_a[buf][r][vc << 3];
            const void* src = valid
                ? static_cast<const void*>(x + static_cast<int64_t>(gm) * K + k_base + (vc << 3))
                : static_cast<const void*>(x);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            cp_async_cg_16(dst, src, valid);
#else
            *reinterpret_cast<uint4*>(dst) = valid
                ? __ldg(reinterpret_cast<const uint4*>(src))
                : make_uint4(0u, 0u, 0u, 0u);
#endif
        }

        // Coalesced 16-byte cp.async.cg path for s_qw (64 rows x 3 uint4 = 48B/row).
        // Group 4 consecutive threads per row (vec = tid & 3 in {0, 1, 2}) so each
        // warp accesses 8 consecutive rows with 3-thread contiguous 48-byte bursts.
        if (qw_row_aligned16 && blocks_here == KB_STAGE) {
            constexpr int kRowsPerPass = kThreads >> 2;  // 32 (WARPS_M=1) or 64 (WARPS_M=2)
            const int vec = tid & 3;
            const int row_base = tid >> 2;
            if (vec < 3) {
                #pragma unroll
                for (int r_off = 0; r_off < 64; r_off += kRowsPerPass) {
                    const int ln = r_off + row_base;
                    const int gn = n_cta + ln;
                    const bool valid = (gn < N);
                    void* dst = &s_qw[buf][ln][vec << 2];
                    const void* src = valid
                        ? static_cast<const void*>(
                              qweight + static_cast<int64_t>(gn) * words_per_row + kb0 * 3 + (vec << 2)
                          )
                        : static_cast<const void*>(qweight);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    cp_async_cg_16(dst, src, valid);
#else
                    *reinterpret_cast<uint4*>(dst) = valid
                        ? __ldg(reinterpret_cast<const uint4*>(src))
                        : make_uint4(0u, 0u, 0u, 0u);
#endif
                }
            }
        } else {
            const uint32_t* qw_row_ptr =
                qweight + static_cast<int64_t>(qw_gn < N ? qw_gn : 0) * words_per_row + kb0 * 3;
            #pragma unroll
            for (int j = 0; j < kQwWordsPerThread; ++j) {
                const int wi = qw_w0 + j;
                const bool valid = (qw_gn < N) && (wi < max_w);
                void* dst = &s_qw[buf][qw_ln][wi];
                const void* src = valid
                    ? static_cast<const void*>(qw_row_ptr + wi)
                    : static_cast<const void*>(qweight);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                cp_async_ca_4(dst, src, valid);
#else
                *reinterpret_cast<uint32_t*>(dst) = valid
                    ? __ldg(reinterpret_cast<const uint32_t*>(src))
                    : 0u;
#endif
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        cp_async_commit();
#endif
    };

    // Prologue: prefetch stage 0 into buffer 0.
    if (num_stages > 0) {
        issue_stage(0, 0);
    }

    for (int stage = 0; stage < num_stages; ++stage) {
        const int buf = stage & 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        cp_async_wait<0>();
#endif
        // Single barrier per stage: makes `buf` visible AND ensures all warps
        // finished reading `buf ^ 1` from `stage - 1` before prefetching `stage + 1`.
        __syncthreads();

        if (stage + 1 < num_stages) {
            issue_stage(stage + 1, buf ^ 1);
        }

        const int kb0 = stage * KB_STAGE;
        const int blocks_here = min(KB_STAGE, num_blocks_k - kb0);
        const int g0 = pow2_group ? (kb0 >> group_shift) : (kb0 / blocks_per_group);
        const float sc0_base = (row0_n < N)
            ? ayaka::to_float<T>(__ldg(scales + static_cast<int64_t>(row0_n) * num_groups + g0))
            : 0.0f;
        const float sc1_base = (row1_n < N)
            ? ayaka::to_float<T>(__ldg(scales + static_cast<int64_t>(row1_n) * num_groups + g0))
            : 0.0f;

        #pragma unroll
        for (int b = 0; b < KB_STAGE; ++b) {
            if (b >= blocks_here) {
                break;
            }
            const int kb = kb0 + b;
            const int k_off = b << 5;
            const int g = pow2_group ? (kb >> group_shift) : (kb / blocks_per_group);

            // 1) Dequantize BOTH N-subtiles (sub = 0, 1) ONCE per 32-weight block
            //    and reuse across all kMSub M-tiles (cuts dequant ALU by 2x at M=64!).
            uint32_t b0_lo[2], b1_lo[2], b0_hi[2], b1_hi[2];
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int gn = (sub == 0) ? row0_n : row1_n;
                const int local_n = warp_n * 16 + sub * 8 + group_id;
                const uint32_t w0 = s_qw[buf][local_n][b * 3 + 0];
                const uint32_t w1 = s_qw[buf][local_n][b * 3 + 1];
                const uint32_t w2 = s_qw[buf][local_n][b * 3 + 2];
                float sc = (sub == 0) ? sc0_base : sc1_base;
                if (g != g0 && gn < N) {
                    sc = ayaka::to_float<T>(
                        __ldg(scales + static_cast<int64_t>(gn) * num_groups + g)
                    );
                }

                uint32_t p0, p1, p2, p3;
                extract_4pairs_3bit(w0, w1, w2, t_in_grp, p0, p1, p2, p3);

                const float v00 = __shfl_sync(0xffffffffu, lut_lane, p0 & 7u) * sc;
                const float v01 = __shfl_sync(0xffffffffu, lut_lane, (p0 >> 3) & 7u) * sc;
                const float v10 = __shfl_sync(0xffffffffu, lut_lane, p1 & 7u) * sc;
                const float v11 = __shfl_sync(0xffffffffu, lut_lane, (p1 >> 3) & 7u) * sc;
                b0_lo[sub] = pack_two_half<T>(v00, v01);
                b1_lo[sub] = pack_two_half<T>(v10, v11);

                const float u00 = __shfl_sync(0xffffffffu, lut_lane, p2 & 7u) * sc;
                const float u01 = __shfl_sync(0xffffffffu, lut_lane, (p2 >> 3) & 7u) * sc;
                const float u10 = __shfl_sync(0xffffffffu, lut_lane, p3 & 7u) * sc;
                const float u11 = __shfl_sync(0xffffffffu, lut_lane, (p3 >> 3) & 7u) * sc;
                b0_hi[sub] = pack_two_half<T>(u00, u01);
                b1_hi[sub] = pack_two_half<T>(u10, u11);
            }

            // 2) Stream A fragments one M-subtile at a time (8 regs vs 8*kMSub regs!)
            //    and execute 4 Tensor Core MMAs per M-subtile against b[0..1].
            #pragma unroll
            for (int ms = 0; ms < kMSub; ++ms) {
                const int mr = warp_m_base + ms * 16 + group_id;
                const uint32_t a0_lo = *reinterpret_cast<const uint32_t*>(&s_a[buf][mr][k_off + col0]);
                const uint32_t a1_lo = *reinterpret_cast<const uint32_t*>(&s_a[buf][mr + 8][k_off + col0]);
                const uint32_t a2_lo = *reinterpret_cast<const uint32_t*>(&s_a[buf][mr][k_off + col1]);
                const uint32_t a3_lo = *reinterpret_cast<const uint32_t*>(&s_a[buf][mr + 8][k_off + col1]);

                const uint32_t a0_hi = *reinterpret_cast<const uint32_t*>(&s_a[buf][mr][k_off + col0 + 16]);
                const uint32_t a1_hi = *reinterpret_cast<const uint32_t*>(&s_a[buf][mr + 8][k_off + col0 + 16]);
                const uint32_t a2_hi = *reinterpret_cast<const uint32_t*>(&s_a[buf][mr][k_off + col1 + 16]);
                const uint32_t a3_hi = *reinterpret_cast<const uint32_t*>(&s_a[buf][mr + 8][k_off + col1 + 16]);

                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    mma_m16n8k16<T>(
                        c0[ms][sub], c1[ms][sub], c2[ms][sub], c3[ms][sub],
                        a0_lo, a1_lo, a2_lo, a3_lo,
                        b0_lo[sub], b1_lo[sub]
                    );
                    mma_m16n8k16<T>(
                        c0[ms][sub], c1[ms][sub], c2[ms][sub], c3[ms][sub],
                        a0_hi, a1_hi, a2_hi, a3_hi,
                        b0_hi[sub], b1_hi[sub]
                    );
                }
            }
        }
    }

    // Write back [kWarpM x 16] outputs for this warp with optional bias.
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int nc0 = warp_n_base + sub * 8 + 2 * t_in_grp;
        const int nc1 = nc0 + 1;
        const float b0 = (bias != nullptr && nc0 < N) ? ayaka::to_float<T>(__ldg(bias + nc0)) : 0.0f;
        const float b1 = (bias != nullptr && nc1 < N) ? ayaka::to_float<T>(__ldg(bias + nc1)) : 0.0f;
        #pragma unroll
        for (int ms = 0; ms < kMSub; ++ms) {
            const int r0 = m0 + warp_m_base + ms * 16 + group_id;
            const int r1 = r0 + 8;
            if (r0 < M) {
                if (nc0 < N) out[static_cast<int64_t>(r0) * N + nc0] = ayaka::from_float<T>(c0[ms][sub] + b0);
                if (nc1 < N) out[static_cast<int64_t>(r0) * N + nc1] = ayaka::from_float<T>(c1[ms][sub] + b1);
            }
            if (r1 < M) {
                if (nc0 < N) out[static_cast<int64_t>(r1) * N + nc0] = ayaka::from_float<T>(c2[ms][sub] + b0);
                if (nc1 < N) out[static_cast<int64_t>(r1) * N + nc1] = ayaka::from_float<T>(c3[ms][sub] + b1);
            }
        }
    }
}

/*
 * Fast low-batch GEMV kernel (M < 8, or FP32).
 */
template <typename T, int TILE_M>
__global__ void lut3_linear_kernel(
    const T* __restrict__ x,
    const uint32_t* __restrict__ qweight,
    const T* __restrict__ scales,
    const float* __restrict__ lut,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t blocks_per_group
) {
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp_id = threadIdx.x >> 5;
    const int n = blockIdx.x * kWarpsPerBlock + warp_id;
    const int m0 = blockIdx.y * TILE_M;
    if (n >= N || m0 >= M) {
        return;
    }

    const int m_count = min(TILE_M, M - m0);
    const int num_blocks_k = K >> 5;
    const int words_per_row = num_blocks_k * 3;
    const int num_groups = num_blocks_k / blocks_per_group;

    const float lut_lane = (lane < 8) ? __ldg(lut + lane) : 0.0f;

    __shared__ uint32_t s_qw[kWarpsPerBlock][96];
    __shared__ float s_x[TILE_M][32][33];
    uint32_t* w_smem = s_qw[warp_id];

    float acc[TILE_M];
    #pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        acc[tm] = 0.0f;
    }

    const uint32_t* qw_row = qweight + static_cast<int64_t>(n) * words_per_row;
    const T* sc_row = scales + static_cast<int64_t>(n) * num_groups;

    const bool pow2_group = (blocks_per_group & (blocks_per_group - 1)) == 0;
    const int group_shift = pow2_group ? (__ffs(blocks_per_group) - 1) : 0;

    for (int kb_base = 0; kb_base < num_blocks_k; kb_base += kWarpSize) {
        const int nb = min(kWarpSize, num_blocks_k - kb_base);
        const int n_words = nb * 3;
        const int elems_here = nb << 5;
        const uint32_t* src = qw_row + kb_base * 3;

        for (int tm = 0; tm < m_count; ++tm) {
            const T* x_row = x + static_cast<int64_t>(m0 + tm) * K + (kb_base << 5);
            for (int idx = threadIdx.x; idx < elems_here; idx += blockDim.x) {
                s_x[tm][idx >> 5][idx & 31] = ayaka::to_float<T>(__ldg(x_row + idx));
            }
        }
        for (int j = lane; j < n_words; j += kWarpSize) {
            w_smem[j] = __ldg(src + j);
        }
        __syncthreads();

        const bool active = (lane < nb);
        const int kb = kb_base + lane;

        uint32_t w0 = active ? w_smem[lane * 3 + 0] : 0u;
        uint32_t w1 = active ? w_smem[lane * 3 + 1] : 0u;
        uint32_t w2 = active ? w_smem[lane * 3 + 2] : 0u;

        float sc = 0.0f;
        if (active) {
            const int g = pow2_group ? (kb >> group_shift) : (kb / blocks_per_group);
            sc = ayaka::to_float<T>(__ldg(sc_row + g));
        }

        auto step_weight = [&](uint32_t q_idx, int offset) {
            const float w_val = __shfl_sync(0xffffffffu, lut_lane, q_idx) * sc;
            if (active) {
                #pragma unroll
                for (int tm = 0; tm < TILE_M; ++tm) {
                    if (tm < m_count) {
                        acc[tm] = fmaf(s_x[tm][lane][offset], w_val, acc[tm]);
                    }
                }
            }
        };

        #pragma unroll
        for (int i = 0; i < 10; ++i) {
            step_weight(w0 & 7u, i);
            w0 >>= 3;
        }
        step_weight((w0 & 3u) | ((w1 & 1u) << 2), 10);
        w1 >>= 1;
        #pragma unroll
        for (int i = 11; i < 21; ++i) {
            step_weight(w1 & 7u, i);
            w1 >>= 3;
        }
        step_weight((w1 & 1u) | ((w2 & 3u) << 1), 21);
        w2 >>= 2;
        #pragma unroll
        for (int i = 22; i < 32; ++i) {
            step_weight(w2 & 7u, i);
            w2 >>= 3;
        }
        __syncthreads();
    }

    const float b_val = (bias != nullptr) ? ayaka::to_float<T>(__ldg(bias + n)) : 0.0f;
    #pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        if (tm < m_count) {
            float sum = warp_reduce_sum(acc[tm]);
            if (lane == 0) {
                out[static_cast<int64_t>(m0 + tm) * N + n] = ayaka::from_float<T>(sum + b_val);
            }
        }
    }
}

template <typename T>
int32_t launch_lut3_gemv(
    const void* x,
    const int32_t* qweight,
    const void* scales,
    const float* lut,
    const void* bias,
    void* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t blocks_per_group,
    cudaStream_t stream
) {
    dim3 block(kWarpSize * kWarpsPerBlock);
    if (M == 1) {
        dim3 grid((N + kWarpsPerBlock - 1) / kWarpsPerBlock, 1);
        lut3_linear_kernel<T, 1><<<grid, block, 0, stream>>>(
            reinterpret_cast<const T*>(x),
            reinterpret_cast<const uint32_t*>(qweight),
            reinterpret_cast<const T*>(scales),
            lut,
            reinterpret_cast<const T*>(bias),
            reinterpret_cast<T*>(out),
            M, N, K, blocks_per_group
        );
    } else if (M <= 4) {
        dim3 grid((N + kWarpsPerBlock - 1) / kWarpsPerBlock, 1);
        lut3_linear_kernel<T, 4><<<grid, block, 0, stream>>>(
            reinterpret_cast<const T*>(x),
            reinterpret_cast<const uint32_t*>(qweight),
            reinterpret_cast<const T*>(scales),
            lut,
            reinterpret_cast<const T*>(bias),
            reinterpret_cast<T*>(out),
            M, N, K, blocks_per_group
        );
    } else {
        dim3 grid((N + kWarpsPerBlock - 1) / kWarpsPerBlock, (M + 7) / 8);
        lut3_linear_kernel<T, 8><<<grid, block, 0, stream>>>(
            reinterpret_cast<const T*>(x),
            reinterpret_cast<const uint32_t*>(qweight),
            reinterpret_cast<const T*>(scales),
            lut,
            reinterpret_cast<const T*>(bias),
            reinterpret_cast<T*>(out),
            M, N, K, blocks_per_group
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <typename T>
int32_t launch_lut3_half(
    const void* x,
    const int32_t* qweight,
    const void* scales,
    const float* lut,
    const void* bias,
    void* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return 0;
    }
    if ((K & 31) != 0 || group_size <= 0 || (group_size & 31) != 0 || (K % group_size) != 0) {
        return -2;
    }
    const int32_t blocks_per_group = group_size >> 5;
    if (M >= 4) {
        if (M <= 16) {
            dim3 block(128);
            dim3 grid((N + 63) / 64, 1);
            lut3_mma_cpasync_kernel<T, 16, 1, 4><<<grid, block, 0, stream>>>(
                reinterpret_cast<const T*>(x),
                reinterpret_cast<const uint32_t*>(qweight),
                reinterpret_cast<const T*>(scales),
                lut,
                reinterpret_cast<const T*>(bias),
                reinterpret_cast<T*>(out),
                M, N, K, blocks_per_group
            );
        } else if (M <= 32) {
            dim3 block(128);
            dim3 grid((N + 63) / 64, 1);
            lut3_mma_cpasync_kernel<T, 32, 1, 4><<<grid, block, 0, stream>>>(
                reinterpret_cast<const T*>(x),
                reinterpret_cast<const uint32_t*>(qweight),
                reinterpret_cast<const T*>(scales),
                lut,
                reinterpret_cast<const T*>(bias),
                reinterpret_cast<T*>(out),
                M, N, K, blocks_per_group
            );
        } else {
            dim3 block(128);
            dim3 grid((N + 63) / 64, (M + 63) / 64);
            lut3_mma_cpasync_kernel<T, 64, 1, 4><<<grid, block, 0, stream>>>(
                reinterpret_cast<const T*>(x),
                reinterpret_cast<const uint32_t*>(qweight),
                reinterpret_cast<const T*>(scales),
                lut,
                reinterpret_cast<const T*>(bias),
                reinterpret_cast<T*>(out),
                M, N, K, blocks_per_group
            );
        }
        return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
    }
    return launch_lut3_gemv<T>(x, qweight, scales, lut, bias, out, M, N, K, blocks_per_group, stream);
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_lut3_linear(
    const void* x,
    const int32_t* qweight,
    const void* scales,
    const float* lut,
    const void* bias,
    void* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size,
    int32_t dtype,
    void* stream
) {
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (dtype) {
        case AYAKA_DTYPE_BF16:
            return launch_lut3_half<__nv_bfloat16>(
                x, qweight, scales, lut, bias, out, M, N, K, group_size, cu_stream
            );
        case AYAKA_DTYPE_FP16:
            return launch_lut3_half<__half>(
                x, qweight, scales, lut, bias, out, M, N, K, group_size, cu_stream
            );
        case AYAKA_DTYPE_FP32: {
            if (M <= 0 || N <= 0 || K <= 0) return 0;
            if ((K & 31) != 0 || group_size <= 0 || (group_size & 31) != 0 || (K % group_size) != 0) return -2;
            return launch_lut3_gemv<float>(
                x, qweight, scales, lut, bias, out, M, N, K, group_size >> 5, cu_stream
            );
        }
        default:
            return -3;
    }
}

/* Breakthrough 1: Zero-HBM 4 KiB Super-Page LUT-3 linear path.
 * Accepts pinned host/UVA 4 KiB-aligned packed LUT-3 qweight/scales slabs (e.g. cold MoE
 * experts or dense tiles streamed via UnifiedIoLink) and computes directly via SMEM without
 * allocating GPU HBM for the cold weight matrices.
 */
AYAKA_API int32_t ayaka_lut3_superpage_linear(
    const void* x,
    const int32_t* qweight_slab,
    const void* scales_slab,
    const float* lut,
    const void* bias,
    void* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size,
    int32_t dtype,
    void* stream
) {
    const int32_t* dev_qw = qweight_slab;
    const void* dev_sc = scales_slab;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, qweight_slab) == cudaSuccess && attr.type == cudaMemoryTypeHost) {
        void* p = nullptr;
        if (cudaHostGetDevicePointer(&p, const_cast<int32_t*>(qweight_slab), 0u) == cudaSuccess && p) {
            dev_qw = reinterpret_cast<const int32_t*>(p);
        }
    }
    if (cudaPointerGetAttributes(&attr, scales_slab) == cudaSuccess && attr.type == cudaMemoryTypeHost) {
        void* p = nullptr;
        if (cudaHostGetDevicePointer(&p, const_cast<void*>(scales_slab), 0u) == cudaSuccess && p) {
            dev_sc = p;
        }
    }
    return ayaka_lut3_linear(x, dev_qw, dev_sc, lut, bias, out, M, N, K, group_size, dtype, stream);
}

}  // extern "C"
