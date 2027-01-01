/*
 * NVFP4 (E2M1 packed + FP8-E4M3FN block-16 scales + FP32 tensor global_scale) decode GEMV
 * (M=1..4), prefill SM80/86/89 dequant-TC GEMM (mma.m16n8k16), and indexed paged MoE
 * (with slot == 0 early exit).
 *
 * Each uint4 read fetches 16 bytes = 32 E2M1 weights = 2 complete NVFP4 block-16 groups,
 * paired with 2 FP8-E4M3FN scale bytes. Global tensor scale is applied once at row epilogue.
 */

#include <math.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#include <cuda_fp8.h>
#endif

#include "inkling_moe_grouped.cuh"
#include "packed_gemm.cuh"

namespace {

using namespace ayaka::packed;

// Branchless E2M1 * 2 decode: {0, 1, 2, 3, 4, 6, 8, 12} with IEEE sign bit.
__device__ __forceinline__ float e2m1_x2(uint32_t nibble) {
    const uint32_t mag2 = (0xC8643210u >> ((nibble & 7u) << 2)) & 0xFu;
    const float v = __uint2float_rn(mag2);
    return __uint_as_float(__float_as_uint(v) | ((nibble & 8u) << 28));
}

__device__ __forceinline__ float e4m3_to_float(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if ((b & 0x7Fu) == 0x7Fu) {
        return 0.0f;
    }
    const __half h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(h);
#else
    const uint32_t m = b & 0x7Fu;
    if (m == 0x7Fu) {
        return 0.0f;
    }
    const uint16_t h_bits = static_cast<uint16_t>(((b & 0x80u) << 8) | (m << 7));
    return __half2float(__ushort_as_half(h_bits)) * 256.0f;
#endif
}

__device__ __forceinline__ uint4 load_u4_safe(const uint8_t* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        return *reinterpret_cast<const uint4*>(ptr);
    }
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = static_cast<uint32_t>(ptr[4 * i + 0])
            | (static_cast<uint32_t>(ptr[4 * i + 1]) << 8)
            | (static_cast<uint32_t>(ptr[4 * i + 2]) << 16)
            | (static_cast<uint32_t>(ptr[4 * i + 3]) << 24);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// Dot product of 16 E2M1 weights (2 uint32 words = 8 bytes) with 16 activations (8 packed pairs),
// returning sum(e2m1_x2 * x) * (0.5f * e4m3_to_float(sc)).
template <typename T>
__device__ __forceinline__ float dot16_nvfp4(
    uint32_t w0, uint32_t w1, uint8_t sc, const uint32_t* x_pairs
) {
    const uint32_t words[2] = {w0, w1};
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const uint32_t word = words[w];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t byte_val = (word >> (b * 8)) & 0xFFu;
            const float2 xf = unpack_two_half<T>(x_pairs[w * 4 + b]);
            acc = fmaf(e2m1_x2(byte_val & 0xFu), xf.x, acc);
            acc = fmaf(e2m1_x2(byte_val >> 4), xf.y, acc);
        }
    }
    return acc * (0.5f * e4m3_to_float(sc));
}

template <typename T>
__device__ __forceinline__ uint32_t expand_nvfp4_pair(uint8_t byte_val, float half_sc) {
    return pack_two_half<T>(
        e2m1_x2(byte_val & 0xFu) * half_sc,
        e2m1_x2(byte_val >> 4) * half_sc
    );
}

// =========================================================================
// NVFP4 Decode GEMV (M = 1..4): 32 weights / lane (2 block-16 groups)
// =========================================================================

template <typename T, int WARPS_PER_BLOCK, int M>
__global__ void nvfp4_gemv_mrow_kernel(
    const T* __restrict__ x,
    const uint8_t* __restrict__ blocks,
    const uint8_t* __restrict__ scales,
    float global_scale,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int32_t n_dim,
    int32_t k_dim
) {
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= n_dim) {
        return;
    }
    const int32_t k_blks = k_dim >> 4;
    const int64_t k_bytes = k_dim >> 1;
    const uint8_t* b_row = blocks + static_cast<int64_t>(row) * k_bytes;
    const uint8_t* s_row = scales + static_cast<int64_t>(row) * k_blks;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = 0.0f;
    }

    // Main vectorized loop: 32 elements (2 NVFP4 blocks = 16 bytes) per lane.
    const int32_t k_vec32 = k_dim & ~31;
    for (int32_t k = lane * 32; k < k_vec32; k += 1024) {
        const uint4 raw = load_u4_safe(b_row + (k >> 1));
        const int32_t blk0 = k >> 4;
        const uint8_t sc0 = s_row[blk0];
        const uint8_t sc1 = s_row[blk0 + 1];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint32_t* xp =
                reinterpret_cast<const uint32_t*>(x + static_cast<int64_t>(m) * k_dim + k);
            acc[m] += dot16_nvfp4<T>(raw.x, raw.y, sc0, xp);
            acc[m] += dot16_nvfp4<T>(raw.z, raw.w, sc1, xp + 8);
        }
    }
    // Optional trailing 16-element block when k_dim % 32 == 16.
    if (lane == 0 && k_vec32 < k_dim) {
        const uint8_t* bp = b_row + (k_vec32 >> 1);
        const uint32_t w0 = static_cast<uint32_t>(bp[0]) | (static_cast<uint32_t>(bp[1]) << 8)
            | (static_cast<uint32_t>(bp[2]) << 16) | (static_cast<uint32_t>(bp[3]) << 24);
        const uint32_t w1 = static_cast<uint32_t>(bp[4]) | (static_cast<uint32_t>(bp[5]) << 8)
            | (static_cast<uint32_t>(bp[6]) << 16) | (static_cast<uint32_t>(bp[7]) << 24);
        const uint8_t sc0 = s_row[k_vec32 >> 4];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint32_t* xp =
                reinterpret_cast<const uint32_t*>(x + static_cast<int64_t>(m) * k_dim + k_vec32);
            acc[m] += dot16_nvfp4<T>(w0, w1, sc0, xp);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], off);
        }
    }
    if (lane == 0) {
        const float b = (bias != nullptr) ? ayaka::to_float(bias[row]) : 0.0f;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            out[static_cast<int64_t>(m) * n_dim + row] =
                ayaka::from_float<T>(acc[m] * global_scale + b);
        }
    }
}

// =========================================================================
// NVFP4 Prefill SM80+ Tensor Core GEMM (BM x 64 x 32, 2 block-16 scales/step)
// =========================================================================

template <typename T, int BM>
__global__ void nvfp4_gemm_tc_kernel(
    const T* __restrict__ x,
    const uint8_t* __restrict__ blocks,
    const uint8_t* __restrict__ scales,
    float global_scale,
    const T* __restrict__ bias,
    T* __restrict__ y,
    int m,
    int n,
    int k
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int M_TILES = BM / 16;
    __shared__ __align__(16) T a_smem[2][BM][32 + 8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = (lane & 3) * 2;
    const int b_byte = lane & 3;

    const int row_base = blockIdx.y * BM;
    const int col_base = blockIdx.x * 64 + warp * 16;
    const int k_blks = k >> 4;
    const int k_bytes = k >> 1;

    float d[M_TILES][2][4] = {};

    constexpr int A_VECS = BM * 4;
    if (tid < A_VECS) {
        const int r_loc = tid >> 2;
        const int c_loc = (tid & 3) * 8;
        const int r_glb = row_base + r_loc;
        const T* src = x + (r_glb < m ? static_cast<int64_t>(r_glb) * k : 0) + c_loc;
        cp_async_ca_16(&a_smem[0][r_loc][c_loc], src, r_glb < m);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    int cur_stage = 0;
    for (int j = 0; j < k; j += 32) {
        const int next_j = j + 32;
        if (next_j < k) {
            const int next_stage = cur_stage ^ 1;
            if (tid < A_VECS) {
                const int r_loc = tid >> 2;
                const int c_loc = (tid & 3) * 8;
                const int r_glb = row_base + r_loc;
                const T* src =
                    x + (r_glb < m ? static_cast<int64_t>(r_glb) * k : 0) + next_j + c_loc;
                cp_async_ca_16(&a_smem[next_stage][r_loc][c_loc], src, r_glb < m);
            }
            cp_async_commit();
        }

        uint32_t b_frag[2][2][2];  // [ni][k_sub (0=blk0, 1=blk1)][0..1]
        const int blk0 = j >> 4;
        const int j_byte = j >> 1;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int n_row = col_base + ni * 8 + g;
            if (n_row < n) {
                const float hs0 = 0.5f * e4m3_to_float(scales[static_cast<int64_t>(n_row) * k_blks + blk0]);
                const float hs1 = 0.5f * e4m3_to_float(scales[static_cast<int64_t>(n_row) * k_blks + blk0 + 1]);
                const uint8_t* prow = blocks + static_cast<int64_t>(n_row) * k_bytes + j_byte;
                b_frag[ni][0][0] = expand_nvfp4_pair<T>(prow[b_byte + 0], hs0);
                b_frag[ni][0][1] = expand_nvfp4_pair<T>(prow[b_byte + 4], hs0);
                b_frag[ni][1][0] = expand_nvfp4_pair<T>(prow[b_byte + 8], hs1);
                b_frag[ni][1][1] = expand_nvfp4_pair<T>(prow[b_byte + 12], hs1);
            } else {
                b_frag[ni][0][0] = 0u;
                b_frag[ni][0][1] = 0u;
                b_frag[ni][1][0] = 0u;
                b_frag[ni][1][1] = 0u;
            }
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16;
#pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int r_loc = mi * 16 + g;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&a_smem[cur_stage][r_loc][k_off + t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&a_smem[cur_stage][r_loc + 8][k_off + t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&a_smem[cur_stage][r_loc][k_off + t + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&a_smem[cur_stage][r_loc + 8][k_off + t + 8]);
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    mma_m16n8k16<T>(
                        d[mi][ni][0], d[mi][ni][1], d[mi][ni][2], d[mi][ni][3],
                        a0, a1, a2, a3, b_frag[ni][ks][0], b_frag[ni][ks][1]
                    );
                }
            }
        }

        if (next_j < k) {
            cp_async_wait<0>();
            __syncthreads();
            cur_stage ^= 1;
        }
    }

#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int r0 = row_base + mi * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = col_base + ni * 8 + t;
            const int c1 = c0 + 1;
            const float b0 = (bias != nullptr && c0 < n) ? ayaka::to_float(bias[c0]) : 0.0f;
            const float b1 = (bias != nullptr && c1 < n) ? ayaka::to_float(bias[c1]) : 0.0f;
            if (r0 < m) {
                if (c0 < n) y[static_cast<int64_t>(r0) * n + c0] = ayaka::from_float<T>(d[mi][ni][0] * global_scale + b0);
                if (c1 < n) y[static_cast<int64_t>(r0) * n + c1] = ayaka::from_float<T>(d[mi][ni][1] * global_scale + b1);
            }
            if (r1 < m) {
                if (c0 < n) y[static_cast<int64_t>(r1) * n + c0] = ayaka::from_float<T>(d[mi][ni][2] * global_scale + b0);
                if (c1 < n) y[static_cast<int64_t>(r1) * n + c1] = ayaka::from_float<T>(d[mi][ni][3] * global_scale + b1);
            }
        }
    }
#endif
}

// =========================================================================
// Indexed Paged NVFP4 MoE (slot == 0 early exit)
// =========================================================================

template <typename T, int WARPS_PER_BLOCK>
__global__ void nvfp4_indexed_moe_gu_silu_kernel(
    const T* __restrict__ x,
    const uint8_t* __restrict__ blocks,
    const uint8_t* __restrict__ scales,
    float global_scale,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ slot_ids,
    T* __restrict__ act,
    int64_t xs0,
    int64_t ws0,
    int64_t ss0,
    int32_t hidden,
    int32_t inner
) {
    const int32_t route = blockIdx.y;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= inner) {
        return;
    }
    const int32_t slot = slot_ids[route];
    if (slot == 0) {
        if (lane == 0) {
            act[static_cast<int64_t>(route) * inner + row] = ayaka::from_float<T>(0.0f);
        }
        return;
    }
    const int32_t tok = tok_ids[route];
    const int32_t k_blks = hidden >> 4;
    const int64_t k_bytes = hidden >> 1;

    const T* x_row = x + static_cast<int64_t>(tok) * xs0;
    const uint8_t* bg = blocks + static_cast<int64_t>(slot) * ws0 + static_cast<int64_t>(row) * k_bytes;
    const uint8_t* bu = bg + static_cast<int64_t>(inner) * k_bytes;
    const uint8_t* sg = scales + static_cast<int64_t>(slot) * ss0 + static_cast<int64_t>(row) * k_blks;
    const uint8_t* su = sg + static_cast<int64_t>(inner) * k_blks;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int32_t k = lane * 32; k < hidden; k += 1024) {
        const uint32_t* xp = reinterpret_cast<const uint32_t*>(x_row + k);
        const uint4 raw_g = load_u4_safe(bg + (k >> 1));
        const uint4 raw_u = load_u4_safe(bu + (k >> 1));
        const int32_t blk0 = k >> 4;
        acc_g += dot16_nvfp4<T>(raw_g.x, raw_g.y, sg[blk0], xp);
        acc_g += dot16_nvfp4<T>(raw_g.z, raw_g.w, sg[blk0 + 1], xp + 8);
        acc_u += dot16_nvfp4<T>(raw_u.x, raw_u.y, su[blk0], xp);
        acc_u += dot16_nvfp4<T>(raw_u.z, raw_u.w, su[blk0 + 1], xp + 8);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xFFFFFFFFu, acc_g, off);
        acc_u += __shfl_down_sync(0xFFFFFFFFu, acc_u, off);
    }
    if (lane == 0) {
        acc_g *= global_scale;
        acc_u *= global_scale;
        const float y = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
        act[static_cast<int64_t>(route) * inner + row] = ayaka::from_float<T>(y);
    }
}

template <typename T, int WARPS_PER_BLOCK>
__global__ void nvfp4_indexed_moe_down_2row_kernel(
    const T* __restrict__ act,
    const uint8_t* __restrict__ blocks,
    const uint8_t* __restrict__ scales,
    float global_scale,
    const int32_t* __restrict__ slot_ids,
    T* __restrict__ out,
    int64_t ws0,
    int64_t ss0,
    int32_t hidden,
    int32_t inner
) {
    const int32_t route = blockIdx.y;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row0 = (blockIdx.x * WARPS_PER_BLOCK + warp) * 2;
    if (row0 >= hidden) {
        return;
    }
    const bool has_r1 = (row0 + 1) < hidden;
    const int32_t slot = slot_ids[route];
    if (slot == 0) {
        if (lane == 0) {
            out[static_cast<int64_t>(route) * hidden + row0] = ayaka::from_float<T>(0.0f);
            if (has_r1) {
                out[static_cast<int64_t>(route) * hidden + row0 + 1] = ayaka::from_float<T>(0.0f);
            }
        }
        return;
    }
    const int32_t k_blks = inner >> 4;
    const int64_t k_bytes = inner >> 1;

    const T* a_row = act + static_cast<int64_t>(route) * inner;
    const uint8_t* b0 = blocks + static_cast<int64_t>(slot) * ws0 + static_cast<int64_t>(row0) * k_bytes;
    const uint8_t* b1 = has_r1 ? (b0 + k_bytes) : b0;
    const uint8_t* s0 = scales + static_cast<int64_t>(slot) * ss0 + static_cast<int64_t>(row0) * k_blks;
    const uint8_t* s1 = has_r1 ? (s0 + k_blks) : s0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int32_t k = lane * 32; k < inner; k += 1024) {
        const uint32_t* ap = reinterpret_cast<const uint32_t*>(a_row + k);
        const uint4 raw0 = load_u4_safe(b0 + (k >> 1));
        const int32_t blk0 = k >> 4;
        acc0 += dot16_nvfp4<T>(raw0.x, raw0.y, s0[blk0], ap);
        acc0 += dot16_nvfp4<T>(raw0.z, raw0.w, s0[blk0 + 1], ap + 8);
        if (has_r1) {
            const uint4 raw1 = load_u4_safe(b1 + (k >> 1));
            acc1 += dot16_nvfp4<T>(raw1.x, raw1.y, s1[blk0], ap);
            acc1 += dot16_nvfp4<T>(raw1.z, raw1.w, s1[blk0 + 1], ap + 8);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        out[static_cast<int64_t>(route) * hidden + row0] = ayaka::from_float<T>(acc0 * global_scale);
        if (has_r1) {
            out[static_cast<int64_t>(route) * hidden + row0 + 1] =
                ayaka::from_float<T>(acc1 * global_scale);
        }
    }
}

template <typename T>
int32_t launch_nvfp4_gemm(
    const void* x,
    const uint8_t* blocks,
    const uint8_t* scales,
    float global_scale,
    const void* bias,
    void* out,
    int32_t m,
    int32_t n,
    int32_t k,
    cudaStream_t st
) {
    constexpr int kWarps = 4;
    const auto* xp = static_cast<const T*>(x);
    const auto* bp = static_cast<const T*>(bias);
    auto* op = static_cast<T*>(out);
    if (m <= 4 || (k % 32) != 0 || (reinterpret_cast<uintptr_t>(x) & 15) != 0) {
        const int32_t grid = (n + kWarps - 1) / kWarps;
        int32_t done = 0;
        while (done < m) {
            const int32_t chunk = (m - done >= 4) ? 4 : (m - done);
            const T* xm = xp + static_cast<int64_t>(done) * k;
            T* om = op + static_cast<int64_t>(done) * n;
            if (chunk == 1) {
                nvfp4_gemv_mrow_kernel<T, kWarps, 1><<<grid, kWarps * 32, 0, st>>>(
                    xm, blocks, scales, global_scale, bp, om, n, k
                );
            } else if (chunk == 2) {
                nvfp4_gemv_mrow_kernel<T, kWarps, 2><<<grid, kWarps * 32, 0, st>>>(
                    xm, blocks, scales, global_scale, bp, om, n, k
                );
            } else if (chunk == 3) {
                nvfp4_gemv_mrow_kernel<T, kWarps, 3><<<grid, kWarps * 32, 0, st>>>(
                    xm, blocks, scales, global_scale, bp, om, n, k
                );
            } else {
                nvfp4_gemv_mrow_kernel<T, kWarps, 4><<<grid, kWarps * 32, 0, st>>>(
                    xm, blocks, scales, global_scale, bp, om, n, k
                );
            }
            done += chunk;
        }
    } else if (m <= 16) {
        nvfp4_gemm_tc_kernel<T, 16><<<dim3((n + 63) / 64, (m + 15) / 16), 128, 0, st>>>(
            xp, blocks, scales, global_scale, bp, op, m, n, k
        );
    } else {
        nvfp4_gemm_tc_kernel<T, 32><<<dim3((n + 63) / 64, (m + 31) / 32), 128, 0, st>>>(
            xp, blocks, scales, global_scale, bp, op, m, n, k
        );
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

template <typename T>
int32_t launch_nvfp4_indexed_moe(
    const void* x,
    const uint8_t* gate_up_blocks,
    const uint8_t* gate_up_scales,
    float gate_up_global_scale,
    const uint8_t* down_blocks,
    const uint8_t* down_scales,
    float down_global_scale,
    const int32_t* token_ids,
    const int32_t* slot_ids,
    void* act_buf,
    void* out,
    int32_t num_routes,
    int32_t hidden,
    int32_t inner,
    int64_t xs0,
    int64_t gu_ws0,
    int64_t gu_ss0,
    int64_t dn_ws0,
    int64_t dn_ss0,
    cudaStream_t st
) {
    constexpr int kWarps = 4;
    const dim3 gu_grid((inner + kWarps - 1) / kWarps, num_routes);
    const dim3 dn_grid((hidden + kWarps * 2 - 1) / (kWarps * 2), num_routes);
    nvfp4_indexed_moe_gu_silu_kernel<T, kWarps><<<gu_grid, kWarps * 32, 0, st>>>(
        reinterpret_cast<const T*>(x), gate_up_blocks, gate_up_scales, gate_up_global_scale,
        token_ids, slot_ids, reinterpret_cast<T*>(act_buf),
        xs0, gu_ws0, gu_ss0, hidden, inner
    );
    nvfp4_indexed_moe_down_2row_kernel<T, kWarps><<<dn_grid, kWarps * 32, 0, st>>>(
        reinterpret_cast<const T*>(act_buf), down_blocks, down_scales, down_global_scale,
        slot_ids, reinterpret_cast<T*>(out),
        dn_ws0, dn_ss0, hidden, inner
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

// =========================================================================
// Inkling 2 NVFP4 MoE: per-expert outer scale (amax[e] / denom[0]),
// interleaved gate/up rows with softcapped SwiGLU, fused weighted-sum down.
// Supports BF16, FP16, and FP32, any hidden/inner divisible by 16.
// Zero host sync, zero temporary weight buffers, CUDA-Graph safe.
// =========================================================================

__device__ __forceinline__ uint2 load_u2_safe(const uint8_t* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        return *reinterpret_cast<const uint2*>(ptr);
    }
    uint32_t w0 = static_cast<uint32_t>(ptr[0])
        | (static_cast<uint32_t>(ptr[1]) << 8)
        | (static_cast<uint32_t>(ptr[2]) << 16)
        | (static_cast<uint32_t>(ptr[3]) << 24);
    uint32_t w1 = static_cast<uint32_t>(ptr[4])
        | (static_cast<uint32_t>(ptr[5]) << 8)
        | (static_cast<uint32_t>(ptr[6]) << 16)
        | (static_cast<uint32_t>(ptr[7]) << 24);
    return make_uint2(w0, w1);
}

template <typename T>
__device__ __forceinline__ void load16_f32(const T* ptr, float out[16]) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        out[i] = ayaka::to_float<T>(ptr[i]);
    }
}

template <>
__device__ __forceinline__ void load16_f32<__nv_bfloat16>(const __nv_bfloat16* ptr, float out[16]) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
        const uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8);
        const uint32_t pairs[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = unpack_two_half<__nv_bfloat16>(pairs[i]);
            out[2 * i] = f.x;
            out[2 * i + 1] = f.y;
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        out[i] = __bfloat162float(ptr[i]);
    }
}

template <>
__device__ __forceinline__ void load16_f32<__half>(const __half* ptr, float out[16]) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
        const uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8);
        const uint32_t pairs[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = unpack_two_half<__half>(pairs[i]);
            out[2 * i] = f.x;
            out[2 * i + 1] = f.y;
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        out[i] = __half2float(ptr[i]);
    }
}

template <>
__device__ __forceinline__ void load16_f32<float>(const float* ptr, float out[16]) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        const float4* p4 = reinterpret_cast<const float4*>(ptr);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v = p4[i];
            out[4 * i + 0] = v.x;
            out[4 * i + 1] = v.y;
            out[4 * i + 2] = v.z;
            out[4 * i + 3] = v.w;
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        out[i] = ptr[i];
    }
}

__device__ __forceinline__ float dot16_nvfp4_f32(
    uint32_t w0, uint32_t w1, uint8_t sc, const float xv[16]
) {
    const uint32_t words[2] = {w0, w1};
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const uint32_t word = words[w];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t byte_val = (word >> (b * 8)) & 0xFFu;
            acc = fmaf(e2m1_x2(byte_val & 0xFu), xv[w * 8 + b * 2], acc);
            acc = fmaf(e2m1_x2(byte_val >> 4), xv[w * 8 + b * 2 + 1], acc);
        }
    }
    return acc * (0.5f * e4m3_to_float(sc));
}

__device__ __forceinline__ float inkling_swiglu(
    float g, float u, float gate_cap, float up_cap
) {
    const float cg = tanhf(g / gate_cap) * gate_cap;
    const float cu = tanhf(u / up_cap) * up_cap;
    const float sig = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g)));
    return cg * sig * cu;
}

template <typename T, int WARPS_PER_BLOCK>
__global__ void nvfp4_inkling_moe_gu_kernel(
    const T* __restrict__ x,
    const uint8_t* __restrict__ gu_blocks,
    const uint8_t* __restrict__ gu_scales,
    const float* __restrict__ gu_amax,
    const float* __restrict__ gu_denom,
    const int32_t* __restrict__ expert_ids,
    T* __restrict__ act_buf,
    int64_t num_routes,
    int32_t top_k,
    int32_t hidden,
    int32_t inner,
    float gate_cap,
    float up_cap
) {
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t r = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (r >= inner) {
        return;
    }
    const int32_t k_blks = hidden >> 4;
    const int64_t k_bytes = hidden >> 1;
    const float denom = gu_denom[0];

    for (int64_t route = static_cast<int64_t>(blockIdx.y); route < num_routes; route += gridDim.y) {
        const int64_t tok = route / top_k;
        const int32_t e = expert_ids[route];
        const int64_t gate_row = static_cast<int64_t>(e) * (2 * static_cast<int64_t>(inner)) + (2 * r);

        const T* x_row = x + tok * hidden;
        const uint8_t* gb_row = gu_blocks + gate_row * k_bytes;
        const uint8_t* ub_row = gb_row + k_bytes;
        const uint8_t* gs_row = gu_scales + gate_row * k_blks;
        const uint8_t* us_row = gs_row + k_blks;

        float g_acc = 0.0f;
        float u_acc = 0.0f;
        for (int32_t blk = lane; blk < k_blks; blk += 32) {
            float xv[16];
            load16_f32<T>(x_row + static_cast<int64_t>(blk) * 16, xv);
            const uint2 gw = load_u2_safe(gb_row + static_cast<int64_t>(blk) * 8);
            const uint2 uw = load_u2_safe(ub_row + static_cast<int64_t>(blk) * 8);
            g_acc += dot16_nvfp4_f32(gw.x, gw.y, gs_row[blk], xv);
            u_acc += dot16_nvfp4_f32(uw.x, uw.y, us_row[blk], xv);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, off);
            u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, off);
        }
        if (lane == 0) {
            const float outer = gu_amax[e] / denom;
            const float g = g_acc * outer;
            const float u = u_acc * outer;
            act_buf[route * inner + r] =
                ayaka::from_float<T>(inkling_swiglu(g, u, gate_cap, up_cap));
        }
    }
}

template <typename T, int WARPS_PER_BLOCK>
__global__ void nvfp4_inkling_moe_down_kernel(
    const T* __restrict__ act_buf,
    const uint8_t* __restrict__ dn_blocks,
    const uint8_t* __restrict__ dn_scales,
    const float* __restrict__ dn_amax,
    const float* __restrict__ dn_denom,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ route_weights,
    T* __restrict__ out,
    int64_t num_tokens,
    int32_t top_k,
    int32_t hidden,
    int32_t inner
) {
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= hidden) {
        return;
    }
    const int32_t in_blks = inner >> 4;
    const int64_t in_bytes = inner >> 1;
    const float inv_denom = 1.0f / dn_denom[0];

    for (int64_t tok = static_cast<int64_t>(blockIdx.y); tok < num_tokens; tok += gridDim.y) {
        float total = 0.0f;
        for (int32_t j = 0; j < top_k; ++j) {
            const int64_t route = tok * top_k + j;
            const int32_t e = expert_ids[route];
            const T* a_row = act_buf + route * inner;
            const int64_t dn_row = static_cast<int64_t>(e) * hidden + row;
            const uint8_t* db_row = dn_blocks + dn_row * in_bytes;
            const uint8_t* ds_row = dn_scales + dn_row * in_blks;

            float acc = 0.0f;
            for (int32_t blk = lane; blk < in_blks; blk += 32) {
                float av[16];
                load16_f32<T>(a_row + static_cast<int64_t>(blk) * 16, av);
                const uint2 dw = load_u2_safe(db_row + static_cast<int64_t>(blk) * 8);
                acc += dot16_nvfp4_f32(dw.x, dw.y, ds_row[blk], av);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            }
            if (lane == 0) {
                total = fmaf(acc * (dn_amax[e] * inv_denom), route_weights[route], total);
            }
        }
        if (lane == 0) {
            out[tok * hidden + row] = ayaka::from_float<T>(total);
        }
    }
}

template <typename T>
int32_t launch_nvfp4_inkling_moe(
    const void* x,
    const uint8_t* gu_blocks,
    const uint8_t* gu_scales,
    const float* gu_amax,
    const float* gu_denom,
    const uint8_t* dn_blocks,
    const uint8_t* dn_scales,
    const float* dn_amax,
    const float* dn_denom,
    const int32_t* expert_ids,
    const float* route_weights,
    void* act_buf,
    void* out,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden,
    int32_t inner,
    float gate_cap,
    float up_cap,
    cudaStream_t st
) {
    constexpr int kWarps = 4;
    const int64_t num_routes = static_cast<int64_t>(num_tokens) * static_cast<int64_t>(top_k);
    const uint32_t gu_grid_y = static_cast<uint32_t>(num_routes < 65535 ? num_routes : 65535);
    const uint32_t dn_grid_y = static_cast<uint32_t>(num_tokens < 65535 ? num_tokens : 65535);
    const dim3 gu_grid((inner + kWarps - 1) / kWarps, gu_grid_y);
    const dim3 dn_grid((hidden + kWarps - 1) / kWarps, dn_grid_y);
    nvfp4_inkling_moe_gu_kernel<T, kWarps><<<gu_grid, kWarps * 32, 0, st>>>(
        reinterpret_cast<const T*>(x), gu_blocks, gu_scales, gu_amax, gu_denom,
        expert_ids, reinterpret_cast<T*>(act_buf),
        num_routes, top_k, hidden, inner, gate_cap, up_cap
    );
    nvfp4_inkling_moe_down_kernel<T, kWarps><<<dn_grid, kWarps * 32, 0, st>>>(
        reinterpret_cast<const T*>(act_buf), dn_blocks, dn_scales, dn_amax, dn_denom,
        expert_ids, route_weights, reinterpret_cast<T*>(out),
        static_cast<int64_t>(num_tokens), top_k, hidden, inner
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

// NVFP4 rows for the grouped kernels: 32 weights are 16 bytes and two block-16 scales.
struct GroupedNvfp4 {
    const uint8_t* blocks;
    const uint8_t* scales;
    const float* amax;
    const float* denom;
    int32_t cols;
    int32_t expert = 0;

    static constexpr int kWeightBytes = 16;
    static constexpr int kScaleBytes = 2;
    static constexpr int kStageCols = 128;

    __device__ __forceinline__ void place(int32_t e, const uint8_t* expert_blocks, const uint8_t* expert_scales) {
        expert = e;
        blocks = expert_blocks;
        scales = expert_scales;
    }
    __device__ __forceinline__ void select(int32_t e, int32_t rows, int32_t) {
        const int64_t row = static_cast<int64_t>(e) * rows;
        place(e, blocks + row * (cols >> 1), scales + row * (cols >> 4));
    }
    __device__ __forceinline__ float outer() const { return amax[expert] / denom[0]; }
    __device__ __forceinline__ const uint8_t* weight_row(int32_t row) const {
        return blocks + static_cast<int64_t>(row) * (cols >> 1);
    }
    __device__ __forceinline__ const uint8_t* scale_row(int32_t row) const {
        return scales + static_cast<int64_t>(row) * (cols >> 4);
    }
    __device__ static __forceinline__ uint32_t pair(const uint8_t* w, const uint8_t* sc, int half, int at) {
        return expand_nvfp4_pair<__nv_bfloat16>(w[half * 8 + at], 0.5f * e4m3_to_float(sc[half]));
    }
};

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_nvfp4_inkling_moe_grouped(
    const void* x,
    const uint8_t* gu_blocks,
    const uint8_t* gu_scales,
    const float* gu_amax,
    const float* gu_denom,
    const uint8_t* dn_blocks,
    const uint8_t* dn_scales,
    const float* dn_amax,
    const float* dn_denom,
    const int32_t* sorted_experts,
    const int32_t* order,
    const int32_t* item_starts,
    const float* route_weights,
    void* act_buf,
    float* part_buf,
    void* out,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden,
    int32_t inner,
    int32_t num_items,
    float gate_cap,
    float up_cap,
    void* stream
) {
    if (num_tokens == 0) return 0;
    const ayaka::inkling_grouped::Launch args{
        x, sorted_experts, order, item_starts, route_weights, act_buf, part_buf, out,
        num_tokens, top_k, hidden, inner, num_items, gate_cap, up_cap
    };
    if (!gu_blocks || !gu_scales || !gu_amax || !gu_denom || !dn_blocks || !dn_scales || !dn_amax || !dn_denom ||
        ((reinterpret_cast<uintptr_t>(gu_blocks) | reinterpret_cast<uintptr_t>(dn_blocks)) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(gu_scales) | reinterpret_cast<uintptr_t>(dn_scales)) & 7u) != 0u ||
        ayaka::inkling_grouped::check(args) != 0) {
        return -1;
    }
    return ayaka::inkling_grouped::launch(
        args,
        GroupedNvfp4{gu_blocks, gu_scales, gu_amax, gu_denom, hidden},
        GroupedNvfp4{dn_blocks, dn_scales, dn_amax, dn_denom, inner},
        reinterpret_cast<cudaStream_t>(stream)
    );
}

AYAKA_API int32_t ayaka_nvfp4_inkling_moe_slots(
    const void* x,
    const void* const* item_weights,
    const float* gu_amax,
    const float* gu_denom,
    const float* dn_amax,
    const float* dn_denom,
    const int32_t* sorted_experts,
    const int32_t* order,
    const int32_t* item_starts,
    const float* route_weights,
    void* act_buf,
    float* part_buf,
    void* out,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden,
    int32_t inner,
    int32_t num_items,
    float gate_cap,
    float up_cap,
    void* stream
) {
    if (num_tokens == 0) return 0;
    const ayaka::inkling_grouped::Launch args{
        x, sorted_experts, order, item_starts, route_weights, act_buf, part_buf, out,
        num_tokens, top_k, hidden, inner, num_items, gate_cap, up_cap
    };
    if (!item_weights || !gu_amax || !gu_denom || !dn_amax || !dn_denom ||
        ayaka::inkling_grouped::check(args, false) != 0) {
        return -1;
    }
    using Slotted = ayaka::inkling_grouped::Slotted<GroupedNvfp4>;
    const auto* table = reinterpret_cast<const uint8_t* const*>(item_weights);
    return ayaka::inkling_grouped::launch(
        args,
        Slotted{{nullptr, nullptr, gu_amax, gu_denom, hidden}, table, 0},
        Slotted{{nullptr, nullptr, dn_amax, dn_denom, inner}, table, 2},
        reinterpret_cast<cudaStream_t>(stream)
    );
}

AYAKA_API int32_t ayaka_nvfp4_inkling_moe(
    const void* x,
    const uint8_t* gu_blocks,
    const uint8_t* gu_scales,
    const float* gu_amax,
    const float* gu_denom,
    const uint8_t* dn_blocks,
    const uint8_t* dn_scales,
    const float* dn_amax,
    const float* dn_denom,
    const int32_t* expert_ids,
    const float* route_weights,
    void* act_buf,
    void* out,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden,
    int32_t inner,
    float gate_cap,
    float up_cap,
    int32_t dtype_code,
    void* stream
) {
    if (num_tokens == 0) return 0;
    if (!x || !gu_blocks || !gu_scales || !gu_amax || !gu_denom ||
        !dn_blocks || !dn_scales || !dn_amax || !dn_denom ||
        !expert_ids || !route_weights || !act_buf || !out ||
        num_tokens < 0 || top_k <= 0 || hidden <= 0 || inner <= 0 ||
        (hidden % 16) != 0 || (inner % 16) != 0) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == AYAKA_DTYPE_BF16) {
        return launch_nvfp4_inkling_moe<__nv_bfloat16>(
            x, gu_blocks, gu_scales, gu_amax, gu_denom,
            dn_blocks, dn_scales, dn_amax, dn_denom,
            expert_ids, route_weights, act_buf, out,
            num_tokens, top_k, hidden, inner, gate_cap, up_cap, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP16) {
        return launch_nvfp4_inkling_moe<__half>(
            x, gu_blocks, gu_scales, gu_amax, gu_denom,
            dn_blocks, dn_scales, dn_amax, dn_denom,
            expert_ids, route_weights, act_buf, out,
            num_tokens, top_k, hidden, inner, gate_cap, up_cap, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP32) {
        return launch_nvfp4_inkling_moe<float>(
            x, gu_blocks, gu_scales, gu_amax, gu_denom,
            dn_blocks, dn_scales, dn_amax, dn_denom,
            expert_ids, route_weights, act_buf, out,
            num_tokens, top_k, hidden, inner, gate_cap, up_cap, st
        );
    }
    return -2;
}

AYAKA_API int32_t ayaka_nvfp4_gemm(
    const void* x,
    const uint8_t* blocks,
    const uint8_t* scales,
    float global_scale,
    const void* bias,
    void* out,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t dtype_code,
    void* stream
) {
    if (!m) return 0;
    if (!x || !blocks || !scales || !out || m < 0 || n <= 0 || k <= 0 || (k % 16) != 0) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == AYAKA_DTYPE_BF16) {
        return launch_nvfp4_gemm<__nv_bfloat16>(
            x, blocks, scales, global_scale, bias, out, m, n, k, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP16) {
        return launch_nvfp4_gemm<__half>(
            x, blocks, scales, global_scale, bias, out, m, n, k, st
        );
    }
    return -2;
}

AYAKA_API int32_t ayaka_nvfp4_indexed_moe(
    const void* x,
    const uint8_t* gate_up_blocks,
    const uint8_t* gate_up_scales,
    float gate_up_global_scale,
    const uint8_t* down_blocks,
    const uint8_t* down_scales,
    float down_global_scale,
    const int32_t* token_ids,
    const int32_t* slot_ids,
    void* act_buf,
    void* out,
    int32_t num_routes,
    int32_t hidden,
    int32_t inner,
    int64_t xs0,
    int64_t gu_ws0,
    int64_t gu_ss0,
    int64_t dn_ws0,
    int64_t dn_ss0,
    int32_t dtype_code,
    void* stream
) {
    if (!x || !gate_up_blocks || !gate_up_scales || !down_blocks || !down_scales ||
        !token_ids || !slot_ids || !act_buf || !out || num_routes <= 0 ||
        hidden <= 0 || inner <= 0 || (hidden % 32) != 0 || (inner % 32) != 0) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == AYAKA_DTYPE_BF16) {
        return launch_nvfp4_indexed_moe<__nv_bfloat16>(
            x, gate_up_blocks, gate_up_scales, gate_up_global_scale,
            down_blocks, down_scales, down_global_scale,
            token_ids, slot_ids, act_buf, out, num_routes, hidden, inner,
            xs0, gu_ws0, gu_ss0, dn_ws0, dn_ss0, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP16) {
        return launch_nvfp4_indexed_moe<__half>(
            x, gate_up_blocks, gate_up_scales, gate_up_global_scale,
            down_blocks, down_scales, down_global_scale,
            token_ids, slot_ids, act_buf, out, num_routes, hidden, inner,
            xs0, gu_ws0, gu_ss0, dn_ws0, dn_ss0, st
        );
    }
    return -2;
}

}  // extern "C"
