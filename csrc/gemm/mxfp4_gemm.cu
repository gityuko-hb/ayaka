/*
 * MXFP4 (E2M1 + UE8M0 block-32) decode GEMV (M=1..4), prefill SM80 TC GEMM, batched routed
 * linear (eliminating Python per-expert loops), and indexed paged MoE (with slot == 0 early exit).
 *
 * Uses branchless 2-ALU-instruction in-register E2M1 decode (0xC8643210u packed 4-bit LUT) on
 * normal UE8M0 scales (2..252) while preserving bit-exact subnormal/overflow cast-to-T semantics
 * on extreme exponents (sc < 2 || sc > 252).
 */

#include <math.h>

#include "packed_gemm.cuh"

namespace {

using namespace ayaka::packed;

// Exact binary scaling, including subnormals. The 0xff scale follows the
// engine's ldexp convention (exponent +128), not an implicit NaN sentinel.
__device__ __forceinline__ float expand_exact(int nibble, int scale) {
    uint32_t sign = static_cast<uint32_t>(nibble & 8) << 28;
    int value = nibble & 7;
    if (!value) return __uint_as_float(sign);
    // 0.5, 1, 1.5, 2, 3, 4, 6 have exponents -1, 0, 0, 1, 1, 2, 2.
    int exponent = scale + (value >> 1) - 1;
    if (exponent >= 255) return __uint_as_float(sign | 0x7f800000u);
    uint32_t fraction = (value >= 3 && (value & 1)) ? 0x400000u : 0;
    if (exponent <= 0) {
        return __uint_as_float(sign | ((0x800000u | fraction) >> (1 - exponent)));
    }
    return __uint_as_float(sign | (exponent << 23) | fraction);
}

// Branchless in-register E2M1 * 2 decode: {0, 1, 2, 3, 4, 6, 8, 12} with IEEE sign bit.
__device__ __forceinline__ float e2m1_x2(uint32_t nibble) {
    const uint32_t mag2 = (0xC8643210u >> ((nibble & 7u) << 2)) & 0xFu;
    const float v = __uint2float_rn(mag2);
    return __uint_as_float(__float_as_uint(v) | ((nibble & 8u) << 28));
}

template <typename T>
__device__ __forceinline__ uint32_t expand_byte_pair(uint8_t byte_val, int sc) {
    if (sc >= 2 && sc <= 252) {
        const float half_scale = __uint_as_float(static_cast<uint32_t>(sc - 1) << 23);
        return pack_two_half<T>(
            e2m1_x2(byte_val & 0xFu) * half_scale,
            e2m1_x2(byte_val >> 4) * half_scale
        );
    }
    return pack_two_half<T>(expand_exact(byte_val & 15, sc), expand_exact(byte_val >> 4, sc));
}

__device__ __forceinline__ uint4 load_block16(const uint8_t* bptr) {
    if ((reinterpret_cast<uintptr_t>(bptr) & 15u) == 0u) {
        return *reinterpret_cast<const uint4*>(bptr);
    }
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = static_cast<uint32_t>(bptr[4 * i + 0])
            | (static_cast<uint32_t>(bptr[4 * i + 1]) << 8)
            | (static_cast<uint32_t>(bptr[4 * i + 2]) << 16)
            | (static_cast<uint32_t>(bptr[4 * i + 3]) << 24);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// Dot product of 1 MXFP4 block (32 E2M1 weights = 16 bytes + 1 UE8M0 scale) with 32 activations.
template <typename T>
__device__ __forceinline__ float dot32_mxfp4(
    const uint4 raw, int sc, const uint32_t* x_pairs
) {
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    if (sc >= 2 && sc <= 252) {
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t word = words[w];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t byte_val = (word >> (b * 8)) & 0xFFu;
                const float2 xf = unpack_two_half<T>(x_pairs[w * 4 + b]);
                acc = fmaf(e2m1_x2(byte_val & 0xFu), xf.x, acc);
                acc = fmaf(e2m1_x2(byte_val >> 4), xf.y, acc);
            }
        }
        const float half_scale = __uint_as_float(static_cast<uint32_t>(sc - 1) << 23);
        return acc * half_scale;
    }
    // Preserve exact cast-to-T dequantization semantics for extreme scales (0, 1, 253..255).
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t word = words[w];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint8_t byte_val = static_cast<uint8_t>((word >> (b * 8)) & 0xFFu);
            const uint32_t w_pair = pack_two_half<T>(
                expand_exact(byte_val & 15, sc), expand_exact(byte_val >> 4, sc)
            );
            const float2 wf = unpack_two_half<T>(w_pair);
            const float2 xf = unpack_two_half<T>(x_pairs[w * 4 + b]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    return acc;
}

// Multi-row decode GEMV (M = 1..4): reads each weight block once and reuses across all M rows.
template <typename T, int M>
__global__ void mxfp4_gemv_mrow_kernel(
    const T* __restrict__ x,
    const uint8_t* __restrict__ blocks,
    const uint8_t* __restrict__ scales,
    T* __restrict__ y,
    int n,
    int k
) {
    __shared__ __align__(16) T s_x[M][1024];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp;
    const bool valid_row = row < n;

    const int k_blks = k >> 5;
    const int64_t blk_row_off = static_cast<int64_t>(row) * (k >> 1);
    const int64_t sc_row_off = static_cast<int64_t>(row) * k_blks;

    float sum[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        sum[m] = 0.0f;
    }

    for (int base = 0; base < k; base += 1024) {
        const int chunk = (k - base >= 1024) ? 1024 : (k - base);
        const int vec_count = chunk >> 3;
        if (tid < vec_count) {
            const int off = tid * 8;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                *reinterpret_cast<uint4*>(&s_x[m][off]) =
                    *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * k + base + off);
            }
        }
        __syncthreads();

        const int local_blk_off = lane * 32;
        if (valid_row && local_blk_off < chunk) {
            const int blk_idx = (base >> 5) + lane;
            const int sc = scales[sc_row_off + blk_idx];
            const uint4 raw = load_block16(blocks + blk_row_off + (blk_idx << 4));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint32_t* sx_pairs = reinterpret_cast<const uint32_t*>(&s_x[m][local_blk_off]);
                sum[m] += dot32_mxfp4<T>(raw, sc, sx_pairs);
            }
        }
        __syncthreads();
    }

    if (valid_row) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                sum[m] += __shfl_down_sync(0xffffffffu, sum[m], off);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                y[static_cast<int64_t>(m) * n + row] = ayaka::from_float<T>(sum[m]);
            }
        }
    }
}

// Batched per-route linear: x [R, K], blocks [R, N, K/32, 16], scales [R, N, K/32] -> y [R, N].
template <typename T>
__global__ void mxfp4_routed_linear_kernel(
    const T* __restrict__ x,
    const uint8_t* __restrict__ blocks,
    const uint8_t* __restrict__ scales,
    T* __restrict__ y,
    int n,
    int k
) {
    const int route = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n) {
        return;
    }
    const int k_blks = k >> 5;
    const int64_t k_bytes = k >> 1;
    const T* x_row = x + static_cast<int64_t>(route) * k;
    const uint8_t* b_row =
        blocks + (static_cast<int64_t>(route) * n + row) * k_bytes;
    const uint8_t* s_row =
        scales + (static_cast<int64_t>(route) * n + row) * k_blks;

    float acc = 0.0f;
    for (int blk = lane; blk < k_blks; blk += 32) {
        const uint4 raw = load_block16(b_row + (static_cast<int64_t>(blk) << 4));
        const uint32_t* xp = reinterpret_cast<const uint32_t*>(x_row + (blk << 5));
        acc += dot32_mxfp4<T>(raw, s_row[blk], xp);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[static_cast<int64_t>(route) * n + row] = ayaka::from_float<T>(acc);
    }
}

// Indexed paged MXFP4 MoE: fused gate_up + SiLU*mul (slot == 0 early exit).
template <typename T, int WARPS_PER_BLOCK>
__global__ void mxfp4_indexed_moe_gu_silu_kernel(
    const T* __restrict__ x,
    const uint8_t* __restrict__ blocks,
    const uint8_t* __restrict__ scales,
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
    const int32_t k_blks = hidden >> 5;
    const int64_t k_bytes = hidden >> 1;

    const T* x_row = x + static_cast<int64_t>(tok) * xs0;
    const uint8_t* bg = blocks + static_cast<int64_t>(slot) * ws0 + static_cast<int64_t>(row) * k_bytes;
    const uint8_t* bu = bg + static_cast<int64_t>(inner) * k_bytes;
    const uint8_t* sg = scales + static_cast<int64_t>(slot) * ss0 + static_cast<int64_t>(row) * k_blks;
    const uint8_t* su = sg + static_cast<int64_t>(inner) * k_blks;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int32_t blk = lane; blk < k_blks; blk += 32) {
        const uint32_t* xp = reinterpret_cast<const uint32_t*>(x_row + (blk << 5));
        const uint4 raw_g = load_block16(bg + (static_cast<int64_t>(blk) << 4));
        const uint4 raw_u = load_block16(bu + (static_cast<int64_t>(blk) << 4));
        acc_g += dot32_mxfp4<T>(raw_g, sg[blk], xp);
        acc_u += dot32_mxfp4<T>(raw_u, su[blk], xp);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xFFFFFFFFu, acc_g, off);
        acc_u += __shfl_down_sync(0xFFFFFFFFu, acc_u, off);
    }
    if (lane == 0) {
        const float y = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
        act[static_cast<int64_t>(route) * inner + row] = ayaka::from_float<T>(y);
    }
}

template <typename T, int WARPS_PER_BLOCK>
__global__ void mxfp4_indexed_moe_down_2row_kernel(
    const T* __restrict__ act,
    const uint8_t* __restrict__ blocks,
    const uint8_t* __restrict__ scales,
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
    const int32_t k_blks = inner >> 5;
    const int64_t k_bytes = inner >> 1;

    const T* a_row = act + static_cast<int64_t>(route) * inner;
    const uint8_t* b0 = blocks + static_cast<int64_t>(slot) * ws0 + static_cast<int64_t>(row0) * k_bytes;
    const uint8_t* b1 = has_r1 ? (b0 + k_bytes) : b0;
    const uint8_t* s0 = scales + static_cast<int64_t>(slot) * ss0 + static_cast<int64_t>(row0) * k_blks;
    const uint8_t* s1 = has_r1 ? (s0 + k_blks) : s0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int32_t blk = lane; blk < k_blks; blk += 32) {
        const uint32_t* ap = reinterpret_cast<const uint32_t*>(a_row + (blk << 5));
        const uint4 raw0 = load_block16(b0 + (static_cast<int64_t>(blk) << 4));
        acc0 += dot32_mxfp4<T>(raw0, s0[blk], ap);
        if (has_r1) {
            const uint4 raw1 = load_block16(b1 + (static_cast<int64_t>(blk) << 4));
            acc1 += dot32_mxfp4<T>(raw1, s1[blk], ap);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        out[static_cast<int64_t>(route) * hidden + row0] = ayaka::from_float<T>(acc0);
        if (has_r1) {
            out[static_cast<int64_t>(route) * hidden + row0 + 1] = ayaka::from_float<T>(acc1);
        }
    }
}

template <typename T, int BM>
__global__ void mxfp4_gemm_kernel(
    const T* __restrict__ x,
    const uint8_t* __restrict__ blocks,
    const uint8_t* __restrict__ scales,
    T* __restrict__ y,
    int m,
    int n,
    int k
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // SM80 Tensor Core tiled GEMM (BM x 64 x 32):
    // 4 warps/CTA (128 threads), 16 columns/warp (two 8-col MMA tiles),
    // M_TILES = BM / 16 row tiles, BK = 32 (exact match to 1 MXFP4 scale block!).
    constexpr int M_TILES = BM / 16;
    __shared__ __align__(16) T a_smem[2][BM][32 + 8];  // +8 padding avoids bank conflicts

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = (lane & 3) * 2;
    const int b_byte = lane & 3;  // 2 nibbles = 1 byte per half-fragment

    const int row_base = blockIdx.y * BM;
    const int col_base = blockIdx.x * 64 + warp * 16;
    const int k_blks = k >> 5;
    const int k_bytes = k >> 1;

    float d[M_TILES][2][4] = {};

    // Stage 0 async load of A [BM, 32] (BM * 4 cp.async 16B transfers).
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

        uint32_t b_frag[2][2][2];  // [ni][k_sub][0..1]
        const int blk_idx = j >> 5;
        const int j_byte = j >> 1;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int n_row = col_base + ni * 8 + g;
            if (n_row < n) {
                const int sc = scales[static_cast<int64_t>(n_row) * k_blks + blk_idx];
                const uint8_t* prow = blocks + static_cast<int64_t>(n_row) * k_bytes + j_byte;
                b_frag[ni][0][0] = expand_byte_pair<T>(prow[b_byte + 0], sc);
                b_frag[ni][0][1] = expand_byte_pair<T>(prow[b_byte + 4], sc);
                b_frag[ni][1][0] = expand_byte_pair<T>(prow[b_byte + 8], sc);
                b_frag[ni][1][1] = expand_byte_pair<T>(prow[b_byte + 12], sc);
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
            if (r0 < m) {
                if (c0 < n) y[static_cast<int64_t>(r0) * n + c0] = ayaka::from_float<T>(d[mi][ni][0]);
                if (c1 < n) y[static_cast<int64_t>(r0) * n + c1] = ayaka::from_float<T>(d[mi][ni][1]);
            }
            if (r1 < m) {
                if (c0 < n) y[static_cast<int64_t>(r1) * n + c0] = ayaka::from_float<T>(d[mi][ni][2]);
                if (c1 < n) y[static_cast<int64_t>(r1) * n + c1] = ayaka::from_float<T>(d[mi][ni][3]);
            }
        }
    }
#endif
}

template <typename T>
int32_t launch_mxfp4(
    const void* x,
    const uint8_t* blocks,
    const uint8_t* scales,
    void* y,
    int32_t m,
    int32_t n,
    int32_t k,
    void* stream
) {
    auto s = reinterpret_cast<cudaStream_t>(stream);
    const auto* xp = static_cast<const T*>(x);
    auto* yp = static_cast<T*>(y);
    if (m == 1) {
        mxfp4_gemv_mrow_kernel<T, 1><<<(n + 3) / 4, 128, 0, s>>>(xp, blocks, scales, yp, n, k);
    } else if (m == 2) {
        mxfp4_gemv_mrow_kernel<T, 2><<<(n + 3) / 4, 128, 0, s>>>(xp, blocks, scales, yp, n, k);
    } else if (m == 3) {
        mxfp4_gemv_mrow_kernel<T, 3><<<(n + 3) / 4, 128, 0, s>>>(xp, blocks, scales, yp, n, k);
    } else if (m == 4) {
        mxfp4_gemv_mrow_kernel<T, 4><<<(n + 3) / 4, 128, 0, s>>>(xp, blocks, scales, yp, n, k);
    } else if (m <= 16) {
        mxfp4_gemm_kernel<T, 16><<<dim3((n + 63) / 64, (m + 15) / 16), 128, 0, s>>>(
            xp, blocks, scales, yp, m, n, k
        );
    } else {
        mxfp4_gemm_kernel<T, 32><<<dim3((n + 63) / 64, (m + 31) / 32), 128, 0, s>>>(
            xp, blocks, scales, yp, m, n, k
        );
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

template <typename T>
int32_t launch_mxfp4_indexed_moe(
    const void* x,
    const uint8_t* gate_up_blocks,
    const uint8_t* gate_up_scales,
    const uint8_t* down_blocks,
    const uint8_t* down_scales,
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
    mxfp4_indexed_moe_gu_silu_kernel<T, kWarps><<<gu_grid, kWarps * 32, 0, st>>>(
        reinterpret_cast<const T*>(x), gate_up_blocks, gate_up_scales,
        token_ids, slot_ids, reinterpret_cast<T*>(act_buf),
        xs0, gu_ws0, gu_ss0, hidden, inner
    );
    mxfp4_indexed_moe_down_2row_kernel<T, kWarps><<<dn_grid, kWarps * 32, 0, st>>>(
        reinterpret_cast<const T*>(act_buf), down_blocks, down_scales,
        slot_ids, reinterpret_cast<T*>(out),
        dn_ws0, dn_ss0, hidden, inner
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_mxfp4_gemm(
    const void* x,
    const uint8_t* blocks,
    const uint8_t* scales,
    void* y,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t dtype,
    void* stream
) {
    if (!m) return 0;
    if (!x || !blocks || !scales || !y || m < 0 || n <= 0 || k <= 0 || (k % 32) != 0 ||
        (reinterpret_cast<uintptr_t>(x) & 15)) {
        return -1;
    }
    if (dtype == AYAKA_DTYPE_BF16) {
        return launch_mxfp4<__nv_bfloat16>(x, blocks, scales, y, m, n, k, stream);
    }
    if (dtype == AYAKA_DTYPE_FP16) {
        return launch_mxfp4<__half>(x, blocks, scales, y, m, n, k, stream);
    }
    return -2;
}

AYAKA_API int32_t ayaka_mxfp4_routed_linear(
    const void* x,
    const uint8_t* blocks,
    const uint8_t* scales,
    void* y,
    int32_t num_routes,
    int32_t n,
    int32_t k,
    int32_t dtype,
    void* stream
) {
    if (!num_routes) return 0;
    if (!x || !blocks || !scales || !y || num_routes < 0 || n <= 0 || k <= 0 || (k % 32) != 0) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid((n + 3) / 4, num_routes);
    if (dtype == AYAKA_DTYPE_BF16) {
        mxfp4_routed_linear_kernel<__nv_bfloat16><<<grid, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x), blocks, scales,
            static_cast<__nv_bfloat16*>(y), n, k
        );
    } else if (dtype == AYAKA_DTYPE_FP16) {
        mxfp4_routed_linear_kernel<__half><<<grid, 128, 0, s>>>(
            static_cast<const __half*>(x), blocks, scales,
            static_cast<__half*>(y), n, k
        );
    } else {
        return -2;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

AYAKA_API int32_t ayaka_mxfp4_indexed_moe(
    const void* x,
    const uint8_t* gate_up_blocks,
    const uint8_t* gate_up_scales,
    const uint8_t* down_blocks,
    const uint8_t* down_scales,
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
        return launch_mxfp4_indexed_moe<__nv_bfloat16>(
            x, gate_up_blocks, gate_up_scales, down_blocks, down_scales, token_ids, slot_ids,
            act_buf, out, num_routes, hidden, inner, xs0, gu_ws0, gu_ss0, dn_ws0, dn_ss0, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP16) {
        return launch_mxfp4_indexed_moe<__half>(
            x, gate_up_blocks, gate_up_scales, down_blocks, down_scales, token_ids, slot_ids,
            act_buf, out, num_routes, hidden, inner, xs0, gu_ws0, gu_ss0, dn_ws0, dn_ss0, st
        );
    }
    return -2;
}

}  // extern "C"
