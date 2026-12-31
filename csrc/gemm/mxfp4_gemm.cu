/*
 * MXFP4 (E2M1 + UE8M0 block-32) decode GEMV (M=1..4), prefill SM80 TC GEMM, batched routed
 * linear (eliminating Python per-expert loops), and indexed paged MoE (with slot == 0 early exit).
 *
 * E2M1 weights are decoded in registers, as FP16 numbers for the GEMV kernels and with a packed 4-bit table
 * for the GEMM. Blocks with an extreme UE8M0 scale (sc < 2 || sc > 252) keep the subnormals and overflows of
 * weights that were cast to T.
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

// The eight weights of `w`, each 2^14 times too small: the three magnitude bits of an E2M1 number, put at the
// top of the mantissa and the low end of the exponent of an FP16 number, are the same number with another bias.
__device__ __forceinline__ void unpack8(uint32_t w, float (&q)[8]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t n = w >> (4 * i);
        const uint32_t pair = ((n & 0x00070007u) << 9) | ((n & 0x00080008u) << 12);
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&pair));
        q[i] = v.x;
        q[i + 4] = v.y;
    }
}

__device__ __forceinline__ float dot8(const float (&q)[8], const float (&x)[8]) {
    float acc = q[0] * x[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        acc = fmaf(q[i], x[i], acc);
    }
    return acc;
}

// Scales for which 2^(sc - 127) and all weights of the block are normal floats.
__device__ __forceinline__ bool is_plain_scale(int sc) {
    return sc >= 2 && sc <= 252;
}

// One block against 32 activations for the other scales: every weight is rounded to T first, as the
// dequantized reference does.
template <typename T>
__device__ __forceinline__ float dot32_exact(const uint8_t* block, int sc, const T* x) {
    float acc = 0.0f;
#pragma unroll 1
    for (int i = 0; i < 16; ++i) {
        const uint8_t byte_val = block[i];
        const float2 w = unpack_two_half<T>(
            pack_two_half<T>(expand_exact(byte_val & 15, sc), expand_exact(byte_val >> 4, sc))
        );
        acc = fmaf(w.x, ayaka::to_float(x[2 * i]), acc);
        acc = fmaf(w.y, ayaka::to_float(x[2 * i + 1]), acc);
    }
    return acc;
}

constexpr int kGemvWarps = 4;
constexpr int kGemvRows = 4;  // rows of a warp

struct BlockRow {
    const uint8_t* blocks;
    const uint8_t* scales;
};

// acc[r][m] = row r times vector m, summed over the warp. A lane takes one block of every row per step, so the
// rows share one read of x and the vectors one decode of the weights. x must be aligned to 16 bytes.
template <typename T, int ROWS, int M>
__device__ __forceinline__ void block_rows_dot(
    const BlockRow (&rows)[ROWS],
    const T* x,
    int64_t x_stride,
    int k_blks,
    int lane,
    float (&acc)[ROWS][M]
) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[r][m] = 0.0f;
        }
    }
    for (int blk = lane; blk < k_blks; blk += 32) {
        const T* x_blk = x + (static_cast<int64_t>(blk) << 5);
        uint4 raw[ROWS];
        int sc[ROWS];
        float dot[ROWS][M];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            raw[r] = load_block16(rows[r].blocks + (static_cast<int64_t>(blk) << 4));
            sc[r] = rows[r].scales[blk];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float q[ROWS][8];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                unpack8(j == 0 ? raw[r].x : j == 1 ? raw[r].y : j == 2 ? raw[r].z : raw[r].w, q[r]);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float x8[8];
                load_x8<T>(x_blk + m * x_stride + 8 * j, x8);
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    dot[r][m] = j == 0 ? dot8(q[r], x8) : dot[r][m] + dot8(q[r], x8);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const bool plain = is_plain_scale(sc[r]);
            const float scale = __uint_as_float(static_cast<uint32_t>(sc[r]) << 23);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                if (plain) {
                    acc[r][m] = fmaf(dot[r][m] * 16384.0f, scale, acc[r][m]);
                } else {
                    acc[r][m] += dot32_exact<T>(
                        rows[r].blocks + (static_cast<int64_t>(blk) << 4), sc[r], x_blk + m * x_stride
                    );
                }
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[r][m] += __shfl_down_sync(0xffffffffu, acc[r][m], off);
            }
        }
    }
}

// Decode GEMV for M = 1..4 rows of x.
template <typename T, int M>
__global__ void mxfp4_gemv_mrow_kernel(
    const T* __restrict__ x,
    const uint8_t* __restrict__ blocks,
    const uint8_t* __restrict__ scales,
    T* __restrict__ y,
    int n,
    int k
) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kGemvWarps + (threadIdx.x >> 5)) * kGemvRows;
    if (row0 >= n) {
        return;
    }
    BlockRow rows[kGemvRows];
#pragma unroll
    for (int r = 0; r < kGemvRows; ++r) {
        const int64_t row = min(row0 + r, n - 1);  // past the end: the last row again, not written
        rows[r] = {blocks + row * (k >> 1), scales + row * (k >> 5)};
    }
    float acc[kGemvRows][M];
    block_rows_dot(rows, x, k, k >> 5, lane, acc);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < kGemvRows; ++r) {
            if (row0 + r < n) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    y[static_cast<int64_t>(m) * n + row0 + r] = ayaka::from_float<T>(acc[r][m]);
                }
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
    const int64_t route = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kGemvWarps + (threadIdx.x >> 5)) * kGemvRows;
    if (row0 >= n) {
        return;
    }
    BlockRow rows[kGemvRows];
#pragma unroll
    for (int r = 0; r < kGemvRows; ++r) {
        const int64_t row = route * n + min(row0 + r, n - 1);
        rows[r] = {blocks + row * (k >> 1), scales + row * (k >> 5)};
    }
    float acc[kGemvRows][1];
    block_rows_dot(rows, x + route * k, 0, k >> 5, lane, acc);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < kGemvRows; ++r) {
            if (row0 + r < n) {
                y[route * n + row0 + r] = ayaka::from_float<T>(acc[r][0]);
            }
        }
    }
}

// Indexed paged MXFP4 MoE, gate and up rows of two inner features per warp, then SiLU(gate) * up. Slot 0 is the
// empty expert: zeros, and no weight is read.
template <typename T>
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
    constexpr int kFeatures = kGemvRows / 2;
    const int32_t route = blockIdx.y;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row0 = (blockIdx.x * kGemvWarps + (threadIdx.x >> 5)) * kFeatures;
    if (row0 >= inner) {
        return;
    }
    const int64_t slot = slot_ids[route];
    float acc[kGemvRows][1] = {};
    if (slot != 0) {
        BlockRow rows[kGemvRows];
#pragma unroll
        for (int r = 0; r < kGemvRows; ++r) {
            const int64_t gate = min(row0 + r / 2, inner - 1);
            const int64_t row = (r & 1) ? gate + inner : gate;
            rows[r] = {blocks + slot * ws0 + row * (hidden >> 1), scales + slot * ss0 + row * (hidden >> 5)};
        }
        block_rows_dot(rows, x + tok_ids[route] * xs0, 0, hidden >> 5, lane, acc);
    }
    if (lane == 0) {
#pragma unroll
        for (int f = 0; f < kFeatures; ++f) {
            if (row0 + f < inner) {
                const float gate = acc[2 * f][0];
                const float y = (gate / (1.0f + expf(-gate))) * acc[2 * f + 1][0];
                act[static_cast<int64_t>(route) * inner + row0 + f] = ayaka::from_float<T>(y);
            }
        }
    }
}

template <typename T>
__global__ void mxfp4_indexed_moe_down_kernel(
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
    const int32_t lane = threadIdx.x & 31;
    const int32_t row0 = (blockIdx.x * kGemvWarps + (threadIdx.x >> 5)) * kGemvRows;
    if (row0 >= hidden) {
        return;
    }
    const int64_t slot = slot_ids[route];
    float acc[kGemvRows][1] = {};
    if (slot != 0) {
        BlockRow rows[kGemvRows];
#pragma unroll
        for (int r = 0; r < kGemvRows; ++r) {
            const int64_t row = min(row0 + r, hidden - 1);
            rows[r] = {blocks + slot * ws0 + row * (inner >> 1), scales + slot * ss0 + row * (inner >> 5)};
        }
        block_rows_dot(rows, act + static_cast<int64_t>(route) * inner, 0, inner >> 5, lane, acc);
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < kGemvRows; ++r) {
            if (row0 + r < hidden) {
                out[static_cast<int64_t>(route) * hidden + row0 + r] = ayaka::from_float<T>(acc[r][0]);
            }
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
    constexpr int kBlockRows = kGemvWarps * kGemvRows;
    const int32_t gemv_blocks = (n + kBlockRows - 1) / kBlockRows;
    if (m == 1) {
        mxfp4_gemv_mrow_kernel<T, 1><<<gemv_blocks, kGemvWarps * 32, 0, s>>>(xp, blocks, scales, yp, n, k);
    } else if (m == 2) {
        mxfp4_gemv_mrow_kernel<T, 2><<<gemv_blocks, kGemvWarps * 32, 0, s>>>(xp, blocks, scales, yp, n, k);
    } else if (m == 3) {
        mxfp4_gemv_mrow_kernel<T, 3><<<gemv_blocks, kGemvWarps * 32, 0, s>>>(xp, blocks, scales, yp, n, k);
    } else if (m == 4) {
        mxfp4_gemv_mrow_kernel<T, 4><<<gemv_blocks, kGemvWarps * 32, 0, s>>>(xp, blocks, scales, yp, n, k);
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
    constexpr int kInnerPerBlock = kGemvWarps * kGemvRows / 2;
    constexpr int kHiddenPerBlock = kGemvWarps * kGemvRows;
    const dim3 gu_grid((inner + kInnerPerBlock - 1) / kInnerPerBlock, num_routes);
    const dim3 dn_grid((hidden + kHiddenPerBlock - 1) / kHiddenPerBlock, num_routes);
    mxfp4_indexed_moe_gu_silu_kernel<T><<<gu_grid, kGemvWarps * 32, 0, st>>>(
        reinterpret_cast<const T*>(x), gate_up_blocks, gate_up_scales,
        token_ids, slot_ids, reinterpret_cast<T*>(act_buf),
        xs0, gu_ws0, gu_ss0, hidden, inner
    );
    mxfp4_indexed_moe_down_kernel<T><<<dn_grid, kGemvWarps * 32, 0, st>>>(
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
    if (!x || !blocks || !scales || !y || num_routes < 0 || n <= 0 || k <= 0 || (k % 32) != 0 ||
        (reinterpret_cast<uintptr_t>(x) & 15)) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);
    constexpr int kBlockRows = kGemvWarps * kGemvRows;
    const dim3 grid((n + kBlockRows - 1) / kBlockRows, num_routes);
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
        hidden <= 0 || inner <= 0 || (hidden % 32) != 0 || (inner % 32) != 0 || (xs0 % 8) != 0 ||
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(act_buf)) & 15)) {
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
