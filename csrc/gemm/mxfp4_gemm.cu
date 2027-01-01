/*
 * MXFP4 (E2M1 + UE8M0 block-32) decode GEMV (M=1..4), prefill SM80 TC GEMM, batched routed
 * linear (eliminating Python per-expert loops), and indexed paged MoE (with slot == 0 early exit).
 *
 * E2M1 weights are decoded in registers by moving their bits into an FP16 or BF16 number. Where the UE8M0 scale
 * is extreme, every weight keeps the subnormal or overflow it has as a dequantized number of type T.
 */

#include <math.h>

#include "packed_gemm.cuh"
#include "tile_gemm.cuh"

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

template <typename T>
__device__ __forceinline__ uint32_t expand_byte_pair(uint32_t byte_val, int sc) {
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
        const float2 w = unpack_two_half<T>(expand_byte_pair<T>(byte_val, sc));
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

// Two weights of a byte as a pair of T. With the magnitude bits moved to the exponent of T a weight is 2^-14 (FP16)
// or 2^-126 (BF16) of its value. scale_factor makes up for that and applies the UE8M0 scale; it is zero for the
// scales where T cannot hold the factor, and those take the exact path.
template <typename T>
struct Shifted;
template <>
struct Shifted<__nv_bfloat16> {
    static constexpr int kMantissa = 6;
    static __device__ __forceinline__ __nv_bfloat16 scale_factor(int sc) {
        return __ushort_as_bfloat16(static_cast<uint16_t>(sc < 2 || sc > 128 ? 0 : (sc + 126) << 7));  // 2^(sc - 1)
    }
    static __device__ __forceinline__ bool is_zero(__nv_bfloat16 v) { return __bfloat16_as_ushort(v) == 0; }
};
template <>
struct Shifted<__half> {
    static constexpr int kMantissa = 9;
    static __device__ __forceinline__ __half scale_factor(int sc) {
        return __ushort_as_half(static_cast<uint16_t>(sc < 99 || sc > 128 ? 0 : (sc - 98) << 10));  // 2^(sc - 113)
    }
    static __device__ __forceinline__ bool is_zero(__half v) { return __half_as_ushort(v) == 0; }
};

template <typename T>
__device__ __forceinline__ uint32_t decode_pair(uint32_t byte_val, T factor, int sc) {
    if (Shifted<T>::is_zero(factor)) {
        return expand_byte_pair<T>(byte_val, sc);
    }
    const uint32_t two = byte_val | (byte_val << 12);
    const uint32_t pair = ((two & 0x00070007u) << Shifted<T>::kMantissa) | ((two & 0x00080008u) << 12);
    return scale_pair<T>(pair, factor);
}

// MXFP4 for tile_gemm: 16 bytes and one scale for 32 weights.
template <typename ActT>
struct Mxfp4Weights {
    struct Scales {
        uint32_t exponents;  // four bytes, of 32 weights each
        ActT factor[4];
    };
    static constexpr int kTableWords = 0;
    static constexpr WeightLayout kLayout = kRows;
    static constexpr bool kSlowDecode = true;
    static constexpr bool kStageScale = false;
    static constexpr bool kAligned = true;

    const uint8_t* blocks;
    const uint8_t* exponents;
    int k;

    template <typename T>
    __device__ __forceinline__ int lookup(uint32_t*, int, int) const { return 0; }
    __device__ __forceinline__ const uint8_t* row(int64_t n, int k0) const { return blocks + n * (k >> 1) + (k0 >> 1); }
    static constexpr __host__ __device__ int bytes(int count) { return count >> 1; }

    template <int STAGE_K>
    __device__ __forceinline__ int64_t stride() const { return bytes(STAGE_K); }
    template <int STAGE_K>
    __device__ __forceinline__ Scales scales(int64_t n, int k0, int count) const {
        const uint8_t* src = exponents + n * (k >> 5) + (k0 >> 5);
        Scales s;
        s.exponents = 0;
        #pragma unroll
        for (int i = 0; i < STAGE_K / 32; ++i) {
            const int sc = i * 32 < count ? src[i] : 127;
            s.exponents |= static_cast<uint32_t>(sc) << (8 * i);
            s.factor[i] = Shifted<ActT>::scale_factor(sc);
        }
        return s;
    }

    template <typename T, int>
    __device__ __forceinline__ void decode(
        const uint8_t* raw, int, const Scales& s, int step, int c, uint32_t& b0, uint32_t& b1
    ) const {
        const uint2 bytes8 = reinterpret_cast<const uint2*>(raw)[step];
        const int sc = (s.exponents >> (8 * (step >> 1))) & 0xFFu;
        const ActT factor = s.factor[step >> 1];
        b0 = decode_pair<ActT>((bytes8.x >> (8 * c)) & 0xFFu, factor, sc);
        b1 = decode_pair<ActT>((bytes8.y >> (8 * c)) & 0xFFu, factor, sc);
    }
};

template <typename T>
int32_t launch_mxfp4(
    const void* x,
    const uint8_t* blocks,
    const uint8_t* scales,
    void* y,
    int32_t m,
    int32_t n,
    int32_t k,
    void* stream,
    const SplitWorkspace& workspace
) {
    auto s = reinterpret_cast<cudaStream_t>(stream);
    const auto* xp = static_cast<const T*>(x);
    auto* yp = static_cast<T*>(y);
    if (m > 4 && (reinterpret_cast<uintptr_t>(blocks) & 15) == 0) {
        const Mxfp4Weights<T> weights{blocks, scales, k};
        const T* no_bias = nullptr;
        launch_tiles(xp, weights, no_bias, yp, m, n, k, s, workspace);
        return cudaGetLastError() == cudaSuccess ? 0 : -3;
    }
    // One launch, unless the weights are not aligned for the asynchronous copies.
    constexpr int kBlockRows = kGemvWarps * kGemvRows;
    constexpr int kThreads = kGemvWarps * 32;
    const int32_t grid = (n + kBlockRows - 1) / kBlockRows;
    for (int32_t first = 0; first < m; first += 4) {
        const T* xm = xp + static_cast<int64_t>(first) * k;
        T* ym = yp + static_cast<int64_t>(first) * n;
        switch (min(m - first, 4)) {
            case 1:
                mxfp4_gemv_mrow_kernel<T, 1><<<grid, kThreads, 0, s>>>(xm, blocks, scales, ym, n, k);
                break;
            case 2:
                mxfp4_gemv_mrow_kernel<T, 2><<<grid, kThreads, 0, s>>>(xm, blocks, scales, ym, n, k);
                break;
            case 3:
                mxfp4_gemv_mrow_kernel<T, 3><<<grid, kThreads, 0, s>>>(xm, blocks, scales, ym, n, k);
                break;
            default:
                mxfp4_gemv_mrow_kernel<T, 4><<<grid, kThreads, 0, s>>>(xm, blocks, scales, ym, n, k);
        }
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

AYAKA_API int32_t ayaka_mxfp4_gemm_ex(
    const void* x,
    const uint8_t* blocks,
    const uint8_t* scales,
    void* y,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t dtype,
    void* workspace,
    int64_t workspace_bytes,
    void* stream
) {
    if (!m) return 0;
    if (!x || !blocks || !scales || !y || m < 0 || n <= 0 || k <= 0 || (k % 32) != 0 ||
        (reinterpret_cast<uintptr_t>(x) & 15)) {
        return -1;
    }
    if (dtype == AYAKA_DTYPE_BF16) {
        return launch_mxfp4<__nv_bfloat16>(x, blocks, scales, y, m, n, k, stream, {workspace, workspace_bytes});
    }
    if (dtype == AYAKA_DTYPE_FP16) {
        return launch_mxfp4<__half>(x, blocks, scales, y, m, n, k, stream, {workspace, workspace_bytes});
    }
    return -2;
}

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
    return ayaka_mxfp4_gemm_ex(x, blocks, scales, y, m, n, k, dtype, nullptr, 0, stream);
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
