/*
 * FP8 (E4M3) weights with one FP32 scale for each 128 x 128 block, times BF16 or FP16 activations, on Tensor
 * Cores. The activations keep their 16 bits. Inside a block the product is exact: a weight fits into both types,
 * and the sum over the 128 columns of a block is multiplied by the scale once. The tile loop is tile_gemm.cuh.
 */

#include "ayaka_kernels.h"
#include "packed_gemm.cuh"
#include "tile_gemm.cuh"

#if AYAKA_HAS_SM89
#include <cuda_fp8.h>
#endif

namespace {

using namespace ayaka::packed;

// Two E4M3 numbers, in the low bytes of both halves, as a pair of T. Their bits at the same place of T are the same
// number with another exponent bias, subnormals included; one multiplication corrects it. NaN is not kept.
template <typename T>
__device__ __forceinline__ uint32_t e4m3_pair(uint32_t two);

template <>
__device__ __forceinline__ uint32_t e4m3_pair<__nv_bfloat16>(uint32_t two) {
    const uint32_t pair = ((two & 0x007F007Fu) << 4) | ((two & 0x00800080u) << 8);
    return scale_pair<__nv_bfloat16>(pair, __ushort_as_bfloat16(247u << 7));  // 2^120
}

template <>
__device__ __forceinline__ uint32_t e4m3_pair<__half>(uint32_t two) {
    const uint32_t pair = ((two & 0x007F007Fu) << 7) | ((two & 0x00800080u) << 8);
    return scale_pair<__half>(pair, __ushort_as_half(23u << 10));  // 2^8
}

struct Fp8BlockWeights {
    using Scales = float;
    static constexpr int kTableWords = 0;
    static constexpr WeightLayout kLayout = kRows;
    static constexpr bool kStageScale = true;
    static constexpr bool kAligned = true;

    const uint8_t* weights;
    const float* block_scales;
    int64_t row_stride;     // of block_scales, in elements
    int64_t column_stride;
    int k;

    template <typename T>
    __device__ __forceinline__ int lookup(uint32_t*, int, int) const { return 0; }
    __device__ __forceinline__ const uint8_t* row(int64_t n, int k0) const { return weights + n * k + k0; }
    static constexpr __host__ __device__ int bytes(int count) { return count; }
    template <int STAGE_K>
    __device__ __forceinline__ int64_t stride() const { return STAGE_K; }
    template <int STAGE_K>
    __device__ __forceinline__ Scales scales(int64_t n, int k0, int) const {
        static_assert(STAGE_K <= 128);
        return block_scales[(n >> 7) * row_stride + (k0 >> 7) * column_stride];
    }
    static __device__ __forceinline__ float stage_scale(Scales s) { return s; }

    template <typename T, int>
    __device__ __forceinline__ void decode(
        const uint8_t* raw, int, Scales, int step, int c, uint32_t& b0, uint32_t& b1
    ) const {
        const uint16_t* pairs = reinterpret_cast<const uint16_t*>(raw + 16 * step);
        const uint32_t p0 = pairs[c];
        const uint32_t p1 = pairs[c + 4];
        b0 = e4m3_pair<T>((p0 & 0xFFu) | (p0 << 8));
        b1 = e4m3_pair<T>((p1 & 0xFFu) | (p1 << 8));
    }
};

template <typename T>
int32_t launch(
    const void* x,
    const Fp8BlockWeights& weights,
    const void* bias,
    void* out,
    int32_t m,
    int32_t n,
    int32_t k,
    cudaStream_t stream
) {
    const auto* xp = static_cast<const T*>(x);
    const auto* bp = static_cast<const T*>(bias);
    auto* op = static_cast<T*>(out);
    if (m <= 16) {
        launch_tile_gemm<TileShape<16, 1, 4, 1, 128, 2>>(xp, weights, bp, op, m, n, k, stream);
    } else if (m <= 32) {
        // Blocks run in rounds of as many as fit into shared memory, so a tile twice as wide can save a round.
        const GpuShape gpu = gpu_shape();
        const auto cost = [&](int columns, int block_bytes) {
            const int64_t fit = static_cast<int64_t>(gpu.sms) * max(gpu.shared_bytes / block_bytes, 1);
            const int64_t tiles = (n + columns - 1) / columns;
            return (tiles + fit - 1) / fit * fit * columns;
        };
        if (cost(64, 2 * (32 * 272 + 64 * 144)) < cost(32, 2 * (32 * 272 + 32 * 144))) {
            launch_tile_gemm<TileShape<32, 1, 4, 2, 128, 2>>(xp, weights, bp, op, m, n, k, stream);
        } else {
            launch_tile_gemm<TileShape<32, 1, 4, 1, 128, 2>>(xp, weights, bp, op, m, n, k, stream);
        }
    } else if (m > 64 && 2 * ((m + 63) / 64) * ((n + 127) / 128) >= 3 * gpu_shape().sms) {
        // As in launch_tiles, with one stage less: the weights take twice the shared memory of INT4.
        launch_tile_gemm<TileShape<64, 1, 8, 2, 64, 2>>(xp, weights, bp, op, m, n, k, stream);
    } else {
        launch_tile_gemm<TileShape<64, 1, 8, 1, 64, 3>>(xp, weights, bp, op, m, n, k, stream);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

// ---------------------------------------------------------------------------------------------------------------
// FP8 activations, for SM 8.9 and newer: twice the products per cycle, for activations rounded to E4M3.
// ---------------------------------------------------------------------------------------------------------------

constexpr int kBlockK = 128;
[[maybe_unused]] constexpr float kE4m3Max = 448.0f;
[[maybe_unused]] constexpr float kMinScale = 1.0e-12f;

// Rounds every 128 activations of a row to E4M3 with a scale of their own, so that the largest becomes 448.
// One warp per block.
template <typename T>
__global__ void quantize_activations_kernel(
    const T* __restrict__ x, uint8_t* __restrict__ out, float* __restrict__ scales, int m, int k
) {
#if AYAKA_HAS_SM89
    const int blocks = k / kBlockK;
    const int64_t index = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (index >= static_cast<int64_t>(m) * blocks) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const int64_t row = index / blocks;
    const int block = index % blocks;
    const uint2 raw = reinterpret_cast<const uint2*>(x + row * k + block * kBlockK)[lane];
    const float2 v01 = unpack_two_half<T>(raw.x);
    const float2 v23 = unpack_two_half<T>(raw.y);
    float peak = fmaxf(fmaxf(fabsf(v01.x), fabsf(v01.y)), fmaxf(fabsf(v23.x), fabsf(v23.y)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, off));
    }
    const float scale = fmaxf(peak / kE4m3Max, kMinScale);
    const auto e4m3 = [&](float2 v) {
        const float2 q = make_float2(
            fminf(fmaxf(v.x / scale, -kE4m3Max), kE4m3Max), fminf(fmaxf(v.y / scale, -kE4m3Max), kE4m3Max)
        );
        return static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(q, __NV_SATFINITE, __NV_E4M3));
    };
    reinterpret_cast<uint32_t*>(out + index * kBlockK)[lane] = e4m3(v01) | (e4m3(v23) << 16);
    if (lane == 0) {
        scales[index] = scale;
    }
#endif
}

#if AYAKA_HAS_SM89
// Where 16 bytes of a 128-byte row are in shared memory. The lanes of a warp read 8 rows at the same place, which is
// one bank for all of them if the rows lie straight below each other.
__device__ __forceinline__ int swizzled(int row, int byte) {
    return row * kBlockK + (byte ^ ((row & 7) << 4));
}
#endif

__host__ __device__ constexpr int fp8_stage_bytes(int rows, int columns) {
    return (rows + columns) * kBlockK + rows * static_cast<int>(sizeof(float));
}

// One BM x BN tile, one block of 128 columns per stage. The stage's sum is scaled by both scales of the block.
template <typename T, int BM, int M_WARPS, int N_WARPS, int N_SUB, int STAGES>
__global__ void fp8_tile_kernel(
    const uint8_t* __restrict__ a,
    const float* __restrict__ a_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ block_scales,
    int64_t row_stride,
    int64_t column_stride,
    const T* __restrict__ bias,
    T* __restrict__ y,
    int m,
    int n,
    int k
) {
#if AYAKA_HAS_SM89
    constexpr int kThreads = M_WARPS * N_WARPS * 32;
    constexpr int M_SUB = BM / M_WARPS / 16;
    constexpr int BN = N_WARPS * 8 * N_SUB;
    constexpr int kVecs = kBlockK / 16;
    constexpr int kACopies = (BM * kVecs + kThreads - 1) / kThreads;
    constexpr int kBCopies = (BN * kVecs + kThreads - 1) / kThreads;
    static_assert(BN <= kBlockK && BM <= kThreads);
    // STAGES buffers of BM activation rows, BN weight rows and BM activation scales.
    extern __shared__ __align__(16) uint8_t s_data[];
    constexpr int kStageBytes = fp8_stage_bytes(BM, BN);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    // Blocks start in the order of x. All rows of y come first, while their weights are still in L2.
    const int row_base = blockIdx.x * BM;
    const int col_base = blockIdx.y * BN;
    const int warp_col = (tid >> 5) % N_WARPS * 8 * N_SUB;
    const int warp_row = (tid >> 5) / N_WARPS * 16 * M_SUB;
    const int stages = k / kBlockK;

    // A thread copies the same 16 bytes of every kRowStep-th row; one source each for all of them, which moves on by
    // a block per stage.
    static_assert(kThreads % kVecs == 0);
    constexpr int kRowStep = kThreads / kVecs;
    const int first_row = tid / kVecs;
    const int vec_byte = tid % kVecs * 16;
    const uint8_t* a_src = a + static_cast<int64_t>(row_base + first_row) * k + vec_byte;
    const uint8_t* b_src = w + static_cast<int64_t>(col_base + first_row) * k + vec_byte;
    const bool scale_valid = tid < BM && row_base + tid < m;
    const float* scale_src = a_scales + static_cast<int64_t>(scale_valid ? row_base + tid : 0) * stages;
    // Rows past the end keep what is in shared memory. Their results are not written.
    auto copy_stage = [&](int buf) {
        uint8_t* s_a = s_data + buf * kStageBytes;
        uint8_t* s_b = s_a + BM * kBlockK;
        #pragma unroll
        for (int i = 0; i < kACopies; ++i) {
            const int row = first_row + i * kRowStep;
            if (row < BM && row_base + row < m) {
                cp_async_cg_16(s_a + swizzled(row, vec_byte), a_src + static_cast<int64_t>(i * kRowStep) * k, true);
            }
        }
        #pragma unroll
        for (int i = 0; i < kBCopies; ++i) {
            const int row = first_row + i * kRowStep;
            if (row < BN && col_base + row < n) {
                cp_async_cg_16(s_b + swizzled(row, vec_byte), b_src + static_cast<int64_t>(i * kRowStep) * k, true);
            }
        }
        a_src += kBlockK;
        b_src += kBlockK;
        if (scale_valid) {
            cp_async_ca_4(s_b + BN * kBlockK + tid * 4, scale_src, true);
        }
        ++scale_src;
        cp_async_commit();
    };

    float d[M_SUB][N_SUB][4];
    #pragma unroll
    for (int i = 0; i < M_SUB * N_SUB * 4; ++i) {
        d[i / (N_SUB * 4)][i / 4 % N_SUB][i % 4] = 0.0f;
    }
    const float* w_scale = block_scales + (col_base >> 7) * row_stride;
    float next_scale = *w_scale;
    #pragma unroll
    for (int stage = 0; stage < STAGES - 1; ++stage) {
        if (stage < stages) {
            copy_stage(stage);
        } else {
            cp_async_commit();
        }
    }
    int buf = 0;
    int next_buf = STAGES - 1;
    for (int stage = 0; stage < stages; ++stage) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (stage + STAGES - 1 < stages) {
            copy_stage(next_buf);
        } else {
            cp_async_commit();
        }
        const float scale = next_scale;
        w_scale += column_stride;
        if (stage + 1 < stages) {
            next_scale = *w_scale;
        }
        const uint8_t* s_a = s_data + buf * kStageBytes;
        const uint8_t* s_b = s_a + BM * kBlockK;
        const float* s_scale = reinterpret_cast<const float*>(s_b + BN * kBlockK) + warp_row + g;
        float sum[M_SUB][N_SUB][4];
        #pragma unroll
        for (int i = 0; i < M_SUB * N_SUB * 4; ++i) {
            sum[i / (N_SUB * 4)][i / 4 % N_SUB][i % 4] = 0.0f;
        }
        #pragma unroll
        for (int step = 0; step < kBlockK / 32; ++step) {
            uint32_t b[N_SUB][2];
            #pragma unroll
            for (int ns = 0; ns < N_SUB; ++ns) {
                const int row = warp_col + ns * 8 + g;
                b[ns][0] = *reinterpret_cast<const uint32_t*>(s_b + swizzled(row, step * 32) + 4 * c);
                b[ns][1] = *reinterpret_cast<const uint32_t*>(s_b + swizzled(row, step * 32 + 16) + 4 * c);
            }
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                uint32_t frag[4];
                const int row = warp_row + ms * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldmatrix_x4(frag, s_a + swizzled(row, step * 32 + (lane >> 4) * 16));
                #pragma unroll
                for (int ns = 0; ns < N_SUB; ++ns) {
                    mma_m16n8k32_e4m3(sum[ms][ns], frag, b[ns][0], b[ns][1]);
                }
            }
        }
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) {
            const float upper = scale * s_scale[ms * 16];
            const float lower = scale * s_scale[ms * 16 + 8];
            #pragma unroll
            for (int ns = 0; ns < N_SUB; ++ns) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    d[ms][ns][i] = fmaf(sum[ms][ns][i], i < 2 ? upper : lower, d[ms][ns][i]);
                }
            }
        }
        next_buf = buf;
        buf = buf + 1 == STAGES ? 0 : buf + 1;
    }

    #pragma unroll
    for (int ns = 0; ns < N_SUB; ++ns) {
        const int col = col_base + warp_col + ns * 8 + c * 2;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (col + i < n) {
                const float offset = bias != nullptr ? ayaka::to_float(bias[col + i]) : 0.0f;
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int row = row_base + warp_row + ms * 16 + g;
                    if (row < m) {
                        y[static_cast<int64_t>(row) * n + col + i] = ayaka::from_float<T>(d[ms][ns][i] + offset);
                    }
                    if (row + 8 < m) {
                        y[static_cast<int64_t>(row + 8) * n + col + i] =
                            ayaka::from_float<T>(d[ms][ns][2 + i] + offset);
                    }
                }
            }
        }
    }
#endif
}

template <typename T, int BM, int M_WARPS, int N_WARPS, int N_SUB, int STAGES>
cudaError_t launch_fp8_tiles(
    const uint8_t* a,
    const float* a_scales,
    const Fp8BlockWeights& w,
    const T* bias,
    T* y,
    int m,
    int n,
    cudaStream_t stream
) {
    constexpr int BN = N_WARPS * 8 * N_SUB;
    constexpr int kShared = STAGES * fp8_stage_bytes(BM, BN);
    const auto kernel = &fp8_tile_kernel<T, BM, M_WARPS, N_WARPS, N_SUB, STAGES>;
    if (kShared > 48 * 1024) {  // more than a block gets without asking
        const cudaError_t allowed =
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared);
        if (allowed != cudaSuccess) {
            return allowed;
        }
    }
    const dim3 grid((m + BM - 1) / BM, (n + BN - 1) / BN);
    kernel<<<grid, M_WARPS * N_WARPS * 32, kShared, stream>>>(
        a, a_scales, w.weights, w.block_scales, w.row_stride, w.column_stride, bias, y, m, n, w.k
    );
    return cudaGetLastError();
}

template <typename T>
int32_t launch_fp8(
    const void* x,
    const Fp8BlockWeights& weights,
    const void* bias,
    void* out,
    void* scratch,
    int32_t m,
    int32_t n,
    cudaStream_t stream
) {
    constexpr int kWarps = 8;
    const int64_t blocks = static_cast<int64_t>(m) * (weights.k / kBlockK);
    auto* a = static_cast<uint8_t*>(scratch);
    auto* a_scales = reinterpret_cast<float*>(a + blocks * kBlockK);
    quantize_activations_kernel<T><<<static_cast<int>((blocks + kWarps - 1) / kWarps), kWarps * 32, 0, stream>>>(
        static_cast<const T*>(x), a, a_scales, m, weights.k
    );
    const auto* b = static_cast<const T*>(bias);
    auto* y = static_cast<T*>(out);
    // Blocks run in rounds of as many as fit on the GPU. The wide tile reads the activations half as often, and is
    // worth it unless its rounds stay half empty. The weight of 1.2 was measured on an L4, where two blocks of both
    // tiles fit on an SM.
    const GpuShape gpu = gpu_shape();
    const auto cost = [&](int columns) {
        const int64_t tiles = static_cast<int64_t>((m + 63) / 64) * ((n + columns - 1) / columns);
        const int64_t fit = 2 * static_cast<int64_t>(gpu.sms);
        return (tiles + fit - 1) / fit * columns;
    };
    const cudaError_t error = 5 * cost(128) <= 6 * cost(64)
        ? launch_fp8_tiles<T, 64, 1, 8, 2, 2>(a, a_scales, weights, b, y, m, n, stream)
        : launch_fp8_tiles<T, 64, 1, 8, 1, 2>(a, a_scales, weights, b, y, m, n, stream);
    return error == cudaSuccess && cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // namespace

extern "C" AYAKA_API int32_t ayaka_fp8_block128_gemm(
    const void* x,
    const void* w,
    const float* scale,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int64_t stride_sn,
    int64_t stride_sk,
    int32_t dtype_code,
    void* stream
) {
    if (!x || !w || !scale || !out || m_dim <= 0 || n_dim <= 0 || k_dim <= 0 || (k_dim & 15) != 0 ||
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15) != 0) {
        return -1;
    }
    const Fp8BlockWeights weights{static_cast<const uint8_t*>(w), scale, stride_sn, stride_sk, k_dim};
    auto st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == AYAKA_DTYPE_BF16) {
        return launch<__nv_bfloat16>(x, weights, bias, out, m_dim, n_dim, k_dim, st);
    }
    if (dtype_code == AYAKA_DTYPE_FP16) {
        return launch<__half>(x, weights, bias, out, m_dim, n_dim, k_dim, st);
    }
    return -2;
}

extern "C" AYAKA_API int64_t ayaka_fp8_block128_scratch_bytes(int32_t m_dim, int32_t k_dim) {
    return static_cast<int64_t>(m_dim) * ((k_dim + kBlockK - 1) / kBlockK) * (kBlockK + sizeof(float));
}

extern "C" AYAKA_API int32_t ayaka_fp8_block128_gemm_fp8(
    const void* x,
    const void* w,
    const float* scale,
    const void* bias,
    void* out,
    void* scratch,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int64_t stride_sn,
    int64_t stride_sk,
    int32_t dtype_code,
    void* stream
) {
    if (!x || !w || !scale || !out || !scratch || m_dim <= 0 || n_dim <= 0 || k_dim <= 0 ||
        (k_dim % kBlockK) != 0 ||
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(scratch)) &
         15) != 0) {
        return -1;
    }
    const Fp8BlockWeights weights{static_cast<const uint8_t*>(w), scale, stride_sn, stride_sk, k_dim};
    auto st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == AYAKA_DTYPE_BF16) {
        return launch_fp8<__nv_bfloat16>(x, weights, bias, out, scratch, m_dim, n_dim, st);
    }
    if (dtype_code == AYAKA_DTYPE_FP16) {
        return launch_fp8<__half>(x, weights, bias, out, scratch, m_dim, n_dim, st);
    }
    return -2;
}
