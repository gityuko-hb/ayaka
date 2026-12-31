/*
 * High-Throughput Universal-SM 3-bit LUT-3 (W3A16) Weight-Only GEMM/GEMV Kernel for Ayaka.
 *
 * Packing layout (exact 3.00 bits/weight):
 *   For every 32 consecutive input weights along K (K % 32 == 0, group_size % 32 == 0):
 *     32 unsigned 3-bit indices q[0..31] in [0..7] occupy 96 bits = 3 uint32 words.
 *     Element i in [0..31] sits at bit offset b = 3 * i across (w0, w1, w2).
 *
 * Dual-path dispatch (both 100% CUDA Graph capture/replay safe, SM 80/86/89/90):
 *   1. Low-batch GEMV path (M <= 4, or FP32): four rows of the weight per warp share one read of the
 *      activations; weights are looked up two at a time in a 512-byte table in shared memory.
 *   2. Tensor Core path (M > 4, BF16 / FP16): the shared tile loop of tile_gemm.cuh.
 */

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"
#include "packed_gemm.cuh"
#include "tile_gemm.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

using namespace ayaka::packed;

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// LUT-3 for tile_gemm: three words name 32 weights of the codebook, a group of weights has one scale.
template <typename ScaleT, bool ALIGNED>
struct Lut3Weights {
    using Scales = typename GroupScales<ScaleT>::Stage;
    static constexpr int kTableWords = 0;
    static constexpr WeightLayout kLayout = kRows;
    static constexpr bool kSlowDecode = false;
    static constexpr bool kStageScale = false;
    static constexpr bool kAligned = ALIGNED;

    const uint32_t* words;
    const float* lut;
    GroupScales<ScaleT> groups;
    int k;

    // Every lane keeps one weight of the codebook: a shuffle reads it without a trip to memory.
    template <typename T>
    __device__ __forceinline__ float lookup(uint32_t*, int tid, int) const {
        return lut[tid & 7];
    }
    __device__ __forceinline__ const uint8_t* row(int64_t n, int k0) const {
        return reinterpret_cast<const uint8_t*>(words + n * (k >> 5) * 3 + (k0 >> 5) * 3);
    }
    static constexpr __host__ __device__ int bytes(int count) { return (count >> 5) * 12; }
    template <int STAGE_K>
    __device__ __forceinline__ int64_t stride() const { return bytes(STAGE_K); }
    template <int STAGE_K>
    __device__ __forceinline__ Scales scales(int64_t n, int k0, int count) const {
        return groups.template stage<STAGE_K>(n, k0, count);
    }

    template <typename T, int>
    __device__ __forceinline__ void decode(
        const uint8_t* raw, float own, const Scales& s, int step, int c, uint32_t& b0, uint32_t& b1
    ) const {
        // Both pairs lie in 30 bits: weights 2c and 2c + 1, and 24 bits further 2c + 8 and 2c + 9.
        const uint32_t* w = reinterpret_cast<const uint32_t*>(raw);
        const int bit = 48 * step + 6 * c;
        const int word = bit >> 5;
        const uint32_t window = __funnelshift_r(w[word], w[min(word + 1, 11)], bit & 31);
        const float scale = ayaka::to_float<T>(s.of[step >> 1]);
        const auto weight = [&](int shift) {
            return __shfl_sync(0xffffffffu, own, (window >> shift) & 7u) * scale;
        };
        b0 = pack_two_half<T>(weight(0), weight(3));
        b1 = pack_two_half<T>(weight(24), weight(27));
    }
};

constexpr int kGemvRows = 4;  // rows of a warp

// Low-batch kernel for M = 1..4 rows of x. A lane takes 32 weights (three words) of every row per step, so the
// rows share one read of x and the vectors one decode of the weights. A row of 1,024 weights is read as three
// whole cache lines, because the weights may live in host memory. x must be aligned to 16 bytes.
template <typename T, int M>
__global__ void lut3_gemv_kernel(
    const T* __restrict__ x,
    const uint32_t* __restrict__ qweight,
    const T* __restrict__ scales,
    const float* __restrict__ lut,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int32_t N,
    int32_t K,
    int32_t blocks_per_group
) {
    __shared__ float2 s_pairs[64];  // the two weights of every 6-bit code
    __shared__ uint32_t s_words[kWarpsPerBlock][kGemvRows][96];
    if (threadIdx.x < 64) {
        s_pairs[threadIdx.x] = make_float2(lut[threadIdx.x & 7], lut[threadIdx.x >> 3]);
    }
    __syncthreads();

    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp) * kGemvRows;
    if (row0 >= N) {
        return;
    }
    const int blocks = K >> 5;
    const uint32_t* row_words[kGemvRows];
    const T* row_scales[kGemvRows];
    float acc[kGemvRows][M];
    #pragma unroll
    for (int r = 0; r < kGemvRows; ++r) {
        const int64_t row = min(row0 + r, N - 1);  // past the end: the last row again, not written
        row_words[r] = qweight + row * (blocks * 3);
        row_scales[r] = scales + row * (blocks / blocks_per_group);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[r][m] = 0.0f;
        }
    }

    for (int base = 0; base < blocks; base += kWarpSize) {
        const int words_here = min(kWarpSize, blocks - base) * 3;
        #pragma unroll
        for (int i = lane; i < 96; i += kWarpSize) {
            if (i < words_here) {
                #pragma unroll
                for (int r = 0; r < kGemvRows; ++r) {
                    s_words[warp][r][i] = row_words[r][base * 3 + i];
                }
            }
        }
        __syncwarp();
        const int block = base + lane;
        if (block < blocks) {
            uint32_t w[kGemvRows][3];
            float dot[kGemvRows][M];
            #pragma unroll
            for (int r = 0; r < kGemvRows; ++r) {
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    w[r][i] = s_words[warp][r][lane * 3 + i];
                }
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    dot[r][m] = 0.0f;
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float x8[M][8];
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    load_x8<T>(x + static_cast<int64_t>(m) * K + block * 32 + 8 * j, x8[m]);
                }
                #pragma unroll
                for (int r = 0; r < kGemvRows; ++r) {
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int bit = (4 * j + p) * 6;
                        const int word = bit >> 5;
                        const int shift = bit & 31;
                        const uint32_t code = shift <= 26
                            ? w[r][word] >> shift
                            : __funnelshift_r(w[r][word], w[r][min(word + 1, 2)], shift);
                        const float2 pair = s_pairs[code & 63u];
                        #pragma unroll
                        for (int m = 0; m < M; ++m) {
                            dot[r][m] = fmaf(pair.x, x8[m][2 * p], dot[r][m]);
                            dot[r][m] = fmaf(pair.y, x8[m][2 * p + 1], dot[r][m]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < kGemvRows; ++r) {
                const float scale = ayaka::to_float<T>(row_scales[r][block / blocks_per_group]);
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    acc[r][m] = fmaf(dot[r][m], scale, acc[r][m]);
                }
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int r = 0; r < kGemvRows; ++r) {
        const int row = row0 + r;
        const float b = (bias != nullptr && row < N) ? ayaka::to_float<T>(bias[row]) : 0.0f;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float sum = warp_reduce_sum(acc[r][m]);
            if (lane == 0 && row < N) {
                out[static_cast<int64_t>(m) * N + row] = ayaka::from_float<T>(sum + b);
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
    if ((reinterpret_cast<uintptr_t>(x) & 15) != 0) {
        return -2;
    }
    constexpr int kBlockRows = kWarpsPerBlock * kGemvRows;
    const int32_t grid = (N + kBlockRows - 1) / kBlockRows;
    const auto* qw = reinterpret_cast<const uint32_t*>(qweight);
    const auto* sc = reinterpret_cast<const T*>(scales);
    const auto* b = reinterpret_cast<const T*>(bias);
    // Only FP32 activations, which have no Tensor Core kernel, need more than one launch.
    for (int32_t m = 0; m < M; m += 4) {
        const T* xm = reinterpret_cast<const T*>(x) + static_cast<int64_t>(m) * K;
        T* om = reinterpret_cast<T*>(out) + static_cast<int64_t>(m) * N;
        constexpr int kThreads = kWarpSize * kWarpsPerBlock;
        switch (min(M - m, 4)) {
            case 1:
                lut3_gemv_kernel<T, 1><<<grid, kThreads, 0, stream>>>(xm, qw, sc, lut, b, om, N, K, blocks_per_group);
                break;
            case 2:
                lut3_gemv_kernel<T, 2><<<grid, kThreads, 0, stream>>>(xm, qw, sc, lut, b, om, N, K, blocks_per_group);
                break;
            case 3:
                lut3_gemv_kernel<T, 3><<<grid, kThreads, 0, stream>>>(xm, qw, sc, lut, b, om, N, K, blocks_per_group);
                break;
            default:
                lut3_gemv_kernel<T, 4><<<grid, kThreads, 0, stream>>>(xm, qw, sc, lut, b, om, N, K, blocks_per_group);
        }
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
    cudaStream_t stream,
    const SplitWorkspace& workspace
) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return 0;
    }
    if ((K & 31) != 0 || group_size <= 0 || (group_size & 31) != 0 || (K % group_size) != 0) {
        return -2;
    }
    const int32_t blocks_per_group = group_size >> 5;
    if (M > 4) {
        if ((reinterpret_cast<uintptr_t>(x) & 15) != 0) {
            return -2;
        }
        const auto* xp = reinterpret_cast<const T*>(x);
        const auto* bp = reinterpret_cast<const T*>(bias);
        auto* op = reinterpret_cast<T*>(out);
        const auto* words = reinterpret_cast<const uint32_t*>(qweight);
        const GroupScales<T> groups(reinterpret_cast<const T*>(scales), K, group_size);
        if ((K & 127) == 0 && (reinterpret_cast<uintptr_t>(qweight) & 15) == 0) {
            launch_tiles(xp, Lut3Weights<T, true>{words, lut, groups, K}, bp, op, M, N, K, stream, workspace);
        } else {
            launch_tiles(xp, Lut3Weights<T, false>{words, lut, groups, K}, bp, op, M, N, K, stream, workspace);
        }
        return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
    }
    return launch_lut3_gemv<T>(x, qweight, scales, lut, bias, out, M, N, K, blocks_per_group, stream);
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_lut3_linear_ex(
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
    void* workspace,
    int64_t workspace_bytes,
    void* stream
) {
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const SplitWorkspace split{workspace, workspace_bytes};
    switch (dtype) {
        case AYAKA_DTYPE_BF16:
            return launch_lut3_half<__nv_bfloat16>(
                x, qweight, scales, lut, bias, out, M, N, K, group_size, cu_stream, split
            );
        case AYAKA_DTYPE_FP16:
            return launch_lut3_half<__half>(
                x, qweight, scales, lut, bias, out, M, N, K, group_size, cu_stream, split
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
    return ayaka_lut3_linear_ex(x, qweight, scales, lut, bias, out, M, N, K, group_size, dtype, nullptr, 0, stream);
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
