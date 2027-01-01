#include "packed_gemm.cuh"
#include "tile_gemm.cuh"

namespace {

using namespace ayaka::packed;

template <typename T>
__device__ __forceinline__ void load_book_pairs(
    const __nv_bfloat16* __restrict__ book,
    uint32_t* s_book_pairs,
    int tid,
    int threads
) {
    // 256 4D entries x 4 BF16 = 512 packed T2 pairs (2 KiB SMEM).
    for (int i = tid; i < 256; i += threads) {
        float v0 = ayaka::to_float(book[4 * i + 0]);
        float v1 = ayaka::to_float(book[4 * i + 1]);
        float v2 = ayaka::to_float(book[4 * i + 2]);
        float v3 = ayaka::to_float(book[4 * i + 3]);
        s_book_pairs[2 * i + 0] = pack_two_half<T>(v0, v1);
        s_book_pairs[2 * i + 1] = pack_two_half<T>(v2, v3);
    }
}

constexpr int kGemvWarps = 4;

// M = 1..4 rows of x. A lane takes 32 weights (8 codes) of ROWS output rows per step, so the codes are read once
// for all rows of x, and x once for the output rows of a warp. `codes` must be aligned to 8 bytes.
template <typename T, int M, int ROWS>
__global__ void lut2_4d_gemv_kernel(
    const T* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const T* __restrict__ scales,
    const __nv_bfloat16* __restrict__ book,
    T* __restrict__ y,
    int n,
    int k,
    int group
) {
    __shared__ __align__(16) uint32_t s_book_pairs[512];
    load_book_pairs<T>(book, s_book_pairs, threadIdx.x, kGemvWarps * 32);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kGemvWarps + (threadIdx.x >> 5)) * ROWS;
    if (row0 >= n) {
        return;
    }
    const uint2* entries = reinterpret_cast<const uint2*>(s_book_pairs);
    const uint8_t* row_codes[ROWS];
    const T* row_scales[ROWS];
    float acc[ROWS][M];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int64_t row = min(row0 + r, n - 1);  // past the end: the last row again, not written
        row_codes[r] = codes + row * (k >> 2);
        row_scales[r] = scales + row * (k / group);
        #pragma unroll
        for (int i = 0; i < M; ++i) {
            acc[r][i] = 0.0f;
        }
    }

    for (int j = lane * 32; j < k; j += 1024) {
        uint2 word[ROWS];
        float dot[ROWS][M];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            word[r] = *reinterpret_cast<const uint2*>(row_codes[r] + (j >> 2));
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                dot[r][i] = 0.0f;
            }
        }
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            float xv[M][8];
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                load_x8<T>(x + static_cast<int64_t>(i) * k + j + 8 * v, xv[i]);
            }
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint32_t two = (v < 2 ? word[r].x : word[r].y) >> (16 * (v & 1));
                const uint2 e0 = entries[two & 0xFFu];
                const uint2 e1 = entries[(two >> 8) & 0xFFu];
                const float2 w[4] = {
                    unpack_two_half<T>(e0.x), unpack_two_half<T>(e0.y),
                    unpack_two_half<T>(e1.x), unpack_two_half<T>(e1.y)
                };
                #pragma unroll
                for (int i = 0; i < M; ++i) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        dot[r][i] = fmaf(w[q].x, xv[i][2 * q], dot[r][i]);
                        dot[r][i] = fmaf(w[q].y, xv[i][2 * q + 1], dot[r][i]);
                    }
                }
            }
        }
        // A group holds a multiple of 32 weights, so one scale covers the step of a lane.
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float scale = ayaka::to_float(row_scales[r][j / group]);
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                acc[r][i] = fmaf(dot[r][i], scale, acc[r][i]);
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                acc[r][i] += __shfl_down_sync(0xffffffffu, acc[r][i], off);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (row0 + r < n) {
                #pragma unroll
                for (int i = 0; i < M; ++i) {
                    y[static_cast<int64_t>(i) * n + row0 + r] = ayaka::from_float<T>(acc[r][i]);
                }
            }
        }
    }
}

// LUT-2 for tile_gemm: a byte names four weights of the codebook, a group of weights has one scale.
template <typename ScaleT, bool ALIGNED>
struct Lut2Weights {
    using Scales = typename GroupScales<ScaleT>::Stage;
    static constexpr int kTableWords = 512;
    static constexpr WeightLayout kLayout = kRows;
    static constexpr bool kSlowDecode = false;
    static constexpr bool kStageScale = false;
    static constexpr bool kAligned = ALIGNED;

    const uint8_t* codes;
    const __nv_bfloat16* book;
    GroupScales<ScaleT> groups;
    int k;

    template <typename T>
    __device__ __forceinline__ const uint32_t* lookup(uint32_t* table, int tid, int threads) const {
        load_book_pairs<T>(book, table, tid, threads);
        return table;
    }
    __device__ __forceinline__ const uint8_t* row(int64_t n, int k0) const { return codes + n * (k >> 2) + (k0 >> 2); }
    static constexpr __host__ __device__ int bytes(int count) { return count >> 2; }
    template <int STAGE_K>
    __device__ __forceinline__ int64_t stride() const { return bytes(STAGE_K); }
    template <int STAGE_K>
    __device__ __forceinline__ Scales scales(int64_t n, int k0, int count) const {
        return groups.template stage<STAGE_K>(n, k0, count);
    }

    template <typename T, int>
    __device__ __forceinline__ void decode(
        const uint8_t* raw, const uint32_t* table, const Scales& s, int step, int c, uint32_t& b0, uint32_t& b1
    ) const {
        const uint8_t* code = raw + 4 * step + (c >> 1);
        const T scale = s.of[step >> 1];
        b0 = scale_pair<T>(table[2 * code[0] + (c & 1)], scale);
        b1 = scale_pair<T>(table[2 * code[2] + (c & 1)], scale);
    }
};

template <typename T, int M>
void launch_gemv(
    const void* x,
    const uint8_t* codes,
    const void* scales,
    const __nv_bfloat16* book,
    void* y,
    int32_t n,
    int32_t k,
    int32_t group,
    cudaStream_t s
) {
    constexpr int ROWS = 4;
    constexpr int kBlockRows = kGemvWarps * ROWS;
    lut2_4d_gemv_kernel<T, M, ROWS><<<(n + kBlockRows - 1) / kBlockRows, kGemvWarps * 32, 0, s>>>(
        static_cast<const T*>(x), codes, static_cast<const T*>(scales), book, static_cast<T*>(y), n, k, group
    );
}

template <typename T>
int32_t launch_lut2(
    const void* x,
    const uint8_t* codes,
    const void* scales,
    const __nv_bfloat16* book,
    void* y,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t group,
    void* stream,
    const SplitWorkspace& workspace
) {
    auto s = reinterpret_cast<cudaStream_t>(stream);
    const bool gemv = m <= 4 && (reinterpret_cast<uintptr_t>(codes) & 7) == 0;
    if (gemv && m == 1) {
        launch_gemv<T, 1>(x, codes, scales, book, y, n, k, group, s);
    } else if (gemv && m == 2) {
        launch_gemv<T, 2>(x, codes, scales, book, y, n, k, group, s);
    } else if (gemv && m == 3) {
        launch_gemv<T, 3>(x, codes, scales, book, y, n, k, group, s);
    } else if (gemv) {
        launch_gemv<T, 4>(x, codes, scales, book, y, n, k, group, s);
    } else {
        const auto* xp = static_cast<const T*>(x);
        const auto* sp = static_cast<const T*>(scales);
        auto* yp = static_cast<T*>(y);
        const T* no_bias = nullptr;
        const GroupScales<T> groups(sp, k, group);
        if ((k & 63) == 0 && (reinterpret_cast<uintptr_t>(codes) & 15) == 0) {
            launch_tiles(xp, Lut2Weights<T, true>{codes, book, groups, k}, no_bias, yp, m, n, k, s, workspace);
        } else {
            launch_tiles(xp, Lut2Weights<T, false>{codes, book, groups, k}, no_bias, yp, m, n, k, s, workspace);
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // namespace

extern "C" AYAKA_API int32_t ayaka_lut2_4d_gemm_ex(
    const void* x,
    const uint8_t* codes,
    const void* scales,
    const void* table,
    void* y,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t group,
    int32_t dtype,
    void* workspace,
    int64_t workspace_bytes,
    void* stream
) {
    if (!m) return 0;
    if (!x || !codes || !scales || !table || !y || m < 0 || n <= 0 || k <= 0 ||
        group <= 0 || group % 32 || k % group || (reinterpret_cast<uintptr_t>(x) & 15)) {
        return -1;
    }
    auto* book = static_cast<const __nv_bfloat16*>(table);
    if (dtype == AYAKA_DTYPE_BF16) {
        return launch_lut2<__nv_bfloat16>(x, codes, scales, book, y, m, n, k, group, stream, {workspace, workspace_bytes});
    }
    if (dtype == AYAKA_DTYPE_FP16) {
        return launch_lut2<__half>(x, codes, scales, book, y, m, n, k, group, stream, {workspace, workspace_bytes});
    }
    return -2;
}

extern "C" AYAKA_API int32_t ayaka_lut2_4d_gemm(
    const void* x,
    const uint8_t* codes,
    const void* scales,
    const void* table,
    void* y,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t group,
    int32_t dtype,
    void* stream
) {
    return ayaka_lut2_4d_gemm_ex(x, codes, scales, table, y, m, n, k, group, dtype, nullptr, 0, stream);
}
