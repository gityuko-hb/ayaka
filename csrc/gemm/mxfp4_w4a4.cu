/*
 * MXFP4 weights times activations that are rounded to MXFP4 as well (W4A4).
 *
 * SM 12.0a multiplies two matrices of 4-bit floats with a scale for every 32 of them in one instruction. That is
 * another product than ayaka_mxfp4_gemm, which keeps the activations at 16 bits (W4A16): this one rounds them to
 * 3 significant bits. The caller has to ask for it.
 *
 * Two launches: the activations are converted into scratch memory, then both 4-bit matrices are multiplied. Other
 * generations compute the same product with 16-bit MMA, so that all but the instruction itself can be tested on them.
 * They gain nothing from it.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include <type_traits>

#include "ayaka_arch.cuh"
#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

namespace {

using namespace ayaka::ptx;

constexpr int kGroup = 32;  // values that share a scale

// Row by row: k / 2 bytes of codes, the first value in the low half of a byte, then k / 32 bytes of scales behind the
// codes of all rows. A scale is the exponent of a power of two plus 127, the format of the weights.
__host__ __device__ __forceinline__ int64_t code_bytes(int m, int k) {
    return static_cast<int64_t>(m) * (k / 2);
}

// The nearest of 0, 0.5, 1, 1.5, 2, 3, 4 and 6, the larger one halfway between two, with the sign in bit 3.
__device__ __forceinline__ uint32_t to_e2m1(float v) {
    const float a = fabsf(v);
    const uint32_t code = (a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) +
                          (a >= 5.0f);
    return code | (v < 0.0f ? 8u : 0u);
}

// Each lane converts one value of a group.
template <typename T>
__global__ void to_mxfp4_kernel(const T* __restrict__ x, uint8_t* __restrict__ out, int m, int k) {
    const int lane = threadIdx.x & 31;
    const int64_t group = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (group >= static_cast<int64_t>(m) * (k / kGroup)) {
        return;
    }
    const float v = ayaka::to_float(x[group * kGroup + lane]);
    float most = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        most = fmaxf(most, __shfl_xor_sync(0xFFFFFFFFu, most, off));
    }
    // The smallest power of two with which the largest value is at most 7: 6 is then still the nearest code.
    int exponent = 0;
    if (most > 0.0f) {
        exponent = ilogbf(most) - 2;           // most / 2^exponent is in [4, 8)
        exponent += ldexpf(most, -exponent) > 7.0f;
        exponent = min(max(exponent, -126), 127);
    }
    uint32_t code = to_e2m1(ldexpf(v, -exponent)) << (4 * (lane & 1));
    code |= __shfl_xor_sync(0xFFFFFFFFu, code, 1);
    if ((lane & 1) == 0) {
        out[group * (kGroup / 2) + lane / 2] = static_cast<uint8_t>(code);
    }
    if (lane == 0) {
        out[code_bytes(m, k) + group] = static_cast<uint8_t>(exponent + 127);
    }
}

#if !AYAKA_HAS_SM120A
// Two unscaled E2M1 codes of a register as exact BF16 numbers in [-6, 6]. Applying the combined
// block exponent in FP32 after the 32-element MMA avoids BF16 overflow (UE8M0=254) and underflow (UE8M0=0).
__device__ __forceinline__ uint32_t e2m1_pair(uint32_t codes, int first) {
    float v[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t code = codes >> (4 * (first + i)) & 15u;
        const float a = (code & 6u) == 0u ? 0.5f * (code & 1u) : ldexpf(1.0f + 0.5f * (code & 1u), (code >> 1 & 3u) - 1);
        v[i] = (code & 8u) ? -a : a;
    }
    const __nv_bfloat162 p = __floats2bfloat162_rn(v[0], v[1]);
    return *reinterpret_cast<const uint32_t*>(&p);
}
#endif

// d += (a * scale of its row) @ (b * scale of its column) for 16 rows, 8 columns and 64 of K. A register of a or b holds
// 8 neighbours along K: rows g and g + 8 in a[0] and a[1], and 32 further along K in a[2] and a[3]; column g in b[0] and,
// 32 further, b[1]. PART picks two of the four scales in a word: those of K 0-63 or 64-127 of a stage. Lanes 0 and 1 of
// a quad hold the scales of rows g and g + 8, lane 0 those of column g.
template <int PART>
__device__ __forceinline__ void multiply_mxfp4(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t scale_a, uint32_t scale_b, int lane
) {
#if AYAKA_HAS_SM120A
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%12, 0}, %11, {%12, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(scale_a), "r"(scale_b), "n"(PART * 2)
    );
#elif AYAKA_HAS_SM80
    // Exact block-scaled semantics: multiply unscaled E2M1 tiles with BF16 MMA and apply 2^(ea + eb)
    // per 32-element group in FP32. Fragment mapping of m16n8k16:
    //   d[0], d[1] -> row g = lane/4;     d[2], d[3] -> row g + 8
    //   d[0], d[2] -> col 2*(lane%4);     d[1], d[3] -> col 2*(lane%4) + 1
    const uint32_t rows[2] = {__shfl_sync(0xFFFFFFFFu, scale_a, lane & ~3), __shfl_sync(0xFFFFFFFFu, scale_a, (lane & ~3) | 1)};
    const uint32_t col0 = __shfl_sync(0xFFFFFFFFu, scale_b, (lane & 3) * 8);
    const uint32_t col1 = __shfl_sync(0xFFFFFFFFu, scale_b, (lane & 3) * 8 + 4);
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int shift = 8 * (2 * PART + half);
        const int ea[2] = {static_cast<int>(rows[0] >> shift & 255u) - 127, static_cast<int>(rows[1] >> shift & 255u) - 127};
        const int eb0 = static_cast<int>(col0 >> shift & 255u) - 127;
        const int eb1 = static_cast<int>(col1 >> shift & 255u) - 127;
        float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int at = 0; at < 8; at += 4) {
            mma_m16n8k16<__nv_bfloat16>(
                p[0], p[1], p[2], p[3],
                e2m1_pair(a[2 * half], at), e2m1_pair(a[2 * half + 1], at),
                e2m1_pair(a[2 * half], at + 2), e2m1_pair(a[2 * half + 1], at + 2),
                e2m1_pair(b[half], at), e2m1_pair(b[half], at + 2)
            );
        }
        d[0] += ldexpf(p[0], ea[0] + eb0);
        d[1] += ldexpf(p[1], ea[0] + eb1);
        d[2] += ldexpf(p[2], ea[1] + eb0);
        d[3] += ldexpf(p[3], ea[1] + eb1);
    }
#endif
}

constexpr int kTile = 64;     // rows and columns of a block
constexpr int kStage = 128;   // of K, in one of two buffers
constexpr int kLine = kStage / 2 + 16;  // 16 spare bytes: ldmatrix reads 8 lines from different banks

// One block: 64 x 64 of y, with 4 warps of 32 x 32. A stage of both matrices is copied by cp.async while the block works on
// the one before.
template <typename T>
__global__ void mxfp4_w4a4_kernel(
    const uint8_t* __restrict__ x_codes,
    const uint8_t* __restrict__ x_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    T* __restrict__ y,
    int m,
    int n,
    int k
) {
#if AYAKA_HAS_SM80
    __shared__ __align__(16) uint8_t s_codes[2][2][kTile][kLine];  // of buffer 0 or 1, of x or w
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int row_base = blockIdx.x * kTile;
    const int col_base = blockIdx.y * kTile;
    const int warp_row = (warp >> 1) * 32;
    const int warp_col = (warp & 1) * 32;
    const int stages = (k + kStage - 1) / kStage;

    const auto copy_stage = [&](int stage, int buf) {
        const int left = min(kStage, k - stage * kStage) / 2;  // bytes, a multiple of 16
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int v = tid + i * 128;  // 2 matrices, 64 lines, 4 words
            const int which = v >> 8;
            const int line = v >> 2 & (kTile - 1);
            const int byte = (v & 3) * 16;
            const int row = (which ? col_base : row_base) + line;
            const bool there = row < (which ? n : m) && byte < left;
            const uint8_t* source = (which ? w_codes : x_codes) +
                                    (there ? static_cast<int64_t>(row) * (k / 2) + stage * (kStage / 2) + byte : 0);
            cp_async_cg_16(&s_codes[buf][which][line][byte], source, there);
        }
        cp_async_commit();
    };
    // Four scales of a row in a word. What does not exist has codes of zero, and any scale does.
    const auto scales_of = [&](const uint8_t* scales, int row, int rows, int stage) {
        uint32_t word = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int at = stage * 4 + i;
            const bool there = row < rows && at < k / kGroup;
            word |= (there ? scales[static_cast<int64_t>(row) * (k / kGroup) + at] : 127u) << (8 * i);
        }
        return word;
    };
    uint32_t next_x[2];
    uint32_t next_w[4];
    const auto read_scales = [&](int stage) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            next_x[i] = scales_of(x_scales, row_base + warp_row + i * 16 + g + (c & 1) * 8, m, stage);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            next_w[i] = scales_of(w_scales, col_base + warp_col + i * 8 + g, n, stage);
        }
    };

    float d[2][4][4];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        d[i / 16][i / 4 % 4][i % 4] = 0.0f;
    }
    copy_stage(0, 0);
    read_scales(0);
    for (int stage = 0; stage < stages; ++stage) {
        const int buf = stage & 1;
        cp_async_wait<0>();
        __syncthreads();
        if (stage + 1 < stages) {
            copy_stage(stage + 1, buf ^ 1);
        }
        const uint32_t sx[2] = {next_x[0], next_x[1]};
        const uint32_t sw[4] = {next_w[0], next_w[1], next_w[2], next_w[3]};
        if (stage + 1 < stages) {
            read_scales(stage + 1);
        }
        const auto part = [&](auto which_part) {
            constexpr int PART = decltype(which_part)::value;
            // Lines 0-7, 8-15, then the same lines 16 bytes further: the order of the registers of a.
            uint32_t a[2][4];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int line = warp_row + i * 16 + (lane & 7) + (lane >> 3 & 1) * 8;
                ldmatrix_x4(a[i], &s_codes[buf][0][line][PART * 32 + (lane >> 4) * 16]);
            }
            // Lines 0-7, the same 16 bytes further, then lines 8-15: b of two tiles of 8 columns.
            uint32_t b[4][2];
            #pragma unroll
            for (int j = 0; j < 4; j += 2) {
                const int line = warp_col + j * 8 + (lane & 7) + (lane >> 4) * 8;
                uint32_t r[4];
                ldmatrix_x4(r, &s_codes[buf][1][line][PART * 32 + (lane >> 3 & 1) * 16]);
                b[j][0] = r[0];
                b[j][1] = r[1];
                b[j + 1][0] = r[2];
                b[j + 1][1] = r[3];
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    multiply_mxfp4<PART>(d[i][j], a[i], b[j], sx[i], sw[j], lane);
                }
            }
        };
        part(std::integral_constant<int, 0>{});
        part(std::integral_constant<int, 1>{});
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = row_base + warp_row + i * 16 + g + (e >> 1) * 8;
                const int col = col_base + warp_col + j * 8 + c * 2 + (e & 1);
                if (row < m && col < n) {
                    y[static_cast<int64_t>(row) * n + col] = ayaka::from_float<T>(d[i][j][e]);
                }
            }
        }
    }
#endif
}

template <typename T>
void launch_w4a4(
    const T* x, const uint8_t* blocks, const uint8_t* scales, T* y, int m, int n, int k, uint8_t* scratch, cudaStream_t s
) {
    constexpr int kWarps = 8;
    const int64_t groups = static_cast<int64_t>(m) * (k / kGroup);
    to_mxfp4_kernel<T><<<static_cast<int>((groups + kWarps - 1) / kWarps), kWarps * 32, 0, s>>>(x, scratch, m, k);
    const dim3 grid((m + kTile - 1) / kTile, (n + kTile - 1) / kTile);
    mxfp4_w4a4_kernel<T><<<grid, 128, 0, s>>>(scratch, scratch + code_bytes(m, k), blocks, scales, y, m, n, k);
}

}  // namespace

extern "C" {

AYAKA_API int64_t ayaka_mxfp4_w4a4_scratch_bytes(int32_t m, int32_t k) {
    return m <= 0 || k <= 0 ? 0 : code_bytes(m, k) + static_cast<int64_t>(m) * (k / kGroup);
}

AYAKA_API int32_t ayaka_mxfp4_w4a4_gemm(
    const void* x,
    const uint8_t* blocks,
    const uint8_t* scales,
    void* y,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t dtype,
    void* scratch,
    void* stream
) {
    if (m == 0) {
        return 0;
    }
    if (x == nullptr || blocks == nullptr || scales == nullptr || y == nullptr || scratch == nullptr || m < 0 || n <= 0 ||
        k <= 0 || k % kGroup != 0 || ((reinterpret_cast<uintptr_t>(blocks) | reinterpret_cast<uintptr_t>(scratch)) & 15) != 0) {
        return -1;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    auto* memory = static_cast<uint8_t*>(scratch);
    if (dtype == AYAKA_DTYPE_BF16) {
        launch_w4a4(static_cast<const __nv_bfloat16*>(x), blocks, scales, static_cast<__nv_bfloat16*>(y), m, n, k, memory, s);
    } else if (dtype == AYAKA_DTYPE_FP16) {
        launch_w4a4(static_cast<const __half*>(x), blocks, scales, static_cast<__half*>(y), m, n, k, memory, s);
    } else {
        return -2;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // extern "C"
