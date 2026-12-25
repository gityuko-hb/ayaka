#include "packed_gemm.cuh"

namespace {

using namespace ayaka::packed;

// Exact binary scaling, including subnormals. The 0xff scale follows the
// engine's ldexp convention (exponent +128), not an implicit NaN sentinel.
__device__ __forceinline__ float expand(int nibble, int scale) {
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
__device__ __forceinline__ uint32_t expand_byte_pair(uint8_t byte_val, int sc) {
    return pack_two_half<T>(expand(byte_val & 15, sc), expand(byte_val >> 4, sc));
}

template <typename T>
__global__ void mxfp4_gemv_kernel(
    const T* __restrict__ x,
    const uint8_t* __restrict__ blocks,
    const uint8_t* __restrict__ scales,
    T* __restrict__ y,
    int n,
    int k
) {
    // 4 warps/CTA (1 warp per output row), sharing 2 KiB s_x (1024 T elements).
    // Each lane processes 1 full 32-weight MXFP4 block (16 bytes + 1 scale) per chunk.
    __shared__ __align__(16) T s_x[1024];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp;
    const bool valid_row = row < n;

    const int64_t x_row_off = static_cast<int64_t>(blockIdx.y) * k;
    const int k_blks = k >> 5;
    const int64_t blk_row_off = static_cast<int64_t>(row) * (k >> 1);
    const int64_t sc_row_off = static_cast<int64_t>(row) * k_blks;
    const bool blk_u4_aligned =
        ((reinterpret_cast<uintptr_t>(blocks + blk_row_off) & 15u) == 0u);

    float sum = 0.0f;
    for (int base = 0; base < k; base += 1024) {
        const int chunk = (k - base >= 1024) ? 1024 : (k - base);
        const int vec_count = chunk >> 3;  // 16B = 8 T elements per chunk
        if (tid < vec_count) {
            const int off = tid * 8;
            *reinterpret_cast<uint4*>(&s_x[off]) =
                *reinterpret_cast<const uint4*>(x + x_row_off + base + off);
        }
        __syncthreads();

        const int local_blk_off = lane * 32;
        if (valid_row && local_blk_off < chunk) {
            const int blk_idx = (base >> 5) + lane;
            const int sc = scales[sc_row_off + blk_idx];
            const uint8_t* bptr = blocks + blk_row_off + (blk_idx << 4);
            uint32_t words[4];
            if (blk_u4_aligned) {
                const uint4 raw = *reinterpret_cast<const uint4*>(bptr);
                words[0] = raw.x;
                words[1] = raw.y;
                words[2] = raw.z;
                words[3] = raw.w;
            } else {
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    words[w] = static_cast<uint32_t>(bptr[4 * w + 0])
                        | (static_cast<uint32_t>(bptr[4 * w + 1]) << 8)
                        | (static_cast<uint32_t>(bptr[4 * w + 2]) << 16)
                        | (static_cast<uint32_t>(bptr[4 * w + 3]) << 24);
                }
            }
            const uint32_t* sx_pairs = reinterpret_cast<const uint32_t*>(&s_x[local_blk_off]);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t word = words[w];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint8_t byte_val = static_cast<uint8_t>((word >> (b * 8)) & 0xFFu);
                    // Preserve exact cast-to-T dequantization semantics for extreme scales.
                    const uint32_t w_pair = expand_byte_pair<T>(byte_val, sc);
                    const float2 wf = unpack_two_half<T>(w_pair);
                    const float2 xf = unpack_two_half<T>(sx_pairs[w * 4 + b]);
                    sum = fmaf(wf.x, xf.x, sum);
                    sum = fmaf(wf.y, xf.y, sum);
                }
            }
        }
        __syncthreads();
    }

    if (valid_row) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        }
        if (lane == 0) {
            y[static_cast<int64_t>(blockIdx.y) * n + row] = ayaka::from_float<T>(sum);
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
    // CTA tile: [BM x 64], BK = 32 (exact 1 MXFP4 scale block per K-step!).
    constexpr int M_TILES = BM / 16;
    constexpr int A_STRIDE = 40;
    __shared__ __align__(16) T a_smem[2][BM][A_STRIDE];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;         // 0..7
    const int t = (lane & 3) * 2;    // 0, 2, 4, 6
    const int b_byte = t >> 1;       // 0, 1, 2, 3

    const int row_base = blockIdx.y * BM;
    const int col_base = blockIdx.x * 64 + warp * 16;
    const int k_bytes = k >> 1;
    const int k_blks = k >> 5;

    constexpr int A_CHUNKS = BM * 4;
    if (tid < A_CHUNKS) {
        const int r_loc = tid >> 2;
        const int c_loc = (tid & 3) * 8;
        const int r_glb = row_base + r_loc;
        const T* src = x + (r_glb < m ? static_cast<int64_t>(r_glb) * k : 0) + c_loc;
        cp_async_ca_16(&a_smem[0][r_loc][c_loc], src, r_glb < m);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float d[M_TILES][2][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            d[mi][ni][0] = 0.0f;
            d[mi][ni][1] = 0.0f;
            d[mi][ni][2] = 0.0f;
            d[mi][ni][3] = 0.0f;
        }
    }

    int cur_stage = 0;
    for (int j = 0; j < k; j += 32) {
        const int next_j = j + 32;
        if (next_j < k) {
            const int next_stage = cur_stage ^ 1;
            if (tid < A_CHUNKS) {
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
    if (m < 4) {
        mxfp4_gemv_kernel<T><<<dim3((n + 3) / 4, m), 128, 0, s>>>(
            static_cast<const T*>(x), blocks, scales, static_cast<T*>(y), n, k
        );
    } else if (m <= 16) {
        mxfp4_gemm_kernel<T, 16><<<dim3((n + 63) / 64, (m + 15) / 16), 128, 0, s>>>(
            static_cast<const T*>(x), blocks, scales, static_cast<T*>(y), m, n, k
        );
    } else {
        mxfp4_gemm_kernel<T, 32><<<dim3((n + 63) / 64, (m + 31) / 32), 128, 0, s>>>(
            static_cast<const T*>(x), blocks, scales, static_cast<T*>(y), m, n, k
        );
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // namespace

extern "C" AYAKA_API int32_t ayaka_mxfp4_gemm(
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
    if (!x || !blocks || !scales || !y || m < 0 || n <= 0 || k <= 0 || k % 32 ||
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
