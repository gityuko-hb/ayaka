#include "packed_gemm.cuh"

namespace {

using namespace ayaka::packed;

template <typename T>
__device__ __forceinline__ void load_book_pairs(
    const __nv_bfloat16* __restrict__ book,
    uint32_t (&s_book_pairs)[512],
    int tid
) {
    // 256 4D entries x 4 BF16 = 512 packed T2 pairs (2 KiB SMEM).
    for (int i = tid; i < 256; i += 128) {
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
    load_book_pairs<T>(book, s_book_pairs, threadIdx.x);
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

template <typename T, int BM>
__global__ void lut2_4d_gemm_kernel(
    const T* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const T* __restrict__ scales,
    const __nv_bfloat16* __restrict__ book,
    T* __restrict__ y,
    int m,
    int n,
    int k,
    int group
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // CTA tile: [BM x 64], BK = 32, 4 warps (each warp owns M_TILES x 2 m16n8k16 tiles).
    // Padded A stride = 40 elements (80 B, 16B aligned) avoids 4-way SMEM bank conflicts.
    constexpr int M_TILES = BM / 16;
    constexpr int A_STRIDE = 40;
    __shared__ __align__(16) T a_smem[2][BM][A_STRIDE];
    __shared__ __align__(16) uint32_t s_book_pairs[512];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;         // 0..7
    const int t = (lane & 3) * 2;    // 0, 2, 4, 6
    const int byte_off = t >> 2;     // 0, 0, 1, 1
    const int pair_sel = (t >> 1) & 1;

    const int row_base = blockIdx.y * BM;
    const int col_base = blockIdx.x * 64 + warp * 16;
    const int k_codes = k >> 2;
    const int k_groups = k / group;

    load_book_pairs<T>(book, s_book_pairs, tid);

    // Stage 0 async load of A[BM x 32] (64 chunks for BM=16, 128 chunks for BM=32).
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

        // Load B fragments for both N-tiles and both k_sub halves (0..15 and 16..31).
        uint32_t b_frag[2][2][2];  // [ni][k_sub][0..1]
        const int grp_idx = j / group;
        const int j_byte = j >> 2;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int n_row = col_base + ni * 8 + g;
            if (n_row < n) {
                const T sc = scales[static_cast<int64_t>(n_row) * k_groups + grp_idx];
                const uint8_t* prow = codes + static_cast<int64_t>(n_row) * k_codes + j_byte;
                const uint32_t c0 = prow[byte_off + 0];
                const uint32_t c1 = prow[byte_off + 2];
                const uint32_t c2 = prow[byte_off + 4];
                const uint32_t c3 = prow[byte_off + 6];
                b_frag[ni][0][0] = scale_pair<T>(s_book_pairs[2 * c0 + pair_sel], sc);
                b_frag[ni][0][1] = scale_pair<T>(s_book_pairs[2 * c1 + pair_sel], sc);
                b_frag[ni][1][0] = scale_pair<T>(s_book_pairs[2 * c2 + pair_sel], sc);
                b_frag[ni][1][1] = scale_pair<T>(s_book_pairs[2 * c3 + pair_sel], sc);
            } else {
                b_frag[ni][0][0] = 0u;
                b_frag[ni][0][1] = 0u;
                b_frag[ni][1][0] = 0u;
                b_frag[ni][1][1] = 0u;
            }
        }

        // Two k_sub steps of 16 each, reusing A across 2 N-tiles and B across M_TILES.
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
    void* stream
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
    } else if (m <= 16) {
        lut2_4d_gemm_kernel<T, 16><<<dim3((n + 63) / 64, (m + 15) / 16), 128, 0, s>>>(
            static_cast<const T*>(x),
            codes,
            static_cast<const T*>(scales),
            book,
            static_cast<T*>(y),
            m,
            n,
            k,
            group
        );
    } else {
        lut2_4d_gemm_kernel<T, 32><<<dim3((n + 63) / 64, (m + 31) / 32), 128, 0, s>>>(
            static_cast<const T*>(x),
            codes,
            static_cast<const T*>(scales),
            book,
            static_cast<T*>(y),
            m,
            n,
            k,
            group
        );
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // namespace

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
    if (!m) return 0;
    if (!x || !codes || !scales || !table || !y || m < 0 || n <= 0 || k <= 0 ||
        group <= 0 || group % 32 || k % group || (reinterpret_cast<uintptr_t>(x) & 15)) {
        return -1;
    }
    auto* book = static_cast<const __nv_bfloat16*>(table);
    if (dtype == AYAKA_DTYPE_BF16) {
        return launch_lut2<__nv_bfloat16>(x, codes, scales, book, y, m, n, k, group, stream);
    }
    if (dtype == AYAKA_DTYPE_FP16) {
        return launch_lut2<__half>(x, codes, scales, book, y, m, n, k, group, stream);
    }
    return -2;
}
