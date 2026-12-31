#pragma once
/*
 * Tensor Core product of 16-bit activations and packed weights: y = x @ W^T + bias, one BM x BN tile of y per
 * block. The weight format is a policy, so every format shares the loop, the copies and the tile shapes.
 *
 * A block walks along K in stages of 64 or 128 weights. The packed weights and the activations of a stage are copied
 * into shared memory by cp.async, while the block still works on the stages before; the weights are decoded in
 * registers, once for all rows of the tile. A policy provides:
 *
 *   Scales                          what a thread keeps of the scales of the weights of a stage
 *   kTableWords                     words of a lookup table in shared memory, or 0
 *   kAligned                        whether every stage of every row starts at a multiple of 16 bytes; if not, a
 *                                   stage has to be a multiple of 16 bytes long
 *   lookup<T>(table, tid, threads)  what a thread needs to look weights up. Fills the table first, if there is one
 *   row(n, k0)                      where weight k0 of output row n starts
 *   bytes(count)                    bytes of `count` weights of one row
 *   scales(n, k0, count)            reads the scales of `count` weights
 *   decode<T>(raw, lookup, s, step, c, b0, b1)
 *                                   weights 16 * step + {2c, 2c + 1} and {2c + 8, 2c + 9} as pairs of T; all
 *                                   lanes of a warp call it together
 */

#include "packed_gemm.cuh"

namespace ayaka::packed {

// The tile of one block. M_WARPS x N_WARPS warps share it; a warp owns N_SUB pieces of 8 columns. STAGES buffers of
// STAGE_K columns of K are filled in turn.
template <int BM_, int M_WARPS_, int N_WARPS_, int N_SUB_, int STAGE_K_, int STAGES_>
struct TileShape {
    static constexpr int BM = BM_;
    static constexpr int M_WARPS = M_WARPS_;
    static constexpr int N_WARPS = N_WARPS_;
    static constexpr int N_SUB = N_SUB_;
    static constexpr int BN = N_WARPS_ * 8 * N_SUB_;
    static constexpr int STAGE_K = STAGE_K_;
    static constexpr int STAGES = STAGES_;
    static constexpr int kThreads = M_WARPS_ * N_WARPS_ * 32;
};

template <typename Weights, typename T, typename Shape>
__global__ void tile_gemm_kernel(
    const T* __restrict__ x,
    const Weights weights,
    const T* __restrict__ bias,
    T* __restrict__ y,
    int m,
    int n,
    int k
) {
#if AYAKA_HAS_SM80
    constexpr int BM = Shape::BM;
    constexpr int BN = Shape::BN;
    constexpr int N_SUB = Shape::N_SUB;
    constexpr int STAGES = Shape::STAGES;
    constexpr int kStageK = Shape::STAGE_K;
    constexpr int kThreads = Shape::kThreads;
    constexpr int kWarpRows = BM / Shape::M_WARPS;
    constexpr int M_SUB = kWarpRows / 16;
    constexpr int kRowBytes = Weights::bytes(kStageK) + (Weights::kAligned ? 0 : 16);
    static_assert(Weights::bytes(kStageK) % 16 == 0);
    constexpr int kPitch = kStageK + 8;  // 16 more bytes a row: ldmatrix reads 8 rows from different banks
    constexpr int kRowVecs = kRowBytes / 16;
    __shared__ __align__(16) T s_a[STAGES][BM][kPitch];
    __shared__ __align__(16) uint8_t s_b[STAGES][BN][kRowBytes];
    __shared__ __align__(16) uint32_t s_table[Weights::kTableWords > 0 ? Weights::kTableWords : 1];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int row_base = blockIdx.y * BM;
    const int col_base = blockIdx.x * BN;
    const int warp_col = warp % Shape::N_WARPS * 8 * N_SUB;
    const int warp_row = warp / Shape::N_WARPS * kWarpRows;
    const int stages = (k + kStageK - 1) / kStageK;

    auto copy_stage = [&](int stage) {
        const int buf = stage % STAGES;
        const int k0 = stage * kStageK;
        const int count = min(kStageK, k - k0);
        #pragma unroll
        for (int v = tid; v < BM * (kStageK / 8); v += kThreads) {
            const int r = v / (kStageK / 8);
            const int col = v % (kStageK / 8) * 8;
            const bool valid = row_base + r < m && col < count;
            const T* src = valid ? x + static_cast<int64_t>(row_base + r) * k + k0 + col : x;
            cp_async_cg_16(&s_a[buf][r][col], src, valid);
        }
        const int row_bytes = Weights::bytes(count);
        #pragma unroll
        for (int v = tid; v < BN * kRowVecs; v += kThreads) {
            const int r = v / kRowVecs;
            const int byte = (v % kRowVecs) * 16;
            if (col_base + r < n) {
                // Whole 16-byte words that hold at least one weight; what a row does not fill is never used.
                const uint8_t* src = weights.row(col_base + r, k0);
                const int shift = Weights::kAligned ? 0 : reinterpret_cast<uintptr_t>(src) & 15;
                if (byte < shift + row_bytes) {
                    cp_async_cg_16(&s_b[buf][r][byte], src - shift + byte, true);
                }
            }
        }
        cp_async_commit();
    };
    auto read_scales = [&](int stage, typename Weights::Scales (&s)[N_SUB]) {
        const int k0 = stage * kStageK;
        #pragma unroll
        for (int ns = 0; ns < N_SUB; ++ns) {
            const int row = min(col_base + warp_col + ns * 8 + g, n - 1);
            s[ns] = weights.scales(row, k0, min(kStageK, k - k0));
        }
    };

    float d[M_SUB][N_SUB][4];
    #pragma unroll
    for (int ms = 0; ms < M_SUB; ++ms) {
        #pragma unroll
        for (int ns = 0; ns < N_SUB; ++ns) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                d[ms][ns][i] = 0.0f;
            }
        }
    }

    // A table is visible after the barrier of the first stage.
    const auto lookup = weights.template lookup<T>(s_table, tid, kThreads);
    int shifts[N_SUB];
    #pragma unroll
    for (int ns = 0; ns < N_SUB; ++ns) {
        const int row = min(col_base + warp_col + ns * 8 + g, n - 1);
        shifts[ns] = Weights::kAligned ? 0 : reinterpret_cast<uintptr_t>(weights.row(row, 0)) & 15;
    }
    typename Weights::Scales next_scales[N_SUB];
    read_scales(0, next_scales);
    #pragma unroll
    for (int stage = 0; stage < STAGES - 1; ++stage) {
        if (stage < stages) {
            copy_stage(stage);
        } else {
            cp_async_commit();
        }
    }
    for (int stage = 0; stage < stages; ++stage) {
        // Stages later than this one stay under way.
        cp_async_wait<STAGES - 2>();
        // One barrier for two things: this stage is visible, and nobody still reads the buffer that is filled next.
        __syncthreads();
        if (stage + STAGES - 1 < stages) {
            copy_stage(stage + STAGES - 1);
        } else {
            cp_async_commit();
        }
        typename Weights::Scales scales[N_SUB];
        #pragma unroll
        for (int ns = 0; ns < N_SUB; ++ns) {
            scales[ns] = next_scales[ns];
        }
        if (stage + 1 < stages) {
            read_scales(stage + 1, next_scales);
        }

        const int buf = stage % STAGES;
        #pragma unroll
        for (int step = 0; step < kStageK / 16; ++step) {
            uint32_t b[N_SUB][2];
            #pragma unroll
            for (int ns = 0; ns < N_SUB; ++ns) {
                weights.template decode<T>(
                    s_b[buf][warp_col + ns * 8 + g] + shifts[ns], lookup, scales[ns], step, c, b[ns][0], b[ns][1]
                );
            }
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                // Rows 0-7 and 8-15 of columns 0-7, then of columns 8-15: the order of an A fragment.
                const int row = warp_row + ms * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                uint32_t a[4];
                ldmatrix_x4(a, &s_a[buf][row][step * 16 + (lane >> 4) * 8]);
                #pragma unroll
                for (int ns = 0; ns < N_SUB; ++ns) {
                    mma_m16n8k16<T>(
                        d[ms][ns][0], d[ms][ns][1], d[ms][ns][2], d[ms][ns][3],
                        a[0], a[1], a[2], a[3], b[ns][0], b[ns][1]
                    );
                }
            }
        }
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

// One scale of type T for every `size` weights of a row, a multiple of 32.
template <typename T>
struct GroupScales {
    struct Stage {
        T of[4];  // of 32 weights each
    };

    const T* values;
    int groups;  // of a row
    int blocks;  // of 32 weights in a group
    int shift;   // log2(blocks), or -1

    GroupScales(const T* scales, int k, int size) : values(scales), groups(k / size), blocks(size / 32), shift(-1) {
        for (int s = 0; s < 31; ++s) {
            if (blocks == 1 << s) {
                shift = s;
            }
        }
    }

    __device__ __forceinline__ Stage stage(int64_t n, int k0, int count) const {
        Stage s;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int block = (k0 >> 5) + (i * 32 < count ? i : 0);
            s.of[i] = values[n * groups + (shift >= 0 ? block >> shift : block / blocks)];
        }
        return s;
    }
};

template <typename Shape, typename Weights, typename T>
void launch_tile_gemm(
    const T* x, const Weights& weights, const T* bias, T* y, int m, int n, int k, cudaStream_t stream
) {
    const dim3 grid((n + Shape::BN - 1) / Shape::BN, (m + Shape::BM - 1) / Shape::BM);
    tile_gemm_kernel<Weights, T, Shape><<<grid, Shape::kThreads, 0, stream>>>(
        x, weights, bias, y, m, n, k
    );
}

}  // namespace ayaka::packed
