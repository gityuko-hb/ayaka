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
 *   kLayout                         kRows: the weights of an output row are neighbours in memory.
 *                                   kColumns: a word holds 8 weights of one row, its neighbour those of the next
 *                                   row; the number of rows is a multiple of 4
 *   kAligned                        whether every stage of every row starts at a multiple of 16 bytes; if not, a
 *                                   stage has to be a multiple of 16 bytes long
 *   kSlowDecode                     whether decoding needs all the warps a tile can have
 *   kStageScale                     whether stage_scale(s) applies to all weights of a stage. The sum of the stage is
 *                                   then multiplied by it, and decode leaves it out
 *   lookup<T>(table, tid, threads)  what a thread needs to look weights up. Fills the table first, if there is one
 *   row(n, k0)                      where weight k0 of output row n starts
 *   bytes(count)                    bytes of `count` weights of one row (kRows)
 *   stride<STAGE_K>()               bytes from a stage to the next one
 *   scales<STAGE_K>(n, k0, count)   reads the scales of a stage; only `count` weights are left of the row
 *   decode<T, PITCH>(raw, lookup, s, step, c, b0, b1)
 *                                   weights 16 * step + {2c, 2c + 1} and {2c + 8, 2c + 9} as pairs of T; all
 *                                   lanes of a warp call it together. For kColumns the next word of a row is
 *                                   PITCH bytes further
 */

#include <atomic>

#include "packed_gemm.cuh"

namespace ayaka::packed {

enum WeightLayout { kRows, kColumns };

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
    // The packed weights of a stage: a line for each output row, or for each word along K.
    constexpr bool kByRow = Weights::kLayout == kRows;
    constexpr int kLines = kByRow ? BN : kStageK / 8;
    constexpr int kLineBytes = kByRow ? Weights::bytes(kStageK) + (Weights::kAligned ? 0 : 16) : BN * 4;
    static_assert(kLineBytes % 16 == 0);
    constexpr int kPitch = kStageK + 8;  // 16 more bytes a row: ldmatrix reads 8 rows from different banks
    constexpr int kLineVecs = kLineBytes / 16;
    // The lanes of a warp read 8 lines at the same place. With a byte per weight those lie on one bank, unless each
    // line has 16 spare bytes. Smaller weights share words between lanes and do not gain from it.
    constexpr int kLinePitch = kLineBytes + (kByRow && Weights::bytes(64) >= 64 ? 16 : 0);
    __shared__ __align__(16) T s_a[STAGES][BM][kPitch];
    __shared__ __align__(16) uint8_t s_b[STAGES][kLines][kLinePitch];
    __shared__ __align__(16) uint32_t s_table[Weights::kTableWords > 0 ? Weights::kTableWords : 1];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    // Blocks start in the order of x. All rows of y come first, while their weights are still in L2.
    const int row_base = blockIdx.x * BM;
    const int col_base = blockIdx.y * BN;
    const int warp_col = warp % Shape::N_WARPS * 8 * N_SUB;
    const int warp_row = warp / Shape::N_WARPS * kWarpRows;
    const int stages = (k + kStageK - 1) / kStageK;

    // What this thread copies in every stage. The sources advance by one stage with each copy, so the loop does no
    // address arithmetic of its own.
    constexpr int kRowVecs = kStageK / 8;
    constexpr int kACopies = BM * kRowVecs / kThreads;
    constexpr int kBCopies = (kLines * kLineVecs + kThreads - 1) / kThreads;
    static_assert(BM * kRowVecs % kThreads == 0);
    const T* a_src[kACopies];
    bool a_valid[kACopies];
    #pragma unroll
    for (int i = 0; i < kACopies; ++i) {
        const int v = tid + i * kThreads;
        const int row = row_base + v / kRowVecs;
        a_valid[i] = row < m;
        a_src[i] = x + static_cast<int64_t>(min(row, m - 1)) * k + v % kRowVecs * 8;
    }
    const uint8_t* b_src[kBCopies];
    int b_end[kBCopies];  // weights of the stage that have to exist for this copy, none of them in an empty line
    #pragma unroll
    for (int i = 0; i < kBCopies; ++i) {
        const int v = tid + i * kThreads;
        const int line = v / kLineVecs;
        const int byte = v % kLineVecs * 16;
        b_src[i] = nullptr;
        b_end[i] = kStageK + 1;
        if (v < kLines * kLineVecs) {
            if constexpr (!kByRow) {
                if (col_base + byte / 4 < n) {
                    b_src[i] = weights.row(col_base, line * 8) + byte;
                    b_end[i] = line * 8 + 1;
                }
            } else if (col_base + line < n) {
                // Whole 16-byte words that hold at least one weight; what a row does not fill is never used.
                const uint8_t* src = weights.row(col_base + line, 0);
                const int shift = Weights::kAligned ? 0 : reinterpret_cast<uintptr_t>(src) & 15;
                b_src[i] = src - shift + byte;
                b_end[i] = byte <= shift ? 1 : (byte - shift) * 128 / Weights::bytes(128) + 1;
                if (byte >= shift + Weights::bytes(kStageK)) {
                    b_end[i] = kStageK + 1;
                }
            }
        }
    }
    const int64_t b_stride = weights.template stride<kStageK>();

    auto copy_stage = [&](int stage, int buf) {
        const int count = min(kStageK, k - stage * kStageK);
        #pragma unroll
        for (int i = 0; i < kACopies; ++i) {
            const int v = tid + i * kThreads;
            const int col = v % kRowVecs * 8;
            cp_async_cg_16(&s_a[buf][v / kRowVecs][col], a_src[i], a_valid[i] && col < count);
            a_src[i] += kStageK;
        }
        #pragma unroll
        for (int i = 0; i < kBCopies; ++i) {
            const int v = tid + i * kThreads;
            if (b_end[i] <= count) {
                cp_async_cg_16(&s_b[buf][v / kLineVecs][v % kLineVecs * 16], b_src[i], true);
            }
            b_src[i] += b_stride;
        }
        cp_async_commit();
    };
    auto read_scales = [&](int stage, typename Weights::Scales (&s)[N_SUB]) {
        const int k0 = stage * kStageK;
        #pragma unroll
        for (int ns = 0; ns < N_SUB; ++ns) {
            const int row = min(col_base + warp_col + ns * 8 + g, n - 1);
            s[ns] = weights.template scales<kStageK>(row, k0, k - k0);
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
            copy_stage(stage, stage);
        } else {
            cp_async_commit();
        }
    }
    int buf = 0;
    int next_buf = STAGES - 1;
    float sum[M_SUB][N_SUB][4];  // of the current stage, if it has a scale of its own
    for (int stage = 0; stage < stages; ++stage) {
        // Stages later than this one stay under way.
        cp_async_wait<STAGES - 2>();
        // One barrier for two things: this stage is visible, and nobody still reads the buffer that is filled next.
        __syncthreads();
        if (stage + STAGES - 1 < stages) {
            copy_stage(stage + STAGES - 1, next_buf);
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
        float(&acc)[M_SUB][N_SUB][4] = Weights::kStageScale ? sum : d;
        if constexpr (Weights::kStageScale) {
            #pragma unroll
            for (int i = 0; i < M_SUB * N_SUB * 4; ++i) {
                sum[i / (N_SUB * 4)][i / 4 % N_SUB][i % 4] = 0.0f;
            }
        }

        #pragma unroll
        for (int step = 0; step < kStageK / 16; ++step) {
            uint32_t b[N_SUB][2];
            #pragma unroll
            for (int ns = 0; ns < N_SUB; ++ns) {
                const int col = warp_col + ns * 8 + g;
                weights.template decode<T, kLinePitch>(
                    kByRow ? s_b[buf][col] + shifts[ns] : s_b[buf][0] + col * 4,
                    lookup, scales[ns], step, c, b[ns][0], b[ns][1]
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
                        acc[ms][ns][0], acc[ms][ns][1], acc[ms][ns][2], acc[ms][ns][3],
                        a[0], a[1], a[2], a[3], b[ns][0], b[ns][1]
                    );
                }
            }
        }
        if constexpr (Weights::kStageScale) {
            #pragma unroll
            for (int ns = 0; ns < N_SUB; ++ns) {
                const float scale = Weights::stage_scale(scales[ns]);
                #pragma unroll
                for (int i = 0; i < M_SUB * 4; ++i) {
                    d[i / 4][ns][i % 4] = fmaf(sum[i / 4][ns][i % 4], scale, d[i / 4][ns][i % 4]);
                }
            }
        }
        next_buf = buf;  // the one that is free after the next barrier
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

// Finds the group of a block of 32 weights, for groups of any number of blocks.
struct BlockGroups {
    int blocks;  // in a group
    int shift;   // log2(blocks), or -1

    explicit BlockGroups(int group_size) : blocks(group_size / 32), shift(-1) {
        for (int s = 0; s < 31; ++s) {
            if (blocks == 1 << s) {
                shift = s;
            }
        }
    }
    __device__ __forceinline__ int of(int block) const { return shift >= 0 ? block >> shift : block / blocks; }
};

// One scale of type T for every group of a row.
template <typename T>
struct GroupScales {
    struct Stage {
        T of[4];  // of 32 weights each
    };

    const T* values;
    int groups;  // of a row
    BlockGroups index;

    GroupScales(const T* scales, int k, int size) : values(scales), groups(k / size), index(size) {}

    template <int STAGE_K>
    __device__ __forceinline__ Stage stage(int64_t n, int k0, int count) const {
        const T* row = values + n * groups;
        const int first = index.of(k0 >> 5);
        Stage s;
        s.of[0] = row[first];
        #pragma unroll
        for (int i = 1; i < STAGE_K / 32; ++i) {
            const int group = i * 32 < count ? index.of((k0 >> 5) + i) : first;
            s.of[i] = group == first ? s.of[0] : row[group];
        }
        return s;
    }
};

template <typename Shape, typename Weights, typename T>
void launch_tile_gemm(
    const T* x, const Weights& weights, const T* bias, T* y, int m, int n, int k, cudaStream_t stream
) {
    const dim3 grid((m + Shape::BM - 1) / Shape::BM, (n + Shape::BN - 1) / Shape::BN);
    tile_gemm_kernel<Weights, T, Shape><<<grid, Shape::kThreads, 0, stream>>>(
        x, weights, bias, y, m, n, k
    );
}

// What the choice of a tile shape needs to know about a GPU.
struct GpuShape {
    int sms = 1;
    int shared_bytes = 0;  // of one SM
};

// The current device, asked for once.
inline GpuShape gpu_shape() {
    static std::atomic<uint64_t> known[64];
    GpuShape gpu;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device >= 64) {
        return gpu;
    }
    uint64_t packed = known[device].load(std::memory_order_relaxed);
    if (packed == 0) {
        if (cudaDeviceGetAttribute(&gpu.sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&gpu.shared_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) !=
                cudaSuccess) {
            return GpuShape{};
        }
        packed = static_cast<uint64_t>(gpu.sms) << 32 | static_cast<uint32_t>(gpu.shared_bytes);
        known[device].store(packed, std::memory_order_relaxed);
    }
    gpu.sms = static_cast<int>(packed >> 32);
    gpu.shared_bytes = static_cast<int>(packed & 0xFFFFFFFFu);
    return gpu;
}

// Launch a tile shape for this product; the thresholds were measured on an L4. `bias` may be null.
//
// Wide tiles read the activations less often, and few warps per tile decode less at a time. Both only pay while
// there are enough tiles to keep every SM busy; a small product wants many warps on few columns.
template <typename Weights, typename T>
void launch_tiles(
    const T* x, const Weights& weights, const T* bias, T* y, int m, int n, int k, cudaStream_t stream
) {
    constexpr bool kShortStages = Weights::bytes(64) % 16 == 0;
    const auto tiles = [&](int rows, int columns) { return ((m + rows - 1) / rows) * ((n + columns - 1) / columns); };
    const int sms = gpu_shape().sms;
    if (m <= 16) {
        launch_tile_gemm<TileShape<16, 1, 4, 1, 128, 2>>(x, weights, bias, y, m, n, k, stream);
    } else if (m <= 32) {
        launch_tile_gemm<TileShape<32, 1, 4, 1, 128, 2>>(x, weights, bias, y, m, n, k, stream);
    } else if (kShortStages && m > 64 && 2 * tiles(64, 128) >= 3 * sms) {
        if constexpr (kShortStages) {
            launch_tile_gemm<TileShape<64, 1, 8, 2, 64, 3>>(x, weights, bias, y, m, n, k, stream);
        }
    } else if (!Weights::kSlowDecode && tiles(64, 64) >= sms) {
        launch_tile_gemm<TileShape<64, 1, 4, 2, 128, 2>>(x, weights, bias, y, m, n, k, stream);
    } else if constexpr (kShortStages) {
        launch_tile_gemm<TileShape<64, 1, 8, 1, 64, 3>>(x, weights, bias, y, m, n, k, stream);
    } else {
        launch_tile_gemm<TileShape<64, 1, 8, 1, 128, 2>>(x, weights, bias, y, m, n, k, stream);
    }
}

}  // namespace ayaka::packed
