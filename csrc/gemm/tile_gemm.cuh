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
//
// With SPLIT several blocks share a tile and each takes a part of K, see TileSplits.
template <int BM_, int M_WARPS_, int N_WARPS_, int N_SUB_, int STAGE_K_, int STAGES_, bool SPLIT_ = false>
struct TileShape {
    static constexpr int BM = BM_;
    static constexpr int M_WARPS = M_WARPS_;
    static constexpr int N_WARPS = N_WARPS_;
    static constexpr int N_SUB = N_SUB_;
    static constexpr int BN = N_WARPS_ * 8 * N_SUB_;
    static constexpr int STAGE_K = STAGE_K_;
    static constexpr int STAGES = STAGES_;
    static constexpr int kThreads = M_WARPS_ * N_WARPS_ * 32;
    static constexpr bool SPLIT = SPLIT_;
    static constexpr int kThreadSums = BM_ / M_WARPS_ / 16 * N_SUB_ * 4;  // sums a thread holds at the end
};

// How the blocks of a split tile meet. Each writes its sums, then adds one to the counter of the tile. The one that
// finds all others there adds the sums up, always in the order of K, writes y and sets the counter back to zero. No
// block waits for another, and the counters are ready for the next launch, also in a CUDA graph.
struct TileSplits {
    int count = 1;
    float* sums = nullptr;        // [tiles, count, threads of a block, sums of a thread], aligned to 128 bytes
    int32_t* counters = nullptr;  // [tiles], zero before the first launch
};

template <typename Weights, typename T, typename Shape>
__global__ void tile_gemm_kernel(
    const T* __restrict__ x,
    const Weights weights,
    const T* __restrict__ bias,
    T* __restrict__ y,
    int m,
    int n,
    int k,
    const TileSplits splits
) {
    ayaka::ptx::pdl_enter();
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
    const int all_stages = (k + kStageK - 1) / kStageK;
    const int per_split = Shape::SPLIT ? (all_stages + splits.count - 1) / splits.count : all_stages;
    const int first_stage = Shape::SPLIT ? static_cast<int>(blockIdx.z) * per_split : 0;
    const int stages = Shape::SPLIT ? min(first_stage + per_split, all_stages) : all_stages;  // the end of this block's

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
        a_src[i] = x + static_cast<int64_t>(min(row, m - 1)) * k + first_stage * kStageK + v % kRowVecs * 8;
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
    if constexpr (Shape::SPLIT) {
        #pragma unroll
        for (int i = 0; i < kBCopies; ++i) {
            b_src[i] += first_stage * b_stride;
        }
    }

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
    read_scales(Shape::SPLIT ? min(first_stage, all_stages - 1) : 0, next_scales);
    #pragma unroll
    for (int stage = 0; stage < STAGES - 1; ++stage) {
        if (first_stage + stage < stages) {
            copy_stage(first_stage + stage, stage);
        } else {
            cp_async_commit();
        }
    }
    int buf = 0;
    int next_buf = STAGES - 1;
    float sum[M_SUB][N_SUB][4];  // of the current stage, if it has a scale of its own
    for (int stage = first_stage; stage < stages; ++stage) {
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

    if constexpr (Shape::SPLIT) {
        __shared__ int s_arrived;
        const int64_t tile = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
        constexpr int kVecs = Shape::kThreadSums / 4;
        const auto place = [&](int split) {
            const int64_t block = tile * splits.count + split;
            return reinterpret_cast<float4*>(splits.sums) + (block * kThreads + tid) * kVecs;
        };
        float4* mine = place(blockIdx.z);
        #pragma unroll
        for (int i = 0; i < kVecs; ++i) {
            const float(&v)[4] = d[i / N_SUB][i % N_SUB];
            mine[i] = make_float4(v[0], v[1], v[2], v[3]);
        }
        __threadfence();  // the sums of this block are visible before it counts itself
        __syncthreads();
        if (tid == 0) {
            s_arrived = atomicAdd(&splits.counters[tile], 1) + 1;
        }
        __syncthreads();
        if (s_arrived != splits.count) {
            return;
        }
        __threadfence();
        if (tid == 0) {
            splits.counters[tile] = 0;
        }
        #pragma unroll
        for (int i = 0; i < kVecs; ++i) {
            float(&v)[4] = d[i / N_SUB][i % N_SUB];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = 0.0f;
            }
            #pragma unroll 1
            for (int split = 0; split < splits.count; ++split) {
                const float4 part = ld_global_cg(place(split) + i);
                v[0] += part.x;
                v[1] += part.y;
                v[2] += part.z;
                v[3] += part.w;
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
    const T* x,
    const Weights& weights,
    const T* bias,
    T* y,
    int m,
    int n,
    int k,
    cudaStream_t stream,
    const TileSplits& splits = {}
) {
    const dim3 grid((m + Shape::BM - 1) / Shape::BM, (n + Shape::BN - 1) / Shape::BN, splits.count);
    ayaka::launch(tile_gemm_kernel<Weights, T, Shape>, grid, Shape::kThreads, stream,
        x, weights, bias, y, m, n, k, splits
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

// Scratch memory for split tiles: first a counter for each block, then their sums. The counters have to be zero before
// the first launch that uses them; every launch leaves them that way. Launches that share it run one after the other.
struct SplitWorkspace {
    void* data = nullptr;
    int64_t bytes = 0;
};

constexpr int kSplitRows = 32;   // more rows make enough tiles without splitting them
constexpr int kSplitThreads = 128;
constexpr int kMaxSplits = 8;

// Blocks of split tiles that a GPU is given at a time, measured on an L4: 4.5 on an SM.
inline int split_blocks(const GpuShape& gpu) {
    return 9 * gpu.sms / 2;
}

inline int64_t split_counter_bytes(const GpuShape& gpu) {
    return (static_cast<int64_t>(split_blocks(gpu)) * 4 + 127) / 128 * 128;
}

// Whether a product may be split at all. A short row gains less than the start of more blocks, their meeting, and
// clearing the counters in a graph cost.
inline bool may_split(const GpuShape& gpu, int m, int n, int k) {
    return m > 4 && m <= kSplitRows && k > 15 * 128 && 2 * ((n + 31) / 32) <= split_blocks(gpu);
}

inline int64_t split_workspace_bytes(const GpuShape& gpu) {
    constexpr int kSums = TileShape<kSplitRows, 1, 4, 1, 128, 2, true>::kThreadSums;
    return split_counter_bytes(gpu) + static_cast<int64_t>(split_blocks(gpu)) * kSplitThreads * kSums * 4;
}

// How often to split the tiles of a product with few rows, so that its blocks fill the GPU once. The answer depends on
// the shape and the GPU only: a CUDA graph and an eager step add in the same order.
template <typename Weights>
TileSplits plan_splits(const SplitWorkspace& workspace, int m, int n, int k) {
    const GpuShape gpu = gpu_shape();
    if (workspace.data == nullptr || workspace.bytes < split_workspace_bytes(gpu) || !may_split(gpu, m, n, k)) {
        return {};
    }
    // Shared memory of the tile for 17 to 32 rows. More blocks than fit at a time would wait for a second round.
    constexpr int kLineBytes = Weights::kLayout == kRows ? Weights::bytes(128) + 16 : 64;
    constexpr int kTallBytes = 2 * (32 * 136 * 2 + 32 * kLineBytes) + Weights::kTableWords * 4;
    const int room = m <= 16 ? split_blocks(gpu) : gpu.sms * min(max(gpu.shared_bytes / kTallBytes, 1), 4);
    const int tiles = (n + 31) / 32;
    const int stages = (k + 127) / 128;
    const int count = min(min(room / tiles, stages / 4), kMaxSplits);
    if (count < 2) {
        return {};
    }
    auto* bytes = static_cast<uint8_t*>(workspace.data);
    return {count, reinterpret_cast<float*>(bytes + split_counter_bytes(gpu)), reinterpret_cast<int32_t*>(bytes)};
}

template <typename Weights, typename T>
void launch_split_tiles(
    const T* x,
    const Weights& weights,
    const T* bias,
    T* y,
    int m,
    int n,
    int k,
    cudaStream_t stream,
    const TileSplits& splits
) {
    if (m <= 16) {
        launch_tile_gemm<TileShape<16, 1, 4, 1, 128, 2, true>>(x, weights, bias, y, m, n, k, stream, splits);
    } else {
        launch_tile_gemm<TileShape<32, 1, 4, 1, 128, 2, true>>(x, weights, bias, y, m, n, k, stream, splits);
    }
}

// Launch a tile shape for this product; the thresholds were measured on an L4. `bias` may be null.
//
// Wide tiles read the activations less often, and few warps per tile decode less at a time. Both only pay while
// there are enough tiles to keep every SM busy; a small product wants many warps on few columns.
template <typename Weights, typename T>
void launch_tiles(
    const T* x,
    const Weights& weights,
    const T* bias,
    T* y,
    int m,
    int n,
    int k,
    cudaStream_t stream,
    const SplitWorkspace& workspace = {}
) {
    const TileSplits splits = plan_splits<Weights>(workspace, m, n, k);
    if (splits.count > 1) {
        launch_split_tiles(x, weights, bias, y, m, n, k, stream, splits);
        return;
    }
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
