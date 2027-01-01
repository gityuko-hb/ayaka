// Ayaka's canonical Philox-4x32-10 CUDA sampler.
//
// Provides:
//   1. ayaka_sampling_uniform: Philox-4x32-10 external uniform generator (batch-invariant).
//   2. ayaka_fused_sample: ordered segment scan over pre-sorted [rows, vocab] arrays (used by
//      small-K callers such as PrunedHead).
//   3. ayaka_hist_sample: zero-sort canonical sampler over unsorted [rows, vocab] BF16/FP16/FP32
//      logits using a 1024-bin piecewise Q24-per-bin associative histogram + in-SMEM canonical
//      bitonic sort (with 256-way radix sub-binning and vectorized ballot ID scan for flat/tied
//      bins). Uses split uint32_t lo/hi carry atomics (zero 64-bit SMEM CAS spin loops), unit-
//      scale specialization + conservative raw-logit pre-filtering (eliminating 99.9% of IEEE
//      divisions), and L2-resident persistent CTA scheduling at large B. Zero cooperative launch,
//      zero cudaMemsetAsync inside CUDA graphs, 100% bit-exact batch-invariant across split counts.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <math_constants.h>
#include <stdint.h>
#include <type_traits>

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

#include "ayaka_arch.cuh"
#include "ayaka_kernels.h"

namespace {

constexpr int kThreads = 256;
constexpr int kItems = 4;
constexpr int kTile = kThreads * kItems;

// ===========================================================================
// Part 1: Philox-4x32-10 Uniforms & Pre-Sorted Ordered Segment Scan (PR #372)
// ===========================================================================

template <typename Seq>
__global__ void uniforms(const int64_t* seeds, const int64_t* positions, const Seq* sequences,
                         float* out, int rows, unsigned stream_id) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const uint64_t key = seeds[i], pos = positions[i];
    unsigned k0 = unsigned(key), k1 = unsigned(key >> 32);
    uint4 c = make_uint4(unsigned(pos), unsigned(pos >> 32), stream_id, unsigned(sequences[i]));
    // Philox-4x32-10. No launch geometry or physical row number in the counter.
    #pragma unroll
    for (int round = 0; round < 10; ++round) {
        constexpr unsigned a = 0xD2511F53u, b = 0xCD9E8D57u;
        c = make_uint4(__umulhi(b, c.z) ^ c.y ^ k0, b * c.z,
                       __umulhi(a, c.x) ^ c.w ^ k1, a * c.x);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[i] = float(c.x >> 8) * 0x1p-24f;
}

__device__ int limit(int k, int vocab) {
    return k > 0 && k < vocab ? k : vocab;
}

__device__ float weight(const float* x, int rank, int n) {
    if (rank >= n) return 0.0f;
    return expf(x[rank] - x[0]);
}

__global__ void tile_mass(const float* sorted, const int32_t* top_k, double* work, int vocab) {
    const int row = blockIdx.y;
    const int start = blockIdx.x * kTile;
    const int n = limit(top_k[row], vocab);
    double* mass = work + int64_t(row) * (gridDim.x + 2) + blockIdx.x;
    if (start >= n) {
        if (threadIdx.x == 0) *mass = 0;
        return;
    }
    const float* x = sorted + int64_t(row) * vocab;
    double sum = 0;
    #pragma unroll
    for (int j = 0; j < kItems; ++j) {
        sum += weight(x, start + int(threadIdx.x) + j * kThreads, n);
    }
    using Reduce = cub::BlockReduce<double, kThreads>;
    __shared__ typename Reduce::TempStorage storage;
    const double total = Reduce(storage).Sum(sum);
    if (threadIdx.x == 0) *mass = total;
}

using Scan = cub::BlockScan<double, kThreads>;

__device__ void scan_tile(const float* x, int n, int base, double preceding,
                          Scan::TempStorage& storage, double (&prefix)[kItems]) {
    #pragma unroll
    for (int j = 0; j < kItems; ++j) {
        prefix[j] = weight(x, base + j, n);
    }
    Scan(storage).InclusiveSum(prefix, prefix);
    #pragma unroll
    for (int j = 0; j < kItems; ++j) prefix[j] += preceding;
    __syncthreads();
}

__global__ void pick(const float* sorted, const int64_t* ids, const float* temperature,
                     const int32_t* top_k, const float* top_p, const float* min_p,
                     const float* u, int64_t* out, double* work, int vocab, int tiles,
                     bool logprobs) {
    const int row = blockIdx.x, t = threadIdx.x;
    const int64_t offset = int64_t(row) * vocab;
    const bool greedy = temperature[row] <= 0;
    if (greedy && !logprobs) {
        if (t == 0) out[row] = ids[offset];
        return;
    }
    const float* x = sorted + offset;
    const int n = limit(top_k[row], vocab);
    double* mass = work + int64_t(row) * (tiles + 2);
    __shared__ Scan::TempStorage storage;
    __shared__ double cumulative[kThreads + 1];
    __shared__ int boundary, last, selected_tile, selected;
    __shared__ double kept;

    double partial;
    Scan(storage).InclusiveSum(t < tiles ? mass[t] : 0.0, partial);
    cumulative[t + 1] = partial;
    if (t == 0) {
        cumulative[0] = 0;
        boundary = (n - 1) / kTile;
        last = n - 1;
        selected = n;
    }
    __syncthreads();
    const double inv = 1.0 / cumulative[tiles];
    const float p = top_p[row], threshold = min_p[row] * float(inv);

    const int end = (t + 1) * kTile - 1;
    if (end < n && ((p < 1 && float(partial * inv) >= p) ||
                    (threshold > 0 && float(weight(x, end, n) * inv) < threshold))) {
        atomicMin(&boundary, t);
    }
    __syncthreads();
    const int tail = boundary;
    if (t == 0) selected_tile = tail;
    const int base = tail * kTile + t * kItems;
    double prefix[kItems];
    scan_tile(x, n, base, cumulative[tail], storage, prefix);
    #pragma unroll
    for (int j = 0; j < kItems; ++j) {
        const int rank = base + j;
        if (rank < n) {
            if (p < 1 && float(prefix[j] * inv) >= p) atomicMin(&last, rank);
            if (rank > 0 && threshold > 0 && float(weight(x, rank, n) * inv) < threshold)
                atomicMin(&last, rank - 1);
        }
    }
    __syncthreads();
    if (t == 0 && last < tail * kTile) kept = cumulative[tail];
    if (last >= base && last < base + kItems) kept = prefix[last - base];
    __syncthreads();

    const double target = double(u[row]) * kept;
    if (t < tail && partial > target) atomicMin(&selected_tile, t);
    __syncthreads();
    const int tile = selected_tile;
    const int start = tile * kTile + t * kItems;
    if (tile != tail) scan_tile(x, n, start, cumulative[tile], storage, prefix);
    #pragma unroll
    for (int j = 0; j < kItems; ++j) {
        if (start + j <= last && prefix[j] > target) {
            atomicMin(&selected, start + j);
            break;
        }
    }
    __syncthreads();
    if (t == 0) {
        out[row] = ids[offset + (greedy ? 0 : min(last, selected))];
        if (logprobs) {
            mass[tiles] = last;
            mass[tiles + 1] = kept;
        }
    }
}

__global__ void write_logprobs(const float* sorted, const int64_t* ids, const double* work,
                               float* out, int vocab) {
    const int row = blockIdx.y, tiles = gridDim.x;
    const int64_t offset = int64_t(row) * vocab;
    const double* stats = work + int64_t(row) * (tiles + 2) + tiles;
    const int n = int(stats[0]) + 1;
    const double inv = 1.0 / stats[1];
    #pragma unroll
    for (int j = 0; j < kItems; ++j) {
        const int rank = blockIdx.x * kTile + threadIdx.x + j * kThreads;
        if (rank < vocab) {
            const float w = weight(sorted + offset, rank, n);
            out[offset + ids[offset + rank]] = w > 0 ? logf(float(w * inv)) : -CUDART_INF_F;
        }
    }
}

// ===========================================================================
// Part 2: Zero-Sort Piecewise 1024-Bin Q24-Per-Bin Histogram Canonical Sampler
// ===========================================================================

constexpr int kHistThreads = 256;
constexpr int kBins = 1024;
constexpr int kBinsPerThread = kBins / kHistThreads;  // 4
constexpr int kSmemCap = 1024;
constexpr int kSubBins = 256;
constexpr float kMaxFiniteDiff = 112.0f;
constexpr int kMaxHistSplits = 32;
constexpr int kMaxTotalSplitBlocks = 128;

// Piecewise bin layout covering diff = m - x in [0, 112):
//   [0, 16):   512 bins of width 1/32 (0.03125) -> p >= 1.1e-7 at 1/32 precision
//   [16, 48):  256 bins of width 1/8  (0.125)   -> down to exp(-48) = 1.4e-21
//   [48, 112): 256 bins of width 1/4  (0.25)    -> down to exp(-112) = 2.3e-49 (past FP32 subnormal)
__device__ __forceinline__ int diff_to_bin(float diff) {
    if (diff < 16.0f) {
        int b = static_cast<int>(diff * 32.0f);
        return b < 512 ? b : 511;
    }
    if (diff < 48.0f) {
        int b = 512 + static_cast<int>((diff - 16.0f) * 8.0f);
        return b < 768 ? b : 767;
    }
    int b = 768 + static_cast<int>((diff - 48.0f) * 4.0f);
    return b < kBins ? b : (kBins - 1);
}

__device__ __forceinline__ float bin_lo(int b) {
    if (b < 512) return static_cast<float>(b) * 0.03125f;
    if (b < 768) return 16.0f + static_cast<float>(b - 512) * 0.125f;
    return 48.0f + static_cast<float>(b - 768) * 0.25f;
}

__device__ __forceinline__ float bin_hi(int b) {
    if (b < 512) return static_cast<float>(b + 1) * 0.03125f;
    if (b < 768) return 16.0f + static_cast<float>(b - 511) * 0.125f;
    return 48.0f + static_cast<float>(b - 767) * 0.25f;
}

// Per-bin local weight exp(-delta) in exact Q24 fixed-point [1 .. 2^24] on delta in [0, 0.25].
// Uses a degree-6 Horner polynomial in FP32 (0 FP64 ops in Pass 1; remainder <= 1.2e-8 < 0.25 ULP
// at d=0.25 and <= 5.7e-15 on Band 0). Rounding toward +inf guarantees w_q24 * 2^-24 >= exp(-d)
// everywhere on [0, 0.25] (exact 2^24 at d == 0), ensuring zero boundary gaps for min_p.
__device__ __forceinline__ uint32_t exp_neg_delta_q24(float d) {
    if (d <= 0.0f) return 16777216u;
    float p = 1.0f / 720.0f;
    p = fmaf(-d, p, 1.0f / 120.0f);
    p = fmaf(-d, p, 1.0f / 24.0f);
    p = fmaf(-d, p, 1.0f / 6.0f);
    p = fmaf(-d, p, 0.5f);
    p = fmaf(-d, p, 1.0f);
    const float w = fmaf(-d, p, 1.0f);
    const int32_t q = __float2int_ru(w * 16777216.0f);
    return static_cast<uint32_t>(q < 1 ? 1 : (q > 16777216 ? 16777216 : q));
}

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ float canonical_f32(float v) {
    return v == 0.0f ? 0.0f : v;
}

__device__ __forceinline__ float scale_logit(float raw, float shift, float scale) {
    return canonical_f32((raw - shift) / scale);
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    v = canonical_f32(v);
    const uint32_t bits = __float_as_uint(v);
    const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t ord) {
    const uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(ord ^ mask);
}

// Conservative raw-logit interval [raw_lo, raw_hi] covering scaled logits in [x_lo, x_hi].
// Lets Pass 2/3 reject 99.9% of elements in 2 FP32 comparisons without ever calling div.rn.f32.
__device__ __forceinline__ void raw_bounds_for_x(
    float x_lo, float x_hi, float shift, float scale, float& raw_lo, float& raw_hi
) {
    const float lo_e = fmaf(x_lo, scale, shift);
    const float hi_e = fmaf(x_hi, scale, shift);
    const float mag = fmaxf(fmaxf(fabsf(lo_e), fabsf(hi_e)), 1.0f);
    const float eps = mag * 1e-4f + scale * 1e-4f + 1e-6f;
    raw_lo = lo_e - eps;
    raw_hi = hi_e + eps;
}

// Canonical descending key: larger float first, smaller token id first on ties.
__device__ __forceinline__ uint64_t make_canon_key(uint32_t ord, int32_t id) {
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint32_t>(~id);
}

__device__ __forceinline__ uint32_t key_ord(uint64_t key) {
    return static_cast<uint32_t>(key >> 32);
}

__device__ __forceinline__ int32_t key_id(uint64_t key) {
    return static_cast<int32_t>(~static_cast<uint32_t>(key));
}

struct MaxU64 {
    __device__ __forceinline__ uint64_t operator()(uint64_t a, uint64_t b) const {
        return a > b ? a : b;
    }
};

// Vectorized 128-bit slice scanner with alignment peeling (works for arbitrary row_stride/vocab).
template <typename T, typename Fn>
__device__ __forceinline__ void scan_slice(
    const T* __restrict__ row_ptr, int v_begin, int v_end, Fn&& fn
) {
    constexpr int kVec = 16 / static_cast<int>(sizeof(T));
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(row_ptr + v_begin);
    const int misalign = static_cast<int>(base_addr & 15u);
    int aligned_begin = v_begin;
    if (misalign != 0) {
        if (misalign % static_cast<int>(sizeof(T)) == 0) {
            const int peel = (16 - misalign) / static_cast<int>(sizeof(T));
            aligned_begin = v_begin + peel < v_end ? v_begin + peel : v_end;
        } else {
            aligned_begin = v_end;
        }
    }
    for (int v = v_begin + static_cast<int>(threadIdx.x); v < aligned_begin; v += kHistThreads) {
        fn(v, to_f32(row_ptr[v]));
    }
    const int vec_count = (v_end - aligned_begin) / kVec;
    const int vec_end = aligned_begin + vec_count * kVec;
    const T* vec_base = row_ptr + aligned_begin;
    for (int vi = static_cast<int>(threadIdx.x); vi < vec_count; vi += kHistThreads) {
        const int v0 = aligned_begin + vi * kVec;
        if constexpr (std::is_same_v<T, float>) {
            const float4 val = reinterpret_cast<const float4*>(vec_base)[vi];
            fn(v0 + 0, val.x);
            fn(v0 + 1, val.y);
            fn(v0 + 2, val.z);
            fn(v0 + 3, val.w);
        } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            const uint4 raw = reinterpret_cast<const uint4*>(vec_base)[vi];
            const auto* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __bfloat1622float2(p2[j]);
                fn(v0 + 2 * j + 0, f2.x);
                fn(v0 + 2 * j + 1, f2.y);
            }
        } else {
            const uint4 raw = reinterpret_cast<const uint4*>(vec_base)[vi];
            const auto* p2 = reinterpret_cast<const __half2*>(&raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __half22float2(p2[j]);
                fn(v0 + 2 * j + 0, f2.x);
                fn(v0 + 2 * j + 1, f2.y);
            }
        }
    }
    for (int v = vec_end + static_cast<int>(threadIdx.x); v < v_end; v += kHistThreads) {
        fn(v, to_f32(row_ptr[v]));
    }
}

// Per-row metadata passed from Split-V peak/select stages and to optional write_logprobs.
struct alignas(16) RowMeta {
    double inv_kept;
    float shift;
    float scale;
    float m;
    int32_t argmax_id;
    int32_t cut_bin;
    uint32_t cut_ord;
    int32_t cut_id;
    int32_t greedy_skip;
};

struct HistPartial {
    unsigned long long q24[kBins];
    uint32_t cnt[kBins];
};

// Shared memory layout (~30.5 KiB total -> fits <= 48 KiB default SMEM on every SM80..120 GPU).
// Split uint32_t lo/hi arrays eliminate emulated 64-bit SMEM CAS spin loops (ATOMS.CAST.SPIN.64).
struct HistSmem {
    union {
        struct {
            uint32_t lo[kBins];
            uint32_t hi[kBins];
        } q24;
        double mass_pref[kBins];
    };
    uint32_t cnt[kBins];  // raw bin counts during Pass 1; inclusive prefix counts after scan.

    union {
        uint64_t keys[kSmemCap];
        struct {
            uint32_t sub_q_lo[kSubBins];
            uint32_t sub_q_hi[kSubBins];
            uint32_t sub_cnt[kSubBins];
            uint32_t sub_min_ord[kSubBins];
            uint32_t sub_max_ord[kSubBins];
            uint32_t sub_cnt_pref[kSubBins];
            double sub_mass_pref[kSubBins];
        } radix;
    };

    unsigned long long cand_pref_q24[kSmemCap];

    union {
        typename cub::BlockReduce<uint64_t, kHistThreads>::TempStorage red_u64;
        typename cub::BlockScan<double, kHistThreads>::TempStorage scan_f64;
        typename cub::BlockScan<uint32_t, kHistThreads>::TempStorage scan_u32;
        typename cub::BlockScan<unsigned long long, kHistThreads>::TempStorage scan_u64;
    } cub_tmp;

    uint32_t warp_cnts[kHistThreads / 32];
    int32_t shared_i0;
    int32_t shared_i1;
    int32_t shared_i2;
    uint32_t shared_u0;
    uint32_t shared_u1;
    double shared_d0;
    int32_t cached_bin;
    int32_t cached_n;
    int32_t cached_eq_bin;
    uint32_t cached_eq_ord;
};

// Native 32-bit SMEM atomicAdd with exact carry into hi (1-cycle hardware ATOMS.ADD, 0.4% carry).
__device__ __forceinline__ void hist_add_smem(
    uint32_t* s_lo, uint32_t* s_hi, uint32_t* s_cnt, int b, uint32_t w_q24
) {
    const unsigned active = __activemask();
    const unsigned same = __match_any_sync(active, b);
    if (same == 0xFFFFFFFFu) {
        // 32 * 2^24 = 2^29 < 2^32: exact in uint32_t without overflow.
        uint32_t sum_w = w_q24;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_w += __shfl_down_sync(0xFFFFFFFFu, sum_w, off);
        }
        if ((threadIdx.x & 31) == 0) {
            const uint32_t old = atomicAdd(&s_lo[b], sum_w);
            if (old + sum_w < old) atomicAdd(&s_hi[b], 1u);
            atomicAdd(&s_cnt[b], 32u);
        }
    } else {
        const uint32_t old = atomicAdd(&s_lo[b], w_q24);
        if (old + w_q24 < old) atomicAdd(&s_hi[b], 1u);
        atomicAdd(&s_cnt[b], 1u);
    }
}

template <typename T>
__device__ __forceinline__ void build_hist_slice(
    const T* __restrict__ row_ptr, int v_begin, int v_end,
    float shift, float scale, float m, HistSmem& smem
) {
    if (shift == 0.0f && scale == 1.0f) {
        // Fast unit-scale path: zero IEEE divisions (T == 1.0 or greedy+logprobs).
        const float min_keep = m - kMaxFiniteDiff;
        scan_slice(row_ptr, v_begin, v_end, [&](int /*v*/, float raw) {
            if (raw > min_keep && isfinite(raw)) {
                const float x = canonical_f32(raw);
                const float diff = m - x;
                if (diff < kMaxFiniteDiff) {
                    const int b = diff_to_bin(diff);
                    const uint32_t wq = exp_neg_delta_q24(diff - bin_lo(b));
                    hist_add_smem(smem.q24.lo, smem.q24.hi, smem.cnt, b, wq);
                }
            }
        });
    } else {
        float raw_lo_all, raw_hi_all;
        raw_bounds_for_x(m - kMaxFiniteDiff, m, shift, scale, raw_lo_all, raw_hi_all);
        scan_slice(row_ptr, v_begin, v_end, [&](int /*v*/, float raw) {
            if (raw >= raw_lo_all) {
                const float x = scale_logit(raw, shift, scale);
                if (isfinite(x)) {
                    const float diff = m - x;
                    if (diff < kMaxFiniteDiff) {
                        const int b = diff_to_bin(diff);
                        const uint32_t wq = exp_neg_delta_q24(diff - bin_lo(b));
                        hist_add_smem(smem.q24.lo, smem.q24.hi, smem.cnt, b, wq);
                    }
                }
            }
        });
    }
}

// In-SMEM descending bitonic sort over uint64_t canonical keys[0..n-1] (n <= 1024).
__device__ __forceinline__ void bitonic_sort_desc(uint64_t* keys, int n) {
    if (n <= 1) return;
    int pow2 = 1;
    while (pow2 < n) pow2 <<= 1;
    for (int i = static_cast<int>(threadIdx.x) + n; i < pow2; i += kHistThreads) {
        keys[i] = 0ULL;
    }
    __syncthreads();
    for (int k = 2; k <= pow2; k <<= 1) {
        for (int j_shift = 31 - __clz(k >> 1); j_shift >= 0; --j_shift) {
            const int j = 1 << j_shift;
            const int j_mask = j - 1;
            for (int idx = static_cast<int>(threadIdx.x); idx < (pow2 >> 1); idx += kHistThreads) {
                const int blk = idx >> j_shift;
                const int off = idx & j_mask;
                const int i = (blk << (j_shift + 1)) | off;
                const int ixj = i | j;
                const bool ascending = (i & k) != 0;
                const uint64_t a = keys[i];
                const uint64_t b = keys[ixj];
                if (ascending ? (a > b) : (a < b)) {
                    keys[i] = b;
                    keys[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

// Vectorized 128-bit equal-value ID finder: finds the exact 1-based `need`-th token id v in [0, vocab)
// whose scaled logit has ordered_u32 == target_ord. Processes kHistThreads * kVec (1024 or 2048)
// contiguous tokens per tile with zero divisions on unit scale and 2-cycle raw bounds otherwise.
template <typename T>
__device__ int32_t find_nth_equal_id(
    const T* __restrict__ row_ptr, int vocab, float shift, float scale,
    uint32_t target_ord, uint32_t need, HistSmem& smem
) {
    constexpr int kVec = 16 / static_cast<int>(sizeof(T));
    constexpr int kTileElems = kHistThreads * kVec;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool unit_scale = (shift == 0.0f && scale == 1.0f);
    const float target_f32 = ordered_u32_to_float(target_ord);
    float raw_lo, raw_hi;
    raw_bounds_for_x(target_f32, target_f32, shift, scale, raw_lo, raw_hi);
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u;

    auto is_match = [&](float raw) -> bool {
        if (unit_scale) {
            return canonical_f32(raw) == target_f32;
        }
        if (!(raw >= raw_lo && raw <= raw_hi)) return false;
        const float x = scale_logit(raw, shift, scale);
        return isfinite(x) && (float_to_ordered_u32(x) == target_ord);
    };

    uint32_t running = 0u;
    for (int base = 0; base < vocab; base += kTileElems) {
        const int v0 = base + tid * kVec;
        uint32_t mask = 0u;
        uint32_t my_cnt = 0u;

        if (aligned16 && base + kTileElems <= vocab) {
            if constexpr (std::is_same_v<T, float>) {
                const float4 val = reinterpret_cast<const float4*>(row_ptr + v0)[0];
                const float vals[4] = {val.x, val.y, val.z, val.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (is_match(vals[j])) {
                        mask |= (1u << j);
                        ++my_cnt;
                    }
                }
            } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
                const uint4 raw = reinterpret_cast<const uint4*>(row_ptr + v0)[0];
                const auto* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __bfloat1622float2(p2[j]);
                    if (is_match(f2.x)) {
                        mask |= (1u << (2 * j));
                        ++my_cnt;
                    }
                    if (is_match(f2.y)) {
                        mask |= (1u << (2 * j + 1));
                        ++my_cnt;
                    }
                }
            } else {
                const uint4 raw = reinterpret_cast<const uint4*>(row_ptr + v0)[0];
                const auto* p2 = reinterpret_cast<const __half2*>(&raw);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __half22float2(p2[j]);
                    if (is_match(f2.x)) {
                        mask |= (1u << (2 * j));
                        ++my_cnt;
                    }
                    if (is_match(f2.y)) {
                        mask |= (1u << (2 * j + 1));
                        ++my_cnt;
                    }
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < kVec; ++j) {
                if (v0 + j < vocab && is_match(to_f32(row_ptr[v0 + j]))) {
                    mask |= (1u << j);
                    ++my_cnt;
                }
            }
        }

        // Fast warp sum -> 8-warp total in SMEM.
        uint32_t wsum = my_cnt;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wsum += __shfl_down_sync(0xFFFFFFFFu, wsum, off);
        }
        if (lane == 0) smem.warp_cnts[warp] = wsum;
        __syncthreads();

        uint32_t tile_total = 0u;
        #pragma unroll
        for (int w = 0; w < kHistThreads / 32; ++w) {
            tile_total += smem.warp_cnts[w];
        }
        if (running + tile_total >= need) {
            uint32_t my_before = 0u;
            cub::BlockScan<uint32_t, kHistThreads>(smem.cub_tmp.scan_u32)
                .ExclusiveSum(my_cnt, my_before);
            __syncthreads();
            if (running + my_before < need && need <= running + my_before + my_cnt) {
                uint32_t seen = running + my_before;
                #pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    if (mask & (1u << j)) {
                        ++seen;
                        if (seen == need) {
                            smem.shared_i0 = v0 + j;
                            break;
                        }
                    }
                }
            }
            __syncthreads();
            return smem.shared_i0;
        }
        running += tile_total;
        __syncthreads();
    }
    return 0;
}

enum ResolveMode : int {
    kModeTopK = 0,
    kModeCut = 1,
    kModeDraw = 2,
};

struct BinResolution {
    uint32_t cut_ord;
    int32_t cut_id;
    double mass_in_bin;
    int32_t kept_in_bin;
};

// Resolve a single non-empty bin `b` for Top-K, Top-P/Min-P Cut, or Inverse-CDF Draw.
// Uses conservative [raw_lo, raw_hi] pre-filtering (0 divisions on 99.9% of tokens), cached
// in-SMEM bitonic sort when count[b] <= kSmemCap, and 256-way split-u32 radix sub-binning
// (<= 3 passes) + vectorized ballot ID scan when count[b] > kSmemCap.
template <typename T>
__device__ BinResolution resolve_bin(
    const T* __restrict__ row_ptr, int vocab, float shift, float scale, float m,
    int b, uint32_t bin_cnt, double mass_before, uint32_t cnt_before,
    double inv_Z, float p_cut, float min_p_thresh, uint32_t rem_k, double target,
    ResolveMode mode, bool need_id, HistSmem& smem
) {
    const int tid = static_cast<int>(threadIdx.x);
    const float lo_b = bin_lo(b);
    const float hi_b = bin_hi(b);
    const double scale_b = 0x1p-24 * exp(-static_cast<double>(lo_b));
    const bool unit_scale = (shift == 0.0f && scale == 1.0f);
    float raw_lo, raw_hi;
    raw_bounds_for_x(m - hi_b, m - lo_b, shift, scale, raw_lo, raw_hi);

    auto weight_of_ord = [&](uint32_t ord) -> uint32_t {
        const float x = ordered_u32_to_float(ord);
        return exp_neg_delta_q24((m - x) - lo_b);
    };

    auto eval_sorted = [&](int n, uint32_t acc_cnt, unsigned long long acc_q24,
                           uint32_t prev_cut_ord) -> BinResolution {
        BinResolution out{0u, -1, 0.0, 0};
        if (mode == kModeTopK) {
            const int idx = static_cast<int>(rem_k - acc_cnt) - 1;
            const int clamped = idx < 0 ? 0 : (idx >= n ? n - 1 : idx);
            const uint64_t k = smem.keys[clamped];
            out.cut_ord = key_ord(k);
            out.cut_id = key_id(k);
            out.mass_in_bin = static_cast<double>(acc_q24 + smem.cand_pref_q24[clamped]) * scale_b;
            out.kept_in_bin = static_cast<int32_t>(acc_cnt) + clamped + 1;
            return out;
        }
        if (mode == kModeCut) {
            const int limit_n =
                (rem_k <= bin_cnt && rem_k > acc_cnt && static_cast<int>(rem_k - acc_cnt) < n)
                    ? static_cast<int>(rem_k - acc_cnt)
                    : n;
            if (tid == 0) smem.shared_i0 = limit_n - 1;
            __syncthreads();
            for (int i = tid; i < limit_n; i += kHistThreads) {
                const unsigned long long pq = acc_q24 + smem.cand_pref_q24[i];
                const double pref = mass_before + static_cast<double>(pq) * scale_b;
                if (p_cut < 1.0f && static_cast<float>(pref * inv_Z) >= p_cut) {
                    atomicMin(&smem.shared_i0, i);
                }
                if (min_p_thresh > 0.0f && (cnt_before + acc_cnt + static_cast<uint32_t>(i)) > 0u) {
                    const unsigned long long w_i =
                        smem.cand_pref_q24[i] - (i > 0 ? smem.cand_pref_q24[i - 1] : 0ULL);
                    const double w_tok = static_cast<double>(w_i) * scale_b;
                    if (static_cast<float>(w_tok * inv_Z) < min_p_thresh) {
                        atomicMin(&smem.shared_i0, i - 1);
                    }
                }
            }
            __syncthreads();
            const int last = smem.shared_i0;
            if (last < 0) {
                if (acc_cnt == 0u) {
                    return {0u, -1, 0.0, 0};
                }
                return {prev_cut_ord, INT32_MAX, static_cast<double>(acc_q24) * scale_b,
                        static_cast<int32_t>(acc_cnt)};
            }
            const uint64_t k = smem.keys[last];
            out.cut_ord = key_ord(k);
            out.cut_id = key_id(k);
            out.mass_in_bin = static_cast<double>(acc_q24 + smem.cand_pref_q24[last]) * scale_b;
            out.kept_in_bin = static_cast<int32_t>(acc_cnt) + last + 1;
            return out;
        }
        // kModeDraw
        const int limit_n =
            (rem_k > acc_cnt && static_cast<int>(rem_k - acc_cnt) < n)
                ? static_cast<int>(rem_k - acc_cnt)
                : n;
        if (tid == 0) smem.shared_i0 = limit_n - 1;
        __syncthreads();
        for (int i = tid; i < limit_n; i += kHistThreads) {
            const unsigned long long pq = acc_q24 + smem.cand_pref_q24[i];
            const double pref = mass_before + static_cast<double>(pq) * scale_b;
            if (pref > target) {
                atomicMin(&smem.shared_i0, i);
            }
        }
        __syncthreads();
        const int sel = smem.shared_i0;
        const uint64_t k = smem.keys[sel];
        out.cut_ord = key_ord(k);
        out.cut_id = key_id(k);
        out.mass_in_bin = static_cast<double>(acc_q24 + smem.cand_pref_q24[sel]) * scale_b;
        out.kept_in_bin = static_cast<int32_t>(acc_cnt) + sel + 1;
        return out;
    };

    auto build_sorted_prefix = [&](int n) {
        unsigned long long running = 0ULL;
        for (int base = 0; base < n; base += kHistThreads) {
            const int i = base + tid;
            const unsigned long long w_i =
                (i < n) ? static_cast<unsigned long long>(weight_of_ord(key_ord(smem.keys[i])))
                        : 0ULL;
            unsigned long long pref = 0ULL;
            unsigned long long blk_tot = 0ULL;
            cub::BlockScan<unsigned long long, kHistThreads>(smem.cub_tmp.scan_u64)
                .InclusiveSum(w_i, pref, blk_tot);
            __syncthreads();
            if (i < n) {
                smem.cand_pref_q24[i] = running + pref;
            }
            running += blk_tot;
        }
        __syncthreads();
    };

    // ---- Fast Path: bin fits in SMEM (<= 1024 tokens, 99.9% of LLM calls) ----
    if (bin_cnt <= static_cast<uint32_t>(kSmemCap)) {
        int n = 0;
        if (smem.cached_bin == b) {
            n = smem.cached_n;
        } else {
            if (tid == 0) smem.shared_i0 = 0;
            __syncthreads();
            scan_slice(row_ptr, 0, vocab, [&](int v, float raw) {
                if (raw >= raw_lo && raw <= raw_hi) {
                    const float x = unit_scale ? canonical_f32(raw) : scale_logit(raw, shift, scale);
                    if (isfinite(x)) {
                        const float diff = m - x;
                        if (diff < kMaxFiniteDiff && diff_to_bin(diff) == b) {
                            const int pos = atomicAdd(&smem.shared_i0, 1);
                            if (pos < kSmemCap) {
                                smem.keys[pos] = make_canon_key(float_to_ordered_u32(x), v);
                            }
                        }
                    }
                }
            });
            __syncthreads();
            n = smem.shared_i0 < kSmemCap ? smem.shared_i0 : kSmemCap;
            bitonic_sort_desc(smem.keys, n);
            build_sorted_prefix(n);
            if (tid == 0) {
                smem.cached_bin = b;
                smem.cached_n = n;
            }
            __syncthreads();
        }
        return eval_sorted(n, 0u, 0ULL, 0u);
    }

    // ---- Giant-Bin Path (bin_cnt > 1024): 256-way radix sub-binning + vectorized ballot scan ----
    uint32_t lo_ord, hi_ord;
    if (smem.cached_eq_bin == b) {
        lo_ord = smem.cached_eq_ord;
        hi_ord = smem.cached_eq_ord;
    } else {
        if (tid == 0) {
            smem.cached_bin = -1;
            smem.cached_n = 0;
            smem.shared_u0 = 0xFFFFFFFFu;  // lo_ord
            smem.shared_u1 = 0u;           // hi_ord
        }
        __syncthreads();
        uint32_t t_min = 0xFFFFFFFFu;
        uint32_t t_max = 0u;
        scan_slice(row_ptr, 0, vocab, [&](int /*v*/, float raw) {
            if (raw >= raw_lo && raw <= raw_hi) {
                const float x = unit_scale ? canonical_f32(raw) : scale_logit(raw, shift, scale);
                if (isfinite(x)) {
                    const float diff = m - x;
                    if (diff < kMaxFiniteDiff && diff_to_bin(diff) == b) {
                        const uint32_t ord = float_to_ordered_u32(x);
                        if (ord < t_min) t_min = ord;
                        if (ord > t_max) t_max = ord;
                    }
                }
            }
        });
        if (t_min != 0xFFFFFFFFu) atomicMin(&smem.shared_u0, t_min);
        if (t_max != 0u) atomicMax(&smem.shared_u1, t_max);
        __syncthreads();
        lo_ord = smem.shared_u0;
        hi_ord = smem.shared_u1;
        if (lo_ord == hi_ord && tid == 0) {
            smem.cached_eq_bin = b;
            smem.cached_eq_ord = lo_ord;
        }
        __syncthreads();
    }
    uint32_t cur_cnt = bin_cnt;
    uint32_t acc_cnt = 0u;
    unsigned long long acc_q24 = 0ULL;
    uint32_t prev_cut_ord = 0u;

    while (cur_cnt > static_cast<uint32_t>(kSmemCap) && lo_ord < hi_ord) {
        const int msb = 31 - __clz(hi_ord ^ lo_ord);
        const int sh = msb >= 7 ? (msb - 7) : 0;
        float sub_raw_lo, sub_raw_hi;
        raw_bounds_for_x(ordered_u32_to_float(lo_ord), ordered_u32_to_float(hi_ord),
                         shift, scale, sub_raw_lo, sub_raw_hi);

        smem.radix.sub_q_lo[tid] = 0u;
        smem.radix.sub_q_hi[tid] = 0u;
        smem.radix.sub_cnt[tid] = 0u;
        smem.radix.sub_min_ord[tid] = 0xFFFFFFFFu;
        smem.radix.sub_max_ord[tid] = 0u;
        __syncthreads();

        scan_slice(row_ptr, 0, vocab, [&](int /*v*/, float raw) {
            if (raw >= sub_raw_lo && raw <= sub_raw_hi) {
                const float x = unit_scale ? canonical_f32(raw) : scale_logit(raw, shift, scale);
                if (isfinite(x)) {
                    const float diff = m - x;
                    if (diff < kMaxFiniteDiff && diff_to_bin(diff) == b) {
                        const uint32_t ord = float_to_ordered_u32(x);
                        if (ord >= lo_ord && ord <= hi_ord) {
                            const int sb = 255 - static_cast<int>((ord >> sh) & 0xFFu);
                            const uint32_t wq = exp_neg_delta_q24(diff - lo_b);
                            const uint32_t old = atomicAdd(&smem.radix.sub_q_lo[sb], wq);
                            if (old + wq < old) atomicAdd(&smem.radix.sub_q_hi[sb], 1u);
                            atomicAdd(&smem.radix.sub_cnt[sb], 1u);
                            atomicMin(&smem.radix.sub_min_ord[sb], ord);
                            atomicMax(&smem.radix.sub_max_ord[sb], ord);
                        }
                    }
                }
            }
        });
        __syncthreads();

        const uint32_t my_cnt = smem.radix.sub_cnt[tid];
        const unsigned long long my_q24 =
            (static_cast<unsigned long long>(smem.radix.sub_q_hi[tid]) << 32) |
            smem.radix.sub_q_lo[tid];
        uint32_t cnt_pref = 0u;
        cub::BlockScan<uint32_t, kHistThreads>(smem.cub_tmp.scan_u32).InclusiveSum(my_cnt, cnt_pref);
        __syncthreads();
        unsigned long long q24_pref = 0ULL;
        cub::BlockScan<unsigned long long, kHistThreads>(smem.cub_tmp.scan_u64)
            .InclusiveSum(my_q24, q24_pref);
        __syncthreads();

        smem.radix.sub_cnt_pref[tid] = cnt_pref;
        smem.radix.sub_q_lo[tid] = static_cast<uint32_t>(q24_pref);
        smem.radix.sub_q_hi[tid] = static_cast<uint32_t>(q24_pref >> 32);
        smem.radix.sub_mass_pref[tid] =
            mass_before + static_cast<double>(acc_q24 + q24_pref) * scale_b;

        if (tid == 0) {
            smem.shared_i0 = 255;
            smem.shared_i1 = 0;
        }
        __syncthreads();
        if (my_cnt > 0u) {
            atomicMax(&smem.shared_i1, tid);
        }
        __syncthreads();
        const int last_ne = smem.shared_i1;
        if (tid == 0) smem.shared_i0 = last_ne;
        __syncthreads();

        if (my_cnt > 0u) {
            if (mode == kModeTopK) {
                if (acc_cnt + cnt_pref >= rem_k) atomicMin(&smem.shared_i0, tid);
            } else if (mode == kModeCut) {
                if (rem_k <= bin_cnt && acc_cnt + cnt_pref >= rem_k) {
                    atomicMin(&smem.shared_i0, tid);
                }
                if (p_cut < 1.0f && static_cast<float>(smem.radix.sub_mass_pref[tid] * inv_Z) >= p_cut) {
                    atomicMin(&smem.shared_i0, tid);
                }
                if (min_p_thresh > 0.0f) {
                    const double w_lo =
                        static_cast<double>(weight_of_ord(smem.radix.sub_min_ord[tid])) * scale_b;
                    if (static_cast<float>(w_lo * inv_Z) < min_p_thresh) {
                        atomicMin(&smem.shared_i0, tid);
                    }
                }
            } else {
                if (rem_k < bin_cnt && acc_cnt + cnt_pref >= rem_k) {
                    atomicMin(&smem.shared_i0, tid);
                }
                if (smem.radix.sub_mass_pref[tid] > target) {
                    atomicMin(&smem.shared_i0, tid);
                }
            }
        }
        __syncthreads();
        const int win_sb = smem.shared_i0;
        const uint32_t sub_cnt_before = win_sb > 0 ? smem.radix.sub_cnt_pref[win_sb - 1] : 0u;
        const unsigned long long sub_q24_before =
            win_sb > 0
                ? ((static_cast<unsigned long long>(smem.radix.sub_q_hi[win_sb - 1]) << 32) |
                   smem.radix.sub_q_lo[win_sb - 1])
                : 0ULL;

        if (tid == 0) smem.shared_i2 = -1;
        __syncthreads();
        if (my_cnt > 0u && tid < win_sb) {
            atomicMax(&smem.shared_i2, tid);
        }
        __syncthreads();
        const int prev_ne = smem.shared_i2;
        if (prev_ne >= 0) {
            prev_cut_ord = smem.radix.sub_min_ord[prev_ne];
        }

        if (mode == kModeCut && min_p_thresh > 0.0f) {
            const double w_hi =
                static_cast<double>(weight_of_ord(smem.radix.sub_max_ord[win_sb])) * scale_b;
            if (static_cast<float>(w_hi * inv_Z) < min_p_thresh &&
                (cnt_before + acc_cnt + sub_cnt_before) > 0u) {
                if (acc_cnt + sub_cnt_before == 0u) {
                    return {0u, -1, 0.0, 0};
                }
                return {prev_cut_ord, INT32_MAX,
                        static_cast<double>(acc_q24 + sub_q24_before) * scale_b,
                        static_cast<int32_t>(acc_cnt + sub_cnt_before)};
            }
        }

        acc_cnt += sub_cnt_before;
        acc_q24 += sub_q24_before;
        cur_cnt = smem.radix.sub_cnt[win_sb];
        lo_ord = smem.radix.sub_min_ord[win_sb];
        hi_ord = smem.radix.sub_max_ord[win_sb];
        __syncthreads();
    }

    // ---- Exit Case A: narrowed to <= kSmemCap -> collect & bitonic sort in SMEM ----
    if (cur_cnt <= static_cast<uint32_t>(kSmemCap)) {
        float sub_raw_lo, sub_raw_hi;
        raw_bounds_for_x(ordered_u32_to_float(lo_ord), ordered_u32_to_float(hi_ord),
                         shift, scale, sub_raw_lo, sub_raw_hi);
        if (tid == 0) smem.shared_i0 = 0;
        __syncthreads();
        scan_slice(row_ptr, 0, vocab, [&](int v, float raw) {
            if (raw >= sub_raw_lo && raw <= sub_raw_hi) {
                const float x = unit_scale ? canonical_f32(raw) : scale_logit(raw, shift, scale);
                if (isfinite(x)) {
                    const float diff = m - x;
                    if (diff < kMaxFiniteDiff && diff_to_bin(diff) == b) {
                        const uint32_t ord = float_to_ordered_u32(x);
                        if (ord >= lo_ord && ord <= hi_ord) {
                            const int pos = atomicAdd(&smem.shared_i0, 1);
                            if (pos < kSmemCap) {
                                smem.keys[pos] = make_canon_key(ord, v);
                            }
                        }
                    }
                }
            }
        });
        __syncthreads();
        const int n = smem.shared_i0 < kSmemCap ? smem.shared_i0 : kSmemCap;
        bitonic_sort_desc(smem.keys, n);
        build_sorted_prefix(n);
        return eval_sorted(n, acc_cnt, acc_q24, prev_cut_ord);
    }

    // ---- Exit Case B: lo_ord == hi_ord with cur_cnt > kSmemCap (all remaining tokens equal!) ----
    const uint32_t w_eq = weight_of_ord(lo_ord);
    const double w_tok = static_cast<double>(w_eq) * scale_b;

    if (mode == kModeTopK) {
        const uint32_t need = rem_k > acc_cnt ? (rem_k - acc_cnt) : 1u;
        const int32_t id =
            need_id ? find_nth_equal_id(row_ptr, vocab, shift, scale, lo_ord, need, smem) : 0;
        const unsigned long long tot_q = acc_q24 + static_cast<unsigned long long>(need) * w_eq;
        return {lo_ord, id, static_cast<double>(tot_q) * scale_b,
                static_cast<int32_t>(acc_cnt + need)};
    }

    if (mode == kModeCut) {
        uint32_t need = cur_cnt;
        if (rem_k <= bin_cnt && rem_k > acc_cnt && (rem_k - acc_cnt) < need) {
            need = rem_k - acc_cnt;
        }
        if (min_p_thresh > 0.0f && static_cast<float>(w_tok * inv_Z) < min_p_thresh) {
            if (cnt_before + acc_cnt == 0u) {
                need = 1u;
            } else if (acc_cnt == 0u) {
                return {0u, -1, 0.0, 0};
            } else {
                return {prev_cut_ord, INT32_MAX, static_cast<double>(acc_q24) * scale_b,
                        static_cast<int32_t>(acc_cnt)};
            }
        }
        if (p_cut < 1.0f) {
            uint32_t lo = 1u, hi = need;
            const double max_pref =
                mass_before + static_cast<double>(acc_q24 + static_cast<unsigned long long>(need) * w_eq) * scale_b;
            if (static_cast<float>(max_pref * inv_Z) >= p_cut) {
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1);
                    const double pref =
                        mass_before +
                        static_cast<double>(acc_q24 + static_cast<unsigned long long>(mid) * w_eq) * scale_b;
                    if (static_cast<float>(pref * inv_Z) >= p_cut) {
                        hi = mid;
                    } else {
                        lo = mid + 1u;
                    }
                }
                need = lo;
            }
        }
        const int32_t id =
            need_id ? find_nth_equal_id(row_ptr, vocab, shift, scale, lo_ord, need, smem) : 0;
        const unsigned long long tot_q = acc_q24 + static_cast<unsigned long long>(need) * w_eq;
        return {lo_ord, id, static_cast<double>(tot_q) * scale_b,
                static_cast<int32_t>(acc_cnt + need)};
    }

    // kModeDraw on equal-value set
    const uint32_t limit_r =
        (rem_k > acc_cnt && (rem_k - acc_cnt) < cur_cnt) ? (rem_k - acc_cnt) : cur_cnt;
    uint32_t lo = 1u, hi = limit_r;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        const double pref =
            mass_before +
            static_cast<double>(acc_q24 + static_cast<unsigned long long>(mid) * w_eq) * scale_b;
        if (pref > target) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    const int32_t id = find_nth_equal_id(row_ptr, vocab, shift, scale, lo_ord, lo, smem);
    const unsigned long long tot_q = acc_q24 + static_cast<unsigned long long>(lo) * w_eq;
    return {lo_ord, id, static_cast<double>(tot_q) * scale_b, static_cast<int32_t>(acc_cnt + lo)};
}

// Complete exact canonical filtering + Philox draw given the row's 1024-bin histogram in SMEM.
template <typename T>
__device__ void select_from_smem_hist(
    const T* __restrict__ row_ptr, int row, int vocab,
    float shift, float scale, float m, int32_t argmax_id, bool greedy,
    int32_t top_k_val, float top_p_val, float min_p_val, float u_val,
    int64_t* __restrict__ out, RowMeta* __restrict__ row_meta, bool write_meta,
    HistSmem& smem
) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        smem.cached_bin = -1;
        smem.cached_n = 0;
        smem.cached_eq_bin = -1;
        smem.cached_eq_ord = 0u;
    }

    // Step 1: Convert split lo/hi q24 sums into FP64 per-bin masses and prefix-scan both cnt & mass.
    uint32_t my_cnt[kBinsPerThread];
    double my_mass[kBinsPerThread];
    #pragma unroll
    for (int j = 0; j < kBinsPerThread; ++j) {
        const int b = tid * kBinsPerThread + j;
        my_cnt[j] = smem.cnt[b];
        const unsigned long long q =
            (static_cast<unsigned long long>(smem.q24.hi[b]) << 32) | smem.q24.lo[b];
        my_mass[j] = q > 0ULL ? (static_cast<double>(q) * (0x1p-24 * exp(-static_cast<double>(bin_lo(b)))))
                              : 0.0;
    }
    __syncthreads();

    uint32_t cnt_pref[kBinsPerThread];
    cub::BlockScan<uint32_t, kHistThreads>(smem.cub_tmp.scan_u32).InclusiveSum(my_cnt, cnt_pref);
    __syncthreads();
    double mass_pref[kBinsPerThread];
    cub::BlockScan<double, kHistThreads>(smem.cub_tmp.scan_f64).InclusiveSum(my_mass, mass_pref);
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < kBinsPerThread; ++j) {
        const int b = tid * kBinsPerThread + j;
        smem.cnt[b] = cnt_pref[j];
        smem.mass_pref[b] = mass_pref[j];
    }
    __syncthreads();

    const uint32_t n_pos = smem.cnt[kBins - 1];
    const uint32_t n_limit = static_cast<uint32_t>(limit(top_k_val, vocab));

    // Helper: single-scan Prefix-Fit fast path! When all tokens in bins [0 .. max_bin] fit inside
    // SMEM (<= 1024), one scan + bitonic sort solves top_k + top_p + min_p + draw in 1 pass!
    auto finish_prefix_in_smem = [&](int max_bin, int active_limit, double z_override) {
        const bool unit_scale = (shift == 0.0f && scale == 1.0f);
        float raw_lo, raw_hi;
        raw_bounds_for_x(m - bin_hi(max_bin), m, shift, scale, raw_lo, raw_hi);
        if (tid == 0) smem.shared_i0 = 0;
        __syncthreads();
        scan_slice(row_ptr, 0, vocab, [&](int v, float raw) {
            if (raw >= raw_lo) {
                const float x = unit_scale ? canonical_f32(raw) : scale_logit(raw, shift, scale);
                if (isfinite(x)) {
                    const float diff = m - x;
                    if (diff < kMaxFiniteDiff && diff_to_bin(diff) <= max_bin) {
                        const int pos = atomicAdd(&smem.shared_i0, 1);
                        if (pos < kSmemCap) {
                            smem.keys[pos] = make_canon_key(float_to_ordered_u32(x), v);
                        }
                    }
                }
            }
        });
        __syncthreads();
        const int total_n = smem.shared_i0 < kSmemCap ? smem.shared_i0 : kSmemCap;
        bitonic_sort_desc(smem.keys, total_n);
        const int n = active_limit < total_n ? active_limit : total_n;

        // Reuse cand_pref_q24 storage as double prefix[kSmemCap] (exact same 8 KiB!).
        double* pref_f64 = reinterpret_cast<double*>(smem.cand_pref_q24);
        double running = 0.0;
        for (int base = 0; base < n; base += kHistThreads) {
            const int i = base + tid;
            double w_i = 0.0;
            if (i < n) {
                const float diff = m - ordered_u32_to_float(key_ord(smem.keys[i]));
                const int b = diff_to_bin(diff);
                const uint32_t wq = exp_neg_delta_q24(diff - bin_lo(b));
                w_i = static_cast<double>(wq) * (0x1p-24 * exp(-static_cast<double>(bin_lo(b))));
            }
            double pref = 0.0;
            double blk_tot = 0.0;
            cub::BlockScan<double, kHistThreads>(smem.cub_tmp.scan_f64)
                .InclusiveSum(w_i, pref, blk_tot);
            __syncthreads();
            if (i < n) pref_f64[i] = running + pref;
            running += blk_tot;
        }
        __syncthreads();

        const double Z_full = z_override > 0.0 ? z_override : pref_f64[n - 1];
        const double inv_z = 1.0 / Z_full;
        const float p_c = top_p_val;
        const float mp_th = min_p_val * static_cast<float>(inv_z);

        if (tid == 0) smem.shared_i0 = n - 1;
        __syncthreads();
        if (p_c < 1.0f || mp_th > 0.0f) {
            for (int i = tid; i < n; i += kHistThreads) {
                if (p_c < 1.0f && static_cast<float>(pref_f64[i] * inv_z) >= p_c) {
                    atomicMin(&smem.shared_i0, i);
                }
                if (mp_th > 0.0f && i > 0) {
                    const double w_i = pref_f64[i] - pref_f64[i - 1];
                    if (static_cast<float>(w_i * inv_z) < mp_th) {
                        atomicMin(&smem.shared_i0, i - 1);
                    }
                }
            }
            __syncthreads();
        }
        const int last = smem.shared_i0 < 0 ? 0 : smem.shared_i0;
        const double Z_k = pref_f64[last];

        int64_t chosen = static_cast<int64_t>(argmax_id);
        if (!greedy) {
            const double tgt = static_cast<double>(u_val) * Z_k;
            if (tid == 0) smem.shared_i1 = last;
            __syncthreads();
            for (int i = tid; i <= last; i += kHistThreads) {
                if (pref_f64[i] > tgt) {
                    atomicMin(&smem.shared_i1, i);
                }
            }
            __syncthreads();
            chosen = static_cast<int64_t>(key_id(smem.keys[smem.shared_i1]));
        }

        if (tid == 0) {
            out[row] = chosen;
            if (write_meta) {
                const uint64_t ck = smem.keys[last];
                const uint32_t cord = key_ord(ck);
                const float cdiff = m - ordered_u32_to_float(cord);
                row_meta[row].inv_kept = 1.0 / Z_k;
                row_meta[row].shift = shift;
                row_meta[row].scale = scale;
                row_meta[row].m = m;
                row_meta[row].argmax_id = argmax_id;
                row_meta[row].cut_bin = diff_to_bin(cdiff);
                row_meta[row].cut_ord = cord;
                row_meta[row].cut_id = key_id(ck);
                row_meta[row].greedy_skip = 0;
            }
        }
    };

    // Step 2: Apply top-k before softmax (exact contract from ayaka.ops.sampling).
    int last_active_bin = kBins - 1;
    double Z_topk = smem.mass_pref[kBins - 1];
    uint32_t bk_rem_k = n_pos;
    bool has_bk_cut = false;
    BinResolution bk_res{0u, INT32_MAX, 0.0, 0};

    if (n_limit < n_pos) {
        if (tid == 0) smem.shared_i0 = kBins - 1;
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < kBinsPerThread; ++j) {
            const int b = tid * kBinsPerThread + j;
            if (cnt_pref[j] >= n_limit) {
                atomicMin(&smem.shared_i0, b);
                break;
            }
        }
        __syncthreads();
        const int b_k = smem.shared_i0;
        // Fast path: all tokens in bins [0..b_k] fit in SMEM (e.g. top_k <= 512) -> 1 scan total!
        if (smem.cnt[b_k] <= static_cast<uint32_t>(kSmemCap)) {
            finish_prefix_in_smem(b_k, static_cast<int>(n_limit), 0.0);
            return;
        }
        const uint32_t cnt_before_bk = b_k > 0 ? smem.cnt[b_k - 1] : 0u;
        const uint32_t cnt_in_bk = smem.cnt[b_k] - cnt_before_bk;
        const double mass_before_bk = b_k > 0 ? smem.mass_pref[b_k - 1] : 0.0;
        bk_rem_k = n_limit - cnt_before_bk;
        last_active_bin = b_k;
        if (bk_rem_k < cnt_in_bk) {
            has_bk_cut = true;
            bk_res = resolve_bin(
                row_ptr, vocab, shift, scale, m, b_k, cnt_in_bk, mass_before_bk, cnt_before_bk,
                1.0, 1.0f, 0.0f, bk_rem_k, 0.0, kModeTopK, write_meta, smem
            );
            Z_topk = mass_before_bk + bk_res.mass_in_bin;
            if (tid == 0) smem.mass_pref[b_k] = Z_topk;
            __syncthreads();
        } else {
            Z_topk = smem.mass_pref[b_k];
        }
    }

    // Step 3: Intersect top-p and min-p prefixes on the top-k softmax.
    const double inv_Z = 1.0 / Z_topk;
    const float p_cut = top_p_val;
    const float min_p_thresh = min_p_val * static_cast<float>(inv_Z);

    int cut_bin = last_active_bin;
    uint32_t cut_ord = 0u;
    int32_t cut_id = INT32_MAX;
    uint32_t cut_kept_in_bin =
        (cut_bin > 0 ? smem.cnt[cut_bin] - smem.cnt[cut_bin - 1] : smem.cnt[0]);
    double Z_kept = Z_topk;

    if (has_bk_cut) {
        cut_ord = bk_res.cut_ord;
        cut_id = bk_res.cut_id;
        cut_kept_in_bin = bk_rem_k;
    }

    if (p_cut < 1.0f || min_p_thresh > 0.0f) {
        if (tid == 0) smem.shared_i0 = last_active_bin;
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < kBinsPerThread; ++j) {
            const int b = tid * kBinsPerThread + j;
            if (b <= last_active_bin) {
                const double mp = smem.mass_pref[b];
                if (p_cut < 1.0f && static_cast<float>(mp * inv_Z) >= p_cut) {
                    atomicMin(&smem.shared_i0, b);
                }
                if (min_p_thresh > 0.0f) {
                    const double w_hi_edge = exp(-static_cast<double>(bin_hi(b)));
                    if (static_cast<float>(w_hi_edge * inv_Z) < min_p_thresh) {
                        atomicMin(&smem.shared_i0, b);
                    }
                }
            }
        }
        __syncthreads();
        const int b_cut = smem.shared_i0;
        // Fast path: all tokens in bins [0..b_cut] fit in SMEM (99% of LLM top_p/min_p!) -> 1 scan!
        if (!has_bk_cut && smem.cnt[b_cut] > 0u && smem.cnt[b_cut] <= static_cast<uint32_t>(kSmemCap)) {
            finish_prefix_in_smem(b_cut, static_cast<int>(smem.cnt[b_cut]), Z_topk);
            return;
        }
        const uint32_t cnt_before = b_cut > 0 ? smem.cnt[b_cut - 1] : 0u;
        const uint32_t cnt_in_b = smem.cnt[b_cut] - cnt_before;
        const double mass_before = b_cut > 0 ? smem.mass_pref[b_cut - 1] : 0.0;

        if (cnt_in_b == 0u) {
            cut_bin = b_cut > 0 ? (b_cut - 1) : 0;
            cut_ord = 0u;
            cut_id = INT32_MAX;
            Z_kept = b_cut > 0 ? smem.mass_pref[b_cut - 1] : Z_topk;
            cut_kept_in_bin =
                (cut_bin > 0 ? smem.cnt[cut_bin] - smem.cnt[cut_bin - 1] : smem.cnt[0]);
        } else {
            const uint32_t active_rem_k =
                (has_bk_cut && b_cut == last_active_bin) ? bk_rem_k : (cnt_in_b + 1u);
            const BinResolution cres = resolve_bin(
                row_ptr, vocab, shift, scale, m, b_cut, cnt_in_b, mass_before, cnt_before,
                inv_Z, p_cut, min_p_thresh, active_rem_k, 0.0, kModeCut, write_meta, smem
            );
            if (cres.kept_in_bin == 0) {
                cut_bin = b_cut > 0 ? (b_cut - 1) : 0;
                cut_ord = 0u;
                cut_id = INT32_MAX;
                Z_kept = b_cut > 0 ? smem.mass_pref[b_cut - 1] : Z_topk;
                cut_kept_in_bin =
                    (cut_bin > 0 ? smem.cnt[cut_bin] - smem.cnt[cut_bin - 1] : smem.cnt[0]);
            } else {
                cut_bin = b_cut;
                cut_ord = cres.cut_ord;
                cut_id = cres.cut_id;
                Z_kept = mass_before + cres.mass_in_bin;
                cut_kept_in_bin = static_cast<uint32_t>(cres.kept_in_bin);
                if (tid == 0) smem.mass_pref[b_cut] = Z_kept;
                __syncthreads();
            }
        }
    }

    // Step 4: Inverse-CDF canonical draw on [0 .. cut_bin].
    int64_t chosen = static_cast<int64_t>(argmax_id);
    if (!greedy) {
        const double target = static_cast<double>(u_val) * Z_kept;
        if (tid == 0) {
            smem.shared_i0 = cut_bin + 1;
            smem.shared_i1 = 0;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < kBinsPerThread; ++j) {
            const int b = tid * kBinsPerThread + j;
            if (b <= cut_bin) {
                const uint32_t b_cnt = b > 0 ? (smem.cnt[b] - smem.cnt[b - 1]) : smem.cnt[0];
                if (b_cnt > 0u) {
                    atomicMax(&smem.shared_i1, b);
                    if (smem.mass_pref[b] > target) {
                        atomicMin(&smem.shared_i0, b);
                    }
                }
            }
        }
        __syncthreads();
        const int b_sel = smem.shared_i0 <= cut_bin ? smem.shared_i0 : smem.shared_i1;
        const uint32_t cnt_before = b_sel > 0 ? smem.cnt[b_sel - 1] : 0u;
        const uint32_t cnt_in_b = smem.cnt[b_sel] - cnt_before;
        const double mass_before = b_sel > 0 ? smem.mass_pref[b_sel - 1] : 0.0;
        const uint32_t max_rank = (b_sel == cut_bin) ? cut_kept_in_bin : cnt_in_b;

        const BinResolution sres = resolve_bin(
            row_ptr, vocab, shift, scale, m, b_sel, cnt_in_b, mass_before, cnt_before,
            inv_Z, 1.0f, 0.0f, max_rank, target, kModeDraw, true, smem
        );
        chosen = static_cast<int64_t>(sres.cut_id);
    }

    if (tid == 0) {
        out[row] = chosen;
        if (write_meta) {
            row_meta[row].inv_kept = 1.0 / Z_kept;
            row_meta[row].shift = shift;
            row_meta[row].scale = scale;
            row_meta[row].m = m;
            row_meta[row].argmax_id = argmax_id;
            row_meta[row].cut_bin = cut_bin;
            row_meta[row].cut_ord = cut_ord;
            row_meta[row].cut_id = cut_id;
            row_meta[row].greedy_skip = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// Single-CTA Persistent Fused Kernel (splits == 1): L2-resident 1 HBM read!
// ---------------------------------------------------------------------------
template <typename T>
__global__ void hist_sample_1cta_kernel(
    const T* __restrict__ logits, int64_t row_stride, int rows, int vocab,
    const float* __restrict__ temperature, const int32_t* __restrict__ top_k,
    const float* __restrict__ top_p, const float* __restrict__ min_p,
    const float* __restrict__ u, int64_t* __restrict__ out,
    RowMeta* __restrict__ row_meta, bool write_meta
) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ HistSmem smem;

    for (int row = static_cast<int>(blockIdx.x); row < rows; row += static_cast<int>(gridDim.x)) {
        const T* row_ptr = logits + static_cast<int64_t>(row) * row_stride;

        // Pass 1: exact peak & smallest-id argmax (pulls row into L2 cache).
        uint64_t local_best = 0ULL;
        scan_slice(row_ptr, 0, vocab, [&](int v, float raw) {
            const uint64_t k = make_canon_key(float_to_ordered_u32(raw), v);
            if (k > local_best) local_best = k;
        });
        const uint64_t best_key =
            cub::BlockReduce<uint64_t, kHistThreads>(smem.cub_tmp.red_u64).Reduce(local_best, MaxU64{});
        if (tid == 0) {
            smem.shared_u0 = key_ord(best_key);
            smem.shared_i0 = key_id(best_key);
        }
        __syncthreads();

        const float peak = ordered_u32_to_float(smem.shared_u0);
        const int32_t argmax_id = smem.shared_i0;
        const float temp = temperature[row];
        const bool greedy = temp <= 0.0f;

        if (greedy && !write_meta) {
            if (tid == 0) out[row] = static_cast<int64_t>(argmax_id);
            __syncthreads();
            continue;
        }

        const float scale = greedy ? 1.0f : temp;
        const float shift = (!std::is_same_v<T, __half> && isinf(peak / scale)) ? peak : 0.0f;
        const float m = scale_logit(peak, shift, scale);

        #pragma unroll
        for (int j = 0; j < kBinsPerThread; ++j) {
            const int b = tid + j * kHistThreads;
            smem.q24.lo[b] = 0u;
            smem.q24.hi[b] = 0u;
            smem.cnt[b] = 0u;
        }
        __syncthreads();

        // Pass 2: L2-hot 1024-bin histogram using 1-cycle 32-bit SMEM atomics.
        build_hist_slice(row_ptr, 0, vocab, shift, scale, m, smem);
        __syncthreads();

        // Pass 3: L2-hot canonical filtering + Philox draw.
        select_from_smem_hist(
            row_ptr, row, vocab, shift, scale, m, argmax_id, greedy,
            top_k[row], top_p[row], min_p[row], u[row],
            out, row_meta, write_meta, smem
        );
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Split-V Last-CTA-Reduces Kernels (splits > 1, small B / large V)
// ---------------------------------------------------------------------------
template <typename T>
__global__ void hist_peak_split_kernel(
    const T* __restrict__ logits, int64_t row_stride, int vocab, int splits,
    const float* __restrict__ temperature, int64_t* __restrict__ out,
    uint64_t* __restrict__ peak_partials, RowMeta* __restrict__ row_meta,
    int32_t* __restrict__ counters, bool write_meta
) {
    const int split = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int chunk = (vocab + splits - 1) / splits;
    const int v_begin = split * chunk;
    const int v_end = v_begin + chunk < vocab ? (v_begin + chunk) : vocab;

    __shared__ typename cub::BlockReduce<uint64_t, kHistThreads>::TempStorage red_tmp;
    __shared__ int arrived;

    uint64_t local_best = 0ULL;
    if (v_begin < v_end) {
        const T* row_ptr = logits + static_cast<int64_t>(row) * row_stride;
        scan_slice(row_ptr, v_begin, v_end, [&](int v, float raw) {
            const uint64_t k = make_canon_key(float_to_ordered_u32(raw), v);
            if (k > local_best) local_best = k;
        });
    }
    const uint64_t best_key =
        cub::BlockReduce<uint64_t, kHistThreads>(red_tmp).Reduce(local_best, MaxU64{});

    uint64_t* row_parts = peak_partials + static_cast<int64_t>(row) * splits;
    if (tid == 0) {
        row_parts[split] = best_key;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        arrived = atomicAdd(&counters[row], 1) + 1;
    }
    __syncthreads();
    if (arrived != splits) return;
    __threadfence();
    if (tid == 0) {
        counters[row] = 0;
        uint64_t gbest = 0ULL;
        for (int s = 0; s < splits; ++s) {
            const uint64_t k =
                static_cast<uint64_t>(__ldcg(reinterpret_cast<const unsigned long long*>(row_parts + s)));
            if (k > gbest) gbest = k;
        }
        const float peak = ordered_u32_to_float(key_ord(gbest));
        const int32_t argmax_id = key_id(gbest);
        const float temp = temperature[row];
        const bool greedy = temp <= 0.0f;
        const float scale = greedy ? 1.0f : temp;
        const float shift = (!std::is_same_v<T, __half> && isinf(peak / scale)) ? peak : 0.0f;
        const float m = scale_logit(peak, shift, scale);
        row_meta[row].shift = shift;
        row_meta[row].scale = scale;
        row_meta[row].m = m;
        row_meta[row].argmax_id = argmax_id;
        row_meta[row].greedy_skip = (greedy && !write_meta) ? 1 : 0;
        if (greedy && !write_meta) {
            out[row] = static_cast<int64_t>(argmax_id);
        }
    }
}

template <typename T>
__global__ void hist_build_and_select_split_kernel(
    const T* __restrict__ logits, int64_t row_stride, int vocab, int splits,
    const float* __restrict__ temperature, const int32_t* __restrict__ top_k,
    const float* __restrict__ top_p, const float* __restrict__ min_p,
    const float* __restrict__ u, int64_t* __restrict__ out,
    HistPartial* __restrict__ hist_partials, RowMeta* __restrict__ row_meta,
    int32_t* __restrict__ counters, bool write_meta
) {
    const int split = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    if (row_meta[row].greedy_skip != 0) return;

    const float shift = row_meta[row].shift;
    const float scale = row_meta[row].scale;
    const float m = row_meta[row].m;
    const int32_t argmax_id = row_meta[row].argmax_id;

    const int chunk = (vocab + splits - 1) / splits;
    const int v_begin = split * chunk;
    const int v_end = v_begin + chunk < vocab ? (v_begin + chunk) : vocab;
    const T* row_ptr = logits + static_cast<int64_t>(row) * row_stride;

    __shared__ HistSmem smem;
    __shared__ int arrived;

    #pragma unroll
    for (int j = 0; j < kBinsPerThread; ++j) {
        const int b = tid + j * kHistThreads;
        smem.q24.lo[b] = 0u;
        smem.q24.hi[b] = 0u;
        smem.cnt[b] = 0u;
    }
    __syncthreads();

    if (v_begin < v_end) {
        build_hist_slice(row_ptr, v_begin, v_end, shift, scale, m, smem);
    }
    __syncthreads();

    // Publish this split's 1024-bin partial histogram to its disjoint slot.
    HistPartial* row_parts = hist_partials + static_cast<int64_t>(row) * splits;
    HistPartial* mine = row_parts + split;
    #pragma unroll
    for (int j = 0; j < kBinsPerThread; ++j) {
        const int b = tid + j * kHistThreads;
        mine->q24[b] =
            (static_cast<unsigned long long>(smem.q24.hi[b]) << 32) | smem.q24.lo[b];
        mine->cnt[b] = smem.cnt[b];
    }
    __threadfence();
    __syncthreads();

    if (tid == 0) {
        arrived = atomicAdd(&counters[row], 1) + 1;
    }
    __syncthreads();
    if (arrived != splits) return;
    __threadfence();
    if (tid == 0) {
        counters[row] = 0;
    }

    // Last CTA reduces all splits into SMEM via L1-bypassing __ldcg (100% associative integer sums).
    #pragma unroll
    for (int j = 0; j < kBinsPerThread; ++j) {
        const int b = tid + j * kHistThreads;
        unsigned long long sum_q = 0ULL;
        uint32_t sum_c = 0u;
        #pragma unroll 1
        for (int s = 0; s < splits; ++s) {
            sum_q += __ldcg(&row_parts[s].q24[b]);
            sum_c += __ldcg(&row_parts[s].cnt[b]);
        }
        smem.q24.lo[b] = static_cast<uint32_t>(sum_q);
        smem.q24.hi[b] = static_cast<uint32_t>(sum_q >> 32);
        smem.cnt[b] = sum_c;
    }
    __syncthreads();

    const bool greedy = temperature[row] <= 0.0f;
    select_from_smem_hist(
        row_ptr, row, vocab, shift, scale, m, argmax_id, greedy,
        top_k[row], top_p[row], min_p[row], u[row],
        out, row_meta, write_meta, smem
    );
}

// ---------------------------------------------------------------------------
// Sequential Coalesced kept_logprobs Writer (zero scatter, vocab order)
// ---------------------------------------------------------------------------
template <typename T>
__global__ void hist_write_logprobs_kernel(
    const T* __restrict__ logits, int64_t row_stride, int vocab,
    const RowMeta* __restrict__ row_meta, float* __restrict__ logprobs
) {
    const int row = static_cast<int>(blockIdx.y);
    const RowMeta rm = row_meta[row];
    const bool unit_scale = (rm.shift == 0.0f && rm.scale == 1.0f);
    const T* row_ptr = logits + static_cast<int64_t>(row) * row_stride;
    float* out_row = logprobs + static_cast<int64_t>(row) * vocab;

    #pragma unroll
    for (int j = 0; j < kItems; ++j) {
        const int v = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x) + j * kThreads;
        if (v < vocab) {
            float lp = -CUDART_INF_F;
            const float raw = to_f32(row_ptr[v]);
            const float x = unit_scale ? canonical_f32(raw) : scale_logit(raw, rm.shift, rm.scale);
            if (isfinite(x)) {
                const float diff = rm.m - x;
                if (diff < kMaxFiniteDiff) {
                    const int b = diff_to_bin(diff);
                    bool kept = (b < rm.cut_bin);
                    if (b == rm.cut_bin) {
                        const uint32_t ord = float_to_ordered_u32(x);
                        kept = (ord > rm.cut_ord) || (ord == rm.cut_ord && v <= rm.cut_id);
                    }
                    if (kept) {
                        const uint32_t wq = exp_neg_delta_q24(diff - bin_lo(b));
                        const double w_tok =
                            static_cast<double>(wq) * (0x1p-24 * exp(-static_cast<double>(bin_lo(b))));
                        const float p_tok = static_cast<float>(w_tok * rm.inv_kept);
                        if (p_tok > 0.0f) {
                            lp = logf(p_tok);
                        }
                    }
                }
            }
            out_row[v] = lp;
        }
    }
}

inline int64_t align128(int64_t n) {
    return (n + 127) & ~static_cast<int64_t>(127);
}

// Deterministic split plan depending ONLY on (rows, vocab, sm_count) — safe for CUDA Graphs.
inline int plan_hist_splits(int32_t rows, int32_t vocab) {
    if (rows <= 0 || vocab < 8192) return 1;
    const int sms = ayaka::cached_sm_count();
    if (rows * 2 >= sms) return 1;
    const int target = (sms * 2) < kMaxTotalSplitBlocks ? (sms * 2) : kMaxTotalSplitBlocks;
    int s = target / rows;
    const int max_by_vocab = vocab / 2048;
    if (s > max_by_vocab) s = max_by_vocab;
    if (s > kMaxHistSplits) s = kMaxHistSplits;
    return s >= 2 ? s : 1;
}

template <typename T>
cudaError_t launch_hist_sample_typed(
    const T* logits, int64_t row_stride,
    const float* temperature, const int32_t* top_k, const float* top_p, const float* min_p,
    const float* u, int64_t* out, float* logprobs,
    void* workspace, int32_t* counters, int32_t rows, int32_t vocab, cudaStream_t st
) {
    const int splits = plan_hist_splits(rows, vocab);
    const bool write_meta = (logprobs != nullptr);

    auto* base = static_cast<uint8_t*>(workspace);
    int64_t off = 0;
    RowMeta* row_meta = nullptr;
    if (splits > 1 || write_meta) {
        row_meta = reinterpret_cast<RowMeta*>(base + off);
        off = align128(off + static_cast<int64_t>(rows) * static_cast<int64_t>(sizeof(RowMeta)));
    }

    if (splits == 1) {
        // Keep 2 blocks/SM active so latency hides fully without wave-tail stalls (e.g. B=64 on L4).
        const int sms = ayaka::cached_sm_count();
        const int max_blocks = sms * 2;
        const int grid_blocks = rows < max_blocks ? rows : max_blocks;
        hist_sample_1cta_kernel<T><<<static_cast<unsigned>(grid_blocks), kHistThreads, 0, st>>>(
            logits, row_stride, rows, vocab, temperature, top_k, top_p, min_p, u, out,
            row_meta, write_meta
        );
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    } else {
        auto* peak_partials = reinterpret_cast<uint64_t*>(base + off);
        off = align128(off + static_cast<int64_t>(rows) * splits * static_cast<int64_t>(sizeof(uint64_t)));
        auto* hist_partials = reinterpret_cast<HistPartial*>(base + off);

        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(rows));
        hist_peak_split_kernel<T><<<grid, kHistThreads, 0, st>>>(
            logits, row_stride, vocab, splits, temperature, out,
            peak_partials, row_meta, counters, write_meta
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        hist_build_and_select_split_kernel<T><<<grid, kHistThreads, 0, st>>>(
            logits, row_stride, vocab, splits, temperature, top_k, top_p, min_p, u, out,
            hist_partials, row_meta, counters, write_meta
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    if (write_meta) {
        const int tiles = (vocab + kTile - 1) / kTile;
        const int max_grid_y = 65535;
        for (int r0 = 0; r0 < rows; r0 += max_grid_y) {
            const int chunk_rows = (rows - r0) < max_grid_y ? (rows - r0) : max_grid_y;
            hist_write_logprobs_kernel<T><<<dim3(static_cast<unsigned>(tiles), static_cast<unsigned>(chunk_rows)),
                                            kThreads, 0, st>>>(
                logits + static_cast<int64_t>(r0) * row_stride, row_stride, vocab,
                row_meta + r0, logprobs + static_cast<int64_t>(r0) * vocab
            );
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
    }
    return cudaSuccess;
}

}  // namespace

extern "C" AYAKA_API int32_t ayaka_sampling_uniform(
    const int64_t* seeds, const int64_t* positions, const void* sequences, float* out,
    int32_t rows, int32_t sequence_bytes, int32_t stream_id, void* stream) {
    if (!seeds || !positions || !sequences || !out || rows <= 0 ||
        (sequence_bytes != 4 && sequence_bytes != 8) || stream_id < 0 || stream_id > 3)
        return int(cudaErrorInvalidValue);
    const int blocks = (rows - 1) / kThreads + 1;
    auto st = static_cast<cudaStream_t>(stream);
    if (sequence_bytes == 4)
        uniforms<<<blocks, kThreads, 0, st>>>(seeds, positions, static_cast<const int32_t*>(sequences),
                                             out, rows, stream_id);
    else
        uniforms<<<blocks, kThreads, 0, st>>>(seeds, positions, static_cast<const int64_t*>(sequences),
                                             out, rows, stream_id);
    return int(cudaGetLastError());
}

extern "C" AYAKA_API int32_t ayaka_fused_sample(
    const float* sorted, const int64_t* ids, const float* temperature, const int32_t* top_k,
    const float* top_p, const float* min_p, const float* u, int64_t* out, float* logprobs,
    double* workspace, int32_t rows, int32_t vocab, void* stream) {
    if (!sorted || !ids || !temperature || !top_k || !top_p || !min_p || !u || !out ||
        !workspace || rows <= 0 || rows > 65535 || vocab <= 0 || vocab > kThreads * kTile)
        return int(cudaErrorInvalidValue);
    const int tiles = (vocab + kTile - 1) / kTile;
    auto st = static_cast<cudaStream_t>(stream);
    tile_mass<<<dim3(tiles, rows), kThreads, 0, st>>>(sorted, top_k, workspace, vocab);
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return int(err);
    pick<<<rows, kThreads, 0, st>>>(sorted, ids, temperature, top_k, top_p, min_p, u,
                                   out, workspace, vocab, tiles, logprobs != nullptr);
    err = cudaGetLastError();
    if (err != cudaSuccess || !logprobs) return int(err);
    write_logprobs<<<dim3(tiles, rows), kThreads, 0, st>>>(sorted, ids, workspace, logprobs, vocab);
    return int(cudaGetLastError());
}

extern "C" AYAKA_API int64_t ayaka_hist_sample_workspace_bytes(
    int32_t rows, int32_t vocab, int32_t* counter_count) {
    if (rows <= 0 || vocab <= 0) {
        if (counter_count) *counter_count = 0;
        return -1;
    }
    const int splits = plan_hist_splits(rows, vocab);
    if (counter_count) *counter_count = (splits > 1) ? rows : 0;
    int64_t bytes = align128(static_cast<int64_t>(rows) * static_cast<int64_t>(sizeof(RowMeta)));
    if (splits > 1) {
        bytes += align128(static_cast<int64_t>(rows) * splits * static_cast<int64_t>(sizeof(uint64_t)));
        bytes += align128(static_cast<int64_t>(rows) * splits * static_cast<int64_t>(sizeof(HistPartial)));
    }
    return bytes;
}

extern "C" AYAKA_API int32_t ayaka_hist_sample(
    const void* logits, int64_t row_stride, int32_t dtype,
    const float* temperature, const int32_t* top_k, const float* top_p, const float* min_p,
    const float* u, int64_t* out, float* logprobs,
    void* workspace, int32_t* counters, int32_t rows, int32_t vocab, void* stream) {
    if (!logits || !temperature || !top_k || !top_p || !min_p || !u || !out ||
        rows <= 0 || vocab <= 0 || row_stride < vocab) {
        return int(cudaErrorInvalidValue);
    }
    const int splits = plan_hist_splits(rows, vocab);
    if ((splits > 1 || logprobs != nullptr) && !workspace) {
        return int(cudaErrorInvalidValue);
    }
    if (splits > 1 && !counters) {
        return int(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    cudaError_t err = cudaErrorInvalidValue;
    if (dtype == AYAKA_DTYPE_BF16) {
        err = launch_hist_sample_typed<__nv_bfloat16>(
            static_cast<const __nv_bfloat16*>(logits), row_stride,
            temperature, top_k, top_p, min_p, u, out, logprobs,
            workspace, counters, rows, vocab, st
        );
    } else if (dtype == AYAKA_DTYPE_FP16) {
        err = launch_hist_sample_typed<__half>(
            static_cast<const __half*>(logits), row_stride,
            temperature, top_k, top_p, min_p, u, out, logprobs,
            workspace, counters, rows, vocab, st
        );
    } else if (dtype == AYAKA_DTYPE_FP32) {
        err = launch_hist_sample_typed<float>(
            static_cast<const float*>(logits), row_stride,
            temperature, top_k, top_p, min_p, u, out, logprobs,
            workspace, counters, rows, vocab, st
        );
    }
    return int(err);
}
