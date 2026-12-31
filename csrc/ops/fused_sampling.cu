// Ayaka's adaptation of the kernel-ops fused sampler's ordered segment scan.
// Stable sorting supplies canonical ranks instead of physical token indices. Launch
// boundaries publish tile totals, so a graph needs no cooperative grid or spin barrier.
// A single external uniform selects from the filtered prefix, including for top-k.
// Unlike the original Q40 path, keep nonzero fp32 weights below half a Q40 unit.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>

#include "ayaka_kernels.h"

namespace {
constexpr int kThreads = 256;
constexpr int kItems = 4;
constexpr int kTile = kThreads * kItems;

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

// Sum fp32 weights in double so low-mass tails survive, even at large vocabulary.
// No materialized probability, rank, mask or CDF arrays. The scan below revisits
// at most two tiles, regardless of how many tokens survive the filters.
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

// Each thread owns four consecutive ranks. Top-p includes the crossing
// token (>=) while the draw needs the first strictly greater prefix (>).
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

    // Both filters keep prefixes. Test min-p against the original top-k softmax,
    // so intersecting the prefixes implements top-p followed by min-p.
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
    // The first rejected min-p token may start the tile.
    if (t == 0 && last < tail * kTile) kept = cumulative[tail];
    if (last >= base && last < base + kItems) kept = prefix[last - base];
    __syncthreads();

    // Compare in the original mass units. Rounding the prefix to fp32 can
    // turn a strict crossing into equality with the 24-bit uniform.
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
