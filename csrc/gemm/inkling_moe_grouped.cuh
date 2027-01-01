#pragma once
/*
 * Grouped Inkling 2 MoE (BF16, SM80+): the routes of one expert share one read of its weights.
 *
 * The caller sorts the routes by expert and cuts them into items: item i is the sorted positions
 * [item_starts[i], item_starts[i + 1]), all of one expert and at most kItemRoutes of them. The number of
 * items a step needs is known only on the device, so the grid has a fixed upper bound and items that start at
 * num_routes are empty. Nothing is read back to the host and the launch can be captured in a CUDA graph.
 *
 *   gate_up  x[tok]        -> act[position]      16 routes x 64 weight rows per block, m16n8k16
 *   down     act[position] -> parts[route]       the same, in FP32 and in the caller's route order
 *   reduce   parts, route weights -> out[tok]    j = 0 .. top_k - 1, the order of the per-route kernel
 *
 * A stored weight times its block scale has at most 6 significant bits, so BF16 holds it exactly and the only
 * difference from the per-route kernels is the order of the FP32 sums.
 *
 * Activations, weights and scales are fetched with cp.async one stage of columns ahead. A stage reads at least
 * 64 consecutive bytes of every weight row: reading 16 or 32 at a time reaches half of the memory bandwidth.
 *
 * A Weights policy describes how 32 consecutive columns are stored (kWeightBytes, kScaleBytes), how many columns
 * a stage has (kStageCols, a multiple of 128) and decodes them:
 * `pair(weights, scales, half, at)` returns the BF16 pair `at` (0..7) of 16-element half `half` (0 or 1).
 *
 * The experts of a layer are stacked in one tensor, or, behind `Slotted`, wherever a table says: experts that are
 * paged or placed lie in the slots of a cache. Such a step may need more experts than there are slots. It then
 * launches gate_up and down once for the items of every batch of experts, and reduce after the last batch.
 */

#include <math.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "packed_gemm.cuh"

namespace ayaka::inkling_grouped {

using namespace ayaka::packed;

constexpr int kItemRoutes = 16;
constexpr int kBlockRows = 64;
constexpr int kBlockThreads = 128;

template <typename Weights>
struct Stage {
    __nv_bfloat16 x[kItemRoutes][Weights::kStageCols + 8];
    uint8_t weights[kBlockRows][Weights::kStageCols / 32 * Weights::kWeightBytes];
    uint8_t scales[kBlockRows][Weights::kStageCols / 32 * Weights::kScaleBytes];
};

template <int BYTES>
__device__ __forceinline__ void cp_async_ca_small(void* smem_ptr, const void* gmem_ptr) {
    static_assert(BYTES == 4 || BYTES == 8, "cp.async copies 4, 8 or 16 bytes");
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" :: "r"(dst), "l"(gmem_ptr), "n"(BYTES) : "memory");
}

__device__ __forceinline__ float grouped_swiglu(float g, float u, float gate_cap, float up_cap) {
    const float cg = tanhf(g / gate_cap) * gate_cap;
    const float cu = tanhf(u / up_cap) * up_cap;
    const float sig = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g)));
    return cg * sig * cu;
}

// Weights that lie where the row of an item in `table` says.
template <typename Weights>
struct Slotted : Weights {
    const uint8_t* const* table;  // [items, 4]: weights and scales of gate_up, weights and scales of down
    int32_t column;               // 0 for gate_up, 2 for down

    __device__ __forceinline__ void select(int32_t e, int32_t, int32_t item) {
        const uint8_t* const* row = table + static_cast<int64_t>(item) * 4 + column;
        Weights::place(e, row[0], row[1]);
    }
};

template <typename Weights, typename Src>
__device__ __forceinline__ void fetch(
    const Weights& weights, const Src& src, Stage<Weights>& stage, int32_t row_base, int32_t num_rows, int32_t cols, int32_t k
) {
    constexpr int kXVecs = Weights::kStageCols / 8;
    constexpr int kWeightVecs = Weights::kStageCols / 32 * Weights::kWeightBytes / 16;
    constexpr int kScaleVecs = Weights::kStageCols / 128;
    constexpr int kScaleVecBytes = 4 * Weights::kScaleBytes;
    const int32_t here = min(Weights::kStageCols, cols - k);

    for (int at = threadIdx.x; at < kItemRoutes * kXVecs; at += kBlockThreads) {
        const int col = (at % kXVecs) * 8;
        if (col < here) {
            const __nv_bfloat16* row = src(at / kXVecs);
            cp_async_ca_16(&stage.x[at / kXVecs][col], (row != nullptr ? row : src(0)) + k + col, row != nullptr);
        }
    }
    for (int at = threadIdx.x; at < kBlockRows * kWeightVecs; at += kBlockThreads) {
        const int32_t row = row_base + at / kWeightVecs;
        const int byte = (at % kWeightVecs) * 16;
        if (row < num_rows && byte < here / 32 * Weights::kWeightBytes) {
            cp_async_ca_16(
                &stage.weights[at / kWeightVecs][byte],
                weights.weight_row(row) + static_cast<int64_t>(k / 32) * Weights::kWeightBytes + byte, true
            );
        }
    }
    for (int at = threadIdx.x; at < kBlockRows * kScaleVecs; at += kBlockThreads) {
        const int32_t row = row_base + at / kScaleVecs;
        const int byte = (at % kScaleVecs) * kScaleVecBytes;
        if (row < num_rows && byte < here / 32 * Weights::kScaleBytes) {
            cp_async_ca_small<kScaleVecBytes>(
                &stage.scales[at / kScaleVecs][byte],
                weights.scale_row(row) + static_cast<int64_t>(k / 32) * Weights::kScaleBytes + byte
            );
        }
    }
    cp_async_commit();
}

// d = rows[0..15] @ weights[row_base .. row_base + 63]^T; `src(r)` is the BF16 row of position r or null.
// Each thread ends with positions g and g + 8 of columns ni * 8 + t and ni * 8 + t + 1 of its warp.
template <typename Weights, typename Src>
__device__ __forceinline__ void product_16x64(
    const Weights& weights,
    const Src& src,
    Stage<Weights> (&smem)[2],
    int32_t row_base,
    int32_t num_rows,
    int32_t cols,
    float (&d)[2][4]
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    fetch(weights, src, smem[0], row_base, num_rows, cols, 0);
    int now = 0;
    for (int32_t k = 0; k < cols; k += Weights::kStageCols) {
        cp_async_wait<0>();
        __syncthreads();
        if (k + Weights::kStageCols < cols) {
            fetch(weights, src, smem[now ^ 1], row_base, num_rows, cols, k + Weights::kStageCols);
        }
        const Stage<Weights>& stage = smem[now];
        const int steps = min(Weights::kStageCols, cols - k) / 32;
        for (int step = 0; step < steps; ++step) {
            uint32_t a[2][4];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int at = step * 32 + half * 16 + t * 2;
                a[half][0] = *reinterpret_cast<const uint32_t*>(&stage.x[g][at]);
                a[half][1] = *reinterpret_cast<const uint32_t*>(&stage.x[g + 8][at]);
                a[half][2] = *reinterpret_cast<const uint32_t*>(&stage.x[g][at + 8]);
                a[half][3] = *reinterpret_cast<const uint32_t*>(&stage.x[g + 8][at + 8]);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int loc = warp * 16 + ni * 8 + g;
                if (row_base + loc - g >= num_rows) {
                    continue;  // the whole warp skips a tile behind the last row: rows come in eights
                }
                const uint8_t* w = stage.weights[loc] + step * Weights::kWeightBytes;
                const uint8_t* sc = stage.scales[loc] + step * Weights::kScaleBytes;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    mma_m16n8k16<__nv_bfloat16>(
                        d[ni][0], d[ni][1], d[ni][2], d[ni][3],
                        a[half][0], a[half][1], a[half][2], a[half][3],
                        Weights::pair(w, sc, half, t), Weights::pair(w, sc, half, t + 4)
                    );
                }
            }
        }
        now ^= 1;
        // The stage just read is filled again by the next fetch, after the barrier above.
    }
}

template <typename Weights>
__global__ void gate_up_kernel(
    const __nv_bfloat16* __restrict__ x,
    Weights weights,
    const int32_t* __restrict__ sorted_experts,
    const int32_t* __restrict__ order,
    const int32_t* __restrict__ item_starts,
    __nv_bfloat16* __restrict__ act,
    int32_t num_routes,
    int32_t top_k,
    int32_t hidden,
    int32_t inner,
    float gate_cap,
    float up_cap
) {
    const int32_t first = item_starts[blockIdx.y];
    if (first >= num_routes) {
        return;
    }
    const int32_t count = item_starts[blockIdx.y + 1] - first;
    __shared__ __align__(16) Stage<Weights> smem[2];
    weights.select(sorted_experts[first], 2 * inner, blockIdx.y);

    const auto src = [&](int r) -> const __nv_bfloat16* {
        return r < count ? x + static_cast<int64_t>(order[first + r] / top_k) * hidden : nullptr;
    };
    const int32_t row_base = blockIdx.x * kBlockRows;
    float d[2][4] = {};
    product_16x64(weights, src, smem, row_base, 2 * inner, hidden, d);

    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const float outer = weights.outer();
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        // Rows are interleaved: the even column of a thread is a gate, the odd one its up.
        const int32_t unit = (row_base + (threadIdx.x >> 5) * 16 + ni * 8) / 2 + (lane & 3);
        if (unit >= inner) {
            continue;
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = g + half * 8;
            if (r < count) {
                act[static_cast<int64_t>(first + r) * inner + unit] = __float2bfloat16(grouped_swiglu(
                    d[ni][2 * half] * outer, d[ni][2 * half + 1] * outer, gate_cap, up_cap
                ));
            }
        }
    }
}

template <typename Weights>
__global__ void down_kernel(
    const __nv_bfloat16* __restrict__ act,
    Weights weights,
    const int32_t* __restrict__ sorted_experts,
    const int32_t* __restrict__ order,
    const int32_t* __restrict__ item_starts,
    float* __restrict__ parts,
    int32_t num_routes,
    int32_t hidden,
    int32_t inner
) {
    const int32_t first = item_starts[blockIdx.y];
    if (first >= num_routes) {
        return;
    }
    const int32_t count = item_starts[blockIdx.y + 1] - first;
    __shared__ __align__(16) Stage<Weights> smem[2];
    weights.select(sorted_experts[first], hidden, blockIdx.y);

    const auto src = [&](int r) -> const __nv_bfloat16* {
        return r < count ? act + static_cast<int64_t>(first + r) * inner : nullptr;
    };
    const int32_t row_base = blockIdx.x * kBlockRows;
    float d[2][4] = {};
    product_16x64(weights, src, smem, row_base, hidden, inner, d);

    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const float outer = weights.outer();
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = g + half * 8;
        if (r >= count) {
            continue;
        }
        float* out = parts + static_cast<int64_t>(order[first + r]) * hidden;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int32_t c = row_base + (threadIdx.x >> 5) * 16 + ni * 8 + (lane & 3) * 2;
            if (c < hidden) {
                out[c] = d[ni][2 * half] * outer;
                out[c + 1] = d[ni][2 * half + 1] * outer;
            }
        }
    }
}

static __global__ void reduce_kernel(
    const float* __restrict__ parts,
    const float* __restrict__ route_weights,
    __nv_bfloat16* __restrict__ out,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden
) {
    const int32_t tok = blockIdx.x;
    const int32_t c = blockIdx.y * blockDim.x + threadIdx.x;
    if (tok >= num_tokens || c >= hidden) {
        return;
    }
    float total = 0.0f;
    for (int32_t j = 0; j < top_k; ++j) {
        const int64_t route = static_cast<int64_t>(tok) * top_k + j;
        total = fmaf(parts[route * hidden + c], route_weights[route], total);
    }
    out[static_cast<int64_t>(tok) * hidden + c] = __float2bfloat16(total);
}

struct Launch {
    const void* x;
    const int32_t* sorted_experts;
    const int32_t* order;
    const int32_t* item_starts;
    const float* route_weights;
    void* act;
    float* parts;
    void* out;
    int32_t num_tokens;
    int32_t top_k;
    int32_t hidden;
    int32_t inner;
    int32_t num_items;
    float gate_cap;
    float up_cap;
};

// 0 when the arguments fit the kernels; -1 otherwise. Rows of 128 columns keep the scales on cp.async boundaries;
// the other bounds keep every index and grid in range. Without `out`, a launch leaves out the reduction.
inline int32_t check(const Launch& a, bool needs_out = true) {
    const auto aligned = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    if (!a.x || !a.sorted_experts || !a.order || !a.item_starts || !a.route_weights || !a.act || !a.parts ||
        (needs_out && !a.out) || a.num_tokens <= 0 || a.top_k <= 0 || a.hidden <= 0 || a.inner <= 0 || a.num_items <= 0) {
        return -1;
    }
    if (a.hidden % 128 != 0 || a.inner % 128 != 0 || !aligned(a.x) || !aligned(a.act)) {
        return -1;
    }
    const int64_t routes = static_cast<int64_t>(a.num_tokens) * a.top_k;
    return routes <= 65535 && a.num_items <= 65535 ? 0 : -1;
}

template <typename GateUp, typename Down>
int32_t launch(const Launch& a, GateUp gate_up, Down down, cudaStream_t st) {
    const int32_t routes = a.num_tokens * a.top_k;
    const auto* x = static_cast<const __nv_bfloat16*>(a.x);
    auto* act = static_cast<__nv_bfloat16*>(a.act);
    const dim3 gu_grid((2 * a.inner + kBlockRows - 1) / kBlockRows, a.num_items);
    const dim3 dn_grid((a.hidden + kBlockRows - 1) / kBlockRows, a.num_items);
    gate_up_kernel<GateUp><<<gu_grid, kBlockThreads, 0, st>>>(
        x, gate_up, a.sorted_experts, a.order, a.item_starts, act,
        routes, a.top_k, a.hidden, a.inner, a.gate_cap, a.up_cap
    );
    down_kernel<Down><<<dn_grid, kBlockThreads, 0, st>>>(
        act, down, a.sorted_experts, a.order, a.item_starts, a.parts, routes, a.hidden, a.inner
    );
    if (a.out != nullptr) {
        reduce_kernel<<<dim3(a.num_tokens, (a.hidden + 255) / 256), 256, 0, st>>>(
            a.parts, a.route_weights, static_cast<__nv_bfloat16*>(a.out), a.num_tokens, a.top_k, a.hidden
        );
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // namespace ayaka::inkling_grouped
