/*
 * The small operations around the products of an Inkling 2 layer, one kernel each.
 *
 * An eager step launches about 290 kernels per layer run. The products and the expert kernels are a few of
 * them; the rest are elementwise steps of norms, clips, gates, short convolutions and residual attention, which
 * cost the CPU more to launch than the GPU to run. Each function here replaces one such group:
 *
 *   residual_attention   blocks [N, H], queries [Q, H]        -> [Q, N, H] FP32
 *   rms_norm             one or two [N, H], optional gain [H] -> [N, parts * H], rounded to the compute dtype
 *   gate_merge           [N, R], [H, R] x 2, two [N, H]       -> [N, H] FP32
 *   short_conv           [N, C], taps, state [slots, C', K-1] -> [N, C], and advances the state
 *   head_vectors         [N, heads, D]                        -> the same, scaled and clipped, or normalized
 *   sigmoid_product      [N, W] x 2                           -> a * sigmoid(b)
 *
 * They compute in FP32 on inputs of the compute dtype and round where ayaka/models/_inkling_layers.py rounds, so
 * they differ from it only in the order of the FP32 sums. Shapes come from the caller and nothing is read back, so
 * every launch can be captured in a CUDA graph.
 */

#include <math.h>
#include <stdint.h>

#include <type_traits>

#include "ayaka_dtype.cuh"

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxBlocks = AYAKA_INKLING_MAX_BLOCKS;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }

struct BlockList {
    const void* data[kMaxBlocks];
    int32_t dtype[kMaxBlocks];
};

// =========================================================================
// 1. Residual attention: one thread block per row
// =========================================================================

template <int Q>
__global__ void residual_attention_kernel(
    BlockList blocks,
    const float* __restrict__ query,
    float* __restrict__ out,
    int32_t num_blocks,
    int32_t num_rows,
    int32_t hidden,
    float eps,
    float scale
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * hidden;
    const int32_t t = threadIdx.x;
    // Per block: the sum of squares, then the product with each query.
    __shared__ float parts[kWarps][kMaxBlocks][1 + Q];
    __shared__ float mix[Q][kMaxBlocks];

    for (int32_t b = 0; b < num_blocks; ++b) {
        float sums[1 + Q] = {};
        for (int32_t h = t; h < hidden; h += kThreads) {
            const float v = ayaka::load_as_f32(blocks.data[b], row + h, blocks.dtype[b]);
            sums[0] = fmaf(v, v, sums[0]);
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                sums[1 + q] = fmaf(v, query[q * hidden + h], sums[1 + q]);
            }
        }
#pragma unroll
        for (int i = 0; i <= Q; ++i) {
            const float s = warp_sum(sums[i]);
            if ((t & 31) == 0) {
                parts[t >> 5][b][i] = s;
            }
        }
    }
    __syncthreads();

    if (t < Q) {
        float inverse[kMaxBlocks];
        float top = -INFINITY;
        for (int32_t b = 0; b < num_blocks; ++b) {
            float squares = 0.0f;
            float dot = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                squares += parts[w][b][0];
                dot += parts[w][b][1 + t];
            }
            inverse[b] = 1.0f / sqrtf(squares / static_cast<float>(hidden) + eps);
            const float logit = dot * inverse[b] * scale;
            mix[t][b] = logit;
            top = fmaxf(top, logit);
        }
        float total = 0.0f;
        for (int32_t b = 0; b < num_blocks; ++b) {
            mix[t][b] = expf(mix[t][b] - top);
            total += mix[t][b];
        }
        for (int32_t b = 0; b < num_blocks; ++b) {
            mix[t][b] = mix[t][b] / total * inverse[b];
        }
    }
    __syncthreads();

    for (int32_t h = t; h < hidden; h += kThreads) {
        float sums[Q] = {};
        for (int32_t b = 0; b < num_blocks; ++b) {
            const float v = ayaka::load_as_f32(blocks.data[b], row + h, blocks.dtype[b]);
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                sums[q] = fmaf(mix[q][b], v, sums[q]);
            }
        }
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            out[static_cast<int64_t>(q) * num_rows * hidden + row + h] = sums[q];
        }
    }
}

// =========================================================================
// 2. RMS norm of one input, or of two side by side
// =========================================================================

template <typename T>
__global__ void rms_norm_kernel(
    const void* first,
    const void* second,
    const T* __restrict__ gain,
    T* __restrict__ out,
    int32_t parts,
    int32_t hidden,
    float eps,
    int32_t first_dtype,
    int32_t second_dtype
) {
    const void* x = blockIdx.y == 0 ? first : second;
    const int32_t dtype = blockIdx.y == 0 ? first_dtype : second_dtype;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * hidden;
    const int32_t t = threadIdx.x;
    __shared__ float squares[kWarps];

    float sum = 0.0f;
    for (int32_t h = t; h < hidden; h += kThreads) {
        const float v = ayaka::load_as_f32(x, row + h, dtype);
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum(sum);
    if ((t & 31) == 0) {
        squares[t >> 5] = sum;
    }
    __syncthreads();
    sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        sum += squares[w];
    }
    const float inverse = 1.0f / sqrtf(sum / static_cast<float>(hidden) + eps);
    T* target = out + row * parts + static_cast<int64_t>(blockIdx.y) * hidden;
    for (int32_t h = t; h < hidden; h += kThreads) {
        float v = ayaka::load_as_f32(x, row + h, dtype) * inverse;
        if (gain != nullptr) {
            v *= ayaka::to_float<T>(gain[h]);
        }
        target[h] = ayaka::from_float<T>(v);
    }
}

// =========================================================================
// 3. Message gate: (1 - tanh(forget @ h)) * x + tanh(gain @ h) * message
// =========================================================================

constexpr int kGateRows = 16;  // rows of a step per thread block
constexpr int kGateOuts = 16;  // outputs per thread block; their weights stay in L1 for every row

constexpr int kWide = 4;       // elements per load when the rows are aligned for it

__device__ __forceinline__ void load_wide(const __nv_bfloat16* p, float (&v)[kWide]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 low = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 high = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    v[0] = low.x; v[1] = low.y; v[2] = high.x; v[3] = high.y;
}

__device__ __forceinline__ void load_wide(const float* p, float (&v)[kWide]) {
    const float4 u = *reinterpret_cast<const float4*>(p);
    v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
}

template <typename T, bool WIDE>
__global__ void gate_merge_kernel(
    const T* __restrict__ low,
    const T* __restrict__ forget,
    const T* __restrict__ gain,
    const float* __restrict__ x,
    const float* __restrict__ message,
    float* __restrict__ out,
    int32_t num_rows,
    int32_t hidden,
    int32_t rank
) {
    const int32_t h = blockIdx.x * kGateOuts + (threadIdx.x & (kGateOuts - 1));
    const int32_t n = blockIdx.y * kGateRows + threadIdx.x / kGateOuts;
    if (h >= hidden || n >= num_rows) {
        return;
    }
    const T* hidden_row = low + static_cast<int64_t>(n) * rank;
    const T* forget_row = forget + static_cast<int64_t>(h) * rank;
    const T* gain_row = gain + static_cast<int64_t>(h) * rank;
    float f = 0.0f;
    float g = 0.0f;
    int32_t r = 0;
    if constexpr (WIDE) {
        for (; r + kWide <= rank; r += kWide) {
            float v[kWide], a[kWide], b[kWide];
            load_wide(hidden_row + r, v);
            load_wide(forget_row + r, a);
            load_wide(gain_row + r, b);
#pragma unroll
            for (int i = 0; i < kWide; ++i) {
                f = fmaf(v[i], a[i], f);
                g = fmaf(v[i], b[i], g);
            }
        }
    }
    for (; r < rank; ++r) {
        const float v = ayaka::to_float<T>(hidden_row[r]);
        f = fmaf(v, ayaka::to_float<T>(forget_row[r]), f);
        g = fmaf(v, ayaka::to_float<T>(gain_row[r]), g);
    }
    const int64_t at = static_cast<int64_t>(n) * hidden + h;
    out[at] = (1.0f - tanhf(f)) * x[at] + tanhf(g) * message[at];
}

// =========================================================================
// 4. Short causal convolution: a thread walks the rows of one request in one channel
// =========================================================================

template <typename T, int K>
__global__ void short_conv_kernel(
    const T* __restrict__ x,
    const T* __restrict__ taps,
    const T* __restrict__ dynamic,
    T* __restrict__ state,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ bounds,
    T* __restrict__ out,
    int32_t channels,
    int32_t state_channels,
    int32_t first_channel,
    int32_t heads,
    float factor
) {
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t request = blockIdx.y;
    const int32_t begin = bounds != nullptr ? bounds[request] : request;
    const int32_t end = bounds != nullptr ? bounds[request + 1] : request + 1;
    if (c >= channels || begin >= end) {
        return;
    }
    T* past = state +
        (static_cast<int64_t>(slots[request]) * state_channels + first_channel + c) * (K - 1);
    T raw[K];        // the inputs under the taps, oldest first
    float fixed[K];  // the taps every row shares, oldest first
#pragma unroll
    for (int k = 0; k < K - 1; ++k) {
        raw[k] = past[k];
    }
#pragma unroll
    for (int k = 0; k < K; ++k) {
        // The static form stores [C, K], oldest first; the dynamic one [K, C], the current token first.
        const int64_t at = dynamic == nullptr ? static_cast<int64_t>(c) * K + k
                                              : static_cast<int64_t>(K - 1 - k) * channels + c;
        fixed[k] = ayaka::to_float<T>(taps[at]);
    }
    const int32_t head = dynamic == nullptr ? 0 : c / (channels / heads);
    for (int32_t n = begin; n < end; ++n) {
        const int64_t at = static_cast<int64_t>(n) * channels + c;
        raw[K - 1] = x[at];
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            float tap = fixed[k];
            if (dynamic != nullptr) {
                tap += ayaka::to_float<T>(dynamic[(static_cast<int64_t>(n) * heads + head) * K + K - 1 - k]);
            }
            sum = fmaf(ayaka::to_float<T>(raw[k]), tap, sum);
        }
        out[at] = ayaka::from_float<T>((sum + ayaka::to_float<T>(raw[K - 1])) * factor);
#pragma unroll
        for (int k = 0; k < K - 1; ++k) {
            raw[k] = raw[k + 1];
        }
    }
#pragma unroll
    for (int k = 0; k < K - 1; ++k) {
        past[k] = raw[k];
    }
}

// =========================================================================
// 5. Vectors of one head: gain and L2 clip, or RMS norm; a warp takes one vector
// =========================================================================

template <typename T, bool CLIP>
__global__ void head_vectors_kernel(
    const T* __restrict__ x,
    const T* __restrict__ gain,
    const int64_t* __restrict__ positions,
    T* __restrict__ out,
    int32_t num_vectors,
    int32_t heads,
    int32_t dim,
    float limit,
    float growth_floor,
    float growth_alpha
) {
    const int32_t vector = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int32_t lane = threadIdx.x & 31;
    if (vector >= num_vectors) {
        return;
    }
    const T* row = x + static_cast<int64_t>(vector) * dim;
    const T* gain_row = gain != nullptr ? gain + static_cast<int64_t>(vector % heads) * dim : nullptr;
    float squares = 0.0f;
    for (int32_t d = lane; d < dim; d += 32) {
        float v = ayaka::to_float<T>(row[d]);
        if (gain_row != nullptr) {
            v *= ayaka::to_float<T>(gain_row[d]);
        }
        squares = fmaf(v, v, squares);
    }
    squares = warp_sum(squares);
    // CLIP: `limit` is the longest norm. Otherwise it is the epsilon of an RMS norm.
    const float factor = CLIP ? fminf(limit / (sqrtf(squares) + 1e-6f), 1.0f)
                              : 1.0f / sqrtf(squares / static_cast<float>(dim) + limit);
    float growth = 1.0f;
    if (positions != nullptr) {
        const float ratio = static_cast<float>(positions[vector / heads] + 1) / growth_floor;
        growth = 1.0f + growth_alpha * logf(fmaxf(ratio, 1.0f));
    }
    T* target = out + static_cast<int64_t>(vector) * dim;
    for (int32_t d = lane; d < dim; d += 32) {
        float v = ayaka::to_float<T>(row[d]);
        if (gain_row != nullptr) {
            v *= ayaka::to_float<T>(gain_row[d]);
        }
        const T kept = ayaka::from_float<T>(v * factor);
        // The growth applies to the rounded vector, as in the reference.
        target[d] = positions != nullptr ? ayaka::from_float<T>(ayaka::to_float<T>(kept) * growth) : kept;
    }
}

// =========================================================================
// 6. a * sigmoid(b)
// =========================================================================

template <typename T>
__global__ void sigmoid_product_kernel(
    const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ out, int64_t count
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        out[i] = ayaka::from_float<T>(ayaka::to_float<T>(a[i]) * sigmoid(ayaka::to_float<T>(b[i])));
    }
}

int32_t status() { return cudaGetLastError() == cudaSuccess ? 0 : -3; }

uint32_t blocks_for(int64_t items, int64_t per_block) {
    return static_cast<uint32_t>((items + per_block - 1) / per_block);
}

template <typename T, int K>
void launch_short_conv(
    const void* x, const void* taps, const void* dynamic, void* state, const int32_t* slots, const int32_t* bounds,
    void* out, int32_t num_requests, int32_t channels, int32_t state_channels, int32_t first_channel, int32_t heads,
    float factor, cudaStream_t st
) {
    short_conv_kernel<T, K><<<dim3(blocks_for(channels, kThreads), num_requests), kThreads, 0, st>>>(
        static_cast<const T*>(x), static_cast<const T*>(taps), static_cast<const T*>(dynamic),
        static_cast<T*>(state), slots, bounds, static_cast<T*>(out), channels, state_channels, first_channel,
        heads, factor
    );
}

template <typename T>
int32_t dispatch_short_conv(
    const void* x, const void* taps, const void* dynamic, void* state, const int32_t* slots, const int32_t* bounds,
    void* out, int32_t num_requests, int32_t channels, int32_t state_channels, int32_t first_channel, int32_t heads,
    int32_t num_taps, float factor, cudaStream_t st
) {
    const auto launch = [&](auto k) {
        launch_short_conv<T, decltype(k)::value>(
            x, taps, dynamic, state, slots, bounds, out, num_requests, channels, state_channels, first_channel,
            heads, factor, st
        );
    };
    switch (num_taps) {
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        default: return -2;
    }
    return status();
}

bool compute_dtype(int32_t dtype) { return dtype == AYAKA_DTYPE_BF16 || dtype == AYAKA_DTYPE_FP32; }

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_inkling_residual_attention(
    const void* const* blocks,
    const int32_t* block_dtypes,
    const float* query,
    float* out,
    int32_t num_blocks,
    int32_t num_queries,
    int32_t num_rows,
    int32_t hidden,
    float eps,
    void* stream
) {
    if (!blocks || !block_dtypes || !query || !out || num_blocks <= 0 || num_blocks > kMaxBlocks ||
        num_rows <= 0 || hidden <= 0) {
        return -1;
    }
    BlockList list{};
    for (int32_t b = 0; b < num_blocks; ++b) {
        if (!blocks[b] || !compute_dtype(block_dtypes[b])) {
            return -1;
        }
        list.data[b] = blocks[b];
        list.dtype[b] = block_dtypes[b];
    }
    const auto st = static_cast<cudaStream_t>(stream);
    const float scale = 1.0f / sqrtf(static_cast<float>(hidden));
    switch (num_queries) {
        case 1:
            residual_attention_kernel<1><<<num_rows, kThreads, 0, st>>>(
                list, query, out, num_blocks, num_rows, hidden, eps, scale);
            break;
        case 3:
            residual_attention_kernel<3><<<num_rows, kThreads, 0, st>>>(
                list, query, out, num_blocks, num_rows, hidden, eps, scale);
            break;
        case 4:
            residual_attention_kernel<4><<<num_rows, kThreads, 0, st>>>(
                list, query, out, num_blocks, num_rows, hidden, eps, scale);
            break;
        default:
            return -2;
    }
    return status();
}

AYAKA_API int32_t ayaka_inkling_rms_norm(
    const void* first,
    const void* second,
    const void* gain,
    void* out,
    int32_t num_rows,
    int32_t hidden,
    float eps,
    int32_t first_dtype,
    int32_t second_dtype,
    int32_t out_dtype,
    void* stream
) {
    if (!first || !out || num_rows <= 0 || hidden <= 0 || !compute_dtype(first_dtype) ||
        (second && !compute_dtype(second_dtype)) || !compute_dtype(out_dtype)) {
        return -1;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    const int32_t parts = second ? 2 : 1;
    const dim3 grid(num_rows, parts);
    if (out_dtype == AYAKA_DTYPE_BF16) {
        rms_norm_kernel<__nv_bfloat16><<<grid, kThreads, 0, st>>>(
            first, second, static_cast<const __nv_bfloat16*>(gain), static_cast<__nv_bfloat16*>(out), parts, hidden,
            eps, first_dtype, second_dtype);
    } else {
        rms_norm_kernel<float><<<grid, kThreads, 0, st>>>(
            first, second, static_cast<const float*>(gain), static_cast<float*>(out), parts, hidden, eps,
            first_dtype, second_dtype);
    }
    return status();
}

AYAKA_API int32_t ayaka_inkling_gate_merge(
    const void* low,
    const void* forget,
    const void* gain,
    const float* x,
    const float* message,
    float* out,
    int32_t num_rows,
    int32_t hidden,
    int32_t rank,
    int32_t dtype,
    void* stream
) {
    if (!low || !forget || !gain || !x || !message || !out || num_rows <= 0 || hidden <= 0 || rank <= 0 ||
        !compute_dtype(dtype) || blocks_for(num_rows, kGateRows) > 65535) {
        return -1;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    const dim3 grid(blocks_for(hidden, kGateOuts), blocks_for(num_rows, kGateRows));
    const auto launch = [&](auto zero) {
        using T = decltype(zero);
        const uintptr_t mask = kWide * sizeof(T) - 1;
        const auto aligned = [&](const void* p) { return (reinterpret_cast<uintptr_t>(p) & mask) == 0; };
        const auto* l = static_cast<const T*>(low);
        const auto* fw = static_cast<const T*>(forget);
        const auto* gw = static_cast<const T*>(gain);
        if (rank % kWide == 0 && aligned(l) && aligned(fw) && aligned(gw)) {
            gate_merge_kernel<T, true><<<grid, kGateRows * kGateOuts, 0, st>>>(
                l, fw, gw, x, message, out, num_rows, hidden, rank);
        } else {
            gate_merge_kernel<T, false><<<grid, kGateRows * kGateOuts, 0, st>>>(
                l, fw, gw, x, message, out, num_rows, hidden, rank);
        }
    };
    if (dtype == AYAKA_DTYPE_BF16) {
        launch(__nv_bfloat16{});
    } else {
        launch(float{});
    }
    return status();
}

AYAKA_API int32_t ayaka_inkling_short_conv(
    const void* x,
    const void* taps,
    const void* dynamic_taps,
    void* state,
    const int32_t* slots,
    const int32_t* row_bounds,
    void* out,
    int32_t num_requests,
    int32_t channels,
    int32_t state_channels,
    int32_t first_channel,
    int32_t heads,
    int32_t num_taps,
    float factor,
    int32_t dtype,
    void* stream
) {
    if (!x || !taps || !state || !slots || !out || num_requests <= 0 || num_requests > 65535 || channels <= 0 ||
        first_channel < 0 || first_channel + channels > state_channels || !compute_dtype(dtype) ||
        (dynamic_taps && (heads <= 0 || channels % heads != 0))) {
        return -1;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    if (dtype == AYAKA_DTYPE_BF16) {
        return dispatch_short_conv<__nv_bfloat16>(
            x, taps, dynamic_taps, state, slots, row_bounds, out, num_requests, channels, state_channels,
            first_channel, heads, num_taps, factor, st);
    }
    return dispatch_short_conv<float>(
        x, taps, dynamic_taps, state, slots, row_bounds, out, num_requests, channels, state_channels, first_channel,
        heads, num_taps, factor, st);
}

AYAKA_API int32_t ayaka_inkling_head_vectors(
    const void* x,
    const void* gain,
    const int64_t* positions,
    void* out,
    int32_t num_rows,
    int32_t heads,
    int32_t dim,
    int32_t clip,
    float limit,
    float growth_floor,
    float growth_alpha,
    int32_t dtype,
    void* stream
) {
    const int64_t vectors = static_cast<int64_t>(num_rows) * heads;
    if (!x || !out || num_rows <= 0 || heads <= 0 || dim <= 0 || vectors > INT32_MAX || !compute_dtype(dtype) ||
        (positions && !(growth_floor > 0.0f))) {
        return -1;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    constexpr int kVectors = 4;
    const uint32_t grid = blocks_for(vectors, kVectors);
    const auto launch = [&](auto zero) {
        using T = decltype(zero);
        if (clip) {
            head_vectors_kernel<T, true><<<grid, kVectors * 32, 0, st>>>(
                static_cast<const T*>(x), static_cast<const T*>(gain), positions, static_cast<T*>(out),
                static_cast<int32_t>(vectors), heads, dim, limit, growth_floor, growth_alpha);
        } else {
            head_vectors_kernel<T, false><<<grid, kVectors * 32, 0, st>>>(
                static_cast<const T*>(x), static_cast<const T*>(gain), positions, static_cast<T*>(out),
                static_cast<int32_t>(vectors), heads, dim, limit, growth_floor, growth_alpha);
        }
    };
    if (dtype == AYAKA_DTYPE_BF16) {
        launch(__nv_bfloat16{});
    } else {
        launch(float{});
    }
    return status();
}

AYAKA_API int32_t ayaka_inkling_sigmoid_product(
    const void* a, const void* b, void* out, int64_t count, int32_t dtype, void* stream
) {
    if (!a || !b || !out || count <= 0 || !compute_dtype(dtype)) {
        return -1;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    const int64_t wanted = (count + kThreads - 1) / kThreads;
    const uint32_t grid = static_cast<uint32_t>(wanted < 65535 ? wanted : 65535);
    if (dtype == AYAKA_DTYPE_BF16) {
        sigmoid_product_kernel<__nv_bfloat16><<<grid, kThreads, 0, st>>>(
            static_cast<const __nv_bfloat16*>(a), static_cast<const __nv_bfloat16*>(b),
            static_cast<__nv_bfloat16*>(out), count);
    } else {
        sigmoid_product_kernel<float><<<grid, kThreads, 0, st>>>(
            static_cast<const float*>(a), static_cast<const float*>(b), static_cast<float*>(out), count);
    }
    return status();
}

}  // extern "C"
