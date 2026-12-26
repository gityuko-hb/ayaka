/*
 * The causal convolution of a speculative verify window, and its delayed commit.
 *
 * conv_state [slots, C, K] keeps the last K inputs of every request, the newest last. A verify step
 * must not advance it before the drafts are accepted, so:
 *   ayaka_gdn_conv_verify  computes the depthwise convolution and SiLU of every row of a ragged
 *                          window. A row reads the inputs before it from the window or, before the
 *                          window's first row, from conv_state, which stays as it is. The inputs
 *                          of the window are copied to `stash_x`.
 *   ayaka_gdn_conv_commit  shifts the accepted rows of `stash_x` into conv_state.
 * Both read the layout of the step on the device, so a CUDA graph can replay them. Slot 0 is
 * padding: its output is zero and its state is never read or written.
 */

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxTaps = 16;

// The request that owns `row`: the first whose end lies behind it. Requests may be empty.
__device__ __forceinline__ int request_of(const int32_t* cu_seqlens, int batch, int row) {
    int low = 0;
    int high = batch;
    while (low < high) {
        const int mid = (low + high) >> 1;
        if (cu_seqlens[mid + 1] > row) {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    return low;
}

// Grid: (blocks of channels, rows).
template <typename T>
__global__ void gdn_conv_verify_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    T* __restrict__ stash_x,
    T* __restrict__ out,
    int32_t batch,
    int32_t conv_dim,
    int32_t taps
) {
    const int c = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (c >= conv_dim) {
        return;
    }
    const int row = static_cast<int>(blockIdx.y);
    const int64_t at = static_cast<int64_t>(row) * conv_dim + c;
    const int req = request_of(cu_seqlens, batch, row);
    const int slot = req < batch ? state_slots[req] : 0;
    if (slot <= 0) {
        out[at] = ayaka::from_float<T>(0.0f);
        return;
    }
    const T newest = x[at];
    stash_x[at] = newest;
    const int first = cu_seqlens[req];
    const T* state = conv_state + (static_cast<int64_t>(slot) * conv_dim + c) * taps;
    const T* w = weight + static_cast<int64_t>(c) * taps;
    float acc = 0.0f;
    for (int tap = 0; tap + 1 < taps; ++tap) {
        const int source = row - (taps - 1) + tap;
        const T value = source >= first ? x[static_cast<int64_t>(source) * conv_dim + c]
                                        : state[taps - (first - source)];
        acc = fmaf(ayaka::to_float<T>(value), ayaka::to_float<T>(w[tap]), acc);
    }
    acc = fmaf(ayaka::to_float<T>(newest), ayaka::to_float<T>(w[taps - 1]), acc);
    out[at] = ayaka::from_float<T>(acc / (1.0f + expf(-acc)));
}

// Grid: (blocks of channels, requests).
template <typename T>
__global__ void gdn_conv_commit_kernel(
    T* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ accepted_counts,
    const int32_t* __restrict__ accepted_rows,
    const T* __restrict__ stash_x,
    int32_t conv_dim,
    int32_t taps,
    int32_t max_rows
) {
    const int c = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    const int req = static_cast<int>(blockIdx.y);
    const int slot = state_slots[req];
    const int count = accepted_counts[req];
    if (c >= conv_dim || slot <= 0 || count <= 0) {
        return;
    }
    const int32_t* rows = accepted_rows + static_cast<int64_t>(req) * max_rows;
    T* state = conv_state + (static_cast<int64_t>(slot) * conv_dim + c) * taps;
    T next[kMaxTaps];
    for (int tap = 0; tap < taps; ++tap) {
        const int index = count - taps + tap;  // among the accepted rows; before them, the old state
        next[tap] = index >= 0 ? stash_x[static_cast<int64_t>(rows[index]) * conv_dim + c]
                               : state[tap + count];
    }
    for (int tap = 0; tap < taps; ++tap) {
        state[tap] = next[tap];
    }
}

template <typename T>
int32_t launch_verify(
    const void* x,
    const void* weight,
    const void* conv_state,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    void* stash_x,
    void* out,
    int32_t rows,
    int32_t batch,
    int32_t conv_dim,
    int32_t taps,
    cudaStream_t stream
) {
    const dim3 grid((conv_dim + kThreads - 1) / kThreads, rows);
    gdn_conv_verify_kernel<T><<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<const T*>(x),
        reinterpret_cast<const T*>(weight),
        reinterpret_cast<const T*>(conv_state),
        state_slots,
        cu_seqlens,
        reinterpret_cast<T*>(stash_x),
        reinterpret_cast<T*>(out),
        batch,
        conv_dim,
        taps
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

template <typename T>
int32_t launch_commit(
    void* conv_state,
    const int32_t* state_slots,
    const int32_t* accepted_counts,
    const int32_t* accepted_rows,
    const void* stash_x,
    int32_t batch,
    int32_t conv_dim,
    int32_t taps,
    int32_t max_rows,
    cudaStream_t stream
) {
    const dim3 grid((conv_dim + kThreads - 1) / kThreads, batch);
    gdn_conv_commit_kernel<T><<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<T*>(conv_state),
        state_slots,
        accepted_counts,
        accepted_rows,
        reinterpret_cast<const T*>(stash_x),
        conv_dim,
        taps,
        max_rows
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_gdn_conv_verify(
    const void* x,
    const void* weight,
    const void* conv_state,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    void* stash_x,
    void* out,
    int32_t rows,
    int32_t batch,
    int32_t conv_dim,
    int32_t taps,
    int32_t dtype,
    void* stream
) {
    if (rows <= 0 || batch <= 0 || conv_dim <= 0) {
        return 0;
    }
    if (taps <= 0 || taps > kMaxTaps) {
        return -2;
    }
    const auto on = reinterpret_cast<cudaStream_t>(stream);
    switch (dtype) {
        case AYAKA_DTYPE_BF16:
            return launch_verify<__nv_bfloat16>(
                x, weight, conv_state, state_slots, cu_seqlens, stash_x, out, rows, batch, conv_dim,
                taps, on
            );
        case AYAKA_DTYPE_FP16:
            return launch_verify<__half>(
                x, weight, conv_state, state_slots, cu_seqlens, stash_x, out, rows, batch, conv_dim,
                taps, on
            );
        case AYAKA_DTYPE_FP32:
            return launch_verify<float>(
                x, weight, conv_state, state_slots, cu_seqlens, stash_x, out, rows, batch, conv_dim,
                taps, on
            );
        default:
            return -3;
    }
}

AYAKA_API int32_t ayaka_gdn_conv_commit(
    void* conv_state,
    const int32_t* state_slots,
    const int32_t* accepted_counts,
    const int32_t* accepted_rows,
    const void* stash_x,
    int32_t batch,
    int32_t conv_dim,
    int32_t taps,
    int32_t max_rows,
    int32_t dtype,
    void* stream
) {
    if (batch <= 0 || conv_dim <= 0 || max_rows <= 0) {
        return 0;
    }
    if (taps <= 0 || taps > kMaxTaps) {
        return -2;
    }
    const auto on = reinterpret_cast<cudaStream_t>(stream);
    switch (dtype) {
        case AYAKA_DTYPE_BF16:
            return launch_commit<__nv_bfloat16>(
                conv_state, state_slots, accepted_counts, accepted_rows, stash_x, batch, conv_dim,
                taps, max_rows, on
            );
        case AYAKA_DTYPE_FP16:
            return launch_commit<__half>(
                conv_state, state_slots, accepted_counts, accepted_rows, stash_x, batch, conv_dim,
                taps, max_rows, on
            );
        case AYAKA_DTYPE_FP32:
            return launch_commit<float>(
                conv_state, state_slots, accepted_counts, accepted_rows, stash_x, batch, conv_dim,
                taps, max_rows, on
            );
        default:
            return -3;
    }
}

}  // extern "C"
