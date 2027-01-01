/*
 * Gated DeltaNet prefill: the causal convolution and the delta rule over every row of a ragged step.
 *
 *   ayaka_gdn_conv_prefill   depthwise convolution and SiLU of all rows, then the last inputs of each request go to
 *                            conv_state.
 *   ayaka_gdn_delta_prefill  the recurrence of each request and value head, one token after the other:
 *                                S = exp(g) S;  u = beta (v - S^T k);  S = S + k u^T;  y = S^T q
 *
 * Both read the layout of the step on the device. Slot 0 is padding: its output is zero and its state stays as it is.
 *
 * The delta rule keeps a tile of the FP32 state in registers from the first token of the step to the last one, so the
 * state is read and written once, whatever the length. Two things save work on every token:
 *   - S is kept as exp(G) R, where G sums g since the last time R was scaled. A token then adds to R and does not
 *     multiply it.
 *   - The dot products with k and q use the state before the update: y = exp(g) S^T q + (q.k) u. The L2 norms of q and k
 *     are factors of the sums, so the elements are never divided.
 */

#include "ayaka_arch.cuh"
#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

// -------------------------------------------------------------------------------------------------------------------
// Convolution
// -------------------------------------------------------------------------------------------------------------------

constexpr int kConvThreads = 128;
constexpr int kConvRows = 16;     // of a block
constexpr int kConvChannels = 4;  // of a thread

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

// Grid: (blocks of channels, blocks of rows). A thread slides a window of TAPS inputs over the rows of its block.
template <typename T, int TAPS>
__global__ void gdn_conv_prefill_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    const T* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    T* __restrict__ out,
    int32_t rows,
    int32_t batch,
    int32_t conv_dim
) {
    const int c = (static_cast<int>(blockIdx.x) * kConvThreads + static_cast<int>(threadIdx.x)) * kConvChannels;
    if (c >= conv_dim) {
        return;
    }
    const int channels = min(kConvChannels, conv_dim - c);
    float w[TAPS][kConvChannels];
    float b[kConvChannels];
    #pragma unroll
    for (int i = 0; i < kConvChannels; ++i) {
        const int at = c + min(i, channels - 1);
        b[i] = bias != nullptr ? ayaka::to_float<T>(bias[at]) : 0.0f;
        #pragma unroll
        for (int tap = 0; tap < TAPS; ++tap) {
            w[tap][i] = ayaka::to_float<T>(weight[static_cast<int64_t>(at) * TAPS + tap]);
        }
    }

    const int begin = static_cast<int>(blockIdx.y) * kConvRows;
    const int end = min(begin + kConvRows, rows);
    int req = request_of(cu_seqlens, batch, begin);
    float window[TAPS][kConvChannels];  // the newest input last
    bool filled = false;
    for (int row = begin; row < end; ++row) {
        while (req < batch && cu_seqlens[req + 1] <= row) {
            ++req;
            filled = false;
        }
        const int64_t at = static_cast<int64_t>(row) * conv_dim + c;
        const int slot = req < batch ? state_slots[req] : 0;
        if (slot <= 0) {
            for (int i = 0; i < channels; ++i) {
                out[at + i] = ayaka::from_float<T>(0.0f);
            }
            continue;
        }
        if (!filled) {
            const int first = cu_seqlens[req];
            #pragma unroll
            for (int tap = 1; tap < TAPS; ++tap) {
                const int source = row - TAPS + tap;
                #pragma unroll
                for (int i = 0; i < kConvChannels; ++i) {
                    const int channel = c + min(i, channels - 1);
                    window[tap][i] = ayaka::to_float<T>(
                        source >= first
                            ? x[static_cast<int64_t>(source) * conv_dim + channel]
                            : conv_state[(static_cast<int64_t>(slot) * conv_dim + channel) * TAPS + TAPS - (first - source)]
                    );
                }
            }
            filled = true;
        }
        #pragma unroll
        for (int i = 0; i < kConvChannels; ++i) {
            #pragma unroll
            for (int tap = 1; tap < TAPS; ++tap) {
                window[tap - 1][i] = window[tap][i];
            }
            window[TAPS - 1][i] = ayaka::to_float<T>(x[at + min(i, channels - 1)]);
            float acc = b[i];
            #pragma unroll
            for (int tap = 0; tap < TAPS; ++tap) {
                acc = fmaf(window[tap][i], w[tap][i], acc);
            }
            if (i < channels) {
                out[at + i] = ayaka::from_float<T>(acc / (1.0f + expf(-acc)));
            }
        }
    }
}

// Grid: (blocks of channels, requests). The last TAPS inputs of a request, older ones from the state it had.
template <typename T, int TAPS>
__global__ void gdn_conv_advance_kernel(
    const T* __restrict__ x,
    T* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    int32_t conv_dim
) {
    const int c = static_cast<int>(blockIdx.x) * kConvThreads + static_cast<int>(threadIdx.x);
    const int req = static_cast<int>(blockIdx.y);
    const int slot = state_slots[req];
    const int first = cu_seqlens[req];
    const int count = cu_seqlens[req + 1] - first;
    if (c >= conv_dim || slot <= 0 || count <= 0) {
        return;
    }
    T* state = conv_state + (static_cast<int64_t>(slot) * conv_dim + c) * TAPS;
    T next[TAPS];
    #pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const int index = count - TAPS + tap;
        next[tap] = index >= 0 ? x[static_cast<int64_t>(first + index) * conv_dim + c] : state[tap + count];
    }
    #pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        state[tap] = next[tap];
    }
}

template <typename T, int TAPS>
void launch_conv(
    const void* x, const void* weight, const void* bias, void* conv_state, const int32_t* state_slots,
    const int32_t* cu_seqlens, void* out, int32_t rows, int32_t batch, int32_t conv_dim, cudaStream_t stream
) {
    const int per_block = kConvThreads * kConvChannels;
    const dim3 grid((conv_dim + per_block - 1) / per_block, (rows + kConvRows - 1) / kConvRows);
    gdn_conv_prefill_kernel<T, TAPS><<<grid, kConvThreads, 0, stream>>>(
        static_cast<const T*>(x), static_cast<const T*>(weight), static_cast<const T*>(bias),
        static_cast<const T*>(conv_state), state_slots, cu_seqlens, static_cast<T*>(out), rows, batch, conv_dim);
    const dim3 advance((conv_dim + kConvThreads - 1) / kConvThreads, batch);
    gdn_conv_advance_kernel<T, TAPS><<<advance, kConvThreads, 0, stream>>>(
        static_cast<const T*>(x), static_cast<T*>(conv_state), state_slots, cu_seqlens, conv_dim);
}

// -------------------------------------------------------------------------------------------------------------------
// Delta rule
// -------------------------------------------------------------------------------------------------------------------

constexpr int kStageTokens = 16;  // copied to shared memory at a time
constexpr int kLaneKeys = 16;     // rows of the state a lane holds
constexpr int kLaneValues = 4;    // columns of the state a lane holds
constexpr float kMaxLogScale = 8.0f;

template <typename T>
__device__ __forceinline__ float2 unpack_pair(uint32_t bits);
template <>
__device__ __forceinline__ float2 unpack_pair<__nv_bfloat16>(uint32_t bits) {
    return make_float2(__uint_as_float(bits << 16), __uint_as_float(bits & 0xFFFF0000u));
}
template <>
__device__ __forceinline__ float2 unpack_pair<__half>(uint32_t bits) {
    return __half22float2(*reinterpret_cast<const __half2*>(&bits));
}

template <typename T, int N>
__device__ __forceinline__ void read_values(const T* from, float (&v)[N]) {
    const uint32_t* words = reinterpret_cast<const uint32_t*>(from);
    #pragma unroll
    for (int i = 0; i < N / 2; ++i) {
        const float2 p = unpack_pair<T>(words[i]);
        v[2 * i] = p.x;
        v[2 * i + 1] = p.y;
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// One block: one request, one value head and VALUES columns of its state. K_DIM / 16 lanes hold all rows of 4 columns.
template <typename T, int K_DIM, int WARPS>
__global__ void gdn_delta_prefill_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ ssm_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    T* __restrict__ out,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t v_dim,
    int32_t tiles,
    float scale,
    bool normalize
) {
    constexpr int kThreads = WARPS * 32;
    constexpr int kLanes = K_DIM / kLaneKeys;  // that share their columns
    constexpr int kValues = kThreads / kLanes * kLaneValues;
    constexpr int kKeyVectors = K_DIM / 8;     // of 16 bytes
    constexpr int kValueVectors = kValues / 8;

    struct Stage {
        T q[kStageTokens][K_DIM];
        T k[kStageTokens][K_DIM];
        T v[kStageTokens][kValues];
    };
    __shared__ __align__(16) Stage stage[2];
    __shared__ float s_g[kStageTokens];
    __shared__ float s_beta[kStageTokens];
    __shared__ float s_k_norm[kStageTokens];  // the factors that make k and q unit vectors, and q times scale
    __shared__ float s_q_norm[kStageTokens];
    __shared__ float s_qk[kStageTokens];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int req = blockIdx.y;
    const int head = blockIdx.x / tiles;
    const int k_head = head / (num_v_heads / num_k_heads);
    const int first_value = blockIdx.x % tiles * kValues;
    const int values = min(kValues, v_dim - first_value);
    const int column = first_value + tid / kLanes * kLaneValues;
    const bool mine = column < v_dim;
    const int first = cu_seqlens[req];
    const int rows = cu_seqlens[req + 1] - first;
    const int slot = state_slots[req];
    if (rows <= 0) {
        return;
    }
    T* y_out = out + (static_cast<int64_t>(first) * num_v_heads + head) * v_dim + column;
    const int64_t y_step = static_cast<int64_t>(num_v_heads) * v_dim;
    const bool writes = mine && tid % kLanes == 0;
    if (slot <= 0) {
        for (int row = 0; writes && row < rows; ++row) {
            *reinterpret_cast<uint2*>(y_out + row * y_step) = make_uint2(0u, 0u);
        }
        return;
    }

    // The tile of the state, divided by exp(log_scale).
    float r[kLaneKeys][kLaneValues];
    const int key = tid % kLanes * kLaneKeys;
    float4* state = reinterpret_cast<float4*>(
        ssm_state + ((static_cast<int64_t>(slot) * num_v_heads + head) * K_DIM + key) * v_dim + column);
    const int state_step = v_dim / 4;
    #pragma unroll
    for (int i = 0; i < kLaneKeys; ++i) {
        const float4 row = mine ? state[i * state_step] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        r[i][0] = row.x;
        r[i][1] = row.y;
        r[i][2] = row.z;
        r[i][3] = row.w;
    }
    float log_scale = 0.0f;

    const T* q_in = q + (static_cast<int64_t>(first) * num_k_heads + k_head) * K_DIM;
    const T* k_in = k + (static_cast<int64_t>(first) * num_k_heads + k_head) * K_DIM;
    const T* v_in = v + (static_cast<int64_t>(first) * num_v_heads + head) * v_dim + first_value;
    const int64_t k_step = static_cast<int64_t>(num_k_heads) * K_DIM;
    const auto fetch = [&](int from) {
        Stage& into = stage[from / kStageTokens & 1];
        const int count = min(kStageTokens, rows - from);
        #pragma unroll 1
        for (int i = tid; i < count * kKeyVectors; i += kThreads) {
            const int t = i / kKeyVectors;
            const int at = i % kKeyVectors * 8;
            ayaka::ptx::cp_async_cg_16(&into.q[t][at], q_in + (from + t) * k_step + at, true);
            ayaka::ptx::cp_async_cg_16(&into.k[t][at], k_in + (from + t) * k_step + at, true);
        }
        #pragma unroll 1
        for (int i = tid; i < count * kValueVectors; i += kThreads) {
            const int t = i / kValueVectors;
            const int at = i % kValueVectors * 8;
            if (at < values) {
                ayaka::ptx::cp_async_cg_16(&into.v[t][at], v_in + (from + t) * y_step + at, true);
            }
        }
        ayaka::ptx::cp_async_commit();
    };

    fetch(0);
    for (int from = 0; from < rows; from += kStageTokens) {
        const int count = min(kStageTokens, rows - from);
        if (from + kStageTokens < rows) {
            fetch(from + kStageTokens);
            ayaka::ptx::cp_async_wait<1>();
        } else {
            ayaka::ptx::cp_async_wait<0>();
        }
        __syncthreads();
        const Stage& now = stage[from / kStageTokens & 1];

        // What a token needs once: every warp takes some of them.
        if (tid < count) {
            const int64_t at = static_cast<int64_t>(first + from + tid) * num_v_heads + head;
            s_g[tid] = g[at];
            s_beta[tid] = beta[at];
        }
        #pragma unroll 1
        for (int t = warp; t < count; t += WARPS) {
            constexpr int kShare = K_DIM / 32 < 2 ? 2 : K_DIM / 32;
            float qs[kShare];
            float ks[kShare];
            const int at = lane * kShare;
            const bool some = at < K_DIM;
            read_values(now.q[t] + (some ? at : 0), qs);
            read_values(now.k[t] + (some ? at : 0), ks);
            float qq = 0.0f;
            float kk = 0.0f;
            float qk = 0.0f;
            #pragma unroll
            for (int i = 0; i < kShare; ++i) {
                qq = fmaf(qs[i], qs[i], qq);
                kk = fmaf(ks[i], ks[i], kk);
                qk = fmaf(qs[i], ks[i], qk);
            }
            qq = warp_sum(some ? qq : 0.0f);
            kk = warp_sum(some ? kk : 0.0f);
            qk = warp_sum(some ? qk : 0.0f);
            if (lane == 0) {
                const float q_norm = (normalize ? rsqrtf(qq + 1e-6f) : 1.0f) * scale;
                const float k_norm = normalize ? rsqrtf(kk + 1e-6f) : 1.0f;
                s_q_norm[t] = q_norm;
                s_k_norm[t] = k_norm;
                s_qk[t] = qk * q_norm * k_norm;
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int t = 0; t < count; ++t) {
            float ks[kLaneKeys];
            float qs[kLaneKeys];
            float vs[kLaneValues];
            read_values(now.k[t] + key, ks);
            read_values(now.q[t] + key, qs);
            read_values(now.v[t] + tid / kLanes * kLaneValues, vs);

            log_scale += s_g[t];
            if (fabsf(log_scale) > kMaxLogScale) {
                const float factor = expf(log_scale);
                #pragma unroll
                for (int i = 0; i < kLaneKeys; ++i) {
                    #pragma unroll
                    for (int j = 0; j < kLaneValues; ++j) {
                        r[i][j] *= factor;
                    }
                }
                log_scale = 0.0f;
            }
            const float factor = expf(log_scale);

            float by_k[kLaneValues];
            float by_q[kLaneValues];
            #pragma unroll
            for (int j = 0; j < kLaneValues; ++j) {
                by_k[j] = ks[0] * r[0][j];
                by_q[j] = qs[0] * r[0][j];
            }
            #pragma unroll
            for (int i = 1; i < kLaneKeys; ++i) {
                #pragma unroll
                for (int j = 0; j < kLaneValues; ++j) {
                    by_k[j] = fmaf(ks[i], r[i][j], by_k[j]);
                    by_q[j] = fmaf(qs[i], r[i][j], by_q[j]);
                }
            }
            #pragma unroll
            for (int off = kLanes / 2; off > 0; off >>= 1) {
                #pragma unroll
                for (int j = 0; j < kLaneValues; ++j) {
                    by_k[j] += __shfl_xor_sync(0xFFFFFFFFu, by_k[j], off);
                    by_q[j] += __shfl_xor_sync(0xFFFFFFFFu, by_q[j], off);
                }
            }

            const float k_norm = s_k_norm[t];
            const float from_k = factor * k_norm;
            const float from_q = factor * s_q_norm[t];
            const float into_r = k_norm / factor;
            const float rate = s_beta[t];
            const float qk = s_qk[t];
            T y[kLaneValues];
            #pragma unroll
            for (int j = 0; j < kLaneValues; ++j) {
                const float u = rate * (vs[j] - from_k * by_k[j]);
                y[j] = ayaka::from_float<T>(fmaf(qk, u, from_q * by_q[j]));
                const float step = into_r * u;
                #pragma unroll
                for (int i = 0; i < kLaneKeys; ++i) {
                    r[i][j] = fmaf(ks[i], step, r[i][j]);
                }
            }
            if (writes) {
                *reinterpret_cast<uint2*>(y_out + (from + t) * y_step) = *reinterpret_cast<const uint2*>(y);
            }
        }
        __syncthreads();
    }

    const float factor = expf(log_scale);
    #pragma unroll
    for (int i = 0; i < kLaneKeys; ++i) {
        if (mine) {
            state[i * state_step] =
                make_float4(r[i][0] * factor, r[i][1] * factor, r[i][2] * factor, r[i][3] * factor);
        }
    }
}

struct DeltaArgs {
    const void* q;
    const void* k;
    const void* v;
    const float* g;
    const float* beta;
    float* ssm_state;
    const int32_t* state_slots;
    const int32_t* cu_seqlens;
    void* out;
    int32_t batch;
    int32_t num_k_heads;
    int32_t num_v_heads;
    int32_t v_dim;
    float scale;
    bool normalize;
    cudaStream_t stream;
};

template <typename T, int K_DIM, int WARPS>
void launch_delta(const DeltaArgs& a) {
    constexpr int kValues = WARPS * 32 * kLaneKeys / K_DIM * kLaneValues;
    const int32_t tiles = (a.v_dim + kValues - 1) / kValues;
    const dim3 grid(a.num_v_heads * tiles, a.batch);
    gdn_delta_prefill_kernel<T, K_DIM, WARPS><<<grid, WARPS * 32, 0, a.stream>>>(
        static_cast<const T*>(a.q), static_cast<const T*>(a.k), static_cast<const T*>(a.v), a.g, a.beta, a.ssm_state,
        a.state_slots, a.cu_seqlens, static_cast<T*>(a.out), a.num_k_heads, a.num_v_heads, a.v_dim, tiles, a.scale,
        a.normalize);
}

template <typename T>
int32_t launch_delta_width(const DeltaArgs& a, int32_t k_dim) {
    switch (k_dim) {
        case 32:
            launch_delta<T, 32, 1>(a);
            break;
        case 64:
            launch_delta<T, 64, 2>(a);
            break;
        case 128:
            launch_delta<T, 128, 4>(a);
            break;
        case 256:
            launch_delta<T, 256, 8>(a);
            break;
        default:
            return -2;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

template <typename T>
int32_t launch_conv_taps(
    const void* x, const void* weight, const void* bias, void* conv_state, const int32_t* state_slots,
    const int32_t* cu_seqlens, void* out, int32_t rows, int32_t batch, int32_t conv_dim, int32_t taps,
    cudaStream_t stream
) {
    switch (taps) {
        case 2:
            launch_conv<T, 2>(x, weight, bias, conv_state, state_slots, cu_seqlens, out, rows, batch, conv_dim, stream);
            break;
        case 3:
            launch_conv<T, 3>(x, weight, bias, conv_state, state_slots, cu_seqlens, out, rows, batch, conv_dim, stream);
            break;
        case 4:
            launch_conv<T, 4>(x, weight, bias, conv_state, state_slots, cu_seqlens, out, rows, batch, conv_dim, stream);
            break;
        default:
            return -2;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

bool aligned(const void* pointer, uintptr_t bytes) {
    return (reinterpret_cast<uintptr_t>(pointer) & (bytes - 1)) == 0;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_gdn_conv_prefill(
    const void* x,
    const void* weight,
    const void* bias,
    void* conv_state,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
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
    if (!x || !weight || !conv_state || !state_slots || !cu_seqlens || !out) {
        return -1;
    }
    const auto on = reinterpret_cast<cudaStream_t>(stream);
    switch (dtype) {
        case AYAKA_DTYPE_BF16:
            return launch_conv_taps<__nv_bfloat16>(
                x, weight, bias, conv_state, state_slots, cu_seqlens, out, rows, batch, conv_dim, taps, on);
        case AYAKA_DTYPE_FP16:
            return launch_conv_taps<__half>(
                x, weight, bias, conv_state, state_slots, cu_seqlens, out, rows, batch, conv_dim, taps, on);
        default:
            return -2;
    }
}

AYAKA_API int32_t ayaka_gdn_delta_prefill(
    const void* q,
    const void* k,
    const void* v,
    const float* g,
    const float* beta,
    float* ssm_state,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    void* out,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t k_dim,
    int32_t v_dim,
    float scale,
    int32_t use_qk_l2norm,
    int32_t dtype,
    void* stream
) {
    if (batch <= 0) {
        return 0;
    }
    if (!q || !k || !v || !g || !beta || !ssm_state || !state_slots || !cu_seqlens || !out) {
        return -1;
    }
    // The copies to shared memory take 16 bytes at a time.
    if (num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads % num_k_heads != 0 || v_dim <= 0 || v_dim % 8 != 0 ||
        !aligned(q, 16) || !aligned(k, 16) || !aligned(v, 16) || !aligned(out, 8) || !aligned(ssm_state, 16)) {
        return -2;
    }
    const DeltaArgs args{q, k, v, g, beta, ssm_state, state_slots, cu_seqlens, out, batch, num_k_heads, num_v_heads,
                         v_dim, scale, use_qk_l2norm != 0, reinterpret_cast<cudaStream_t>(stream)};
    switch (dtype) {
        case AYAKA_DTYPE_BF16:
            return launch_delta_width<__nv_bfloat16>(args, k_dim);
        case AYAKA_DTYPE_FP16:
            return launch_delta_width<__half>(args, k_dim);
        default:
            return -2;
    }
}

}  // extern "C"
