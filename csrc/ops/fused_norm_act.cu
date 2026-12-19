/*
 * Ayaka Wave P1/P2 — Vectorized 128-bit Native Fused Add+RMSNorm, RMSNorm,
 * Fused SiLU+Mul, Fused ArgMax, and CUDA L2 Cache Persistence Window Control.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

namespace {

constexpr int kNormThreads = 256;
constexpr int kNormWarps = kNormThreads / 32;
constexpr int kMaxRegVecChunks = 4;  // 4 * 256 * 8 = 8192 elems in registers

__host__ __device__ __forceinline__ bool is_16b_aligned(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

template <typename T>
struct Vec8Traits;

template <>
struct Vec8Traits<__nv_bfloat16> {
    __device__ __forceinline__ static void unpack(const uint4& raw, float out[8]) {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = __bfloat162float(p[i]);
        }
    }
    __device__ __forceinline__ static uint4 pack(const float in[8]) {
        uint4 raw;
        __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(&raw);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = __float2bfloat16(in[i]);
        }
        return raw;
    }
};

template <>
struct Vec8Traits<__half> {
    __device__ __forceinline__ static void unpack(const uint4& raw, float out[8]) {
        const __half* p = reinterpret_cast<const __half*>(&raw);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = __half2float(p[i]);
        }
    }
    __device__ __forceinline__ static uint4 pack(const float in[8]) {
        uint4 raw;
        __half* p = reinterpret_cast<__half*>(&raw);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = __float2half(in[i]);
        }
        return raw;
    }
};

__device__ __forceinline__ float block_reduce_sum(float val, float* smem_red) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
    }
    if (lane == 0) {
        smem_red[warp] = val;
    }
    __syncthreads();
    float total = (threadIdx.x < kNormWarps) ? smem_red[threadIdx.x] : 0.0f;
    if (warp == 0) {
        #pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) {
            total += __shfl_xor_sync(0xFFFFFFFFu, total, mask);
        }
        if (lane == 0) {
            smem_red[0] = total;
        }
    }
    __syncthreads();
    return smem_red[0];
}

/* Vectorized 128-bit in-register Add+RMSNorm:
 * - Reads x and residual ONCE via uint4 (8 elems/load).
 * - Keeps exact FP32 sum in registers (matches torch reference precision, skips 2nd HBM read!).
 * - Writes rounded sum to residual and normalized FP32*weight to x via uint4.
 */
template <typename T, bool HAS_RESIDUAL>
__global__ void fused_add_rms_norm_vec8_kernel(
    void* __restrict__ x,
    void* __restrict__ residual,
    const void* __restrict__ weight,
    void* __restrict__ out,
    int32_t num_rows,
    int32_t hidden_vec,  // hidden_size / 8
    float inv_hidden,
    float eps
) {
    const int32_t row = blockIdx.x;
    if (row >= num_rows) {
        return;
    }
    __shared__ float smem_red[kNormWarps];
    const int64_t row_vec_base = static_cast<int64_t>(row) * hidden_vec;

    const uint4* x_vec = reinterpret_cast<const uint4*>(x) + row_vec_base;
    uint4* res_vec = HAS_RESIDUAL ? (reinterpret_cast<uint4*>(residual) + row_vec_base) : nullptr;
    const uint4* w_vec = reinterpret_cast<const uint4*>(weight);
    uint4* out_vec = reinterpret_cast<uint4*>(out) + row_vec_base;

    float reg_vals[kMaxRegVecChunks][8];
    float local_ss = 0.0f;

    int chunk = 0;
    for (int v = threadIdx.x; v < hidden_vec; v += kNormThreads, ++chunk) {
        float xv[8];
        Vec8Traits<T>::unpack(x_vec[v], xv);
        if constexpr (HAS_RESIDUAL) {
            float rv[8];
            Vec8Traits<T>::unpack(res_vec[v], rv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float s = xv[i] + rv[i];
                reg_vals[chunk][i] = s;
                local_ss = fmaf(s, s, local_ss);
            }
            res_vec[v] = Vec8Traits<T>::pack(reg_vals[chunk]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                reg_vals[chunk][i] = xv[i];
                local_ss = fmaf(xv[i], xv[i], local_ss);
            }
        }
    }

    const float inv_rms = rsqrtf(block_reduce_sum(local_ss, smem_red) * inv_hidden + eps);

    chunk = 0;
    for (int v = threadIdx.x; v < hidden_vec; v += kNormThreads, ++chunk) {
        float wv[8];
        Vec8Traits<T>::unpack(w_vec[v], wv);
        float ov[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            ov[i] = reg_vals[chunk][i] * inv_rms * wv[i];
        }
        out_vec[v] = Vec8Traits<T>::pack(ov);
    }
}

__global__ void fused_add_rms_norm_scalar_kernel(
    const void* __restrict__ x,
    void* __restrict__ residual,
    const void* __restrict__ weight,
    void* __restrict__ out,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    int32_t dtype
) {
    const int32_t row = blockIdx.x;
    if (row >= num_rows) {
        return;
    }
    __shared__ float smem_red[kNormWarps];
    const int64_t base = static_cast<int64_t>(row) * hidden_size;

    float local_ss = 0.0f;
    if (residual != nullptr) {
        for (int d = threadIdx.x; d < hidden_size; d += kNormThreads) {
            float v = ayaka::load_as_f32(x, base + d, dtype)
                    + ayaka::load_as_f32(residual, base + d, dtype);
            ayaka::store_from_f32(residual, base + d, v, dtype);
            local_ss = fmaf(v, v, local_ss);
        }
        float inv_rms = rsqrtf(block_reduce_sum(local_ss, smem_red) / static_cast<float>(hidden_size) + eps);
        for (int d = threadIdx.x; d < hidden_size; d += kNormThreads) {
            float v = ayaka::load_as_f32(residual, base + d, dtype);
            float w = ayaka::load_as_f32(weight, d, dtype);
            ayaka::store_from_f32(out, base + d, v * inv_rms * w, dtype);
        }
    } else {
        for (int d = threadIdx.x; d < hidden_size; d += kNormThreads) {
            float v = ayaka::load_as_f32(x, base + d, dtype);
            local_ss = fmaf(v, v, local_ss);
        }
        float inv_rms = rsqrtf(block_reduce_sum(local_ss, smem_red) / static_cast<float>(hidden_size) + eps);
        for (int d = threadIdx.x; d < hidden_size; d += kNormThreads) {
            float v = ayaka::load_as_f32(x, base + d, dtype);
            float w = ayaka::load_as_f32(weight, d, dtype);
            ayaka::store_from_f32(out, base + d, v * inv_rms * w, dtype);
        }
    }
}

template <typename T>
__global__ void fused_silu_and_mul_vec8_kernel(
    const uint4* __restrict__ gate_up,
    uint4* __restrict__ out,
    int32_t num_rows,
    int32_t inter_vec  // inter_size / 8
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(num_rows) * inter_vec;
    if (idx >= total) {
        return;
    }
    const int32_t row = static_cast<int32_t>(idx / inter_vec);
    const int32_t col = static_cast<int32_t>(idx % inter_vec);
    const int64_t row_base = static_cast<int64_t>(row) * (inter_vec * 2);

    float gv[8], uv[8], ov[8];
    Vec8Traits<T>::unpack(gate_up[row_base + col], gv);
    Vec8Traits<T>::unpack(gate_up[row_base + inter_vec + col], uv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float g = gv[i];
        ov[i] = (g / (1.0f + __expf(-g))) * uv[i];
    }
    out[idx] = Vec8Traits<T>::pack(ov);
}

__global__ void fused_silu_and_mul_scalar_kernel(
    const void* __restrict__ gate_up,
    void* __restrict__ out,
    int32_t num_rows,
    int32_t inter_size,
    int32_t dtype
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(num_rows) * inter_size;
    if (idx >= total) {
        return;
    }
    const int32_t row = static_cast<int32_t>(idx / inter_size);
    const int32_t col = static_cast<int32_t>(idx % inter_size);
    const int64_t row_base = static_cast<int64_t>(row) * (inter_size * 2);
    const float g = ayaka::load_as_f32(gate_up, row_base + col, dtype);
    const float u = ayaka::load_as_f32(gate_up, row_base + inter_size + col, dtype);
    const float silu_g = g / (1.0f + __expf(-g));
    ayaka::store_from_f32(out, idx, silu_g * u, dtype);
}

__device__ __forceinline__ void update_argmax(float v, int32_t idx, float& best_v, int32_t& best_i) {
    if (v > best_v || (v == best_v && idx < best_i)) {
        best_v = v;
        best_i = idx;
    }
}

template <typename T>
__global__ void fused_argmax_vec8_kernel(
    const void* __restrict__ logits,
    int64_t* __restrict__ out,
    int32_t num_rows,
    int32_t vocab_size
) {
    const int32_t row = blockIdx.x;
    if (row >= num_rows) {
        return;
    }
    const int64_t row_base = static_cast<int64_t>(row) * vocab_size;
    const T* row_ptr = reinterpret_cast<const T*>(logits) + row_base;

    float best_v = -FLT_MAX;
    int32_t best_i = vocab_size;

    const int32_t vec_count = vocab_size >> 3;
    const bool aligned = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
    if (aligned) {
        const uint4* vec_ptr = reinterpret_cast<const uint4*>(row_ptr);
        for (int32_t v = threadIdx.x; v < vec_count; v += kNormThreads) {
            float vals[8];
            Vec8Traits<T>::unpack(vec_ptr[v], vals);
            const int32_t base_idx = v << 3;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                update_argmax(vals[i], base_idx + i, best_v, best_i);
            }
        }
        const int32_t tail_start = vec_count << 3;
        for (int32_t idx = tail_start + threadIdx.x; idx < vocab_size; idx += kNormThreads) {
            update_argmax(ayaka::to_float<T>(row_ptr[idx]), idx, best_v, best_i);
        }
    } else {
        for (int32_t idx = threadIdx.x; idx < vocab_size; idx += kNormThreads) {
            update_argmax(ayaka::to_float<T>(row_ptr[idx]), idx, best_v, best_i);
        }
    }

    // Warp reduction
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
        update_argmax(ov, oi, best_v, best_i);
    }

    __shared__ float smem_v[kNormWarps];
    __shared__ int32_t smem_i[kNormWarps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem_v[warp] = best_v;
        smem_i[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < kNormWarps) ? smem_v[lane] : -FLT_MAX;
        int32_t wi = (lane < kNormWarps) ? smem_i[lane] : vocab_size;
        #pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, mask);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, mask);
            update_argmax(ov, oi, wv, wi);
        }
        if (lane == 0) {
            out[row] = static_cast<int64_t>(wi < vocab_size ? wi : 0);
        }
    }
}

__global__ void fused_argmax_f32_kernel(
    const float* __restrict__ logits,
    int64_t* __restrict__ out,
    int32_t num_rows,
    int32_t vocab_size
) {
    const int32_t row = blockIdx.x;
    if (row >= num_rows) {
        return;
    }
    const float* row_ptr = logits + static_cast<int64_t>(row) * vocab_size;
    float best_v = -FLT_MAX;
    int32_t best_i = vocab_size;
    for (int32_t idx = threadIdx.x; idx < vocab_size; idx += kNormThreads) {
        update_argmax(row_ptr[idx], idx, best_v, best_i);
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
        update_argmax(ov, oi, best_v, best_i);
    }
    __shared__ float smem_v[kNormWarps];
    __shared__ int32_t smem_i[kNormWarps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem_v[warp] = best_v;
        smem_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < kNormWarps) ? smem_v[lane] : -FLT_MAX;
        int32_t wi = (lane < kNormWarps) ? smem_i[lane] : vocab_size;
        #pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, mask);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, mask);
            update_argmax(ov, oi, wv, wi);
        }
        if (lane == 0) {
            out[row] = static_cast<int64_t>(wi < vocab_size ? wi : 0);
        }
    }
}

int32_t launch_rms_norm_impl(
    void* x,
    void* residual,
    const void* weight,
    void* out,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    int32_t dtype,
    cudaStream_t cu_stream
) {
    const bool can_vec8 =
        (dtype == AYAKA_DTYPE_BF16 || dtype == AYAKA_DTYPE_FP16) &&
        ((hidden_size & 7) == 0) &&
        (hidden_size <= kMaxRegVecChunks * kNormThreads * 8) &&
        is_16b_aligned(x) &&
        is_16b_aligned(weight) &&
        is_16b_aligned(out) &&
        (residual == nullptr || is_16b_aligned(residual));

    if (can_vec8) {
        const int32_t hidden_vec = hidden_size >> 3;
        const float inv_hidden = 1.0f / static_cast<float>(hidden_size);
        if (dtype == AYAKA_DTYPE_BF16) {
            if (residual != nullptr) {
                fused_add_rms_norm_vec8_kernel<__nv_bfloat16, true>
                    <<<num_rows, kNormThreads, 0, cu_stream>>>(
                        x, residual, weight, out, num_rows, hidden_vec, inv_hidden, eps);
            } else {
                fused_add_rms_norm_vec8_kernel<__nv_bfloat16, false>
                    <<<num_rows, kNormThreads, 0, cu_stream>>>(
                        x, nullptr, weight, out, num_rows, hidden_vec, inv_hidden, eps);
            }
        } else {
            if (residual != nullptr) {
                fused_add_rms_norm_vec8_kernel<__half, true>
                    <<<num_rows, kNormThreads, 0, cu_stream>>>(
                        x, residual, weight, out, num_rows, hidden_vec, inv_hidden, eps);
            } else {
                fused_add_rms_norm_vec8_kernel<__half, false>
                    <<<num_rows, kNormThreads, 0, cu_stream>>>(
                        x, nullptr, weight, out, num_rows, hidden_vec, inv_hidden, eps);
            }
        }
    } else {
        fused_add_rms_norm_scalar_kernel<<<num_rows, kNormThreads, 0, cu_stream>>>(
            x, residual, weight, out, num_rows, hidden_size, eps, dtype);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_fused_add_rms_norm(
    void* x,
    void* residual,
    const void* weight,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    int32_t dtype,
    void* stream
) {
    if (num_rows <= 0) {
        return 0;
    }
    if (!x || !weight || hidden_size <= 0) {
        return -1;
    }
    return launch_rms_norm_impl(
        x, residual, weight, x, num_rows, hidden_size, eps, dtype,
        reinterpret_cast<cudaStream_t>(stream));
}

AYAKA_API int32_t ayaka_fused_rms_norm(
    const void* x,
    const void* weight,
    void* out,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    int32_t dtype,
    void* stream
) {
    if (num_rows <= 0) {
        return 0;
    }
    if (!x || !weight || !out || hidden_size <= 0) {
        return -1;
    }
    return launch_rms_norm_impl(
        const_cast<void*>(x), nullptr, weight, out, num_rows, hidden_size, eps, dtype,
        reinterpret_cast<cudaStream_t>(stream));
}

AYAKA_API int32_t ayaka_fused_silu_and_mul(
    const void* gate_up,
    void* out,
    int32_t num_rows,
    int32_t inter_size,
    int32_t dtype,
    void* stream
) {
    if (num_rows <= 0 || inter_size <= 0) {
        return 0;
    }
    if (!gate_up || !out) {
        return -1;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const bool can_vec8 =
        (dtype == AYAKA_DTYPE_BF16 || dtype == AYAKA_DTYPE_FP16) &&
        ((inter_size & 7) == 0) &&
        is_16b_aligned(gate_up) &&
        is_16b_aligned(out);
    if (can_vec8) {
        const int32_t inter_vec = inter_size >> 3;
        const int64_t total = static_cast<int64_t>(num_rows) * inter_vec;
        const int threads = 256;
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        if (dtype == AYAKA_DTYPE_BF16) {
            fused_silu_and_mul_vec8_kernel<__nv_bfloat16><<<blocks, threads, 0, cu_stream>>>(
                reinterpret_cast<const uint4*>(gate_up),
                reinterpret_cast<uint4*>(out),
                num_rows,
                inter_vec);
        } else {
            fused_silu_and_mul_vec8_kernel<__half><<<blocks, threads, 0, cu_stream>>>(
                reinterpret_cast<const uint4*>(gate_up),
                reinterpret_cast<uint4*>(out),
                num_rows,
                inter_vec);
        }
    } else {
        const int64_t total = static_cast<int64_t>(num_rows) * inter_size;
        const int threads = 256;
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        fused_silu_and_mul_scalar_kernel<<<blocks, threads, 0, cu_stream>>>(
            gate_up, out, num_rows, inter_size, dtype);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

AYAKA_API int32_t ayaka_fused_argmax(
    const void* logits,
    int64_t* out,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t dtype,
    void* stream
) {
    if (num_rows <= 0) {
        return 0;
    }
    if (!logits || !out || vocab_size <= 0) {
        return -1;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if (dtype == AYAKA_DTYPE_BF16) {
        fused_argmax_vec8_kernel<__nv_bfloat16><<<num_rows, kNormThreads, 0, cu_stream>>>(
            logits, out, num_rows, vocab_size);
    } else if (dtype == AYAKA_DTYPE_FP16) {
        fused_argmax_vec8_kernel<__half><<<num_rows, kNormThreads, 0, cu_stream>>>(
            logits, out, num_rows, vocab_size);
    } else if (dtype == AYAKA_DTYPE_FP32) {
        fused_argmax_f32_kernel<<<num_rows, kNormThreads, 0, cu_stream>>>(
            reinterpret_cast<const float*>(logits), out, num_rows, vocab_size);
    } else {
        return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

AYAKA_API int32_t ayaka_set_l2_persist_window(
    void* base_ptr,
    uint64_t num_bytes,
    float hit_ratio,
    void* stream
) {
    if (!base_ptr || num_bytes == 0) {
        return -1;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return -2;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || prop.persistingL2CacheMaxSize <= 0) {
        return 0;  // Device has no configurable L2 persisting lines; cleanly no-op
    }
    size_t max_persist = static_cast<size_t>(prop.persistingL2CacheMaxSize);
    size_t win_bytes = (num_bytes < max_persist) ? static_cast<size_t>(num_bytes) : max_persist;
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, win_bytes);

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = base_ptr;
    attr.accessPolicyWindow.num_bytes = win_bytes;
    attr.accessPolicyWindow.hitRatio = (hit_ratio > 0.0f && hit_ratio <= 1.0f) ? hit_ratio : 0.75f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    cudaError_t err = cudaStreamSetAttribute(
        reinterpret_cast<cudaStream_t>(stream),
        cudaStreamAttributeAccessPolicyWindow,
        &attr
    );
    return (err == cudaSuccess) ? 0 : -3;
}

AYAKA_API int32_t ayaka_reset_l2_persist_window(void* stream) {
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.num_bytes = 0;
    cudaError_t err = cudaStreamSetAttribute(
        reinterpret_cast<cudaStream_t>(stream),
        cudaStreamAttributeAccessPolicyWindow,
        &attr
    );
    return (err == cudaSuccess) ? 0 : -1;
}

}  // extern "C"
