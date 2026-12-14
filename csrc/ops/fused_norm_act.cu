/*
 * Ayaka Wave P1 — Universal SM 80+ Native Fused Add+RMSNorm, Fused SiLU+Mul,
 * and CUDA L2 Cache Persistence Window Control (cudaStreamAttributeAccessPolicyWindow).
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

namespace {

constexpr int kNormThreads = 256;
constexpr int kNormWarps = kNormThreads / 32;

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

__global__ void fused_add_rms_norm_kernel(
    void* __restrict__ x,
    void* __restrict__ residual,
    const void* __restrict__ weight,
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
            ayaka::store_from_f32(x, base + d, v * inv_rms * w, dtype);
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
            ayaka::store_from_f32(x, base + d, v * inv_rms * w, dtype);
        }
    }
}

__global__ void fused_silu_and_mul_kernel(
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
    fused_add_rms_norm_kernel<<<num_rows, kNormThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        x, residual, weight, num_rows, hidden_size, eps, dtype
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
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
    const int64_t total = static_cast<int64_t>(num_rows) * inter_size;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    fused_silu_and_mul_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        gate_up, out, num_rows, inter_size, dtype
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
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
