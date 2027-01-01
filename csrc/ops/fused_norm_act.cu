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

#include "ayaka_arch.cuh"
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
    const float result = smem_red[0];
    __syncthreads();
    return result;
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
    float eps,
    float weight_offset
) {
    ayaka::ptx::pdl_enter();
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
            ov[i] = reg_vals[chunk][i] * inv_rms * (wv[i] + weight_offset);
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
    float weight_offset,
    int32_t dtype
) {
    ayaka::ptx::pdl_enter();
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
            float w = ayaka::load_as_f32(weight, d, dtype) + weight_offset;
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
            float w = ayaka::load_as_f32(weight, d, dtype) + weight_offset;
            ayaka::store_from_f32(out, base + d, v * inv_rms * w, dtype);
        }
    }
}

// Single-pass register-resident fused post-combine + RMSNorm (hidden_size <= 4096, BF16/FP16).
// Reads moe_out, optional shared_out, residual, norm_weight ONCE; writes residual and out_normed ONCE.
template <typename T, int32_t MAX_VECS_PER_THREAD>
__global__ void post_combine_rmsnorm_vec8_reg_kernel(
    const void* __restrict__ moe_out,
    const void* __restrict__ shared_out,
    const void* __restrict__ shared_gate,
    void* __restrict__ residual,
    const void* __restrict__ norm_weight,
    void* __restrict__ out_normed,
    int32_t num_rows,
    int32_t hidden_vec,
    float inv_hidden,
    float eps,
    float weight_offset
) {
    ayaka::ptx::pdl_enter();
    const int32_t row = blockIdx.x;
    if (row >= num_rows) {
        return;
    }
    __shared__ float smem_red[kNormWarps];
    const int64_t row_vec_base = static_cast<int64_t>(row) * hidden_vec;
    const uint4* moe_v = reinterpret_cast<const uint4*>(moe_out) + row_vec_base;
    const uint4* sh_v = shared_out
        ? (reinterpret_cast<const uint4*>(shared_out) + row_vec_base)
        : nullptr;
    uint4* res_v = reinterpret_cast<uint4*>(residual) + row_vec_base;
    const uint4* w_v = reinterpret_cast<const uint4*>(norm_weight);
    uint4* out_v = reinterpret_cast<uint4*>(out_normed) + row_vec_base;

    float g = 1.0f;
    if (sh_v != nullptr && shared_gate != nullptr) {
        const float gv = ayaka::to_float<T>(reinterpret_cast<const T*>(shared_gate)[row]);
        g = 1.0f / (1.0f + expf(-gv));
    }

    float h_reg[MAX_VECS_PER_THREAD][8];
    float local_ss = 0.0f;
#pragma unroll
    for (int32_t it = 0; it < MAX_VECS_PER_THREAD; ++it) {
        const int32_t v = threadIdx.x + it * kNormThreads;
        if (v < hidden_vec) {
            float mv[8], rv[8];
            Vec8Traits<T>::unpack(moe_v[v], mv);
            Vec8Traits<T>::unpack(res_v[v], rv);
            if (sh_v != nullptr) {
                float sv[8];
                Vec8Traits<T>::unpack(sh_v[v], sv);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float scaled_s = ayaka::to_float<T>(ayaka::from_float<T>(g * sv[i]));
                    const float mlp_out = ayaka::to_float<T>(ayaka::from_float<T>(mv[i] + scaled_s));
                    const float h = ayaka::to_float<T>(ayaka::from_float<T>(rv[i] + mlp_out));
                    h_reg[it][i] = h;
                    local_ss = fmaf(h, h, local_ss);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float h = ayaka::to_float<T>(ayaka::from_float<T>(rv[i] + mv[i]));
                    h_reg[it][i] = h;
                    local_ss = fmaf(h, h, local_ss);
                }
            }
            res_v[v] = Vec8Traits<T>::pack(h_reg[it]);
        }
    }

    const float inv_rms = rsqrtf(block_reduce_sum(local_ss, smem_red) * inv_hidden + eps);

#pragma unroll
    for (int32_t it = 0; it < MAX_VECS_PER_THREAD; ++it) {
        const int32_t v = threadIdx.x + it * kNormThreads;
        if (v < hidden_vec) {
            float wv[8], ov[8];
            Vec8Traits<T>::unpack(w_v[v], wv);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ov[i] = h_reg[it][i] * inv_rms * (wv[i] + weight_offset);
            }
            out_v[v] = Vec8Traits<T>::pack(ov);
        }
    }
}

// 2-pass vectorized uint4 fallback for very wide models (hidden_size > 4096, BF16/FP16).
template <typename T>
__global__ void post_combine_rmsnorm_vec8_2pass_kernel(
    const void* __restrict__ moe_out,
    const void* __restrict__ shared_out,
    const void* __restrict__ shared_gate,
    void* __restrict__ residual,
    const void* __restrict__ norm_weight,
    void* __restrict__ out_normed,
    int32_t num_rows,
    int32_t hidden_vec,
    float inv_hidden,
    float eps,
    float weight_offset
) {
    ayaka::ptx::pdl_enter();
    const int32_t row = blockIdx.x;
    if (row >= num_rows) {
        return;
    }
    __shared__ float smem_red[kNormWarps];
    const int64_t row_vec_base = static_cast<int64_t>(row) * hidden_vec;
    const uint4* moe_v = reinterpret_cast<const uint4*>(moe_out) + row_vec_base;
    const uint4* sh_v = shared_out
        ? (reinterpret_cast<const uint4*>(shared_out) + row_vec_base)
        : nullptr;
    uint4* res_v = reinterpret_cast<uint4*>(residual) + row_vec_base;
    const uint4* w_v = reinterpret_cast<const uint4*>(norm_weight);
    uint4* out_v = reinterpret_cast<uint4*>(out_normed) + row_vec_base;

    float g = 1.0f;
    if (sh_v != nullptr && shared_gate != nullptr) {
        const float gv = ayaka::to_float<T>(reinterpret_cast<const T*>(shared_gate)[row]);
        g = 1.0f / (1.0f + expf(-gv));
    }

    float local_ss = 0.0f;
    for (int32_t v = threadIdx.x; v < hidden_vec; v += kNormThreads) {
        float mv[8], rv[8], hv[8];
        Vec8Traits<T>::unpack(moe_v[v], mv);
        Vec8Traits<T>::unpack(res_v[v], rv);
        if (sh_v != nullptr) {
            float sv[8];
            Vec8Traits<T>::unpack(sh_v[v], sv);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float scaled_s = ayaka::to_float<T>(ayaka::from_float<T>(g * sv[i]));
                const float mlp_out = ayaka::to_float<T>(ayaka::from_float<T>(mv[i] + scaled_s));
                hv[i] = ayaka::to_float<T>(ayaka::from_float<T>(rv[i] + mlp_out));
                local_ss = fmaf(hv[i], hv[i], local_ss);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                hv[i] = ayaka::to_float<T>(ayaka::from_float<T>(rv[i] + mv[i]));
                local_ss = fmaf(hv[i], hv[i], local_ss);
            }
        }
        res_v[v] = Vec8Traits<T>::pack(hv);
    }

    const float inv_rms = rsqrtf(block_reduce_sum(local_ss, smem_red) * inv_hidden + eps);

    for (int32_t v = threadIdx.x; v < hidden_vec; v += kNormThreads) {
        float hv[8], wv[8], ov[8];
        Vec8Traits<T>::unpack(res_v[v], hv);
        Vec8Traits<T>::unpack(w_v[v], wv);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ov[i] = hv[i] * inv_rms * (wv[i] + weight_offset);
        }
        out_v[v] = Vec8Traits<T>::pack(ov);
    }
}

__global__ void post_combine_rmsnorm_scalar_kernel(
    const void* __restrict__ moe_out,
    const void* __restrict__ shared_out,
    const void* __restrict__ shared_gate,
    void* __restrict__ residual,
    const void* __restrict__ norm_weight,
    void* __restrict__ out_normed,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    float weight_offset,
    int32_t dtype
) {
    ayaka::ptx::pdl_enter();
    const int32_t row = blockIdx.x;
    if (row >= num_rows) {
        return;
    }
    __shared__ float smem_red[kNormWarps];
    const int64_t base = static_cast<int64_t>(row) * hidden_size;
    float g = 1.0f;
    if (shared_out != nullptr && shared_gate != nullptr) {
        const float gv = ayaka::load_as_f32(shared_gate, row, dtype);
        g = 1.0f / (1.0f + expf(-gv));
    }

    float local_ss = 0.0f;
    for (int32_t d = threadIdx.x; d < hidden_size; d += kNormThreads) {
        const float mv = ayaka::load_as_f32(moe_out, base + d, dtype);
        const float rv = ayaka::load_as_f32(residual, base + d, dtype);
        float h = rv + mv;
        if (shared_out != nullptr) {
            const float sv = ayaka::load_as_f32(shared_out, base + d, dtype);
            h = rv + (mv + g * sv);
        }
        ayaka::store_from_f32(residual, base + d, h, dtype);
        const float hr = ayaka::load_as_f32(residual, base + d, dtype);
        local_ss = fmaf(hr, hr, local_ss);
    }
    const float inv_rms =
        rsqrtf(block_reduce_sum(local_ss, smem_red) / static_cast<float>(hidden_size) + eps);
    for (int32_t d = threadIdx.x; d < hidden_size; d += kNormThreads) {
        const float hr = ayaka::load_as_f32(residual, base + d, dtype);
        const float w = ayaka::load_as_f32(norm_weight, d, dtype) + weight_offset;
        ayaka::store_from_f32(out_normed, base + d, hr * inv_rms * w, dtype);
    }
}

template <typename T>
__global__ void fused_gated_rms_norm_warp_kernel(
    const void* __restrict__ x,
    const void* __restrict__ z,
    const void* __restrict__ weight,
    void* __restrict__ out,
    int32_t num_rows,
    int32_t hidden_vec,  // hidden_size / 8 <= 32
    float inv_hidden,
    float eps
) {
    ayaka::ptx::pdl_enter();
    const int32_t row = blockIdx.x;
    if (row >= num_rows) {
        return;
    }
    const int32_t lane = threadIdx.x;
    const int64_t row_vec_base = static_cast<int64_t>(row) * hidden_vec;
    const uint4* x_vec = reinterpret_cast<const uint4*>(x) + row_vec_base;
    const uint4* z_vec = reinterpret_cast<const uint4*>(z) + row_vec_base;
    const uint4* w_vec = reinterpret_cast<const uint4*>(weight);
    uint4* out_vec = reinterpret_cast<uint4*>(out) + row_vec_base;

    float xv[8], zv[8], wv[8];
    float local_ss = 0.0f;
    if (lane < hidden_vec) {
        Vec8Traits<T>::unpack(x_vec[lane], xv);
        Vec8Traits<T>::unpack(z_vec[lane], zv);
        Vec8Traits<T>::unpack(w_vec[lane], wv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            local_ss = fmaf(xv[i], xv[i], local_ss);
        }
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        local_ss += __shfl_xor_sync(0xFFFFFFFFu, local_ss, mask);
    }
    if (lane < hidden_vec) {
        const float inv_rms = rsqrtf(local_ss * inv_hidden + eps);
        float ov[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float normed = ayaka::to_float<T>(ayaka::from_float<T>(xv[i] * inv_rms));
            const float weighted = ayaka::to_float<T>(ayaka::from_float<T>(wv[i] * normed));
            const float zv_i = zv[i];
            const float silu_z = zv_i / (1.0f + expf(-zv_i));
            ov[i] = weighted * silu_z;
        }
        out_vec[lane] = Vec8Traits<T>::pack(ov);
    }
}

__global__ void fused_gated_rms_norm_scalar_kernel(
    const void* __restrict__ x,
    const void* __restrict__ z,
    const void* __restrict__ weight,
    void* __restrict__ out,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    int32_t dtype
) {
    ayaka::ptx::pdl_enter();
    const int32_t row = blockIdx.x;
    if (row >= num_rows) {
        return;
    }
    __shared__ float smem_red[kNormWarps];
    const int64_t base = static_cast<int64_t>(row) * hidden_size;
    float local_ss = 0.0f;
    for (int d = threadIdx.x; d < hidden_size; d += kNormThreads) {
        float v = ayaka::load_as_f32(x, base + d, dtype);
        local_ss = fmaf(v, v, local_ss);
    }
    const float inv_rms = rsqrtf(
        block_reduce_sum(local_ss, smem_red) / static_cast<float>(hidden_size) + eps
    );
    for (int d = threadIdx.x; d < hidden_size; d += kNormThreads) {
        const float xv = ayaka::load_as_f32(x, base + d, dtype);
        const float zv = ayaka::load_as_f32(z, base + d, dtype);
        const float wv = ayaka::load_as_f32(weight, d, dtype);
        const float silu_z = zv / (1.0f + expf(-zv));
        ayaka::store_from_f32(out, base + d, (xv * inv_rms * wv) * silu_z, dtype);
    }
}

__global__ void fused_gdn_gate_kernel(
    const void* __restrict__ a,
    const void* __restrict__ b,
    const void* __restrict__ a_log,
    const void* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int64_t total,
    int32_t num_heads,
    int32_t ab_dtype,
    int32_t param_dtype
) {
    ayaka::ptx::pdl_enter();
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int32_t h = static_cast<int32_t>(idx % num_heads);
    const float av = ayaka::load_as_f32(a, idx, ab_dtype);
    const float bv = ayaka::load_as_f32(b, idx, ab_dtype);
    const float alv = ayaka::load_as_f32(a_log, h, param_dtype);
    const float dtv = ayaka::load_as_f32(dt_bias, h, param_dtype);
    const float x = av + dtv;
    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
    g_out[idx] = -expf(alv) * sp;
    beta_out[idx] = 1.0f / (1.0f + expf(-bv));
}

template <typename T>
__global__ void fused_moe_weighted_sum_vec8_kernel(
    const void* __restrict__ values,
    const float* __restrict__ weights,
    void* __restrict__ out,
    int32_t num_rows,
    int32_t top_k,
    int32_t hidden_vec
) {
    ayaka::ptx::pdl_enter();
    const int32_t row = blockIdx.x;
    if (row >= num_rows) {
        return;
    }
    const uint4* val_vec = reinterpret_cast<const uint4*>(values);
    uint4* out_vec = reinterpret_cast<uint4*>(out) + static_cast<int64_t>(row) * hidden_vec;
    const int64_t row_k_base = static_cast<int64_t>(row) * top_k;
    for (int v = threadIdx.x; v < hidden_vec; v += blockDim.x) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < top_k; ++k) {
            const float w = weights[row_k_base + k];
            float elem[8];
            Vec8Traits<T>::unpack(val_vec[(row_k_base + k) * hidden_vec + v], elem);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = fmaf(elem[i], w, acc[i]);
            }
        }
        out_vec[v] = Vec8Traits<T>::pack(acc);
    }
}

__global__ void fused_moe_weighted_sum_scalar_kernel(
    const void* __restrict__ values,
    const float* __restrict__ weights,
    void* __restrict__ out,
    int32_t num_rows,
    int32_t top_k,
    int32_t hidden_size,
    int32_t dtype
) {
    ayaka::ptx::pdl_enter();
    const int32_t row = blockIdx.x;
    if (row >= num_rows) {
        return;
    }
    const int64_t row_k_base = static_cast<int64_t>(row) * top_k;
    const int64_t out_base = static_cast<int64_t>(row) * hidden_size;
    for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const float w = weights[row_k_base + k];
            const float val = ayaka::load_as_f32(values, (row_k_base + k) * hidden_size + d, dtype);
            acc = fmaf(val, w, acc);
        }
        ayaka::store_from_f32(out, out_base + d, acc, dtype);
    }
}

template <typename T>
__global__ void fused_silu_and_mul_vec8_kernel(
    const uint4* __restrict__ gate_up,
    uint4* __restrict__ out,
    int32_t num_rows,
    int32_t inter_vec  // inter_size / 8
) {
    ayaka::ptx::pdl_enter();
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
    ayaka::ptx::pdl_enter();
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
    ayaka::ptx::pdl_enter();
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
    ayaka::ptx::pdl_enter();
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

__device__ __forceinline__ float block_reduce_max(float val, float* smem_red) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, mask));
    }
    if (lane == 0) {
        smem_red[warp] = val;
    }
    __syncthreads();
    float best = (threadIdx.x < kNormWarps) ? smem_red[threadIdx.x] : -FLT_MAX;
    if (warp == 0) {
        #pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) {
            best = fmaxf(best, __shfl_xor_sync(0xFFFFFFFFu, best, mask));
        }
        if (lane == 0) {
            smem_red[0] = best;
        }
    }
    __syncthreads();
    const float result = smem_red[0];
    __syncthreads();
    return result;
}

template <int MAX_ITEMS>
__global__ void fused_moe_route_kernel(
    const void* __restrict__ logits,
    float* __restrict__ weights_out,
    int32_t* __restrict__ ids_out,
    int32_t num_rows,
    int32_t num_experts,
    int32_t top_k,
    int32_t renormalize,
    int32_t dtype
) {
    ayaka::ptx::pdl_enter();
    const int32_t row = blockIdx.x;
    if (row >= num_rows) {
        return;
    }
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int64_t row_base = static_cast<int64_t>(row) * num_experts;

    __shared__ float smem_red[kNormWarps];
    __shared__ float smem_v[kNormWarps];
    __shared__ int32_t smem_i[kNormWarps];
    __shared__ float sel_w[16];
    __shared__ int32_t sel_i[16];

    float probs[MAX_ITEMS];
    bool active[MAX_ITEMS];
    float local_max = -FLT_MAX;

    #pragma unroll
    for (int it = 0; it < MAX_ITEMS; ++it) {
        const int32_t e = tid + it * kNormThreads;
        if (e < num_experts) {
            const float lv = ayaka::load_as_f32(logits, row_base + e, dtype);
            probs[it] = lv;
            active[it] = true;
            local_max = fmaxf(local_max, lv);
        } else {
            probs[it] = -FLT_MAX;
            active[it] = false;
        }
    }
    const float row_max = block_reduce_max(local_max, smem_red);

    float local_sum = 0.0f;
    #pragma unroll
    for (int it = 0; it < MAX_ITEMS; ++it) {
        if (active[it]) {
            const float p = expf(probs[it] - row_max);
            probs[it] = p;
            local_sum += p;
        } else {
            probs[it] = 0.0f;
        }
    }
    const float inv_sum = 1.0f / block_reduce_sum(local_sum, smem_red);
    #pragma unroll
    for (int it = 0; it < MAX_ITEMS; ++it) {
        if (active[it]) {
            probs[it] *= inv_sum;
        }
    }

    for (int k = 0; k < top_k; ++k) {
        float best_v = -FLT_MAX;
        int32_t best_i = num_experts;
        #pragma unroll
        for (int it = 0; it < MAX_ITEMS; ++it) {
            if (active[it]) {
                update_argmax(probs[it], tid + it * kNormThreads, best_v, best_i);
            }
        }
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
            update_argmax(ov, oi, best_v, best_i);
        }
        if (lane == 0) {
            smem_v[warp] = best_v;
            smem_i[warp] = best_i;
        }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < kNormWarps) ? smem_v[lane] : -FLT_MAX;
            int32_t wi = (lane < kNormWarps) ? smem_i[lane] : num_experts;
            #pragma unroll
            for (int mask = 4; mask >= 1; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, mask);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, mask);
                update_argmax(ov, oi, wv, wi);
            }
            if (lane == 0) {
                sel_w[k] = wv;
                sel_i[k] = wi;
            }
        }
        __syncthreads();
        const int32_t chosen = sel_i[k];
        #pragma unroll
        for (int it = 0; it < MAX_ITEMS; ++it) {
            if (active[it] && (tid + it * kNormThreads) == chosen) {
                active[it] = false;
            }
        }
    }

    if (tid < top_k) {
        float w_val = sel_w[tid];
        if (renormalize != 0) {
            float w_sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                w_sum += sel_w[k];
            }
            w_val = w_val / w_sum;
        }
        const int64_t out_base = static_cast<int64_t>(row) * top_k;
        weights_out[out_base + tid] = w_val;
        ids_out[out_base + tid] = sel_i[tid];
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
    float weight_offset,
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
                ayaka::launch(fused_add_rms_norm_vec8_kernel<__nv_bfloat16, true>, num_rows, kNormThreads, cu_stream,
                        x, residual, weight, out, num_rows, hidden_vec, inv_hidden, eps,
                        weight_offset);
            } else {
                ayaka::launch(fused_add_rms_norm_vec8_kernel<__nv_bfloat16, false>, num_rows, kNormThreads, cu_stream,
                        x, nullptr, weight, out, num_rows, hidden_vec, inv_hidden, eps,
                        weight_offset);
            }
        } else {
            if (residual != nullptr) {
                ayaka::launch(fused_add_rms_norm_vec8_kernel<__half, true>, num_rows, kNormThreads, cu_stream,
                        x, residual, weight, out, num_rows, hidden_vec, inv_hidden, eps,
                        weight_offset);
            } else {
                ayaka::launch(fused_add_rms_norm_vec8_kernel<__half, false>, num_rows, kNormThreads, cu_stream,
                        x, nullptr, weight, out, num_rows, hidden_vec, inv_hidden, eps,
                        weight_offset);
            }
        }
    } else {
        ayaka::launch(fused_add_rms_norm_scalar_kernel, num_rows, kNormThreads, cu_stream,
            x, residual, weight, out, num_rows, hidden_size, eps, weight_offset, dtype);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_fused_add_rms_norm_offset(
    void* x,
    void* residual,
    const void* weight,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    float weight_offset,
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
        x, residual, weight, x, num_rows, hidden_size, eps, weight_offset, dtype,
        reinterpret_cast<cudaStream_t>(stream));
}

AYAKA_API int32_t ayaka_fused_rms_norm_offset(
    const void* x,
    const void* weight,
    void* out,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    float weight_offset,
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
        const_cast<void*>(x), nullptr, weight, out, num_rows, hidden_size, eps, weight_offset,
        dtype, reinterpret_cast<cudaStream_t>(stream));
}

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
    return ayaka_fused_add_rms_norm_offset(
        x, residual, weight, num_rows, hidden_size, eps, 0.0f, dtype, stream);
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
    return ayaka_fused_rms_norm_offset(
        x, weight, out, num_rows, hidden_size, eps, 0.0f, dtype, stream);
}

AYAKA_API int32_t ayaka_fused_gated_rms_norm(
    const void* x,
    const void* z,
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
    if (!x || !z || !weight || !out || hidden_size <= 0) {
        return -1;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int32_t hidden_vec = hidden_size >> 3;
    const bool can_warp_vec8 =
        (dtype == AYAKA_DTYPE_BF16 || dtype == AYAKA_DTYPE_FP16) &&
        ((hidden_size & 7) == 0) &&
        (hidden_vec <= 32) &&
        is_16b_aligned(x) &&
        is_16b_aligned(z) &&
        is_16b_aligned(weight) &&
        is_16b_aligned(out);
    if (can_warp_vec8) {
        const float inv_hidden = 1.0f / static_cast<float>(hidden_size);
        if (dtype == AYAKA_DTYPE_BF16) {
            ayaka::launch(fused_gated_rms_norm_warp_kernel<__nv_bfloat16>, num_rows, 32, cu_stream,
                x, z, weight, out, num_rows, hidden_vec, inv_hidden, eps);
        } else {
            ayaka::launch(fused_gated_rms_norm_warp_kernel<__half>, num_rows, 32, cu_stream,
                x, z, weight, out, num_rows, hidden_vec, inv_hidden, eps);
        }
    } else {
        ayaka::launch(fused_gated_rms_norm_scalar_kernel, num_rows, kNormThreads, cu_stream,
            x, z, weight, out, num_rows, hidden_size, eps, dtype);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

AYAKA_API int32_t ayaka_fused_gdn_gate(
    const void* a,
    const void* b,
    const void* a_log,
    const void* dt_bias,
    float* g_out,
    float* beta_out,
    int32_t num_rows,
    int32_t num_heads,
    int32_t ab_dtype,
    int32_t param_dtype,
    void* stream
) {
    if (num_rows <= 0) {
        return 0;
    }
    if (!a || !b || !a_log || !dt_bias || !g_out || !beta_out || num_heads <= 0) {
        return -1;
    }
    const int64_t total = static_cast<int64_t>(num_rows) * num_heads;
    const int threads = 128;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    ayaka::launch(fused_gdn_gate_kernel, blocks, threads, cu_stream,
        a, b, a_log, dt_bias, g_out, beta_out, total, num_heads, ab_dtype, param_dtype);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

AYAKA_API int32_t ayaka_fused_moe_route(
    const void* logits,
    float* weights_out,
    int32_t* ids_out,
    int32_t num_rows,
    int32_t num_experts,
    int32_t top_k,
    int32_t renormalize,
    int32_t dtype,
    void* stream
) {
    if (num_rows <= 0) {
        return 0;
    }
    if (
        !logits || !weights_out || !ids_out ||
        num_experts <= 0 || num_experts > 1024 ||
        top_k <= 0 || top_k > 16 || top_k > num_experts
    ) {
        return -1;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if (num_experts <= 256) {
        ayaka::launch(fused_moe_route_kernel<1>, num_rows, kNormThreads, cu_stream,
            logits, weights_out, ids_out, num_rows, num_experts, top_k, renormalize, dtype);
    } else if (num_experts <= 512) {
        ayaka::launch(fused_moe_route_kernel<2>, num_rows, kNormThreads, cu_stream,
            logits, weights_out, ids_out, num_rows, num_experts, top_k, renormalize, dtype);
    } else {
        ayaka::launch(fused_moe_route_kernel<4>, num_rows, kNormThreads, cu_stream,
            logits, weights_out, ids_out, num_rows, num_experts, top_k, renormalize, dtype);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

AYAKA_API int32_t ayaka_fused_moe_weighted_sum(
    const void* values,
    const float* weights,
    void* out,
    int32_t num_rows,
    int32_t top_k,
    int32_t hidden_size,
    int32_t dtype,
    void* stream
) {
    if (num_rows <= 0) {
        return 0;
    }
    if (!values || !weights || !out || top_k <= 0 || hidden_size <= 0) {
        return -1;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const bool can_vec8 =
        (dtype == AYAKA_DTYPE_BF16 || dtype == AYAKA_DTYPE_FP16) &&
        ((hidden_size & 7) == 0) &&
        is_16b_aligned(values) &&
        is_16b_aligned(out);
    if (can_vec8) {
        const int32_t hidden_vec = hidden_size >> 3;
        int threads = 32;
        while (threads < hidden_vec && threads < 256) {
            threads <<= 1;
        }
        if (dtype == AYAKA_DTYPE_BF16) {
            ayaka::launch(fused_moe_weighted_sum_vec8_kernel<__nv_bfloat16>, num_rows, threads, cu_stream,
                values, weights, out, num_rows, top_k, hidden_vec);
        } else {
            ayaka::launch(fused_moe_weighted_sum_vec8_kernel<__half>, num_rows, threads, cu_stream,
                values, weights, out, num_rows, top_k, hidden_vec);
        }
    } else {
        int threads = 32;
        while (threads < hidden_size && threads < 256) {
            threads <<= 1;
        }
        ayaka::launch(fused_moe_weighted_sum_scalar_kernel, num_rows, threads, cu_stream,
            values, weights, out, num_rows, top_k, hidden_size, dtype);
    }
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
            ayaka::launch(fused_silu_and_mul_vec8_kernel<__nv_bfloat16>, blocks, threads, cu_stream,
                reinterpret_cast<const uint4*>(gate_up),
                reinterpret_cast<uint4*>(out),
                num_rows,
                inter_vec);
        } else {
            ayaka::launch(fused_silu_and_mul_vec8_kernel<__half>, blocks, threads, cu_stream,
                reinterpret_cast<const uint4*>(gate_up),
                reinterpret_cast<uint4*>(out),
                num_rows,
                inter_vec);
        }
    } else {
        const int64_t total = static_cast<int64_t>(num_rows) * inter_size;
        const int threads = 256;
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        ayaka::launch(fused_silu_and_mul_scalar_kernel, blocks, threads, cu_stream,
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
        ayaka::launch(fused_argmax_vec8_kernel<__nv_bfloat16>, num_rows, kNormThreads, cu_stream,
            logits, out, num_rows, vocab_size);
    } else if (dtype == AYAKA_DTYPE_FP16) {
        ayaka::launch(fused_argmax_vec8_kernel<__half>, num_rows, kNormThreads, cu_stream,
            logits, out, num_rows, vocab_size);
    } else if (dtype == AYAKA_DTYPE_FP32) {
        ayaka::launch(fused_argmax_f32_kernel, num_rows, kNormThreads, cu_stream,
            reinterpret_cast<const float*>(logits), out, num_rows, vocab_size);
    } else {
        return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

AYAKA_API int32_t ayaka_post_combine_rmsnorm(
    const void* moe_out,
    const void* shared_out,
    const void* shared_gate,
    void* residual,
    const void* norm_weight,
    void* out_normed,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    float weight_offset,
    int32_t dtype,
    void* stream
) {
    if (num_rows <= 0) {
        return 0;
    }
    if (!moe_out || !residual || !norm_weight || !out_normed || hidden_size <= 0 ||
        out_normed == residual) {
        return -1;
    }
    if (dtype < 0 || dtype > AYAKA_DTYPE_FP32) {
        return -2;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const bool can_vec8 =
        (dtype == AYAKA_DTYPE_BF16 || dtype == AYAKA_DTYPE_FP16) &&
        ((hidden_size & 7) == 0) &&
        is_16b_aligned(moe_out) &&
        is_16b_aligned(residual) &&
        is_16b_aligned(norm_weight) &&
        is_16b_aligned(out_normed) &&
        (shared_out == nullptr || is_16b_aligned(shared_out));
    if (can_vec8) {
        const int32_t hidden_vec = hidden_size >> 3;
        const float inv_hidden = 1.0f / static_cast<float>(hidden_size);
        if (hidden_vec <= kNormThreads) {
            if (dtype == AYAKA_DTYPE_BF16) {
                ayaka::launch(post_combine_rmsnorm_vec8_reg_kernel<__nv_bfloat16, 1>, num_rows, kNormThreads, cu_stream,
                        moe_out, shared_out, shared_gate, residual, norm_weight, out_normed,
                        num_rows, hidden_vec, inv_hidden, eps, weight_offset);
            } else {
                ayaka::launch(post_combine_rmsnorm_vec8_reg_kernel<__half, 1>, num_rows, kNormThreads, cu_stream,
                        moe_out, shared_out, shared_gate, residual, norm_weight, out_normed,
                        num_rows, hidden_vec, inv_hidden, eps, weight_offset);
            }
        } else if (hidden_vec <= 2 * kNormThreads) {
            if (dtype == AYAKA_DTYPE_BF16) {
                ayaka::launch(post_combine_rmsnorm_vec8_reg_kernel<__nv_bfloat16, 2>, num_rows, kNormThreads, cu_stream,
                        moe_out, shared_out, shared_gate, residual, norm_weight, out_normed,
                        num_rows, hidden_vec, inv_hidden, eps, weight_offset);
            } else {
                ayaka::launch(post_combine_rmsnorm_vec8_reg_kernel<__half, 2>, num_rows, kNormThreads, cu_stream,
                        moe_out, shared_out, shared_gate, residual, norm_weight, out_normed,
                        num_rows, hidden_vec, inv_hidden, eps, weight_offset);
            }
        } else {
            if (dtype == AYAKA_DTYPE_BF16) {
                ayaka::launch(post_combine_rmsnorm_vec8_2pass_kernel<__nv_bfloat16>, num_rows, kNormThreads, cu_stream,
                        moe_out, shared_out, shared_gate, residual, norm_weight, out_normed,
                        num_rows, hidden_vec, inv_hidden, eps, weight_offset);
            } else {
                ayaka::launch(post_combine_rmsnorm_vec8_2pass_kernel<__half>, num_rows, kNormThreads, cu_stream,
                        moe_out, shared_out, shared_gate, residual, norm_weight, out_normed,
                        num_rows, hidden_vec, inv_hidden, eps, weight_offset);
            }
        }
    } else {
        ayaka::launch(post_combine_rmsnorm_scalar_kernel, num_rows, kNormThreads, cu_stream,
            moe_out, shared_out, shared_gate, residual, norm_weight, out_normed, num_rows,
            hidden_size, eps, weight_offset, dtype);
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
