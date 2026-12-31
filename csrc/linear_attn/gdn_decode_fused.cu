/*
 * Single-kernel fused Gated DeltaNet (GDN) decode step.
 *
 * Replaces 7 separate launches and 6 intermediate HBM round-trips per GDN layer:
 *   1. fused_gdn_gate (a, b, a_log, dt_bias -> g, beta)
 *   2. causal_conv1d + SiLU (mixed_raw, conv1d_weight, conv_state -> q, k, v)
 *   3. 3x contiguous split copies (q, k, v)
 *   4. gated_delta_rule (L2-norm q/k, scale q, decay + rank-1 update FP32 ssm_state -> y)
 *   5. fused_gated_rms_norm (rms_norm(y) * norm_weight * silu(z) -> out)
 *
 * Grid: (num_k_heads, batch). Each block owns one key head `hk` and all `group = HV / HK` value
 * heads sharing `hk`, so `conv_state` updates for shared q/k channels execute once with zero
 * inter-block race condition. Fast float4 register-resident path keeps the FP32 ssm_state tile in
 * registers across the decay + kv_mem + rank-1 update + query dot (exact 1 read + 1 write of HBM).
 *
 * Slot <= 0 is padding: writes zeros to `out` and never reads or mutates conv_state or ssm_state.
 * 100% CUDA-Graph-safe (reads state_slots on device, zero host synchronization).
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

constexpr int32_t kFastThreads = 256;
constexpr int32_t kFastWarps = kFastThreads / 32;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int32_t mask = 16; mask >= 1; mask >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem_warps) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) {
        smem_warps[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        float w = (lane < kFastWarps) ? smem_warps[lane] : 0.0f;
#pragma unroll
        for (int32_t mask = kFastWarps / 2; mask >= 1; mask >>= 1) {
            w += __shfl_xor_sync(0xFFFFFFFFu, w, mask);
        }
        if (lane == 0) {
            smem_warps[0] = w;
        }
    }
    __syncthreads();
    return smem_warps[0];
}

__device__ __forceinline__ float load_as_f32_ldg(const void* __restrict__ base, int64_t idx, int32_t dtype) {
    if (dtype == AYAKA_DTYPE_BF16) {
        return __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(base) + idx));
    }
    if (dtype == AYAKA_DTYPE_FP16) {
        return __half2float(__ldg(reinterpret_cast<const __half*>(base) + idx));
    }
    return __ldg(reinterpret_cast<const float*>(base) + idx);
}

// Vectorized 4-tap conv1d helpers (64-bit uint2 for BF16/FP16, 128-bit float4 for FP32).
template <typename T>
__device__ __forceinline__ void load4_typed_ldg(const T* __restrict__ src, float (&out)[4]);

template <>
__device__ __forceinline__ void load4_typed_ldg<__nv_bfloat16>(const __nv_bfloat16* __restrict__ src, float (&out)[4]) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src));
    const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    out[0] = p0.x; out[1] = p0.y; out[2] = p1.x; out[3] = p1.y;
}

template <>
__device__ __forceinline__ void load4_typed_ldg<__half>(const __half* __restrict__ src, float (&out)[4]) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src));
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    out[0] = p0.x; out[1] = p0.y; out[2] = p1.x; out[3] = p1.y;
}

template <>
__device__ __forceinline__ void load4_typed_ldg<float>(const float* __restrict__ src, float (&out)[4]) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(src));
    out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
}

__device__ __forceinline__ void load4_state(const void* __restrict__ base, int64_t off, int32_t dtype, float (&out)[4]) {
    if (dtype == AYAKA_DTYPE_BF16) {
        const uint2 raw = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(base) + off);
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        out[0] = p0.x; out[1] = p0.y; out[2] = p1.x; out[3] = p1.y;
    } else if (dtype == AYAKA_DTYPE_FP16) {
        const uint2 raw = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(base) + off);
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        out[0] = p0.x; out[1] = p0.y; out[2] = p1.x; out[3] = p1.y;
    } else {
        const float4 v = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(base) + off);
        out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
    }
}

__device__ __forceinline__ void store4_state(void* __restrict__ base, int64_t off, int32_t dtype, const float (&v)[4]) {
    if (dtype == AYAKA_DTYPE_BF16) {
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
        uint2 raw;
        raw.x = *reinterpret_cast<const uint32_t*>(&p0);
        raw.y = *reinterpret_cast<const uint32_t*>(&p1);
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(base) + off) = raw;
    } else if (dtype == AYAKA_DTYPE_FP16) {
        const __half2 p0 = __floats2half2_rn(v[0], v[1]);
        const __half2 p1 = __floats2half2_rn(v[2], v[3]);
        uint2 raw;
        raw.x = *reinterpret_cast<const uint32_t*>(&p0);
        raw.y = *reinterpret_cast<const uint32_t*>(&p1);
        *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(base) + off) = raw;
    } else {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(base) + off) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

template <typename T>
__device__ __forceinline__ float conv1d_step_channel(
    const T* __restrict__ mixed_raw_row,
    const T* __restrict__ conv1d_weight,
    const T* __restrict__ conv1d_bias,
    void* __restrict__ conv_state,
    int32_t conv_state_dtype,
    int64_t slot,
    int32_t conv_dim,
    int32_t c,
    int32_t kernel_size
) {
    const int64_t state_base = (slot * static_cast<int64_t>(conv_dim) + c) * kernel_size;
    const T* w = conv1d_weight + static_cast<int64_t>(c) * kernel_size;
    float acc = 0.0f;
    const bool vec4_ok =
        (kernel_size == 4) &&
        (((reinterpret_cast<uintptr_t>(conv_state) | reinterpret_cast<uintptr_t>(conv1d_weight)) & 15u) == 0u);
    if (vec4_ok) {
        float st[4];
        float wt[4];
        load4_state(conv_state, state_base, conv_state_dtype, st);
        load4_typed_ldg<T>(w, wt);
        const float x_val = ayaka::to_float<T>(__ldg(&mixed_raw_row[c]));
        const float shifted[4] = {st[1], st[2], st[3], x_val};
        store4_state(conv_state, state_base, conv_state_dtype, shifted);
        acc = fmaf(shifted[0], wt[0],
              fmaf(shifted[1], wt[1],
              fmaf(shifted[2], wt[2], shifted[3] * wt[3])));
    } else {
        for (int32_t tap = 0; tap + 1 < kernel_size; ++tap) {
            const float val = ayaka::load_as_f32(conv_state, state_base + tap + 1, conv_state_dtype);
            ayaka::store_from_f32(conv_state, state_base + tap, val, conv_state_dtype);
            acc = fmaf(val, ayaka::to_float<T>(__ldg(&w[tap])), acc);
        }
        const float x_val = ayaka::to_float<T>(__ldg(&mixed_raw_row[c]));
        ayaka::store_from_f32(conv_state, state_base + kernel_size - 1, x_val, conv_state_dtype);
        acc = fmaf(x_val, ayaka::to_float<T>(__ldg(&w[kernel_size - 1])), acc);
    }
    if (conv1d_bias != nullptr) {
        acc += ayaka::to_float<T>(__ldg(&conv1d_bias[c]));
    }
    const float y = acc / (1.0f + expf(-acc));
    return ayaka::to_float<T>(ayaka::from_float<T>(y));
}

// Helper: read-only conv1d + SiLU on ALREADY-shifted conv_state[slot, c, 0..K-1].
template <typename T>
__device__ __forceinline__ float conv1d_eval_shifted_channel(
    const T* __restrict__ conv1d_weight,
    const T* __restrict__ conv1d_bias,
    const void* __restrict__ conv_state,
    int32_t conv_state_dtype,
    int64_t slot,
    int32_t conv_dim,
    int32_t c,
    int32_t kernel_size
) {
    const int64_t state_base = (slot * static_cast<int64_t>(conv_dim) + c) * kernel_size;
    const T* w = conv1d_weight + static_cast<int64_t>(c) * kernel_size;
    float acc = 0.0f;
    const bool vec4_ok =
        (kernel_size == 4) &&
        (((reinterpret_cast<uintptr_t>(conv_state) | reinterpret_cast<uintptr_t>(conv1d_weight)) & 15u) == 0u);
    if (vec4_ok) {
        float st[4];
        float wt[4];
        load4_state(conv_state, state_base, conv_state_dtype, st);
        load4_typed_ldg<T>(w, wt);
        acc = fmaf(st[0], wt[0], fmaf(st[1], wt[1], fmaf(st[2], wt[2], st[3] * wt[3])));
    } else {
        for (int32_t tap = 0; tap < kernel_size; ++tap) {
            const float val = ayaka::load_as_f32(conv_state, state_base + tap, conv_state_dtype);
            acc = fmaf(val, ayaka::to_float<T>(__ldg(&w[tap])), acc);
        }
    }
    if (conv1d_bias != nullptr) {
        acc += ayaka::to_float<T>(__ldg(&conv1d_bias[c]));
    }
    const float y = acc / (1.0f + expf(-acc));
    return ayaka::to_float<T>(ayaka::from_float<T>(y));
}

// Read-only conv1d + SiLU on UNSHIFTED conv_state[slot, c, 1..K-1] + mixed_raw_row[c].
// Optionally captures the 4 shifted taps into `out_shifted` so the last-reader CTA can commit
// conv_state without re-reading global memory.
template <typename T>
__device__ __forceinline__ float conv1d_eval_unshifted_channel(
    const T* __restrict__ mixed_raw_row,
    const T* __restrict__ conv1d_weight,
    const T* __restrict__ conv1d_bias,
    const void* __restrict__ conv_state,
    int32_t conv_state_dtype,
    int64_t slot,
    int32_t conv_dim,
    int32_t c,
    int32_t kernel_size,
    float (&out_shifted)[4]
) {
    const int64_t state_base = (slot * static_cast<int64_t>(conv_dim) + c) * kernel_size;
    const T* w = conv1d_weight + static_cast<int64_t>(c) * kernel_size;
    float acc = 0.0f;
    const float x_val = ayaka::to_float<T>(__ldg(&mixed_raw_row[c]));
    const bool vec4_ok =
        (kernel_size == 4) &&
        (((reinterpret_cast<uintptr_t>(conv_state) | reinterpret_cast<uintptr_t>(conv1d_weight)) & 15u) == 0u);
    if (vec4_ok) {
        float st[4];
        float wt[4];
        load4_state(conv_state, state_base, conv_state_dtype, st);
        load4_typed_ldg<T>(w, wt);
        out_shifted[0] = st[1];
        out_shifted[1] = st[2];
        out_shifted[2] = st[3];
        out_shifted[3] = x_val;
        acc = fmaf(out_shifted[0], wt[0],
              fmaf(out_shifted[1], wt[1],
              fmaf(out_shifted[2], wt[2], out_shifted[3] * wt[3])));
    } else {
        for (int32_t tap = 0; tap + 1 < kernel_size; ++tap) {
            const float val = ayaka::load_as_f32(conv_state, state_base + tap + 1, conv_state_dtype);
            acc = fmaf(val, ayaka::to_float<T>(__ldg(&w[tap])), acc);
        }
        acc = fmaf(x_val, ayaka::to_float<T>(__ldg(&w[kernel_size - 1])), acc);
    }
    if (conv1d_bias != nullptr) {
        acc += ayaka::to_float<T>(__ldg(&conv1d_bias[c]));
    }
    const float y = acc / (1.0f + expf(-acc));
    return ayaka::to_float<T>(ayaka::from_float<T>(y));
}

// Tiny race-free shift kernel for shared q/k conv_state channels when launching 1 block per v_head
// (used when batch * num_k_heads < 32 and num_v_heads > num_k_heads to double SM parallelism on B=1).
template <typename T>
__global__ void gdn_shift_qk_conv_state_kernel(
    const T* __restrict__ mixed_raw,
    void* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    int32_t num_k_heads,
    int32_t key_head_dim,
    int32_t conv_dim,
    int32_t kernel_size,
    int32_t conv_state_dtype
) {
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t slot = state_slots[row];
    if (slot <= 0) {
        return;
    }
    const int32_t qk_dim = 2 * num_k_heads * key_head_dim;
    const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
    if (c >= qk_dim) {
        return;
    }
    const int64_t state_base = (static_cast<int64_t>(slot) * conv_dim + c) * kernel_size;
    for (int32_t tap = 0; tap + 1 < kernel_size; ++tap) {
        const float val = ayaka::load_as_f32(conv_state, state_base + tap + 1, conv_state_dtype);
        ayaka::store_from_f32(conv_state, state_base + tap, val, conv_state_dtype);
    }
    const float x_val = ayaka::to_float<T>(mixed_raw[static_cast<int64_t>(row) * conv_dim + c]);
    ayaka::store_from_f32(conv_state, state_base + kernel_size - 1, x_val, conv_state_dtype);
}

// Per-v_head register-resident float4 kernel: grid = (num_v_heads, batch), doubling SM count on B=1
// when HV > HK. When qk_counters != nullptr (single-launch Last-Reader-Writes), reads unshifted q/k
// conv_state read-only and the last CTA of each (row, hk) group writes the shifted q/k conv_state
// and resets its counter to 0 (eliminating gdn_shift_qk_conv_state_kernel).
template <typename T, int32_t DV_VEC, int32_t K_ROWS, int32_t BLOCK_THREADS>
__global__ void gdn_decode_fused_vhead_vec4_kernel(
    const T* __restrict__ mixed_raw,
    const T* __restrict__ z,
    const T* __restrict__ a,
    const T* __restrict__ b,
    const void* __restrict__ a_log,
    const void* __restrict__ dt_bias,
    const T* __restrict__ conv1d_weight,
    const T* __restrict__ conv1d_bias,
    const void* __restrict__ norm_weight,
    void* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    const int32_t* __restrict__ state_slots,
    int32_t* __restrict__ qk_counters,
    T* __restrict__ out,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t key_head_dim,
    int32_t conv_kernel_size,
    float scale,
    float norm_eps,
    int32_t use_qk_l2norm,
    int32_t conv_state_dtype,
    int32_t gate_param_dtype,
    int32_t norm_weight_dtype
) {
    constexpr int32_t DV = DV_VEC * 4;
    constexpr int32_t kSplits = BLOCK_THREADS / DV_VEC;
    constexpr int32_t kRedStride = DV_VEC + 1;
    constexpr int32_t kWarps = BLOCK_THREADS / 32;
    static_assert(BLOCK_THREADS % DV_VEC == 0, "BLOCK_THREADS must be divisible by DV_VEC");

    const int32_t hv = static_cast<int32_t>(blockIdx.x);
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t group = num_v_heads / num_k_heads;
    const int32_t hk = hv / group;
    const int32_t slot = state_slots[row];

    if (slot <= 0) {
        const T zero_t = ayaka::from_float<T>(0.0f);
        T* out_row = out + (static_cast<int64_t>(row) * num_v_heads + hv) * DV;
        for (int32_t d = tid; d < DV; d += BLOCK_THREADS) {
            out_row[d] = zero_t;
        }
        return;
    }

    const int32_t key_dim = num_k_heads * key_head_dim;
    const int32_t value_dim = num_v_heads * DV;
    const int32_t conv_dim = 2 * key_dim + value_dim;
    const T* mixed_row = mixed_raw + static_cast<int64_t>(row) * conv_dim;

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_v[DV];
    __shared__ float s_norm_w[DV];
    __shared__ float4 s_red_v4[kSplits * kRedStride];
    __shared__ float4 s_delta_v4[DV_VEC];
    __shared__ float s_warp[kWarps];
    __shared__ float s_decay;
    __shared__ float s_beta;
    __shared__ int32_t s_qk_arrived;

    auto reduce_sum = [&](float val) -> float {
        const int32_t lane = tid & 31;
        const int32_t warp = tid >> 5;
        val = warp_reduce_sum(val);
        if (lane == 0) {
            s_warp[warp] = val;
        }
        __syncthreads();
        if (warp == 0) {
            float w = (lane < kWarps) ? s_warp[lane] : 0.0f;
#pragma unroll
            for (int32_t mask = kWarps / 2; mask >= 1; mask >>= 1) {
                w += __shfl_xor_sync(0xFFFFFFFFu, w, mask);
            }
            if (lane == 0) {
                s_warp[0] = w;
            }
        }
        __syncthreads();
        return s_warp[0];
    };

    // Load norm_weight, eval q/k (unshifted if single-launch, else already shifted), update v conv_state, compute gates.
    if (tid < DV) {
        s_norm_w[tid] = load_as_f32_ldg(norm_weight, tid, norm_weight_dtype);
    }
    float qk_shifted[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int32_t qk_chan = -1;
    if (BLOCK_THREADS >= 512 && key_head_dim <= 128 && DV <= 128) {
        if (tid < key_head_dim) {
            qk_chan = hk * key_head_dim + tid;
            s_q[tid] = (qk_counters != nullptr)
                ? conv1d_eval_unshifted_channel<T>(
                    mixed_row, conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
                    slot, conv_dim, qk_chan, conv_kernel_size, qk_shifted)
                : conv1d_eval_shifted_channel<T>(
                    conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
                    slot, conv_dim, qk_chan, conv_kernel_size);
        } else if (tid >= 128 && tid < 128 + key_head_dim) {
            const int32_t dk = tid - 128;
            qk_chan = key_dim + hk * key_head_dim + dk;
            s_k[dk] = (qk_counters != nullptr)
                ? conv1d_eval_unshifted_channel<T>(
                    mixed_row, conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
                    slot, conv_dim, qk_chan, conv_kernel_size, qk_shifted)
                : conv1d_eval_shifted_channel<T>(
                    conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
                    slot, conv_dim, qk_chan, conv_kernel_size);
        } else if (tid >= 256 && tid < 256 + DV) {
            const int32_t dv = tid - 256;
            s_v[dv] = conv1d_step_channel<T>(
                mixed_row, conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
                slot, conv_dim, 2 * key_dim + hv * DV + dv, conv_kernel_size);
        }
    } else {
        for (int32_t dk = tid; dk < key_head_dim; dk += BLOCK_THREADS) {
            const int32_t cq = hk * key_head_dim + dk;
            const int32_t ck = key_dim + hk * key_head_dim + dk;
            float dummy[4];
            s_q[dk] = (qk_counters != nullptr)
                ? conv1d_eval_unshifted_channel<T>(
                    mixed_row, conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
                    slot, conv_dim, cq, conv_kernel_size, dummy)
                : conv1d_eval_shifted_channel<T>(
                    conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
                    slot, conv_dim, cq, conv_kernel_size);
            s_k[dk] = (qk_counters != nullptr)
                ? conv1d_eval_unshifted_channel<T>(
                    mixed_row, conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
                    slot, conv_dim, ck, conv_kernel_size, dummy)
                : conv1d_eval_shifted_channel<T>(
                    conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
                    slot, conv_dim, ck, conv_kernel_size);
        }
        for (int32_t dv = tid; dv < DV; dv += BLOCK_THREADS) {
            s_v[dv] = conv1d_step_channel<T>(
                mixed_row, conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
                slot, conv_dim, 2 * key_dim + hv * DV + dv, conv_kernel_size);
        }
    }
    if (tid == 0) {
        const int64_t ab_idx = static_cast<int64_t>(row) * num_v_heads + hv;
        const float av = ayaka::to_float<T>(a[ab_idx]);
        const float bv = ayaka::to_float<T>(b[ab_idx]);
        const float alv = load_as_f32_ldg(a_log, hv, gate_param_dtype);
        const float dtv = load_as_f32_ldg(dt_bias, hv, gate_param_dtype);
        const float gx = av + dtv;
        const float sp = (gx > 20.0f) ? gx : log1pf(expf(gx));
        s_decay = expf(-expf(alv) * sp);
        s_beta = 1.0f / (1.0f + expf(-bv));
    }
    __syncthreads();

    // Last-Reader-Writes: once all `group` v-head CTAs sharing (row, hk) finish reading old
    // conv_state, the last CTA commits the shifted q/k conv_state and resets its counter to 0.
    if (qk_counters != nullptr) {
        const int32_t cnt_idx = row * num_k_heads + hk;
        __threadfence();
        if (tid == 0) {
            s_qk_arrived = ayaka::ptx::atomic_add_acquire(&qk_counters[cnt_idx], 1) + 1;
        }
        __syncthreads();
        if (s_qk_arrived == group) {
            if (tid == 0) {
                qk_counters[cnt_idx] = 0;
            }
            if (BLOCK_THREADS >= 512 && key_head_dim <= 128 && DV <= 128 && conv_kernel_size == 4 &&
                ((reinterpret_cast<uintptr_t>(conv_state) | reinterpret_cast<uintptr_t>(conv1d_weight)) & 15u) == 0u) {
                if (qk_chan >= 0) {
                    const int64_t sb = (static_cast<int64_t>(slot) * conv_dim + qk_chan) * 4;
                    store4_state(conv_state, sb, conv_state_dtype, qk_shifted);
                }
            } else {
                for (int32_t dk = tid; dk < key_head_dim; dk += BLOCK_THREADS) {
                    const int32_t cq = hk * key_head_dim + dk;
                    const int32_t ck = key_dim + hk * key_head_dim + dk;
                    const int64_t sbq = (static_cast<int64_t>(slot) * conv_dim + cq) * conv_kernel_size;
                    const int64_t sbk = (static_cast<int64_t>(slot) * conv_dim + ck) * conv_kernel_size;
                    for (int32_t tap = 0; tap + 1 < conv_kernel_size; ++tap) {
                        ayaka::store_from_f32(
                            conv_state, sbq + tap,
                            ayaka::load_as_f32(conv_state, sbq + tap + 1, conv_state_dtype),
                            conv_state_dtype);
                        ayaka::store_from_f32(
                            conv_state, sbk + tap,
                            ayaka::load_as_f32(conv_state, sbk + tap + 1, conv_state_dtype),
                            conv_state_dtype);
                    }
                    ayaka::store_from_f32(
                        conv_state, sbq + conv_kernel_size - 1,
                        ayaka::to_float<T>(mixed_row[cq]), conv_state_dtype);
                    ayaka::store_from_f32(
                        conv_state, sbk + conv_kernel_size - 1,
                        ayaka::to_float<T>(mixed_row[ck]), conv_state_dtype);
                }
            }
        }
    }

    if (use_qk_l2norm) {
        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (int32_t dk = tid; dk < key_head_dim; dk += BLOCK_THREADS) {
            q_ss = fmaf(s_q[dk], s_q[dk], q_ss);
            k_ss = fmaf(s_k[dk], s_k[dk], k_ss);
        }
        const float inv_q = rsqrtf(reduce_sum(q_ss) + 1e-6f) * scale;
        const float inv_k = rsqrtf(reduce_sum(k_ss) + 1e-6f);
        for (int32_t dk = tid; dk < key_head_dim; dk += BLOCK_THREADS) {
            s_q[dk] *= inv_q;
            s_k[dk] *= inv_k;
        }
    } else {
        for (int32_t dk = tid; dk < key_head_dim; dk += BLOCK_THREADS) {
            s_q[dk] *= scale;
        }
    }
    __syncthreads();

    const int32_t lane_v = tid % DV_VEC;
    const int32_t lane_k = tid / DV_VEC;
    float4* s_ptr = reinterpret_cast<float4*>(
        ssm_state + (static_cast<int64_t>(slot) * num_v_heads + hv) * key_head_dim * DV);
    const float decay = s_decay;
    float4 s_reg[K_ROWS];
    float4 kv_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

#pragma unroll
    for (int32_t r = 0; r < K_ROWS; ++r) {
        const int32_t dk = lane_k * K_ROWS + r;
        if (dk < key_head_dim) {
            float4 sv = s_ptr[static_cast<int64_t>(dk) * DV_VEC + lane_v];
            sv.x *= decay;
            sv.y *= decay;
            sv.z *= decay;
            sv.w *= decay;
            s_reg[r] = sv;
            const float kv = s_k[dk];
            kv_part.x = fmaf(sv.x, kv, kv_part.x);
            kv_part.y = fmaf(sv.y, kv, kv_part.y);
            kv_part.z = fmaf(sv.z, kv, kv_part.z);
            kv_part.w = fmaf(sv.w, kv, kv_part.w);
        }
    }
    s_red_v4[lane_k * kRedStride + lane_v] = kv_part;
    __syncthreads();

    if (tid < DV_VEC) {
        float4 kv_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int32_t s = 0; s < kSplits; ++s) {
            const float4 p = s_red_v4[s * kRedStride + tid];
            kv_tot.x += p.x;
            kv_tot.y += p.y;
            kv_tot.z += p.z;
            kv_tot.w += p.w;
        }
        const float beta = s_beta;
        const int32_t dv0 = tid * 4;
        s_delta_v4[tid] = make_float4(
            (s_v[dv0 + 0] - kv_tot.x) * beta,
            (s_v[dv0 + 1] - kv_tot.y) * beta,
            (s_v[dv0 + 2] - kv_tot.z) * beta,
            (s_v[dv0 + 3] - kv_tot.w) * beta
        );
    }
    __syncthreads();

    const float4 d4 = s_delta_v4[lane_v];
    float4 y_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int32_t r = 0; r < K_ROWS; ++r) {
        const int32_t dk = lane_k * K_ROWS + r;
        if (dk < key_head_dim) {
            float4 sv = s_reg[r];
            const float kv = s_k[dk];
            const float qv = s_q[dk];
            sv.x = fmaf(kv, d4.x, sv.x);
            sv.y = fmaf(kv, d4.y, sv.y);
            sv.z = fmaf(kv, d4.z, sv.z);
            sv.w = fmaf(kv, d4.w, sv.w);
            s_ptr[static_cast<int64_t>(dk) * DV_VEC + lane_v] = sv;
            y_part.x = fmaf(sv.x, qv, y_part.x);
            y_part.y = fmaf(sv.y, qv, y_part.y);
            y_part.z = fmaf(sv.z, qv, y_part.z);
            y_part.w = fmaf(sv.w, qv, y_part.w);
        }
    }
    s_red_v4[lane_k * kRedStride + lane_v] = y_part;
    __syncthreads();

    float y_t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float local_ss = 0.0f;
    if (tid < DV_VEC) {
        float4 y_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int32_t s = 0; s < kSplits; ++s) {
            const float4 p = s_red_v4[s * kRedStride + tid];
            y_tot.x += p.x;
            y_tot.y += p.y;
            y_tot.z += p.z;
            y_tot.w += p.w;
        }
        y_t[0] = ayaka::to_float<T>(ayaka::from_float<T>(y_tot.x));
        y_t[1] = ayaka::to_float<T>(ayaka::from_float<T>(y_tot.y));
        y_t[2] = ayaka::to_float<T>(ayaka::from_float<T>(y_tot.z));
        y_t[3] = ayaka::to_float<T>(ayaka::from_float<T>(y_tot.w));
        local_ss = fmaf(y_t[0], y_t[0],
                   fmaf(y_t[1], y_t[1],
                   fmaf(y_t[2], y_t[2], y_t[3] * y_t[3])));
    }
    const float inv_rms = rsqrtf(reduce_sum(local_ss) / static_cast<float>(DV) + norm_eps);
    if (tid < DV_VEC) {
        const int64_t row_hv_base = (static_cast<int64_t>(row) * num_v_heads + hv) * DV;
        const int32_t dv0 = tid * 4;
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t dv = dv0 + i;
            const float normed = ayaka::to_float<T>(ayaka::from_float<T>(y_t[i] * inv_rms));
            const float weighted =
                ayaka::to_float<T>(ayaka::from_float<T>(s_norm_w[dv] * normed));
            const float zv = ayaka::to_float<T>(z[row_hv_base + dv]);
            const float silu_z = zv / (1.0f + expf(-zv));
            out[row_hv_base + dv] = ayaka::from_float<T>(weighted * silu_z);
        }
    }
}

// Fast register-resident float4 kernel for standard GDN shapes (DV = DV_VEC * 4, DK <= K_ROWS * kSplits).
// Each thread holds `K_ROWS` float4 rows of `ssm_state` in registers: 1 coalesced read + 1 coalesced write.
template <typename T, int32_t DV_VEC, int32_t K_ROWS>
__global__ void gdn_decode_fused_vec4_kernel(
    const T* __restrict__ mixed_raw,
    const T* __restrict__ z,
    const T* __restrict__ a,
    const T* __restrict__ b,
    const void* __restrict__ a_log,
    const void* __restrict__ dt_bias,
    const T* __restrict__ conv1d_weight,
    const T* __restrict__ conv1d_bias,
    const void* __restrict__ norm_weight,
    void* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    const int32_t* __restrict__ state_slots,
    T* __restrict__ out,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t key_head_dim,
    int32_t conv_kernel_size,
    float scale,
    float norm_eps,
    int32_t use_qk_l2norm,
    int32_t conv_state_dtype,
    int32_t gate_param_dtype,
    int32_t norm_weight_dtype
) {
    constexpr int32_t DV = DV_VEC * 4;
    constexpr int32_t kSplits = kFastThreads / DV_VEC;
    constexpr int32_t kRedStride = DV_VEC + 1;
    static_assert(kFastThreads % DV_VEC == 0, "kFastThreads must be divisible by DV_VEC");

    const int32_t hk = static_cast<int32_t>(blockIdx.x);
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t group = num_v_heads / num_k_heads;
    const int32_t hv_start = hk * group;
    const int32_t slot = state_slots[row];

    // Padding slot (slot <= 0): zero output, do not touch conv_state or ssm_state.
    if (slot <= 0) {
        const T zero_t = ayaka::from_float<T>(0.0f);
        for (int32_t g_idx = 0; g_idx < group; ++g_idx) {
            const int32_t hv = hv_start + g_idx;
            T* out_row = out + (static_cast<int64_t>(row) * num_v_heads + hv) * DV;
            for (int32_t d = tid; d < DV; d += kFastThreads) {
                out_row[d] = zero_t;
            }
        }
        return;
    }

    const int32_t key_dim = num_k_heads * key_head_dim;
    const int32_t value_dim = num_v_heads * DV;
    const int32_t conv_dim = 2 * key_dim + value_dim;
    const T* mixed_row = mixed_raw + static_cast<int64_t>(row) * conv_dim;

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_v[DV];
    __shared__ float s_norm_w[DV];
    __shared__ float4 s_red_v4[kSplits * kRedStride];
    __shared__ float4 s_delta_v4[DV_VEC];
    __shared__ float s_warp[kFastWarps];
    __shared__ float s_decay;
    __shared__ float s_beta;

    // Load norm_weight once for all value heads in this key-head group.
    for (int32_t d = tid; d < DV; d += kFastThreads) {
        s_norm_w[d] = load_as_f32_ldg(norm_weight, d, norm_weight_dtype);
    }

    // Step 1: Causal conv1d + SiLU for q and k (once per key head -> 100% race-free!).
    if (key_head_dim <= 128) {
        if (tid < key_head_dim) {
            const int32_t cq = hk * key_head_dim + tid;
            s_q[tid] = conv1d_step_channel<T>(
                mixed_row, conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
                slot, conv_dim, cq, conv_kernel_size);
        } else if (tid < 2 * key_head_dim) {
            const int32_t dk = tid - key_head_dim;
            const int32_t ck = key_dim + hk * key_head_dim + dk;
            s_k[dk] = conv1d_step_channel<T>(
                mixed_row, conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
                slot, conv_dim, ck, conv_kernel_size);
        }
    } else {
        for (int32_t dk = tid; dk < key_head_dim; dk += kFastThreads) {
            const int32_t cq = hk * key_head_dim + dk;
            s_q[dk] = conv1d_step_channel<T>(
                mixed_row, conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
                slot, conv_dim, cq, conv_kernel_size);
            const int32_t ck = key_dim + hk * key_head_dim + dk;
            s_k[dk] = conv1d_step_channel<T>(
                mixed_row, conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
                slot, conv_dim, ck, conv_kernel_size);
        }
    }
    __syncthreads();

    // Step 2: Optional L2-norm of q and k, and scale q.
    if (use_qk_l2norm) {
        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (int32_t dk = tid; dk < key_head_dim; dk += kFastThreads) {
            const float qv = s_q[dk];
            const float kv = s_k[dk];
            q_ss = fmaf(qv, qv, q_ss);
            k_ss = fmaf(kv, kv, k_ss);
        }
        const float inv_q = rsqrtf(block_reduce_sum(q_ss, s_warp) + 1e-6f) * scale;
        const float inv_k = rsqrtf(block_reduce_sum(k_ss, s_warp) + 1e-6f);
        for (int32_t dk = tid; dk < key_head_dim; dk += kFastThreads) {
            s_q[dk] *= inv_q;
            s_k[dk] *= inv_k;
        }
    } else {
        for (int32_t dk = tid; dk < key_head_dim; dk += kFastThreads) {
            s_q[dk] *= scale;
        }
    }
    __syncthreads();

    const int32_t lane_v = tid % DV_VEC;
    const int32_t lane_k = tid / DV_VEC;

    // Step 3: Process each value head in this key-head group.
    for (int32_t g_idx = 0; g_idx < group; ++g_idx) {
        const int32_t hv = hv_start + g_idx;

        // 3a. Causal conv1d + SiLU for v[hv, :] and GDN scalar gates (decay, beta).
        for (int32_t dv = tid; dv < DV; dv += kFastThreads) {
            const int32_t cv = 2 * key_dim + hv * DV + dv;
            s_v[dv] = conv1d_step_channel<T>(
                mixed_row, conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
                slot, conv_dim, cv, conv_kernel_size);
        }
        if (tid == 0) {
            const int64_t ab_idx = static_cast<int64_t>(row) * num_v_heads + hv;
            const float av = ayaka::to_float<T>(a[ab_idx]);
            const float bv = ayaka::to_float<T>(b[ab_idx]);
            const float alv = load_as_f32_ldg(a_log, hv, gate_param_dtype);
            const float dtv = load_as_f32_ldg(dt_bias, hv, gate_param_dtype);
            const float gx = av + dtv;
            const float sp = (gx > 20.0f) ? gx : log1pf(expf(gx));
            const float g_val = -expf(alv) * sp;
            s_decay = expf(g_val);
            s_beta = 1.0f / (1.0f + expf(-bv));
        }
        __syncthreads();

        // 3b. Load ssm_state into registers (100% coalesced float4), apply decay, partial kv_mem.
        float4* s_ptr = reinterpret_cast<float4*>(
            ssm_state + (static_cast<int64_t>(slot) * num_v_heads + hv) * key_head_dim * DV);
        const float decay = s_decay;
        float4 s_reg[K_ROWS];
        float4 kv_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

#pragma unroll
        for (int32_t r = 0; r < K_ROWS; ++r) {
            const int32_t dk = lane_k * K_ROWS + r;
            if (dk < key_head_dim) {
                float4 sv = s_ptr[static_cast<int64_t>(dk) * DV_VEC + lane_v];
                sv.x *= decay;
                sv.y *= decay;
                sv.z *= decay;
                sv.w *= decay;
                s_reg[r] = sv;
                const float kv = s_k[dk];
                kv_part.x = fmaf(sv.x, kv, kv_part.x);
                kv_part.y = fmaf(sv.y, kv, kv_part.y);
                kv_part.z = fmaf(sv.z, kv, kv_part.z);
                kv_part.w = fmaf(sv.w, kv, kv_part.w);
            }
        }
        s_red_v4[lane_k * kRedStride + lane_v] = kv_part;
        __syncthreads();

        // 3c. Reduce kv_mem across kSplits and compute delta = (v - kv_mem) * beta.
        if (tid < DV_VEC) {
            float4 kv_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int32_t s = 0; s < kSplits; ++s) {
                const float4 p = s_red_v4[s * kRedStride + tid];
                kv_tot.x += p.x;
                kv_tot.y += p.y;
                kv_tot.z += p.z;
                kv_tot.w += p.w;
            }
            const float beta = s_beta;
            const int32_t dv0 = tid * 4;
            s_delta_v4[tid] = make_float4(
                (s_v[dv0 + 0] - kv_tot.x) * beta,
                (s_v[dv0 + 1] - kv_tot.y) * beta,
                (s_v[dv0 + 2] - kv_tot.z) * beta,
                (s_v[dv0 + 3] - kv_tot.w) * beta
            );
        }
        __syncthreads();

        // 3d. Rank-1 state update in registers, coalesced float4 store, partial y = S_new^T q.
        const float4 d4 = s_delta_v4[lane_v];
        float4 y_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int32_t r = 0; r < K_ROWS; ++r) {
            const int32_t dk = lane_k * K_ROWS + r;
            if (dk < key_head_dim) {
                float4 sv = s_reg[r];
                const float kv = s_k[dk];
                const float qv = s_q[dk];
                sv.x = fmaf(kv, d4.x, sv.x);
                sv.y = fmaf(kv, d4.y, sv.y);
                sv.z = fmaf(kv, d4.z, sv.z);
                sv.w = fmaf(kv, d4.w, sv.w);
                s_ptr[static_cast<int64_t>(dk) * DV_VEC + lane_v] = sv;
                y_part.x = fmaf(sv.x, qv, y_part.x);
                y_part.y = fmaf(sv.y, qv, y_part.y);
                y_part.z = fmaf(sv.z, qv, y_part.z);
                y_part.w = fmaf(sv.w, qv, y_part.w);
            }
        }
        s_red_v4[lane_k * kRedStride + lane_v] = y_part;
        __syncthreads();

        // 3e. Reduce y across kSplits + fused gated RMSNorm -> out[row, hv, :].
        float y_t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float local_ss = 0.0f;
        if (tid < DV_VEC) {
            float4 y_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int32_t s = 0; s < kSplits; ++s) {
                const float4 p = s_red_v4[s * kRedStride + tid];
                y_tot.x += p.x;
                y_tot.y += p.y;
                y_tot.z += p.z;
                y_tot.w += p.w;
            }
            y_t[0] = ayaka::to_float<T>(ayaka::from_float<T>(y_tot.x));
            y_t[1] = ayaka::to_float<T>(ayaka::from_float<T>(y_tot.y));
            y_t[2] = ayaka::to_float<T>(ayaka::from_float<T>(y_tot.z));
            y_t[3] = ayaka::to_float<T>(ayaka::from_float<T>(y_tot.w));
            local_ss = fmaf(y_t[0], y_t[0],
                       fmaf(y_t[1], y_t[1],
                       fmaf(y_t[2], y_t[2], y_t[3] * y_t[3])));
        }
        const float inv_rms = rsqrtf(block_reduce_sum(local_ss, s_warp) / static_cast<float>(DV) + norm_eps);
        if (tid < DV_VEC) {
            const int64_t row_hv_base = (static_cast<int64_t>(row) * num_v_heads + hv) * DV;
            const int32_t dv0 = tid * 4;
#pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t dv = dv0 + i;
                const float normed = ayaka::to_float<T>(ayaka::from_float<T>(y_t[i] * inv_rms));
                const float weighted =
                    ayaka::to_float<T>(ayaka::from_float<T>(s_norm_w[dv] * normed));
                const float zv = ayaka::to_float<T>(z[row_hv_base + dv]);
                const float silu_z = zv / (1.0f + expf(-zv));
                out[row_hv_base + dv] = ayaka::from_float<T>(weighted * silu_z);
            }
        }
        __syncthreads();
    }
}

// Portable fallback for arbitrary (DK, DV, K) shapes (e.g. small test geometries or non-multiple-of-4 DV).
template <typename T>
__global__ void gdn_decode_fused_generic_kernel(
    const T* __restrict__ mixed_raw,
    const T* __restrict__ z,
    const T* __restrict__ a,
    const T* __restrict__ b,
    const void* __restrict__ a_log,
    const void* __restrict__ dt_bias,
    const T* __restrict__ conv1d_weight,
    const T* __restrict__ conv1d_bias,
    const void* __restrict__ norm_weight,
    void* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    const int32_t* __restrict__ state_slots,
    T* __restrict__ out,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t key_head_dim,
    int32_t value_head_dim,
    int32_t conv_kernel_size,
    float scale,
    float norm_eps,
    int32_t use_qk_l2norm,
    int32_t conv_state_dtype,
    int32_t gate_param_dtype,
    int32_t norm_weight_dtype
) {
    const int32_t hk = static_cast<int32_t>(blockIdx.x);
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t group = num_v_heads / num_k_heads;
    const int32_t hv_start = hk * group;
    const int32_t slot = state_slots[row];

    if (slot <= 0) {
        const T zero_t = ayaka::from_float<T>(0.0f);
        for (int32_t g_idx = 0; g_idx < group; ++g_idx) {
            const int32_t hv = hv_start + g_idx;
            T* out_row = out + (static_cast<int64_t>(row) * num_v_heads + hv) * value_head_dim;
            for (int32_t d = tid; d < value_head_dim; d += kFastThreads) {
                out_row[d] = zero_t;
            }
        }
        return;
    }

    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_k = s_q + key_head_dim;
    float* s_v = s_k + key_head_dim;
    float* s_y = s_v + value_head_dim;
    float* s_warp = s_y + value_head_dim;
    __shared__ float s_decay;
    __shared__ float s_beta;

    const int32_t key_dim = num_k_heads * key_head_dim;
    const int32_t value_dim = num_v_heads * value_head_dim;
    const int32_t conv_dim = 2 * key_dim + value_dim;
    const T* mixed_row = mixed_raw + static_cast<int64_t>(row) * conv_dim;

    for (int32_t dk = tid; dk < key_head_dim; dk += kFastThreads) {
        s_q[dk] = conv1d_step_channel<T>(
            mixed_row, conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
            slot, conv_dim, hk * key_head_dim + dk, conv_kernel_size);
        s_k[dk] = conv1d_step_channel<T>(
            mixed_row, conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
            slot, conv_dim, key_dim + hk * key_head_dim + dk, conv_kernel_size);
    }
    __syncthreads();

    if (use_qk_l2norm) {
        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (int32_t dk = tid; dk < key_head_dim; dk += kFastThreads) {
            q_ss = fmaf(s_q[dk], s_q[dk], q_ss);
            k_ss = fmaf(s_k[dk], s_k[dk], k_ss);
        }
        const float inv_q = rsqrtf(block_reduce_sum(q_ss, s_warp) + 1e-6f) * scale;
        const float inv_k = rsqrtf(block_reduce_sum(k_ss, s_warp) + 1e-6f);
        for (int32_t dk = tid; dk < key_head_dim; dk += kFastThreads) {
            s_q[dk] *= inv_q;
            s_k[dk] *= inv_k;
        }
    } else {
        for (int32_t dk = tid; dk < key_head_dim; dk += kFastThreads) {
            s_q[dk] *= scale;
        }
    }
    __syncthreads();

    for (int32_t g_idx = 0; g_idx < group; ++g_idx) {
        const int32_t hv = hv_start + g_idx;
        for (int32_t dv = tid; dv < value_head_dim; dv += kFastThreads) {
            s_v[dv] = conv1d_step_channel<T>(
                mixed_row, conv1d_weight, conv1d_bias, conv_state, conv_state_dtype,
                slot, conv_dim, 2 * key_dim + hv * value_head_dim + dv, conv_kernel_size);
        }
        if (tid == 0) {
            const int64_t ab_idx = static_cast<int64_t>(row) * num_v_heads + hv;
            const float av = ayaka::to_float<T>(a[ab_idx]);
            const float bv = ayaka::to_float<T>(b[ab_idx]);
            const float alv = load_as_f32_ldg(a_log, hv, gate_param_dtype);
            const float dtv = load_as_f32_ldg(dt_bias, hv, gate_param_dtype);
            const float gx = av + dtv;
            const float sp = (gx > 20.0f) ? gx : log1pf(expf(gx));
            s_decay = expf(-expf(alv) * sp);
            s_beta = 1.0f / (1.0f + expf(-bv));
        }
        __syncthreads();

        float* s_mat =
            ssm_state + (static_cast<int64_t>(slot) * num_v_heads + hv) * key_head_dim * value_head_dim;
        const float decay = s_decay;
        const float beta = s_beta;
        float local_ss = 0.0f;
        for (int32_t dv = tid; dv < value_head_dim; dv += kFastThreads) {
            float kv_mem = 0.0f;
            for (int32_t dk = 0; dk < key_head_dim; ++dk) {
                const int64_t idx = static_cast<int64_t>(dk) * value_head_dim + dv;
                const float decayed = s_mat[idx] * decay;
                s_mat[idx] = decayed;
                kv_mem = fmaf(decayed, s_k[dk], kv_mem);
            }
            const float delta = (s_v[dv] - kv_mem) * beta;
            float yv = 0.0f;
            for (int32_t dk = 0; dk < key_head_dim; ++dk) {
                const int64_t idx = static_cast<int64_t>(dk) * value_head_dim + dv;
                const float updated = fmaf(s_k[dk], delta, s_mat[idx]);
                s_mat[idx] = updated;
                yv = fmaf(updated, s_q[dk], yv);
            }
            const float yt = ayaka::to_float<T>(ayaka::from_float<T>(yv));
            s_y[dv] = yt;
            local_ss = fmaf(yt, yt, local_ss);
        }
        const float inv_rms =
            rsqrtf(block_reduce_sum(local_ss, s_warp) / static_cast<float>(value_head_dim) + norm_eps);
        const int64_t row_hv_base = (static_cast<int64_t>(row) * num_v_heads + hv) * value_head_dim;
        for (int32_t dv = tid; dv < value_head_dim; dv += kFastThreads) {
            const float normed = ayaka::to_float<T>(ayaka::from_float<T>(s_y[dv] * inv_rms));
            const float nw = ayaka::load_as_f32(norm_weight, dv, norm_weight_dtype);
            const float weighted = ayaka::to_float<T>(ayaka::from_float<T>(nw * normed));
            const float zv = ayaka::to_float<T>(z[row_hv_base + dv]);
            const float silu_z = zv / (1.0f + expf(-zv));
            out[row_hv_base + dv] = ayaka::from_float<T>(weighted * silu_z);
        }
        __syncthreads();
    }
}

template <typename T>
int32_t launch_gdn_decode_fused_typed(
    const void* mixed_raw,
    const void* z,
    const void* a,
    const void* b,
    const void* a_log,
    const void* dt_bias,
    const void* conv1d_weight,
    const void* conv1d_bias,
    const void* norm_weight,
    void* conv_state,
    float* ssm_state,
    const int32_t* state_slots,
    int32_t* counters,
    void* out,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t key_head_dim,
    int32_t value_head_dim,
    int32_t conv_kernel_size,
    float scale,
    float norm_eps,
    int32_t use_qk_l2norm,
    int32_t conv_state_dtype,
    int32_t gate_param_dtype,
    int32_t norm_weight_dtype,
    cudaStream_t stream
) {
    const dim3 grid(static_cast<uint32_t>(num_k_heads), static_cast<uint32_t>(batch));
    const auto* mr = reinterpret_cast<const T*>(mixed_raw);
    const auto* zp = reinterpret_cast<const T*>(z);
    const auto* ap = reinterpret_cast<const T*>(a);
    const auto* bp = reinterpret_cast<const T*>(b);
    const auto* cw = reinterpret_cast<const T*>(conv1d_weight);
    const auto* cb = reinterpret_cast<const T*>(conv1d_bias);
    auto* op = reinterpret_cast<T*>(out);

    const bool ssm_aligned = (reinterpret_cast<uintptr_t>(ssm_state) & 15u) == 0u;
    if (ssm_aligned && value_head_dim == 128 && key_head_dim <= 128) {
        if (num_v_heads > num_k_heads && batch * num_k_heads < 32) {
            if (counters == nullptr) {
                const int32_t conv_dim = 2 * num_k_heads * key_head_dim + num_v_heads * value_head_dim;
                const int32_t qk_dim = 2 * num_k_heads * key_head_dim;
                const dim3 shift_grid(static_cast<uint32_t>((qk_dim + 255) / 256),
                                      static_cast<uint32_t>(batch));
                gdn_shift_qk_conv_state_kernel<T><<<shift_grid, 256, 0, stream>>>(
                    mr, conv_state, state_slots, num_k_heads, key_head_dim, conv_dim, conv_kernel_size,
                    conv_state_dtype);
            }
            const dim3 vgrid(static_cast<uint32_t>(num_v_heads), static_cast<uint32_t>(batch));
            gdn_decode_fused_vhead_vec4_kernel<T, 32, 8, 512><<<vgrid, 512, 0, stream>>>(
                mr, zp, ap, bp, a_log, dt_bias, cw, cb, norm_weight, conv_state, ssm_state,
                state_slots, counters, op, num_k_heads, num_v_heads, key_head_dim, conv_kernel_size, scale,
                norm_eps, use_qk_l2norm, conv_state_dtype, gate_param_dtype, norm_weight_dtype);
        } else {
            gdn_decode_fused_vec4_kernel<T, 32, 16><<<grid, kFastThreads, 0, stream>>>(
                mr, zp, ap, bp, a_log, dt_bias, cw, cb, norm_weight, conv_state, ssm_state,
                state_slots, op, num_k_heads, num_v_heads, key_head_dim, conv_kernel_size, scale,
                norm_eps, use_qk_l2norm, conv_state_dtype, gate_param_dtype, norm_weight_dtype);
        }
    } else if (ssm_aligned && value_head_dim == 64 && key_head_dim <= 128) {
        gdn_decode_fused_vec4_kernel<T, 16, 8><<<grid, kFastThreads, 0, stream>>>(
            mr, zp, ap, bp, a_log, dt_bias, cw, cb, norm_weight, conv_state, ssm_state,
            state_slots, op, num_k_heads, num_v_heads, key_head_dim, conv_kernel_size, scale,
            norm_eps, use_qk_l2norm, conv_state_dtype, gate_param_dtype, norm_weight_dtype);
    } else if (ssm_aligned && value_head_dim == 256 && key_head_dim <= 128) {
        gdn_decode_fused_vec4_kernel<T, 64, 32><<<grid, kFastThreads, 0, stream>>>(
            mr, zp, ap, bp, a_log, dt_bias, cw, cb, norm_weight, conv_state, ssm_state,
            state_slots, op, num_k_heads, num_v_heads, key_head_dim, conv_kernel_size, scale,
            norm_eps, use_qk_l2norm, conv_state_dtype, gate_param_dtype, norm_weight_dtype);
    } else {
        const size_t smem_bytes =
            static_cast<size_t>(2 * key_head_dim + 2 * value_head_dim + kFastWarps) * sizeof(float);
        gdn_decode_fused_generic_kernel<T><<<grid, kFastThreads, smem_bytes, stream>>>(
            mr, zp, ap, bp, a_log, dt_bias, cw, cb, norm_weight, conv_state, ssm_state,
            state_slots, op, num_k_heads, num_v_heads, key_head_dim, value_head_dim,
            conv_kernel_size, scale, norm_eps, use_qk_l2norm, conv_state_dtype, gate_param_dtype,
            norm_weight_dtype);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // namespace

extern "C" AYAKA_API int32_t ayaka_gdn_decode_fused_ex(
    const void* mixed_raw,
    const void* z,
    const void* a,
    const void* b,
    const void* a_log,
    const void* dt_bias,
    const void* conv1d_weight,
    const void* conv1d_bias,
    const void* norm_weight,
    void* conv_state,
    float* ssm_state,
    const int32_t* state_slots,
    int32_t* counters,
    void* out,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t key_head_dim,
    int32_t value_head_dim,
    int32_t conv_kernel_size,
    float scale,
    float norm_eps,
    int32_t use_qk_l2norm,
    int32_t dtype,
    int32_t conv_state_dtype,
    int32_t gate_param_dtype,
    int32_t norm_weight_dtype,
    void* stream
) {
    if (batch <= 0) {
        return 0;
    }
    if (!mixed_raw || !z || !a || !b || !a_log || !dt_bias || !conv1d_weight || !norm_weight ||
        !conv_state || !ssm_state || !state_slots || !out || num_k_heads <= 0 || num_v_heads <= 0 ||
        (num_v_heads % num_k_heads) != 0 || key_head_dim <= 0 || value_head_dim <= 0 ||
        conv_kernel_size <= 0) {
        return -1;
    }
    if (dtype < 0 || dtype > AYAKA_DTYPE_FP32 || conv_state_dtype < 0 ||
        conv_state_dtype > AYAKA_DTYPE_FP32 || gate_param_dtype < 0 ||
        gate_param_dtype > AYAKA_DTYPE_FP32 || norm_weight_dtype < 0 ||
        norm_weight_dtype > AYAKA_DTYPE_FP32) {
        return -2;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if (dtype == AYAKA_DTYPE_BF16) {
        return launch_gdn_decode_fused_typed<__nv_bfloat16>(
            mixed_raw, z, a, b, a_log, dt_bias, conv1d_weight, conv1d_bias, norm_weight,
            conv_state, ssm_state, state_slots, counters, out, batch, num_k_heads, num_v_heads, key_head_dim,
            value_head_dim, conv_kernel_size, scale, norm_eps, use_qk_l2norm, conv_state_dtype,
            gate_param_dtype, norm_weight_dtype, cu_stream);
    }
    if (dtype == AYAKA_DTYPE_FP16) {
        return launch_gdn_decode_fused_typed<__half>(
            mixed_raw, z, a, b, a_log, dt_bias, conv1d_weight, conv1d_bias, norm_weight,
            conv_state, ssm_state, state_slots, counters, out, batch, num_k_heads, num_v_heads, key_head_dim,
            value_head_dim, conv_kernel_size, scale, norm_eps, use_qk_l2norm, conv_state_dtype,
            gate_param_dtype, norm_weight_dtype, cu_stream);
    }
    return launch_gdn_decode_fused_typed<float>(
        mixed_raw, z, a, b, a_log, dt_bias, conv1d_weight, conv1d_bias, norm_weight,
        conv_state, ssm_state, state_slots, counters, out, batch, num_k_heads, num_v_heads, key_head_dim,
        value_head_dim, conv_kernel_size, scale, norm_eps, use_qk_l2norm, conv_state_dtype,
        gate_param_dtype, norm_weight_dtype, cu_stream);
}

extern "C" AYAKA_API int32_t ayaka_gdn_decode_fused(
    const void* mixed_raw,
    const void* z,
    const void* a,
    const void* b,
    const void* a_log,
    const void* dt_bias,
    const void* conv1d_weight,
    const void* conv1d_bias,
    const void* norm_weight,
    void* conv_state,
    float* ssm_state,
    const int32_t* state_slots,
    void* out,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t key_head_dim,
    int32_t value_head_dim,
    int32_t conv_kernel_size,
    float scale,
    float norm_eps,
    int32_t use_qk_l2norm,
    int32_t dtype,
    int32_t conv_state_dtype,
    int32_t gate_param_dtype,
    int32_t norm_weight_dtype,
    void* stream
) {
    return ayaka_gdn_decode_fused_ex(
        mixed_raw, z, a, b, a_log, dt_bias, conv1d_weight, conv1d_bias, norm_weight,
        conv_state, ssm_state, state_slots, nullptr, out, batch, num_k_heads, num_v_heads,
        key_head_dim, value_head_dim, conv_kernel_size, scale, norm_eps, use_qk_l2norm,
        dtype, conv_state_dtype, gate_param_dtype, norm_weight_dtype, stream);
}
