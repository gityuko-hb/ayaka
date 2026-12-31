/*
 * MXFP8 (FP8 E4M3FN + UE8M0 block-32) Inkling 2 fused indexed MoE kernel.
 *
 * Interleaved gate/up rows with Inkling softcapped SwiGLU activation and fused
 * route-weighted down projection. Supports BF16, FP16, and FP32 compute dtypes
 * and any hidden/inner divisible by 32. Zero host sync, zero temporary dense
 * weight allocation, 100% CUDA-Graph capture safe.
 *
 * Compiled with --ftz=false so UE8M0=0 (2^-127) preserves subnormal precision.
 */

#include <math.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "inkling_moe_grouped.cuh"
#include "packed_gemm.cuh"

namespace {

using namespace ayaka::packed;

__device__ __forceinline__ float ue8m0_to_float(uint8_t exp_byte) {
    if (exp_byte == 0u) {
        return __uint_as_float(0x00400000u);  // 2^-127 (subnormal)
    }
    if (exp_byte == 255u) {
        return __uint_as_float(0x7FC00000u);  // NaN sentinel
    }
    return __uint_as_float(static_cast<uint32_t>(exp_byte) << 23);
}

__device__ __forceinline__ uint4 load_u4_safe(const uint8_t* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        return *reinterpret_cast<const uint4*>(ptr);
    }
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = static_cast<uint32_t>(ptr[4 * i + 0])
            | (static_cast<uint32_t>(ptr[4 * i + 1]) << 8)
            | (static_cast<uint32_t>(ptr[4 * i + 2]) << 16)
            | (static_cast<uint32_t>(ptr[4 * i + 3]) << 24);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

template <typename T>
__device__ __forceinline__ void load16_f32(const T* ptr, float out[16]) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        out[i] = ayaka::to_float<T>(ptr[i]);
    }
}

template <>
__device__ __forceinline__ void load16_f32<__nv_bfloat16>(const __nv_bfloat16* ptr, float out[16]) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
        const uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8);
        const uint32_t pairs[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = unpack_two_half<__nv_bfloat16>(pairs[i]);
            out[2 * i] = f.x;
            out[2 * i + 1] = f.y;
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        out[i] = __bfloat162float(ptr[i]);
    }
}

template <>
__device__ __forceinline__ void load16_f32<__half>(const __half* ptr, float out[16]) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
        const uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8);
        const uint32_t pairs[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = unpack_two_half<__half>(pairs[i]);
            out[2 * i] = f.x;
            out[2 * i + 1] = f.y;
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        out[i] = __half2float(ptr[i]);
    }
}

template <>
__device__ __forceinline__ void load16_f32<float>(const float* ptr, float out[16]) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        const float4* p4 = reinterpret_cast<const float4*>(ptr);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v = p4[i];
            out[4 * i + 0] = v.x;
            out[4 * i + 1] = v.y;
            out[4 * i + 2] = v.z;
            out[4 * i + 3] = v.w;
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        out[i] = ptr[i];
    }
}

__device__ __forceinline__ float dot16_fp8_f32(const uint4& w_u4, const float xv[16]) {
    const uint32_t words[4] = {w_u4.x, w_u4.y, w_u4.z, w_u4.w};
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t word = words[w];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint8_t fp8_b = static_cast<uint8_t>((word >> (b * 8)) & 0xFFu);
            acc = fmaf(ayaka::fp8_e4m3fn_to_f32(fp8_b), xv[w * 4 + b], acc);
        }
    }
    return acc;
}

__device__ __forceinline__ float inkling_swiglu(
    float g, float u, float gate_cap, float up_cap
) {
    const float cg = tanhf(g / gate_cap) * gate_cap;
    const float cu = tanhf(u / up_cap) * up_cap;
    const float sig = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g)));
    return cg * sig * cu;
}

template <typename T, int WARPS_PER_BLOCK>
__global__ void mxfp8_inkling_moe_gu_kernel(
    const T* __restrict__ x,
    const uint8_t* __restrict__ gu_weights,
    const uint8_t* __restrict__ gu_scales,
    const int32_t* __restrict__ expert_ids,
    T* __restrict__ act_buf,
    int64_t num_routes,
    int32_t top_k,
    int32_t hidden,
    int32_t inner,
    float gate_cap,
    float up_cap
) {
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t r = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (r >= inner) {
        return;
    }
    const int32_t k_blks = hidden >> 5;

    for (int64_t route = static_cast<int64_t>(blockIdx.y); route < num_routes; route += gridDim.y) {
        const int64_t tok = route / top_k;
        const int32_t e = expert_ids[route];
        const int64_t gate_row = static_cast<int64_t>(e) * (2 * static_cast<int64_t>(inner)) + (2 * r);

        const T* x_row = x + tok * hidden;
        const uint8_t* gw_row = gu_weights + gate_row * hidden;
        const uint8_t* uw_row = gw_row + hidden;
        const uint8_t* gs_row = gu_scales + gate_row * k_blks;
        const uint8_t* us_row = gs_row + k_blks;

        float g_acc = 0.0f;
        float u_acc = 0.0f;
        for (int32_t blk = lane; blk < k_blks; blk += 32) {
            const int64_t base = static_cast<int64_t>(blk) * 32;
            float x0[16];
            float x1[16];
            load16_f32<T>(x_row + base, x0);
            load16_f32<T>(x_row + base + 16, x1);

            const float gs = ue8m0_to_float(gs_row[blk]);
            const float us = ue8m0_to_float(us_row[blk]);
            const float gd = dot16_fp8_f32(load_u4_safe(gw_row + base), x0)
                + dot16_fp8_f32(load_u4_safe(gw_row + base + 16), x1);
            const float ud = dot16_fp8_f32(load_u4_safe(uw_row + base), x0)
                + dot16_fp8_f32(load_u4_safe(uw_row + base + 16), x1);
            g_acc = fmaf(gd, gs, g_acc);
            u_acc = fmaf(ud, us, u_acc);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, off);
            u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, off);
        }
        if (lane == 0) {
            act_buf[route * inner + r] =
                ayaka::from_float<T>(inkling_swiglu(g_acc, u_acc, gate_cap, up_cap));
        }
    }
}

template <typename T, int WARPS_PER_BLOCK>
__global__ void mxfp8_inkling_moe_down_kernel(
    const T* __restrict__ act_buf,
    const uint8_t* __restrict__ dn_weights,
    const uint8_t* __restrict__ dn_scales,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ route_weights,
    T* __restrict__ out,
    int64_t num_tokens,
    int32_t top_k,
    int32_t hidden,
    int32_t inner
) {
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= hidden) {
        return;
    }
    const int32_t in_blks = inner >> 5;

    for (int64_t tok = static_cast<int64_t>(blockIdx.y); tok < num_tokens; tok += gridDim.y) {
        float total = 0.0f;
        for (int32_t j = 0; j < top_k; ++j) {
            const int64_t route = tok * top_k + j;
            const int32_t e = expert_ids[route];
            const T* a_row = act_buf + route * inner;
            const int64_t dn_row = static_cast<int64_t>(e) * hidden + row;
            const uint8_t* dw_row = dn_weights + dn_row * inner;
            const uint8_t* ds_row = dn_scales + dn_row * in_blks;

            float acc = 0.0f;
            for (int32_t blk = lane; blk < in_blks; blk += 32) {
                const int64_t base = static_cast<int64_t>(blk) * 32;
                float a0[16];
                float a1[16];
                load16_f32<T>(a_row + base, a0);
                load16_f32<T>(a_row + base + 16, a1);
                const float ds = ue8m0_to_float(ds_row[blk]);
                const float dd = dot16_fp8_f32(load_u4_safe(dw_row + base), a0)
                    + dot16_fp8_f32(load_u4_safe(dw_row + base + 16), a1);
                acc = fmaf(dd, ds, acc);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            }
            if (lane == 0) {
                total = fmaf(acc, route_weights[route], total);
            }
        }
        if (lane == 0) {
            out[tok * hidden + row] = ayaka::from_float<T>(total);
        }
    }
}

template <typename T>
int32_t launch_mxfp8_inkling_moe(
    const void* x,
    const uint8_t* gu_weights,
    const uint8_t* gu_scales,
    const uint8_t* dn_weights,
    const uint8_t* dn_scales,
    const int32_t* expert_ids,
    const float* route_weights,
    void* act_buf,
    void* out,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden,
    int32_t inner,
    float gate_cap,
    float up_cap,
    cudaStream_t st
) {
    constexpr int kWarps = 4;
    const int64_t num_routes = static_cast<int64_t>(num_tokens) * static_cast<int64_t>(top_k);
    const uint32_t gu_grid_y = static_cast<uint32_t>(num_routes < 65535 ? num_routes : 65535);
    const uint32_t dn_grid_y = static_cast<uint32_t>(num_tokens < 65535 ? num_tokens : 65535);
    const dim3 gu_grid((inner + kWarps - 1) / kWarps, gu_grid_y);
    const dim3 dn_grid((hidden + kWarps - 1) / kWarps, dn_grid_y);
    mxfp8_inkling_moe_gu_kernel<T, kWarps><<<gu_grid, kWarps * 32, 0, st>>>(
        reinterpret_cast<const T*>(x), gu_weights, gu_scales,
        expert_ids, reinterpret_cast<T*>(act_buf),
        num_routes, top_k, hidden, inner, gate_cap, up_cap
    );
    mxfp8_inkling_moe_down_kernel<T, kWarps><<<dn_grid, kWarps * 32, 0, st>>>(
        reinterpret_cast<const T*>(act_buf), dn_weights, dn_scales,
        expert_ids, route_weights, reinterpret_cast<T*>(out),
        static_cast<int64_t>(num_tokens), top_k, hidden, inner
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

// MXFP8 rows for the grouped kernels: 32 weights are 32 bytes and one power-of-two scale.
struct GroupedMxfp8 {
    const uint8_t* weights;
    const uint8_t* scales;
    int32_t cols;

    static constexpr int kWeightBytes = 32;
    static constexpr int kScaleBytes = 1;
    static constexpr int kStageCols = 128;

    __device__ __forceinline__ void place(int32_t, const uint8_t* expert_weights, const uint8_t* expert_scales) {
        weights = expert_weights;
        scales = expert_scales;
    }
    __device__ __forceinline__ void select(int32_t e, int32_t rows, int32_t) {
        const int64_t row = static_cast<int64_t>(e) * rows;
        place(e, weights + row * cols, scales + row * (cols >> 5));
    }
    __device__ __forceinline__ float outer() const { return 1.0f; }
    __device__ __forceinline__ const uint8_t* weight_row(int32_t row) const {
        return weights + static_cast<int64_t>(row) * cols;
    }
    __device__ __forceinline__ const uint8_t* scale_row(int32_t row) const {
        return scales + static_cast<int64_t>(row) * (cols >> 5);
    }
    __device__ static __forceinline__ uint32_t pair(const uint8_t* w, const uint8_t* sc, int half, int at) {
        const uint32_t two = *reinterpret_cast<const uint16_t*>(w + half * 16 + at * 2);
        const float scale = ue8m0_to_float(sc[0]);
        return pack_two_half<__nv_bfloat16>(
            ayaka::fp8_e4m3fn_to_f32(static_cast<uint8_t>(two & 0xFFu)) * scale,
            ayaka::fp8_e4m3fn_to_f32(static_cast<uint8_t>(two >> 8)) * scale
        );
    }
};

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_mxfp8_inkling_moe_grouped(
    const void* x,
    const uint8_t* gu_weights,
    const uint8_t* gu_scales,
    const uint8_t* dn_weights,
    const uint8_t* dn_scales,
    const int32_t* sorted_experts,
    const int32_t* order,
    const int32_t* item_starts,
    const float* route_weights,
    void* act_buf,
    float* part_buf,
    void* out,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden,
    int32_t inner,
    int32_t num_items,
    float gate_cap,
    float up_cap,
    void* stream
) {
    if (num_tokens == 0) return 0;
    const ayaka::inkling_grouped::Launch args{
        x, sorted_experts, order, item_starts, route_weights, act_buf, part_buf, out,
        num_tokens, top_k, hidden, inner, num_items, gate_cap, up_cap
    };
    if (!gu_weights || !gu_scales || !dn_weights || !dn_scales ||
        ((reinterpret_cast<uintptr_t>(gu_weights) | reinterpret_cast<uintptr_t>(dn_weights)) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(gu_scales) | reinterpret_cast<uintptr_t>(dn_scales)) & 3u) != 0u ||
        ayaka::inkling_grouped::check(args) != 0) {
        return -1;
    }
    return ayaka::inkling_grouped::launch(
        args,
        GroupedMxfp8{gu_weights, gu_scales, hidden},
        GroupedMxfp8{dn_weights, dn_scales, inner},
        reinterpret_cast<cudaStream_t>(stream)
    );
}

AYAKA_API int32_t ayaka_mxfp8_inkling_moe_slots(
    const void* x,
    const void* const* item_weights,
    const int32_t* sorted_experts,
    const int32_t* order,
    const int32_t* item_starts,
    const float* route_weights,
    void* act_buf,
    float* part_buf,
    void* out,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden,
    int32_t inner,
    int32_t num_items,
    float gate_cap,
    float up_cap,
    void* stream
) {
    if (num_tokens == 0) return 0;
    const ayaka::inkling_grouped::Launch args{
        x, sorted_experts, order, item_starts, route_weights, act_buf, part_buf, out,
        num_tokens, top_k, hidden, inner, num_items, gate_cap, up_cap
    };
    if (!item_weights || ayaka::inkling_grouped::check(args, false) != 0) {
        return -1;
    }
    using Slotted = ayaka::inkling_grouped::Slotted<GroupedMxfp8>;
    const auto* table = reinterpret_cast<const uint8_t* const*>(item_weights);
    return ayaka::inkling_grouped::launch(
        args,
        Slotted{{nullptr, nullptr, hidden}, table, 0},
        Slotted{{nullptr, nullptr, inner}, table, 2},
        reinterpret_cast<cudaStream_t>(stream)
    );
}

AYAKA_API int32_t ayaka_mxfp8_inkling_moe(
    const void* x,
    const uint8_t* gu_weights,
    const uint8_t* gu_scales,
    const uint8_t* dn_weights,
    const uint8_t* dn_scales,
    const int32_t* expert_ids,
    const float* route_weights,
    void* act_buf,
    void* out,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden,
    int32_t inner,
    float gate_cap,
    float up_cap,
    int32_t dtype_code,
    void* stream
) {
    if (num_tokens == 0) return 0;
    if (!x || !gu_weights || !gu_scales || !dn_weights || !dn_scales ||
        !expert_ids || !route_weights || !act_buf || !out ||
        num_tokens < 0 || top_k <= 0 || hidden <= 0 || inner <= 0 ||
        (hidden % 32) != 0 || (inner % 32) != 0) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == AYAKA_DTYPE_BF16) {
        return launch_mxfp8_inkling_moe<__nv_bfloat16>(
            x, gu_weights, gu_scales, dn_weights, dn_scales,
            expert_ids, route_weights, act_buf, out,
            num_tokens, top_k, hidden, inner, gate_cap, up_cap, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP16) {
        return launch_mxfp8_inkling_moe<__half>(
            x, gu_weights, gu_scales, dn_weights, dn_scales,
            expert_ids, route_weights, act_buf, out,
            num_tokens, top_k, hidden, inner, gate_cap, up_cap, st
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP32) {
        return launch_mxfp8_inkling_moe<float>(
            x, gu_weights, gu_scales, dn_weights, dn_scales,
            expert_ids, route_weights, act_buf, out,
            num_tokens, top_k, hidden, inner, gate_cap, up_cap, st
        );
    }
    return -2;
}

}  // extern "C"
