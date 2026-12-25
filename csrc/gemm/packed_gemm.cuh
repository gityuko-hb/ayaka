#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"

// Shared SM80+ Tensor Core (m16n8k16) and cp.async helpers for packed GEMM kernels.
namespace ayaka::packed {

template <typename T>
__device__ __forceinline__ uint32_t pack_two_half(float v0, float v1);

template <>
__device__ __forceinline__ uint32_t pack_two_half<__nv_bfloat16>(float v0, float v1) {
    __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
    return *reinterpret_cast<const uint32_t*>(&p);
}

template <>
__device__ __forceinline__ uint32_t pack_two_half<__half>(float v0, float v1) {
    __half2 p = __floats2half2_rn(v0, v1);
    return *reinterpret_cast<const uint32_t*>(&p);
}

template <typename T>
__device__ __forceinline__ uint32_t scale_pair(uint32_t pair_bits, T s);

template <>
__device__ __forceinline__ uint32_t scale_pair<__nv_bfloat16>(uint32_t pair_bits, __nv_bfloat16 s) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(&pair_bits);
    __nv_bfloat162 s2 = __bfloat162bfloat162(s);
    __nv_bfloat162 out = __hmul2(p, s2);
    return *reinterpret_cast<const uint32_t*>(&out);
#else
    __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(&pair_bits);
    float2 f = __bfloat1622float2(p);
    float sf = __bfloat162float(s);
    return pack_two_half<__nv_bfloat16>(f.x * sf, f.y * sf);
#endif
}

template <>
__device__ __forceinline__ uint32_t scale_pair<__half>(uint32_t pair_bits, __half s) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __half2 p = *reinterpret_cast<const __half2*>(&pair_bits);
    __half2 s2 = __half2half2(s);
    __half2 out = __hmul2(p, s2);
    return *reinterpret_cast<const uint32_t*>(&out);
#else
    __half2 p = *reinterpret_cast<const __half2*>(&pair_bits);
    float2 f = __half22float2(p);
    float sf = __half2float(s);
    return pack_two_half<__half>(f.x * sf, f.y * sf);
#endif
}

template <typename T>
__device__ __forceinline__ float2 unpack_two_half(uint32_t pair_bits);

template <>
__device__ __forceinline__ float2 unpack_two_half<__nv_bfloat16>(uint32_t pair_bits) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pair_bits));
}

template <>
__device__ __forceinline__ float2 unpack_two_half<__half>(uint32_t pair_bits) {
    return __half22float2(*reinterpret_cast<const __half2*>(&pair_bits));
}

template <typename T>
__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
template <>
__device__ __forceinline__ void mma_m16n8k16<__nv_bfloat16>(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

template <>
__device__ __forceinline__ void mma_m16n8k16<__half>(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr, bool valid) {
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = valid ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(dst), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}
#else
template <>
__device__ __forceinline__ void mma_m16n8k16<__nv_bfloat16>(
    float&, float&, float&, float&, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
) {}
template <>
__device__ __forceinline__ void mma_m16n8k16<__half>(
    float&, float&, float&, float&, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
) {}
__device__ __forceinline__ void cp_async_ca_16(void*, const void*, bool) {}
__device__ __forceinline__ void cp_async_commit() {}
template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {}
#endif

}  // namespace ayaka::packed
