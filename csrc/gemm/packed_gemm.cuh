#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "ayaka_arch.cuh"
#include "ayaka_dtype.cuh"

// Pairs of 16-bit floats for the packed GEMM kernels, next to the shared PTX of ayaka_arch.cuh.
namespace ayaka::packed {

using namespace ayaka::ptx;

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
#if AYAKA_HAS_SM80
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
#if AYAKA_HAS_SM80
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

}  // namespace ayaka::packed
