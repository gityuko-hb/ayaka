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

// Eight consecutive activations. `src` must be aligned to 16 bytes.
template <typename T>
__device__ __forceinline__ void load_x8(const T* src, float (&v)[8]) {
    const uint4 a = reinterpret_cast<const uint4*>(src)[0];
    if constexpr (sizeof(T) == sizeof(float)) {
        const uint4 b = reinterpret_cast<const uint4*>(src)[1];
        v[0] = __uint_as_float(a.x); v[1] = __uint_as_float(a.y);
        v[2] = __uint_as_float(a.z); v[3] = __uint_as_float(a.w);
        v[4] = __uint_as_float(b.x); v[5] = __uint_as_float(b.y);
        v[6] = __uint_as_float(b.z); v[7] = __uint_as_float(b.w);
    } else {
        const float2 p = unpack_two_half<T>(a.x);
        const float2 q = unpack_two_half<T>(a.y);
        const float2 r = unpack_two_half<T>(a.z);
        const float2 s = unpack_two_half<T>(a.w);
        v[0] = p.x; v[1] = p.y; v[2] = q.x; v[3] = q.y;
        v[4] = r.x; v[5] = r.y; v[6] = s.x; v[7] = s.y;
    }
}

}  // namespace ayaka::packed
