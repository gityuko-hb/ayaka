#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "ayaka_kernels.h"

namespace ayaka {

template <typename T>
__device__ __forceinline__ float to_float(T v);

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_float<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float to_float<float>(float v) {
    return v;
}

template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ __half from_float<__half>(float v) {
    return __float2half(v);
}

template <>
__device__ __forceinline__ float from_float<float>(float v) {
    return v;
}

__device__ __forceinline__ float load_as_f32(const void* ptr, int64_t idx, int32_t dtype) {
    if (dtype == AYAKA_DTYPE_BF16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
    if (dtype == AYAKA_DTYPE_FP16) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    }
    return reinterpret_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ void store_from_f32(void* ptr, int64_t idx, float val, int32_t dtype) {
    if (dtype == AYAKA_DTYPE_BF16) {
        reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16(val);
    } else if (dtype == AYAKA_DTYPE_FP16) {
        reinterpret_cast<__half*>(ptr)[idx] = __float2half(val);
    } else {
        reinterpret_cast<float*>(ptr)[idx] = val;
    }
}

/* Bit-exact OCP float8_e4m3fn conversion:
 * - On SM 8.9+ uses native hardware PTX via __nv_cvt_float_to_fp8.
 * - On SM 8.0/8.6 uses software IEEE round-to-nearest-even matching PyTorch float8_e4m3fn.
 */
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
#else
    if (isnan(x)) {
        return 0x7Fu;
    }
    uint32_t bits = __float_as_uint(x);
    uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    float ax = fabsf(x);
    if (ax >= 448.0f) {
        return sign | 0x7Eu;  // max finite E4M3FN = 448.0
    }
    if (ax == 0.0f) {
        return sign;
    }
    uint32_t abits = __float_as_uint(ax);
    int32_t exp = static_cast<int32_t>((abits >> 23) & 0xFFu) - 127;
    uint32_t mant = abits & 0x7FFFFFu;

    // E4M3FN normal range: exp in [-6, 8], biased_exp in [1, 15]
    if (exp < -6) {
        // Subnormal: value = m * 2^-9, so shift implicit 1 + mantissa right
        int32_t shift = (-6 - exp) + 20;  // 23 - 3 = 20
        if (shift > 24) {
            return sign;
        }
        uint32_t sig = (1u << 23) | mant;
        uint32_t q = sig >> shift;
        uint32_t rem = sig & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (q & 1u))) {
            q += 1u;
        }
        return sign | static_cast<uint8_t>(q);
    }

    int32_t biased = exp + 7;
    uint32_t q_mant = mant >> 20;
    uint32_t rem = mant & 0xFFFFFu;
    const uint32_t half = 0x80000u;
    if (rem > half || (rem == half && (q_mant & 1u))) {
        q_mant += 1u;
        if (q_mant == 8u) {
            q_mant = 0u;
            biased += 1;
        }
    }
    if (biased > 15 || (biased == 15 && q_mant >= 7u)) {
        return sign | 0x7Eu;  // clamp to 448.0 (0x7F is NaN in E4M3FN)
    }
    return sign | static_cast<uint8_t>((biased << 3) | (q_mant & 0x7u));
#endif
}

__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    return __half2float(__nv_cvt_fp8_to_halfraw(bits, __NV_E4M3));
#else
    uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24;
    uint32_t exp = (bits >> 3) & 0x0Fu;
    uint32_t mant = bits & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) {
            return __uint_as_float(sign);
        }
        // Subnormal: (-1)^s * mant * 2^-9
        float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return (sign != 0u) ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return __uint_as_float(sign | 0x7FC00000u);  // NaN
    }
    uint32_t f32_exp = (exp + (127u - 7u)) << 23;
    uint32_t f32_mant = mant << 20;
    return __uint_as_float(sign | f32_exp | f32_mant);
#endif
}

}  // namespace ayaka
