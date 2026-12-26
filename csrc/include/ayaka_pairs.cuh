#pragma once
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdint.h>

namespace ayaka::sealkv {
// Frozen FP16 pairs, low half first. Keep in lockstep with _pairs.py.
static __device__ __constant__ uint32_t octant32[32] = {0x3db83f44, 0x346b40f6, 0x2d7b38dd, 0x35b23ac3, 0x333b3537, 0x351b3767, 0x31f23fe6, 0x3c4040c9, 0x2b363018, 0x38df4039, 0x341d3931, 0x31153e64, 0x2f163a7f, 0x3a423de5, 0x372238c5, 0x2e38370f, 0x2da7343d, 0x30093c1c, 0x3f14406f, 0x305b3d22, 0x3b963f50, 0x384f422f, 0x3ccd3ded, 0x38ed3b4e, 0x36153c5d, 0x3bf33ce5, 0x36bd3d8b, 0x38b839d0, 0x39283cc3, 0x3eb641ea, 0x3aaa3bea, 0x38203ed9};
static __device__ __constant__ uint32_t free16[16] = {0x3dcbbd9d, 0xbc463f11, 0x3ae1b549, 0xb945bc16, 0x2dd136e1, 0x3b163919, 0x3fa01ca7, 0x3e013dfe, 0xa86ab5b1, 0xb577c030, 0xb9493a5f, 0x326b3e61, 0xbf03bb66, 0x3600bccf, 0xbf5b382b, 0xbb2fad1f};

__device__ __forceinline__ float2 pair_f32(uint32_t packed) {
    return __half22float2(__halves2half2(__ushort_as_half(packed), __ushort_as_half(packed >> 16)));
}

template <int Bits>
__device__ __forceinline__ uint8_t nearest_pair(float x, float y) {
    int flags = 0;
    if constexpr (Bits == 4) {
        flags = (x < 0 ? 32 : 0) | (y < 0 ? 64 : 0);
        x = fabsf(x);
        y = fabsf(y);
        if (y > x) {
            flags |= 128;
            float tmp = x;
            x = y;
            y = tmp;
        }
    }
    float best = CUDART_INF_F;
    int index = 0;
    #pragma unroll 4
    for (int i = 0; i < (Bits == 4 ? 32 : 16); i++) {
        float2 z = pair_f32(Bits == 4 ? octant32[i] : free16[i]);
        float dx = x - z.x, dy = y - z.y;
        float dist = __fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy));
        if (dist < best) {
            best = dist;
            index = i;
        }
    }
    return flags | index;
}

template <int Bits, int R>
__device__ __forceinline__ void load_pairs(
    const uint8_t* row, uint32_t lut, int first, float (&out)[R]) {
    #pragma unroll
    for (int j = 0; j < R; j += 2) {
        int pair = (first + j) / 2;
        int code = Bits == 4 ? row[pair] : (row[pair / 2] >> (4 * (pair & 1))) & 15;
        float2 z = pair_f32(__shfl_sync(0xffffffffu, lut, code & 31));
        // Swap back before restoring signs in original channel order.
        out[j] = ((code & 128) ? z.y : z.x) * ((code & 32) ? -1.f : 1.f);
        out[j+1] = ((code & 128) ? z.x : z.y) * ((code & 64) ? -1.f : 1.f);
    }
}
}  // namespace ayaka::sealkv
