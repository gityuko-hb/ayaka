#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"

namespace ayaka {
namespace sealkv {

constexpr int kBlockSize = 16;

// Optimal 16-level Lloyd-Max centroids for unit Gaussian N(0, 1) (symmetric).
__device__ __constant__ float kLloydMax4[16] = {
    -2.732593f, -2.069017f, -1.618049f, -1.256235f,
    -0.942343f, -0.656757f, -0.388052f, -0.128397f,
     0.128397f,  0.388052f,  0.656757f,  0.942343f,
     1.256235f,  1.618049f,  2.069017f,  2.732593f,
};

// Optimal 4-level Lloyd-Max centroids for unit Gaussian N(0, 1) (symmetric).
__device__ __constant__ float kLloydMax2[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f,
};

__host__ __device__ __forceinline__ int32_t block_codes_bytes(int32_t head_dim, int32_t bits) {
    return kBlockSize * ((head_dim * bits) >> 3);
}

__host__ __device__ __forceinline__ int32_t block_scales_offset(int32_t head_dim, int32_t bits) {
    return block_codes_bytes(head_dim, bits);
}

__host__ __device__ __forceinline__ int32_t block_mean_codes_offset(int32_t head_dim, int32_t bits) {
    return block_scales_offset(head_dim, bits) + kBlockSize * 2;
}

__host__ __device__ __forceinline__ int32_t block_mean_scale_offset(int32_t head_dim, int32_t bits) {
    return block_mean_codes_offset(head_dim, bits) + (head_dim >> 1);
}

__host__ __device__ __forceinline__ int32_t block_total_bytes(int32_t head_dim, int32_t bits) {
    int32_t raw_end = block_mean_scale_offset(head_dim, bits) + 2;
    return (raw_end + 15) & ~15;  // 16-byte aligned for ld.global.v4 & RDMA
}

// SealKVSuperPageV2: Interleaved K+V per KV head at offset 0 (zero header shift)
// with a 32-byte tail integrity footer at [superpage_bytes - 32 .. superpage_bytes).
constexpr uint32_t kSuperPageMagic = 0x50535941u;  // "AYSP"
constexpr int32_t kSuperPageFooterBytes = 32;
constexpr int32_t kSuperPageAlign = 4096;

struct alignas(8) SealKVSuperPageFooter {
    uint32_t magic;        // kSuperPageMagic
    uint16_t codec_ver;    // 1 = scalar LM, 2 = paired v2
    uint16_t flags;        // low nibble: k_bits, high nibble: v_bits
    uint64_t digest_lo;    // BLAKE2b-16 low 64 bits
    uint64_t digest_hi;    // BLAKE2b-16 high 64 bits
    uint32_t payload_len;  // num_kv_heads * (k_rec_bytes + v_rec_bytes)
    uint32_t crc32c;       // HW CRC32C over [0 .. superpage_bytes - 4)
};

__host__ __device__ __forceinline__ int32_t superpage_kv_head_stride(
    int32_t head_dim, int32_t k_bits, int32_t v_bits
) {
    return block_total_bytes(head_dim, k_bits) + block_total_bytes(head_dim, v_bits);
}

__host__ __device__ __forceinline__ int32_t superpage_payload_bytes(
    int32_t num_kv_heads, int32_t head_dim, int32_t k_bits, int32_t v_bits
) {
    return num_kv_heads * superpage_kv_head_stride(head_dim, k_bits, v_bits);
}

__host__ __device__ __forceinline__ int32_t superpage_total_bytes(
    int32_t num_kv_heads, int32_t head_dim, int32_t k_bits, int32_t v_bits
) {
    int32_t raw = superpage_payload_bytes(num_kv_heads, head_dim, k_bits, v_bits)
                + kSuperPageFooterBytes;
    return (raw + kSuperPageAlign - 1) & ~(kSuperPageAlign - 1);
}

__device__ __forceinline__ uint16_t f32_to_f16_round_up(float x) {
    if (!(x > 0.0f)) {
        return 0u;
    }
    if (x >= 65504.0f) {
        return 0x7BFFu;  // max finite fp16
    }
    uint16_t h = __half_as_ushort(__float2half(x));
    float back = __half2float(__ushort_as_half(h));
    if (back < x && h < 0x7BFFu) {
        h += 1u;
    }
    return h;
}

template <int R>
__device__ __forceinline__ void fwht_warp_block(float (&v)[R], int lane) {
    // 1. Local in-register butterfly stages for stride < R
    #pragma unroll
    for (int stride = 1; stride < R; stride <<= 1) {
        #pragma unroll
        for (int base = 0; base < R; base += (stride << 1)) {
            #pragma unroll
            for (int j = 0; j < stride; ++j) {
                float a = v[base + j];
                float b = v[base + j + stride];
                v[base + j] = a + b;
                v[base + j + stride] = a - b;
            }
        }
    }
    // 2. Warp-shuffle butterfly stages across 32 lanes (mask = 1, 2, 4, 8, 16)
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        bool is_right = (lane & mask) != 0;
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            float partner = __shfl_xor_sync(0xFFFFFFFFu, v[j], mask);
            v[j] = is_right ? (partner - v[j]) : (v[j] + partner);
        }
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, mask));
    }
    return val;
}

// Branchless 4-bit Gaussian Lloyd-Max quantizer returning u in [0..15].
__device__ __forceinline__ uint8_t quantize_lm4(float x) {
    float ax = fabsf(x);
    int mag = (ax >= 0.2582245f)
            + (ax >= 0.5224045f)
            + (ax >= 0.7995500f)
            + (ax >= 1.0992890f)
            + (ax >= 1.4371420f)
            + (ax >= 1.8435330f)
            + (ax >= 2.4008050f);
    return static_cast<uint8_t>((x >= 0.0f) ? (8 + mag) : (7 - mag));
}

// Branchless 2-bit Gaussian Lloyd-Max quantizer returning u in [0..3].
__device__ __forceinline__ uint8_t quantize_lm2(float x) {
    float ax = fabsf(x);
    int mag = (ax >= 0.9815988f);
    return static_cast<uint8_t>((x >= 0.0f) ? (2 + mag) : (1 - mag));
}

// Register-shuffle 4-bit Lloyd-Max decode (0 bytes SMEM, 0 bank conflicts on all SMs).
__device__ __forceinline__ float dequantize_lm4(float lut4_reg, int code) {
    return __shfl_sync(0xFFFFFFFFu, lut4_reg, code);
}

// Register-shuffle 2-bit Lloyd-Max decode (0 bytes SMEM, 0 bank conflicts on all SMs).
__device__ __forceinline__ float dequantize_lm2(float lut2_reg, int code) {
    return __shfl_sync(0xFFFFFFFFu, lut2_reg, code);
}

// Load/store raw FP16 scale at unaligned-safe byte offset.
__device__ __forceinline__ float load_fp16_at(const uint8_t* ptr) {
    uint16_t raw = static_cast<uint16_t>(ptr[0]) | (static_cast<uint16_t>(ptr[1]) << 8);
    __half h = __ushort_as_half(raw);
    return __half2float(h);
}

__device__ __forceinline__ void store_fp16_at(uint8_t* ptr, float val) {
    float clamped = fminf(fmaxf(val, -65504.0f), 65504.0f);
    uint16_t raw = __half_as_ushort(__float2half(clamped));
    ptr[0] = static_cast<uint8_t>(raw & 0xFFu);
    ptr[1] = static_cast<uint8_t>((raw >> 8) & 0xFFu);
}

// Exact deterministic 16-element pairwise FP32 sum tree:
// (((0+1)+(2+3)) + ((4+5)+(6+7))) + (((8+9)+(10+11)) + ((12+13)+(14+15)))
__device__ __forceinline__ float pairwise_mean_16(const float (&vals)[16]) {
    float s0 = vals[0] + vals[1];
    float s1 = vals[2] + vals[3];
    float s2 = vals[4] + vals[5];
    float s3 = vals[6] + vals[7];
    float s4 = vals[8] + vals[9];
    float s5 = vals[10] + vals[11];
    float s6 = vals[12] + vals[13];
    float s7 = vals[14] + vals[15];

    float p0 = s0 + s1;
    float p1 = s2 + s3;
    float p2 = s4 + s5;
    float p3 = s6 + s7;

    float q0 = p0 + p1;
    float q1 = p2 + p3;
    return (q0 + q1) * (1.0f / 16.0f);
}

}  // namespace sealkv
}  // namespace ayaka
