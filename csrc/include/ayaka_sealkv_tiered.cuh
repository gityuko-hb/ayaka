#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_sealkv.cuh"

namespace ayaka {
namespace sealkv_tiered {

constexpr int kGroupBlocks = 8;
constexpr int kGroupTokens = ayaka::sealkv::kBlockSize * kGroupBlocks;  // 128

constexpr uint32_t kFlagHasTail = 1u;
constexpr uint32_t kFlagHasBox4 = 2u;

// Packed 16-byte-aligned binary ABI sizes matching python/ayaka/kvcache/sealkv_index.py:
//   Q = head_dim / 2 (64 at D=128)
//   compact    = 2Q + 16 (144 B at D=128)
//   tail       = 3Q + 32 (224 B at D=128)
//   guard_box4 = 4Q + 32 (288 B at D=128)
__host__ __device__ __forceinline__ int32_t entry_bytes_compact(int32_t head_dim) {
    return head_dim + 16;
}

__host__ __device__ __forceinline__ int32_t entry_bytes_tail(int32_t head_dim) {
    return (3 * (head_dim >> 1)) + 32;
}

__host__ __device__ __forceinline__ int32_t entry_bytes_box4(int32_t head_dim) {
    return (2 * head_dim) + 32;
}

// Conservative round-up to IEEE FP16 for non-negative values (matches torch.nextafter(h, +inf)).
__device__ __forceinline__ uint16_t round_up_nonneg_fp16_bits(float x) {
    if (x <= 0.0f) {
        return 0u;
    }
    if (!isfinite(x) || x > 65504.0f) {
        return 0x7C00u;  // +inf in FP16
    }
    __half h = __float2half(x);
    uint16_t bits = __half_as_ushort(h);
    if (__half2float(h) < x && bits < 0x7C00u) {
        bits += 1u;
    }
    return bits;
}

__device__ __forceinline__ void store_u16_at(uint8_t* ptr, uint16_t val) {
    ptr[0] = static_cast<uint8_t>(val & 0xFFu);
    ptr[1] = static_cast<uint8_t>((val >> 8) & 0xFFu);
}

__device__ __forceinline__ void store_u32_at(uint8_t* ptr, uint32_t val) {
    ptr[0] = static_cast<uint8_t>(val & 0xFFu);
    ptr[1] = static_cast<uint8_t>((val >> 8) & 0xFFu);
    ptr[2] = static_cast<uint8_t>((val >> 16) & 0xFFu);
    ptr[3] = static_cast<uint8_t>((val >> 24) & 0xFFu);
}

}  // namespace sealkv_tiered
}  // namespace ayaka
