#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

namespace {

constexpr float kInt4Max = 7.0f;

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

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, mask));
    }
    return val;
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS>
__global__ void wht_int4_encode_kernel(
    const void* __restrict__ src,
    const float* __restrict__ signs,
    uint8_t* __restrict__ dst,
    int64_t num_rows,
    int32_t dtype
) {
    constexpr int R = BLOCK_W / 32;  // 2 for 64, 4 for 128, 8 for 256
    constexpr int HALF_DIM = HEAD_DIM / 2;
    constexpr int OUT_STRIDE = HALF_DIM + 4;
    const float inv_sqrt_block = rsqrtf(static_cast<float>(BLOCK_W));

    int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= num_rows) {
        return;
    }

    int64_t row_in_base = warp_id * HEAD_DIM;
    uint8_t* row_out = dst + warp_id * OUT_STRIDE;

    float rot[CHUNKS][R];
    float local_amax = 0.0f;

    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int chunk_off = c * BLOCK_W + lane * R;
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            int col = chunk_off + j;
            rot[c][j] = ayaka::load_as_f32(src, row_in_base + col, dtype) * signs[col];
        }
        fwht_warp_block<R>(rot[c], lane);
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            float val = rot[c][j] * inv_sqrt_block;
            rot[c][j] = val;
            local_amax = fmaxf(local_amax, fabsf(val));
        }
    }

    float amax = warp_reduce_max(local_amax);
    float scale = (amax > 0.0f) ? (amax / kInt4Max) : 1.0f;
    float inv_scale = 1.0f / scale;

    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int out_byte_base = c * (BLOCK_W / 2) + lane * (R / 2);
        #pragma unroll
        for (int k = 0; k < R / 2; ++k) {
            float q0 = nearbyintf(rot[c][2 * k] * inv_scale);
            float q1 = nearbyintf(rot[c][2 * k + 1] * inv_scale);
            q0 = fminf(fmaxf(q0, -kInt4Max), kInt4Max);
            q1 = fminf(fmaxf(q1, -kInt4Max), kInt4Max);
            uint8_t u0 = static_cast<uint8_t>(static_cast<int>(q0) + 8) & 0x0Fu;
            uint8_t u1 = static_cast<uint8_t>(static_cast<int>(q1) + 8) & 0x0Fu;
            row_out[out_byte_base + k] = static_cast<uint8_t>(u0 | (u1 << 4));
        }
    }

    if (lane == 0) {
        uint32_t sbits = __float_as_uint(scale);
        row_out[HALF_DIM + 0] = static_cast<uint8_t>(sbits & 0xFFu);
        row_out[HALF_DIM + 1] = static_cast<uint8_t>((sbits >> 8) & 0xFFu);
        row_out[HALF_DIM + 2] = static_cast<uint8_t>((sbits >> 16) & 0xFFu);
        row_out[HALF_DIM + 3] = static_cast<uint8_t>((sbits >> 24) & 0xFFu);
    }
}

template <int HEAD_DIM, int BLOCK_W, int CHUNKS>
__global__ void wht_int4_decode_kernel(
    const uint8_t* __restrict__ src,
    const float* __restrict__ signs,
    void* __restrict__ dst,
    int64_t num_rows,
    int32_t dtype
) {
    constexpr int R = BLOCK_W / 32;
    constexpr int HALF_DIM = HEAD_DIM / 2;
    constexpr int IN_STRIDE = HALF_DIM + 4;
    const float inv_sqrt_block = rsqrtf(static_cast<float>(BLOCK_W));

    int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= num_rows) {
        return;
    }

    const uint8_t* row_in = src + warp_id * IN_STRIDE;
    int64_t row_out_base = warp_id * HEAD_DIM;

    uint32_t sbits = 0u;
    if (lane == 0) {
        sbits = static_cast<uint32_t>(row_in[HALF_DIM + 0])
              | (static_cast<uint32_t>(row_in[HALF_DIM + 1]) << 8)
              | (static_cast<uint32_t>(row_in[HALF_DIM + 2]) << 16)
              | (static_cast<uint32_t>(row_in[HALF_DIM + 3]) << 24);
    }
    sbits = __shfl_sync(0xFFFFFFFFu, sbits, 0);
    float scale = __uint_as_float(sbits);

    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        float v[R];
        int in_byte_base = c * (BLOCK_W / 2) + lane * (R / 2);
        #pragma unroll
        for (int k = 0; k < R / 2; ++k) {
            uint8_t packed = row_in[in_byte_base + k];
            int q0 = static_cast<int>(packed & 0x0Fu) - 8;
            int q1 = static_cast<int>((packed >> 4) & 0x0Fu) - 8;
            v[2 * k] = static_cast<float>(q0) * scale;
            v[2 * k + 1] = static_cast<float>(q1) * scale;
        }
        fwht_warp_block<R>(v, lane);
        int chunk_off = c * BLOCK_W + lane * R;
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            int col = chunk_off + j;
            float restored = (v[j] * inv_sqrt_block) * signs[col];
            ayaka::store_from_f32(dst, row_out_base + col, restored, dtype);
        }
    }
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_kernels_abi_version(void) {
    return 1;
}

AYAKA_API int32_t ayaka_wht_int4_encode(
    const void* src,
    const float* signs,
    uint8_t* dst,
    int64_t num_rows,
    int32_t head_dim,
    int32_t dtype,
    void* stream
) {
    if (num_rows <= 0) {
        return 0;
    }
    if (src == nullptr || signs == nullptr || dst == nullptr) {
        return -1;
    }
    constexpr int WARPS_PER_BLOCK = 4;
    int threads = WARPS_PER_BLOCK * 32;
    int blocks = static_cast<int>((num_rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    switch (head_dim) {
        case 64:
            wht_int4_encode_kernel<64, 64, 1><<<blocks, threads, 0, cu_stream>>>(src, signs, dst, num_rows, dtype);
            break;
        case 128:
            wht_int4_encode_kernel<128, 128, 1><<<blocks, threads, 0, cu_stream>>>(src, signs, dst, num_rows, dtype);
            break;
        case 192:
            wht_int4_encode_kernel<192, 64, 3><<<blocks, threads, 0, cu_stream>>>(src, signs, dst, num_rows, dtype);
            break;
        case 256:
            wht_int4_encode_kernel<256, 256, 1><<<blocks, threads, 0, cu_stream>>>(src, signs, dst, num_rows, dtype);
            break;
        case 320:
            wht_int4_encode_kernel<320, 64, 5><<<blocks, threads, 0, cu_stream>>>(src, signs, dst, num_rows, dtype);
            break;
        default:
            return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

AYAKA_API int32_t ayaka_wht_int4_decode(
    const uint8_t* src,
    const float* signs,
    void* dst,
    int64_t num_rows,
    int32_t head_dim,
    int32_t dtype,
    void* stream
) {
    if (num_rows <= 0) {
        return 0;
    }
    if (src == nullptr || signs == nullptr || dst == nullptr) {
        return -1;
    }
    constexpr int WARPS_PER_BLOCK = 4;
    int threads = WARPS_PER_BLOCK * 32;
    int blocks = static_cast<int>((num_rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    switch (head_dim) {
        case 64:
            wht_int4_decode_kernel<64, 64, 1><<<blocks, threads, 0, cu_stream>>>(src, signs, dst, num_rows, dtype);
            break;
        case 128:
            wht_int4_decode_kernel<128, 128, 1><<<blocks, threads, 0, cu_stream>>>(src, signs, dst, num_rows, dtype);
            break;
        case 192:
            wht_int4_decode_kernel<192, 64, 3><<<blocks, threads, 0, cu_stream>>>(src, signs, dst, num_rows, dtype);
            break;
        case 256:
            wht_int4_decode_kernel<256, 256, 1><<<blocks, threads, 0, cu_stream>>>(src, signs, dst, num_rows, dtype);
            break;
        case 320:
            wht_int4_decode_kernel<320, 64, 5><<<blocks, threads, 0, cu_stream>>>(src, signs, dst, num_rows, dtype);
            break;
        default:
            return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // extern "C"
