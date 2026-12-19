#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

namespace {

constexpr float kFp8E4M3Max = 448.0f;

__device__ __forceinline__ float warp_reduce_max_fp8(float val) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, mask));
    }
    return val;
}

__global__ void fp8_host_encode_kernel(
    const void* __restrict__ src,
    uint8_t* __restrict__ dst,
    int64_t num_rows,
    int32_t dim,
    int32_t dtype
) {
    int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= num_rows) {
        return;
    }

    int64_t row_in_base = warp_id * dim;
    uint8_t* row_out = dst + warp_id * (dim + 4);

    float local_amax = 0.0f;
    for (int col = lane; col < dim; col += 32) {
        float v = ayaka::load_as_f32(src, row_in_base + col, dtype);
        local_amax = fmaxf(local_amax, fabsf(v));
    }
    float amax = warp_reduce_max_fp8(local_amax);
    float scale = (amax > 0.0f) ? (amax / kFp8E4M3Max) : 1.0f;
    float inv_scale = 1.0f / scale;

    for (int col = lane; col < dim; col += 32) {
        float v = ayaka::load_as_f32(src, row_in_base + col, dtype) * inv_scale;
        v = fminf(fmaxf(v, -kFp8E4M3Max), kFp8E4M3Max);
        row_out[col] = ayaka::f32_to_fp8_e4m3fn(v);
    }

    if (lane == 0) {
        uint32_t sbits = __float_as_uint(scale);
        row_out[dim + 0] = static_cast<uint8_t>(sbits & 0xFFu);
        row_out[dim + 1] = static_cast<uint8_t>((sbits >> 8) & 0xFFu);
        row_out[dim + 2] = static_cast<uint8_t>((sbits >> 16) & 0xFFu);
        row_out[dim + 3] = static_cast<uint8_t>((sbits >> 24) & 0xFFu);
    }
}

__global__ void fp8_host_decode_kernel(
    const uint8_t* __restrict__ src,
    void* __restrict__ dst,
    int64_t num_rows,
    int32_t dim,
    int32_t dtype
) {
    int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= num_rows) {
        return;
    }

    const uint8_t* row_in = src + warp_id * (dim + 4);
    int64_t row_out_base = warp_id * dim;

    uint32_t sbits = 0u;
    if (lane == 0) {
        sbits = static_cast<uint32_t>(row_in[dim + 0])
              | (static_cast<uint32_t>(row_in[dim + 1]) << 8)
              | (static_cast<uint32_t>(row_in[dim + 2]) << 16)
              | (static_cast<uint32_t>(row_in[dim + 3]) << 24);
    }
    sbits = __shfl_sync(0xFFFFFFFFu, sbits, 0);
    float scale = __uint_as_float(sbits);

    for (int col = lane; col < dim; col += 32) {
        float val = ayaka::fp8_e4m3fn_to_f32(row_in[col]) * scale;
        ayaka::store_from_f32(dst, row_out_base + col, val, dtype);
    }
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_fp8_host_encode(
    const void* src,
    uint8_t* dst,
    int64_t num_rows,
    int32_t dim,
    int32_t dtype,
    void* stream
) {
    if (num_rows <= 0) {
        return 0;
    }
    if (src == nullptr || dst == nullptr || dim <= 0) {
        return -1;
    }
    constexpr int WARPS_PER_BLOCK = 4;
    int threads = WARPS_PER_BLOCK * 32;
    int blocks = static_cast<int>((num_rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    fp8_host_encode_kernel<<<blocks, threads, 0, cu_stream>>>(src, dst, num_rows, dim, dtype);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

AYAKA_API int32_t ayaka_fp8_host_decode(
    const uint8_t* src,
    void* dst,
    int64_t num_rows,
    int32_t dim,
    int32_t dtype,
    void* stream
) {
    if (num_rows <= 0) {
        return 0;
    }
    if (src == nullptr || dst == nullptr || dim <= 0) {
        return -1;
    }
    constexpr int WARPS_PER_BLOCK = 4;
    int threads = WARPS_PER_BLOCK * 32;
    int blocks = static_cast<int>((num_rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    fp8_host_decode_kernel<<<blocks, threads, 0, cu_stream>>>(src, dst, num_rows, dim, dtype);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // extern "C"
