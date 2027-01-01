#include <cuda_runtime.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

namespace {

constexpr int kMaxPeers = 8;

struct PeerPtrs {
    const void* ptr[kMaxPeers];
};

template <int WORLD_SIZE>
__global__ void symm_allreduce_1shot_kernel(
    PeerPtrs peers,
    void* __restrict__ out,
    int64_t numel,
    int32_t dtype
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < numel; i += stride) {
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < WORLD_SIZE; ++r) {
            acc += ayaka::load_as_f32(peers.ptr[r], i, dtype);
        }
        ayaka::store_from_f32(out, i, acc, dtype);
    }
}

template <int WORLD_SIZE>
__global__ void symm_allreduce_max_f32_kernel(
    PeerPtrs peers,
    float* __restrict__ out,
    int64_t numel
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < numel; i += stride) {
        float best = reinterpret_cast<const float*>(peers.ptr[0])[i];
        #pragma unroll
        for (int r = 1; r < WORLD_SIZE; ++r) {
            const float v = reinterpret_cast<const float*>(peers.ptr[r])[i];
            best = fmaxf(best, v);
        }
        out[i] = best;
    }
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_symm_allreduce_1shot(
    const void* const* peer_ptrs,
    void* out,
    int32_t world_size,
    int64_t numel,
    int32_t dtype,
    void* stream
) {
    if (numel <= 0) {
        return 0;
    }
    if (peer_ptrs == nullptr || out == nullptr) {
        return -1;
    }
    if (world_size != 2 && world_size != 4 && world_size != 8) {
        return -2;
    }
    PeerPtrs peers{};
    for (int r = 0; r < world_size; ++r) {
        if (peer_ptrs[r] == nullptr) {
            return -1;
        }
        peers.ptr[r] = peer_ptrs[r];
    }
    int threads = 256;
    int64_t blocks64 = (numel + threads - 1) / threads;
    int blocks = (blocks64 > 1024) ? 1024 : static_cast<int>(blocks64);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    if (world_size == 2) {
        symm_allreduce_1shot_kernel<2><<<blocks, threads, 0, cu_stream>>>(peers, out, numel, dtype);
    } else if (world_size == 4) {
        symm_allreduce_1shot_kernel<4><<<blocks, threads, 0, cu_stream>>>(peers, out, numel, dtype);
    } else {
        symm_allreduce_1shot_kernel<8><<<blocks, threads, 0, cu_stream>>>(peers, out, numel, dtype);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

AYAKA_API int32_t ayaka_symm_allreduce_max_f32(
    const void* const* peer_ptrs,
    float* out,
    int32_t world_size,
    int64_t numel,
    void* stream
) {
    if (numel <= 0) {
        return 0;
    }
    if (peer_ptrs == nullptr || out == nullptr) {
        return -1;
    }
    if (world_size != 2 && world_size != 4 && world_size != 8) {
        return -2;
    }
    PeerPtrs peers{};
    for (int r = 0; r < world_size; ++r) {
        if (peer_ptrs[r] == nullptr) {
            return -1;
        }
        peers.ptr[r] = peer_ptrs[r];
    }
    const int threads = (numel < 256) ? static_cast<int>(((numel + 31) / 32) * 32) : 256;
    const int64_t blocks64 = (numel + threads - 1) / threads;
    const int blocks = (blocks64 > 1024) ? 1024 : static_cast<int>(blocks64);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    if (world_size == 2) {
        symm_allreduce_max_f32_kernel<2><<<blocks, threads, 0, cu_stream>>>(peers, out, numel);
    } else if (world_size == 4) {
        symm_allreduce_max_f32_kernel<4><<<blocks, threads, 0, cu_stream>>>(peers, out, numel);
    } else {
        symm_allreduce_max_f32_kernel<8><<<blocks, threads, 0, cu_stream>>>(peers, out, numel);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // extern "C"
