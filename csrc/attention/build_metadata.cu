#include <cuda_runtime.h>
#include <stdint.h>

#include "ayaka_kernels.h"

namespace {

__global__ void build_decode_metadata_kernel(
    const int32_t* __restrict__ kv_lengths,
    const int32_t* __restrict__ block_table,
    int32_t* __restrict__ positions_out,
    int64_t* __restrict__ slot_mapping_out,
    int32_t batch,
    int32_t max_blocks,
    int32_t block_size
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) {
        return;
    }
    int32_t len = kv_lengths[b];
    if (len <= 0) {
        positions_out[b] = 0;
        slot_mapping_out[b] = 0;
        return;
    }
    int32_t pos = len - 1;
    int32_t blk_idx = pos / block_size;
    int32_t blk_off = pos % block_size;
    int64_t phys_blk = block_table[static_cast<int64_t>(b) * max_blocks + blk_idx];
    positions_out[b] = pos;
    slot_mapping_out[b] = phys_blk * block_size + blk_off;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_build_decode_metadata_gpu(
    const int32_t* kv_lengths,
    const int32_t* block_table,
    int32_t* positions_out,
    int64_t* slot_mapping_out,
    int32_t batch,
    int32_t max_blocks,
    int32_t block_size,
    void* stream
) {
    if (batch <= 0) {
        return 0;
    }
    if (kv_lengths == nullptr || block_table == nullptr ||
        positions_out == nullptr || slot_mapping_out == nullptr) {
        return -1;
    }
    int threads = (batch < 128) ? ((batch + 31) / 32) * 32 : 128;
    if (threads < 32) {
        threads = 32;
    }
    int blocks = (batch + threads - 1) / threads;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    build_decode_metadata_kernel<<<blocks, threads, 0, cu_stream>>>(
        kv_lengths, block_table, positions_out, slot_mapping_out, batch, max_blocks, block_size);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // extern "C"
