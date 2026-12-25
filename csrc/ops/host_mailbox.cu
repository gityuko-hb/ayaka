/*
 * Small integers between the device and pinned host memory, written by a kernel.
 *
 * A graph that is all kernels is launched and run without a copy engine. A memory copy node would
 * wait in the queue of that engine, behind whatever large copies another stream has put there.
 *
 * ayaka_merge_host_rows goes the same way for rows that the host is still computing when the graph
 * is launched.
 */

#include <cuda_runtime.h>
#include <stdint.h>

#include "ayaka_kernels.h"

namespace {

constexpr int32_t kMaxThreads = 256;

__global__ void copy_i32_kernel(const int32_t* src, volatile int32_t* dst, int32_t count) {
    for (int32_t i = threadIdx.x; i < count; i += blockDim.x) {
        dst[i] = src[i];
    }
    // The host polls `dst` while later kernels of the graph are still running.
    __threadfence_system();
}

constexpr int32_t kRowThreads = 512;

__global__ void merge_host_rows_kernel(
    const volatile uint64_t* __restrict__ host_rows,
    const volatile int32_t* __restrict__ ready,
    const int32_t* __restrict__ marks,
    uint64_t* __restrict__ out,
    int32_t words
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (marks[row] == 0) {
        return;
    }
    if (threadIdx.x == 0) {
        while (ready[row] == 0) {
        }
        __threadfence_system();
    }
    __syncthreads();
    for (int32_t i = threadIdx.x; i < words; i += blockDim.x) {
        out[row * words + i] = host_rows[row * words + i];
    }
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_copy_i32(const int32_t* src, int32_t* dst, int32_t count, void* stream) {
    if (count <= 0) {
        return 0;
    }
    if (!src || !dst) {
        return -1;
    }
    const int32_t threads = count < kMaxThreads ? count : kMaxThreads;
    copy_i32_kernel<<<1, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(src, dst, count);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

AYAKA_API int32_t ayaka_merge_host_rows(
    const void* host_rows,
    const int32_t* ready,
    const int32_t* marks,
    void* out,
    int32_t rows,
    int32_t row_bytes,
    void* stream
) {
    if (rows <= 0) {
        return 0;
    }
    if (!host_rows || !ready || !marks || !out || row_bytes <= 0 || row_bytes % 8 != 0) {
        return -1;
    }
    void* mapped_rows = nullptr;
    void* mapped_ready = nullptr;
    if (cudaHostGetDevicePointer(&mapped_rows, const_cast<void*>(host_rows), 0) != cudaSuccess ||
        cudaHostGetDevicePointer(&mapped_ready, const_cast<int32_t*>(ready), 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    merge_host_rows_kernel<<<rows, kRowThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint64_t*>(mapped_rows),
        reinterpret_cast<const int32_t*>(mapped_ready),
        marks,
        reinterpret_cast<uint64_t*>(out),
        row_bytes / 8
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // extern "C"
