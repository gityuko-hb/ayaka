#pragma once
/*
 * The tensor copy engine (TMA) of SM 9.0 and newer: one instruction copies a box of a matrix from global into shared
 * memory, in the swizzled order that wgmma reads, and a barrier in shared memory counts the bytes that have arrived.
 *
 * The matrix is described by a CUtensorMap, which only the driver can write. It is made on the host and handed to the
 * kernel as part of a __grid_constant__ parameter.
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace ayaka::tma {

// Describes `rows` lines of `columns` 16-bit floats that follow each other, read in boxes of box_columns x box_rows with
// 128-byte swizzling. Returns false if the driver does not have it or refuses.
inline bool describe(
    CUtensorMap& map, const void* matrix, bool bf16, uint64_t columns, uint64_t rows, uint32_t box_columns,
    uint32_t box_rows
) {
    using Encode = decltype(&cuTensorMapEncodeTiled);
    static const Encode encode = [] {
        void* found = nullptr;
        cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
        const cudaError_t error =
            cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &found, 12000, cudaEnableDefault, &status);
#else
        const cudaError_t error = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &found, cudaEnableDefault, &status);
#endif
        return error == cudaSuccess && status == cudaDriverEntryPointSuccess ? reinterpret_cast<Encode>(found) : nullptr;
    }();
    if (encode == nullptr) {
        return false;
    }
    const cuuint64_t size[2] = {columns, rows};
    const cuuint64_t stride[1] = {columns * 2};
    const cuuint32_t box[2] = {box_columns, box_rows};
    const cuuint32_t step[2] = {1, 1};
    return encode(
               &map, bf16 ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
               const_cast<void*>(matrix), size, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
           ) == CUDA_SUCCESS;
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)

// A barrier that one thread arrives at, together with a number of bytes, for every phase.
__device__ __forceinline__ void init_arrival(uint64_t* barrier) {
    const uint32_t at = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(at) : "memory");
}

// What this thread wrote to shared memory is visible to the copy engine and to wgmma from here on.
__device__ __forceinline__ void fence_async() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void expect(uint64_t* barrier, uint32_t bytes) {
    const uint32_t at = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(at), "r"(bytes) : "memory");
}

// Waits for the end of a phase. Phases are 0 and 1 in turn.
__device__ __forceinline__ void wait(uint64_t* barrier, uint32_t phase) {
    const uint32_t at = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    uint32_t done = 0;
    while (done == 0u) {
        asm volatile(
            "{\n"
            ".reg .pred complete;\n"
            "mbarrier.try_wait.parity.shared::cta.b64 complete, [%1], %2;\n"
            "selp.u32 %0, 1, 0, complete;\n"
            "}\n"
            : "=r"(done)
            : "r"(at), "r"(phase)
            : "memory"
        );
    }
}

// Copies the box whose first value is at (column, row).
__device__ __forceinline__ void copy(
    void* smem_ptr, const CUtensorMap* map, int32_t column, int32_t row, uint64_t* barrier
) {
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const uint32_t at = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
        :
        : "r"(dst), "l"(map), "r"(column), "r"(row), "r"(at)
        : "memory"
    );
}

#endif

}  // namespace ayaka::tma
