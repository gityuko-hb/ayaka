/*
 * Ayaka Wave P2 — 2 MiB HugePage Zero-Bounce Pinned Ring Slab (Windows + Linux + CUDA UVA).
 *
 * Allocates ONE contiguous page/hugepage-aligned host slab and optionally registers it with
 * CUDA (cudaHostRegisterMapped | cudaHostRegisterPortable) so the EXACT same address serves:
 *   1. Direct NVMe I/O target (Win11 IoRing Registered Buffer / Linux io_uring FIXED_BUF)
 *   2. Direct GPU UVA source (Zero-HBM Cold SealKV SMEM Attention & LUT-3 Super-Page GEMM)
 *   3. Zero host memcpy bounce buffers!
 */

#include "ayaka_kernels.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <new>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

constexpr uint64_t kAlign4K = 4096ULL;
constexpr uint64_t kAlign2M = 2ULL * 1024ULL * 1024ULL;

struct PinnedSlabHandle {
    void* host_ptr = nullptr;
    void* dev_ptr = nullptr;
    uint64_t alloc_bytes = 0;
    bool cuda_registered = false;
    bool used_hugepages = false;
    bool used_mmap = false;
};

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_pinned_slab_alloc(
    uint64_t nbytes,
    int32_t register_cuda,
    void** handle_out,
    void** host_ptr_out,
    uint64_t* dev_ptr_out,
    int32_t* used_hugepages_out
) {
    if (!handle_out || !host_ptr_out || nbytes == 0) {
        return -1;
    }
    PinnedSlabHandle* h = new (std::nothrow) PinnedSlabHandle{};
    if (!h) {
        return -2;
    }

#ifdef _WIN32
    SIZE_T lp_min = GetLargePageMinimum();
    if (lp_min >= kAlign2M) {
        uint64_t lp_bytes = ((nbytes + lp_min - 1ULL) / lp_min) * lp_min;
        void* p = VirtualAlloc(
            nullptr,
            static_cast<SIZE_T>(lp_bytes),
            MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
            PAGE_READWRITE
        );
        if (p != nullptr) {
            h->host_ptr = p;
            h->alloc_bytes = lp_bytes;
            h->used_hugepages = true;
        }
    }
    if (!h->host_ptr) {
        uint64_t aligned = ((nbytes + kAlign4K - 1ULL) / kAlign4K) * kAlign4K;
        void* p = VirtualAlloc(
            nullptr,
            static_cast<SIZE_T>(aligned),
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE
        );
        if (!p) {
            delete h;
            return -3;
        }
        h->host_ptr = p;
        h->alloc_bytes = aligned;
        h->used_hugepages = false;
    }
#else
    uint64_t aligned_2m = ((nbytes + kAlign2M - 1ULL) / kAlign2M) * kAlign2M;
#ifdef MAP_HUGETLB
    void* p_hp = mmap(
        nullptr,
        static_cast<size_t>(aligned_2m),
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB,
        -1,
        0
    );
    if (p_hp != MAP_FAILED) {
        h->host_ptr = p_hp;
        h->alloc_bytes = aligned_2m;
        h->used_hugepages = true;
        h->used_mmap = true;
    }
#endif
    if (!h->host_ptr) {
        void* p = nullptr;
        uint64_t aligned = ((nbytes + kAlign4K - 1ULL) / kAlign4K) * kAlign4K;
        size_t align_req = (aligned >= kAlign2M) ? static_cast<size_t>(kAlign2M) : static_cast<size_t>(kAlign4K);
        if (posix_memalign(&p, align_req, static_cast<size_t>(aligned)) != 0 || !p) {
            delete h;
            return -3;
        }
#ifdef MADV_HUGEPAGE
        if (aligned >= kAlign2M && madvise(p, static_cast<size_t>(aligned), MADV_HUGEPAGE) == 0) {
            h->used_hugepages = true;
        }
#endif
        h->host_ptr = p;
        h->alloc_bytes = aligned;
    }
#endif

    if (register_cuda) {
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
            cudaError_t err = cudaHostRegister(
                h->host_ptr,
                static_cast<size_t>(h->alloc_bytes),
                cudaHostRegisterMapped | cudaHostRegisterPortable
            );
            if (err == cudaSuccess) {
                h->cuda_registered = true;
                void* dptr = nullptr;
                if (cudaHostGetDevicePointer(&dptr, h->host_ptr, 0u) == cudaSuccess) {
                    h->dev_ptr = dptr;
                }
            } else {
                cudaGetLastError();  // Clear sticky error if registration unsupported
            }
        }
    }

    *handle_out = h;
    *host_ptr_out = h->host_ptr;
    if (dev_ptr_out) {
        *dev_ptr_out = reinterpret_cast<uint64_t>(h->dev_ptr);
    }
    if (used_hugepages_out) {
        *used_hugepages_out = h->used_hugepages ? 1 : 0;
    }
    return 0;
}

AYAKA_API int32_t ayaka_pinned_slab_free(void* handle) {
    if (!handle) {
        return 0;
    }
    PinnedSlabHandle* h = reinterpret_cast<PinnedSlabHandle*>(handle);
    if (h->cuda_registered && h->host_ptr) {
        cudaHostUnregister(h->host_ptr);
        h->cuda_registered = false;
    }
    if (h->host_ptr) {
#ifdef _WIN32
        VirtualFree(h->host_ptr, 0, MEM_RELEASE);
#else
        if (h->used_mmap) {
            munmap(h->host_ptr, static_cast<size_t>(h->alloc_bytes));
        } else {
            free(h->host_ptr);
        }
#endif
        h->host_ptr = nullptr;
    }
    delete h;
    return 0;
}

}  // extern "C"
