/*
 * Ayaka UnifiedIoLink Zero-Spin GPU<->Host Doorbell (CUDA-Graph-Safe).
 *
 * Uses pinned host-mapped 64-bit memory (cudaHostAllocMapped) + dynamic CUDA Driver API
 * cuStreamWriteValue64 / cuStreamWaitValue64 so GPU streams signal and wait on host I/O
 * batches with 0% SM spin overhead (no busy-wait while-loop kernels burning SMs!).
 * Falls back cleanly to a tiny __nanosleep(64) backoff kernel when stream memops are disabled.
 */

#include "ayaka_io_daemon.h"
#include "ayaka_kernels.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <new>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {

using CUresult_dyn = int;
using CUstream_dyn = void*;
using CUdeviceptr_dyn = uint64_t;
/* Exact CUDA Driver API CUstreamWaitValue_flags values from cuda.h */
constexpr unsigned int kWaitFlagGeq   = 0x0u;       /* CU_STREAM_WAIT_VALUE_GEQ */
constexpr unsigned int kWaitFlagEq    = 0x1u;       /* CU_STREAM_WAIT_VALUE_EQ */
constexpr unsigned int kWaitFlagFlush = (1u << 30); /* CU_STREAM_WAIT_VALUE_FLUSH */

constexpr int kCuAttrCanUseMemOpsV1       = 92;  /* CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1 */
constexpr int kCuAttrCanFlushRemoteWrites = 98;  /* CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES */
constexpr int kCuAttrCanUse64BitMemOps    = 122; /* CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS */

using FnCuDeviceGetAttribute = CUresult_dyn (*)(int*, int, int);
using FnCuStreamWriteValue64 = CUresult_dyn (*)(CUstream_dyn, CUdeviceptr_dyn, uint64_t, unsigned int);
using FnCuStreamWaitValue64 = CUresult_dyn (*)(CUstream_dyn, CUdeviceptr_dyn, uint64_t, unsigned int);
using FnCuStreamWriteValue32 = CUresult_dyn (*)(CUstream_dyn, CUdeviceptr_dyn, uint32_t, unsigned int);
using FnCuStreamWaitValue32 = CUresult_dyn (*)(CUstream_dyn, CUdeviceptr_dyn, uint32_t, unsigned int);

struct DriverMemOps {
    bool initialized = false;
    FnCuDeviceGetAttribute device_get_attr = nullptr;
    FnCuStreamWriteValue64 write64 = nullptr;
    FnCuStreamWaitValue64 wait64 = nullptr;
    FnCuStreamWriteValue32 write32 = nullptr;
    FnCuStreamWaitValue32 wait32 = nullptr;
    /* Cached per-device capability probe (avoids speculative failures inside CUDA Graph capture). */
    int8_t can_memops32[64]{};
    int8_t can_memops64[64]{};
    int8_t can_flush[64]{};
};

DriverMemOps& get_driver_memops() {
    static DriverMemOps ops;
    if (ops.initialized) {
        return ops;
    }
    ops.initialized = true;
#ifdef _WIN32
    HMODULE mod = GetModuleHandleA("nvcuda.dll");
    if (!mod) mod = LoadLibraryA("nvcuda.dll");
    if (mod) {
        ops.device_get_attr = reinterpret_cast<FnCuDeviceGetAttribute>(
            GetProcAddress(mod, "cuDeviceGetAttribute")
        );
        ops.write64 = reinterpret_cast<FnCuStreamWriteValue64>(
            GetProcAddress(mod, "cuStreamWriteValue64_v2")
        );
        if (!ops.write64) {
            ops.write64 = reinterpret_cast<FnCuStreamWriteValue64>(
                GetProcAddress(mod, "cuStreamWriteValue64")
            );
        }
        ops.wait64 = reinterpret_cast<FnCuStreamWaitValue64>(
            GetProcAddress(mod, "cuStreamWaitValue64_v2")
        );
        if (!ops.wait64) {
            ops.wait64 = reinterpret_cast<FnCuStreamWaitValue64>(
                GetProcAddress(mod, "cuStreamWaitValue64")
            );
        }
        ops.write32 = reinterpret_cast<FnCuStreamWriteValue32>(
            GetProcAddress(mod, "cuStreamWriteValue32_v2")
        );
        if (!ops.write32) {
            ops.write32 = reinterpret_cast<FnCuStreamWriteValue32>(
                GetProcAddress(mod, "cuStreamWriteValue32")
            );
        }
        ops.wait32 = reinterpret_cast<FnCuStreamWaitValue32>(
            GetProcAddress(mod, "cuStreamWaitValue32_v2")
        );
        if (!ops.wait32) {
            ops.wait32 = reinterpret_cast<FnCuStreamWaitValue32>(
                GetProcAddress(mod, "cuStreamWaitValue32")
            );
        }
    }
#else
    void* mod = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!mod) mod = dlopen("libcuda.so.1", RTLD_LAZY);
    if (mod) {
        ops.device_get_attr = reinterpret_cast<FnCuDeviceGetAttribute>(
            dlsym(mod, "cuDeviceGetAttribute")
        );
        ops.write64 = reinterpret_cast<FnCuStreamWriteValue64>(dlsym(mod, "cuStreamWriteValue64_v2"));
        if (!ops.write64) {
            ops.write64 = reinterpret_cast<FnCuStreamWriteValue64>(dlsym(mod, "cuStreamWriteValue64"));
        }
        ops.wait64 = reinterpret_cast<FnCuStreamWaitValue64>(dlsym(mod, "cuStreamWaitValue64_v2"));
        if (!ops.wait64) {
            ops.wait64 = reinterpret_cast<FnCuStreamWaitValue64>(dlsym(mod, "cuStreamWaitValue64"));
        }
        ops.write32 = reinterpret_cast<FnCuStreamWriteValue32>(dlsym(mod, "cuStreamWriteValue32_v2"));
        if (!ops.write32) {
            ops.write32 = reinterpret_cast<FnCuStreamWriteValue32>(dlsym(mod, "cuStreamWriteValue32"));
        }
        ops.wait32 = reinterpret_cast<FnCuStreamWaitValue32>(dlsym(mod, "cuStreamWaitValue32_v2"));
        if (!ops.wait32) {
            ops.wait32 = reinterpret_cast<FnCuStreamWaitValue32>(dlsym(mod, "cuStreamWaitValue32"));
        }
    }
#endif
    return ops;
}

static void ensure_device_memops_probed(DriverMemOps& ops, int dev) {
    if (dev < 0 || dev >= 64 || ops.can_memops32[dev] != 0) {
        return;
    }
    int v1 = 0, v64 = 0, vflush = 0;
    if (ops.device_get_attr) {
        ops.device_get_attr(&v1, kCuAttrCanUseMemOpsV1, dev);
        ops.device_get_attr(&v64, kCuAttrCanUse64BitMemOps, dev);
        ops.device_get_attr(&vflush, kCuAttrCanFlushRemoteWrites, dev);
    }
    /* CUDA 12+ _v2 memops work whenever either v1 or 64-bit memops attribute is enabled. */
    ops.can_memops32[dev] = (ops.write32 && ops.wait32 && (v1 != 0 || v64 != 0)) ? 1 : -1;
    ops.can_memops64[dev] = (ops.write64 && ops.wait64 && (v64 != 0 || v1 != 0)) ? 1 : -1;
    ops.can_flush[dev] = (vflush != 0) ? 1 : -1;
}

static bool device_can_memops32(DriverMemOps& ops, unsigned int* flush_flag_out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        if (flush_flag_out) *flush_flag_out = 0u;
        return false;
    }
    ensure_device_memops_probed(ops, dev);
    if (flush_flag_out) {
        *flush_flag_out = (ops.can_flush[dev] > 0) ? kWaitFlagFlush : 0u;
    }
    return ops.can_memops32[dev] > 0;
}

static bool device_can_memops64(DriverMemOps& ops, unsigned int* flush_flag_out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        if (flush_flag_out) *flush_flag_out = 0u;
        return false;
    }
    ensure_device_memops_probed(ops, dev);
    if (flush_flag_out) {
        *flush_flag_out = (ops.can_flush[dev] > 0) ? kWaitFlagFlush : 0u;
    }
    return ops.can_memops64[dev] > 0;
}

__global__ void doorbell_write_fallback_kernel(volatile uint64_t* dev_ptr, uint64_t value) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        *dev_ptr = value;
        __threadfence_system();
    }
}

__global__ void doorbell_wait_nanosleep_kernel(volatile uint64_t* dev_ptr, uint64_t target) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (*dev_ptr < target) {
#if __CUDA_ARCH__ >= 700
            __nanosleep(256u);
#endif
        }
        __threadfence_system();
    }
}

__global__ void doorbell_write32_fallback_kernel(volatile uint32_t* dev_ptr, uint32_t value) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        *dev_ptr = value;
        __threadfence_system();
    }
}

__global__ void doorbell_wait_eq32_nanosleep_kernel(volatile uint32_t* dev_ptr, uint32_t value) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (*dev_ptr != value) {
#if __CUDA_ARCH__ >= 700
            __nanosleep(64u);
#endif
        }
        __threadfence_system();
    }
}

struct DoorbellHandle {
    uint64_t* host_ptr = nullptr;
    uint64_t* dev_ptr = nullptr;
};

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_doorbell_alloc(void** handle_out, uint64_t** host_ptr_out) {
    if (!handle_out || !host_ptr_out) {
        return -1;
    }
    DoorbellHandle* h = new (std::nothrow) DoorbellHandle{};
    if (!h) {
        return -2;
    }
    cudaError_t err = cudaHostAlloc(
        reinterpret_cast<void**>(&h->host_ptr),
        sizeof(uint64_t) * 8u,  // 64-byte cacheline
        cudaHostAllocMapped | cudaHostAllocPortable
    );
    if (err != cudaSuccess) {
        delete h;
        return -3;
    }
    err = cudaHostGetDevicePointer(reinterpret_cast<void**>(&h->dev_ptr), h->host_ptr, 0u);
    if (err != cudaSuccess) {
        cudaFreeHost(h->host_ptr);
        delete h;
        return -4;
    }
    h->host_ptr[0] = 0ULL;
    h->host_ptr[1] = 0ULL;
    *handle_out = h;
    *host_ptr_out = h->host_ptr;
    return 0;
}

AYAKA_API int32_t ayaka_doorbell_free(void* handle) {
    if (!handle) {
        return 0;
    }
    DoorbellHandle* h = reinterpret_cast<DoorbellHandle*>(handle);
    if (h->host_ptr) {
        cudaFreeHost(h->host_ptr);
        h->host_ptr = nullptr;
    }
    delete h;
    return 0;
}

AYAKA_API int32_t ayaka_doorbell_stream_signal(
    void* handle,
    int32_t slot_index,
    uint64_t value,
    void* stream
) {
    if (!handle || slot_index < 0 || slot_index >= 8) {
        return -1;
    }
    DoorbellHandle* h = reinterpret_cast<DoorbellHandle*>(handle);
    DriverMemOps& ops = get_driver_memops();
    CUdeviceptr_dyn ptr = reinterpret_cast<CUdeviceptr_dyn>(h->dev_ptr + slot_index);
    if (device_can_memops64(ops, nullptr) && ops.write64(stream, ptr, value, 0u) == 0) {
        return 0;
    }
    doorbell_write_fallback_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        h->dev_ptr + slot_index, value
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

AYAKA_API int32_t ayaka_doorbell_stream_wait(
    void* handle,
    int32_t slot_index,
    uint64_t target_value,
    void* stream
) {
    if (!handle || slot_index < 0 || slot_index >= 8) {
        return -1;
    }
    DoorbellHandle* h = reinterpret_cast<DoorbellHandle*>(handle);
    DriverMemOps& ops = get_driver_memops();
    CUdeviceptr_dyn ptr = reinterpret_cast<CUdeviceptr_dyn>(h->dev_ptr + slot_index);
    unsigned int flush_flag = 0u;
    if (device_can_memops64(ops, &flush_flag) &&
        ops.wait64(stream, ptr, target_value, kWaitFlagGeq | flush_flag) == 0) {
        return 0;
    }
    doorbell_wait_nanosleep_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        h->dev_ptr + slot_index, target_value
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

AYAKA_API int32_t ayaka_doorbell_stream_write32_ptr(
    uint64_t dev_addr,
    uint32_t value,
    void* stream
) {
    if (dev_addr == 0ULL) {
        return -1;
    }
    DriverMemOps& ops = get_driver_memops();
    if (device_can_memops32(ops, nullptr) && ops.write32(stream, dev_addr, value, 0u) == 0) {
        return 0;
    }
    doorbell_write32_fallback_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(dev_addr)), value
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

AYAKA_API int32_t ayaka_doorbell_stream_wait_eq32_ptr(
    uint64_t dev_addr,
    uint32_t value,
    void* stream
) {
    if (dev_addr == 0ULL) {
        return -1;
    }
    DriverMemOps& ops = get_driver_memops();
    unsigned int flush_flag = 0u;
    if (device_can_memops32(ops, &flush_flag) &&
        ops.wait32(stream, dev_addr, value, kWaitFlagEq | flush_flag) == 0) {
        return 0;
    }
    doorbell_wait_eq32_nanosleep_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(dev_addr)), value
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

}  // extern "C"
