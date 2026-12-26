/*
 * Small integers between the device and pinned host memory, written by a kernel.
 *
 * A graph that is all kernels is launched and run without a copy engine. A memory copy node would
 * wait in the queue of that engine, behind whatever large copies another stream has put there.
 *
 * ayaka_gather_host_rows goes the same way for the few rows a step needs of a table in host memory,
 * and ayaka_merge_host_rows for rows that the host is still computing when the graph is launched.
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

template <typename Id>
__global__ void gather_host_rows_kernel(
    const uint64_t* __restrict__ table,
    const Id* __restrict__ ids,
    uint64_t* __restrict__ out,
    int32_t words
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const uint64_t* source = table + static_cast<int64_t>(ids[row]) * words;
    for (int32_t i = threadIdx.x; i < words; i += blockDim.x) {
        out[row * words + i] = source[i];
    }
}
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

template <typename Id>
__global__ void mono_stage_route_kernel(
    const int32_t* __restrict__ d_key_to_slot,
    const Id* __restrict__ ids_gpu,
    const uint64_t* __restrict__ x_gpu,
    int32_t* __restrict__ slots_gpu,
    int32_t* __restrict__ marks_gpu,
    int32_t* __restrict__ d_has_miss,
    int64_t* __restrict__ d_step_counters,
    int32_t* __restrict__ d_gpu_hits,
    const volatile AyakaMonoHeader* __restrict__ hdr,
    volatile int32_t* __restrict__ pinned_doorbell,
    volatile int32_t* __restrict__ pinned_routed,
    volatile uint64_t* __restrict__ pinned_x,
    int32_t layer_base,
    int32_t num_experts,
    int32_t max_rows,
    int32_t top_k,
    int32_t row_words
) {
    __shared__ int32_t s_step_seq;
    __shared__ int32_t s_active_rows;
    __shared__ int32_t s_misses;
    __shared__ int32_t s_hits;

    if (threadIdx.x == 0) {
        s_step_seq = hdr->step_seq;
        const int32_t ar = hdr->active_rows;
        s_active_rows = ar < 0 ? 0 : (ar > max_rows ? max_rows : ar);
        s_misses = 0;
        s_hits = 0;
    }
    __syncthreads();

    const int32_t active = s_active_rows * top_k;
    const int32_t total = max_rows * top_k;
    for (int32_t r = threadIdx.x; r < total; r += blockDim.x) {
        if (r < active) {
            const int32_t eid = static_cast<int32_t>(ids_gpu[r]);
            const int32_t slot =
                (eid >= 0 && eid < num_experts) ? d_key_to_slot[layer_base + eid] : 0;
            slots_gpu[r] = slot;
            if (slot == 0) {
                marks_gpu[r] = 1;
                atomicAdd(&s_misses, 1);
            } else {
                marks_gpu[r] = 0;
                atomicAdd(&s_hits, 1);
                if (d_gpu_hits != nullptr) {
                    atomicAdd(&d_gpu_hits[layer_base + eid], 1);
                }
            }
        } else {
            slots_gpu[r] = 0;
            marks_gpu[r] = 0;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        *d_has_miss = s_misses > 0 ? 1 : 0;
        d_step_counters[0] += static_cast<int64_t>(s_hits);
        d_step_counters[1] += static_cast<int64_t>(s_misses);
    }
    if (s_misses == 0) {
        return;
    }

    for (int32_t r = threadIdx.x; r < active; r += blockDim.x) {
        pinned_routed[r] = static_cast<int32_t>(ids_gpu[r]);
    }
    if (x_gpu != nullptr && pinned_x != nullptr) {
        const int32_t total_words = s_active_rows * row_words;
        for (int32_t w = threadIdx.x; w < total_words; w += blockDim.x) {
            pinned_x[w] = x_gpu[w];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *pinned_doorbell = s_step_seq;
        __threadfence_system();
    }
}

__global__ void mono_wait_dma_kernel(
    int32_t* __restrict__ d_key_to_slot,
    int32_t* __restrict__ slots_gpu,
    const int32_t* __restrict__ d_has_miss,
    const volatile AyakaMonoHeader* __restrict__ hdr,
    const volatile int32_t* __restrict__ pinned_ready,
    const volatile int32_t* __restrict__ pinned_chosen,
    const volatile int32_t* __restrict__ pinned_updates,
    int32_t total_routes
) {
    if (*d_has_miss == 0) {
        return;
    }
    if (threadIdx.x == 0) {
        const int32_t seq = hdr->step_seq;
        while (*pinned_ready != seq) {
        }
        __threadfence_system();
        const int32_t num_pairs = pinned_updates[0];
        for (int32_t i = 0; i < num_pairs; ++i) {
            const int32_t key = pinned_updates[1 + 2 * i];
            const int32_t val = pinned_updates[2 + 2 * i];
            d_key_to_slot[key] = val;
        }
    }
    __syncthreads();
    for (int32_t r = threadIdx.x; r < total_routes; r += blockDim.x) {
        slots_gpu[r] = pinned_chosen[r];
    }
}

__global__ void mono_merge_host_rows_kernel(
    const volatile uint64_t* __restrict__ host_rows,
    const volatile int32_t* __restrict__ ready,
    const int32_t* __restrict__ marks,
    const int32_t* __restrict__ d_has_miss,
    const volatile AyakaMonoHeader* __restrict__ hdr,
    uint64_t* __restrict__ out,
    int32_t words
) {
    if (*d_has_miss == 0) {
        return;
    }
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (marks[row] == 0) {
        return;
    }
    if (threadIdx.x == 0) {
        const int32_t seq = hdr->step_seq;
        while (ready[row] != seq) {
        }
        __threadfence_system();
    }
    __syncthreads();
    for (int32_t i = threadIdx.x; i < words; i += blockDim.x) {
        out[row * words + i] = host_rows[row * words + i];
    }
}

__global__ void mono_step_done_kernel(
    volatile AyakaMonoHeader* __restrict__ hdr,
    int64_t* __restrict__ d_step_counters
) {
    hdr->step_hits = d_step_counters[0];
    hdr->step_misses = d_step_counters[1];
    d_step_counters[0] = 0;
    d_step_counters[1] = 0;
    __threadfence_system();
    hdr->done_seq = hdr->step_seq;
    __threadfence_system();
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

AYAKA_API int32_t ayaka_gather_host_rows(
    const void* table,
    const void* ids,
    void* out,
    int32_t rows,
    int32_t row_bytes,
    int32_t id_bytes,
    void* stream
) {
    if (rows <= 0) {
        return 0;
    }
    if (!table || !ids || !out || row_bytes <= 0 || row_bytes % 8 != 0 ||
        (id_bytes != 4 && id_bytes != 8)) {
        return -1;
    }
    void* mapped = nullptr;
    if (cudaHostGetDevicePointer(&mapped, const_cast<void*>(table), 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    const auto* source = reinterpret_cast<const uint64_t*>(mapped);
    auto* target = reinterpret_cast<uint64_t*>(out);
    const auto on = reinterpret_cast<cudaStream_t>(stream);
    const int32_t words = row_bytes / 8;
    if (id_bytes == 4) {
        gather_host_rows_kernel<<<rows, kRowThreads, 0, on>>>(
            source, reinterpret_cast<const int32_t*>(ids), target, words
        );
    } else {
        gather_host_rows_kernel<<<rows, kRowThreads, 0, on>>>(
            source, reinterpret_cast<const int64_t*>(ids), target, words
        );
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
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

AYAKA_API int32_t ayaka_mono_stage_route(
    const int32_t* d_key_to_slot,
    const void* ids_gpu,
    const void* x_gpu,
    int32_t* slots_gpu,
    int32_t* marks_gpu,
    int32_t* d_has_miss,
    int64_t* d_step_counters,
    int32_t* d_gpu_hits,
    void* hdr_pinned,
    int32_t* pinned_doorbell,
    int32_t* pinned_routed,
    void* pinned_x,
    int32_t layer_base,
    int32_t num_experts,
    int32_t max_rows,
    int32_t top_k,
    int32_t id_bytes,
    int32_t row_bytes,
    void* stream
) {
    if (!d_key_to_slot || !ids_gpu || !slots_gpu || !marks_gpu || !d_has_miss || !d_step_counters ||
        !hdr_pinned || !pinned_doorbell || !pinned_routed || num_experts <= 0 || max_rows <= 0 ||
        top_k <= 0 || (id_bytes != 4 && id_bytes != 8) || (x_gpu && (!pinned_x || row_bytes % 8))) {
        return -1;
    }
    void* mapped_hdr = nullptr;
    void* mapped_db = nullptr;
    void* mapped_routed = nullptr;
    void* mapped_x = nullptr;
    if (cudaHostGetDevicePointer(&mapped_hdr, hdr_pinned, 0) != cudaSuccess ||
        cudaHostGetDevicePointer(&mapped_db, pinned_doorbell, 0) != cudaSuccess ||
        cudaHostGetDevicePointer(&mapped_routed, pinned_routed, 0) != cudaSuccess ||
        (pinned_x && cudaHostGetDevicePointer(&mapped_x, pinned_x, 0) != cudaSuccess)) {
        cudaGetLastError();
        return -2;
    }
    const auto on = reinterpret_cast<cudaStream_t>(stream);
    const int32_t row_words = row_bytes / 8;
    if (id_bytes == 4) {
        mono_stage_route_kernel<int32_t><<<1, kMaxThreads, 0, on>>>(
            d_key_to_slot,
            reinterpret_cast<const int32_t*>(ids_gpu),
            reinterpret_cast<const uint64_t*>(x_gpu),
            slots_gpu,
            marks_gpu,
            d_has_miss,
            d_step_counters,
            d_gpu_hits,
            reinterpret_cast<const volatile AyakaMonoHeader*>(mapped_hdr),
            reinterpret_cast<volatile int32_t*>(mapped_db),
            reinterpret_cast<volatile int32_t*>(mapped_routed),
            reinterpret_cast<volatile uint64_t*>(mapped_x),
            layer_base,
            num_experts,
            max_rows,
            top_k,
            row_words
        );
    } else {
        mono_stage_route_kernel<int64_t><<<1, kMaxThreads, 0, on>>>(
            d_key_to_slot,
            reinterpret_cast<const int64_t*>(ids_gpu),
            reinterpret_cast<const uint64_t*>(x_gpu),
            slots_gpu,
            marks_gpu,
            d_has_miss,
            d_step_counters,
            d_gpu_hits,
            reinterpret_cast<const volatile AyakaMonoHeader*>(mapped_hdr),
            reinterpret_cast<volatile int32_t*>(mapped_db),
            reinterpret_cast<volatile int32_t*>(mapped_routed),
            reinterpret_cast<volatile uint64_t*>(mapped_x),
            layer_base,
            num_experts,
            max_rows,
            top_k,
            row_words
        );
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

AYAKA_API int32_t ayaka_mono_wait_dma(
    int32_t* d_key_to_slot,
    int32_t* slots_gpu,
    const int32_t* d_has_miss,
    void* hdr_pinned,
    const int32_t* pinned_ready,
    const int32_t* pinned_chosen,
    const int32_t* pinned_updates,
    int32_t total_routes,
    void* stream
) {
    if (!d_key_to_slot || !slots_gpu || !d_has_miss || !hdr_pinned || !pinned_ready ||
        !pinned_chosen || !pinned_updates || total_routes <= 0) {
        return -1;
    }
    void* mapped_hdr = nullptr;
    void* mapped_ready = nullptr;
    void* mapped_chosen = nullptr;
    void* mapped_updates = nullptr;
    if (cudaHostGetDevicePointer(&mapped_hdr, hdr_pinned, 0) != cudaSuccess ||
        cudaHostGetDevicePointer(&mapped_ready, const_cast<int32_t*>(pinned_ready), 0) !=
            cudaSuccess ||
        cudaHostGetDevicePointer(&mapped_chosen, const_cast<int32_t*>(pinned_chosen), 0) !=
            cudaSuccess ||
        cudaHostGetDevicePointer(&mapped_updates, const_cast<int32_t*>(pinned_updates), 0) !=
            cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    const int32_t threads = total_routes < 128 ? (total_routes < 32 ? 32 : total_routes) : 128;
    mono_wait_dma_kernel<<<1, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        d_key_to_slot,
        slots_gpu,
        d_has_miss,
        reinterpret_cast<const volatile AyakaMonoHeader*>(mapped_hdr),
        reinterpret_cast<const volatile int32_t*>(mapped_ready),
        reinterpret_cast<const volatile int32_t*>(mapped_chosen),
        reinterpret_cast<const volatile int32_t*>(mapped_updates),
        total_routes
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

AYAKA_API int32_t ayaka_mono_merge_host_rows(
    const void* host_rows_pinned,
    const int32_t* ready_pinned,
    const int32_t* marks_gpu,
    const int32_t* d_has_miss,
    void* hdr_pinned,
    void* out_gpu,
    int32_t rows,
    int32_t row_bytes,
    void* stream
) {
    if (rows <= 0) {
        return 0;
    }
    if (!host_rows_pinned || !ready_pinned || !marks_gpu || !d_has_miss || !hdr_pinned ||
        !out_gpu || row_bytes <= 0 || row_bytes % 8 != 0) {
        return -1;
    }
    void* mapped_rows = nullptr;
    void* mapped_ready = nullptr;
    void* mapped_hdr = nullptr;
    if (cudaHostGetDevicePointer(&mapped_rows, const_cast<void*>(host_rows_pinned), 0) !=
            cudaSuccess ||
        cudaHostGetDevicePointer(&mapped_ready, const_cast<int32_t*>(ready_pinned), 0) !=
            cudaSuccess ||
        cudaHostGetDevicePointer(&mapped_hdr, hdr_pinned, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    mono_merge_host_rows_kernel<<<rows, kRowThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const volatile uint64_t*>(mapped_rows),
        reinterpret_cast<const volatile int32_t*>(mapped_ready),
        marks_gpu,
        d_has_miss,
        reinterpret_cast<const volatile AyakaMonoHeader*>(mapped_hdr),
        reinterpret_cast<uint64_t*>(out_gpu),
        row_bytes / 8
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

AYAKA_API int32_t ayaka_mono_step_done(void* hdr_pinned, int64_t* d_step_counters, void* stream) {
    if (!hdr_pinned || !d_step_counters) {
        return -1;
    }
    void* mapped_hdr = nullptr;
    if (cudaHostGetDevicePointer(&mapped_hdr, hdr_pinned, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    mono_step_done_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<volatile AyakaMonoHeader*>(mapped_hdr), d_step_counters
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // extern "C"
