/*
 * Multi-precision experts evaluated on the host (FP32, BF16, FP16, FP8 block-128 & channel,
 * INT4 group sym/asym, MXFP4 block-32, NVFP4 block-16).
 *
 * An expert that is not on the device can be copied there, or its few rows can be sent to it: the
 * host only has to read its weights once, which main memory does several times faster than the bus.
 * The arithmetic follows the GPU kernels (float32 sums, compute_dtype activations and outputs), so
 * a route gives the same value on both sides up to floating-point reduction order.
 */

#pragma once

#include <stdint.h>

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "ayaka_kernels.h"

namespace ayaka {

// Legacy block-FP8 layout kept for source compatibility with internal callers.
struct ExpertLayout {
    int32_t hidden;
    int32_t inner;
    int64_t gate_up_at;
    int64_t down_at;
    int64_t gate_up_scale_at;
    int64_t down_scale_at;
};

constexpr int32_t kBlock = 128;
constexpr int32_t kMaxExpertRows = 8;

// One expert and the rows routed to it.
struct ExpertJob {
    const uint8_t* slab;
    int32_t rows;
    const float* x[kMaxExpertRows];  // [hidden] float32
    void* out[kMaxExpertRows];       // [hidden] in layout.compute_dtype (BF16/FP16/FP32)
};

// Descriptor for a single matrix (gate_up or down) passed to polymorphic host row kernels.
struct HostRowParams {
    const uint8_t* w;
    const void* scales;     // nullptr for float; fp32 for fp8; compute_dtype for int4; u8 for fp4
    const uint8_t* zeros;   // nullptr except INT4_G128_ASYM ([rows, cols/group_size] uint8)
    int32_t columns;
    int32_t group_size;
    int32_t zp_offset;
    int32_t compute_dtype;  // AyakaDType (0=BF16, 1=FP16, 2=FP32)
    float global_scale;     // 1.0f except NVFP4
};

// out[m][n] = dot(dequant(w[n, :]), x[m]) for n in [begin, end), m in [0, rows).
using HostRowsKernel = void (*)(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
);

// Legacy FP8 block-128 row kernels (kept direct so AVX-512/AVX2 paths have zero overhead).
void fp8_rows_scalar(
    const uint8_t*, const float*, int32_t, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void fp8_rows_avx2(
    const uint8_t*, const float*, int32_t, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void fp8_rows_avx512(
    const uint8_t*, const float*, int32_t, int32_t, int32_t, const float* const*, float* const*, int32_t
);

// FP8 per-channel row kernels.
void fp8_channel_rows_scalar(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void fp8_channel_rows_avx2(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void fp8_channel_rows_avx512(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);

// Float (FP32 / BF16 / FP16) row kernels.
void fp32_rows_scalar(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void fp32_rows_avx2(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void fp32_rows_avx512(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);

void bf16_rows_scalar(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void bf16_rows_avx2(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void bf16_rows_avx512(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);

void fp16_rows_scalar(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void fp16_rows_avx2(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void fp16_rows_avx512(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);

// INT4 packed_k (group symmetric & asymmetric) row kernels.
void int4_sym_rows_scalar(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void int4_sym_rows_avx2(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void int4_sym_rows_avx512(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);

void int4_asym_rows_scalar(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void int4_asym_rows_avx2(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void int4_asym_rows_avx512(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);

// FP4 (MXFP4 block-32 E2M1+UE8M0 & NVFP4 block-16 E2M1+E4M3) row kernels.
void mxfp4_rows_scalar(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void mxfp4_rows_avx2(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void mxfp4_rows_avx512(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);

void nvfp4_rows_scalar(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void nvfp4_rows_avx2(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void nvfp4_rows_avx512(
    const HostRowParams&, int32_t, int32_t, const float* const*, float* const*, int32_t
);

// Scalar activation conversion helpers shared with paged_replay.cc.
float host_load_act_elem(const void* src, int64_t idx, int32_t compute_dtype);
void host_store_act_elem(void* dst, int64_t idx, float value, int32_t compute_dtype);
int32_t host_act_elem_bytes(int32_t compute_dtype);
float host_round_act_elem(float value, int32_t compute_dtype);

class HostExperts {
public:
    // Legacy FP8 block-128 constructor.
    HostExperts(const ExpertLayout& layout, int32_t threads);
    // Universal format-polymorphic constructor.
    HostExperts(const AyakaExpertLayoutV2& layout, int32_t threads);
    ~HostExperts();
    HostExperts(const HostExperts&) = delete;
    HostExperts& operator=(const HostExperts&) = delete;

    const AyakaExpertLayoutV2& layout() const { return layout_; }

    // Between enter() and leave() the workers wait for jobs without sleeping.
    void enter();
    void leave();

    // Evaluates the jobs on all threads and returns when their outputs are written. The calling
    // thread runs `poll(context)` between its units.
    using Poll = void (*)(void*);
    void run(const ExpertJob* jobs, int32_t count, Poll poll = nullptr, void* context = nullptr);

    // Makes room for `count` jobs, so that run() does not allocate.
    void reserve(int32_t count);

private:
    void start_workers(int32_t threads);
    void work_loop();
    bool take_unit();
    void do_unit(int32_t unit);
    void run_phase(int32_t phase, int32_t units, Poll poll, void* context);

    AyakaExpertLayoutV2 layout_;
    HostRowsKernel rows_kernel_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::atomic<bool> stop_{false};
    std::atomic<int32_t> active_{0};

    // epoch : 24 | units : 20 | next unit : 20. One word, so that a late worker can never take a unit
    // of a phase it does not know about.
    std::atomic<uint64_t> ticket_{0};
    std::atomic<int32_t> done_{0};
    uint64_t epoch_ = 0;
    int32_t phase_ = 0;
    const ExpertJob* jobs_ = nullptr;
    std::vector<float> act_;  // [jobs, rows, inner]
};

}  // namespace ayaka
