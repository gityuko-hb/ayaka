/*
 * Block-FP8 experts evaluated on the host.
 *
 * An expert that is not on the device can be copied there, or its few rows can be sent to it: the
 * host only has to read its weights once, which main memory does several times faster than the bus.
 * The arithmetic follows the GPU kernel (float32 sums, BF16 activations and outputs), so a route
 * gives the same value on both sides up to the order in which float32 terms are added.
 */

#pragma once

#include <stdint.h>

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace ayaka {

// Where the parts of an expert lie in its slab. gate_up is [2 * inner, hidden], down [hidden, inner],
// both float8_e4m3fn with one float32 scale per 128 x 128 block.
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
    const float* x[kMaxExpertRows];  // [hidden]
    uint16_t* out[kMaxExpertRows];   // [hidden], BF16
};

// out[m][n] = sum_b scales[n / 128, b] * sum_{k in b} w[n, k] * x[m][k] for n in [begin, end).
using Fp8Rows = void (*)(
    const uint8_t* w,
    const float* scales,
    int32_t columns,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
);

void fp8_rows_scalar(
    const uint8_t*, const float*, int32_t, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void fp8_rows_avx2(
    const uint8_t*, const float*, int32_t, int32_t, int32_t, const float* const*, float* const*, int32_t
);
void fp8_rows_avx512(
    const uint8_t*, const float*, int32_t, int32_t, int32_t, const float* const*, float* const*, int32_t
);

class HostExperts {
public:
    // `threads` includes the caller of run().
    HostExperts(const ExpertLayout& layout, int32_t threads);
    ~HostExperts();
    HostExperts(const HostExperts&) = delete;
    HostExperts& operator=(const HostExperts&) = delete;

    const ExpertLayout& layout() const { return layout_; }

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
    void work_loop();
    bool take_unit();
    void do_unit(int32_t unit);
    void run_phase(int32_t phase, int32_t units, Poll poll, void* context);

    ExpertLayout layout_;
    Fp8Rows fp8_rows_;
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
