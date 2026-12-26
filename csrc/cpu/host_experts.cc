/*
 * The worker threads and the two phases of host_experts.h, and the C entry points around them.
 */

#include "host_experts.h"

#include <math.h>
#include <string.h>

#include <algorithm>
#include <new>

#include "ayaka_kernels.h"

#if defined(_M_X64)
#include <intrin.h>
#elif defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace ayaka {

namespace {

constexpr int32_t kInnerUnit = 16;  // rows of gate and of up in one unit: 64 KiB of a 2,048 wide model
constexpr int32_t kDownUnit = 64;
constexpr int32_t kSpins = 4096;    // before a waiting thread offers its core to another one

inline void cpu_relax() {
#if defined(_M_X64) || defined(__x86_64__)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

inline float e4m3(uint8_t v) {
    const int32_t exponent = (v >> 3) & 15;
    const int32_t mantissa = v & 7;
    const float value = exponent == 0
                            ? ldexpf(static_cast<float>(mantissa), -9)
                            : ldexpf(static_cast<float>(8 + mantissa), exponent - 10);
    return (v & 0x80) != 0 ? -value : value;
}

inline uint16_t to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

inline float from_bf16(uint16_t value) {
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

// The AVX-512 rows need the byte and word instructions besides the foundation.
bool has_avx512bw() {
#if defined(_M_X64)
    int info[4]{};
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 30)) != 0;
#elif defined(__x86_64__)
    unsigned int a = 0, b = 0, c = 0, d = 0;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) != 0 && (b & (1u << 30)) != 0;
#else
    return false;
#endif
}

Fp8Rows best_rows() {
#if defined(_M_X64) || defined(__x86_64__)
    const int32_t level = ayaka_cpu_simd_level();
    if (level >= 2 && has_avx512bw()) {
        return fp8_rows_avx512;
    }
    if (level >= 1) {
        return fp8_rows_avx2;
    }
#endif
    return fp8_rows_scalar;
}

inline uint64_t pack(uint64_t epoch, int32_t units) {
    return (epoch << 40) | (static_cast<uint64_t>(units) << 20);
}
inline int32_t units_of(uint64_t ticket) { return static_cast<int32_t>((ticket >> 20) & 0xFFFFF); }
inline int32_t next_of(uint64_t ticket) { return static_cast<int32_t>(ticket & 0xFFFFF); }

}  // namespace

void fp8_rows_scalar(
    const uint8_t* w,
    const float* scales,
    int32_t columns,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    static const std::vector<float> table = [] {
        std::vector<float> values(256);
        for (int32_t v = 0; v < 256; ++v) {
            values[v] = e4m3(static_cast<uint8_t>(v));
        }
        return values;
    }();
    const int32_t blocks = columns / kBlock;
    for (int32_t n = begin; n < end; ++n) {
        const uint8_t* row = w + static_cast<int64_t>(n) * columns;
        const float* scale = scales + static_cast<int64_t>(n / kBlock) * blocks;
        for (int32_t m = 0; m < rows; ++m) {
            float total = 0.0f;
            for (int32_t b = 0; b < blocks; ++b) {
                float part = 0.0f;
                for (int32_t k = b * kBlock; k < (b + 1) * kBlock; ++k) {
                    part += table[row[k]] * x[m][k];
                }
                total += part * scale[b];
            }
            out[m][n] = total;
        }
    }
}

HostExperts::HostExperts(const ExpertLayout& layout, int32_t threads)
    : layout_(layout), fp8_rows_(best_rows()) {
    for (int32_t i = 1; i < threads; ++i) {
        workers_.emplace_back([this] { work_loop(); });
    }
}

HostExperts::~HostExperts() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_.store(true, std::memory_order_release);
        active_.store(1, std::memory_order_release);
    }
    wake_.notify_all();
    for (std::thread& worker : workers_) {
        worker.join();
    }
}

void HostExperts::enter() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        active_.fetch_add(1, std::memory_order_release);
    }
    wake_.notify_all();
}

void HostExperts::leave() { active_.fetch_sub(1, std::memory_order_release); }

void HostExperts::work_loop() {
    int32_t idle = 0;
    for (;;) {
        if (take_unit()) {
            idle = 0;
            continue;
        }
        if (active_.load(std::memory_order_acquire) == 0) {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [this] { return active_.load(std::memory_order_acquire) > 0; });
            idle = 0;
        }
        if (stop_.load(std::memory_order_acquire)) {
            return;
        }
        cpu_relax();
        if (++idle % kSpins == 0) {
            std::this_thread::yield();
        }
    }
}

bool HostExperts::take_unit() {
    uint64_t ticket = ticket_.load(std::memory_order_acquire);
    if (next_of(ticket) >= units_of(ticket)) {
        return false;
    }
    ticket = ticket_.fetch_add(1, std::memory_order_acq_rel);
    if (next_of(ticket) >= units_of(ticket)) {
        return false;
    }
    do_unit(next_of(ticket));
    done_.fetch_add(1, std::memory_order_release);
    return true;
}

void HostExperts::do_unit(int32_t unit) {
    const int32_t hidden = layout_.hidden;
    const int32_t inner = layout_.inner;
    const int32_t each = phase_ == 0 ? inner / kInnerUnit : hidden / kDownUnit;
    const int32_t index = unit / each;
    const ExpertJob& job = jobs_[index];
    const auto scales = [&job](int64_t at) { return reinterpret_cast<const float*>(job.slab + at); };
    float* act[kMaxExpertRows];
    for (int32_t m = 0; m < job.rows; ++m) {
        act[m] = act_.data() + (static_cast<int64_t>(index) * kMaxExpertRows + m) * inner;
    }
    if (phase_ == 0) {
        const int32_t begin = (unit % each) * kInnerUnit;
        float gate[kMaxExpertRows][kInnerUnit];
        float up[kMaxExpertRows][kInnerUnit];
        float* gates[kMaxExpertRows];
        float* ups[kMaxExpertRows];
        for (int32_t m = 0; m < job.rows; ++m) {
            gates[m] = gate[m] - begin;
            ups[m] = up[m] - (inner + begin);
        }
        const uint8_t* w = job.slab + layout_.gate_up_at;
        const float* s = scales(layout_.gate_up_scale_at);
        fp8_rows_(w, s, hidden, begin, begin + kInnerUnit, job.x, gates, job.rows);
        fp8_rows_(w, s, hidden, inner + begin, inner + begin + kInnerUnit, job.x, ups, job.rows);
        for (int32_t m = 0; m < job.rows; ++m) {
            for (int32_t i = 0; i < kInnerUnit; ++i) {
                const float g = gate[m][i];
                const float value = (g * (1.0f / (1.0f + expf(-g)))) * up[m][i];
                act[m][begin + i] = from_bf16(to_bf16(value));
            }
        }
        return;
    }
    const int32_t begin = (unit % each) * kDownUnit;
    float value[kMaxExpertRows][kDownUnit];
    float* values[kMaxExpertRows];
    for (int32_t m = 0; m < job.rows; ++m) {
        values[m] = value[m] - begin;
    }
    fp8_rows_(
        job.slab + layout_.down_at, scales(layout_.down_scale_at), inner, begin, begin + kDownUnit,
        act, values, job.rows
    );
    for (int32_t m = 0; m < job.rows; ++m) {
        for (int32_t i = 0; i < kDownUnit; ++i) {
            job.out[m][begin + i] = to_bf16(value[m][i]);
        }
    }
}

void HostExperts::run_phase(int32_t phase, int32_t units, Poll poll, void* context) {
    phase_ = phase;
    done_.store(0, std::memory_order_relaxed);
    epoch_ += 1;
    ticket_.store(pack(epoch_, units), std::memory_order_release);
    while (take_unit()) {
        if (poll != nullptr) {
            poll(context);
        }
    }
    while (done_.load(std::memory_order_acquire) < units) {
        cpu_relax();
    }
}

void HostExperts::reserve(int32_t count) {
    const size_t needed = static_cast<size_t>(count) * kMaxExpertRows * layout_.inner;
    if (act_.size() < needed) {
        act_.resize(needed);
    }
}

void HostExperts::run(const ExpertJob* jobs, int32_t count, Poll poll, void* context) {
    if (count <= 0) {
        return;
    }
    reserve(count);
    jobs_ = jobs;
    run_phase(0, count * (layout_.inner / kInnerUnit), poll, context);
    run_phase(1, count * (layout_.hidden / kDownUnit), poll, context);
}

}  // namespace ayaka

extern "C" {

AYAKA_API void* ayaka_host_experts_create(
    int32_t hidden,
    int32_t inner,
    int64_t gate_up_at,
    int64_t down_at,
    int64_t gate_up_scale_at,
    int64_t down_scale_at,
    int32_t threads
) {
    if (hidden <= 0 || inner <= 0 || hidden % ayaka::kBlock != 0 || inner % ayaka::kBlock != 0 ||
        threads <= 0) {
        return nullptr;
    }
    const ayaka::ExpertLayout layout{
        hidden, inner, gate_up_at, down_at, gate_up_scale_at, down_scale_at
    };
    return new (std::nothrow) ayaka::HostExperts(layout, threads);
}

AYAKA_API void ayaka_host_experts_destroy(void* handle) {
    delete reinterpret_cast<ayaka::HostExperts*>(handle);
}

AYAKA_API int32_t ayaka_host_experts_run(
    void* handle,
    const void* const* slabs,
    int32_t experts,
    const uint16_t* x,
    int32_t rows,
    uint16_t* out
) {
    if (!handle || !slabs || !x || !out || experts < 0 || rows <= 0 ||
        rows > ayaka::kMaxExpertRows) {
        return -1;
    }
    auto* host = reinterpret_cast<ayaka::HostExperts*>(handle);
    const int32_t hidden = host->layout().hidden;
    std::vector<float> wide(static_cast<size_t>(rows) * hidden);
    for (size_t i = 0; i < wide.size(); ++i) {
        wide[i] = ayaka::from_bf16(x[i]);
    }
    std::vector<ayaka::ExpertJob> jobs(static_cast<size_t>(experts));
    for (int32_t e = 0; e < experts; ++e) {
        jobs[e].slab = reinterpret_cast<const uint8_t*>(slabs[e]);
        jobs[e].rows = rows;
        for (int32_t m = 0; m < rows; ++m) {
            jobs[e].x[m] = wide.data() + static_cast<int64_t>(m) * hidden;
            jobs[e].out[m] = out + (static_cast<int64_t>(e) * rows + m) * hidden;
        }
    }
    host->enter();
    host->run(jobs.data(), experts);
    host->leave();
    return 0;
}

}  // extern "C"
