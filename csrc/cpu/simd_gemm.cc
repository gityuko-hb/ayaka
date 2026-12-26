/*
 * Ayaka Wave P3: Runtime CPUID-Dispatched Multi-Threaded CPU SIMD GEMM/GEMV Engine.
 *
 * Compiled WITHOUT global AVX2/AVX-512 flags so CPUID probing is 100% safe on any x86_64/ARM64 CPU.
 * Dispatches row slices across a persistent physical-core worker pool (zero thread-spawn overhead):
 *   level 2: AVX-512F (16-wide BF16 zero-copy GEMV & 16-wide 1-instr vpermps LUT-3)
 *   level 1: AVX2+FMA (8-wide BF16 zero-copy GEMV & 8-wide 1-instr vpermps LUT-3)
 *   level 0: Portable C++17 scalar fallback
 */

#include "ayaka_kernels.h"
#include "simd_gemm_internal.h"

#include <stdint.h>
#include <string.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#endif

namespace {

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
// The _xgetbv intrinsic needs -mxsave on GCC, and this file is built without any ISA flag so that
// probing stays safe on every x86 CPU. Callers check OSXSAVE before they read XCR0.
uint64_t read_xcr0() {
    uint32_t lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (static_cast<uint64_t>(hi) << 32) | lo;
}
#endif

int32_t detect_simd_level() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int info[4]{};
    __cpuid(info, 0);
    int max_leaf = info[0];
    if (max_leaf < 7) {
        return 0;
    }
    int leaf1[4]{};
    __cpuid(leaf1, 1);
    const bool has_osxsave = (leaf1[2] & (1 << 27)) != 0;
    const bool has_fma = (leaf1[2] & (1 << 12)) != 0;
    const bool has_avx = (leaf1[2] & (1 << 28)) != 0;
    if (!has_osxsave || !has_avx || !has_fma) {
        return 0;
    }
    uint64_t xcr0 = _xgetbv(0);
    const bool os_ymm = (xcr0 & 0x6ULL) == 0x6ULL;
    if (!os_ymm) {
        return 0;
    }
    int leaf7[4]{};
    __cpuidex(leaf7, 7, 0);
    const bool has_avx2 = (leaf7[1] & (1 << 5)) != 0;
    const bool has_avx512f = (leaf7[1] & (1 << 16)) != 0;
    const bool os_zmm = (xcr0 & 0xE6ULL) == 0xE6ULL;
    if (has_avx512f && os_zmm) {
        return 2;
    }
    if (has_avx2) {
        return 1;
    }
    return 0;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return 0;
    }
    const bool has_osxsave = (ecx & (1u << 27)) != 0;
    const bool has_fma = (ecx & (1u << 12)) != 0;
    const bool has_avx = (ecx & (1u << 28)) != 0;
    if (!has_osxsave || !has_avx || !has_fma) {
        return 0;
    }
    uint64_t xcr0 = read_xcr0();
    if ((xcr0 & 0x6ULL) != 0x6ULL) {
        return 0;
    }
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        return 0;
    }
    const bool has_avx2 = (ebx & (1u << 5)) != 0;
    const bool has_avx512f = (ebx & (1u << 16)) != 0;
    if (has_avx512f && ((xcr0 & 0xE6ULL) == 0xE6ULL)) {
        return 2;
    }
    if (has_avx2) {
        return 1;
    }
    return 0;
#else
    return 0;
#endif
}

static inline float bf16_to_f32_scalar(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

void fp8_block128_gemv_rows_scalar(
    const float* x,
    const uint8_t* w_fp8,
    const float* scales,
    const float* bias,
    float* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t n_begin,
    int32_t n_end
) {
    const float* lut = ayaka_cpu::fp8_e4m3_lut();
    const int32_t k_blocks = (K + 127) / 128;
    for (int32_t n = n_begin; n < n_end; ++n) {
        const uint8_t* w_row = w_fp8 + static_cast<int64_t>(n) * K;
        const float* sc_row = scales + static_cast<int64_t>(n / 128) * k_blocks;
        const float b = bias ? bias[n] : 0.0f;
        for (int32_t m = 0; m < M; ++m) {
            const float* xm = x + static_cast<int64_t>(m) * K;
            float total = b;
            for (int32_t kb = 0; kb < k_blocks; ++kb) {
                const int32_t k_start = kb * 128;
                const int32_t k_end = std::min(K, k_start + 128);
                float grp = 0.0f;
                for (int32_t k = k_start; k < k_end; ++k) {
                    grp += xm[k] * lut[w_row[k]];
                }
                total += grp * sc_row[kb];
            }
            out[static_cast<int64_t>(m) * N + n] = total;
        }
    }
}

void bf16_gemv_rows_scalar(
    const float* x,
    const uint16_t* w_bf16,
    const float* bias,
    float* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t n_begin,
    int32_t n_end
) {
    for (int32_t n = n_begin; n < n_end; ++n) {
        const uint16_t* w_row = w_bf16 + static_cast<int64_t>(n) * K;
        const float b = bias ? bias[n] : 0.0f;
        for (int32_t m = 0; m < M; ++m) {
            const float* xm = x + static_cast<int64_t>(m) * K;
            float acc = b;
            for (int32_t k = 0; k < K; ++k) {
                acc += xm[k] * bf16_to_f32_scalar(w_row[k]);
            }
            out[static_cast<int64_t>(m) * N + n] = acc;
        }
    }
}

void lut3_linear_rows_scalar(
    const float* x,
    const uint32_t* qweight,
    const float* scales,
    const float* lut,
    const float* bias,
    float* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size,
    int32_t n_begin,
    int32_t n_end
) {
    const int32_t num_packs = K / 32;
    const int32_t num_groups = K / group_size;
    const int32_t packs_per_group = group_size / 32;

    for (int32_t n = n_begin; n < n_end; ++n) {
        const uint32_t* qw_row = qweight + static_cast<int64_t>(n) * num_packs * 3;
        const float* sc_row = scales + static_cast<int64_t>(n) * num_groups;
        const float b = bias ? bias[n] : 0.0f;
        for (int32_t m = 0; m < M; ++m) {
            const float* xm = x + static_cast<int64_t>(m) * K;
            float total = b;
            for (int32_t g = 0; g < num_groups; ++g) {
                float grp = 0.0f;
                const int32_t p_start = g * packs_per_group;
                const int32_t p_end = p_start + packs_per_group;
                for (int32_t p = p_start; p < p_end; ++p) {
                    const uint32_t w0 = qw_row[p * 3 + 0];
                    const uint32_t w1 = qw_row[p * 3 + 1];
                    const uint32_t w2 = qw_row[p * 3 + 2];
                    const int32_t k0 = p * 32;
                    for (int32_t i = 0; i < 32; ++i) {
                        const int32_t bit = 3 * i;
                        uint32_t q = 0;
                        if (bit < 30) {
                            q = (w0 >> bit) & 7u;
                        } else if (bit == 30) {
                            q = ((w0 >> 30) | (w1 << 2)) & 7u;
                        } else if (bit < 63) {
                            q = (w1 >> (bit - 32)) & 7u;
                        } else if (bit == 63) {
                            q = ((w1 >> 31) | (w2 << 1)) & 7u;
                        } else {
                            q = (w2 >> (bit - 64)) & 7u;
                        }
                        grp += xm[k0 + i] * lut[q];
                    }
                }
                total += grp * sc_row[g];
            }
            out[static_cast<int64_t>(m) * N + n] = total;
        }
    }
}

// Persistent low-latency worker pool (eliminates per-layer std::thread spawn overhead).
class PersistentCpuPool {
public:
    PersistentCpuPool() {
        int32_t phys = ayaka_numa_physical_cores();
        if (phys < 1) phys = 1;
        if (phys > 32) phys = 32;
        max_threads_ = phys;
        // Spawn max_threads_ - 1 background workers (caller participates as worker 0).
        workers_.reserve(static_cast<size_t>(max_threads_ - 1));
        for (int32_t tid = 1; tid < max_threads_; ++tid) {
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    ~PersistentCpuPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_start_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    int32_t max_threads() const { return max_threads_; }

    void run(int32_t requested_threads, int32_t total_rows, const std::function<void(int32_t, int32_t)>& fn) {
        int32_t nthreads = (requested_threads <= 0) ? max_threads_ : std::min(requested_threads, max_threads_);
        nthreads = std::min(nthreads, std::max(1, total_rows / 16));
        if (nthreads <= 1) {
            fn(0, total_rows);
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn;
            total_rows_ = total_rows;
            active_threads_ = nthreads;
            remaining_.store(nthreads - 1, std::memory_order_release);
            ++epoch_;
        }
        cv_start_.notify_all();

        // Caller executes slice 0 immediately.
        const int32_t r0 = 0;
        const int32_t r1 = total_rows / nthreads;
        fn(r0, r1);

        // Wait for helper workers (brief spin then cv wait).
        int spin = 0;
        while (remaining_.load(std::memory_order_acquire) > 0) {
            if (++spin < 2000) {
                std::this_thread::yield();
            } else {
                std::unique_lock<std::mutex> lk(done_mu_);
                cv_done_.wait(lk, [this]() { return remaining_.load(std::memory_order_acquire) == 0; });
            }
        }
    }

private:
    void worker_loop(int32_t tid) {
        uint64_t seen_epoch = 0;
        for (;;) {
            const std::function<void(int32_t, int32_t)>* fn = nullptr;
            int32_t total = 0;
            int32_t active = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [this, seen_epoch]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) return;
                seen_epoch = epoch_;
                fn = fn_;
                total = total_rows_;
                active = active_threads_;
            }
            if (tid < active && fn != nullptr) {
                const int32_t begin = (total * tid) / active;
                const int32_t end = (total * (tid + 1)) / active;
                if (begin < end) {
                    (*fn)(begin, end);
                }
                if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(done_mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    int32_t max_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex call_mu_;
    std::mutex mu_;
    std::mutex done_mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t epoch_ = 0;
    bool stop_ = false;
    const std::function<void(int32_t, int32_t)>* fn_ = nullptr;
    int32_t total_rows_ = 0;
    int32_t active_threads_ = 1;
    std::atomic<int32_t> remaining_{0};
};

PersistentCpuPool& get_pool() {
    static PersistentCpuPool pool;
    return pool;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_cpu_simd_level(void) {
    static const int32_t level = detect_simd_level();
    return level;
}

AYAKA_API int32_t ayaka_cpu_bf16_gemv(
    const float* x,
    const uint16_t* w_bf16,
    const float* bias,
    float* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t num_threads
) {
    if (!x || !w_bf16 || !out || M <= 0 || N <= 0 || K <= 0) {
        return -1;
    }
    const int32_t level = ayaka_cpu_simd_level();
    auto work = [=](int32_t n_begin, int32_t n_end) {
#if defined(__x86_64__) || defined(_M_X64)
        if (level >= 2) {
            ayaka_cpu::bf16_gemv_rows_avx512(x, w_bf16, bias, out, M, N, K, n_begin, n_end);
            return;
        }
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if (level >= 1) {
            ayaka_cpu::bf16_gemv_rows_avx2(x, w_bf16, bias, out, M, N, K, n_begin, n_end);
            return;
        }
#endif
        bf16_gemv_rows_scalar(x, w_bf16, bias, out, M, N, K, n_begin, n_end);
    };
    get_pool().run(num_threads, N, work);
    return 0;
}

AYAKA_API int32_t ayaka_cpu_lut3_linear(
    const float* x,
    const int32_t* qweight,
    const float* scales,
    const float* lut,
    const float* bias,
    float* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size,
    int32_t num_threads
) {
    if (!x || !qweight || !scales || !lut || !out ||
        M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0 ||
        group_size <= 0 || (group_size % 32) != 0 || (K % group_size) != 0) {
        return -1;
    }
    const uint32_t* qw = reinterpret_cast<const uint32_t*>(qweight);
    const int32_t level = ayaka_cpu_simd_level();
    auto work = [=](int32_t n_begin, int32_t n_end) {
#if defined(__x86_64__) || defined(_M_X64)
        if (level >= 2) {
            ayaka_cpu::lut3_linear_rows_avx512(
                x, qw, scales, lut, bias, out, M, N, K, group_size, n_begin, n_end);
            return;
        }
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if (level >= 1) {
            ayaka_cpu::lut3_linear_rows_avx2(
                x, qw, scales, lut, bias, out, M, N, K, group_size, n_begin, n_end);
            return;
        }
#endif
        lut3_linear_rows_scalar(
            x, qw, scales, lut, bias, out, M, N, K, group_size, n_begin, n_end);
    };
    get_pool().run(num_threads, N, work);
    return 0;
}

AYAKA_API int32_t ayaka_cpu_fp8_block128_gemv(
    const float* x,
    const uint8_t* w_fp8,
    const float* scales,
    const float* bias,
    float* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t num_threads
) {
    if (!x || !w_fp8 || !scales || !out || M <= 0 || N <= 0 || K <= 0) {
        return -1;
    }
    const int32_t level = ayaka_cpu_simd_level();
    auto work = [=](int32_t n_begin, int32_t n_end) {
#if defined(__x86_64__) || defined(_M_X64)
        if (level >= 2) {
            ayaka_cpu::fp8_block128_gemv_rows_avx512(
                x, w_fp8, scales, bias, out, M, N, K, n_begin, n_end);
            return;
        }
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if (level >= 1) {
            ayaka_cpu::fp8_block128_gemv_rows_avx2(
                x, w_fp8, scales, bias, out, M, N, K, n_begin, n_end);
            return;
        }
#endif
        fp8_block128_gemv_rows_scalar(x, w_fp8, scales, bias, out, M, N, K, n_begin, n_end);
    };
    get_pool().run(num_threads, N, work);
    return 0;
}

}  // extern "C"

namespace ayaka_cpu {

const float* fp8_e4m3_lut() {
    static const struct InitLut {
        float table[256];
        InitLut() {
            for (int i = 0; i < 256; ++i) {
                const int sign = (i >> 7) & 1;
                const int exp = (i >> 3) & 0xF;
                const int mant = i & 0x7;
                float val = 0.0f;
                if (exp == 15 && mant == 7) {
                    val = std::numeric_limits<float>::quiet_NaN();
                } else if (exp == 0) {
                    val = std::ldexp(static_cast<float>(mant), -9);
                } else {
                    val = std::ldexp(static_cast<float>(8 + mant), exp - 10);
                }
                table[i] = sign ? -val : val;
            }
        }
    } kLut;
    return kLut.table;
}

}  // namespace ayaka_cpu
