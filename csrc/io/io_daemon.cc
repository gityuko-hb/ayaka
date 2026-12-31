/*
 * Ayaka FlashCore v2 — Pure C++ NativeIoDaemon (0 Python, 0 GIL, 0 malloc on decode hot path).
 *
 * Polls per-layer UVA mapped AyakaLayerDoorbell[L].req_flag written directly by GPU kernels
 * inside CUDA Graphs, sorts & coalesces contiguous SuperPageV2 reads up to 64 KiB on stack,
 * dispatches 1 batch READ_FIXED directly into ZeroBouncePinnedRing via IoBackendOps
 * (Win11 IoRing v3 / Linux io_uring FIXED_FILE+READ_FIXED / future Tier A SPDK), and sets
 * done_flag = 1 with release semantics.
 *
 * Adaptive 3-tier idle policy:
 *   1. Active (< 50 us):   tight _mm_pause() / yield -> < 100 ns wakeup
 *   2. Warm (50 us..2 ms): std::this_thread::yield() + WRR 4:1 LOW-prio bg Seal-Once writes
 *   3. Idle (> 2 ms):      WaitOnAddress (Win32) / futex (Linux) -> 0% CPU until wake()
 */

#include "ayaka_io_daemon.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <new>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>
#pragma comment(lib, "Synchronization.lib")
#else
#include <errno.h>
#include <linux/futex.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#include <cpuid.h>
#endif
#endif

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t kCoalesceMaxBytes = 65536u;
constexpr int64_t kSpinWindowNs = 50'000LL;        // 50 us tight spin
constexpr int64_t kYieldWindowNs = 2'000'000LL;    // 2 ms warm yield before futex/WaitOnAddress
constexpr uint32_t kBgMaxBurst = 2u;               // WRR 4:1: bound LOW write burst

inline void cpu_relax() {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

inline uint32_t atomic_load_u32_acq(volatile uint32_t* p) {
#if defined(_MSC_VER)
    uint32_t v = *p;
    _ReadWriteBarrier();
    return v;
#else
    return __atomic_load_n(const_cast<const uint32_t*>(reinterpret_cast<volatile uint32_t*>(p)), __ATOMIC_ACQUIRE);
#endif
}

inline void atomic_store_u32_rel(volatile uint32_t* p, uint32_t v) {
#if defined(_MSC_VER)
    _ReadWriteBarrier();
    *p = v;
#else
    __atomic_store_n(const_cast<uint32_t*>(reinterpret_cast<volatile uint32_t*>(p)), v, __ATOMIC_RELEASE);
#endif
}

inline void atomic_store_u32_rlx(volatile uint32_t* p, uint32_t v) {
#if defined(_MSC_VER)
    *p = v;
#else
    __atomic_store_n(const_cast<uint32_t*>(reinterpret_cast<volatile uint32_t*>(p)), v, __ATOMIC_RELAXED);
#endif
}

// Pluggable Tier B / Tier A I/O backend vtable (allows SPDK / GPUDirect drop-in later).
struct IoBackendOps {
    int32_t (*open)(const char* path, uint64_t total_bytes, uint32_t queue_depth, void** out);
    int32_t (*register_slab)(void* handle, void* slab_ptr, uint64_t slab_bytes);
    int32_t (*submit_batch)(void* handle, const AyakaIoBatchDesc* descs, uint32_t count);
    int32_t (*close)(void* handle);
    const char* (*backend_name)(void);
};

static const IoBackendOps kTierBArenaOps = {
    ayaka_arena_open,
    ayaka_arena_register_buffer,
    ayaka_arena_submit_batch,
    ayaka_arena_close,
    ayaka_arena_io_backend_name,
};

// -----------------------------------------------------------------------------
// Hardware-accelerated Castagnoli CRC32C (x86_64 SSE4.2 / ARM64 / SW fallback)
// -----------------------------------------------------------------------------
constexpr uint32_t kCrc32cPoly = 0x82F63B78u;

static const uint32_t* get_crc32c_table() {
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (kCrc32cPoly ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
        init = true;
    }
    return table;
}

static uint32_t crc32c_sw(uint32_t crc, const uint8_t* p, uint64_t len) {
    const uint32_t* tbl = get_crc32c_table();
    crc = ~crc;
    for (uint64_t i = 0; i < len; ++i) {
        crc = tbl[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

static uint32_t crc32c_shift_zeros_slow(uint32_t crc, uint64_t nbytes) {
    const uint32_t* tbl = get_crc32c_table();
    for (uint64_t i = 0; i < nbytes; ++i) {
        crc = tbl[crc & 0xFFu] ^ (crc >> 8);
    }
    return crc;
}

struct Crc32cShiftLuts {
    uint32_t s256[4][256];
    uint32_t s512[4][256];
};

static const Crc32cShiftLuts& get_crc32c_shift_luts() {
    static Crc32cShiftLuts luts;
    static std::atomic<bool> ready{false};
    if (!ready.load(std::memory_order_acquire)) {
        for (int b = 0; b < 4; ++b) {
            for (uint32_t v = 0; v < 256u; ++v) {
                uint32_t x = v << (b * 8);
                luts.s256[b][v] = crc32c_shift_zeros_slow(x, 256u);
                luts.s512[b][v] = crc32c_shift_zeros_slow(x, 512u);
            }
        }
        ready.store(true, std::memory_order_release);
    }
    return luts;
}

static inline uint32_t apply_shift_lut(const uint32_t lut[4][256], uint32_t x) {
    return lut[0][x & 0xFFu] ^ lut[1][(x >> 8) & 0xFFu] ^
           lut[2][(x >> 16) & 0xFFu] ^ lut[3][(x >> 24) & 0xFFu];
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("sse4.2")))
static uint32_t crc32c_sse42(uint32_t crc, const uint8_t* p, uint64_t len) {
    uint64_t c = static_cast<uint64_t>(~crc);
    if (len >= 768u) {
        const Crc32cShiftLuts& luts = get_crc32c_shift_luts();
        while (len >= 768u) {
            uint64_t c0 = c;
            uint64_t c1 = 0ULL;
            uint64_t c2 = 0ULL;
            const uint8_t* p0 = p;
            const uint8_t* p1 = p + 256u;
            const uint8_t* p2 = p + 512u;
            for (uint32_t i = 0; i < 32u; ++i) {
                uint64_t v0, v1, v2;
                memcpy(&v0, p0 + i * 8u, 8u);
                memcpy(&v1, p1 + i * 8u, 8u);
                memcpy(&v2, p2 + i * 8u, 8u);
                c0 = _mm_crc32_u64(c0, v0);
                c1 = _mm_crc32_u64(c1, v1);
                c2 = _mm_crc32_u64(c2, v2);
            }
            c = static_cast<uint64_t>(
                apply_shift_lut(luts.s512, static_cast<uint32_t>(c0)) ^
                apply_shift_lut(luts.s256, static_cast<uint32_t>(c1)) ^
                static_cast<uint32_t>(c2)
            );
            p += 768u;
            len -= 768u;
        }
    }
    while (len >= 8u) {
        uint64_t v = 0;
        memcpy(&v, p, 8u);
        c = _mm_crc32_u64(c, v);
        p += 8u;
        len -= 8u;
    }
    uint32_t c32 = static_cast<uint32_t>(c);
    while (len > 0u) {
        c32 = _mm_crc32_u8(c32, *p++);
        --len;
    }
    return ~c32;
}

static bool cpu_has_sse42() {
    static int cached = -1;
    if (cached < 0) {
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
            cached = ((ecx & (1u << 20)) != 0u) ? 1 : 0;
        } else {
            cached = 0;
        }
    }
    return cached == 1;
}
#elif defined(_MSC_VER) && defined(_M_X64)
static bool cpu_has_sse42() {
    static int cached = -1;
    if (cached < 0) {
        int info[4]{};
        __cpuid(info, 1);
        cached = ((info[2] & (1 << 20)) != 0) ? 1 : 0;
    }
    return cached == 1;
}

static uint32_t crc32c_sse42(uint32_t crc, const uint8_t* p, uint64_t len) {
    uint64_t c = static_cast<uint64_t>(~crc);
    if (len >= 768u) {
        const Crc32cShiftLuts& luts = get_crc32c_shift_luts();
        while (len >= 768u) {
            uint64_t c0 = c;
            uint64_t c1 = 0ULL;
            uint64_t c2 = 0ULL;
            const uint8_t* p0 = p;
            const uint8_t* p1 = p + 256u;
            const uint8_t* p2 = p + 512u;
            for (uint32_t i = 0; i < 32u; ++i) {
                uint64_t v0, v1, v2;
                memcpy(&v0, p0 + i * 8u, 8u);
                memcpy(&v1, p1 + i * 8u, 8u);
                memcpy(&v2, p2 + i * 8u, 8u);
                c0 = _mm_crc32_u64(c0, v0);
                c1 = _mm_crc32_u64(c1, v1);
                c2 = _mm_crc32_u64(c2, v2);
            }
            c = static_cast<uint64_t>(
                apply_shift_lut(luts.s512, static_cast<uint32_t>(c0)) ^
                apply_shift_lut(luts.s256, static_cast<uint32_t>(c1)) ^
                static_cast<uint32_t>(c2)
            );
            p += 768u;
            len -= 768u;
        }
    }
    while (len >= 8u) {
        uint64_t v = 0;
        memcpy(&v, p, 8u);
        c = _mm_crc32_u64(c, v);
        p += 8u;
        len -= 8u;
    }
    uint32_t c32 = static_cast<uint32_t>(c);
    while (len > 0u) {
        c32 = _mm_crc32_u8(c32, *p++);
        --len;
    }
    return ~c32;
}
#endif

struct PendingPair {
    uint64_t arena_offset;
    uint64_t host_addr;
    uint32_t nbytes;
};

struct NativeIoDaemonState {
    const IoBackendOps* ops = &kTierBArenaOps;
    void* arena_handle = nullptr;
    uint64_t arena_bytes = 0;
    int32_t num_layers = 0;
    int32_t pin_core = -1;

    uint8_t* ring_host = nullptr;
    uint64_t ring_bytes = 0;
    uint32_t ring_slot_bytes = 4096u;

    AyakaLayerDoorbell* doorbells_host = nullptr;
    uint64_t doorbells_dev = 0;
    bool db_cuda_mapped = false;
    AyakaLayerReadCmd* cmds_host = nullptr;
    uint64_t cmds_dev = 0;
    bool cmd_cuda_mapped = false;

    // Lock-free SPSC ring for LOW-priority background Seal-Once writes
    AyakaBgWriteCmd bg_ring[AYAKA_IO_BG_RING_CAP]{};
    alignas(64) std::atomic<uint32_t> bg_head{0u};
    alignas(64) std::atomic<uint32_t> bg_tail{0u};

    // Wake / shutdown control
    alignas(64) std::atomic<uint32_t> wake_word{0u};
    alignas(64) std::atomic<bool> stop_flag{false};
    alignas(64) std::atomic<bool> verify_crc{false};

    // Telemetry
    std::atomic<uint64_t> stat_requests{0ULL};
    std::atomic<uint64_t> stat_zero_miss{0ULL};
    std::atomic<uint64_t> stat_pages_read{0ULL};
    std::atomic<uint64_t> stat_sqes_issued{0ULL};
    std::atomic<uint64_t> stat_bg_writes{0ULL};
    std::atomic<uint64_t> stat_errors{0ULL};

    std::thread worker;
};

static void wake_futex(NativeIoDaemonState* st) {
    st->wake_word.fetch_add(1u, std::memory_order_release);
#ifdef _WIN32
    uint32_t* addr = reinterpret_cast<uint32_t*>(&st->wake_word);
    WakeByAddressSingle(addr);
#else
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(&st->wake_word), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
#endif
}

static void sleep_futex(NativeIoDaemonState* st, uint32_t expected) {
#ifdef _WIN32
    uint32_t* addr = reinterpret_cast<uint32_t*>(&st->wake_word);
    WaitOnAddress(addr, &expected, sizeof(uint32_t), 5u);
#else
    struct timespec ts{};
    ts.tv_sec = 0;
    ts.tv_nsec = 5'000'000L;  // 5 ms safety cap
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(&st->wake_word), FUTEX_WAIT_PRIVATE, expected, &ts, nullptr, 0);
#endif
}

static bool alloc_mapped_host(size_t nbytes, void** host_out, uint64_t* dev_out, bool* mapped_out) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
        void* hptr = nullptr;
        if (cudaHostAlloc(&hptr, nbytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess && hptr) {
            void* dptr = nullptr;
            if (cudaHostGetDevicePointer(&dptr, hptr, 0u) == cudaSuccess && dptr) {
                memset(hptr, 0, nbytes);
                *host_out = hptr;
                *dev_out = reinterpret_cast<uint64_t>(dptr);
                *mapped_out = true;
                return true;
            }
            cudaFreeHost(hptr);
        }
        cudaGetLastError();
    }
    // CPU-only fallback: 64-byte aligned host memory
    void* hptr = nullptr;
#ifdef _WIN32
    hptr = _aligned_malloc(nbytes, 64u);
#else
    if (posix_memalign(&hptr, 64u, nbytes) != 0) {
        hptr = nullptr;
    }
#endif
    if (!hptr) {
        return false;
    }
    memset(hptr, 0, nbytes);
    *host_out = hptr;
    *dev_out = 0ULL;
    *mapped_out = false;
    return true;
}

static void free_mapped_host(void* ptr, bool cuda_mapped) {
    if (!ptr) return;
    if (cuda_mapped) {
        cudaFreeHost(ptr);
    } else {
#ifdef _WIN32
        _aligned_free(ptr);
#else
        free(ptr);
#endif
    }
}

static constexpr uint32_t kSuperPageMagic = 0x50535941u;  // "AYSP"
static constexpr uint32_t kSuperPageFooterBytes = 32u;
static constexpr int32_t kErrBadCrc = -74;  // -EBADMSG

static bool verify_superpage_in_place(const uint8_t* page, uint32_t sp_bytes) {
    if (!page || sp_bytes < kSuperPageFooterBytes) {
        return false;
    }
    const uint8_t* footer = page + (sp_bytes - kSuperPageFooterBytes);
    uint32_t magic = 0u;
    uint32_t payload_len = 0u;
    uint32_t stored_crc = 0u;
    memcpy(&magic, footer + 0u, sizeof(uint32_t));
    memcpy(&payload_len, footer + 24u, sizeof(uint32_t));
    memcpy(&stored_crc, footer + 28u, sizeof(uint32_t));
    if (magic != kSuperPageMagic || payload_len > sp_bytes - kSuperPageFooterBytes) {
        return false;
    }
    return ayaka_crc32c(0u, page, static_cast<uint64_t>(sp_bytes - 4u)) == stored_crc;
}

// Service one layer doorbell read request on stack (0 heap allocations, 0 Python, 0 GIL).
static void service_layer_read(NativeIoDaemonState* st, int32_t layer_id) {
    AyakaLayerDoorbell* db = &st->doorbells_host[layer_id];
    const AyakaLayerReadCmd* cmd = &st->cmds_host[layer_id];

    // Clear req_flag first (GPU won't touch cmd[L] again until after done_flag == 1).
    // Acquire barrier already happened on req_flag load; clear relaxed.
    atomic_store_u32_rlx(&db->req_flag, 0u);

    st->stat_requests.fetch_add(1ULL, std::memory_order_relaxed);
    uint32_t miss_count = cmd->miss_count;
    if (miss_count == 0u) {
        db->error_code = 0u;
        db->actual_reads = 0u;
        st->stat_zero_miss.fetch_add(1ULL, std::memory_order_relaxed);
        atomic_store_u32_rel(&db->done_flag, 1u);
        return;
    }

    uint32_t invalid_count = 0u;
    if (miss_count > AYAKA_IO_MAX_MISSES_PER_CMD) {
        invalid_count += (miss_count - AYAKA_IO_MAX_MISSES_PER_CMD);
        miss_count = AYAKA_IO_MAX_MISSES_PER_CMD;
    }
    const uint32_t sp_bytes = cmd->superpage_bytes;
    if (sp_bytes == 0u || (sp_bytes & 4095u) != 0u || !st->ring_host) {
        db->error_code = static_cast<uint32_t>(-1);
        db->actual_reads = 0u;
        st->stat_errors.fetch_add(1ULL, std::memory_order_relaxed);
        atomic_store_u32_rel(&db->done_flag, 1u);
        return;
    }

    // Build stack array of (arena_offset, host_addr, nbytes) and sort for coalescing <= 64 KiB.
    PendingPair pairs[AYAKA_IO_MAX_MISSES_PER_CMD];
    uint32_t valid_n = 0u;
    const uintptr_t ring_base = reinterpret_cast<uintptr_t>(st->ring_host);
    for (uint32_t i = 0; i < miss_count; ++i) {
        uint64_t off = cmd->arena_offsets[i];
        uint32_t slot = cmd->ring_slot_ids[i];
        uint64_t ring_off = static_cast<uint64_t>(slot) * st->ring_slot_bytes;
        if (off <= st->arena_bytes && sp_bytes <= st->arena_bytes - off &&
            ring_off <= st->ring_bytes && sp_bytes <= st->ring_bytes - ring_off) {
            pairs[valid_n].arena_offset = off;
            pairs[valid_n].host_addr = static_cast<uint64_t>(ring_base + ring_off);
            pairs[valid_n].nbytes = sp_bytes;
            ++valid_n;
        } else {
            ++invalid_count;
        }
    }

    if (valid_n == 0u) {
        // Every requested descriptor was invalid / out-of-range: never report silent success.
        db->error_code = static_cast<uint32_t>(-5);
        db->actual_reads = 0u;
        st->stat_errors.fetch_add(1ULL, std::memory_order_relaxed);
        atomic_store_u32_rel(&db->done_flag, 1u);
        return;
    }

    if (valid_n > 1u) {
        std::sort(pairs, pairs + valid_n, [](const PendingPair& a, const PendingPair& b) {
            return a.arena_offset < b.arena_offset;
        });
    }

    AyakaIoBatchDesc descs[AYAKA_IO_MAX_MISSES_PER_CMD];
    uint32_t sqe_count = 0u;
    AyakaIoBatchDesc cur{};
    cur.arena_offset = pairs[0].arena_offset;
    cur.host_buf = reinterpret_cast<void*>(static_cast<uintptr_t>(pairs[0].host_addr));
    cur.nbytes = pairs[0].nbytes;
    cur.op = 0u;   // READ
    cur.prio = 1u; // HIGH
    cur.flags = 0u;

    for (uint32_t i = 1u; i < valid_n; ++i) {
        uint64_t cur_host = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cur.host_buf));
        if (pairs[i].arena_offset == cur.arena_offset + cur.nbytes &&
            pairs[i].host_addr == cur_host + cur.nbytes &&
            cur.nbytes + pairs[i].nbytes <= kCoalesceMaxBytes) {
            cur.nbytes += pairs[i].nbytes;
        } else {
            descs[sqe_count++] = cur;
            cur.arena_offset = pairs[i].arena_offset;
            cur.host_buf = reinterpret_cast<void*>(static_cast<uintptr_t>(pairs[i].host_addr));
            cur.nbytes = pairs[i].nbytes;
        }
    }
    descs[sqe_count++] = cur;

    int32_t rc = st->ops->submit_batch(st->arena_handle, descs, sqe_count);
    uint32_t crc_failures = 0u;
    if (rc == 0 && st->verify_crc.load(std::memory_order_acquire)) {
        for (uint32_t i = 0u; i < valid_n; ++i) {
            const uint8_t* page = reinterpret_cast<const uint8_t*>(
                static_cast<uintptr_t>(pairs[i].host_addr)
            );
            if (!verify_superpage_in_place(page, pairs[i].nbytes)) {
                ++crc_failures;
            }
        }
    }
    if (rc != 0) {
        db->error_code = static_cast<uint32_t>(rc);
        st->stat_errors.fetch_add(1ULL, std::memory_order_relaxed);
    } else if (invalid_count > 0u) {
        db->error_code = static_cast<uint32_t>(-5);
        st->stat_errors.fetch_add(1ULL + static_cast<uint64_t>(crc_failures), std::memory_order_relaxed);
    } else if (crc_failures > 0u) {
        db->error_code = static_cast<uint32_t>(kErrBadCrc);
        st->stat_errors.fetch_add(static_cast<uint64_t>(crc_failures), std::memory_order_relaxed);
    } else {
        db->error_code = 0u;
    }
    db->actual_reads = sqe_count;
    st->stat_pages_read.fetch_add(valid_n, std::memory_order_relaxed);
    st->stat_sqes_issued.fetch_add(sqe_count, std::memory_order_relaxed);
    atomic_store_u32_rel(&db->done_flag, 1u);
}

static bool drain_bg_writes_burst(NativeIoDaemonState* st, uint32_t max_items) {
    uint32_t head = st->bg_head.load(std::memory_order_relaxed);
    uint32_t tail = st->bg_tail.load(std::memory_order_acquire);
    if (head == tail) {
        return false;
    }
    AyakaIoBatchDesc descs[16];
    uint32_t n = 0u;
    const uint32_t lim = std::min(max_items, 16u);
    while (head != tail && n < lim) {
        const AyakaBgWriteCmd& c = st->bg_ring[head & (AYAKA_IO_BG_RING_CAP - 1u)];
        if (c.arena_offset + c.nbytes <= st->arena_bytes &&
            c.ring_byte_offset + c.nbytes <= st->ring_bytes &&
            st->ring_host != nullptr) {
            descs[n].arena_offset = c.arena_offset;
            descs[n].host_buf = st->ring_host + c.ring_byte_offset;
            descs[n].nbytes = c.nbytes;
            descs[n].op = 1u;   // WRITE
            descs[n].prio = 0u; // LOW
            descs[n].flags = 0u;
            ++n;
        }
        ++head;
    }
    if (n > 0u) {
        int32_t rc = st->ops->submit_batch(st->arena_handle, descs, n);
        if (rc != 0) {
            st->stat_errors.fetch_add(1ULL, std::memory_order_relaxed);
        } else {
            st->stat_bg_writes.fetch_add(n, std::memory_order_relaxed);
        }
    }
    st->bg_head.store(head, std::memory_order_release);
    return true;
}

static void daemon_thread_main(NativeIoDaemonState* st) {
    if (st->pin_core >= 0) {
        ayaka_pin_current_thread(st->pin_core);
    } else {
        int32_t cores = ayaka_numa_physical_cores();
        if (cores > 1) {
            ayaka_pin_current_thread(cores - 1);
        }
    }

    auto last_work = Clock::now();
    uint32_t high_streak = 0u;
    uint32_t spin_polls = 0u;

    while (!st->stop_flag.load(std::memory_order_acquire)) {
        bool did_work = false;

        // 1. Scan all layer doorbells for HIGH-priority GPU read requests
        for (int32_t L = 0; L < st->num_layers; ++L) {
            if (atomic_load_u32_acq(&st->doorbells_host[L].req_flag) == 1u) {
                service_layer_read(st, L);
                did_work = true;
                ++high_streak;
                if (high_streak >= 4u) {
                    // WRR 4:1 fairness: allow 1 small LOW-prio bg write burst
                    drain_bg_writes_burst(st, 1u);
                    high_streak = 0u;
                }
            }
        }

        if (did_work) {
            spin_polls = 0u;
            last_work = Clock::now();
            continue;
        }

        // 2. Service LOW-priority background writes when no HIGH read is pending
        if (drain_bg_writes_burst(st, kBgMaxBurst)) {
            high_streak = 0u;
            spin_polls = 0u;
            last_work = Clock::now();
            continue;
        }

        // 3. Adaptive 3-tier idle backoff: tight spin (throttle Clock::now()) -> yield -> futex
        if (spin_polls < 64u) {
            ++spin_polls;
            cpu_relax();
            continue;
        }
        int64_t idle_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now() - last_work
        ).count();
        if (idle_ns < kSpinWindowNs) {
            spin_polls = 0u;
            cpu_relax();
        } else if (idle_ns < kYieldWindowNs) {
            std::this_thread::yield();
        } else {
            uint32_t cur_wake = st->wake_word.load(std::memory_order_acquire);
            // Re-check doorbells & stop_flag before sleeping so we never miss a wakeup
            bool pending = st->stop_flag.load(std::memory_order_acquire) ||
                           (st->bg_head.load(std::memory_order_relaxed) !=
                            st->bg_tail.load(std::memory_order_acquire));
            if (!pending) {
                for (int32_t L = 0; L < st->num_layers; ++L) {
                    if (atomic_load_u32_acq(&st->doorbells_host[L].req_flag) == 1u) {
                        pending = true;
                        break;
                    }
                }
            }
            if (!pending) {
                sleep_futex(st, cur_wake);
            }
            spin_polls = 0u;
            last_work = Clock::now();
        }
    }
}

}  // namespace

extern "C" {

AYAKA_API uint32_t ayaka_crc32c(uint32_t init_crc, const void* data, uint64_t nbytes) {
    if (!data || nbytes == 0u) {
        return init_crc;
    }
    const uint8_t* p = static_cast<const uint8_t*>(data);
#if (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))) || (defined(_MSC_VER) && defined(_M_X64))
    if (cpu_has_sse42()) {
        return crc32c_sse42(init_crc, p, nbytes);
    }
#elif defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    uint32_t c = ~init_crc;
    while (nbytes >= 8u) {
        uint64_t v = 0;
        memcpy(&v, p, 8u);
        c = __builtin_arm_crc32cd(c, v);
        p += 8u;
        nbytes -= 8u;
    }
    while (nbytes > 0u) {
        c = __builtin_arm_crc32cb(c, *p++);
        --nbytes;
    }
    return ~c;
#endif
    return crc32c_sw(init_crc, p, nbytes);
}

AYAKA_API int32_t ayaka_io_daemon_create(
    const char* arena_path,
    uint64_t arena_bytes,
    uint32_t queue_depth,
    int32_t num_layers,
    void* ring_host_ptr,
    uint64_t ring_bytes,
    uint32_t ring_slot_bytes,
    int32_t pin_core,
    void** handle_out
) {
    if (!arena_path || !handle_out || num_layers <= 0 || num_layers > 256 ||
        arena_bytes == 0u || (ring_slot_bytes & 4095u) != 0u || ring_slot_bytes == 0u) {
        return -1;
    }
    NativeIoDaemonState* st = new (std::nothrow) NativeIoDaemonState{};
    if (!st) {
        return -2;
    }
    st->ops = &kTierBArenaOps;
    st->arena_bytes = arena_bytes;
    st->num_layers = num_layers;
    st->pin_core = pin_core;
    st->ring_host = static_cast<uint8_t*>(ring_host_ptr);
    st->ring_bytes = ring_bytes;
    st->ring_slot_bytes = ring_slot_bytes;

    int32_t rc = st->ops->open(arena_path, arena_bytes, queue_depth, &st->arena_handle);
    if (rc != 0 || !st->arena_handle) {
        delete st;
        return -3;
    }
    if (ring_host_ptr && ring_bytes > 0u) {
        st->ops->register_slab(st->arena_handle, ring_host_ptr, ring_bytes);
    }

    void* db_host = nullptr;
    uint64_t db_dev = 0ULL;
    bool db_mapped = false;
    void* cmd_host = nullptr;
    uint64_t cmd_dev = 0ULL;
    bool cmd_mapped = false;
    if (!alloc_mapped_host(sizeof(AyakaLayerDoorbell) * num_layers, &db_host, &db_dev, &db_mapped) ||
        !alloc_mapped_host(sizeof(AyakaLayerReadCmd) * num_layers, &cmd_host, &cmd_dev, &cmd_mapped)) {
        free_mapped_host(db_host, db_mapped);
        free_mapped_host(cmd_host, cmd_mapped);
        st->ops->close(st->arena_handle);
        delete st;
        return -4;
    }
    st->doorbells_host = reinterpret_cast<AyakaLayerDoorbell*>(db_host);
    st->doorbells_dev = db_dev;
    st->db_cuda_mapped = db_mapped;
    st->cmds_host = reinterpret_cast<AyakaLayerReadCmd*>(cmd_host);
    st->cmds_dev = cmd_dev;
    st->cmd_cuda_mapped = cmd_mapped;

    st->worker = std::thread(daemon_thread_main, st);
    *handle_out = st;
    return 0;
}

AYAKA_API int32_t ayaka_io_daemon_destroy(void* handle) {
    if (!handle) {
        return 0;
    }
    NativeIoDaemonState* st = reinterpret_cast<NativeIoDaemonState*>(handle);
    st->stop_flag.store(true, std::memory_order_release);
    wake_futex(st);
    if (st->worker.joinable()) {
        st->worker.join();
    }
    free_mapped_host(st->doorbells_host, st->db_cuda_mapped);
    free_mapped_host(st->cmds_host, st->cmd_cuda_mapped);
    if (st->arena_handle) {
        st->ops->close(st->arena_handle);
        st->arena_handle = nullptr;
    }
    delete st;
    return 0;
}

AYAKA_API int32_t ayaka_io_daemon_wake(void* handle) {
    if (!handle) {
        return -1;
    }
    wake_futex(reinterpret_cast<NativeIoDaemonState*>(handle));
    return 0;
}

AYAKA_API int32_t ayaka_io_daemon_set_verify_crc(void* handle, int32_t enabled) {
    if (!handle) {
        return -1;
    }
    NativeIoDaemonState* st = reinterpret_cast<NativeIoDaemonState*>(handle);
    st->verify_crc.store(enabled != 0, std::memory_order_release);
    return 0;
}

AYAKA_API int32_t ayaka_io_daemon_get_ptrs(
    void* handle,
    void** doorbells_host_out,
    uint64_t* doorbells_dev_out,
    void** cmds_host_out,
    uint64_t* cmds_dev_out
) {
    if (!handle) {
        return -1;
    }
    NativeIoDaemonState* st = reinterpret_cast<NativeIoDaemonState*>(handle);
    if (doorbells_host_out) *doorbells_host_out = st->doorbells_host;
    if (doorbells_dev_out) *doorbells_dev_out = st->doorbells_dev;
    if (cmds_host_out) *cmds_host_out = st->cmds_host;
    if (cmds_dev_out) *cmds_dev_out = st->cmds_dev;
    return 0;
}

AYAKA_API int32_t ayaka_io_daemon_enqueue_bg_write(
    void* handle,
    uint64_t arena_offset,
    uint64_t ring_byte_offset,
    uint32_t nbytes
) {
    if (!handle || nbytes == 0u || (nbytes & 4095u) != 0u || (arena_offset & 4095u) != 0u) {
        return -1;
    }
    NativeIoDaemonState* st = reinterpret_cast<NativeIoDaemonState*>(handle);
    uint32_t tail = st->bg_tail.load(std::memory_order_relaxed);
    uint32_t head = st->bg_head.load(std::memory_order_acquire);
    if (tail - head >= AYAKA_IO_BG_RING_CAP) {
        return -2;  // full
    }
    AyakaBgWriteCmd& slot = st->bg_ring[tail & (AYAKA_IO_BG_RING_CAP - 1u)];
    slot.arena_offset = arena_offset;
    slot.ring_byte_offset = ring_byte_offset;
    slot.nbytes = nbytes;
    slot._pad = 0u;
    st->bg_tail.store(tail + 1u, std::memory_order_release);
    wake_futex(st);
    return 0;
}

AYAKA_API int32_t ayaka_io_daemon_drain_bg_writes(void* handle, uint32_t timeout_ms) {
    if (!handle) {
        return -1;
    }
    NativeIoDaemonState* st = reinterpret_cast<NativeIoDaemonState*>(handle);
    wake_futex(st);
    auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    while (st->bg_head.load(std::memory_order_acquire) !=
           st->bg_tail.load(std::memory_order_acquire)) {
        if (Clock::now() >= deadline) {
            return -2;  // timeout
        }
        std::this_thread::yield();
    }
    return 0;
}

AYAKA_API uint32_t ayaka_io_daemon_bg_inflight(void* handle) {
    if (!handle) {
        return 0u;
    }
    NativeIoDaemonState* st = reinterpret_cast<NativeIoDaemonState*>(handle);
    uint32_t tail = st->bg_tail.load(std::memory_order_acquire);
    uint32_t head = st->bg_head.load(std::memory_order_acquire);
    return tail - head;
}

AYAKA_API int32_t ayaka_io_daemon_stats(void* handle, AyakaIoDaemonStats* stats_out) {
    if (!handle || !stats_out) {
        return -1;
    }
    NativeIoDaemonState* st = reinterpret_cast<NativeIoDaemonState*>(handle);
    stats_out->total_requests = st->stat_requests.load(std::memory_order_relaxed);
    stats_out->zero_miss_fastpaths = st->stat_zero_miss.load(std::memory_order_relaxed);
    stats_out->total_pages_read = st->stat_pages_read.load(std::memory_order_relaxed);
    stats_out->total_sqes_issued = st->stat_sqes_issued.load(std::memory_order_relaxed);
    stats_out->total_bg_writes = st->stat_bg_writes.load(std::memory_order_relaxed);
    stats_out->total_errors = st->stat_errors.load(std::memory_order_relaxed);
    return 0;
}

AYAKA_API const char* ayaka_io_daemon_backend_name(void* handle) {
    if (!handle) {
        return "none";
    }
    NativeIoDaemonState* st = reinterpret_cast<NativeIoDaemonState*>(handle);
    return st->ops->backend_name();
}

}  // extern "C"
