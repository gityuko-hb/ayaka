/*
 * Replay of a decode step whose experts are paged, without Python between its graphs.
 *
 * The step is a sequence of CUDA graphs. Each graph but the last ends a layer's routing: it writes
 * the routed experts to pinned memory and goes on with work that needs none of them (the shared
 * expert). Meanwhile the host reads the ids, gives every expert a slot, copies the missing ones on
 * the DMA stream and launches the next graph, so its own time is hidden behind that work.
 *
 * A graph may also write hints: the experts the next layers will probably ask for. Those that are
 * not on the device are copied ahead in small chunks, at most two in flight, so that a copy a
 * layer is waiting for never queues behind a whole expert that may turn out to be useless. Hints
 * change when a copy happens, never what is computed.
 *
 * With host experts a missing expert is not copied before it is used: its rows are already in
 * pinned memory, so the host evaluates it while the next graph runs the experts that are present,
 * and a kernel of that graph waits for the result. Such an expert is copied afterwards, when
 * nothing waits for the bus, and only over one that is used less.
 *
 * Why a slot may be overwritten: when the ids of a layer reach the host, every kernel before them
 * in the compute stream has finished, so no earlier layer still reads the pool. Only the slots
 * chosen for this layer are in use until the ids of the next layer arrive.
 */

#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <new>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include "../cpu/host_experts.h"
#include "ayaka_kernels.h"
#include "paged_pool_host.h"

namespace {

using ayaka::PagedPoolHost;
using Clock = std::chrono::steady_clock;

constexpr int32_t kInvalid = -1;
constexpr int32_t kBadExpert = -2;
constexpr int32_t kNoSlots = -3;
constexpr int32_t kCopyFailed = -4;
constexpr int32_t kLaunchFailed = -5;
constexpr int32_t kStreamFailed = -6;

constexpr int64_t kRing = 64;       // DMA batches that can be told apart while in flight
constexpr int64_t kOpenChunks = 2;  // chunks of a prefetch in flight
constexpr size_t kLater = 64;        // experts waiting to be copied after their use
constexpr int32_t kLastCopies = 8;  // of these, how many go out while no stage is replayed
constexpr uint32_t kQueryEvery = 64;
constexpr uint32_t kPumpEvery = 8;

inline void cpu_relax() {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

inline const uint8_t* expert_slab(
    const AyakaPagedStage& stage, int32_t expert, int64_t slab_bytes
) {
    if (stage.host_slab != nullptr) {
        return reinterpret_cast<const uint8_t*>(stage.host_slab) +
               static_cast<int64_t>(expert) * slab_bytes;
    }
    return stage.host_slabs != nullptr
               ? reinterpret_cast<const uint8_t*>(stage.host_slabs[expert])
               : nullptr;
}

// The graph writes ids >= 0 over the -1 the host left there.
inline bool all_written(const volatile int32_t* ids, int32_t count) {
    for (int32_t i = count - 1; i >= 0; --i) {
        if (ids[i] < 0) {
            return false;
        }
    }
    return true;
}

inline int64_t ns_since(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

// Copies into the slots, in batches that are numbered from 1 in the order they were queued.
struct ExpertDma {
    PagedPoolHost* pool;
    uint8_t* device_slab;
    int64_t slab_bytes;
    int64_t chunk_bytes;
    cudaStream_t stream;
    cudaEvent_t ring[kRing] = {};
    int64_t queued = 0;
    int64_t finished = 0;

    // Of every replay that copies through here.
    int64_t runs = 0;
    int64_t wait_ns = 0;  // waiting for routed ids
    int64_t host_ns = 0;  // from the ids to the launch of the next graph
    int64_t stalls = 0;   // stages whose experts were still being copied when they were needed

    ayaka::HostExperts* host = nullptr;
    int64_t host_experts = 0;  // experts evaluated on the host
    int64_t compute_ns = 0;    // spent on them
    int64_t admitted = 0;      // of these, copied to the device afterwards

    struct PendingAdmit {
        int32_t key;
        int32_t slot;
        int64_t batch;
    };
    std::deque<PendingAdmit> pending_admits;

    bool publish_finished_admits(bool flush_all = false) {
        if (pending_admits.empty()) {
            return true;
        }
        if (flush_all) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                return false;
            }
            finished = queued;
        } else if (!reap()) {
            return false;
        }
        PagedPoolHost& p = *pool;
        while (!pending_admits.empty() && (flush_all || pending_admits.front().batch <= finished)) {
            const PendingAdmit item = pending_admits.front();
            pending_admits.pop_front();
            if (p.key_to_slot[item.key] == 0) {
                p.place(item.key, item.slot);
                p.rank(item.key);
                p.slot_batch[item.slot] = item.batch;
                admitted += 1;
            } else {
                p.free_slots.push_back(item.slot);
            }
        }
        return true;
    }

    bool create_events() {
        for (cudaEvent_t& event : ring) {
            if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
                return false;
            }
        }
        return true;
    }

    void destroy_events() {
        for (cudaEvent_t& event : ring) {
            if (event != nullptr) {
                cudaEventDestroy(event);
                event = nullptr;
            }
        }
    }

    // Finds out which batches have finished; false when the stream failed.
    bool reap() {
        while (finished < queued) {
            const cudaError_t state = cudaEventQuery(ring[(finished + 1) % kRing]);
            if (state == cudaErrorNotReady) {
                return true;
            }
            if (state != cudaSuccess) {
                return false;
            }
            finished += 1;
        }
        return true;
    }

    bool use_bounce = false;
    uint8_t* bounce_buf[kOpenChunks] = {};
    cudaEvent_t bounce_ready[kOpenChunks] = {};
    bool bounce_in_use[kOpenChunks] = {};
    int32_t bounce_cursor = 0;
    int64_t bounce_bytes = 0;

    bool set_bounce(bool enable) {
        if (!enable) {
            use_bounce = false;
            return true;
        }
        if (bounce_buf[0] != nullptr) {
            use_bounce = true;
            return true;
        }
        const int64_t bytes = std::max<int64_t>(chunk_bytes, 512LL * 1024LL);
        for (int64_t i = 0; i < kOpenChunks; ++i) {
            void* ptr = nullptr;
            if (cudaHostAlloc(&ptr, static_cast<size_t>(bytes), cudaHostAllocDefault) !=
                cudaSuccess) {
                destroy_bounce();
                return false;
            }
            bounce_buf[i] = reinterpret_cast<uint8_t*>(ptr);
            if (cudaEventCreateWithFlags(&bounce_ready[i], cudaEventDisableTiming) != cudaSuccess) {
                destroy_bounce();
                return false;
            }
            bounce_in_use[i] = false;
        }
        bounce_bytes = bytes;
        bounce_cursor = 0;
        use_bounce = true;
        return true;
    }

    void destroy_bounce() {
        for (int64_t i = 0; i < kOpenChunks; ++i) {
            if (bounce_ready[i] != nullptr) {
                if (bounce_in_use[i]) {
                    cudaEventSynchronize(bounce_ready[i]);
                }
                cudaEventDestroy(bounce_ready[i]);
                bounce_ready[i] = nullptr;
            }
            if (bounce_buf[i] != nullptr) {
                cudaFreeHost(bounce_buf[i]);
                bounce_buf[i] = nullptr;
            }
            bounce_in_use[i] = false;
        }
        bounce_bytes = 0;
        bounce_cursor = 0;
        use_bounce = false;
    }

    bool copy(int32_t slot, const uint8_t* source, int64_t from, int64_t nbytes) {
        if (!use_bounce) {
            return cudaMemcpyAsync(
                       device_slab + static_cast<int64_t>(slot) * slab_bytes + from,
                       source + from,
                       static_cast<size_t>(nbytes),
                       cudaMemcpyHostToDevice,
                       stream
                   ) == cudaSuccess;
        }
        int64_t off = 0;
        while (off < nbytes) {
            const int64_t len = std::min(bounce_bytes, nbytes - off);
            const int32_t b = bounce_cursor;
            if (bounce_in_use[b] && cudaEventSynchronize(bounce_ready[b]) != cudaSuccess) {
                return false;
            }
            memcpy(bounce_buf[b], source + from + off, static_cast<size_t>(len));
            if (cudaMemcpyAsync(
                    device_slab + static_cast<int64_t>(slot) * slab_bytes + from + off,
                    bounce_buf[b],
                    static_cast<size_t>(len),
                    cudaMemcpyHostToDevice,
                    stream
                ) != cudaSuccess) {
                return false;
            }
            if (cudaEventRecord(bounce_ready[b], stream) != cudaSuccess) {
                return false;
            }
            bounce_in_use[b] = true;
            bounce_cursor = (b + 1) % kOpenChunks;
            off += len;
        }
        return true;
    }

    bool end_batch() {
        if (queued - finished >= kRing - 1) {
            if (cudaEventSynchronize(ring[(finished + 1) % kRing]) != cudaSuccess) {
                return false;
            }
            finished += 1;
        }
        queued += 1;
        return cudaEventRecord(ring[queued % kRing], stream) == cudaSuccess;
    }
};

struct Wanted {
    int32_t stage;
    int32_t expert;
};

// The one expert that is being copied while no stage waits for it: a hinted one, or one that the
// host has evaluated.
struct Prefetch {
    int32_t stage = -1;
    bool hinted = true;
    int32_t key = -1;
    int32_t slot = 0;
    const uint8_t* source = nullptr;
    int64_t done = 0;
};

struct PagedReplay {
    ExpertDma* dma;
    PagedPoolHost* pool;
    std::vector<AyakaPagedStage> stages;

    std::vector<Wanted> wanted;
    size_t next_wanted = 0;
    Prefetch open;
    int32_t hints_of = -1;  // the stage whose hints have not been read yet
    int32_t rows = 0;
    uint32_t gen = 0;
    bool failed = false;
    std::vector<int32_t> missing;

    // Host experts: what the graph that was launched last is waiting for.
    std::deque<Wanted> later;
    std::vector<int32_t> on_host;
    std::vector<ayaka::ExpertJob> jobs;
    std::vector<float> wide;  // [rows, hidden]
    bool pump_failed = false;

    bool launch(int32_t index, cudaStream_t compute) {
        const auto graph = reinterpret_cast<cudaGraphExec_t>(stages[index].graph);
        if (cudaGraphLaunch(graph, compute) != cudaSuccess) {
            return false;
        }
#ifdef _WIN32
        cudaStreamQuery(compute);  // WDDM holds commands back until something asks for them
#endif
        return true;
    }

    // -- copying ahead ---------------------------------------------------------------------------

    void drop_wanted(int32_t upto) {
        const auto old = [upto](const Wanted& w) { return w.stage <= upto; };
        wanted.erase(wanted.begin(), wanted.begin() + static_cast<int64_t>(next_wanted));
        next_wanted = 0;
        wanted.erase(std::remove_if(wanted.begin(), wanted.end(), old), wanted.end());
    }

    void cancel_open() {
        if (open.stage >= 0) {
            // Chunks still in flight are harmless: the next copy into the slot is queued after them.
            pool->free_slots.push_back(open.slot);
            open = Prefetch{};
        }
    }

    bool copy_chunk(int64_t nbytes) {
        if (!dma->copy(open.slot, open.source, open.done, nbytes) || !dma->end_batch()) {
            return false;
        }
        open.done += nbytes;
        if (open.done == dma->slab_bytes) {
            pool->place(open.key, open.slot);
            pool->rank(open.key);
            pool->slot_batch[open.slot] = dma->queued;
            if (open.hinted) {
                pool->prefetched[open.key] = 1;
                pool->prefetches += 1;
            } else {
                dma->admitted += 1;
            }
            open = Prefetch{};
        }
        return true;
    }

    // Opens `item` unless it is on the device already or finds no slot. An expert the host has
    // evaluated takes only the slot of one that is used less.
    bool start(const Wanted& item, bool hinted) {
        const AyakaPagedStage& target = stages[item.stage];
        if (target.host_slab == nullptr) {
            return false;
        }
        const int32_t key = target.layer * pool->num_experts + item.expert;
        if (pool->key_to_slot[key] != 0) {
            return false;
        }
        const auto keep = [this](int32_t k) {
            return pool->protect_stamp[k] == gen || pool->hold_until[k] >= pool->clock;
        };
        const int32_t slot = pool->select_victim_slot(keep, hinted ? -1 : key);
        if (slot <= 0) {
            return false;
        }
        open.stage = item.stage;
        open.hinted = hinted;
        open.key = key;
        open.slot = slot;
        open.source = reinterpret_cast<const uint8_t*>(target.host_slab) +
                      static_cast<int64_t>(item.expert) * dma->slab_bytes;
        open.done = 0;
        return true;
    }

    bool start_later() {
        while (!later.empty()) {
            const Wanted item = later.front();
            later.pop_front();
            if (start(item, false)) {
                return true;
            }
        }
        return false;
    }

    bool start_next() {
        while (next_wanted < wanted.size()) {
            if (start(wanted[next_wanted++], true)) {
                return true;
            }
        }
        return start_later();
    }

    // The host has nothing to replay until the next step: the bus gets some more work.
    bool copy_on() {
        if (open.stage >= 0 && !open.hinted && !copy_chunk(dma->slab_bytes - open.done)) {
            return false;
        }
        cancel_open();
        for (int32_t i = 0; i < kLastCopies && start_later(); ++i) {
            if (!copy_chunk(dma->slab_bytes)) {
                return false;
            }
        }
        return true;
    }

    bool pump() {
        if (open.stage < 0 && next_wanted >= wanted.size() && later.empty()) {
            return true;
        }
        if (!dma->reap()) {
            return false;
        }
        while (dma->queued - dma->finished < kOpenChunks) {
            if (open.stage < 0 && !start_next()) {
                return true;
            }
            if (!copy_chunk(std::min(dma->chunk_bytes, dma->slab_bytes - open.done))) {
                return false;
            }
        }
        return true;
    }

    // Queues the hinted experts that are absent, nearest stage and best rank first, and keeps the
    // ones that are present.
    void read_hints() {
        AyakaPagedStage& from = stages[hints_of];
        const int32_t each = from.rows * from.hint_k;
        const int32_t active = std::min(rows, from.rows);
        const int32_t last = static_cast<int32_t>(stages.size()) - 1;
        for (int32_t ahead = 1; ahead <= from.hint_stages && hints_of + ahead <= last; ++ahead) {
            const int32_t stage = hints_of + ahead;
            const int32_t base = stages[stage].layer * pool->num_experts;
            const int32_t* ids = from.hints + static_cast<int64_t>(ahead - 1) * each;
            // A hint from a nearer layer replaces the older one.
            const auto same = [stage](const Wanted& w) { return w.stage == stage; };
            wanted.erase(wanted.begin(), wanted.begin() + static_cast<int64_t>(next_wanted));
            next_wanted = 0;
            wanted.erase(std::remove_if(wanted.begin(), wanted.end(), same), wanted.end());
            for (int32_t rank = 0; rank < from.hint_k; ++rank) {
                for (int32_t row = 0; row < active; ++row) {
                    const int32_t expert = ids[row * from.hint_k + rank];
                    if (expert < 0 || expert >= pool->num_experts) {
                        continue;
                    }
                    const int32_t key = base + expert;
                    pool->hold_until[key] = std::max(pool->hold_until[key], pool->clock + ahead);
                    if (pool->key_to_slot[key] != 0 || open.key == key) {
                        continue;
                    }
                    const auto queued = [stage, expert](const Wanted& w) {
                        return w.stage == stage && w.expert == expert;
                    };
                    if (std::none_of(wanted.begin(), wanted.end(), queued)) {
                        wanted.push_back({stage, expert});
                    }
                }
            }
        }
        std::stable_sort(wanted.begin(), wanted.end(), [](const Wanted& a, const Wanted& b) {
            return a.stage < b.stage;
        });
        forget_hints();
    }

    void forget_hints() {
        if (hints_of >= 0) {
            clear_hints(stages[hints_of]);
            hints_of = -1;
        }
    }

    static int32_t hint_count(const AyakaPagedStage& stage) {
        return stage.hint_stages * stage.rows * stage.hint_k;
    }

    static void clear_hints(AyakaPagedStage& stage) {
        std::fill(stage.hints, stage.hints + hint_count(stage), -1);
    }

    // -- one stage -------------------------------------------------------------------------------

    int32_t wait_routed(int32_t index, cudaStream_t compute) {
        const AyakaPagedStage& stage = stages[index];
        const int32_t count = stage.rows * stage.top_k;
        uint32_t spins = 0;
        while (!all_written(stage.routed, count)) {
            spins += 1;
            if (hints_of >= 0) {
                if (all_written(stages[hints_of].hints, hint_count(stages[hints_of]))) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    read_hints();
                }
            } else if (spins % kPumpEvery == 0 && !pump()) {
                return kCopyFailed;
            }
            if (spins % kQueryEvery == 0) {
                const cudaError_t state = cudaStreamQuery(compute);
                if (state != cudaErrorNotReady && state != cudaSuccess) {
                    return kStreamFailed;
                }
                if (state == cudaSuccess && !all_written(stage.routed, count)) {
                    return kStreamFailed;  // the stream is idle and will not write them any more
                }
            }
            cpu_relax();
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        // The graph wrote the hints before it was followed by the one that wrote these ids.
        forget_hints();
        return 0;
    }

    int32_t assign(int32_t index, cudaStream_t compute) {
        AyakaPagedStage& stage = stages[index];
        PagedPoolHost& p = *pool;
        const int32_t base = stage.layer * p.num_experts;
        const int32_t total = stage.rows * stage.top_k;
        const int32_t active = std::min(rows, stage.rows) * stage.top_k;
        p.clock += 1;
        gen = p.next_gen();
        missing.clear();
        on_host.clear();
        drop_wanted(index);
        const bool host = dma->host != nullptr && stage.x != nullptr;
        if (host && !dma->reap()) {
            return kCopyFailed;
        }

        int64_t needed = 0;  // the last DMA batch this stage has to wait for
        int32_t unpinned = 0;
        for (int32_t r = 0; r < active; ++r) {
            const int32_t expert = stage.routed[r];
            if (expert >= p.num_experts) {
                return kBadExpert;
            }
            const int32_t key = base + expert;
            if (p.protect_stamp[key] == gen) {
                continue;
            }
            p.protect_stamp[key] = gen;
            unpinned += p.pinned[key] == 0 ? 1 : 0;
            const int32_t slot = p.key_to_slot[key];
            if (slot == 0) {
                missing.push_back(expert);
                continue;
            }
            p.hits += 1;
            p.touch(key);
            const int64_t batch = p.slot_batch[slot];
            if (p.prefetched[key] != 0) {
                p.prefetched[key] = 0;
                p.prefetch_used += 1;
                p.prefetch_late += batch > dma->finished ? 1 : 0;
            }
            if (host && batch > dma->finished) {
                on_host.push_back(expert);  // evaluated sooner than it arrives
                continue;
            }
            needed = std::max(needed, batch);
        }
        if (host) {
            for (const int32_t expert : missing) {
                if (expert_slab(stage, expert, dma->slab_bytes) == nullptr) {
                    return kInvalid;
                }
                p.touch(base + expert);
                p.misses += 1;
                on_host.push_back(expert);
                if (stage.host_slab != nullptr) {
                    const auto same = [index, expert](const Wanted& w) {
                        return w.stage == index && w.expert == expert;
                    };
                    if (std::none_of(later.begin(), later.end(), same)) {
                        later.push_back({index, expert});
                    }
                }
            }
            while (later.size() > kLater) {
                later.pop_front();
            }
            const auto is_open = [this, base](int32_t expert) { return open.key == base + expert; };
            if (open.stage == index && std::any_of(missing.begin(), missing.end(), is_open)) {
                open.hinted = false;  // no longer a guess
            }
            missing.clear();
        } else if (unpinned + p.pinned_count > p.capacity) {
            return kNoSlots;
        }

        if (open.stage >= 0 && open.stage <= index && open.hinted) {
            const auto routed = std::find(missing.begin(), missing.end(), open.key - base);
            if (open.stage == index && routed != missing.end()) {
                // Its first chunks are on the way: send the rest now.
                const int32_t key = open.key;
                const int32_t slot = open.slot;
                if (!copy_chunk(dma->slab_bytes - open.done)) {
                    return kCopyFailed;
                }
                missing.erase(routed);
                p.prefetched[key] = 0;
                p.prefetch_used += 1;
                p.prefetch_late += 1;
                p.hits += 1;
                p.touch(key);
                needed = std::max(needed, p.slot_batch[slot]);
            } else {
                cancel_open();
            }
        }

        if (!missing.empty()) {
            const auto* source = reinterpret_cast<const uint8_t*>(stage.host_slab);
            for (const int32_t expert : missing) {
                const int32_t key = base + expert;
                int32_t slot = p.select_victim_slot([&p, this](int32_t k) {
                    return p.protect_stamp[k] == gen || p.hold_until[k] >= p.clock;
                });
                if (slot <= 0 && open.stage >= 0) {
                    cancel_open();
                    slot = p.select_victim_slot(gen);
                } else if (slot <= 0) {
                    slot = p.select_victim_slot(gen);  // give up an expected expert
                }
                if (slot <= 0) {
                    return kNoSlots;
                }
                if (!dma->copy(slot, source + static_cast<int64_t>(expert) * dma->slab_bytes, 0,
                               dma->slab_bytes)) {
                    p.free_slots.push_back(slot);
                    return kCopyFailed;
                }
                p.place(key, slot);
                p.slot_batch[slot] = dma->queued + 1;
                p.touch(key);
                p.misses += 1;
            }
            if (!dma->end_batch()) {
                return kCopyFailed;
            }
            needed = dma->queued;
        }

        for (int32_t r = 0; r < active; ++r) {
            stage.chosen[r] = p.key_to_slot[base + stage.routed[r]];
        }
        std::fill(stage.chosen + active, stage.chosen + total, 0);
        if (stage.x != nullptr) {
            std::fill(stage.chosen + total, stage.chosen + 2 * total, 0);
            if (!on_host.empty()) {
                plan_host(stage, active);
            }
        }
        std::fill(stage.routed, stage.routed + total, -1);
        std::atomic_thread_fence(std::memory_order_release);

        if (needed > dma->finished) {
            if (!dma->reap()) {
                return kCopyFailed;
            }
            if (needed > dma->finished) {
                dma->stalls += 1;
                if (cudaStreamWaitEvent(compute, dma->ring[needed % kRing], 0) != cudaSuccess) {
                    return kStreamFailed;
                }
            }
        }
        return 0;
    }

    // Makes room for the host's part of any stage: nothing is allocated while a graph waits for it.
    void reserve_host(ayaka::HostExperts& host) {
        int32_t routes = 0;
        int32_t most_rows = 0;
        for (const AyakaPagedStage& stage : stages) {
            if (stage.x != nullptr) {
                routes = std::max(routes, stage.rows * stage.top_k);
                most_rows = std::max(most_rows, stage.rows);
            }
        }
        jobs.reserve(static_cast<size_t>(routes));
        wide.resize(static_cast<size_t>(most_rows) * host.layout().hidden);
        host.reserve(routes);
    }

    // Marks the routes the host takes and lists the work, at most kMaxExpertRows rows to a job.
    void plan_host(AyakaPagedStage& stage, int32_t active) {
        const int32_t hidden = dma->host->layout().hidden;
        const int32_t dtype = dma->host->layout().compute_dtype;
        const int64_t elem_bytes = ayaka::host_act_elem_bytes(dtype);
        const int32_t total = stage.rows * stage.top_k;
        for (int64_t i = 0; i < static_cast<int64_t>(active / stage.top_k) * hidden; ++i) {
            wide[static_cast<size_t>(i)] = ayaka::host_load_act_elem(stage.x, i, dtype);
        }
        auto* out_bytes = reinterpret_cast<uint8_t*>(stage.values);
        jobs.clear();
        for (const int32_t expert : on_host) {
            const uint8_t* ptr = expert_slab(stage, expert, dma->slab_bytes);
            int32_t rows_of_job = ayaka::kMaxExpertRows;
            for (int32_t r = 0; r < active; ++r) {
                if (stage.routed[r] != expert) {
                    continue;
                }
                if (rows_of_job == ayaka::kMaxExpertRows) {
                    jobs.push_back({ptr, 0, {}, {}});
                    rows_of_job = 0;
                }
                ayaka::ExpertJob& job = jobs.back();
                job.x[rows_of_job] = wide.data() + static_cast<int64_t>(r / stage.top_k) * hidden;
                job.out[rows_of_job] = out_bytes + static_cast<int64_t>(r) * hidden * elem_bytes;
                rows_of_job += 1;
                job.rows = rows_of_job;
                stage.chosen[r] = 0;
                stage.chosen[total + r] = 1;
                stage.ready[r] = 0;
            }
        }
        dma->host_experts += static_cast<int64_t>(on_host.size());
    }

    // Evaluates what plan_host listed and lets the waiting graph go on. Copies continue meanwhile.
    void compute_host(AyakaPagedStage& stage) {
        const Clock::time_point start = Clock::now();
        const auto poll = [](void* self) {
            auto* replay = reinterpret_cast<PagedReplay*>(self);
            replay->pump_failed = replay->pump_failed || !replay->pump();
        };
        dma->host->run(jobs.data(), static_cast<int32_t>(jobs.size()), poll, this);
        std::atomic_thread_fence(std::memory_order_release);
        const int32_t total = stage.rows * stage.top_k;
        volatile int32_t* ready = stage.ready;
        for (int32_t r = 0; r < total; ++r) {
            ready[r] = 1;
        }
        dma->compute_ns += ns_since(start);
    }

    int32_t run_stages(cudaStream_t compute) {
        const int32_t count = static_cast<int32_t>(stages.size());
        if (!launch(0, compute)) {
            return kLaunchFailed;
        }
        for (int32_t index = 0; index < count; ++index) {
            const Clock::time_point waiting = Clock::now();
            int32_t rc = wait_routed(index, compute);
            if (rc != 0) {
                return rc;
            }
            const Clock::time_point ready = Clock::now();
            dma->wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(ready - waiting).count();
            rc = assign(index, compute);
            if (rc != 0) {
                return rc;
            }
            if (index + 1 < count && !launch(index + 1, compute)) {
                return kLaunchFailed;
            }
            dma->host_ns += ns_since(ready);
            if (!on_host.empty()) {
                compute_host(stages[index]);
                if (pump_failed) {
                    return kCopyFailed;
                }
            }
            hints_of = hint_count(stages[index]) > 0 ? index : -1;
        }
        return 0;
    }

    int32_t run(int32_t active_rows, cudaStream_t compute) {
        if (failed) {
            // Whatever the failed run left in flight must not write into this one.
            cudaStreamSynchronize(compute);
            cudaStreamSynchronize(dma->stream);
            failed = false;
        }
        for (AyakaPagedStage& stage : stages) {
            std::fill(stage.routed, stage.routed + stage.rows * stage.top_k, -1);
            clear_hints(stage);
        }
        rows = active_rows;
        hints_of = -1;
        pump_failed = false;
        ayaka::HostExperts* host = dma->host;
        if (host != nullptr) {
            reserve_host(*host);
            host->enter();
        }
        int32_t rc = run_stages(compute);
        if (host != nullptr) {
            host->leave();
        }
        // Nothing is half copied between two runs.
        if (rc == 0 && !copy_on()) {
            rc = kCopyFailed;
        }
        cancel_open();
        wanted.clear();
        next_wanted = 0;
        dma->runs += 1;
        failed = rc != 0;
        return rc;
    }
};

inline const uint8_t* mono_expert_slab(
    const AyakaMonoStage& stage, int32_t expert, int64_t slab_bytes
) {
    if (stage.host_slab != nullptr) {
        return reinterpret_cast<const uint8_t*>(stage.host_slab) +
               static_cast<int64_t>(expert) * slab_bytes;
    }
    return stage.host_slabs != nullptr
               ? reinterpret_cast<const uint8_t*>(stage.host_slabs[expert])
               : nullptr;
}

constexpr uint32_t kMonoQueryEvery = 4096;

// One monolithic CUDA graph for an entire decode/verify step: 0 host syncs on hit, doorbell on miss.
struct MonolithicReplay {
    ExpertDma* dma;
    PagedPoolHost* pool;
    cudaGraphExec_t graph;
    volatile AyakaMonoHeader* hdr;
    int32_t* d_key_to_slot;
    int32_t* d_gpu_hits;
    int32_t* h_gpu_hits;
    std::vector<AyakaMonoStage> stages;

    int32_t step_seq = 0;
    uint64_t synced_version = 0;
    bool failed = false;
    bool any_host_mode = false;
    bool hits_absorbed_this_step = false;

    std::vector<int32_t> prev_gpu_hits;
    std::vector<int32_t> missing;
    std::vector<int32_t> on_host;
    std::deque<Wanted> later;
    std::vector<ayaka::ExpertJob> jobs;
    std::vector<float> wide;

    bool absorb_gpu_hits_on_dma() {
        if (d_gpu_hits == nullptr || h_gpu_hits == nullptr) {
            return true;
        }
        PagedPoolHost& p = *pool;
        const size_t total = p.key_to_slot.size();
        if (prev_gpu_hits.size() != total) {
            prev_gpu_hits.assign(total, 0);
        }
        if (cudaMemcpyAsync(
                h_gpu_hits, d_gpu_hits, total * sizeof(int32_t), cudaMemcpyDeviceToHost, dma->stream
            ) != cudaSuccess ||
            cudaStreamSynchronize(dma->stream) != cudaSuccess) {
            return false;
        }
        for (size_t k = 0; k < total; ++k) {
            const int32_t cur = h_gpu_hits[k];
            if (cur != prev_gpu_hits[k]) {
                if (cur > 0) {
                    p.touch(static_cast<int32_t>(k));
                }
                prev_gpu_hits[k] = cur;
            }
        }
        hits_absorbed_this_step = true;
        return true;
    }

    void reserve_host(ayaka::HostExperts& host) {
        int32_t routes = 0;
        int32_t most_rows = 0;
        for (const AyakaMonoStage& stage : stages) {
            if (stage.mode == 1) {
                routes = std::max(routes, stage.rows * stage.top_k);
                most_rows = std::max(most_rows, stage.rows);
            }
        }
        if (routes > 0) {
            jobs.reserve(static_cast<size_t>(routes));
            wide.resize(static_cast<size_t>(most_rows) * host.layout().hidden);
            host.reserve(routes);
        }
    }

    int32_t handle_miss_host(int32_t index, int32_t active_rows) {
        const Clock::time_point start = Clock::now();
        AyakaMonoStage& stage = stages[index];
        PagedPoolHost& p = *pool;
        const int32_t base = stage.layer * p.num_experts;
        const int32_t active = std::min(active_rows, stage.rows) * stage.top_k;
        const int32_t total = stage.rows * stage.top_k;
        const uint32_t gen = p.next_gen();
        on_host.clear();
        for (int32_t r = 0; r < active; ++r) {
            const int32_t expert = stage.routed[r];
            if (expert < 0 || expert >= p.num_experts) {
                return kBadExpert;
            }
            const int32_t key = base + expert;
            if (p.key_to_slot[key] != 0) {
                continue;
            }
            if (p.protect_stamp[key] == gen) {
                continue;
            }
            p.protect_stamp[key] = gen;
            if (mono_expert_slab(stage, expert, dma->slab_bytes) == nullptr) {
                return kInvalid;
            }
            p.touch(key);
            on_host.push_back(expert);
            if (stage.host_slab != nullptr) {
                const auto same = [index, expert](const Wanted& w) {
                    return w.stage == index && w.expert == expert;
                };
                if (std::none_of(later.begin(), later.end(), same)) {
                    later.push_back({index, expert});
                }
            }
        }
        while (later.size() > kLater) {
            later.pop_front();
        }
        if (!on_host.empty()) {
            const int32_t hidden = dma->host->layout().hidden;
            const int32_t dtype = dma->host->layout().compute_dtype;
            const int64_t elem_bytes = ayaka::host_act_elem_bytes(dtype);
            const int32_t eff_rows = active / stage.top_k;
            for (int64_t i = 0; i < static_cast<int64_t>(eff_rows) * hidden; ++i) {
                wide[static_cast<size_t>(i)] = ayaka::host_load_act_elem(stage.x, i, dtype);
            }
            auto* out_bytes = reinterpret_cast<uint8_t*>(stage.values);
            jobs.clear();
            for (const int32_t expert : on_host) {
                const uint8_t* ptr = mono_expert_slab(stage, expert, dma->slab_bytes);
                int32_t rows_of_job = ayaka::kMaxExpertRows;
                for (int32_t r = 0; r < active; ++r) {
                    if (stage.routed[r] != expert) {
                        continue;
                    }
                    if (rows_of_job == ayaka::kMaxExpertRows) {
                        jobs.push_back({ptr, 0, {}, {}});
                        rows_of_job = 0;
                    }
                    ayaka::ExpertJob& job = jobs.back();
                    job.x[rows_of_job] = wide.data() + static_cast<int64_t>(r / stage.top_k) * hidden;
                    job.out[rows_of_job] = out_bytes + static_cast<int64_t>(r) * hidden * elem_bytes;
                    rows_of_job += 1;
                    job.rows = rows_of_job;
                }
            }
            dma->host->run(jobs.data(), static_cast<int32_t>(jobs.size()), nullptr, nullptr);
            dma->host_experts += static_cast<int64_t>(on_host.size());
        }
        std::atomic_thread_fence(std::memory_order_release);
        volatile int32_t* ready = stage.ready;
        for (int32_t r = 0; r < total; ++r) {
            ready[r] = step_seq;
        }
        dma->compute_ns += ns_since(start);
        return 0;
    }

    int32_t handle_miss_dma(int32_t index, int32_t active_rows) {
        const Clock::time_point start = Clock::now();
        AyakaMonoStage& stage = stages[index];
        PagedPoolHost& p = *pool;
        const int32_t base = stage.layer * p.num_experts;
        const int32_t active = std::min(active_rows, stage.rows) * stage.top_k;
        const int32_t total = stage.rows * stage.top_k;
        const uint32_t gen = p.next_gen();
        missing.clear();
        int32_t unpinned = 0;
        for (int32_t r = 0; r < active; ++r) {
            const int32_t expert = stage.routed[r];
            if (expert < 0 || expert >= p.num_experts) {
                return kBadExpert;
            }
            const int32_t key = base + expert;
            if (p.protect_stamp[key] == gen) {
                continue;
            }
            p.protect_stamp[key] = gen;
            unpinned += p.pinned[key] == 0 ? 1 : 0;
            if (p.key_to_slot[key] == 0) {
                missing.push_back(expert);
            } else {
                p.touch(key);
            }
        }
        if (unpinned + p.pinned_count > p.capacity) {
            return kNoSlots;
        }
        if (!missing.empty() && !hits_absorbed_this_step) {
            if (!absorb_gpu_hits_on_dma()) {
                return kCopyFailed;
            }
        }
        int32_t num_pairs = 0;
        for (const int32_t expert : missing) {
            const uint8_t* src = mono_expert_slab(stage, expert, dma->slab_bytes);
            if (src == nullptr) {
                return kInvalid;
            }
            int32_t evicted_key = -1;
            const int32_t slot = p.select_victim_slot(
                [&p, gen](int32_t k) { return p.protect_stamp[k] == gen; }, -1, &evicted_key
            );
            if (slot <= 0) {
                return kNoSlots;
            }
            if (!dma->copy(slot, src, 0, dma->slab_bytes)) {
                p.free_slots.push_back(slot);
                return kCopyFailed;
            }
            if (evicted_key >= 0) {
                stage.updates[1 + 2 * num_pairs] = evicted_key;
                stage.updates[2 + 2 * num_pairs] = 0;
                num_pairs += 1;
            }
            const int32_t key = base + expert;
            p.place(key, slot);
            p.touch(key);
            stage.updates[1 + 2 * num_pairs] = key;
            stage.updates[2 + 2 * num_pairs] = slot;
            num_pairs += 1;
        }
        if (!missing.empty()) {
            dma->stalls += 1;
            if (cudaStreamSynchronize(dma->stream) != cudaSuccess) {
                return kCopyFailed;
            }
        }
        stage.updates[0] = num_pairs;
        for (int32_t r = 0; r < active; ++r) {
            stage.chosen[r] = p.key_to_slot[base + stage.routed[r]];
        }
        std::fill(stage.chosen + active, stage.chosen + total, 0);
        synced_version = p.slot_version;
        std::atomic_thread_fence(std::memory_order_release);
        volatile int32_t* ready = stage.ready;
        ready[0] = step_seq;
        dma->host_ns += ns_since(start);
        return 0;
    }

    bool copy_later_after_step() {
        if (!dma->publish_finished_admits()) {
            return false;
        }
        if (!later.empty() && !hits_absorbed_this_step) {
            if (!absorb_gpu_hits_on_dma()) {
                return false;
            }
        }
        PagedPoolHost& p = *pool;
        int32_t copied = 0;
        // Keep at most kLastCopies background DMA copies in flight without stalling compute_stream.
        while (copied < kLastCopies &&
               dma->pending_admits.size() < static_cast<size_t>(kLastCopies) && !later.empty()) {
            const Wanted item = later.front();
            later.pop_front();
            const AyakaMonoStage& target = stages[item.stage];
            if (target.host_slab == nullptr) {
                continue;
            }
            const int32_t key = target.layer * p.num_experts + item.expert;
            if (p.key_to_slot[key] != 0) {
                continue;
            }
            bool already_pending = false;
            for (const ExpertDma::PendingAdmit& pend : dma->pending_admits) {
                if (pend.key == key) {
                    already_pending = true;
                    break;
                }
            }
            if (already_pending) {
                continue;
            }
            const int32_t slot = p.select_victim_slot([](int32_t) { return false; }, key);
            if (slot <= 0) {
                continue;
            }
            const uint8_t* src = reinterpret_cast<const uint8_t*>(target.host_slab) +
                                 static_cast<int64_t>(item.expert) * dma->slab_bytes;
            if (!dma->copy(slot, src, 0, dma->slab_bytes) || !dma->end_batch()) {
                p.free_slots.push_back(slot);
                return false;
            }
            dma->pending_admits.push_back({key, slot, dma->queued});
            copied += 1;
        }
        return true;
    }

    int32_t run(int32_t active_rows, cudaStream_t compute) {
        if (failed) {
            cudaStreamSynchronize(compute);
            cudaStreamSynchronize(dma->stream);
            failed = false;
        }
        if (!dma->publish_finished_admits()) {
            return kCopyFailed;
        }
        hits_absorbed_this_step = false;
        PagedPoolHost& p = *pool;
        if (synced_version != p.slot_version) {
            const size_t nbytes = p.key_to_slot.size() * sizeof(int32_t);
            if (cudaMemcpyAsync(
                    d_key_to_slot, p.key_to_slot.data(), nbytes, cudaMemcpyHostToDevice, compute
                ) != cudaSuccess) {
                return kCopyFailed;
            }
            synced_version = p.slot_version;
        }

        step_seq += 1;
        if (step_seq <= 0) {
            step_seq = 1;
        }
        hdr->active_rows = active_rows;
        std::atomic_thread_fence(std::memory_order_release);
        hdr->step_seq = step_seq;

        ayaka::HostExperts* host = any_host_mode ? dma->host : nullptr;
        if (host != nullptr) {
            reserve_host(*host);
            host->enter();
        }

        const Clock::time_point launch_start = Clock::now();
        if (cudaGraphLaunch(graph, compute) != cudaSuccess) {
            if (host != nullptr) {
                host->leave();
            }
            failed = true;
            return kLaunchFailed;
        }
#ifdef _WIN32
        cudaStreamQuery(compute);
#endif
        dma->host_ns += ns_since(launch_start);

        const int32_t count = static_cast<int32_t>(stages.size());
        int32_t next_stage = 0;
        uint32_t spins = 0;
        int32_t rc = 0;
        const Clock::time_point wait_start = Clock::now();
        while (true) {
            bool handled = false;
            for (int32_t s = next_stage; s < count; ++s) {
                const volatile int32_t* db = stages[s].doorbell;
                if (*db == step_seq) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    rc = stages[s].mode == 1 ? handle_miss_host(s, active_rows)
                                             : handle_miss_dma(s, active_rows);
                    if (rc != 0) {
                        break;
                    }
                    next_stage = s + 1;
                    handled = true;
                    break;
                }
            }
            if (rc != 0) {
                break;
            }
            if (handled) {
                continue;
            }
            if (hdr->done_seq == step_seq) {
                std::atomic_thread_fence(std::memory_order_acquire);
                break;
            }
            if ((++spins & (kMonoQueryEvery - 1)) == 0) {
                const cudaError_t state = cudaStreamQuery(compute);
                if (state != cudaErrorNotReady && state != cudaSuccess) {
                    rc = kStreamFailed;
                    break;
                }
            }
            cpu_relax();
        }
        dma->wait_ns += ns_since(wait_start);

        if (host != nullptr) {
            host->leave();
        }
        if (rc == 0) {
            p.hits += hdr->step_hits;
            p.misses += hdr->step_misses;
            if (!later.empty() && !copy_later_after_step()) {
                rc = kCopyFailed;
            }
        }
        dma->runs += 1;
        failed = rc != 0;
        return rc;
    }
};

}  // namespace

extern "C" {

AYAKA_API void* ayaka_expert_dma_create(
    void* pool,
    void* device_slab,
    int64_t slab_bytes,
    int64_t chunk_bytes,
    void* stream
) {
    if (!pool || !device_slab || slab_bytes <= 0 || chunk_bytes <= 0) {
        return nullptr;
    }
    auto* dma = new (std::nothrow) ExpertDma{};
    if (dma == nullptr) {
        return nullptr;
    }
    dma->pool = reinterpret_cast<PagedPoolHost*>(pool);
    dma->device_slab = reinterpret_cast<uint8_t*>(device_slab);
    dma->slab_bytes = slab_bytes;
    dma->chunk_bytes = chunk_bytes;
    dma->stream = reinterpret_cast<cudaStream_t>(stream);
    if (!dma->create_events()) {
        dma->destroy_events();
        delete dma;
        return nullptr;
    }
    return dma;
}

AYAKA_API void ayaka_expert_dma_destroy(void* handle) {
    if (handle != nullptr) {
        auto* dma = reinterpret_cast<ExpertDma*>(handle);
        dma->destroy_bounce();
        dma->destroy_events();
        delete dma;
    }
}

AYAKA_API void ayaka_expert_dma_set_host(void* handle, void* host_experts) {
    if (handle != nullptr) {
        reinterpret_cast<ExpertDma*>(handle)->host =
            reinterpret_cast<ayaka::HostExperts*>(host_experts);
    }
}

AYAKA_API int32_t ayaka_expert_dma_set_bounce(void* handle, int32_t enable) {
    if (handle == nullptr) {
        return kInvalid;
    }
    return reinterpret_cast<ExpertDma*>(handle)->set_bounce(enable != 0) ? 0 : -1;
}

AYAKA_API void* ayaka_paged_replay_create(
    void* dma,
    const AyakaPagedStage* stages,
    int32_t num_stages
) {
    if (!dma || !stages || num_stages <= 0) {
        return nullptr;
    }
    auto* owner = reinterpret_cast<ExpertDma*>(dma);
    for (int32_t i = 0; i < num_stages; ++i) {
        const AyakaPagedStage& s = stages[i];
        const bool has_hints = s.hint_stages > 0 && s.hint_k > 0;
        if (s.layer < 0 || s.layer >= owner->pool->num_layers || s.rows <= 0 || s.top_k <= 0 ||
            !s.routed || !s.chosen || (!s.host_slab && !(s.host_slabs && s.x)) || !s.graph ||
            s.hint_stages < 0 || s.hint_k < 0 || (has_hints && !s.hints) ||
            (s.x && (!s.values || !s.ready))) {
            return nullptr;
        }
    }
    auto* replay = new (std::nothrow) PagedReplay{};
    if (replay == nullptr) {
        return nullptr;
    }
    replay->dma = owner;
    replay->pool = owner->pool;
    replay->stages.assign(stages, stages + num_stages);
    return replay;
}

AYAKA_API void ayaka_paged_replay_destroy(void* handle) {
    delete reinterpret_cast<PagedReplay*>(handle);
}

AYAKA_API int32_t ayaka_paged_replay_run(void* handle, int32_t rows, void* compute_stream) {
    if (!handle || rows < 0) {
        return kInvalid;
    }
    return reinterpret_cast<PagedReplay*>(handle)->run(
        rows, reinterpret_cast<cudaStream_t>(compute_stream)
    );
}

AYAKA_API int32_t ayaka_expert_dma_stats(void* handle, int64_t* out, int32_t count) {
    if (!handle || !out) {
        return kInvalid;
    }
    const auto* dma = reinterpret_cast<const ExpertDma*>(handle);
    const PagedPoolHost& pool = *dma->pool;
    const int64_t values[] = {
        dma->runs,       dma->wait_ns,       dma->host_ns,       dma->stalls,
        pool.prefetches, pool.prefetch_used, pool.prefetch_late, pool.prefetch_wasted,
        dma->host_experts, dma->compute_ns, dma->admitted,
    };
    const int32_t available = static_cast<int32_t>(sizeof(values) / sizeof(values[0]));
    std::copy(values, values + std::min(count, available), out);
    return 0;
}

AYAKA_API void* ayaka_mono_replay_create(
    void* dma,
    void* graph_exec,
    void* hdr_pinned,
    int32_t* d_key_to_slot,
    int32_t* d_gpu_hits,
    int32_t* h_gpu_hits_pinned,
    const AyakaMonoStage* stages,
    int32_t num_stages
) {
    if (!dma || !graph_exec || !hdr_pinned || !d_key_to_slot || !stages || num_stages <= 0) {
        return nullptr;
    }
    auto* owner = reinterpret_cast<ExpertDma*>(dma);
    bool any_host = false;
    for (int32_t i = 0; i < num_stages; ++i) {
        const AyakaMonoStage& s = stages[i];
        if (s.layer < 0 || s.layer >= owner->pool->num_layers || s.rows <= 0 || s.top_k <= 0 ||
            !s.doorbell || !s.routed || !s.ready || (!s.host_slab && !s.host_slabs)) {
            return nullptr;
        }
        if (s.mode == 0 && (!s.chosen || !s.updates)) {
            return nullptr;
        }
        if (s.mode == 1) {
            if (!s.x || !s.values || owner->host == nullptr) {
                return nullptr;
            }
            any_host = true;
        }
    }
    auto* replay = new (std::nothrow) MonolithicReplay{};
    if (replay == nullptr) {
        return nullptr;
    }
    replay->dma = owner;
    replay->pool = owner->pool;
    replay->graph = reinterpret_cast<cudaGraphExec_t>(graph_exec);
    replay->hdr = reinterpret_cast<volatile AyakaMonoHeader*>(hdr_pinned);
    replay->d_key_to_slot = d_key_to_slot;
    replay->d_gpu_hits = d_gpu_hits;
    replay->h_gpu_hits = h_gpu_hits_pinned;
    replay->any_host_mode = any_host;
    replay->stages.assign(stages, stages + num_stages);
    return replay;
}

AYAKA_API void ayaka_mono_replay_destroy(void* handle) {
    delete reinterpret_cast<MonolithicReplay*>(handle);
}

AYAKA_API int32_t ayaka_mono_replay_run(void* handle, int32_t rows, void* compute_stream) {
    if (!handle || rows < 0) {
        return kInvalid;
    }
    return reinterpret_cast<MonolithicReplay*>(handle)->run(
        rows, reinterpret_cast<cudaStream_t>(compute_stream)
    );
}

AYAKA_API int32_t ayaka_mono_absorb_hits(
    void* dma_handle,
    int32_t* d_gpu_hits,
    int32_t* h_gpu_hits_pinned,
    void* stream
) {
    if (!dma_handle || !d_gpu_hits || !h_gpu_hits_pinned) {
        return kInvalid;
    }
    auto* dma = reinterpret_cast<ExpertDma*>(dma_handle);
    if (!dma->publish_finished_admits(/*flush_all=*/true)) {
        return kCopyFailed;
    }
    PagedPoolHost* p = dma->pool;
    const size_t total = p->key_to_slot.size();
    const auto st = reinterpret_cast<cudaStream_t>(stream);
    if (cudaMemcpyAsync(
            h_gpu_hits_pinned, d_gpu_hits, total * sizeof(int32_t), cudaMemcpyDeviceToHost, st
        ) != cudaSuccess ||
        cudaMemsetAsync(d_gpu_hits, 0, total * sizeof(int32_t), st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        return kCopyFailed;
    }
    for (size_t k = 0; k < total; ++k) {
        if (h_gpu_hits_pinned[k] > 0) {
            p->touch(static_cast<int32_t>(k));
        }
    }
    return 0;
}

}  // extern "C"
