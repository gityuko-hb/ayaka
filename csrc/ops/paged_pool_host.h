/*
 * Host side of the paged expert pool: which expert is in which slot, and which one goes next.
 * Shared by the slot controller (paged_pool_host.cc) and the native replay (paged_replay.cc).
 */

#pragma once

#include <math.h>
#include <stdint.h>

#include <algorithm>
#include <vector>

namespace ayaka {

struct HeapItem {
    double score;
    int64_t touch;
    int32_t key;
};

struct MinHeapGreater {
    bool operator()(const HeapItem& a, const HeapItem& b) const {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        if (a.touch != b.touch) {
            return a.touch > b.touch;
        }
        return a.key > b.key;
    }
};

struct PagedPoolHost {
    int32_t capacity;
    int32_t num_layers;
    int32_t num_experts;
    double uses_per_half;  // uses of any expert after which a score counts half

    std::vector<int32_t> key_to_slot;   // [L * E], 0 = absent, 1..C = slot
    std::vector<int32_t> slot_to_key;   // [C + 1], -1 = free, flat_key = resident
    std::vector<double> scores;         // [L * E], 0 = never used; see touch()
    std::vector<int64_t> last_touch;    // [L * E]
    std::vector<uint8_t> pinned;        // [L * E]
    std::vector<int32_t> free_slots;
    std::vector<HeapItem> evict_heap;

    // Generation stamps avoid clearing O(L * E) masks or building sets per call.
    std::vector<uint32_t> protect_stamp;
    std::vector<uint32_t> seen_hit_stamp;
    std::vector<uint32_t> seen_miss_stamp;
    uint32_t cur_gen;

    std::vector<int32_t> scratch_missing;
    std::vector<HeapItem> scratch_deferred;

    // Native replay (paged_replay.cc). `clock` counts the stages it has run.
    std::vector<int64_t> hold_until;    // [L * E] expected again up to this stage: evict others first
    std::vector<uint8_t> prefetched;    // [L * E] 1 = copied ahead and not used yet
    std::vector<int64_t> slot_batch;    // [C + 1] DMA batch that fills the slot, 0 = none
    int64_t clock;
    int64_t prefetches;
    int64_t prefetch_used;
    int64_t prefetch_late;
    int64_t prefetch_wasted;

    int64_t step_clock;
    int64_t hits;
    int64_t misses;
    int64_t evictions;
    int32_t occupied_count;
    int32_t pinned_count;
    uint64_t slot_version;

    PagedPoolHost(int32_t cap, int32_t layers, int32_t experts, double half_life)
        : capacity(cap),
          num_layers(layers),
          num_experts(experts),
          uses_per_half(half_life * cap),
          key_to_slot(static_cast<size_t>(layers) * experts, 0),
          slot_to_key(static_cast<size_t>(cap) + 1, -1),
          scores(static_cast<size_t>(layers) * experts, 0.0),
          last_touch(static_cast<size_t>(layers) * experts, 0),
          pinned(static_cast<size_t>(layers) * experts, 0),
          protect_stamp(static_cast<size_t>(layers) * experts, 0),
          seen_hit_stamp(static_cast<size_t>(layers) * experts, 0),
          seen_miss_stamp(static_cast<size_t>(layers) * experts, 0),
          cur_gen(1),
          hold_until(static_cast<size_t>(layers) * experts, 0),
          prefetched(static_cast<size_t>(layers) * experts, 0),
          slot_batch(static_cast<size_t>(cap) + 1, 0),
          clock(0),
          prefetches(0),
          prefetch_used(0),
          prefetch_late(0),
          prefetch_wasted(0),
          step_clock(0),
          hits(0),
          misses(0),
          evictions(0),
          occupied_count(0),
          pinned_count(0),
          slot_version(1) {
        free_slots.reserve(cap);
        for (int32_t s = cap; s >= 1; --s) {
            free_slots.push_back(s);
        }
        evict_heap.reserve(static_cast<size_t>(cap) * 4 + 64);
        scratch_missing.reserve(64);
        scratch_deferred.reserve(64);
    }

    void clear() {
        std::fill(key_to_slot.begin(), key_to_slot.end(), 0);
        std::fill(slot_to_key.begin(), slot_to_key.end(), -1);
        std::fill(scores.begin(), scores.end(), 0.0);
        std::fill(last_touch.begin(), last_touch.end(), 0);
        std::fill(pinned.begin(), pinned.end(), 0);
        free_slots.clear();
        for (int32_t s = capacity; s >= 1; --s) {
            free_slots.push_back(s);
        }
        evict_heap.clear();
        step_clock = 0;
        hits = 0;
        misses = 0;
        evictions = 0;
        occupied_count = 0;
        pinned_count = 0;
        slot_version += 1;
        prefetches = 0;
        prefetch_used = 0;
        prefetch_late = 0;
        prefetch_wasted = 0;
        forget_replay();
    }

    // The slots changed hands outside the native replay: nothing is expected or in flight.
    void forget_replay() {
        std::fill(hold_until.begin(), hold_until.end(), 0);
        std::fill(prefetched.begin(), prefetched.end(), 0);
        std::fill(slot_batch.begin(), slot_batch.end(), 0);
    }

    void compact_heap() {
        evict_heap.clear();
        for (int32_t slot = 1; slot <= capacity; ++slot) {
            int32_t k = slot_to_key[slot];
            if (k >= 0) {
                evict_heap.push_back({scores[k], last_touch[k], k});
            }
        }
        std::make_heap(evict_heap.begin(), evict_heap.end(), MinHeapGreater{});
    }

    // A score is how often an expert was used, with every use counting half as much after
    // `uses_per_half` more uses of any expert. All scores fade at the same rate, so the order they
    // give does not change with time: log2(score) + now is kept, which a later use of another
    // expert leaves as it is.
    void touch(int32_t key) {
        step_clock += 1;
        const double now = static_cast<double>(step_clock) / uses_per_half;
        const double old = scores[key];
        scores[key] = old > 0.0 ? now + log2(1.0 + exp2(old - now)) : now;
        last_touch[key] = step_clock;
        rank(key);
    }

    // Makes `key` a candidate for eviction under its present score.
    void rank(int32_t key) {
        evict_heap.push_back({scores[key], last_touch[key], key});
        std::push_heap(evict_heap.begin(), evict_heap.end(), MinHeapGreater{});
        const size_t limit = std::max<size_t>(64, static_cast<size_t>(capacity) * 4);
        if (evict_heap.size() > limit) {
            compact_heap();
        }
    }

    int32_t select_victim_slot(uint32_t gen) {
        return select_victim_slot([this, gen](int32_t k) { return protect_stamp[k] == gen; });
    }

    // A free slot, or the slot of the lowest ranked expert `keep` does not hold back; -1 if none.
    // With `candidate`, -1 also if every such expert ranks at least as high as that one.
    template <class Keep>
    int32_t select_victim_slot(
        Keep keep, int32_t candidate = -1, int32_t* evicted_key_out = nullptr
    ) {
        if (evicted_key_out != nullptr) {
            *evicted_key_out = -1;
        }
        if (!free_slots.empty()) {
            int32_t slot = free_slots.back();
            free_slots.pop_back();
            return slot;
        }
        int32_t victim_key = -1;
        bool refused = false;
        scratch_deferred.clear();
        MinHeapGreater comp{};
        while (!evict_heap.empty()) {
            std::pop_heap(evict_heap.begin(), evict_heap.end(), comp);
            HeapItem item = evict_heap.back();
            evict_heap.pop_back();
            int32_t k = item.key;
            if (key_to_slot[k] == 0) {
                continue;
            }
            if (scores[k] != item.score || last_touch[k] != item.touch) {
                continue;
            }
            if (pinned[k] != 0 || keep(k)) {
                scratch_deferred.push_back(item);
                continue;
            }
            if (candidate >= 0 && scores[candidate] <= item.score) {
                scratch_deferred.push_back(item);
                refused = true;
                break;
            }
            victim_key = k;
            break;
        }
        for (const HeapItem& item : scratch_deferred) {
            evict_heap.push_back(item);
            std::push_heap(evict_heap.begin(), evict_heap.end(), comp);
        }
        if (refused) {
            return -1;
        }
        if (victim_key < 0) {
            bool have_rank = false;
            double best_score = 0.0;
            int64_t best_touch = 0;
            for (int32_t s = 1; s <= capacity; ++s) {
                int32_t k = slot_to_key[s];
                if (k < 0 || pinned[k] != 0 || keep(k)) {
                    continue;
                }
                if (!have_rank || scores[k] < best_score ||
                    (scores[k] == best_score && last_touch[k] < best_touch)) {
                    have_rank = true;
                    best_score = scores[k];
                    best_touch = last_touch[k];
                    victim_key = k;
                }
            }
        }
        if (victim_key < 0) {
            return -1;
        }
        int32_t slot = key_to_slot[victim_key];
        key_to_slot[victim_key] = 0;
        slot_to_key[slot] = -1;
        occupied_count -= 1;
        evictions += 1;
        slot_version += 1;
        if (evicted_key_out != nullptr) {
            *evicted_key_out = victim_key;
        }
        if (prefetched[victim_key] != 0) {
            prefetched[victim_key] = 0;
            prefetch_wasted += 1;
        }
        return slot;
    }

    void place(int32_t key, int32_t slot) {
        key_to_slot[key] = slot;
        slot_to_key[slot] = key;
        occupied_count += 1;
        slot_version += 1;
    }

    uint32_t next_gen() {
        cur_gen += 1;
        if (cur_gen == 0) {
            std::fill(protect_stamp.begin(), protect_stamp.end(), 0);
            std::fill(seen_hit_stamp.begin(), seen_hit_stamp.end(), 0);
            std::fill(seen_miss_stamp.begin(), seen_miss_stamp.end(), 0);
            cur_gen = 1;
        }
        return cur_gen;
    }
};

}  // namespace ayaka
