/*
 * Ayaka Wave 2A — Single-slab batch DMA copies & C++ PagedExpertPool slot controller.
 *
 * Replaces Python per-expert heapq/dict/set loops and 4-tensor copy_() overhead during
 * prefill and SplitGraph decode with one contiguous cudaMemcpyAsync per missing expert.
 */

#include <cuda_runtime.h>
#include <stdint.h>

#include <algorithm>

#include "ayaka_kernels.h"
#include "paged_pool_host.h"

using ayaka::PagedPoolHost;

extern "C" {

AYAKA_API void* ayaka_alloc_pinned_host(uint64_t nbytes) {
    if (nbytes == 0) {
        return nullptr;
    }
    void* ptr = nullptr;
    cudaError_t err = cudaHostAlloc(&ptr, static_cast<size_t>(nbytes), cudaHostAllocDefault);
    if (err != cudaSuccess) {
        return nullptr;
    }
    return ptr;
}

AYAKA_API void ayaka_free_pinned_host(void* ptr) {
    if (ptr != nullptr) {
        cudaFreeHost(ptr);
    }
}

AYAKA_API int32_t ayaka_batch_copy_slabs(
    void* dst_slab_base,
    const void* src_slab_base,
    const int32_t* dst_slots,
    const int32_t* src_eids,
    int32_t count,
    int64_t slab_bytes,
    void* stream
) {
    if (count <= 0) {
        return 0;
    }
    if (!dst_slab_base || !src_slab_base || !dst_slots || !src_eids || slab_bytes <= 0) {
        return -1;
    }
    auto* dst_bytes = reinterpret_cast<char*>(dst_slab_base);
    const auto* src_bytes = reinterpret_cast<const char*>(src_slab_base);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    for (int32_t i = 0; i < count; ++i) {
        const int64_t s = static_cast<int64_t>(dst_slots[i]);
        const int64_t e = static_cast<int64_t>(src_eids[i]);
        if (s < 0 || e < 0) {
            return -2;
        }
        cudaError_t err = cudaMemcpyAsync(
            dst_bytes + s * slab_bytes,
            src_bytes + e * slab_bytes,
            static_cast<size_t>(slab_bytes),
            cudaMemcpyHostToDevice,
            cu_stream
        );
        if (err != cudaSuccess) {
            return -3;
        }
    }
    return 0;
}

AYAKA_API void* ayaka_paged_pool_create(
    int32_t capacity,
    int32_t num_layers,
    int32_t num_experts,
    float half_life
) {
    if (capacity <= 0 || num_layers <= 0 || num_experts <= 0 || !(half_life > 0.0f)) {
        return nullptr;
    }
    return new PagedPoolHost(capacity, num_layers, num_experts, static_cast<double>(half_life));
}

AYAKA_API void ayaka_paged_pool_destroy(void* handle) {
    delete reinterpret_cast<PagedPoolHost*>(handle);
}

AYAKA_API void ayaka_paged_pool_clear(void* handle) {
    if (handle != nullptr) {
        reinterpret_cast<PagedPoolHost*>(handle)->clear();
    }
}

AYAKA_API int32_t ayaka_paged_pool_push_state(
    void* handle,
    const int32_t* key_to_slot,
    const double* scores,
    const int64_t* last_touch,
    const uint8_t* pinned,
    int64_t step_clock,
    int64_t hits,
    int64_t misses,
    int64_t evictions
) {
    if (!handle || !key_to_slot || !scores || !last_touch || !pinned) {
        return -1;
    }
    auto* pool = reinterpret_cast<PagedPoolHost*>(handle);
    const size_t total = static_cast<size_t>(pool->num_layers) * pool->num_experts;
    std::copy(key_to_slot, key_to_slot + total, pool->key_to_slot.begin());
    std::copy(scores, scores + total, pool->scores.begin());
    std::copy(last_touch, last_touch + total, pool->last_touch.begin());
    std::copy(pinned, pinned + total, pool->pinned.begin());

    std::fill(pool->slot_to_key.begin(), pool->slot_to_key.end(), -1);
    int32_t occ = 0;
    int32_t pin_cnt = 0;
    for (size_t k = 0; k < total; ++k) {
        if (pool->pinned[k] != 0) {
            pin_cnt += 1;
        }
        int32_t s = pool->key_to_slot[k];
        if (s > 0 && s <= pool->capacity) {
            pool->slot_to_key[s] = static_cast<int32_t>(k);
            occ += 1;
        }
    }
    pool->free_slots.clear();
    for (int32_t s = pool->capacity; s >= 1; --s) {
        if (pool->slot_to_key[s] < 0) {
            pool->free_slots.push_back(s);
        }
    }
    pool->step_clock = step_clock;
    pool->hits = hits;
    pool->misses = misses;
    pool->evictions = evictions;
    pool->occupied_count = occ;
    pool->pinned_count = pin_cnt;
    pool->slot_version += 1;
    pool->forget_replay();
    pool->compact_heap();
    return 0;
}

AYAKA_API int32_t ayaka_paged_pool_pull_state(
    void* handle,
    int32_t* key_to_slot,
    double* scores,
    int64_t* last_touch,
    int64_t* step_clock_out,
    int64_t* hits_out,
    int64_t* misses_out,
    int64_t* evictions_out
) {
    if (!handle || !key_to_slot || !scores || !last_touch) {
        return -1;
    }
    const auto* pool = reinterpret_cast<const PagedPoolHost*>(handle);
    const size_t total = static_cast<size_t>(pool->num_layers) * pool->num_experts;
    std::copy(pool->key_to_slot.begin(), pool->key_to_slot.end(), key_to_slot);
    std::copy(pool->scores.begin(), pool->scores.end(), scores);
    std::copy(pool->last_touch.begin(), pool->last_touch.end(), last_touch);
    if (step_clock_out) {
        *step_clock_out = pool->step_clock;
    }
    if (hits_out) {
        *hits_out = pool->hits;
    }
    if (misses_out) {
        *misses_out = pool->misses;
    }
    if (evictions_out) {
        *evictions_out = pool->evictions;
    }
    return 0;
}

AYAKA_API int32_t ayaka_paged_pool_get_counters(
    void* handle,
    int32_t* occupied_out,
    int32_t* pinned_out,
    int64_t* hits_out,
    int64_t* misses_out,
    int64_t* evictions_out
) {
    if (!handle) {
        return -1;
    }
    const auto* pool = reinterpret_cast<const PagedPoolHost*>(handle);
    if (occupied_out) {
        *occupied_out = pool->occupied_count;
    }
    if (pinned_out) {
        *pinned_out = pool->pinned_count;
    }
    if (hits_out) {
        *hits_out = pool->hits;
    }
    if (misses_out) {
        *misses_out = pool->misses;
    }
    if (evictions_out) {
        *evictions_out = pool->evictions;
    }
    return 0;
}

AYAKA_API int32_t ayaka_paged_pool_assign_and_copy(
    void* handle,
    int32_t layer_idx,
    const int32_t* routed_ids,
    int32_t active,
    int32_t* chosen_slots_out,
    void* dst_slab_base,
    const void* src_slab_base,
    int64_t slab_bytes,
    void* stream
) {
    if (!handle || !dst_slab_base || !src_slab_base || slab_bytes <= 0) {
        return -1;
    }
    if (active <= 0) {
        return 0;
    }
    if (!routed_ids || !chosen_slots_out) {
        return -1;
    }
    auto* pool = reinterpret_cast<PagedPoolHost*>(handle);
    if (layer_idx < 0 || layer_idx >= pool->num_layers) {
        return -1;
    }
    const int32_t num_experts = pool->num_experts;
    const int32_t layer_base = layer_idx * num_experts;
    const uint32_t gen = pool->next_gen();
    pool->scratch_missing.clear();

    // Protect all active keys + deduplicate hits and misses in dict.fromkeys order.
    int32_t protect_unpinned = 0;
    for (int32_t r = 0; r < active; ++r) {
        const int32_t e = routed_ids[r];
        if (e < 0 || e >= num_experts) {
            return -2;
        }
        const int32_t key = layer_base + e;
        if (pool->protect_stamp[key] != gen) {
            pool->protect_stamp[key] = gen;
            if (pool->pinned[key] == 0) {
                protect_unpinned += 1;
            }
        }
        if (pool->key_to_slot[key] != 0) {
            if (pool->seen_hit_stamp[key] != gen) {
                pool->seen_hit_stamp[key] = gen;
                pool->hits += 1;
                pool->touch(key);
            }
        } else if (pool->seen_miss_stamp[key] != gen) {
            pool->seen_miss_stamp[key] = gen;
            pool->scratch_missing.push_back(e);
        }
    }
    if (protect_unpinned + pool->pinned_count > pool->capacity) {
        return -3;
    }

    auto* dst_bytes = reinterpret_cast<char*>(dst_slab_base);
    const auto* src_bytes = reinterpret_cast<const char*>(src_slab_base);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    for (int32_t e : pool->scratch_missing) {
        const int32_t key = layer_base + e;
        const int32_t slot = pool->select_victim_slot(gen);
        if (slot <= 0) {
            return -3;
        }
        cudaError_t err = cudaMemcpyAsync(
            dst_bytes + static_cast<int64_t>(slot) * slab_bytes,
            src_bytes + static_cast<int64_t>(e) * slab_bytes,
            static_cast<size_t>(slab_bytes),
            cudaMemcpyHostToDevice,
            cu_stream
        );
        if (err != cudaSuccess) {
            // Put freed slot back cleanly so pool state stays consistent.
            pool->free_slots.push_back(slot);
            return -4;
        }
        pool->place(key, slot);
        pool->touch(key);
        pool->misses += 1;
    }

    for (int32_t r = 0; r < active; ++r) {
        chosen_slots_out[r] = pool->key_to_slot[layer_base + routed_ids[r]];
    }
    return 0;
}

}  // extern "C"
