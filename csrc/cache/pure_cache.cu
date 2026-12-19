/* PureCache: GPU-Resident S3-FIFO + 4-bit Count-Min Sketch + Device Pin Bitmask
 * Unified Multi-Object Slot Table (KV_PAGE, GDN_CKPT, MOE_EXPERT, DENSE_TILE).
 *
 * Inspired by MiniMax-AI/MFlashKV PureLRU (MIT License), extended to SM 80+ with:
 *   1. Scan-resistant S3-FIFO (10% Probation / 90% Protected rings) + 64 KiB 4-bit CMS ghost filter
 *   2. Atomic device pin bitmask (pinned slots for Sink/Window/Active-IO/Shared Experts never evicted)
 *   3. Backward-shift (Algorithm R) open-addressing hash table (0 tombstones, O(1) under infinite churn)
 *   4. 100% CUDA-Graph-safe (zero host allocations, zero host-device sync inside step)
 */

#include "ayaka_kernels.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>
#include <cmath>
#include <new>

namespace {

constexpr uint64_t kEmptyKey = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint32_t kCmsBuckets = 65536u;       // 65536 nibbles = 32 KiB per hash row
constexpr uint32_t kCmsMask = kCmsBuckets - 1u;
constexpr uint32_t kCmsRows = 2u;              // 2 * 32 KiB = 64 KiB total 4-bit CMS
constexpr uint8_t kQueueFree = 0u;
constexpr uint8_t kQueueProb = 1u;
constexpr uint8_t kQueueProt = 2u;
constexpr uint8_t kMaxFreq = 3u;

struct PureCacheDeviceState {
    uint64_t* ht_keys;       // [table_size]
    int32_t* ht_slots;       // [table_size]
    uint64_t* slot_keys;     // [capacity]
    uint8_t* slot_freq;      // [capacity]
    uint8_t* slot_queue;     // [capacity]
    uint32_t* pinned_mask;   // [(capacity + 31) / 32]
    int32_t* prob_ring;      // [capacity]
    int32_t* prot_ring;      // [capacity]
    int32_t* miss_indices;   // [max_batch_scratch] compacted miss indices from Stage 1
    uint8_t* cms_nibbles;    // [kCmsRows * (kCmsBuckets / 2)] = 64 KiB
    int32_t* meta;           // [0]=next_free, [1]=prob_head, [2]=prob_tail, [3]=prob_count,
                             // [4]=prot_head, [5]=prot_tail, [6]=prot_count, [7]=miss_count
    int32_t capacity;
    int32_t prob_limit;
    int32_t scratch_cap;
    uint32_t table_mask;
};

struct PureCacheHandle {
    PureCacheDeviceState* d_state;
    PureCacheDeviceState h_state;
    int32_t device_id;
};

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint64_t mix64_alt(uint64_t x) {
    x ^= 0xd6e8feb86659fd93ULL;
    x = (x ^ (x >> 32)) * 0xd6e8feb86659fd93ULL;
    x = (x ^ (x >> 32)) * 0xd6e8feb86659fd93ULL;
    return x ^ (x >> 32);
}

__device__ __forceinline__ bool is_slot_pinned(const uint32_t* pinned_mask, int32_t slot) {
    return ((pinned_mask[slot >> 5] >> (slot & 31)) & 1u) != 0u;
}

__device__ __forceinline__ uint8_t cms_get_4bit(const uint8_t* cms, uint32_t row, uint32_t bucket) {
    uint32_t byte_idx = row * (kCmsBuckets >> 1) + (bucket >> 1);
    uint8_t packed = cms[byte_idx];
    return (bucket & 1u) ? (packed >> 4) : (packed & 0x0Fu);
}

__device__ __forceinline__ void cms_inc_4bit(uint8_t* cms, uint32_t row, uint32_t bucket) {
    uint32_t byte_idx = row * (kCmsBuckets >> 1) + (bucket >> 1);
    uint8_t packed = cms[byte_idx];
    if (bucket & 1u) {
        uint8_t hi = packed >> 4;
        if (hi < 15u) {
            cms[byte_idx] = static_cast<uint8_t>((packed & 0x0Fu) | ((hi + 1u) << 4));
        }
    } else {
        uint8_t lo = packed & 0x0Fu;
        if (lo < 15u) {
            cms[byte_idx] = static_cast<uint8_t>((packed & 0xF0u) | (lo + 1u));
        }
    }
}

__device__ __forceinline__ bool cms_is_ghost_hit(const uint8_t* cms, uint64_t key) {
    uint32_t b0 = static_cast<uint32_t>(mix64(key)) & kCmsMask;
    uint32_t b1 = static_cast<uint32_t>(mix64_alt(key)) & kCmsMask;
    uint8_t c0 = cms_get_4bit(cms, 0u, b0);
    uint8_t c1 = cms_get_4bit(cms, 1u, b1);
    return (c0 > 0u && c1 > 0u);
}

__device__ __forceinline__ void cms_record_evict(uint8_t* cms, uint64_t key) {
    uint32_t b0 = static_cast<uint32_t>(mix64(key)) & kCmsMask;
    uint32_t b1 = static_cast<uint32_t>(mix64_alt(key)) & kCmsMask;
    cms_inc_4bit(cms, 0u, b0);
    cms_inc_4bit(cms, 1u, b1);
}

__device__ __forceinline__ int32_t ht_find_slot(
    const uint64_t* __restrict__ ht_keys,
    const int32_t* __restrict__ ht_slots,
    uint32_t mask,
    uint64_t key
) {
    uint32_t idx = static_cast<uint32_t>(mix64(key)) & mask;
    for (uint32_t step = 0; step <= mask; ++step) {
        uint64_t k = ht_keys[idx];
        if (k == key) {
            return ht_slots[idx];
        }
        if (k == kEmptyKey) {
            return -1;
        }
        idx = (idx + 1u) & mask;
    }
    return -1;
}

__device__ __forceinline__ void ht_insert(
    uint64_t* __restrict__ ht_keys,
    int32_t* __restrict__ ht_slots,
    uint32_t mask,
    uint64_t key,
    int32_t slot
) {
    uint32_t idx = static_cast<uint32_t>(mix64(key)) & mask;
    for (uint32_t step = 0; step <= mask; ++step) {
        uint64_t k = ht_keys[idx];
        if (k == kEmptyKey || k == key) {
            ht_keys[idx] = key;
            ht_slots[idx] = slot;
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

__device__ __forceinline__ void ht_delete_backward_shift(
    uint64_t* __restrict__ ht_keys,
    int32_t* __restrict__ ht_slots,
    uint32_t mask,
    uint64_t key
) {
    uint32_t idx = static_cast<uint32_t>(mix64(key)) & mask;
    uint32_t hole = mask + 1u;
    for (uint32_t step = 0; step <= mask; ++step) {
        uint64_t k = ht_keys[idx];
        if (k == key) {
            hole = idx;
            break;
        }
        if (k == kEmptyKey) {
            return;
        }
        idx = (idx + 1u) & mask;
    }
    if (hole > mask) {
        return;
    }
    uint32_t cur = (hole + 1u) & mask;
    while (ht_keys[cur] != kEmptyKey) {
        uint32_t home = static_cast<uint32_t>(mix64(ht_keys[cur])) & mask;
        bool cur_closer_to_home = ((cur - home) & mask) < ((cur - hole) & mask);
        if (!cur_closer_to_home) {
            ht_keys[hole] = ht_keys[cur];
            ht_slots[hole] = ht_slots[cur];
            hole = cur;
        }
        cur = (cur + 1u) & mask;
    }
    ht_keys[hole] = kEmptyKey;
    ht_slots[hole] = -1;
}

__global__ void pure_cache_init_kernel(PureCacheDeviceState st) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t table_size = st.table_mask + 1u;
    for (uint32_t i = tid; i < table_size; i += gridDim.x * blockDim.x) {
        st.ht_keys[i] = kEmptyKey;
        st.ht_slots[i] = -1;
    }
    for (int32_t i = static_cast<int32_t>(tid); i < st.capacity; i += static_cast<int32_t>(gridDim.x * blockDim.x)) {
        st.slot_keys[i] = kEmptyKey;
        st.slot_freq[i] = 0u;
        st.slot_queue[i] = kQueueFree;
        st.prob_ring[i] = 0;
        st.prot_ring[i] = 0;
    }
    int32_t mask_words = (st.capacity + 31) >> 5;
    for (int32_t i = static_cast<int32_t>(tid); i < mask_words; i += static_cast<int32_t>(gridDim.x * blockDim.x)) {
        st.pinned_mask[i] = 0u;
    }
    uint32_t cms_bytes = kCmsRows * (kCmsBuckets >> 1);
    for (uint32_t i = tid; i < cms_bytes; i += gridDim.x * blockDim.x) {
        st.cms_nibbles[i] = 0u;
    }
    if (tid == 0u) {
        for (int i = 0; i < 8; ++i) {
            st.meta[i] = 0;
        }
    }
}

/* Stage 1: Fully parallel lookup across all n_keys with warp-coalesced miss compaction.
 * Hits update saturating frequency (and optional pin bit) directly with zero serialization.
 */
__global__ void pure_cache_lookup_kernel(
    PureCacheDeviceState st,
    const uint64_t* __restrict__ keys_in,
    int32_t n_keys,
    int32_t* __restrict__ slots_out,
    uint8_t* __restrict__ is_hit_out,
    int32_t pin_on_hit
) {
    int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    bool is_miss = false;
    if (i < n_keys) {
        uint64_t key = keys_in[i];
        if (key == kEmptyKey) {
            slots_out[i] = -1;
            is_hit_out[i] = 0u;
        } else {
            int32_t slot = ht_find_slot(st.ht_keys, st.ht_slots, st.table_mask, key);
            if (slot >= 0) {
                slots_out[i] = slot;
                is_hit_out[i] = 1u;
                uint8_t f = st.slot_freq[slot];
                if (f < kMaxFreq) {
                    st.slot_freq[slot] = static_cast<uint8_t>(f + 1u);
                }
                if (pin_on_hit) {
                    atomicOr(&st.pinned_mask[slot >> 5], 1u << (slot & 31));
                }
            } else {
                slots_out[i] = -1;
                is_hit_out[i] = 0u;
                is_miss = true;
            }
        }
    }
    // Warp-aggregated atomic compaction of miss indices into st.miss_indices
    uint32_t miss_mask = __ballot_sync(0xFFFFFFFFu, is_miss);
    if (miss_mask != 0u) {
        int lane = threadIdx.x & 31;
        int leader = __ffs(miss_mask) - 1;
        int warp_misses = __popc(miss_mask);
        int base = 0;
        if (lane == leader) {
            base = atomicAdd(&st.meta[7], warp_misses);
        }
        base = __shfl_sync(0xFFFFFFFFu, base, leader);
        if (is_miss) {
            int offset = __popc(miss_mask & ((1u << lane) - 1u));
            int pos = base + offset;
            if (pos < st.scratch_cap) {
                st.miss_indices[pos] = i;
            }
        }
    }
}

/* Stage 2: S3-FIFO miss admission + pin-aware eviction + CMS ghost filter.
 * Scans ONLY compacted misses (0 work on 100% hit!).
 */
__global__ void pure_cache_admit_kernel(
    PureCacheDeviceState st,
    const uint64_t* __restrict__ keys_in,
    int32_t n_keys,
    int32_t* __restrict__ slots_out,
    uint8_t* __restrict__ is_hit_out,
    uint64_t* __restrict__ evicted_keys_out,
    int32_t* __restrict__ evicted_slots_out,
    int32_t* __restrict__ num_evicted_out,
    int32_t pin_on_admit
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    int32_t miss_count = st.meta[7];
    st.meta[7] = 0;
    if (miss_count <= 0) {
        if (num_evicted_out) {
            num_evicted_out[0] = 0;
        }
        return;
    }
    bool overflowed = (miss_count > st.scratch_cap);
    int32_t loop_end = overflowed ? n_keys : miss_count;

    int32_t cap = st.capacity;
    int32_t prob_limit = st.prob_limit;
    int32_t next_free = st.meta[0];
    int32_t prob_head = st.meta[1];
    int32_t prob_tail = st.meta[2];
    int32_t prob_count = st.meta[3];
    int32_t prot_head = st.meta[4];
    int32_t prot_tail = st.meta[5];
    int32_t prot_count = st.meta[6];
    int32_t num_evicted = 0;

    auto push_prob = [&](int32_t slot) {
        st.prob_ring[prob_tail] = slot;
        prob_tail = (prob_tail + 1 == cap) ? 0 : (prob_tail + 1);
        prob_count += 1;
        st.slot_queue[slot] = kQueueProb;
    };
    auto pop_prob = [&]() -> int32_t {
        int32_t slot = st.prob_ring[prob_head];
        prob_head = (prob_head + 1 == cap) ? 0 : (prob_head + 1);
        prob_count -= 1;
        return slot;
    };
    auto push_prot = [&](int32_t slot) {
        st.prot_ring[prot_tail] = slot;
        prot_tail = (prot_tail + 1 == cap) ? 0 : (prot_tail + 1);
        prot_count += 1;
        st.slot_queue[slot] = kQueueProt;
    };
    auto pop_prot = [&]() -> int32_t {
        int32_t slot = st.prot_ring[prot_head];
        prot_head = (prot_head + 1 == cap) ? 0 : (prot_head + 1);
        prot_count -= 1;
        return slot;
    };

    for (int32_t m = 0; m < loop_end; ++m) {
        int32_t i = overflowed ? m : st.miss_indices[m];
        if (is_hit_out[i] != 0u) {
            continue;
        }
        uint64_t key = keys_in[i];
        if (key == kEmptyKey) {
            continue;
        }
        // Check if an earlier miss in this same batch already admitted this key
        int32_t existing = ht_find_slot(st.ht_keys, st.ht_slots, st.table_mask, key);
        if (existing >= 0) {
            slots_out[i] = existing;
            uint8_t f = st.slot_freq[existing];
            if (f < kMaxFreq) {
                st.slot_freq[existing] = static_cast<uint8_t>(f + 1u);
            }
            continue;
        }

        int32_t slot = -1;
        uint64_t victim_key = kEmptyKey;

        if (next_free < cap) {
            slot = next_free;
            next_free += 1;
        } else {
            // S3-FIFO eviction loop bounded to guarantee termination even if all slots are pinned
            int32_t max_probes = cap * 4 + 16;
            for (int32_t tries = 0; tries < max_probes && slot < 0; ++tries) {
                bool try_prob = (prob_count > 0) && (prob_count >= prob_limit || prot_count == 0);
                if (try_prob) {
                    int32_t cand = pop_prob();
                    if (is_slot_pinned(st.pinned_mask, cand)) {
                        push_prob(cand);
                        continue;
                    }
                    uint8_t freq = st.slot_freq[cand];
                    if (freq > 0u) {
                        st.slot_freq[cand] = 0u;
                        push_prot(cand);
                    } else {
                        victim_key = st.slot_keys[cand];
                        cms_record_evict(st.cms_nibbles, victim_key);
                        ht_delete_backward_shift(st.ht_keys, st.ht_slots, st.table_mask, victim_key);
                        slot = cand;
                    }
                } else if (prot_count > 0) {
                    int32_t cand = pop_prot();
                    if (is_slot_pinned(st.pinned_mask, cand)) {
                        push_prot(cand);
                        continue;
                    }
                    uint8_t freq = st.slot_freq[cand];
                    if (freq > 0u) {
                        st.slot_freq[cand] = static_cast<uint8_t>(freq - 1u);
                        push_prot(cand);
                    } else {
                        victim_key = st.slot_keys[cand];
                        ht_delete_backward_shift(st.ht_keys, st.ht_slots, st.table_mask, victim_key);
                        slot = cand;
                    }
                } else {
                    break;
                }
            }
        }

        if (slot < 0) {
            // All slots are pinned; caller observes slot == -1 for overflow handling
            slots_out[i] = -1;
            continue;
        }

        if (victim_key != kEmptyKey) {
            if (evicted_keys_out) {
                evicted_keys_out[num_evicted] = victim_key;
            }
            if (evicted_slots_out) {
                evicted_slots_out[num_evicted] = slot;
            }
            num_evicted += 1;
        }

        bool ghost_hit = cms_is_ghost_hit(st.cms_nibbles, key);
        st.slot_keys[slot] = key;
        st.slot_freq[slot] = 0u;
        ht_insert(st.ht_keys, st.ht_slots, st.table_mask, key, slot);
        if (ghost_hit) {
            push_prot(slot);
        } else {
            push_prob(slot);
        }
        if (pin_on_admit) {
            st.pinned_mask[slot >> 5] |= (1u << (slot & 31));
        }
        slots_out[i] = slot;
    }

    st.meta[0] = next_free;
    st.meta[1] = prob_head;
    st.meta[2] = prob_tail;
    st.meta[3] = prob_count;
    st.meta[4] = prot_head;
    st.meta[5] = prot_tail;
    st.meta[6] = prot_count;
    if (num_evicted_out) {
        num_evicted_out[0] = num_evicted;
    }
}

__global__ void pure_cache_set_pin_kernel(
    PureCacheDeviceState st,
    const int32_t* __restrict__ slots,
    int32_t n_slots,
    int32_t pin_val
) {
    int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_slots) {
        return;
    }
    int32_t slot = slots[i];
    if (slot < 0 || slot >= st.capacity) {
        return;
    }
    uint32_t bit = 1u << (slot & 31);
    if (pin_val) {
        atomicOr(&st.pinned_mask[slot >> 5], bit);
    } else {
        atomicAnd(&st.pinned_mask[slot >> 5], ~bit);
    }
}

uint32_t next_pow2_u32(uint32_t v) {
    if (v <= 1u) return 2u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_pure_cache_create(
    int32_t capacity,
    float probation_ratio,
    void** handle_out
) {
    if (!handle_out || capacity < 2) {
        return -1;
    }
    if (probation_ratio <= 0.0f || probation_ratio >= 1.0f) {
        probation_ratio = 0.10f;
    }
    int device_id = 0;
    if (cudaGetDevice(&device_id) != cudaSuccess) {
        return -2;
    }
    PureCacheHandle* h = new (std::nothrow) PureCacheHandle{};
    if (!h) {
        return -3;
    }
    h->device_id = device_id;
    uint32_t table_size = next_pow2_u32(static_cast<uint32_t>(capacity) * 2u);
    int32_t prob_limit = std::max(1, static_cast<int32_t>(std::lround(capacity * probation_ratio)));
    if (prob_limit >= capacity) {
        prob_limit = capacity - 1;
    }
    PureCacheDeviceState& st = h->h_state;
    st.capacity = capacity;
    st.prob_limit = prob_limit;
    st.scratch_cap = std::max(capacity, 16384);
    st.table_mask = table_size - 1u;

    int32_t mask_words = (capacity + 31) >> 5;
    size_t cms_bytes = static_cast<size_t>(kCmsRows) * (kCmsBuckets >> 1);

    bool ok = true;
    ok = ok && (cudaMalloc(&st.ht_keys, static_cast<size_t>(table_size) * sizeof(uint64_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.ht_slots, static_cast<size_t>(table_size) * sizeof(int32_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.slot_keys, static_cast<size_t>(capacity) * sizeof(uint64_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.slot_freq, static_cast<size_t>(capacity) * sizeof(uint8_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.slot_queue, static_cast<size_t>(capacity) * sizeof(uint8_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.pinned_mask, static_cast<size_t>(mask_words) * sizeof(uint32_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.prob_ring, static_cast<size_t>(capacity) * sizeof(int32_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.prot_ring, static_cast<size_t>(capacity) * sizeof(int32_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.miss_indices, static_cast<size_t>(st.scratch_cap) * sizeof(int32_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.cms_nibbles, cms_bytes) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.meta, 8u * sizeof(int32_t)) == cudaSuccess);
    if (!ok) {
        ayaka_pure_cache_destroy(h);
        return -4;
    }

    int blocks = std::min(256, static_cast<int>((table_size + 255u) / 256u));
    pure_cache_init_kernel<<<blocks, 256>>>(st);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        ayaka_pure_cache_destroy(h);
        return -5;
    }
    *handle_out = h;
    return 0;
}

AYAKA_API int32_t ayaka_pure_cache_destroy(void* handle) {
    if (!handle) {
        return 0;
    }
    PureCacheHandle* h = reinterpret_cast<PureCacheHandle*>(handle);
    PureCacheDeviceState& st = h->h_state;
    if (st.ht_keys) cudaFree(st.ht_keys);
    if (st.ht_slots) cudaFree(st.ht_slots);
    if (st.slot_keys) cudaFree(st.slot_keys);
    if (st.slot_freq) cudaFree(st.slot_freq);
    if (st.slot_queue) cudaFree(st.slot_queue);
    if (st.pinned_mask) cudaFree(st.pinned_mask);
    if (st.prob_ring) cudaFree(st.prob_ring);
    if (st.prot_ring) cudaFree(st.prot_ring);
    if (st.miss_indices) cudaFree(st.miss_indices);
    if (st.cms_nibbles) cudaFree(st.cms_nibbles);
    if (st.meta) cudaFree(st.meta);
    delete h;
    return 0;
}

AYAKA_API int32_t ayaka_pure_cache_reset(void* handle, void* stream) {
    if (!handle) {
        return -1;
    }
    PureCacheHandle* h = reinterpret_cast<PureCacheHandle*>(handle);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    uint32_t table_size = h->h_state.table_mask + 1u;
    int blocks = std::min(256, static_cast<int>((table_size + 255u) / 256u));
    pure_cache_init_kernel<<<blocks, 256, 0, cu_stream>>>(h->h_state);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

AYAKA_API int32_t ayaka_pure_cache_step(
    void* handle,
    const uint64_t* keys_in,
    int32_t n_keys,
    int32_t* slots_out,
    uint8_t* is_hit_out,
    uint64_t* evicted_keys_out,
    int32_t* evicted_slots_out,
    int32_t* num_evicted_out,
    int32_t pin_on_hit,
    int32_t pin_on_admit,
    void* stream
) {
    if (!handle || (!keys_in && n_keys > 0) || !slots_out || !is_hit_out) {
        return -1;
    }
    if (n_keys <= 0) {
        if (num_evicted_out) {
            cudaMemsetAsync(num_evicted_out, 0, sizeof(int32_t), reinterpret_cast<cudaStream_t>(stream));
        }
        return 0;
    }
    PureCacheHandle* h = reinterpret_cast<PureCacheHandle*>(handle);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    int threads = 256;
    int blocks = (n_keys + threads - 1) / threads;
    pure_cache_lookup_kernel<<<blocks, threads, 0, cu_stream>>>(
        h->h_state, keys_in, n_keys, slots_out, is_hit_out, pin_on_hit
    );
    pure_cache_admit_kernel<<<1, 32, 0, cu_stream>>>(
        h->h_state, keys_in, n_keys, slots_out, is_hit_out,
        evicted_keys_out, evicted_slots_out, num_evicted_out, pin_on_admit
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

AYAKA_API int32_t ayaka_pure_cache_set_pin(
    void* handle,
    const int32_t* slots,
    int32_t n_slots,
    int32_t pin_val,
    void* stream
) {
    if (!handle || (n_slots > 0 && !slots)) {
        return -1;
    }
    if (n_slots <= 0) {
        return 0;
    }
    PureCacheHandle* h = reinterpret_cast<PureCacheHandle*>(handle);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    int threads = 256;
    int blocks = (n_slots + threads - 1) / threads;
    pure_cache_set_pin_kernel<<<blocks, threads, 0, cu_stream>>>(
        h->h_state, slots, n_slots, pin_val
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

}  // extern "C"
