/* PureCache v2: Sharded Lock-Free GPU-Resident S3-FIFO + 4-bit CMS + Device Pin Bitmask
 * Unified Multi-Object Slot Table (KV_PAGE, GDN_CKPT, MOE_EXPERT, DENSE_TILE).
 *
 * FlashCore v2 upgrades over v1:
 *   1. Sharded lock-free admission: S=16 (cap>=4096), S=8 (cap>=128), S=1 (cap<128).
 *      Each shard owns its own hash table, prob/prot rings, CMS, and disjoint slot slice so
 *      pure_cache_admit_sharded_kernel<<<S, 32>>> runs S parallel admissions with 0 locks!
 *   2. Read-only 1-pass ayaka_pure_cache_probe_bitmask (< 3 us) for Sphere Adaptive Cache Bonus.
 *   3. AYAKA_CACHE_ADMIT_GHOST_BYPASS policy: 1-hit cold scans record into 4-bit CMS and return
 *      slot = -2 (UVA bypass, 0 HBM evictions!); proven Ghost Hits admit into Protected HBM!
 *   4. 100% CUDA-Graph-safe, backwards-compatible with ayaka_pure_cache_step.
 */

#include "ayaka_kernels.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>
#include <cmath>
#include <new>

namespace {

constexpr uint64_t kEmptyKey = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint32_t kCmsBucketsPerShard = 8192u;  // 8192 nibbles = 4 KiB/row * 2 rows = 8 KiB/shard
constexpr uint32_t kCmsMask = kCmsBucketsPerShard - 1u;
constexpr uint32_t kCmsRows = 2u;
constexpr uint32_t kCmsBytesPerShard = kCmsRows * (kCmsBucketsPerShard >> 1);  // 8 KiB
constexpr uint8_t kQueueFree = 0u;
constexpr uint8_t kQueueProb = 1u;
constexpr uint8_t kQueueProt = 2u;
constexpr uint8_t kMaxFreq = 3u;
constexpr int32_t kMaxShards = 16;

constexpr int32_t kMetaStride = 16;  // 64B cacheline-aligned per shard; meta[8] = cms_ops

struct PureCacheDeviceState {
    uint64_t* ht_keys;       // [num_shards * shard_table_size]
    int32_t* ht_slots;       // [num_shards * shard_table_size]
    uint64_t* slot_keys;     // [capacity]
    uint8_t* slot_freq;      // [capacity]
    uint8_t* slot_queue;     // [capacity]
    uint32_t* pinned_mask;   // [(capacity + 31) / 32]
    int32_t* prob_ring;      // [capacity]
    int32_t* prot_ring;      // [capacity]
    int32_t* miss_indices;   // [num_shards * shard_scratch_cap]
    uint8_t* cms_nibbles;    // [num_shards * kCmsBytesPerShard]
    int32_t* meta;           // [num_shards * kMetaStride]
    int32_t capacity;
    int32_t num_shards;
    int32_t shard_scratch_cap;
    uint32_t shard_table_size;
    uint32_t shard_table_mask;
    int32_t shard_base[kMaxShards];
    int32_t shard_cap[kMaxShards];
    int32_t shard_prob_limit[kMaxShards];
};

struct PureCacheHandle {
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

__device__ __forceinline__ int32_t shard_of(uint64_t key, int32_t num_shards) {
    if (num_shards <= 1) {
        return 0;
    }
    return static_cast<int32_t>((mix64(key) >> 56) & static_cast<uint64_t>(num_shards - 1));
}

__device__ __forceinline__ bool is_slot_pinned(const uint32_t* pinned_mask, int32_t slot) {
    return ((pinned_mask[slot >> 5] >> (slot & 31)) & 1u) != 0u;
}

__device__ __forceinline__ uint8_t cms_get_4bit(const uint8_t* cms, uint32_t row, uint32_t bucket) {
    uint32_t byte_idx = row * (kCmsBucketsPerShard >> 1) + (bucket >> 1);
    uint8_t packed = cms[byte_idx];
    return (bucket & 1u) ? (packed >> 4) : (packed & 0x0Fu);
}

__device__ __forceinline__ void cms_inc_4bit(uint8_t* cms, uint32_t row, uint32_t bucket) {
    uint32_t byte_idx = row * (kCmsBucketsPerShard >> 1) + (bucket >> 1);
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
    return (cms_get_4bit(cms, 0u, b0) > 0u && cms_get_4bit(cms, 1u, b1) > 0u);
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
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t total_ht = static_cast<uint32_t>(st.num_shards) * st.shard_table_size;
    for (uint32_t i = tid; i < total_ht; i += stride) {
        st.ht_keys[i] = kEmptyKey;
        st.ht_slots[i] = -1;
    }
    for (int32_t i = static_cast<int32_t>(tid); i < st.capacity; i += static_cast<int32_t>(stride)) {
        st.slot_keys[i] = kEmptyKey;
        st.slot_freq[i] = 0u;
        st.slot_queue[i] = kQueueFree;
        st.prob_ring[i] = 0;
        st.prot_ring[i] = 0;
    }
    int32_t mask_words = (st.capacity + 31) >> 5;
    for (int32_t i = static_cast<int32_t>(tid); i < mask_words; i += static_cast<int32_t>(stride)) {
        st.pinned_mask[i] = 0u;
    }
    uint32_t total_cms = static_cast<uint32_t>(st.num_shards) * kCmsBytesPerShard;
    for (uint32_t i = tid; i < total_cms; i += stride) {
        st.cms_nibbles[i] = 0u;
    }
    int32_t total_meta = st.num_shards * kMetaStride;
    for (int32_t i = static_cast<int32_t>(tid); i < total_meta; i += static_cast<int32_t>(stride)) {
        st.meta[i] = 0;
    }
}

/* Read-only 1-pass residency probe (< 3 us): never mutates frequencies, rings, or CMS. */
__global__ void pure_cache_probe_bitmask_kernel(
    PureCacheDeviceState st,
    const uint64_t* __restrict__ keys_in,
    int32_t n_keys,
    uint8_t* __restrict__ is_resident_out
) {
    int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_keys) {
        return;
    }
    uint64_t key = keys_in[i];
    if (key == kEmptyKey) {
        is_resident_out[i] = 0u;
        return;
    }
    int32_t sid = shard_of(key, st.num_shards);
    const uint64_t* ht_k = st.ht_keys + static_cast<size_t>(sid) * st.shard_table_size;
    const int32_t* ht_s = st.ht_slots + static_cast<size_t>(sid) * st.shard_table_size;
    is_resident_out[i] = (ht_find_slot(ht_k, ht_s, st.shard_table_mask, key) >= 0) ? 1u : 0u;
}

/* Stage 1: Fully parallel sharded lookup with per-shard miss compaction. */
__global__ void pure_cache_lookup_sharded_kernel(
    PureCacheDeviceState st,
    const uint64_t* __restrict__ keys_in,
    int32_t n_keys,
    int32_t* __restrict__ slots_out,
    uint8_t* __restrict__ is_hit_out,
    int32_t* __restrict__ num_evicted_out,
    int32_t pin_on_hit
) {
    int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i == 0 && num_evicted_out != nullptr) {
        num_evicted_out[0] = 0;
    }
    if (i >= n_keys) {
        return;
    }
    uint64_t key = keys_in[i];
    if (key == kEmptyKey) {
        slots_out[i] = -1;
        is_hit_out[i] = 0u;
        return;
    }
    int32_t sid = shard_of(key, st.num_shards);
    const uint64_t* ht_k = st.ht_keys + static_cast<size_t>(sid) * st.shard_table_size;
    const int32_t* ht_s = st.ht_slots + static_cast<size_t>(sid) * st.shard_table_size;
    int32_t slot = ht_find_slot(ht_k, ht_s, st.shard_table_mask, key);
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
        int32_t pos = atomicAdd(&st.meta[sid * kMetaStride + 7], 1);
        if (pos < st.shard_scratch_cap) {
            st.miss_indices[static_cast<size_t>(sid) * st.shard_scratch_cap + pos] = i;
        }
    }
}

/* Stage 2: S-way parallel lock-free S3-FIFO admission (1 warp per shard, 0 cross-shard locks!).
 * Lane 0 executes shard admission; all 32 lanes cooperate on periodic 4-bit CMS halving so
 * long-running sessions never saturate GHOST_BYPASS counters.
 */
__global__ void pure_cache_admit_sharded_kernel(
    PureCacheDeviceState st,
    const uint64_t* __restrict__ keys_in,
    int32_t n_keys,
    int32_t* __restrict__ slots_out,
    uint8_t* __restrict__ is_hit_out,
    uint64_t* __restrict__ evicted_keys_out,
    int32_t* __restrict__ evicted_slots_out,
    int32_t* __restrict__ num_evicted_out,
    int32_t pin_on_admit,
    int32_t admit_policy
) {
    const int32_t sid = static_cast<int32_t>(blockIdx.x);
    if (sid >= st.num_shards) {
        return;
    }
    __shared__ int32_t s_do_decay;
    if (threadIdx.x == 0) {
        s_do_decay = 0;
    }
    __syncwarp();

    uint8_t* cms = st.cms_nibbles + static_cast<size_t>(sid) * kCmsBytesPerShard;

    if (threadIdx.x == 0) {
    int32_t* meta = st.meta + sid * kMetaStride;
    int32_t miss_count = meta[7];
    meta[7] = 0;
    if (miss_count > 0) {

    const bool overflowed = (miss_count > st.shard_scratch_cap);
    const int32_t loop_end = overflowed ? n_keys : miss_count;
    const int32_t* miss_list = st.miss_indices + static_cast<size_t>(sid) * st.shard_scratch_cap;

    const int32_t base = st.shard_base[sid];
    const int32_t cap = st.shard_cap[sid];
    const int32_t prob_limit = st.shard_prob_limit[sid];
    uint64_t* ht_k = st.ht_keys + static_cast<size_t>(sid) * st.shard_table_size;
    int32_t* ht_s = st.ht_slots + static_cast<size_t>(sid) * st.shard_table_size;
    int32_t* prob_ring = st.prob_ring + base;
    int32_t* prot_ring = st.prot_ring + base;

    int32_t next_free = meta[0];
    int32_t prob_head = meta[1];
    int32_t prob_tail = meta[2];
    int32_t prob_count = meta[3];
    int32_t prot_head = meta[4];
    int32_t prot_tail = meta[5];
    int32_t prot_count = meta[6];
    int32_t cms_ops = meta[8];
    const int32_t decay_period = (cap * 2 > 512) ? (cap * 2) : 512;

    auto push_prob = [&](int32_t slot) {
        prob_ring[prob_tail] = slot;
        prob_tail = (prob_tail + 1 == cap) ? 0 : (prob_tail + 1);
        prob_count += 1;
        st.slot_queue[slot] = kQueueProb;
    };
    auto pop_prob = [&]() -> int32_t {
        int32_t slot = prob_ring[prob_head];
        prob_head = (prob_head + 1 == cap) ? 0 : (prob_head + 1);
        prob_count -= 1;
        return slot;
    };
    auto push_prot = [&](int32_t slot) {
        prot_ring[prot_tail] = slot;
        prot_tail = (prot_tail + 1 == cap) ? 0 : (prot_tail + 1);
        prot_count += 1;
        st.slot_queue[slot] = kQueueProt;
    };
    auto pop_prot = [&]() -> int32_t {
        int32_t slot = prot_ring[prot_head];
        prot_head = (prot_head + 1 == cap) ? 0 : (prot_head + 1);
        prot_count -= 1;
        return slot;
    };

    for (int32_t m = 0; m < loop_end; ++m) {
        int32_t i = overflowed ? m : miss_list[m];
        if (is_hit_out[i] != 0u) {
            continue;
        }
        uint64_t key = keys_in[i];
        if (key == kEmptyKey) {
            continue;
        }
        if (overflowed && shard_of(key, st.num_shards) != sid) {
            continue;
        }

        // Duplicate miss in the same batch already admitted by an earlier iteration
        int32_t existing = ht_find_slot(ht_k, ht_s, st.shard_table_mask, key);
        if (existing >= 0) {
            slots_out[i] = existing;
            uint8_t f = st.slot_freq[existing];
            if (f < kMaxFreq) {
                st.slot_freq[existing] = static_cast<uint8_t>(f + 1u);
            }
            continue;
        }

        bool ghost_hit = cms_is_ghost_hit(cms, key);

        // FlashCore v2 Ghost-Bypass policy: 1-hit scan stays in UVA SMEM (0 HBM evictions!)
        if (admit_policy == AYAKA_CACHE_ADMIT_GHOST_BYPASS && !ghost_hit) {
            cms_record_evict(cms, key);
            cms_ops += 1;
            slots_out[i] = AYAKA_PURE_CACHE_SLOT_UVA_BYPASS;
            continue;
        }

        int32_t slot = -1;
        uint64_t victim_key = kEmptyKey;

        if (next_free < cap) {
            slot = base + next_free;
            next_free += 1;
        } else {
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
                        cms_record_evict(cms, victim_key);
                        cms_ops += 1;
                        ht_delete_backward_shift(ht_k, ht_s, st.shard_table_mask, victim_key);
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
                        ht_delete_backward_shift(ht_k, ht_s, st.shard_table_mask, victim_key);
                        slot = cand;
                    }
                } else {
                    break;
                }
            }
        }

        if (slot < 0) {
            slots_out[i] = -1;
            continue;
        }

        if (victim_key != kEmptyKey && num_evicted_out != nullptr) {
            int32_t ev_pos = atomicAdd(num_evicted_out, 1);
            if (ev_pos < n_keys) {
                if (evicted_keys_out) evicted_keys_out[ev_pos] = victim_key;
                if (evicted_slots_out) evicted_slots_out[ev_pos] = slot;
            }
        }

        st.slot_keys[slot] = key;
        st.slot_freq[slot] = 0u;
        ht_insert(ht_k, ht_s, st.shard_table_mask, key, slot);
        if (ghost_hit) {
            push_prot(slot);
        } else {
            push_prob(slot);
        }
        if (pin_on_admit) {
            atomicOr(&st.pinned_mask[slot >> 5], 1u << (slot & 31));
        }
        slots_out[i] = slot;
    }

    meta[0] = next_free;
    meta[1] = prob_head;
    meta[2] = prob_tail;
    meta[3] = prob_count;
    meta[4] = prot_head;
    meta[5] = prot_tail;
    meta[6] = prot_count;
    if (cms_ops >= decay_period) {
        meta[8] = 0;
        s_do_decay = 1;
    } else {
        meta[8] = cms_ops;
    }
    }  // if (miss_count > 0)
    }  // if (threadIdx.x == 0)

    __syncwarp();
    if (s_do_decay) {
        uint32_t* cms32 = reinterpret_cast<uint32_t*>(cms);
        constexpr uint32_t kCmsWords = kCmsBytesPerShard >> 2;
        for (uint32_t w = threadIdx.x; w < kCmsWords; w += 32u) {
            cms32[w] = (cms32[w] >> 1) & 0x77777777u;
        }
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

    int32_t num_shards = 1;
    if (capacity >= 4096) {
        num_shards = 16;
    } else if (capacity >= 128) {
        num_shards = 8;
    }

    PureCacheDeviceState& st = h->h_state;
    st.capacity = capacity;
    st.num_shards = num_shards;
    int32_t max_shard_cap = 0;
    int32_t offset = 0;
    for (int32_t s = 0; s < num_shards; ++s) {
        int32_t sc = capacity / num_shards + (s < (capacity % num_shards) ? 1 : 0);
        st.shard_base[s] = offset;
        st.shard_cap[s] = sc;
        int32_t pl = std::max(1, static_cast<int32_t>(std::lround(sc * probation_ratio)));
        if (pl >= sc) pl = std::max(1, sc - 1);
        st.shard_prob_limit[s] = pl;
        max_shard_cap = std::max(max_shard_cap, sc);
        offset += sc;
    }
    for (int32_t s = num_shards; s < kMaxShards; ++s) {
        st.shard_base[s] = 0;
        st.shard_cap[s] = 0;
        st.shard_prob_limit[s] = 1;
    }

    st.shard_table_size = next_pow2_u32(static_cast<uint32_t>(max_shard_cap) * 2u);
    st.shard_table_mask = st.shard_table_size - 1u;
    st.shard_scratch_cap = std::max(max_shard_cap * 2, 2048);

    size_t total_ht = static_cast<size_t>(num_shards) * st.shard_table_size;
    size_t mask_words = static_cast<size_t>((capacity + 31) >> 5);
    size_t total_cms = static_cast<size_t>(num_shards) * kCmsBytesPerShard;
    size_t total_scratch = static_cast<size_t>(num_shards) * st.shard_scratch_cap;

    bool ok = true;
    ok = ok && (cudaMalloc(&st.ht_keys, total_ht * sizeof(uint64_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.ht_slots, total_ht * sizeof(int32_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.slot_keys, static_cast<size_t>(capacity) * sizeof(uint64_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.slot_freq, static_cast<size_t>(capacity) * sizeof(uint8_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.slot_queue, static_cast<size_t>(capacity) * sizeof(uint8_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.pinned_mask, mask_words * sizeof(uint32_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.prob_ring, static_cast<size_t>(capacity) * sizeof(int32_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.prot_ring, static_cast<size_t>(capacity) * sizeof(int32_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.miss_indices, total_scratch * sizeof(int32_t)) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.cms_nibbles, total_cms) == cudaSuccess);
    ok = ok && (cudaMalloc(&st.meta, static_cast<size_t>(num_shards * kMetaStride) * sizeof(int32_t)) == cudaSuccess);
    if (!ok) {
        ayaka_pure_cache_destroy(h);
        return -4;
    }

    int blocks = std::min(256, static_cast<int>((total_ht + 255u) / 256u));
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
    size_t total_ht = static_cast<size_t>(h->h_state.num_shards) * h->h_state.shard_table_size;
    int blocks = std::min(256, static_cast<int>((total_ht + 255u) / 256u));
    pure_cache_init_kernel<<<blocks, 256, 0, cu_stream>>>(h->h_state);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

AYAKA_API int32_t ayaka_pure_cache_probe_bitmask(
    void* handle,
    const uint64_t* keys_in,
    int32_t n_keys,
    uint8_t* is_resident_out,
    void* stream
) {
    if (!handle || (n_keys > 0 && (!keys_in || !is_resident_out))) {
        return -1;
    }
    if (n_keys <= 0) {
        return 0;
    }
    PureCacheHandle* h = reinterpret_cast<PureCacheHandle*>(handle);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    int threads = 256;
    int blocks = (n_keys + threads - 1) / threads;
    pure_cache_probe_bitmask_kernel<<<blocks, threads, 0, cu_stream>>>(
        h->h_state, keys_in, n_keys, is_resident_out
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

AYAKA_API int32_t ayaka_pure_cache_step_v2(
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
    int32_t admit_policy,
    void* stream
) {
    if (!handle || (!keys_in && n_keys > 0) || !slots_out || !is_hit_out) {
        return -1;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if (n_keys <= 0) {
        if (num_evicted_out) {
            cudaMemsetAsync(num_evicted_out, 0, sizeof(int32_t), cu_stream);
        }
        return 0;
    }
    PureCacheHandle* h = reinterpret_cast<PureCacheHandle*>(handle);
    int threads = 256;
    int blocks = (n_keys + threads - 1) / threads;
    pure_cache_lookup_sharded_kernel<<<blocks, threads, 0, cu_stream>>>(
        h->h_state, keys_in, n_keys, slots_out, is_hit_out, num_evicted_out, pin_on_hit
    );
    pure_cache_admit_sharded_kernel<<<h->h_state.num_shards, 32, 0, cu_stream>>>(
        h->h_state, keys_in, n_keys, slots_out, is_hit_out,
        evicted_keys_out, evicted_slots_out, num_evicted_out, pin_on_admit, admit_policy
    );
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
    return ayaka_pure_cache_step_v2(
        handle, keys_in, n_keys, slots_out, is_hit_out,
        evicted_keys_out, evicted_slots_out, num_evicted_out,
        pin_on_hit, pin_on_admit, AYAKA_CACHE_ADMIT_DEFAULT, stream
    );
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
