/*
 * Vocab-Tiled Head Merge Kernels (Regime 3: Zero-[B, V]-HBM exact argmax & top_k <= 64).
 *
 * Processes [batch, tile_vocab] logit tiles straight out of L2 cache (e.g. V_tile = 16,384 -> 16 MiB
 * at B = 512 BF16, fitting inside L4's 48 MiB L2!), merging them into running [batch] or [batch, k]
 * canonical uint64 keys (val desc, vocab_id asc) with exact dtype rounding, optional logit_softcap,
 * and optional llguidance token_bitmask. 100% CUDA-Graph-safe, 0 host sync.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

namespace {

constexpr int32_t kThreads = 256;
constexpr int32_t kWarps = kThreads / 32;
constexpr int32_t kSmemCap = 1024;

__device__ __forceinline__ int32_t ordered(float value) {
    const int32_t bits = value == 0.0f ? 0 : __float_as_int(value);
    return bits >= 0 ? bits : static_cast<int32_t>(bits ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float from_ordered(int32_t key) {
    return __int_as_float(key >= 0 ? key : static_cast<int32_t>(key ^ 0x7FFFFFFF));
}

__device__ __forceinline__ float apply_softcap(float z, float softcap) {
    if (!(softcap > 0.0f)) return z;
    const double c = static_cast<double>(softcap);
    return static_cast<float>(tanh(static_cast<double>(z) / c) * c);
}

__device__ __forceinline__ uint64_t make_canon_key(float val, int32_t id) {
    const uint32_t high = static_cast<uint32_t>(ordered(val)) ^ 0x80000000u;
    return (static_cast<uint64_t>(high) << 32) | static_cast<uint32_t>(~id);
}

__device__ __forceinline__ float key_to_val(uint64_t key) {
    const uint32_t high = static_cast<uint32_t>(key >> 32) ^ 0x80000000u;
    return from_ordered(static_cast<int32_t>(high));
}

__device__ __forceinline__ int32_t key_to_id(uint64_t key) {
    return static_cast<int32_t>(~static_cast<uint32_t>(key));
}

__device__ __forceinline__ bool is_token_allowed(const uint32_t* mask_row, int32_t id) {
    return (mask_row == nullptr) || (((mask_row[id >> 5] >> (id & 31)) & 1u) != 0u);
}

__device__ __forceinline__ void bitonic_sort_u64_desc(uint64_t* keys, int32_t n) {
    if (n <= 1) return;
    int32_t pow2 = 1;
    while (pow2 < n) pow2 <<= 1;
    for (int32_t i = static_cast<int32_t>(threadIdx.x) + n; i < pow2; i += kThreads) {
        keys[i] = 0ULL;
    }
    __syncthreads();
    for (int32_t k = 2; k <= pow2; k <<= 1) {
        for (int32_t j_shift = 31 - __clz(k >> 1); j_shift >= 0; --j_shift) {
            const int32_t j = 1 << j_shift;
            const int32_t j_mask = j - 1;
            for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < (pow2 >> 1); idx += kThreads) {
                const int32_t blk = idx >> j_shift;
                const int32_t off = idx & j_mask;
                const int32_t i = (blk << (j_shift + 1)) | off;
                const int32_t ixj = i | j;
                const bool asc = (i & k) != 0;
                const uint64_t a = keys[i];
                const uint64_t b = keys[ixj];
                if (asc ? (a > b) : (a < b)) {
                    keys[i] = b;
                    keys[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void vocab_tiled_merge_argmax_kernel(
    const void* __restrict__ tile_logits,
    const uint32_t* __restrict__ token_bitmask,
    int32_t mask_words,
    uint64_t* __restrict__ running_keys,
    int64_t* __restrict__ out_ids,
    int32_t tile_vocab,
    int32_t vocab_offset,
    int32_t dtype_code,
    float logit_softcap,
    int32_t is_last_tile
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    __shared__ uint64_t s_warp[kWarps];

    const uint32_t* mask_b =
        token_bitmask ? (token_bitmask + static_cast<int64_t>(b) * mask_words) : nullptr;
    const int64_t elem_bytes = (dtype_code == AYAKA_DTYPE_FP32) ? 4 : 2;
    const void* row_ptr =
        reinterpret_cast<const uint8_t*>(tile_logits) + static_cast<int64_t>(b) * tile_vocab * elem_bytes;

    uint64_t best = (tid == 0 && vocab_offset > 0) ? running_keys[b] : 0ULL;

    for (int32_t c = tid; c < tile_vocab; c += kThreads) {
        const int32_t gid = vocab_offset + c;
        if (!is_token_allowed(mask_b, gid)) continue;
        const float raw = ayaka::load_as_f32(row_ptr, c, dtype_code);
        const float val = apply_softcap(raw, logit_softcap);
        if (val == val) {
            const uint64_t key = make_canon_key(val, gid);
            if (key > best) best = key;
        }
    }

    #pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        const uint64_t other = __shfl_down_sync(0xFFFFFFFFu, best, off);
        if (other > best) best = other;
    }
    if (lane == 0) s_warp[warp] = best;
    __syncthreads();

    if (tid == 0) {
        uint64_t gbest = s_warp[0];
        #pragma unroll
        for (int32_t w = 1; w < kWarps; ++w) {
            if (s_warp[w] > gbest) gbest = s_warp[w];
        }
        running_keys[b] = gbest;
        if (is_last_tile != 0 && out_ids != nullptr) {
            out_ids[b] = (gbest == 0ULL) ? 0 : static_cast<int64_t>(key_to_id(gbest));
        }
    }
}

__global__ void vocab_tiled_merge_topk_kernel(
    const void* __restrict__ tile_logits,
    const uint32_t* __restrict__ token_bitmask,
    int32_t mask_words,
    uint64_t* __restrict__ running_keys,
    int64_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int32_t tile_vocab,
    int32_t vocab_offset,
    int32_t total_vocab,
    int32_t top_k,
    int32_t dtype_code,
    float logit_softcap,
    int32_t is_last_tile
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    __shared__ uint64_t s_best[AYAKA_PRUNED_HEAD_MAX_TOPK];
    __shared__ uint64_t s_buf[kSmemCap];
    __shared__ int32_t s_cnt;
    __shared__ uint64_t s_thresh;

    uint64_t* rk_b = running_keys + static_cast<int64_t>(b) * top_k;
    if (tid < top_k) {
        s_best[tid] = (vocab_offset > 0) ? rk_b[tid] : 0ULL;
    }
    __syncthreads();
    if (tid == 0) {
        s_thresh = s_best[top_k - 1];
        s_cnt = 0;
    }
    __syncthreads();

    const uint32_t* mask_b =
        token_bitmask ? (token_bitmask + static_cast<int64_t>(b) * mask_words) : nullptr;
    const int64_t elem_bytes = (dtype_code == AYAKA_DTYPE_FP32) ? 4 : 2;
    const void* row_ptr =
        reinterpret_cast<const uint8_t*>(tile_logits) + static_cast<int64_t>(b) * tile_vocab * elem_bytes;

    // Stream tile in chunks so s_buf never overflows even on flat/all-equal tiles!
    // Each chunk evaluates 512 elements (<= 512 candidates + 64 running <= 576 < kSmemCap).
    constexpr int32_t kChunk = 512;
    for (int32_t c0 = 0; c0 < tile_vocab; c0 += kChunk) {
        const uint64_t thresh = s_thresh;
        if (tid == 0) s_cnt = 0;
        __syncthreads();

        const int32_t c_end = min(tile_vocab, c0 + kChunk);
        for (int32_t c = c0 + tid; c < c_end; c += kThreads) {
            const int32_t gid = vocab_offset + c;
            if (!is_token_allowed(mask_b, gid)) continue;
            const float raw = ayaka::load_as_f32(row_ptr, c, dtype_code);
            const float val = apply_softcap(raw, logit_softcap);
            if (val == val) {
                const uint64_t key = make_canon_key(val, gid);
                if (key > thresh) {
                    const int32_t pos = atomicAdd(&s_cnt, 1);
                    s_buf[pos] = key;
                }
            }
        }
        __syncthreads();

        const int32_t n_new = s_cnt;
        if (n_new > 0) {
            if (tid < top_k) {
                s_buf[n_new + tid] = s_best[tid];
            }
            __syncthreads();
            bitonic_sort_u64_desc(s_buf, n_new + top_k);
            if (tid < top_k) {
                s_best[tid] = s_buf[tid];
            }
            __syncthreads();
            if (tid == 0) {
                s_thresh = s_best[top_k - 1];
            }
            __syncthreads();
        }
    }

    if (tid < top_k) {
        rk_b[tid] = s_best[tid];
    }
    if (is_last_tile != 0 && tid < top_k) {
        int64_t* ids_b = out_ids + static_cast<int64_t>(b) * top_k;
        float* vals_b = out_vals ? (out_vals + static_cast<int64_t>(b) * top_k) : nullptr;
        const bool any_valid = (s_best[0] != 0ULL);
        const uint64_t k = s_best[tid];
        if (k != 0ULL) {
            ids_b[tid] = static_cast<int64_t>(key_to_id(k));
            if (vals_b) vals_b[tid] = key_to_val(k);
        } else {
            ids_b[tid] = static_cast<int64_t>(tid < total_vocab ? tid : 0);
            if (vals_b) vals_b[tid] = any_valid ? -INFINITY : NAN;
        }
    }
}

}  // namespace

extern "C" AYAKA_API int32_t ayaka_vocab_tiled_merge_argmax(
    const void* tile_logits,
    const uint32_t* token_bitmask,
    uint64_t* running_keys,
    int64_t* out_ids,
    int32_t batch,
    int32_t tile_vocab,
    int32_t vocab_offset,
    int32_t total_vocab,
    int32_t dtype_code,
    float logit_softcap,
    int32_t is_last_tile,
    void* stream
) {
    if (!tile_logits || !running_keys || batch <= 0 || tile_vocab <= 0 ||
        vocab_offset < 0 || vocab_offset + tile_vocab > total_vocab ||
        dtype_code < 0 || dtype_code > AYAKA_DTYPE_FP32 ||
        (is_last_tile != 0 && !out_ids)) {
        return -1;
    }
    const int32_t mask_words = (total_vocab + 31) / 32;
    const auto on = reinterpret_cast<cudaStream_t>(stream);
    vocab_tiled_merge_argmax_kernel<<<batch, kThreads, 0, on>>>(
        tile_logits, token_bitmask, mask_words, running_keys, out_ids,
        tile_vocab, vocab_offset, dtype_code, logit_softcap, is_last_tile
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

extern "C" AYAKA_API int32_t ayaka_vocab_tiled_merge_topk(
    const void* tile_logits,
    const uint32_t* token_bitmask,
    uint64_t* running_keys,
    int64_t* out_ids,
    float* out_vals,
    int32_t batch,
    int32_t tile_vocab,
    int32_t vocab_offset,
    int32_t total_vocab,
    int32_t top_k,
    int32_t dtype_code,
    float logit_softcap,
    int32_t is_last_tile,
    void* stream
) {
    if (!tile_logits || !running_keys || batch <= 0 || tile_vocab <= 0 ||
        vocab_offset < 0 || vocab_offset + tile_vocab > total_vocab ||
        top_k <= 0 || top_k > AYAKA_PRUNED_HEAD_MAX_TOPK || top_k > total_vocab ||
        dtype_code < 0 || dtype_code > AYAKA_DTYPE_FP32 ||
        (is_last_tile != 0 && !out_ids)) {
        return -1;
    }
    const int32_t mask_words = (total_vocab + 31) / 32;
    const auto on = reinterpret_cast<cudaStream_t>(stream);
    vocab_tiled_merge_topk_kernel<<<batch, kThreads, 0, on>>>(
        tile_logits, token_bitmask, mask_words, running_keys, out_ids, out_vals,
        tile_vocab, vocab_offset, total_vocab, top_k, dtype_code, logit_softcap, is_last_tile
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}
