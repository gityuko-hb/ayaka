#include <cuda_runtime.h>
#include <float.h>
#include <stdint.h>

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

namespace {

/* One CUDA block per request computes centroid scores for all logical blocks,
 * selects sink + local + top_k + 1-hop neighbors into a static padded output
 * without any host synchronization (100% CUDA-Graph safe).
 */
__global__ void sphere_topk_cofetch_kernel(
    const void* __restrict__ queries,
    const void* __restrict__ centroids,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ kv_num_blocks,
    int32_t* __restrict__ out_indices,
    int32_t* __restrict__ out_counts,
    int32_t max_blocks,
    int32_t dim,
    int32_t top_k,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t max_selected,
    int32_t dtype
) {
    extern __shared__ unsigned char smem[];
    float* scores = reinterpret_cast<float*>(smem);
    uint8_t* selected_mask = reinterpret_cast<uint8_t*>(scores + max_blocks);

    int b = blockIdx.x;
    int tid = threadIdx.x;
    int num_blocks = kv_num_blocks[b];
    if (num_blocks > max_blocks) {
        num_blocks = max_blocks;
    }

    const int32_t* req_blocks = block_table + static_cast<int64_t>(b) * max_blocks;
    int64_t q_base = static_cast<int64_t>(b) * dim;

    // 1. Score every logical block's centroid against query[b]
    for (int blk = tid; blk < max_blocks; blk += blockDim.x) {
        selected_mask[blk] = 0;
        if (blk < num_blocks) {
            int32_t phys_id = req_blocks[blk];
            if (phys_id > 0) {
                int64_t c_base = static_cast<int64_t>(phys_id) * dim;
                float dot = 0.0f;
                for (int d = 0; d < dim; ++d) {
                    dot += ayaka::load_as_f32(queries, q_base + d, dtype) *
                           ayaka::load_as_f32(centroids, c_base + d, dtype);
                }
                scores[blk] = dot;
            } else {
                scores[blk] = -FLT_MAX;
            }
        } else {
            scores[blk] = -FLT_MAX;
        }
    }
    __syncthreads();

    // 2. Single-thread deterministic selection (sink + local + iterative top_k + 1-hop co-fetch)
    if (tid == 0) {
        int sink_end = (sink_blocks < num_blocks) ? sink_blocks : num_blocks;
        for (int i = 0; i < sink_end; ++i) {
            selected_mask[i] = 1;
        }
        int local_start = num_blocks - local_blocks;
        if (local_start < 0) {
            local_start = 0;
        }
        for (int i = local_start; i < num_blocks; ++i) {
            selected_mask[i] = 1;
        }

        // Select top_k middle blocks + mark 1-hop neighbors (prev/next)
        for (int k = 0; k < top_k; ++k) {
            int best_idx = -1;
            float best_score = -FLT_MAX;
            for (int i = sink_end; i < local_start; ++i) {
                if (!selected_mask[i] && scores[i] > best_score) {
                    best_score = scores[i];
                    best_idx = i;
                }
            }
            if (best_idx < 0) {
                break;
            }
            selected_mask[best_idx] = 2;  // 2 = primary hit
        }

        // Expand 1-hop co-fetch neighbors for primary hits
        for (int i = sink_end; i < local_start; ++i) {
            if (selected_mask[i] == 2) {
                if (i - 1 >= 0 && selected_mask[i - 1] == 0) {
                    selected_mask[i - 1] = 1;
                }
                if (i + 1 < num_blocks && selected_mask[i + 1] == 0) {
                    selected_mask[i + 1] = 1;
                }
            }
        }

        // Compact sorted logical indices into out_indices[b, :max_selected]
        int32_t* dst = out_indices + static_cast<int64_t>(b) * max_selected;
        int written = 0;
        for (int i = 0; i < num_blocks && written < max_selected; ++i) {
            if (selected_mask[i] != 0) {
                dst[written++] = i;
            }
        }
        for (int i = written; i < max_selected; ++i) {
            dst[i] = -1;
        }
        out_counts[b] = written;
    }
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_sphere_topk_cofetch(
    const void* queries,
    const void* centroids,
    const int32_t* block_table,
    const int32_t* kv_num_blocks,
    int32_t* out_indices,
    int32_t* out_counts,
    int32_t batch,
    int32_t max_blocks,
    int32_t dim,
    int32_t top_k,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t max_selected,
    int32_t dtype,
    void* stream
) {
    if (batch <= 0) {
        return 0;
    }
    if (queries == nullptr || centroids == nullptr || block_table == nullptr ||
        kv_num_blocks == nullptr || out_indices == nullptr || out_counts == nullptr) {
        return -1;
    }
    size_t smem_bytes = static_cast<size_t>(max_blocks) * (sizeof(float) + sizeof(uint8_t));
    if (smem_bytes > 48u * 1024u) {
        return -2;
    }
    int threads = (max_blocks < 256) ? ((max_blocks + 31) / 32) * 32 : 256;
    if (threads < 32) {
        threads = 32;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    sphere_topk_cofetch_kernel<<<batch, threads, smem_bytes, cu_stream>>>(
        queries, centroids, block_table, kv_num_blocks, out_indices, out_counts,
        max_blocks, dim, top_k, sink_blocks, local_blocks, max_selected, dtype);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // extern "C"
