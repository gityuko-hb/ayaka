#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#include <cstdlib>
#include <cstring>

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"
#include "paged_ragged_tile.cuh"

namespace {

constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;

__device__ __forceinline__ float warp_reduce_sum_r(float v) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    }
    return v;
}

__device__ __forceinline__ float load_kv_r(
    const void* cache,
    int64_t idx,
    int32_t dtype,
    bool is_fp8,
    float kv_scale
) {
    if (is_fp8) {
        return ayaka::fp8_e4m3fn_to_f32(reinterpret_cast<const uint8_t*>(cache)[idx]) * kv_scale;
    }
    return ayaka::load_as_f32(cache, idx, dtype);
}

/* Unified ragged PagedAttention covering PREFILL, VERIFY, and MIXED steps in 1 launch.
 * Grid: (num_heads, total_rows)
 * Each block computes exact causal attention for query row r over paged KV blocks.
 */
template <int HEAD_DIM, int LAYOUT, bool IS_FP8>
__global__ void paged_ragged_attention_kernel(
    const void* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ kv_lengths,
    const int32_t* __restrict__ request_of_row,
    const int32_t* __restrict__ row_positions,
    const float* __restrict__ sinks,
    void* __restrict__ out,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t block_size,
    int32_t max_blocks,
    int32_t dtype,
    float scale,
    float k_scale,
    float v_scale,
    int32_t window_size
) {
    constexpr int R = HEAD_DIM / 32;
    int h = blockIdx.x;
    int row = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int req = request_of_row[row];
    int kv_len = kv_lengths[req];
    int64_t out_base = (static_cast<int64_t>(row) * num_heads + h) * HEAD_DIM;

    if (kv_len <= 0) {
        for (int d = tid; d < HEAD_DIM; d += kThreadsPerBlock) {
            ayaka::store_from_f32(out, out_base + d, 0.0f, dtype);
        }
        return;
    }

    int q_pos = row_positions[row];
    int max_pos = (q_pos < kv_len - 1) ? q_pos : (kv_len - 1);
    if (max_pos < 0) {
        for (int d = tid; d < HEAD_DIM; d += kThreadsPerBlock) {
            ayaka::store_from_f32(out, out_base + d, 0.0f, dtype);
        }
        return;
    }

    int min_pos = (window_size > 0 && max_pos >= window_size) ? (max_pos - window_size + 1) : 0;
    int kv_h = h / (num_heads / num_kv_heads);

    float q_reg[R];
    #pragma unroll
    for (int j = 0; j < R; ++j) {
        int d = lane + j * 32;
        q_reg[j] = ayaka::load_as_f32(q, out_base + d, dtype) * scale;
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float o_reg[R];
    #pragma unroll
    for (int j = 0; j < R; ++j) {
        o_reg[j] = 0.0f;
    }

    const int32_t* req_blocks = block_table + static_cast<int64_t>(req) * max_blocks;

    for (int pos = min_pos + warp_id; pos <= max_pos; pos += kWarpsPerBlock) {
        int blk_idx = pos / block_size;
        int blk_off = pos % block_size;
        int64_t phys_blk = req_blocks[blk_idx];

        int64_t kv_base;
        if constexpr (LAYOUT == AYAKA_LAYOUT_NHD) {
            kv_base = ((phys_blk * block_size + blk_off) * num_kv_heads + kv_h) * HEAD_DIM;
        } else {
            kv_base = ((phys_blk * num_kv_heads + kv_h) * block_size + blk_off) * HEAD_DIM;
        }

        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            int d = lane + j * 32;
            dot += q_reg[j] * load_kv_r(k_cache, kv_base + d, dtype, IS_FP8, k_scale);
        }
        float score = warp_reduce_sum_r(dot);

        float new_m = fmaxf(m_w, score);
        float alpha = (m_w == -FLT_MAX) ? 0.0f : __expf(m_w - new_m);
        float weight = __expf(score - new_m);

        #pragma unroll
        for (int j = 0; j < R; ++j) {
            int d = lane + j * 32;
            float v_val = load_kv_r(v_cache, kv_base + d, dtype, IS_FP8, v_scale);
            o_reg[j] = o_reg[j] * alpha + weight * v_val;
        }
        l_w = l_w * alpha + weight;
        m_w = new_m;
    }

    __shared__ float smem_m[kWarpsPerBlock];
    __shared__ float smem_l[kWarpsPerBlock];
    __shared__ float smem_o[kWarpsPerBlock][HEAD_DIM];
    __shared__ float smem_w_scale[kWarpsPerBlock];
    __shared__ float smem_inv_l;

    if (lane == 0) {
        smem_m[warp_id] = m_w;
        smem_l[warp_id] = l_w;
    }
    #pragma unroll
    for (int j = 0; j < R; ++j) {
        smem_o[warp_id][lane + j * 32] = o_reg[j];
    }
    __syncthreads();

    if (tid == 0) {
        float m_all = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            m_all = fmaxf(m_all, smem_m[w]);
        }
        if (sinks != nullptr) {
            m_all = fmaxf(m_all, sinks[h]);
        }
        float l_all = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            float sc = (smem_l[w] > 0.0f && m_all > -FLT_MAX) ? __expf(smem_m[w] - m_all) : 0.0f;
            smem_w_scale[w] = sc;
            l_all += smem_l[w] * sc;
        }
        if (sinks != nullptr && m_all > -FLT_MAX) {
            l_all += __expf(sinks[h] - m_all);
        }
        smem_inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    }
    __syncthreads();

    float inv_l = smem_inv_l;
    for (int d = tid; d < HEAD_DIM; d += kThreadsPerBlock) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            acc += smem_o[w][d] * smem_w_scale[w];
        }
        ayaka::store_from_f32(out, out_base + d, acc * inv_l, dtype);
    }
}

template <int HEAD_DIM>
int32_t dispatch_ragged(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const int32_t* request_of_row,
    const int32_t* row_positions,
    const float* sinks,
    void* out,
    int32_t total_rows,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t block_size,
    int32_t max_blocks,
    int32_t layout,
    int32_t dtype,
    int32_t is_fp8_cache,
    float scale,
    float k_scale,
    float v_scale,
    int32_t window_size,
    cudaStream_t stream
) {
    dim3 grid(num_heads, total_rows, 1);
    if (layout == AYAKA_LAYOUT_NHD) {
        if (is_fp8_cache) {
            paged_ragged_attention_kernel<HEAD_DIM, AYAKA_LAYOUT_NHD, true>
                <<<grid, kThreadsPerBlock, 0, stream>>>(
                    q, k_cache, v_cache, block_table, kv_lengths, request_of_row, row_positions,
                    sinks, out, num_heads, num_kv_heads, block_size, max_blocks,
                    dtype, scale, k_scale, v_scale, window_size);
        } else {
            paged_ragged_attention_kernel<HEAD_DIM, AYAKA_LAYOUT_NHD, false>
                <<<grid, kThreadsPerBlock, 0, stream>>>(
                    q, k_cache, v_cache, block_table, kv_lengths, request_of_row, row_positions,
                    sinks, out, num_heads, num_kv_heads, block_size, max_blocks,
                    dtype, scale, k_scale, v_scale, window_size);
        }
    } else if (layout == AYAKA_LAYOUT_HND) {
        if (is_fp8_cache) {
            paged_ragged_attention_kernel<HEAD_DIM, AYAKA_LAYOUT_HND, true>
                <<<grid, kThreadsPerBlock, 0, stream>>>(
                    q, k_cache, v_cache, block_table, kv_lengths, request_of_row, row_positions,
                    sinks, out, num_heads, num_kv_heads, block_size, max_blocks,
                    dtype, scale, k_scale, v_scale, window_size);
        } else {
            paged_ragged_attention_kernel<HEAD_DIM, AYAKA_LAYOUT_HND, false>
                <<<grid, kThreadsPerBlock, 0, stream>>>(
                    q, k_cache, v_cache, block_table, kv_lengths, request_of_row, row_positions,
                    sinks, out, num_heads, num_kv_heads, block_size, max_blocks,
                    dtype, scale, k_scale, v_scale, window_size);
        }
    } else {
        return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

// ---------------------------------------------------------------------------------------------------------------
// The same attention on Tensor Cores, see paged_ragged_tile.cuh.
// ---------------------------------------------------------------------------------------------------------------

using ayaka::ragged::TileArgs;
using ayaka::ragged::TilePlan;

// Whether wide tiles multiply with wgmma: AYAKA_CUDA_WGMMA=1, on SM 9.0 when the loaded kernel
// actually holds SM 9.0a binary/PTX code. Off by default until measured on such a GPU.
// With AYAKA_CUDA_WGMMA=always every GPU takes the warpgroup layout, for tests; older GPUs run mma in it.
bool uses_warpgroups(const void* kernel = nullptr) {
    static const int wanted = [] {
        const char* value = std::getenv("AYAKA_CUDA_WGMMA");
        return value == nullptr ? 0 : std::strcmp(value, "always") == 0 ? 2 : std::strcmp(value, "1") == 0 ? 1 : 0;
    }();
    if (wanted != 1) {
        return wanted == 2;
    }
    int device = 0;
    int major = 0;
    int minor = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
        major != 9 || minor != 0) {
        return false;
    }
    if (kernel != nullptr) {
        cudaFuncAttributes attr = {};
        if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess || attr.binaryVersion != 90 ||
            (attr.ptxVersion != 0 && attr.ptxVersion < 90)) {
            return false;
        }
    }
    return true;
}

template <typename T, bool IS_FP8, int HEAD_DIM>
void launch_tiles(const TileArgs& args, const TilePlan& plan, cudaStream_t stream) {
    using Cache = std::conditional_t<IS_FP8, ayaka::ragged::Fp8Cache, ayaka::ragged::RawCache<T>>;
    const dim3 grid(plan.row_tiles, plan.kv_tiles, plan.splits);
    if (plan.warps == 1) {
        if constexpr (HEAD_DIM <= 192) {
            ayaka::ragged::paged_ragged_tile_kernel<T, Cache, HEAD_DIM, 1><<<grid, 32, 0, stream>>>(args);
        }
    } else if (plan.warps == 2) {
        ayaka::ragged::paged_ragged_tile_kernel<T, Cache, HEAD_DIM, 2><<<grid, 64, 0, stream>>>(args);
    } else {
        if constexpr (!IS_FP8) {
            auto* wg_kernel = &ayaka::ragged::paged_ragged_tile_kernel<T, Cache, HEAD_DIM, 4, true>;
            if (uses_warpgroups(reinterpret_cast<const void*>(wg_kernel))) {
                wg_kernel<<<grid, 128, 0, stream>>>(args);
                return;
            }
        }
        ayaka::ragged::paged_ragged_tile_kernel<T, Cache, HEAD_DIM, 4><<<grid, 128, 0, stream>>>(args);
    }
}

template <typename T, bool IS_FP8>
void launch_tiles(const TileArgs& args, const TilePlan& plan, int head_dim, cudaStream_t stream) {
    switch (head_dim) {
        case 64:
            return launch_tiles<T, IS_FP8, 64>(args, plan, stream);
        case 128:
            return launch_tiles<T, IS_FP8, 128>(args, plan, stream);
        case 192:
            return launch_tiles<T, IS_FP8, 192>(args, plan, stream);
        default:
            return launch_tiles<T, IS_FP8, 256>(args, plan, stream);
    }
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_paged_ragged_attention(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const int32_t* request_of_row,
    const int32_t* row_positions,
    const float* sinks,
    void* out,
    int32_t total_rows,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks,
    int32_t layout,
    int32_t dtype,
    int32_t is_fp8_cache,
    float scale,
    float k_scale,
    float v_scale,
    int32_t window_size,
    void* stream
) {
    if (total_rows <= 0 || num_heads <= 0) {
        return 0;
    }
    if (q == nullptr || k_cache == nullptr || v_cache == nullptr ||
        block_table == nullptr || kv_lengths == nullptr ||
        request_of_row == nullptr || row_positions == nullptr || out == nullptr) {
        return -1;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (head_dim) {
        case 64:
            return dispatch_ragged<64>(
                q, k_cache, v_cache, block_table, kv_lengths, request_of_row, row_positions,
                sinks, out, total_rows, num_heads, num_kv_heads, block_size, max_blocks,
                layout, dtype, is_fp8_cache, scale, k_scale, v_scale, window_size, cu_stream);
        case 128:
            return dispatch_ragged<128>(
                q, k_cache, v_cache, block_table, kv_lengths, request_of_row, row_positions,
                sinks, out, total_rows, num_heads, num_kv_heads, block_size, max_blocks,
                layout, dtype, is_fp8_cache, scale, k_scale, v_scale, window_size, cu_stream);
        case 192:
            return dispatch_ragged<192>(
                q, k_cache, v_cache, block_table, kv_lengths, request_of_row, row_positions,
                sinks, out, total_rows, num_heads, num_kv_heads, block_size, max_blocks,
                layout, dtype, is_fp8_cache, scale, k_scale, v_scale, window_size, cu_stream);
        case 256:
            return dispatch_ragged<256>(
                q, k_cache, v_cache, block_table, kv_lengths, request_of_row, row_positions,
                sinks, out, total_rows, num_heads, num_kv_heads, block_size, max_blocks,
                layout, dtype, is_fp8_cache, scale, k_scale, v_scale, window_size, cu_stream);
        default:
            return -2;
    }
}

AYAKA_API int64_t ayaka_paged_ragged_workspace_bytes(
    int32_t total_rows,
    int32_t num_requests,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t dtype,
    int64_t* counter_bytes
) {
    if (total_rows <= 0 || !ayaka::ragged::has_tiles(num_heads, num_kv_heads, head_dim, block_size, dtype)) {
        return 0;
    }
    const TilePlan plan = ayaka::ragged::plan_tiles(total_rows, num_requests, num_heads, num_kv_heads, head_dim);
    if (counter_bytes != nullptr) {
        *counter_bytes = ayaka::ragged::split_counter_bytes();
    }
    return ayaka::ragged::workspace_bytes(plan, head_dim);
}

AYAKA_API int32_t ayaka_paged_ragged_attention_ex(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const int32_t* request_of_row,
    const int32_t* row_positions,
    const float* sinks,
    void* out,
    int32_t total_rows,
    int32_t num_requests,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks,
    int32_t layout,
    int32_t dtype,
    int32_t is_fp8_cache,
    float scale,
    float k_scale,
    float v_scale,
    int32_t window_size,
    void* workspace,
    int64_t workspace_bytes,
    void* stream
) {
    const bool aligned = ((reinterpret_cast<uintptr_t>(k_cache) | reinterpret_cast<uintptr_t>(v_cache)) & 15) == 0 &&
                         (reinterpret_cast<uintptr_t>(q) & 7) == 0 && (reinterpret_cast<uintptr_t>(out) & 7) == 0;
    if (total_rows <= 0 || !aligned || !ayaka::ragged::has_tiles(num_heads, num_kv_heads, head_dim, block_size, dtype) ||
        (layout != AYAKA_LAYOUT_NHD && layout != AYAKA_LAYOUT_HND)) {
        return ayaka_paged_ragged_attention(
            q, k_cache, v_cache, block_table, kv_lengths, request_of_row, row_positions, sinks, out, total_rows,
            num_heads, num_kv_heads, head_dim, block_size, max_blocks, layout, dtype, is_fp8_cache, scale, k_scale,
            v_scale, window_size, stream);
    }
    if (q == nullptr || k_cache == nullptr || v_cache == nullptr || block_table == nullptr || kv_lengths == nullptr ||
        request_of_row == nullptr || row_positions == nullptr || out == nullptr) {
        return -1;
    }
    TilePlan plan = ayaka::ragged::plan_tiles(total_rows, num_requests, num_heads, num_kv_heads, head_dim);
    int block_shift = -1;
    for (int s = 0; s < 31; ++s) {
        if (block_size == 1 << s) {
            block_shift = s;
        }
    }
    const float fp8 = is_fp8_cache ? ayaka::ragged::kFp8Factor : 1.0f;
    TileArgs args = {};
    args.q = q;
    args.k_cache = k_cache;
    args.v_cache = v_cache;
    args.block_table = block_table;
    args.kv_lengths = kv_lengths;
    args.request_of_row = request_of_row;
    args.row_positions = row_positions;
    args.sinks = sinks;
    args.out = out;
    args.total_rows = total_rows;
    args.num_heads = num_heads;
    args.num_kv_heads = num_kv_heads;
    args.max_blocks = max_blocks;
    args.layout = layout;
    args.dtype = dtype;
    args.block_size = block_size;
    args.block_shift = block_shift;
    args.window_size = window_size;
    ayaka::ragged::apply_plan(args, plan, head_dim, workspace, workspace_bytes);
    args.k_factor = is_fp8_cache ? scale * k_scale * fp8 : scale;
    args.v_factor = is_fp8_cache ? v_scale * fp8 : 1.0f;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if (dtype == AYAKA_DTYPE_BF16) {
        if (is_fp8_cache) {
            launch_tiles<__nv_bfloat16, true>(args, plan, head_dim, cu_stream);
        } else {
            launch_tiles<__nv_bfloat16, false>(args, plan, head_dim, cu_stream);
        }
    } else if (is_fp8_cache) {
        launch_tiles<__half, true>(args, plan, head_dim, cu_stream);
    } else {
        launch_tiles<__half, false>(args, plan, head_dim, cu_stream);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // extern "C"
