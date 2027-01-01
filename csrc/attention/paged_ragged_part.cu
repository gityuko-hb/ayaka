/*
 * Attention over keys and values that are not all on this GPU at once: one launch for each part of them, in any order,
 * with the same queries. The STATEFUL variant of paged_ragged_tile.cuh keeps the unfinished softmax in between.
 */

#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"
#include "paged_ragged_tile.cuh"

namespace {

using ayaka::ragged::TileArgs;
using ayaka::ragged::TilePlan;

template <typename T, bool IS_FP8, int HEAD_DIM>
void launch(const TileArgs& args, const TilePlan& plan, cudaStream_t stream) {
    using Cache = std::conditional_t<IS_FP8, ayaka::ragged::Fp8Cache, ayaka::ragged::RawCache<T>>;
    const dim3 grid(plan.row_tiles, plan.kv_tiles, plan.splits);
    if (plan.warps == 1) {
        if constexpr (HEAD_DIM <= 192) {
            ayaka::ragged::paged_ragged_tile_kernel<T, Cache, HEAD_DIM, 1, true><<<grid, 32, 0, stream>>>(args);
        }
    } else if (plan.warps == 2) {
        ayaka::ragged::paged_ragged_tile_kernel<T, Cache, HEAD_DIM, 2, true><<<grid, 64, 0, stream>>>(args);
    } else {
        ayaka::ragged::paged_ragged_tile_kernel<T, Cache, HEAD_DIM, 4, true><<<grid, 128, 0, stream>>>(args);
    }
}

template <typename T, bool IS_FP8>
void launch(const TileArgs& args, const TilePlan& plan, int head_dim, cudaStream_t stream) {
    switch (head_dim) {
        case 64:
            return launch<T, IS_FP8, 64>(args, plan, stream);
        case 128:
            return launch<T, IS_FP8, 128>(args, plan, stream);
        case 192:
            return launch<T, IS_FP8, 192>(args, plan, stream);
        default:
            return launch<T, IS_FP8, 256>(args, plan, stream);
    }
}

}  // namespace

extern "C" {

AYAKA_API int64_t ayaka_paged_ragged_state_bytes(
    int32_t total_rows, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim, int32_t block_size, int32_t dtype
) {
    if (total_rows <= 0 || !ayaka::ragged::has_tiles(num_heads, num_kv_heads, head_dim, block_size, dtype)) {
        return 0;
    }
    return ayaka::ragged::state_bytes(
        ayaka::ragged::plan_tiles(total_rows, 1, num_heads, num_kv_heads, head_dim), head_dim
    );
}

AYAKA_API int32_t ayaka_paged_ragged_attention_part(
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
    void* state,
    int32_t resume,
    int32_t finish,
    void* workspace,
    int64_t workspace_bytes,
    void* stream
) {
    if (total_rows <= 0) {
        return 0;
    }
    if (q == nullptr || k_cache == nullptr || v_cache == nullptr || block_table == nullptr || kv_lengths == nullptr ||
        request_of_row == nullptr || row_positions == nullptr || state == nullptr || (finish != 0 && out == nullptr)) {
        return -1;
    }
    const bool aligned = ((reinterpret_cast<uintptr_t>(k_cache) | reinterpret_cast<uintptr_t>(v_cache)) & 15) == 0 &&
                         ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(out)) & 7) == 0;
    if (!aligned || !ayaka::ragged::has_tiles(num_heads, num_kv_heads, head_dim, block_size, dtype) ||
        (layout != AYAKA_LAYOUT_NHD && layout != AYAKA_LAYOUT_HND)) {
        return -2;
    }
    TilePlan plan = ayaka::ragged::plan_tiles(total_rows, 1, num_heads, num_kv_heads, head_dim);
    TileArgs args = {};
    args.q = q;
    args.k_cache = k_cache;
    args.v_cache = v_cache;
    args.block_table = block_table;
    args.kv_lengths = kv_lengths;
    args.request_of_row = request_of_row;
    args.row_positions = row_positions;
    args.state = static_cast<float4*>(state);
    args.resume = resume;
    args.finish = finish;
    args.sinks = sinks;
    args.out = out;
    args.total_rows = total_rows;
    args.num_heads = num_heads;
    args.num_kv_heads = num_kv_heads;
    args.max_blocks = max_blocks;
    args.layout = layout;
    args.dtype = dtype;
    args.block_size = block_size;
    args.block_shift = -1;
    for (int shift = 0; shift < 31; ++shift) {
        if (block_size == 1 << shift) {
            args.block_shift = shift;
        }
    }
    ayaka::ragged::apply_plan(args, plan, head_dim, workspace, workspace_bytes);
    const float fp8 = is_fp8_cache != 0 ? ayaka::ragged::kFp8Factor : 1.0f;
    args.k_factor = is_fp8_cache != 0 ? scale * k_scale * fp8 : scale;
    args.v_factor = is_fp8_cache != 0 ? v_scale * fp8 : 1.0f;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if (dtype == AYAKA_DTYPE_BF16) {
        is_fp8_cache != 0 ? launch<__nv_bfloat16, true>(args, plan, head_dim, cu_stream)
                          : launch<__nv_bfloat16, false>(args, plan, head_dim, cu_stream);
    } else {
        is_fp8_cache != 0 ? launch<__half, true>(args, plan, head_dim, cu_stream)
                          : launch<__half, false>(args, plan, head_dim, cu_stream);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // extern "C"
