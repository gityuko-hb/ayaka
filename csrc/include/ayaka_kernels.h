#pragma once

#include <stdint.h>

#ifdef _WIN32
  #ifdef AYAKA_BUILD_SHARED
    #define AYAKA_API __declspec(dllexport)
  #else
    #define AYAKA_API __declspec(dllimport)
  #endif
#else
  #define AYAKA_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Dtype enum matching Python wrapper:
 *   0 = bfloat16
 *   1 = float16
 *   2 = float32
 */
enum AyakaDType {
    AYAKA_DTYPE_BF16 = 0,
    AYAKA_DTYPE_FP16 = 1,
    AYAKA_DTYPE_FP32 = 2,
};

/* Layout enum for KV cache buffers:
 *   0 = NHD: [num_blocks, block_size, num_kv_heads, head_dim]
 *   1 = HND: [num_blocks, num_kv_heads, block_size, head_dim]
 */
enum AyakaKVLayout {
    AYAKA_LAYOUT_NHD = 0,
    AYAKA_LAYOUT_HND = 1,
};

/* Query compiled ABI version and CUDA capability support. */
AYAKA_API int32_t ayaka_kernels_abi_version(void);

/* Fused warp-level randomized FWHT + symmetric INT4 encode.
 * src:   [num_rows, head_dim] contiguous tensor in dtype (BF16/FP16/FP32)
 * signs: [head_dim] float32 Rademacher sign vector in {-1.0f, +1.0f}
 * dst:   [num_rows, head_dim/2 + 4] uint8 contiguous buffer (packed nibbles + fp32 scale)
 * Returns 0 on success, non-zero error code otherwise.
 */
AYAKA_API int32_t ayaka_wht_int4_encode(
    const void* src,
    const float* signs,
    uint8_t* dst,
    int64_t num_rows,
    int32_t head_dim,
    int32_t dtype,
    void* stream
);

/* Fused warp-level symmetric INT4 unpack + inverse FWHT + Rademacher signs decode.
 * src:   [num_rows, head_dim/2 + 4] uint8 contiguous buffer
 * signs: [head_dim] float32 Rademacher sign vector in {-1.0f, +1.0f}
 * dst:   [num_rows, head_dim] contiguous tensor in dtype (BF16/FP16/FP32)
 */
AYAKA_API int32_t ayaka_wht_int4_decode(
    const uint8_t* src,
    const float* signs,
    void* dst,
    int64_t num_rows,
    int32_t head_dim,
    int32_t dtype,
    void* stream
);

/* Fused per-vector FP8 E4M3FN + FP32 scale host codec encode.
 * src: [num_rows, dim] in dtype (BF16/FP16/FP32)
 * dst: [num_rows, dim + 4] uint8 (fp8 bytes + fp32 scale)
 */
AYAKA_API int32_t ayaka_fp8_host_encode(
    const void* src,
    uint8_t* dst,
    int64_t num_rows,
    int32_t dim,
    int32_t dtype,
    void* stream
);

/* Fused per-vector FP8 E4M3FN + FP32 scale host codec decode.
 * src: [num_rows, dim + 4] uint8
 * dst: [num_rows, dim] in dtype (BF16/FP16/FP32)
 */
AYAKA_API int32_t ayaka_fp8_host_decode(
    const uint8_t* src,
    void* dst,
    int64_t num_rows,
    int32_t dim,
    int32_t dtype,
    void* stream
);

/* Fused reshape_and_cache for KV store (NHD or HND, Raw or FP8 E4M3FN).
 * k_in, v_in:     [num_tokens, num_kv_heads, head_dim] in dtype (BF16/FP16/FP32)
 * k_cache, v_cache: [num_blocks, block_size, num_kv_heads, head_dim] (NHD)
 *                or [num_blocks, num_kv_heads, block_size, head_dim] (HND)
 * slot_mapping:   [num_tokens] int64 (slot = block_id * block_size + offset; <0 skipped)
 * is_fp8_cache:   0 = cache dtype matches input dtype; 1 = uint8 (fp8_e4m3fn)
 */
AYAKA_API int32_t ayaka_reshape_and_cache(
    const void* k_in,
    const void* v_in,
    void* k_cache,
    void* v_cache,
    const int64_t* slot_mapping,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t layout,
    int32_t dtype,
    int32_t is_fp8_cache,
    float k_scale,
    float v_scale,
    void* stream
);

/* Signed SphereIndex. Centers in original coordinates, optional FP16
 * [pool,2] radii. Positive IDs index raw, negative IDs index sealed by
 * magnitude. Zero is padding. top_k includes successors. Counts of -1
 * signal full attention, -2 invalid metadata. Output indices are logical. */
AYAKA_API int32_t ayaka_sphere_select_signed(
    const void* queries, const void* raw, const void* sealed,
    const void* raw_radii, const void* sealed_radii, const int32_t* table,
    const int32_t* lengths, int32_t* indices, int32_t* counts,
    int32_t batch, int32_t width, int32_t dim, int32_t top_k,
    int32_t sink, int32_t local, int32_t capacity, int32_t dtype,
    int32_t raw_size, int32_t sealed_size, int32_t rope_dim,
    int32_t cofetch, float beta, void* stream
);

/* Legacy positive-only CUDA-Graph-safe SphereIndex centroid scoring + top-k + 1-hop co-fetch.
 * queries:       [batch, dim] float32 (or BF16/FP16 via dtype)
 * centroids:     [num_pool_blocks, dim] in same dtype
 * block_table:   [batch, max_blocks] int32 physical block IDs
 * kv_num_blocks: [batch] int32 valid logical blocks per request
 * out_indices:   [batch, max_selected] int32 selected logical block indices (-1 padded)
 * out_counts:    [batch] int32 number of valid selected blocks per request
 */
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
);

/* FlashCore v2: SphereIndex Top-K over INT4 centroids, exact at every length.
 * Reads compact INT4 rotated centroids [pool_blocks, idx_heads, head_dim/2] and FP16 meta
 * [pool_blocks, idx_heads, 4] = [m_hat, r_rope, r_nope, pad].
 * Optionally applies scale-normalized resident bonus from device scalar *d_alpha (CUDA-Graph-safe).
 * With tiles = ceil(width / 256), scratch_scores and scratch_indices each hold batch * n elements:
 *   n = 256 * tiles                                       up to 8192 blocks
 *   n = 258 * tiles + the results of each round           for more; a round keeps top_k of every 8192
 *                                                         candidates, until at most 8192 are left
 * Returns -2 if top_k or capacity is larger than 1024.
 */
AYAKA_API int32_t ayaka_sphere_select_tiled(
    const void* q_rot,
    const float* q_rope_norm,
    const float* q_nope_norm,
    const uint8_t* index_centroids_q4,
    const void* index_meta_fp16,
    const int32_t* block_table,
    const int32_t* kv_num_blocks,
    const uint8_t* is_resident,
    const float* d_alpha,
    float* scratch_scores,
    int32_t* scratch_indices,
    int32_t* out_indices,
    int32_t* out_counts,
    int32_t batch,
    int32_t width,
    int32_t pool_blocks,
    int32_t idx_heads,
    int32_t head_dim,
    int32_t rope_dim,
    int32_t top_k,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t capacity,
    int32_t dtype,
    int32_t cofetch,
    float beta,
    float tau_max,
    void* stream
);

/* FlashCore v2: In-Cache Reselection at Layer L with exact q_L_rot and alpha = 0.0f.
 * Scores candidates already in HBM or prefetched into ZeroBouncePinnedRing (UVA), selects top_k,
 * partitions winners into hot_block_table_out (HBM) and cold_ring_slots_out (UVA), and records
 * prefetched survival count for adaptive PI controller damping.
 */
AYAKA_API int32_t ayaka_sphere_reselect_in_cache(
    const void* q_rot,
    const float* q_rope_norm,
    const float* q_nope_norm,
    const uint8_t* index_centroids_q4,
    const void* index_meta_fp16,
    const int32_t* cand_logical,
    const int32_t* cand_index_ids,
    const int32_t* cand_phys_or_slot,
    const uint8_t* cand_is_uva,
    const int32_t* cand_counts,
    int32_t* hot_table_out,
    int32_t* cold_slots_out,
    int32_t* cold_offsets_out,
    int32_t* promo_logical_out,
    int32_t* promo_slots_out,
    int32_t* promo_counts_out,
    int32_t* d_survived_out,
    int32_t batch,
    int32_t max_cands,
    int32_t pool_blocks,
    int32_t idx_heads,
    int32_t head_dim,
    int32_t rope_dim,
    int32_t top_k,
    int32_t hot_width,
    int32_t max_cold_per_req,
    int32_t dtype,
    float beta,
    void* stream
);

/* Fused Split-KV FlashDecoding over paged KV cache (NHD/HND, Raw/FP8, Window, Sinks).
 * q:          [batch, num_heads, head_dim] in dtype
 * k_cache:    [num_blocks, ...] in dtype (or uint8 if is_fp8_cache=1)
 * v_cache:    [num_blocks, ...]
 * block_table:[batch, max_blocks] int32
 * kv_lengths: [batch] int32
 * sinks:      nullable [num_heads] float32
 * partial_o:  [batch, num_heads, num_splits, head_dim] float32 (unused when num_splits==1)
 * partial_m:  [batch, num_heads, num_splits] float32 (unused when num_splits==1)
 * partial_l:  [batch, num_heads, num_splits] float32 (unused when num_splits==1)
 * out:        [batch, num_heads, head_dim] in dtype
 */
AYAKA_API int32_t ayaka_paged_decode_splitkv(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const float* sinks,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t layout,
    int32_t dtype,
    int32_t is_fp8_cache,
    float scale,
    float k_scale,
    float v_scale,
    int32_t window_size,
    void* stream
);

/* Single-launch Split-KV FlashDecoding: when counters != NULL and num_splits > 1, the last
 * split CTA of each tile reduces splits 0..num_splits-1 in fixed order and resets its counter
 * to 0 (caller zeroes counters once at allocation; >= batch * num_heads int32 elements).
 * When counters == NULL, behaves identically to ayaka_paged_decode_splitkv (2 launches).
 */
AYAKA_API int32_t ayaka_paged_decode_splitkv_ex(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const float* sinks,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    int32_t* counters,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t layout,
    int32_t dtype,
    int32_t is_fp8_cache,
    float scale,
    float k_scale,
    float v_scale,
    int32_t window_size,
    void* stream
);

/* Decode attention whose result does not depend on the batch. The tokens of a request are cut into at most
 * AYAKA_DECODE_SEGMENTS segments by its own length, and `pieces` blocks for each group of query heads share them.
 * ayaka_paged_decode_pieces chooses `pieces` for the current GPU and contexts of up to max_tokens.
 *
 * More than one piece needs `counters`, batch * num_heads zeros that are zero again afterwards, and `partials`, room
 * for batch * num_heads * AYAKA_DECODE_SEGMENTS * (head_dim + 2) floats. q is BF16 or FP16 with heads of 64, 128 or 256
 * channels; both functions return -2 for anything else. */
#define AYAKA_DECODE_SEGMENTS 32

AYAKA_API int32_t ayaka_paged_decode_pieces(
    int32_t batch, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim, int32_t dtype, int32_t is_fp8_cache,
    int64_t max_tokens
);

AYAKA_API int32_t ayaka_paged_decode_segments(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const float* sinks,
    float* partials,
    int32_t* counters,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks,
    int32_t pieces,
    int32_t layout,
    int32_t dtype,
    int32_t is_fp8_cache,
    float scale,
    float k_scale,
    float v_scale,
    int32_t window_size,
    void* stream
);

/* Latent attention (MLA) for any step: rows [rows, heads, 512] of absorbed queries and [rows, heads, 64] of rotated
 * ones against the paged caches ckv [blocks, block_size, 512] and kpe [blocks, block_size, 64]. A row sees the tokens
 * of its request up to its own position; rows of a request without tokens give zeros. dtype is BF16 or FP16 for the
 * queries, the output and raw caches; block_size is a multiple of 16. Returns -2 for anything else.
 *
 * A block takes tile_vectors (16 or 32) query vectors. With splits > 1 that many blocks share the tokens of a tile, and
 * sums needs room for rows * heads * splits * 514 floats. */
#define AYAKA_MLA_MAX_SPLITS 32

AYAKA_API int32_t ayaka_mla_attention(
    const void* q_nope,
    const void* q_pe,
    const void* ckv_cache,
    const void* kpe_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const int32_t* request_of_row,
    const int32_t* row_positions,
    void* out,
    float* sums,
    int32_t rows,
    int32_t heads,
    int32_t max_blocks,
    int32_t block_size,
    int32_t splits,
    int32_t tile_vectors,
    int32_t dtype,
    int32_t is_fp8_cache,
    float scale,
    float ckv_scale,
    float kpe_scale,
    void* stream
);

/* Writes rows of ckv [rows, 512] and kpe [rows, 64] to their slots in the caches, raw or as FP8 E4M3. */
AYAKA_API int32_t ayaka_mla_store(
    const void* ckv,
    const void* kpe,
    void* ckv_cache,
    void* kpe_cache,
    const int64_t* slot_mapping,
    int32_t rows,
    int32_t dtype,
    int32_t is_fp8_cache,
    float ckv_scale,
    float kpe_scale,
    void* stream
);

/* Unified ragged PagedAttention for PREFILL, VERIFY, and MIXED steps.
 * q:              [total_rows, num_heads, head_dim] in dtype
 * k_cache, v_cache: paged KV buffers
 * block_table:    [num_requests, max_blocks] int32
 * kv_lengths:     [num_requests] int32
 * request_of_row: [total_rows] int32
 * row_positions:  [total_rows] int32
 * sinks:          nullable [num_heads] float32
 * out:            [total_rows, num_heads, head_dim] in dtype
 */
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
);

/* The same attention on Tensor Cores: neighbouring rows, and the query heads that share a key/value head, read the
 * keys and values together. It takes BF16 and FP16 queries and a block_size that is a multiple of 16, and does the
 * same as ayaka_paged_ragged_attention for anything else.
 *
 * A step with few rows splits the cached tokens between several blocks, which meet in scratch memory. How much of it a
 * step takes on the current device, and how many bytes at its start are counters, is what
 * ayaka_paged_ragged_workspace_bytes returns; 0 if it does not split. The caller sets the counters to zero once, every
 * launch leaves them at zero, and launches that share the memory run one after the other. Without it (NULL, 0) nothing
 * is split. The memory is aligned to 128 bytes. num_requests, the length of kv_lengths, only helps to choose the tiles. */
AYAKA_API int64_t ayaka_paged_ragged_workspace_bytes(
    int32_t total_rows,
    int32_t num_requests,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t dtype,
    int64_t* counter_bytes
);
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
);

/* Decode attention, one row per request, for groups of requests whose block tables begin with the same cache blocks:
 * the tokens in them are read once for all requests of a group that share a tile. BF16 and FP16 queries over blocks of a
 * multiple of 16 tokens; other inputs return -2. A request is rounded differently than by ayaka_paged_decode_segments.
 *
 * groups: [3, batch]. For each place, in this order: the row that is attended there, or -1 for none; the first place of
 *         its group, whose places follow each other; and how many stages of 16 tokens all of the group have in common,
 *         which must be cached for each of them. Rows that are in no place are not written. Places without a row come
 *         last.
 *
 * The scratch memory works as for ayaka_paged_ragged_attention_ex. */
AYAKA_API int64_t ayaka_paged_decode_shared_workspace_bytes(
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t dtype,
    int64_t* counter_bytes
);
AYAKA_API int32_t ayaka_paged_decode_shared(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const int32_t* groups,
    const float* sinks,
    void* out,
    int32_t batch,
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
    void* workspace,
    int64_t workspace_bytes,
    void* stream
);

/* Zero-sync on-GPU decode metadata builder: fills positions and slot_mapping. */
AYAKA_API int32_t ayaka_build_decode_metadata_gpu(
    const int32_t* kv_lengths,
    const int32_t* block_table,
    int32_t* positions_out,
    int64_t* slot_mapping_out,
    int32_t batch,
    int32_t max_blocks,
    int32_t block_size,
    void* stream
);

/* CUDA-Graph-safe 1-shot symmetric IPC AllReduce (sum) across world_size in {2, 4, 8}. */
AYAKA_API int32_t ayaka_symm_allreduce_1shot(
    const void* const* peer_ptrs,
    void* out,
    int32_t world_size,
    int64_t numel,
    int32_t dtype,
    void* stream
);

/* CUDA-Graph-safe 1-shot symmetric IPC AllReduce (max FP32) across world_size in {2, 4, 8}.
 * Syncs per-row pruning thresholds tau (4 bytes/row) across tensor-parallel vocabulary shards. */
AYAKA_API int32_t ayaka_symm_allreduce_max_f32(
    const void* const* peer_ptrs,
    float* out,
    int32_t world_size,
    int64_t numel,
    void* stream
);

/* Return 16-byte-aligned byte size of one SealKV sealed (block, kv_head) record
 * for block_size=16, head_dim in {64, 128, 192, 256}, bits in {2, 4}.
 * Returns <= 0 on invalid arguments.
 */
AYAKA_API int32_t ayaka_sealkv_block_bytes(int32_t head_dim, int32_t bits);

/* Fused SealKV VRAM block sealing (RHT + deterministic pairwise FP32 BMS +
 * per-token std normalization + Lloyd-Max 4-bit/2-bit packing).
 * raw_cache:       [num_raw_blocks, block_size=16, num_kv_heads, head_dim] (NHD)
 *               or [num_raw_blocks, num_kv_heads, block_size=16, head_dim] (HND)
 * signs:           [head_dim] float32 Rademacher sign vector in {-1.0f, +1.0f}
 * src_block_ids:   [num_seal] int32 raw physical block IDs (> 0)
 * dst_block_ids:   [num_seal] int32 sealed physical block IDs (> 0)
 * sealed_cache:    [num_sealed_blocks, num_kv_heads, block_bytes] uint8
 * bits:            4 (4-bit Lloyd-Max) or 2 (2-bit Lloyd-Max)
 */
AYAKA_API int32_t ayaka_sealkv_seal_blocks(
    const void* raw_cache,
    const float* signs,
    const int32_t* src_block_ids,
    const int32_t* dst_block_ids,
    uint8_t* sealed_cache,
    int32_t num_seal,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t layout,
    int32_t dtype,
    int32_t bits,
    void* stream
);

/* Multi-layer 1-launch fused SealKV block sealing across all num_layers in parallel. */
AYAKA_API int32_t ayaka_sealkv_seal_blocks_batched(
    const void* raw_cache,
    const float* signs,
    const int32_t* src_block_ids,
    const int32_t* dst_block_ids,
    uint8_t* sealed_cache,
    int32_t num_layers,
    int32_t num_seal,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t layout,
    int32_t dtype,
    int32_t bits,
    int64_t raw_layer_stride_elems,
    int64_t sealed_layer_stride_bytes,
    void* stream
);

/* FlashCore v2: Fused SealKV sealing + Persistent SphereIndex emission (INT4 rotated centroid +
 * FP16 [m_hat, r_rope, r_nope, 0] metadata) in the same kernel launch with zero extra decode cost.
 * index_centroids_q4: [num_layers, max_sealed, num_kv_heads, head_dim/2] uint8 (nullable)
 * index_meta_fp16:    [num_layers, max_sealed, num_kv_heads, 4] float16 (nullable)
 */
AYAKA_API int32_t ayaka_sealkv_seal_blocks_batched_indexed(
    const void* raw_cache,
    const float* signs,
    const int32_t* src_block_ids,
    const int32_t* dst_block_ids,
    const int32_t* index_dst_ids,
    uint8_t* sealed_cache,
    uint8_t* index_centroids_q4,
    void* index_meta_fp16,
    int32_t num_layers,
    int32_t num_seal,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rope_dim,
    int32_t layout,
    int32_t dtype,
    int32_t bits,
    int64_t raw_layer_stride_elems,
    int64_t sealed_layer_stride_bytes,
    int64_t index_c_layer_stride_bytes,
    int64_t index_m_layer_stride_halfs,
    void* stream
);

/* Collapse per-KV-head persistent SphereIndex entries into 1 head-averaged centroid + max radii.
 * When src_uses_item_index != 0, src is a compact [num_layers, num_blocks, H_kv, ...] batch
 * scratch indexed by item (0..num_blocks-1) while dst is indexed by block_ids[item].
 */
AYAKA_API int32_t ayaka_sphere_index_collapse_heads(
    const uint8_t* src_centroids_q4,
    const void* src_meta_fp16,
    const int32_t* block_ids,
    uint8_t* dst_centroids_q4,
    void* dst_meta_fp16,
    int32_t num_layers,
    int32_t num_blocks,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t src_uses_item_index,
    int64_t src_c_layer_stride,
    int64_t src_m_layer_stride,
    int64_t dst_c_layer_stride,
    int64_t dst_m_layer_stride,
    void* stream
);

/* FlashCore v2: SealKVSuperPageV2 byte size and GPU interleaved K+V pack/unpack kernels. */
AYAKA_API int32_t ayaka_sealkv_superpage_bytes(
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t k_bits,
    int32_t v_bits
);

AYAKA_API int32_t ayaka_sealkv_superpage_pack(
    const uint8_t* sealed_k,
    const uint8_t* sealed_v,
    const int32_t* block_ids,
    uint8_t* superpage_slab,
    int32_t num_blocks,
    int32_t num_kv_heads,
    int32_t k_rec_bytes,
    int32_t v_rec_bytes,
    int32_t superpage_bytes,
    void* stream
);

AYAKA_API int32_t ayaka_sealkv_superpage_unpack(
    const uint8_t* superpage_slab,
    const int32_t* block_ids,
    uint8_t* sealed_k,
    uint8_t* sealed_v,
    int32_t num_blocks,
    int32_t num_kv_heads,
    int32_t k_rec_bytes,
    int32_t v_rec_bytes,
    int32_t superpage_bytes,
    void* stream
);

/* Fused SealKV VRAM block unsealing (Lloyd-Max unpack + BMS mean add + inverse RHT).
 * sealed_cache:    [num_sealed_blocks, num_kv_heads, block_bytes] uint8
 * signs:           [head_dim] float32 Rademacher sign vector in {-1.0f, +1.0f}
 * src_block_ids:   [num_unseal] int32 sealed physical block IDs (> 0)
 * dst_block_ids:   [num_unseal] int32 raw physical block IDs (> 0)
 * raw_cache:       [num_raw_blocks, ...] in dtype (NHD or HND)
 */
AYAKA_API int32_t ayaka_sealkv_unseal_blocks(
    const uint8_t* sealed_cache,
    const float* signs,
    const int32_t* src_block_ids,
    const int32_t* dst_block_ids,
    void* raw_cache,
    int32_t num_unseal,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t layout,
    int32_t dtype,
    int32_t bits,
    void* stream
);

/* MFlashKV-style zero-CPU GPU gather from paged sealed_cache into a contiguous,
 * page/cacheline-aligned RDMA/NVMe-oF slab buffer:
 * sealed_cache:  [num_sealed_blocks, block_stride_bytes] uint8 (block_stride = num_kv_heads * block_bytes)
 * block_ids:     [num_blocks] int32 sealed physical block IDs
 * rdma_slab:     [num_blocks, aligned_stride_bytes] uint8 (zero-padded tail per block)
 */
AYAKA_API int32_t ayaka_sealkv_rdma_pack_blocks(
    const uint8_t* sealed_cache,
    const int32_t* block_ids,
    uint8_t* rdma_slab,
    int32_t num_blocks,
    int32_t block_stride_bytes,
    int32_t aligned_stride_bytes,
    void* stream
);

/* Inverse GPU scatter from a contiguous aligned RDMA/NVMe-oF slab back into paged sealed_cache. */
AYAKA_API int32_t ayaka_sealkv_rdma_unpack_blocks(
    const uint8_t* rdma_slab,
    const int32_t* block_ids,
    uint8_t* sealed_cache,
    int32_t num_blocks,
    int32_t block_stride_bytes,
    int32_t aligned_stride_bytes,
    void* stream
);

/* Fused Split-KV FlashDecoding directly over mixed Raw (Sink/Window) + Sealed (BMS+RHT)
 * paged KV cache on VRAM. Works on all SMs (SM 80/86/89/90) with zero SMEM LUT.
 *
 * block_table: [batch, max_blocks] int32 signed physical block IDs:
 *   entry == 0 : padding
 *   entry >  0 : raw_k / raw_v physical block ID (entry)
 *   entry <  0 : sealed_k / sealed_v physical block ID (-entry)
 * k_bits, v_bits: 4 or 2 (e.g. K4V4 = (4,4), K4V2 = (4,2), K2V2 = (2,2))
 */
AYAKA_API int32_t ayaka_sealkv_paged_decode_splitkv(
    const void* q,
    const void* raw_k,
    const void* raw_v,
    const uint8_t* sealed_k,
    const uint8_t* sealed_v,
    const float* signs,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const float* sinks,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t raw_layout,
    int32_t dtype,
    int32_t k_bits,
    int32_t v_bits,
    float scale,
    int32_t window_size,
    void* stream
);

/* FlashCore v2: Same as ayaka_sealkv_paged_decode_splitkv, additionally exporting
 * final online-softmax (out_m, out_l) [batch, num_heads] for exact in-place Cold UVA merge.
 */
AYAKA_API int32_t ayaka_sealkv_paged_decode_splitkv_ml(
    const void* q,
    const void* raw_k,
    const void* raw_v,
    const uint8_t* sealed_k,
    const uint8_t* sealed_v,
    const float* signs,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const float* sinks,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    void* out,
    float* out_m,
    float* out_l,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t raw_layout,
    int32_t dtype,
    int32_t k_bits,
    int32_t v_bits,
    float scale,
    int32_t window_size,
    void* stream
);

/* Single-launch SealKV Split-KV decode: when counters != NULL and num_splits > 1, the last
 * split CTA of each head-group tile reduces splits 0..num_splits-1 in fixed order and resets
 * its counter to 0 (caller zeroes counters once at allocation; >= batch * num_heads int32).
 * When counters == NULL, behaves identically to ayaka_sealkv_paged_decode_splitkv_ml.
 */
AYAKA_API int32_t ayaka_sealkv_paged_decode_splitkv_ml_ex(
    const void* q,
    const void* raw_k,
    const void* raw_v,
    const uint8_t* sealed_k,
    const uint8_t* sealed_v,
    const float* signs,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    const float* sinks,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    int32_t* counters,
    void* out,
    float* out_m,
    float* out_l,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t raw_layout,
    int32_t dtype,
    int32_t k_bits,
    int32_t v_bits,
    float scale,
    int32_t window_size,
    void* stream
);

/* Fused ragged PagedAttention for PREFILL, VERIFY, and MIXED steps over mixed
 * Raw (Sink/Window) + Sealed (BMS+RHT) VRAM blocks. Allows chunked prefill and
 * speculative verification to attend directly over sealed prefix-cached blocks.
 */
AYAKA_API int32_t ayaka_sealkv_paged_ragged_attention(
    const void* q,
    const void* raw_k,
    const void* raw_v,
    const uint8_t* sealed_k,
    const uint8_t* sealed_v,
    const float* signs,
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
    int32_t max_blocks,
    int32_t raw_layout,
    int32_t dtype,
    int32_t k_bits,
    int32_t v_bits,
    float scale,
    int32_t window_size,
    void* stream
);

/* The same attention on Tensor Cores: neighbouring rows, and the query heads that share a key/value head, decode a
 * sealed block once together. BF16 and FP16 only, anything else is handed to ayaka_sealkv_paged_ragged_attention.
 * The scratch memory works as for ayaka_paged_ragged_attention_ex, and both may use the same. */
AYAKA_API int64_t ayaka_sealkv_paged_ragged_workspace_bytes(
    int32_t total_rows,
    int32_t num_requests,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t dtype,
    int64_t* counter_bytes
);
AYAKA_API int32_t ayaka_sealkv_paged_ragged_attention_ex(
    const void* q,
    const void* raw_k,
    const void* raw_v,
    const uint8_t* sealed_k,
    const uint8_t* sealed_v,
    const float* signs,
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
    int32_t max_blocks,
    int32_t raw_layout,
    int32_t dtype,
    int32_t k_bits,
    int32_t v_bits,
    float scale,
    int32_t window_size,
    void* workspace,
    int64_t workspace_bytes,
    void* stream
);

/* Universal-SM 3-bit LUT-3 (W3A16) weight-only linear GEMM/GEMV.
 * x:          [M, K] in compute dtype (BF16/FP16/FP32)
 * qweight:    [N, (K / 32) * 3] int32 (32 3-bit indices packed per 3 uint32 words)
 * scales:     [N, K / group_size] in compute dtype
 * lut:        [8] float32 codebook (e.g. Lloyd-Max 3-bit or uniform symmetric)
 * bias:       optional [N] in compute dtype (or NULL)
 * out:        [M, N] in compute dtype
 */
AYAKA_API int32_t ayaka_lut3_linear(
    const void* x,
    const int32_t* qweight,
    const void* scales,
    const float* lut,
    const void* bias,
    void* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size,
    int32_t dtype,
    void* stream
);

/* Varlen Gated DeltaNet speculative verify using fp32 factor-buffer (u, k, G, g).
 * Never mutates ssm_state during verification; supports chains and trees via parent_idx.
 */
AYAKA_API int32_t ayaka_gdn_verify_factor(
    const void* q,
    const void* k,
    const void* v,
    const float* g,
    const float* beta,
    const float* ssm_state,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    const int32_t* parent_idx,
    float* stash_u,
    float* stash_k,
    float* stash_g_cum,
    float* stash_g,
    void* out,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t k_dim,
    int32_t v_dim,
    float scale,
    int32_t use_qk_l2norm,
    int32_t dtype,
    void* stream
);

/* Commit accepted prefix/tree path [0..accepted_counts[r]-1] from factor buffer into ssm_state.
 * mode == 0: sequential replay (bitwise oracle); mode == 1: single-pass closed-form.
 */
AYAKA_API int32_t ayaka_gdn_commit_factors(
    float* ssm_state,
    const int32_t* state_slots,
    const int32_t* accepted_counts,
    const int32_t* accepted_rows,
    const float* stash_u,
    const float* stash_k,
    const float* stash_g_cum,
    const float* stash_g,
    int32_t batch,
    int32_t num_v_heads,
    int32_t k_dim,
    int32_t v_dim,
    int32_t max_draft,
    int32_t mode,
    void* stream
);

/* Causal convolution + SiLU of every row of a ragged verify window [rows, conv_dim]. conv_state
 * [slots, conv_dim, taps] is only read; the inputs are kept in stash_x [rows, conv_dim]. Slot 0 is
 * padding and gets zeros. weight is [conv_dim, taps]. */
AYAKA_API int32_t ayaka_gdn_conv_verify(
    const void* x,
    const void* weight,
    const void* conv_state,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    void* stash_x,
    void* out,
    int32_t rows,
    int32_t batch,
    int32_t conv_dim,
    int32_t taps,
    int32_t dtype,
    void* stream
);

/* Shifts accepted_rows[r, :accepted_counts[r]] of stash_x into conv_state[state_slots[r]]. */
AYAKA_API int32_t ayaka_gdn_conv_commit(
    void* conv_state,
    const int32_t* state_slots,
    const int32_t* accepted_counts,
    const int32_t* accepted_rows,
    const void* stash_x,
    int32_t batch,
    int32_t conv_dim,
    int32_t taps,
    int32_t max_rows,
    int32_t dtype,
    void* stream
);

/* The causal convolution of a prefill step, with SiLU, and the last inputs of every request to conv_state.
 * x, weight [conv_dim, taps], bias [conv_dim] (may be NULL), conv_state [slots, conv_dim, taps] and out share dtype
 * BF16 or FP16; taps is 2 to 4. Returns -2 for anything else. */
AYAKA_API int32_t ayaka_gdn_conv_prefill(
    const void* x,
    const void* weight,
    const void* bias,
    void* conv_state,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    void* out,
    int32_t rows,
    int32_t batch,
    int32_t conv_dim,
    int32_t taps,
    int32_t dtype,
    void* stream
);

/* The delta rule over the rows of a prefill step, in order, with the FP32 state in registers.
 * q and k [rows, num_k_heads, k_dim], v and out [rows, num_v_heads, v_dim] in BF16 or FP16, g (log decay) and beta
 * [rows, num_v_heads] in FP32, ssm_state [slots, num_v_heads, k_dim, v_dim]. k_dim is 32, 64, 128 or 256 and v_dim a
 * multiple of 8. Returns -2 for anything else. */
AYAKA_API int32_t ayaka_gdn_delta_prefill(
    const void* q,
    const void* k,
    const void* v,
    const float* g,
    const float* beta,
    float* ssm_state,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    void* out,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t k_dim,
    int32_t v_dim,
    float scale,
    int32_t use_qk_l2norm,
    int32_t dtype,
    void* stream
);

/* L3 NVMe Direct I/O (Windows 11 IoRing / Win10 Overlapped / Linux io_uring & O_DIRECT)
 * and consumer OS Large-Page capability probe.
 */
AYAKA_API const char* ayaka_direct_io_backend_name(void);

AYAKA_API int32_t ayaka_direct_read_aligned(
    const char* path,
    uint64_t offset,
    void* dst,
    uint64_t nbytes
);

AYAKA_API int32_t ayaka_direct_write_aligned(
    const char* path,
    uint64_t offset,
    const void* src,
    uint64_t nbytes
);

AYAKA_API int64_t ayaka_probe_large_pages(int32_t* has_privilege_out);

/* PureCache: GPU-Resident S3-FIFO + 4-bit CMS + Pin Bitmask Multi-Object Slot Table.
 * Keys encode [63:62] ObjKind (0=KV_PAGE, 1=GDN_CKPT, 2=MOE_EXPERT, 3=DENSE_TILE)
 * and [61:0] obj_id. 100% CUDA-Graph-safe, SM 80+ compatible.
 */
AYAKA_API int32_t ayaka_pure_cache_create(
    int32_t capacity,
    float probation_ratio,
    void** handle_out
);

AYAKA_API int32_t ayaka_pure_cache_destroy(void* handle);

AYAKA_API int32_t ayaka_pure_cache_reset(void* handle, void* stream);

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
);

AYAKA_API int32_t ayaka_pure_cache_set_pin(
    void* handle,
    const int32_t* slots,
    int32_t n_slots,
    int32_t pin_val,
    void* stream
);

/* FlashCore v2: PureCache v2 admission policies and read-only residency probe. */
enum AyakaPureCacheAdmitPolicy {
    AYAKA_CACHE_ADMIT_DEFAULT = 0,
    AYAKA_CACHE_ADMIT_GHOST_BYPASS = 1, /* 1-hit scan returns slot=-2 (UVA bypass, 0 HBM evicts) */
};

#define AYAKA_PURE_CACHE_SLOT_UVA_BYPASS (-2)

AYAKA_API int32_t ayaka_pure_cache_probe_bitmask(
    void* handle,
    const uint64_t* keys_in,
    int32_t n_keys,
    uint8_t* is_resident_out,
    void* stream
);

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
);

/* UnifiedIoLink Tier B: Pre-allocated Single-File Batched Arena I/O + WRR QoS
 * and Zero-Spin GPU<->Host Doorbell (cuStreamWriteValue64 / WaitValue64).
 */
typedef struct AyakaIoBatchDesc {
    uint64_t arena_offset;   /* 4 KiB-aligned offset in arena file */
    void*    host_buf;       /* 4 KiB-aligned pinned host buffer */
    uint32_t nbytes;         /* 4 KiB-aligned byte length */
    uint8_t  op;             /* 0 = READ, 1 = WRITE */
    uint8_t  prio;           /* 0 = LOW (bg seal write), 1 = HIGH (prefetch read) */
    uint16_t flags;          /* reserved (0) */
} AyakaIoBatchDesc;

AYAKA_API const char* ayaka_arena_io_backend_name(void);

AYAKA_API int32_t ayaka_arena_open(
    const char* path,
    uint64_t total_bytes,
    uint32_t queue_depth,
    void** handle_out
);

AYAKA_API int32_t ayaka_arena_open_readonly(
    const char* path,
    uint32_t queue_depth,
    int32_t use_direct,
    void** handle_out
);

AYAKA_API int32_t ayaka_arena_close(void* handle);

AYAKA_API int32_t ayaka_arena_submit_batch(
    void* handle,
    const AyakaIoBatchDesc* descs,
    uint32_t count
);

AYAKA_API int32_t ayaka_arena_register_buffer(
    void* handle,
    void* slab_ptr,
    uint64_t slab_bytes
);

/* Wave P2: 2 MiB HugePage Zero-Bounce Pinned Ring Slab (NVMe Direct I/O + GPU UVA). */
AYAKA_API int32_t ayaka_pinned_slab_alloc(
    uint64_t nbytes,
    int32_t register_cuda,
    void** handle_out,
    void** host_ptr_out,
    uint64_t* dev_ptr_out,
    int32_t* used_hugepages_out
);

AYAKA_API int32_t ayaka_pinned_slab_free(void* handle);

AYAKA_API int32_t ayaka_doorbell_alloc(void** handle_out, uint64_t** host_ptr_out);
AYAKA_API int32_t ayaka_doorbell_free(void* handle);
AYAKA_API int32_t ayaka_doorbell_stream_signal(
    void* handle,
    int32_t slot_index,
    uint64_t value,
    void* stream
);
AYAKA_API int32_t ayaka_doorbell_stream_wait(
    void* handle,
    int32_t slot_index,
    uint64_t target_value,
    void* stream
);

/* Breakthrough 1: Zero-HBM Compute-in-Finish Cold SealKV Attention directly in SMEM
 * from pinned Host/UVA 4 KiB Super-Page slabs, with optional online-softmax merge against
 * Hot VRAM Sink/Window attention (hot_o, hot_m, hot_l).
 */
AYAKA_API int32_t ayaka_sealkv_cold_smem_attention(
    const void* q,
    const uint8_t* cold_k_slab,
    const uint8_t* cold_v_slab,
    const int32_t* cold_offsets,
    const float* signs,
    const float* hot_o,
    const float* hot_m,
    const float* hot_l,
    void* out,
    float* out_m,
    float* out_l,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t k_aligned_stride,
    int32_t v_aligned_stride,
    int32_t k_bits,
    int32_t v_bits,
    int32_t dtype,
    float scale,
    void* stream
);

/* FlashCore v2: GQA-Tiled, Register-Prefetched Double-Buffered Zero-HBM Cold Attention
 * directly over interleaved SuperPageV2 UVA slabs with v1 & v2 pair codec support and
 * exact in-place online-softmax merge (hot_o may alias out!).
 */
AYAKA_API int32_t ayaka_sealkv_cold_smem_attention_v2(
    const void* q,
    const uint8_t* cold_superpage_slab,
    const int32_t* cold_slot_ids,
    const int32_t* cold_counts,
    const float* signs,
    const void* hot_o,
    const float* hot_m,
    const float* hot_l,
    void* out,
    float* out_m,
    float* out_l,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_cold_per_req,
    int32_t superpage_bytes,
    int32_t k_format,
    int32_t v_format,
    int32_t dtype,
    float scale,
    void* stream
);

/* FlashCore v2: Zero-sync on-GPU Query Blend + RoPE + RHT (with pre-RHT norms & MLA 576),
 * Mapped Read Cmd Emitter (with HBM union & cross-batch dedup), Online PI/EMA Controllers,
 * and Zero-Sync Conditional UVA->HBM Promotion (100% CUDA-Graph-safe).
 */
AYAKA_API int32_t ayaka_flashcore_query_blend_rht(
    const void* q_est_pre,
    const float* q_prev_pre,
    const float* d_gamma,
    const float* signs,
    const float* cos_sin_cache,
    const int32_t* positions,
    const int32_t* req_slots,
    float* q_rot_out,
    float* q_rope_norm_out,
    float* q_nope_norm_out,
    int32_t batch,
    int32_t idx_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t max_prev_slots,
    int32_t dtype,
    void* stream
);

AYAKA_API int32_t ayaka_flashcore_emit_read_cmd(
    const int32_t* selected_logical,
    const int32_t* selected_counts,
    const int32_t* index_block_table,
    const int32_t* hbm_block_table,
    const uint8_t* is_resident,
    const uint64_t* d_index_to_arena_off,
    uint64_t cmd_dev_addr,
    int32_t* cand_logical_out,
    int32_t* cand_index_ids_out,
    int32_t* cand_phys_or_slot_out,
    uint8_t* cand_is_uva_out,
    int32_t* cand_counts_out,
    int32_t* d_issued_misses_out,
    int32_t batch,
    int32_t capacity,
    int32_t width,
    int32_t pool_blocks,
    int32_t max_cands,
    int32_t bank_slot_base,
    int32_t bank_slot_cap,
    uint32_t superpage_bytes,
    void* stream
);

AYAKA_API int32_t ayaka_flashcore_update_controllers(
    const void* q_real_pre,
    const void* q_est_pre,
    float* q_prev_pre,
    const int32_t* req_slots,
    float* d_gamma,
    float* d_alpha,
    float* d_integral,
    int32_t* d_issued_misses,
    int32_t* d_survived,
    int64_t* d_reselect_swaps_total,
    int32_t batch,
    int32_t row_elems,
    int32_t max_prev_slots,
    int32_t dtype_real,
    int32_t dtype_est,
    float target_misses,
    float tau_max,
    void* stream
);

AYAKA_API int32_t ayaka_flashcore_promote_uva_slots(
    const uint8_t* uva_superpage_slab,
    const int32_t* promo_uva_slots,
    const int32_t* admit_hbm_slots,
    const int32_t* promo_counts,
    uint8_t* sealed_k_layer,
    uint8_t* sealed_v_layer,
    int32_t batch,
    int32_t max_promos,
    int32_t num_sealed_blocks,
    int32_t num_kv_heads,
    int32_t k_record_bytes,
    int32_t v_record_bytes,
    int32_t superpage_bytes,
    int32_t total_ring_slots,
    void* stream
);

/* CUDA-Graph-safe guard: if pinned UVA doorbell error_code != 0, zero cold_counts and promo_counts
 * so corrupted NVMe SuperPages cannot enter cold attention or be promoted into HBM cache. */
AYAKA_API int32_t ayaka_flashcore_guard_io_error(
    uint64_t doorbell_error_dev_ptr,
    int32_t* cold_counts,
    int32_t* promo_counts,
    int32_t batch,
    void* stream
);

/* Breakthrough 1: Zero-HBM 4 KiB Super-Page LUT-3 linear path (pinned UVA slab -> SMEM). */
AYAKA_API int32_t ayaka_lut3_superpage_linear(
    const void* x,
    const int32_t* qweight_slab,
    const void* scales_slab,
    const float* lut,
    const void* bias,
    void* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size,
    int32_t dtype,
    void* stream
);

/* Wave P1: 1-Launch Fused QKV Split + Optional Head QK-RMSNorm + RoPE + KV Cache Store. */
AYAKA_API int32_t ayaka_fused_qkv_qknorm_rope_store(
    const void* qkv,
    const void* q_norm_w,
    const void* k_norm_w,
    const float* cos_sin_cache,
    const int64_t* positions,
    const int64_t* slot_mapping,
    void* q_out,
    void* k_cache,
    void* v_cache,
    int32_t num_rows,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t interleaved,
    int32_t block_size,
    int32_t layout,
    int32_t dtype,
    int32_t is_fp8_cache,
    float eps,
    float k_scale,
    float v_scale,
    void* stream
);

/* Variant accepting int32 positions directly (zero int32->int64 cast per layer). */
AYAKA_API int32_t ayaka_fused_qkv_qknorm_rope_store_i32pos(
    const void* qkv,
    const void* q_norm_w,
    const void* k_norm_w,
    const float* cos_sin_cache,
    const int32_t* positions,
    const int64_t* slot_mapping,
    void* q_out,
    void* k_cache,
    void* v_cache,
    int32_t num_rows,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t interleaved,
    int32_t block_size,
    int32_t layout,
    int32_t dtype,
    int32_t is_fp8_cache,
    float eps,
    float k_scale,
    float v_scale,
    void* stream
);

/* Wave P1: Native CUDA Fused Add+RMSNorm, RMSNorm, Fused SiLU+Mul, ArgMax, and L2 Persistence. */
AYAKA_API int32_t ayaka_fused_add_rms_norm(
    void* x,
    void* residual,
    const void* weight,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    int32_t dtype,
    void* stream
);

AYAKA_API int32_t ayaka_fused_rms_norm(
    const void* x,
    const void* weight,
    void* out,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    int32_t dtype,
    void* stream
);

AYAKA_API int32_t ayaka_fused_add_rms_norm_offset(
    void* x,
    void* residual,
    const void* weight,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    float weight_offset,
    int32_t dtype,
    void* stream
);

AYAKA_API int32_t ayaka_fused_rms_norm_offset(
    const void* x,
    const void* weight,
    void* out,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    float weight_offset,
    int32_t dtype,
    void* stream
);

AYAKA_API int32_t ayaka_fused_gated_rms_norm(
    const void* x,
    const void* z,
    const void* weight,
    void* out,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    int32_t dtype,
    void* stream
);

AYAKA_API int32_t ayaka_fused_gdn_gate(
    const void* a,
    const void* b,
    const void* a_log,
    const void* dt_bias,
    float* g_out,
    float* beta_out,
    int32_t num_rows,
    int32_t num_heads,
    int32_t ab_dtype,
    int32_t param_dtype,
    void* stream
);

AYAKA_API int32_t ayaka_fused_moe_route(
    const void* logits,
    float* weights_out,
    int32_t* ids_out,
    int32_t num_rows,
    int32_t num_experts,
    int32_t top_k,
    int32_t renormalize,
    int32_t dtype,
    void* stream
);

AYAKA_API int32_t ayaka_fused_moe_weighted_sum(
    const void* values,
    const float* weights,
    void* out,
    int32_t num_rows,
    int32_t top_k,
    int32_t hidden_size,
    int32_t dtype,
    void* stream
);

AYAKA_API int32_t ayaka_fused_silu_and_mul(
    const void* gate_up,
    void* out,
    int32_t num_rows,
    int32_t inter_size,
    int32_t dtype,
    void* stream
);

/* Philox-4x32-10, counter (position low, position high, stream_id, sequence).
 * All arrays are contiguous on the current device. sequences is int32 or int64.
 * out receives the high 24 bits of word zero scaled by 2^-24. */
AYAKA_API int32_t ayaka_sampling_uniform(
    const int64_t* seeds, const int64_t* positions, const void* sequences, float* out,
    int32_t rows, int32_t sequence_bytes, int32_t stream_id, void* stream
);

/* Canonically sorted, temperature-scaled float logits and int64 token ids [rows,vocab].
 * Parameters and out are contiguous [rows]. u is supplied by the caller, in [0,1).
 * Workspace holds rows * (ceil(vocab/1024) + 2) doubles. Max vocab is 262144.
 * Optional logprobs is float [rows,vocab] in token order. Buffers must be disjoint. */
AYAKA_API int32_t ayaka_fused_sample(
    const float* sorted, const int64_t* ids, const float* temperature, const int32_t* top_k,
    const float* top_p, const float* min_p, const float* u, int64_t* out, float* logprobs,
    double* workspace, int32_t rows, int32_t vocab, void* stream
);

/* Scratch bytes needed by ayaka_hist_sample for (rows, vocab) on the current CUDA device.
 * Also reports the number of self-resetting int32 counters needed (0 when single-CTA fused). */
AYAKA_API int64_t ayaka_hist_sample_workspace_bytes(
    int32_t rows, int32_t vocab, int32_t* counter_count
);

/* Zero-sort canonical Philox-4x32-10 sampler over unsorted [rows, vocab] logits (BF16/FP16/FP32).
 * Uses a 1024-bin piecewise Q24-per-bin associative histogram + in-SMEM canonical bitonic sort
 * (with 256-way radix sub-binning for flat/tied bins). Batch-invariant across split counts,
 * zero cooperative launch, zero cudaMemsetAsync inside CUDA graphs. */
AYAKA_API int32_t ayaka_hist_sample(
    const void* logits, int64_t row_stride, int32_t dtype,
    const float* temperature, const int32_t* top_k, const float* top_p, const float* min_p,
    const float* u, int64_t* out, float* logprobs,
    void* workspace, int32_t* counters, int32_t rows, int32_t vocab, void* stream
);

AYAKA_API int32_t ayaka_fused_argmax(
    const void* logits,
    int64_t* out,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t dtype,
    void* stream
);

AYAKA_API int32_t ayaka_set_l2_persist_window(
    void* base_ptr,
    uint64_t num_bytes,
    float hit_ratio,
    void* stream
);

AYAKA_API int32_t ayaka_reset_l2_persist_window(void* stream);

/* Wave P3: Runtime CPUID-Dispatched Multi-Threaded CPU SIMD GEMM & NUMA Pinning. */
AYAKA_API int32_t ayaka_cpu_simd_level(void);

AYAKA_API int32_t ayaka_cpu_bf16_gemv(
    const float* x,
    const uint16_t* w_bf16,
    const float* bias,
    float* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t num_threads
);

/* Wave 2A: Single-slab batch H2D copy and native PagedExpertPool controller. */
AYAKA_API void* ayaka_alloc_pinned_host(uint64_t nbytes);
AYAKA_API void ayaka_free_pinned_host(void* ptr);

AYAKA_API int32_t ayaka_batch_copy_slabs(
    void* dst_slab_base,
    const void* src_slab_base,
    const int32_t* dst_slots,
    const int32_t* src_eids,
    int32_t count,
    int64_t slab_bytes,
    void* stream
);

/* half_life: a use counts half as much after half_life * capacity more uses of any expert. */
AYAKA_API void* ayaka_paged_pool_create(
    int32_t capacity,
    int32_t num_layers,
    int32_t num_experts,
    float half_life
);

AYAKA_API void ayaka_paged_pool_destroy(void* handle);

AYAKA_API void ayaka_paged_pool_clear(void* handle);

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
);

AYAKA_API int32_t ayaka_paged_pool_pull_state(
    void* handle,
    int32_t* key_to_slot,
    double* scores,
    int64_t* last_touch,
    int64_t* step_clock_out,
    int64_t* hits_out,
    int64_t* misses_out,
    int64_t* evictions_out
);

AYAKA_API int32_t ayaka_paged_pool_get_counters(
    void* handle,
    int32_t* occupied_out,
    int32_t* pinned_out,
    int64_t* hits_out,
    int64_t* misses_out,
    int64_t* evictions_out
);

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
);

/* Copies `count` integers with a kernel; either side may be pinned host memory. */
AYAKA_API int32_t ayaka_copy_i32(const int32_t* src, int32_t* dst, int32_t count, void* stream);

/* Copies rows `ids` of a table in pinned host memory to `out` [rows, row_bytes] on the device. The
 * kernel reads them over the bus itself, so the ids never travel to the host. id_bytes is 4 or 8,
 * row_bytes a multiple of 8. Returns -2 if the device cannot address the table. */
AYAKA_API int32_t ayaka_gather_host_rows(
    const void* table,
    const void* ids,
    void* out,
    int32_t rows,
    int32_t row_bytes,
    int32_t id_bytes,
    void* stream
);
/* For every row r with marks[r] != 0: waits until the host has set ready[r], then copies row r of
 * host_rows to `out`. host_rows and ready are pinned, marks and out are on the device; row_bytes is
 * a multiple of 8. The host must set every flag that is waited for, or the stream never ends. */
AYAKA_API int32_t ayaka_merge_host_rows(
    const void* host_rows,
    const int32_t* ready,
    const int32_t* marks,
    void* out,
    int32_t rows,
    int32_t row_bytes,
    void* stream
);

/* Unified weight format enum shared across WeightStore, PagedExpertPool, GPU MoE, and HostExperts. */
typedef enum AyakaWeightFormat {
    AYAKA_WFMT_FP32           = 0, /* 4.0000 B/elem, no scale */
    AYAKA_WFMT_BF16           = 1, /* 2.0000 B/elem, no scale */
    AYAKA_WFMT_FP16           = 2, /* 2.0000 B/elem, no scale */
    AYAKA_WFMT_FP8_BLOCK128   = 3, /* 1.0002 B/elem: E4M3 + FP32 scale / 128x128 */
    AYAKA_WFMT_FP8_CHANNEL    = 4, /* 1.00xx B/elem: E4M3 + FP32 scale / row */
    AYAKA_WFMT_INT4_G128_SYM  = 5, /* 0.5156 B/elem: packed_k u4 (zp=8) + compute_dtype scale / G */
    AYAKA_WFMT_INT4_G128_ASYM = 6, /* 0.5234 B/elem: packed_k u4 + compute_dtype scale + u8 zp / G */
    AYAKA_WFMT_MXFP4_BLK32    = 7, /* 0.5313 B/elem: E2M1 packed + UE8M0 scale / 32 */
    AYAKA_WFMT_NVFP4_BLK16    = 8, /* 0.5625 B/elem: E2M1 packed + FP8-E4M3 scale / 16 + FP32 global */
} AyakaWeightFormat;

/* INT4 GEMV packing layouts for ayaka_int4_gemv. */
typedef enum AyakaInt4Packing {
    AYAKA_INT4_PACKED_K_U8ZP  = 0, /* qweight [N, K/8] i32, scales [N, K/G], qzeros [N, K/G] u8 */
    AYAKA_INT4_PACKED_K_I32ZP = 1, /* qweight [N, K/8] i32, scales [N, K/G], qzeros [N, K/G/8] i32 */
    AYAKA_INT4_MARLIN_I32ZP   = 2, /* qweight [K/8, N] i32, scales [K/G, N], qzeros [K/G, N/8] i32 */
} AyakaInt4Packing;

/* Self-describing expert slab layout shared by WeightStore, PagedExpertPool, GPU MoE, and HostExperts.
 * compute_dtype uses AyakaDType: 0 = BF16, 1 = FP16, 2 = FP32. */
typedef struct AyakaExpertLayoutV2 {
    int32_t format;               /* AyakaWeightFormat */
    int32_t compute_dtype;        /* AyakaDType (0=BF16, 1=FP16, 2=FP32) */
    int32_t hidden;
    int32_t inner;
    int32_t group_size;           /* 0 (float/channel), 128 (FP8 blk / INT4), 32 (MXFP4), 16 (NVFP4) */
    int32_t zp_offset;            /* 0 or 1 (GPTQ v1) */
    int64_t slab_bytes;           /* 16-byte aligned total size of 1 expert */
    int64_t gate_up_at;
    int64_t gate_up_scale_at;     /* -1 if unused */
    int64_t gate_up_zp_at;        /* -1 if unused */
    int64_t down_at;
    int64_t down_scale_at;        /* -1 if unused */
    int64_t down_zp_at;           /* -1 if unused */
    float   gate_up_global_scale; /* NVFP4 tensor scale (1.0f else) */
    float   down_global_scale;    /* NVFP4 tensor scale (1.0f else) */
} AyakaExpertLayoutV2;

/* Threads that evaluate block-FP8 experts from their slabs in host memory; `threads` counts the
 * calling one. The offsets say where the parts of an expert lie in its slab: gate_up is
 * [2 * inner, hidden] and down [hidden, inner], both with a float32 scale per 128 x 128 block. */
AYAKA_API void* ayaka_host_experts_create(
    int32_t hidden,
    int32_t inner,
    int64_t gate_up_at,
    int64_t down_at,
    int64_t gate_up_scale_at,
    int64_t down_scale_at,
    int32_t threads
);
/* Format-polymorphic HostExperts creator accepting any AyakaWeightFormat in AyakaExpertLayoutV2. */
AYAKA_API void* ayaka_host_experts_create_v2(
    const AyakaExpertLayoutV2* layout,
    int32_t threads
);
AYAKA_API void ayaka_host_experts_destroy(void* handle);

/* out [experts, rows, hidden] = every expert applied to x [rows, hidden], both BF16; rows <= 8. */
AYAKA_API int32_t ayaka_host_experts_run(
    void* handle,
    const void* const* slabs,
    int32_t experts,
    const uint16_t* x,
    int32_t rows,
    uint16_t* out
);

/* Format- and dtype-polymorphic version of ayaka_host_experts_run; x and out use layout.compute_dtype. */
AYAKA_API int32_t ayaka_host_experts_run_v2(
    void* handle,
    const void* const* slabs,
    int32_t experts,
    const void* x,
    int32_t rows,
    void* out
);

/* One layer of a step that ayaka_paged_replay_run replays. The arrays are pinned. */
typedef struct AyakaPagedStage {
    int32_t layer;          /* layer of the pool */
    int32_t rows;           /* rows the graphs were captured for */
    int32_t top_k;          /* experts per row */
    int32_t hint_stages;    /* later stages the hints are for, 0 = no hints */
    int32_t hint_k;         /* hinted experts per row and stage, best first */
    int32_t reserved;
    int32_t* routed;        /* [rows, top_k] experts, written by `graph` */
    int32_t* chosen;        /* [rows, top_k] their slots, read by the graph after it; with `x`
                               followed by [rows, top_k] marks: 1 = the host evaluates the route */
    int32_t* hints;         /* [hint_stages, rows, hint_k] experts, written by `graph` */
    const void* host_slab;  /* the layer's experts in pinned memory */
    void* graph;            /* cudaGraphExec_t that routes the layer */
    const void* x;          /* [rows, hidden] compute_dtype input of the experts, written by
                               `graph`; NULL if the host evaluates none */
    void* values;           /* [rows, top_k, hidden] compute_dtype outputs of marked routes */
    int32_t* ready;         /* [rows, top_k] set to 1 once the output is there */
    const void* const* host_slabs; /* optional [E] per-expert RAM pointers (placed weights);
                                      NULL when contiguous host_slab is used */
} AyakaPagedStage;

/* The copies into the slots of `pool`, on their own stream. Prefetches go in chunks. */
AYAKA_API void* ayaka_expert_dma_create(
    void* pool,
    void* device_slab,
    int64_t slab_bytes,
    int64_t chunk_bytes,
    void* stream
);
AYAKA_API void ayaka_expert_dma_destroy(void* handle);

/* Lets the replays of stages with `x` evaluate missing experts on `host_experts` (from
 * ayaka_host_experts_create, NULL to stop). They are then copied in the background, and only over
 * an expert that is used less. */
AYAKA_API void ayaka_expert_dma_set_host(void* handle, void* host_experts);

/* Enables or disables a 2-chunk pinned host bounce buffer for unpinned (mmap) host slabs.
 * Returns 0 on success, non-zero if pinned buffer or event allocation fails. */
AYAKA_API int32_t ayaka_expert_dma_set_bounce(void* handle, int32_t enable);

/* Of all replays: runs, ns waiting for ids, ns from ids to launch, stages that waited for a copy;
 * experts copied ahead, of these used, of these late, evicted unused; experts evaluated on the
 * host, ns spent on them, experts copied in the background after that.
 */
AYAKA_API int32_t ayaka_expert_dma_stats(void* handle, int64_t* out, int32_t count);

AYAKA_API void* ayaka_paged_replay_create(
    void* dma,
    const AyakaPagedStage* stages,
    int32_t num_stages
);
AYAKA_API void ayaka_paged_replay_destroy(void* handle);

/* Launches the graph of every stage in order and stages its experts. On return the experts of the
 * last stage are ready for the graph after it, which the caller launches on `compute_stream`.
 * Returns 0; -1 bad argument, -2 bad expert id, -3 too few slots, -4 a copy failed, -5 a launch
 * failed, -6 the compute stream failed.
 */
AYAKA_API int32_t ayaka_paged_replay_run(void* handle, int32_t rows, void* compute_stream);

/* Shared pinned control header for monolithic 1-graph paged expert replay (32 bytes). */
typedef struct AyakaMonoHeader {
    int32_t step_seq;     /* monotonically increasing step id (>= 1), written by host before launch */
    int32_t active_rows;  /* active rows in this step (<= captured rows) */
    int32_t done_seq;     /* written to step_seq by ayaka_mono_step_done at end of graph */
    int32_t pad0;
    int64_t step_hits;    /* total GPU hit routes accumulated across all stages in this step */
    int64_t step_misses;  /* total GPU miss routes accumulated across all stages in this step */
} AyakaMonoHeader;

/* One MoE layer inside a single monolithic CUDA graph (ayaka_mono_replay_run). */
typedef struct AyakaMonoStage {
    int32_t layer;
    int32_t rows;
    int32_t top_k;
    int32_t mode;          /* 0 = DMA-on-miss, 1 = host-compute-on-miss */
    int32_t* doorbell;     /* pinned scalar: GPU writes step_seq only when miss_count > 0 */
    int32_t* routed;       /* pinned [rows * top_k]: GPU writes routed ids only on miss */
    int32_t* chosen;       /* pinned [rows * top_k]: host writes final slots in mode 0 */
    int32_t* updates;      /* pinned [1 + 4 * rows * top_k]: (key, slot) updates in mode 0 */
    int32_t* ready;        /* pinned [rows * top_k]: host writes step_seq once ready */
    const void* x;         /* shared pinned [rows, hidden] compute_dtype input (mode 1) */
    void* values;          /* shared pinned [rows * top_k, hidden] compute_dtype output (mode 1) */
    const void* host_slab; /* optional contiguous [E, slab_bytes] pinned host slab */
    const void* const* host_slabs; /* optional [E] per-expert RAM pointers (placed weights) */
} AyakaMonoStage;

/* In-graph GPU slot lookup for one MoE layer. On 100% hit: writes slots_gpu/marks_gpu, sets
 * *d_has_miss = 0, and returns with zero PCIe writes and zero host wake. On miss: copies routed
 * ids (and x_gpu if non-NULL) to pinned mailbox and rings *pinned_doorbell = hdr->step_seq. */
AYAKA_API int32_t ayaka_mono_stage_route(
    const int32_t* d_key_to_slot,
    const void* ids_gpu,
    const void* x_gpu,
    int32_t* slots_gpu,
    int32_t* marks_gpu,
    int32_t* d_has_miss,
    int64_t* d_step_counters,
    int32_t* d_gpu_hits,
    void* hdr_pinned,
    int32_t* pinned_doorbell,
    int32_t* pinned_routed,
    void* pinned_x,
    int32_t layer_base,
    int32_t num_experts,
    int32_t max_rows,
    int32_t top_k,
    int32_t id_bytes,
    int32_t row_bytes,
    void* stream
);

/* In-graph DMA-miss waiter (mode 0). Returns immediately when *d_has_miss == 0; otherwise waits
 * for *pinned_ready == hdr->step_seq, loads slots_gpu from pinned_chosen, and applies slot table
 * updates to d_key_to_slot on device. */
AYAKA_API int32_t ayaka_mono_wait_dma(
    int32_t* d_key_to_slot,
    int32_t* slots_gpu,
    const int32_t* d_has_miss,
    void* hdr_pinned,
    const int32_t* pinned_ready,
    const int32_t* pinned_chosen,
    const int32_t* pinned_updates,
    int32_t total_routes,
    void* stream
);

/* In-graph host-compute merger (mode 1). Returns immediately when *d_has_miss == 0; otherwise
 * waits for pinned_ready[r] == hdr->step_seq on marked routes and copies pinned values to out. */
AYAKA_API int32_t ayaka_mono_merge_host_rows(
    const void* host_rows_pinned,
    const int32_t* ready_pinned,
    const int32_t* marks_gpu,
    const int32_t* d_has_miss,
    void* hdr_pinned,
    void* out_gpu,
    int32_t rows,
    int32_t row_bytes,
    void* stream
);

/* Flushes d_step_counters into hdr_pinned and signals hdr_pinned->done_seq = step_seq. */
AYAKA_API int32_t ayaka_mono_step_done(void* hdr_pinned, int64_t* d_step_counters, void* stream);

AYAKA_API void* ayaka_mono_replay_create(
    void* dma,
    void* graph_exec,
    void* hdr_pinned,
    int32_t* d_key_to_slot,
    int32_t* d_gpu_hits,
    int32_t* h_gpu_hits_pinned,
    const AyakaMonoStage* stages,
    int32_t num_stages
);
AYAKA_API void ayaka_mono_replay_destroy(void* handle);
AYAKA_API int32_t ayaka_mono_replay_run(void* handle, int32_t rows, void* compute_stream);
AYAKA_API int32_t ayaka_mono_absorb_hits(
    void* pool_handle,
    int32_t* d_gpu_hits,
    int32_t* h_gpu_hits_pinned,
    void* stream
);

AYAKA_API int32_t ayaka_cpu_lut3_linear(
    const float* x,
    const int32_t* qweight,
    const float* scales,
    const float* lut,
    const float* bias,
    float* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size,
    int32_t num_threads
);

AYAKA_API int32_t ayaka_mxfp4_gemm(
    const void* x, const uint8_t* blocks, const uint8_t* scales, void* out,
    int32_t m, int32_t n, int32_t k, int32_t dtype, void* stream
);

/* Batched per-route MXFP4 linear: x [num_routes, k], blocks [num_routes, n, k/32, 16],
 * scales [num_routes, n, k/32] -> out [num_routes, n] in a single kernel launch. */
AYAKA_API int32_t ayaka_mxfp4_routed_linear(
    const void* x, const uint8_t* blocks, const uint8_t* scales, void* out,
    int32_t num_routes, int32_t n, int32_t k, int32_t dtype, void* stream
);

/* Indexed paged MXFP4 MoE decode with slot == 0 early exit. */
AYAKA_API int32_t ayaka_mxfp4_indexed_moe(
    const void* x,
    const uint8_t* gate_up_blocks,
    const uint8_t* gate_up_scales,
    const uint8_t* down_blocks,
    const uint8_t* down_scales,
    const int32_t* token_ids,
    const int32_t* slot_ids,
    void* act_buf,
    void* out,
    int32_t num_routes,
    int32_t hidden,
    int32_t inner,
    int64_t xs0,
    int64_t gu_ws0,
    int64_t gu_ss0,
    int64_t dn_ws0,
    int64_t dn_ss0,
    int32_t dtype_code,
    void* stream
);

/* NVFP4 (E2M1 packed + FP8-E4M3FN block-16 scales + FP32 global_scale) GEMV (M=1..4) and GEMM (M>4). */
AYAKA_API int32_t ayaka_nvfp4_gemm(
    const void* x,
    const uint8_t* blocks,
    const uint8_t* scales,
    float global_scale,
    const void* bias,
    void* out,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t dtype_code,
    void* stream
);

/* Indexed paged NVFP4 MoE decode with slot == 0 early exit. */
AYAKA_API int32_t ayaka_nvfp4_indexed_moe(
    const void* x,
    const uint8_t* gate_up_blocks,
    const uint8_t* gate_up_scales,
    float gate_up_global_scale,
    const uint8_t* down_blocks,
    const uint8_t* down_scales,
    float down_global_scale,
    const int32_t* token_ids,
    const int32_t* slot_ids,
    void* act_buf,
    void* out,
    int32_t num_routes,
    int32_t hidden,
    int32_t inner,
    int64_t xs0,
    int64_t gu_ws0,
    int64_t gu_ss0,
    int64_t dn_ws0,
    int64_t dn_ss0,
    int32_t dtype_code,
    void* stream
);

/* Dense FP32 [M,K] x [N,K]^T + optional [N] bias. X and W must be 16-byte
 * aligned, K a multiple of four. The reduction order is independent of M. */
AYAKA_API int32_t ayaka_linear_f32(
    const float* x,
    const float* w,
    const float* bias,
    float* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    void* stream
);

/* Vectorized float/BF16/FP16 GEMV (M=1..4) and indexed paged MoE (with slot=0 skip). */
AYAKA_API int32_t ayaka_float_gemv(
    const void* x,
    const void* w,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int32_t dtype_code,
    void* stream
);

AYAKA_API int32_t ayaka_float_indexed_moe(
    const void* x,
    const void* gate_up,
    const void* down,
    const int32_t* token_ids,
    const int32_t* slot_ids,
    void* act_buf,
    void* out,
    int32_t num_routes,
    int32_t hidden,
    int32_t inner,
    int64_t xs0,
    int64_t gu_ws0,
    int64_t dn_ws0,
    int32_t dtype_code,
    void* stream
);

/* Vectorized uint4 FP8 per-channel GEMV (M=1..4) and indexed paged MoE (with slot=0 skip). */
AYAKA_API int32_t ayaka_fp8_channel_gemv(
    const void* x,
    const void* w,
    const float* scale,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int32_t dtype_code,
    void* stream
);

AYAKA_API int32_t ayaka_fp8_channel_indexed_moe(
    const void* x,
    const void* gate_up,
    const float* gate_up_scale,
    const void* down,
    const float* down_scale,
    const int32_t* token_ids,
    const int32_t* slot_ids,
    void* act_buf,
    void* out,
    int32_t num_routes,
    int32_t hidden,
    int32_t inner,
    int64_t xs0,
    int64_t gu_ws0,
    int64_t gu_ss0,
    int64_t dn_ws0,
    int64_t dn_ss0,
    int32_t dtype_code,
    void* stream
);

/* Vectorized INT4 W4A16 GEMV (M=1..4, packed_k & marlin/gptq, sym/asym) and indexed MoE (slot=0 skip). */
AYAKA_API int32_t ayaka_int4_gemv(
    const void* x,
    const int32_t* qweight,
    const void* scales,
    const void* qzeros,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int32_t group_size,
    int32_t packing,
    int32_t symmetric,
    int32_t zp_offset,
    int32_t dtype_code,
    void* stream
);

/* INT4 W4A16 product for any number of rows, on Tensor Cores: arguments and layouts of ayaka_int4_gemv, BF16 or
 * FP16 only. Group sizes are multiples of 32; x and qweight are aligned to 16 bytes; marlin / gptq weights need
 * n_dim % 4 == 0. Returns -1 for anything else. */
AYAKA_API int32_t ayaka_int4_gemm(
    const void* x,
    const int32_t* qweight,
    const void* scales,
    const void* qzeros,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int32_t group_size,
    int32_t packing,
    int32_t symmetric,
    int32_t zp_offset,
    int32_t dtype_code,
    void* stream
);

/* Products for 5 to 32 rows can split their tiles along k, so that a narrow weight keeps the whole GPU busy. The
 * blocks of a tile meet in scratch memory and the last one adds up, in one launch and always in the same order.
 *
 * ayaka_split_workspace_bytes says how much memory that takes on the current device and how many bytes at its start
 * are counters. It is the same for every product, or 0 for one that is not split. The caller sets the counters to zero once; every launch leaves them at zero.
 * The memory is aligned to 128 bytes, and launches that share it must run one after the other, so each stream has its
 * own. Without it (NULL, 0) the _ex functions do the same as the ones they extend. */
AYAKA_API int64_t ayaka_split_workspace_bytes(int32_t m, int32_t n, int32_t k, int64_t* counter_bytes);
AYAKA_API int32_t ayaka_int4_gemm_ex(
    const void* x,
    const int32_t* qweight,
    const void* scales,
    const void* qzeros,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int32_t group_size,
    int32_t packing,
    int32_t symmetric,
    int32_t zp_offset,
    int32_t dtype_code,
    void* workspace,
    int64_t workspace_bytes,
    void* stream
);
AYAKA_API int32_t ayaka_mxfp4_gemm_ex(
    const void* x, const uint8_t* blocks, const uint8_t* scales, void* out,
    int32_t m, int32_t n, int32_t k, int32_t dtype, void* workspace, int64_t workspace_bytes, void* stream
);
AYAKA_API int32_t ayaka_lut2_4d_gemm_ex(
    const void* x, const uint8_t* codes, const void* scales, const void* table,
    void* out, int32_t m, int32_t n, int32_t k, int32_t group, int32_t dtype, void* workspace, int64_t workspace_bytes, void* stream
);
AYAKA_API int32_t ayaka_lut3_linear_ex(
    const void* x,
    const int32_t* qweight,
    const void* scales,
    const float* lut,
    const void* bias,
    void* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size,
    int32_t dtype,
    void* workspace,
    int64_t workspace_bytes,
    void* stream
);

AYAKA_API int32_t ayaka_int4_indexed_moe(
    const void* x,
    const int32_t* gate_up,
    const void* gate_up_scale,
    const uint8_t* gate_up_zp,
    const int32_t* down,
    const void* down_scale,
    const uint8_t* down_zp,
    const int32_t* token_ids,
    const int32_t* slot_ids,
    void* act_buf,
    void* out,
    int32_t num_routes,
    int32_t hidden,
    int32_t inner,
    int32_t group_size,
    int32_t symmetric,
    int32_t zp_offset,
    int64_t xs0,
    int64_t gu_ws0,
    int64_t gu_ss0,
    int64_t gu_zs0,
    int64_t dn_ws0,
    int64_t dn_ss0,
    int64_t dn_zs0,
    int32_t dtype_code,
    void* stream
);

AYAKA_API int32_t ayaka_lut2_4d_gemm(
    const void* x, const uint8_t* codes, const void* scales, const void* table,
    void* out, int32_t m, int32_t n, int32_t k, int32_t group, int32_t dtype, void* stream
);

/* Vectorized uint4 FP8 block-128x128 GEMV (M=1..4, BF16/FP16) and indexed paged MoE (with slot=0 skip). */
AYAKA_API int32_t ayaka_fp8_block128_gemv(
    const void* x,
    const void* w,
    const float* scale,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int64_t stride_sn,
    int64_t stride_sk,
    int32_t dtype_code,
    void* stream
);

/* The same product for any number of rows, on Tensor Cores. Activations keep their 16 bits. k_dim is a multiple of
 * 16; x and w are aligned to 16 bytes. Returns -1 for anything else. */
AYAKA_API int32_t ayaka_fp8_block128_gemm(
    const void* x,
    const void* w,
    const float* scale,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int64_t stride_sn,
    int64_t stride_sk,
    int32_t dtype_code,
    void* stream
);

/* The same product with activations rounded to FP8 first, for SM 8.9 and newer; the caller checks the device. Every
 * 128 activations of a row get a scale of their own. k_dim is a multiple of 128. `scratch` holds the rounded
 * activations: ayaka_fp8_block128_scratch_bytes(m_dim, k_dim) bytes, aligned to 16. Two launches on `stream`. */
AYAKA_API int64_t ayaka_fp8_block128_scratch_bytes(int32_t m_dim, int32_t k_dim);
AYAKA_API int32_t ayaka_fp8_block128_gemm_fp8(
    const void* x,
    const void* w,
    const float* scale,
    const void* bias,
    void* out,
    void* scratch,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int64_t stride_sn,
    int64_t stride_sk,
    int32_t dtype_code,
    void* stream
);

AYAKA_API int32_t ayaka_fp8_indexed_moe(
    const void* x,
    const void* gate_up,
    const float* gate_up_scale,
    const void* down,
    const float* down_scale,
    const int32_t* token_ids,
    const int32_t* slot_ids,
    void* act_buf,
    void* out,
    int32_t num_routes,
    int32_t hidden,
    int32_t inner,
    int64_t xs0,
    int64_t gu_ws0,
    int64_t gu_ss0,
    int64_t gu_ss1,
    int64_t dn_ws0,
    int64_t dn_ss0,
    int64_t dn_ss1,
    int32_t dtype_code,
    void* stream
);

/* Universal multi-precision exact PrunedHead (B = 1..4):
 *   - 2-Stage Strided Block-RHT (H_256 x 2), adaptive q_int8/q_int16 (H < 4096) or full q_int16 (H >= 4096)
 *   - Tier-0 hot-vocab exact seed + Stage-3 re-seed + parallel 256-thread finalize
 *   - Warp-per-row vectorized uint4 Stage-5 verifier (all 9 formats, FP32 bit-exact with float_gemv)
 *   - Shared lane-swizzled plane0..3 (b1 XOR+POPC on SM80..90a; s8 Tensor Core on SM100/120 Blackwell)
 *   - Optional llguidance token bitmask fast-path + exact min_p pruning mode (top_k == 0)
 * state: batch * AYAKA_PRUNED_HEAD_ROW_STATE_BYTES bytes; int32 at offset 5 of each row counts Pass-5 rows. */
#define AYAKA_PRUNED_HEAD_MAX_TOPK 64
#define AYAKA_PRUNED_HEAD_MAX_BATCH 4
#define AYAKA_PRUNED_HEAD_ROW_STATE_BYTES 1024
#define AYAKA_PRUNED_HEAD_MINP_MAX_CANDS 512
AYAKA_API int64_t ayaka_pruned_head_work_bytes(
    int32_t vocab,
    int32_t dim,
    int32_t rank,
    int32_t max_batch
);
AYAKA_API int32_t ayaka_pruned_head(
    const void* hidden,
    const void* head,
    const void* head_scales,
    const uint8_t* head_zeros,
    const uint32_t* plane0,
    const uint32_t* plane1,
    const uint32_t* plane2,
    const uint32_t* plane3,
    const int8_t* coords,
    const float* meta1,
    const float* meta234,
    const float* basis,
    const float* mean,
    const int32_t* tier0_rows,
    int32_t num_tier0,
    const uint32_t* token_bitmask,
    const float* temperature,
    const float* min_p,
    void* work,
    void* state,
    int64_t* out_ids,
    float* out_vals,
    int32_t batch,
    int32_t vocab,
    int32_t dim,
    int32_t rank,
    int32_t top_k,
    int32_t out_width,
    int32_t weight_format,
    int32_t hidden_dtype,
    int32_t scale_dtype,
    int32_t group_size,
    int32_t zp_offset,
    float global_scale,
    int32_t planes_tiled,
    int32_t use_rht,
    int32_t force_s8,
    float logit_softcap,
    void* stream
);

/* High-Batch PrunedHead (Regime 2: B = 5..512+): Single-Pass Fused W4A8 + Per-Row Overflow Valve
 * + Inverted Row-Grouped Stage-5 Verifier across all 9 ExpertWeightFormat encodings.
 * Shares the exact same 4-bit plane0..3 index as ayaka_pruned_head (0 byte weight duplication,
 * 0 byte est[B, V] HBM buffer, self-resetting vocab_deg counters for CUDA Graph compatibility).
 * Sets overflow_flags[b] = 1 for any row whose survivors exceed AYAKA_PRUNED_HEAD_BATCHED_SURV_CAP
 * (or min_p > out_width) so the caller completes only those rows via Regime 3. */
#define AYAKA_PRUNED_HEAD_BATCHED_SURV_CAP 4096
#define AYAKA_PRUNED_HEAD_BATCHED_ROW_STATE_BYTES 1024
AYAKA_API int64_t ayaka_pruned_head_batched_work_bytes(
    int32_t vocab,
    int32_t dim,
    int32_t rank,
    int32_t max_batch
);
AYAKA_API int32_t ayaka_pruned_head_batched(
    const void* hidden,
    const void* head,
    const void* head_scales,
    const uint8_t* head_zeros,
    const uint32_t* plane0,
    const uint32_t* plane1,
    const uint32_t* plane2,
    const uint32_t* plane3,
    const int8_t* coords,
    const float* meta1,
    const float* meta234,
    const float* basis,
    const float* mean,
    const int32_t* tier0_rows,
    int32_t num_tier0,
    const uint32_t* token_bitmask,
    const float* temperature,
    const float* min_p,
    void* work,
    void* state,
    uint8_t* overflow_flags,
    int64_t* out_ids,
    float* out_vals,
    int32_t batch,
    int32_t vocab,
    int32_t dim,
    int32_t rank,
    int32_t top_k,
    int32_t out_width,
    int32_t weight_format,
    int32_t hidden_dtype,
    int32_t scale_dtype,
    int32_t group_size,
    int32_t zp_offset,
    float global_scale,
    int32_t planes_tiled,
    int32_t use_rht,
    float logit_softcap,
    void* stream
);

/* Vocab-Tiled Head Merge (Regime 3): 1-pass L2-hot merge over [batch, tile_vocab] logit tiles.
 * Eliminates full [batch, vocab] HBM allocations while preserving exact dtype rounding, optional
 * softcap, optional token_bitmask, and smallest-ID tie-breaking. */
AYAKA_API int32_t ayaka_vocab_tiled_merge_argmax(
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
);
AYAKA_API int32_t ayaka_vocab_tiled_merge_topk(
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
);

/* Fused Streaming CUDA Index Builder + Host-UVA Registration Helpers (PR 4).
 * Runs optional 2-Stage Block-RHT, 6-step optimal 4-bit uniform quant, warp-ballot packing
 * directly into raw or lane-swizzled plane0..3, and exact OLS + radii in 1 SMEM pass. */
AYAKA_API int32_t ayaka_pruned_head_build_chunk(
    const float* residual_raw,
    const float* c_scale,
    const float* slack,
    uint32_t* plane0,
    uint32_t* plane1,
    uint32_t* plane2,
    uint32_t* plane3,
    float* meta1,
    float* meta234,
    int32_t row_offset,
    int32_t num_rows,
    int32_t vocab,
    int32_t dim,
    int32_t use_rht,
    int32_t planes_tiled,
    float norm_slack,
    void* stream
);
AYAKA_API int32_t ayaka_host_register_uva(
    void* host_ptr,
    int64_t nbytes,
    uint64_t* dev_ptr_out,
    int32_t* registered_out
);
AYAKA_API int32_t ayaka_host_unregister_uva(void* host_ptr);

/* Single-kernel fused Gated DeltaNet (GDN) decode step:
 *   fuses gate (g, beta) + causal_conv1d + SiLU + q/k L2-norm + FP32 delta-rule state update +
 *   gated RMSNorm into 1 race-free CUDA-graph-safe kernel with zero intermediate HBM buffers.
 * Slot <= 0 outputs zeros and leaves conv_state and ssm_state untouched. */
AYAKA_API int32_t ayaka_gdn_decode_fused(
    const void* mixed_raw,
    const void* z,
    const void* a,
    const void* b,
    const void* a_log,
    const void* dt_bias,
    const void* conv1d_weight,
    const void* conv1d_bias,
    const void* norm_weight,
    void* conv_state,
    float* ssm_state,
    const int32_t* state_slots,
    void* out,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t key_head_dim,
    int32_t value_head_dim,
    int32_t conv_kernel_size,
    float scale,
    float norm_eps,
    int32_t use_qk_l2norm,
    int32_t dtype,
    int32_t conv_state_dtype,
    int32_t gate_param_dtype,
    int32_t norm_weight_dtype,
    void* stream
);

/* Single-launch fused GDN decode: when counters != NULL and HV > HK on small batches,
 * eliminates the separate gdn_shift_qk_conv_state_kernel launch via Last-Reader-Writes
 * atomic counters (caller zeroes >= batch * num_k_heads int32 elements once; kernel resets
 * them to 0). When counters == NULL, behaves identically to ayaka_gdn_decode_fused.
 */
AYAKA_API int32_t ayaka_gdn_decode_fused_ex(
    const void* mixed_raw,
    const void* z,
    const void* a,
    const void* b,
    const void* a_log,
    const void* dt_bias,
    const void* conv1d_weight,
    const void* conv1d_bias,
    const void* norm_weight,
    void* conv_state,
    float* ssm_state,
    const int32_t* state_slots,
    int32_t* counters,
    void* out,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t key_head_dim,
    int32_t value_head_dim,
    int32_t conv_kernel_size,
    float scale,
    float norm_eps,
    int32_t use_qk_l2norm,
    int32_t dtype,
    int32_t conv_state_dtype,
    int32_t gate_param_dtype,
    int32_t norm_weight_dtype,
    void* stream
);

/* Single-pass fused post-MoE/MLP residual combine + next-layer RMSNorm:
 *   residual = residual + moe_out + (shared_out ? sigmoid(shared_gate) * shared_out : 0)
 *   out_normed = rmsnorm(residual, norm_weight + weight_offset, eps)
 * out_normed may alias moe_out, must not alias residual. */
AYAKA_API int32_t ayaka_post_combine_rmsnorm(
    const void* moe_out,
    const void* shared_out,
    const void* shared_gate,
    void* residual,
    const void* norm_weight,
    void* out_normed,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    float weight_offset,
    int32_t dtype,
    void* stream
);

AYAKA_API int32_t ayaka_numa_physical_cores(void);
AYAKA_API int32_t ayaka_pin_current_thread(int32_t logical_core);

/* SealKV Tiered: GPU resident group index builder (IEEE-accurate conservative bounds),
 * fused per-KV-head staged cold slab decode returning FP32 (u, m, l), and FP32 partial merger.
 */
AYAKA_API int32_t ayaka_sealkv_tiered_available(void);

AYAKA_API int32_t ayaka_sealkv_tiered_build_group_index(
    const uint8_t* sealed_k,
    const uint8_t* sealed_v,
    const float* signs,
    const int32_t* group_block_ids,
    const int32_t* dst_index_slots,
    const uint16_t* group_tok_counts,
    const int32_t* group_dca_chunks,
    uint8_t* index_entries,
    int32_t num_groups,
    int32_t num_kv_heads,
    int32_t max_slots,
    int32_t head_dim,
    int32_t k_format,
    int32_t v_format,
    int32_t entry_bytes,
    void* stream
);

AYAKA_API int32_t ayaka_sealkv_tiered_slab_decode_partial(
    const void* q,
    const uint8_t* slab_k,
    const uint8_t* slab_v,
    const int32_t* group_tok_counts,
    const float* signs,
    float* out_u,
    float* out_m,
    float* out_l,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t num_groups,
    int32_t slab_batch,  // batch, or 1 when every row reads the same slab
    int32_t dtype,
    int32_t k_format,
    int32_t v_format,
    float scale,
    void* stream
);

AYAKA_API int32_t ayaka_sealkv_tiered_merge_partials(
    const float* stacked_u,
    const float* stacked_m,
    const float* stacked_l,
    const float* sinks,
    void* out,
    int32_t num_parts,
    int32_t batch,
    int32_t num_heads,
    int32_t head_dim,
    int32_t dtype,
    void* stream
);

/* Inkling 2 fused NVFP4 and MXFP8 indexed MoE kernels (interleaved gate_up with
 * softcapped SwiGLU and fused route-weighted down projection; BF16/FP16/FP32).
 */
AYAKA_API int32_t ayaka_nvfp4_inkling_moe(
    const void* x,
    const uint8_t* gu_blocks,
    const uint8_t* gu_scales,
    const float* gu_amax,
    const float* gu_denom,
    const uint8_t* dn_blocks,
    const uint8_t* dn_scales,
    const float* dn_amax,
    const float* dn_denom,
    const int32_t* expert_ids,
    const float* route_weights,
    void* act_buf,
    void* out,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden,
    int32_t inner,
    float gate_cap,
    float up_cap,
    int32_t dtype_code,
    void* stream
);

AYAKA_API int32_t ayaka_mxfp8_inkling_moe(
    const void* x,
    const uint8_t* gu_weights,
    const uint8_t* gu_scales,
    const uint8_t* dn_weights,
    const uint8_t* dn_scales,
    const int32_t* expert_ids,
    const float* route_weights,
    void* act_buf,
    void* out,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden,
    int32_t inner,
    float gate_cap,
    float up_cap,
    int32_t dtype_code,
    void* stream
);

/* The same MoE for BF16 with the routes grouped by expert (SM80+ Tensor Core). `order` maps sorted positions
 * to routes, `item_starts` holds num_items + 1 positions, `act_buf` is [routes, inner] BF16 and `part_buf`
 * [routes, hidden] FP32. See gemm/inkling_moe_grouped.cuh.
 */
AYAKA_API int32_t ayaka_nvfp4_inkling_moe_grouped(
    const void* x,
    const uint8_t* gu_blocks,
    const uint8_t* gu_scales,
    const float* gu_amax,
    const float* gu_denom,
    const uint8_t* dn_blocks,
    const uint8_t* dn_scales,
    const float* dn_amax,
    const float* dn_denom,
    const int32_t* sorted_experts,
    const int32_t* order,
    const int32_t* item_starts,
    const float* route_weights,
    void* act_buf,
    float* part_buf,
    void* out,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden,
    int32_t inner,
    int32_t num_items,
    float gate_cap,
    float up_cap,
    void* stream
);

AYAKA_API int32_t ayaka_mxfp8_inkling_moe_grouped(
    const void* x,
    const uint8_t* gu_weights,
    const uint8_t* gu_scales,
    const uint8_t* dn_weights,
    const uint8_t* dn_scales,
    const int32_t* sorted_experts,
    const int32_t* order,
    const int32_t* item_starts,
    const float* route_weights,
    void* act_buf,
    float* part_buf,
    void* out,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden,
    int32_t inner,
    int32_t num_items,
    float gate_cap,
    float up_cap,
    void* stream
);

/* The grouped MoE over experts in the slots of a cache. `item_weights` is a device array [num_items, 4] of device
 * addresses: the gate_up weights and scales and the down weights and scales of the expert of each item, aligned to
 * 16 bytes. A step whose experts do not fit the slots calls this once per batch of experts, with `item_starts` and
 * `item_weights` moved on to the items of the batch, and gives `out` only to the last call. */
AYAKA_API int32_t ayaka_nvfp4_inkling_moe_slots(
    const void* x,
    const void* const* item_weights,
    const float* gu_amax,
    const float* gu_denom,
    const float* dn_amax,
    const float* dn_denom,
    const int32_t* sorted_experts,
    const int32_t* order,
    const int32_t* item_starts,
    const float* route_weights,
    void* act_buf,
    float* part_buf,
    void* out,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden,
    int32_t inner,
    int32_t num_items,
    float gate_cap,
    float up_cap,
    void* stream
);

AYAKA_API int32_t ayaka_mxfp8_inkling_moe_slots(
    const void* x,
    const void* const* item_weights,
    const int32_t* sorted_experts,
    const int32_t* order,
    const int32_t* item_starts,
    const float* route_weights,
    void* act_buf,
    float* part_buf,
    void* out,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden,
    int32_t inner,
    int32_t num_items,
    float gate_cap,
    float up_cap,
    void* stream
);

/* Native CUDA RelativeAttentionOps decode kernels (learned relative bias + per-query sinks). */
AYAKA_API int32_t ayaka_rel_attn_window_decode(
    const void* q,
    const void* kv,
    const float* bias,
    const float* sinks,
    void* ring,
    const int32_t* slots,
    const int32_t* positions,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t window,
    int32_t head_dim,
    int32_t dtype_code,
    float scale,
    void* stream
);

/* The same over rings of `window` entries of which a row sees the last `extent` positions. A batch
   may hold several consecutive positions of one slot: all are written before any attends. */
AYAKA_API int32_t ayaka_rel_attn_ring_decode(
    const void* q,
    const void* kv,
    const float* bias,
    const float* sinks,
    void* ring,
    const int32_t* slots,
    const int32_t* positions,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t window,
    int32_t extent,
    int32_t head_dim,
    int32_t dtype_code,
    float scale,
    void* stream
);

/* `rows` consecutive positions from `start` of the request in `slot`, each over the last `extent` positions: the
 * ring holds those before the step, `kv` the step's own. Then the rows are written to the ring. bias is
 * [rows, num_heads, extent], sinks [rows, num_heads], ring [slots, 2 * num_kv_heads, entries, head_dim]. */
AYAKA_API int32_t ayaka_rel_attn_window_prefill(
    const void* q,
    const void* kv,
    const float* bias,
    const float* sinks,
    void* ring,
    void* out,
    int32_t slot,
    int32_t rows,
    int32_t start,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t entries,
    int32_t extent,
    int32_t head_dim,
    int32_t dtype_code,
    float scale,
    void* stream
);

AYAKA_API int32_t ayaka_rel_attn_paged_decode(
    const void* q,
    const float* bias,
    const float* sinks,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* kv_lengths,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    void* out,
    int32_t batch,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks,
    int32_t num_splits,
    int32_t extent,
    int32_t layout,
    int32_t dtype_code,
    int32_t is_fp8_cache,
    float scale,
    float k_scale,
    float v_scale,
    void* stream
);

/* The small operations of an Inkling 2 layer (ops/inkling_layer.cu), BF16 or FP32. FP32 inside; graph-safe. */
#define AYAKA_INKLING_MAX_BLOCKS 16

/* out [num_queries, num_rows, hidden]: per query, the softmax-weighted sum of the RMS-normalized blocks.
 * `blocks` and `block_dtypes` are host arrays; each block is [num_rows, hidden]. num_queries is 1, 3 or 4. */
AYAKA_API int32_t ayaka_inkling_residual_attention(
    const void* const* blocks,
    const int32_t* block_dtypes,
    const float* query,
    float* out,
    int32_t num_blocks,
    int32_t num_queries,
    int32_t num_rows,
    int32_t hidden,
    float eps,
    void* stream
);

/* out [num_rows, parts * hidden]: `first` and, unless null, `second`, normalized and times `gain` if given. */
AYAKA_API int32_t ayaka_inkling_rms_norm(
    const void* first,
    const void* second,
    const void* gain,
    void* out,
    int32_t num_rows,
    int32_t hidden,
    float eps,
    int32_t first_dtype,
    int32_t second_dtype,
    int32_t out_dtype,
    void* stream
);

/* out = (1 - tanh(forget @ low)) * x + tanh(gain @ low) * message; low [num_rows, rank], weights [hidden, rank]. */
AYAKA_API int32_t ayaka_inkling_gate_merge(
    const void* low,
    const void* forget,
    const void* gain,
    const float* x,
    const float* message,
    float* out,
    int32_t num_rows,
    int32_t hidden,
    int32_t rank,
    int32_t dtype,
    void* stream
);

/* Depthwise causal convolution of [rows, channels], plus its input, times `factor`; `state`
 * [slots, state_channels, num_taps - 1] moves on by the rows of each request.
 * Request r has the rows row_bounds[r] .. row_bounds[r + 1], or row r alone when row_bounds is null.
 * taps is [channels, num_taps], oldest first; with dynamic_taps [rows, heads * num_taps] it is
 * [num_taps, channels], the current token first, like dynamic_taps. num_taps is 2 to 5. */
AYAKA_API int32_t ayaka_inkling_short_conv(
    const void* x,
    const void* taps,
    const void* dynamic_taps,
    void* state,
    const int32_t* slots,
    const int32_t* row_bounds,
    void* out,
    int32_t num_requests,
    int32_t channels,
    int32_t state_channels,
    int32_t first_channel,
    int32_t heads,
    int32_t num_taps,
    float factor,
    int32_t dtype,
    void* stream
);

/* [num_rows, heads, dim] vectors times `gain` [heads, dim] if given; clip != 0: scaled down to an L2 norm of
 * `limit`, else RMS-normalized with epsilon `limit`. With `positions` [num_rows], the rounded vector then grows by
 * 1 + growth_alpha * log(max((position + 1) / growth_floor, 1)). */
AYAKA_API int32_t ayaka_inkling_head_vectors(
    const void* x,
    const void* gain,
    const int64_t* positions,
    void* out,
    int32_t num_rows,
    int32_t heads,
    int32_t dim,
    int32_t clip,
    float limit,
    float growth_floor,
    float growth_alpha,
    int32_t dtype,
    void* stream
);

/* out = a * sigmoid(b) over `count` elements. */
AYAKA_API int32_t ayaka_inkling_sigmoid_product(
    const void* a,
    const void* b,
    void* out,
    int64_t count,
    int32_t dtype,
    void* stream
);

#ifdef __cplusplus
}
#endif
