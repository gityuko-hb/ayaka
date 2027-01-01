"""Thin ctypes bindings to Ayaka's C ABI CUDA kernels (``ayaka_cuda_kernels``).

All entrypoints take contiguous CUDA PyTorch tensors and launch directly on
``torch.cuda.current_stream()``, making every call CUDA-Graph-capture-safe with
zero PyTorch C++ ABI coupling.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

from ayaka.core.errors import BackendError
from ayaka.core.types import KVLayoutKind
from ayaka.utils.torch_utils import require_torch

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import torch
    from torch import Tensor

    from ayaka.ops.sampling import SamplingOps
    from ayaka.ops.sealkv_tiered import PartialAttentionState

__all__ = [
    "INKLING_MAX_BLOCKS",
    "INKLING_TAPS",
    "PRUNED_HEAD_BATCHED_ROW_STATE_BYTES",
    "PRUNED_HEAD_BATCHED_SURV_CAP",
    "PRUNED_HEAD_MAX_BATCH",
    "PRUNED_HEAD_MAX_TOPK",
    "PRUNED_HEAD_MINP_MAX_CANDS",
    "PRUNED_HEAD_ROW_STATE_BYTES",
    "SPHERE_MAX_SELECTED",
    "abi_version",
    "build_decode_metadata_gpu",
    "flashcore_emit_read_cmd",
    "flashcore_guard_io_error",
    "flashcore_promote_uva_slots",
    "flashcore_query_blend_rht",
    "flashcore_update_controllers",
    "float_gemv",
    "float_indexed_moe",
    "fp8_block128_gemm",
    "fp8_block128_gemv",
    "fp8_channel_gemv",
    "fp8_channel_indexed_moe",
    "fp8_host_decode",
    "fp8_host_encode",
    "fp8_indexed_moe",
    "fused_add_rms_norm",
    "fused_argmax",
    "fused_gated_rms_norm",
    "fused_gdn_gate",
    "fused_moe_route",
    "fused_moe_weighted_sum",
    "fused_qkv_qknorm_rope_store",
    "fused_rms_norm",
    "fused_silu_and_mul",
    "gather_host_rows",
    "gdn_commit_factors",
    "gdn_conv_commit",
    "gdn_conv_prefill",
    "gdn_conv_verify",
    "gdn_decode_fused",
    "gdn_delta_prefill",
    "gdn_verify_factor",
    "has_decode_segments",
    "has_gdn_decode_fused",
    "has_gdn_verify",
    "has_inkling_layer_ops",
    "has_inkling_moe",
    "has_post_combine_rmsnorm",
    "has_pruned_head",
    "has_pruned_head_batched",
    "has_pruned_head_builder",
    "has_relative_attention",
    "has_relative_window_prefill",
    "has_sealkv_pairs",
    "has_sealkv_tiered",
    "has_signed_sphere",
    "has_tiled_sphere",
    "has_vocab_tiled_head",
    "host_register_uva",
    "host_unregister_uva",
    "inkling_gate_merge",
    "inkling_head_vectors",
    "inkling_moe_slots",
    "inkling_residual_attention",
    "inkling_rms_norm",
    "inkling_short_conv",
    "inkling_sigmoid_product",
    "inkling_slots_fit",
    "int4_gemm",
    "int4_gemv",
    "int4_indexed_moe",
    "is_available",
    "linear_f32",
    "load_sampling",
    "lut2_gemm",
    "lut3_linear",
    "mla_attention",
    "mla_splits",
    "mla_store",
    "mxfp4_gemm",
    "mxfp4_indexed_moe",
    "mxfp4_routed_linear",
    "mxfp8_inkling_moe",
    "nvfp4_gemm",
    "nvfp4_indexed_moe",
    "nvfp4_inkling_moe",
    "paged_decode_segments",
    "paged_decode_splitkv",
    "paged_ragged_attention",
    "post_combine_rmsnorm",
    "pruned_head",
    "pruned_head_batched",
    "pruned_head_batched_work_bytes",
    "pruned_head_build_chunk",
    "pruned_head_work_bytes",
    "rel_attn_paged_decode",
    "rel_attn_window_decode",
    "rel_attn_window_prefill",
    "reshape_and_cache",
    "sealkv_block_bytes",
    "sealkv_cold_smem_attention_v2",
    "sealkv_paged_decode_splitkv",
    "sealkv_paged_ragged_attention",
    "sealkv_rdma_pack_blocks",
    "sealkv_rdma_unpack_blocks",
    "sealkv_seal_blocks",
    "sealkv_seal_blocks_batched",
    "sealkv_seal_blocks_batched_indexed",
    "sealkv_superpage_bytes",
    "sealkv_superpage_pack",
    "sealkv_superpage_unpack",
    "sealkv_tiered_build_group_index",
    "sealkv_tiered_merge_partials",
    "sealkv_tiered_slab_decode_partial",
    "sealkv_unseal_blocks",
    "set_l2_persist_window",
    "sphere_index_collapse_heads",
    "sphere_reselect_in_cache",
    "sphere_select_tiled",
    "sphere_tiled_scratch_elems",
    "sphere_topk_cofetch",
    "symm_allreduce_1shot",
    "symm_allreduce_max_f32",
    "vocab_tiled_merge_argmax",
    "vocab_tiled_merge_topk",
    "wht_int4_decode",
    "wht_int4_encode",
]

#: Scores the last selection of ``sphere_select_tiled`` reads, and the most blocks it returns.
_SPHERE_CANDIDATES: Final[int] = 8192
SPHERE_MAX_SELECTED: Final[int] = 1024

_DTYPE_BF16: Final[int] = 0
_DTYPE_FP16: Final[int] = 1
_DTYPE_FP32: Final[int] = 2

#: What a kernel returns for shapes and types it has no code for.
_UNSUPPORTED: Final[int] = -2
#: ``AYAKA_DECODE_SEGMENTS``: the most segments the tokens of a request are cut into.
_DECODE_SEGMENTS: Final[int] = 32

#: Channels of a latent vector and of its rotated key, in every released MLA model.
_MLA_CHANNELS: Final = (512, 64)
#: Up to this many query vectors (rows times heads) several blocks share the tokens of a tile.
_MLA_SPLIT_VECTORS: Final[int] = 1024
#: ``AYAKA_MLA_MAX_SPLITS``.
_MLA_MAX_SPLITS: Final[int] = 32

_LAYOUT_NHD: Final[int] = 0
_LAYOUT_HND: Final[int] = 1

#: Maximum ``top_k`` supported by :func:`pruned_head` (``AYAKA_PRUNED_HEAD_MAX_TOPK``).
PRUNED_HEAD_MAX_TOPK: Final[int] = 64
#: Maximum batch size supported by :func:`pruned_head` (``AYAKA_PRUNED_HEAD_MAX_BATCH``).
PRUNED_HEAD_MAX_BATCH: Final[int] = 4
#: Per-row state bytes for :func:`pruned_head` (``AYAKA_PRUNED_HEAD_ROW_STATE_BYTES``).
PRUNED_HEAD_ROW_STATE_BYTES: Final[int] = 1024
#: Maximum ``min_p`` candidates returned per row by :func:`pruned_head`.
PRUNED_HEAD_MINP_MAX_CANDS: Final[int] = 512
#: Per-row survivor cap before the overflow valve trips in :func:`pruned_head_batched`.
PRUNED_HEAD_BATCHED_SURV_CAP: Final[int] = 4096
#: Per-row state bytes for :func:`pruned_head_batched` (1024 B/row).
PRUNED_HEAD_BATCHED_ROW_STATE_BYTES: Final[int] = 1024

_lib_cache: ctypes.CDLL | None = None
_lib_probed: bool = False


def _candidate_library_paths() -> tuple[Path, ...]:
    lib_name = "ayaka_cuda_kernels.dll" if sys.platform == "win32" else "libayaka_cuda_kernels.so"
    here = Path(__file__).resolve().parent
    repo_root = here.parents[4]
    paths: list[Path] = []
    env_override = os.environ.get("AYAKA_CUDA_KERNELS_LIB")
    if env_override:
        paths.append(Path(env_override))
    paths.extend(
        [
            here / "_lib" / lib_name,
            repo_root / "csrc" / "build" / "Release" / lib_name,
            repo_root / "csrc" / "build" / lib_name,
        ]
    )
    return tuple(paths)


#: Products with an ``_ex`` form that takes scratch memory for split tiles.
_SPLIT_PRODUCTS: Final = (
    "ayaka_int4_gemm",
    "ayaka_mxfp4_gemm",
    "ayaka_lut2_4d_gemm",
    "ayaka_lut3_linear",
)
#: Rows for which those products can split their tiles. Fewer have kernels of their own.
_SPLIT_ROWS: Final = range(5, 33)


def _bind_split_signatures(lib: ctypes.CDLL) -> None:
    if not hasattr(lib, "ayaka_split_workspace_bytes"):
        return
    lib.ayaka_split_workspace_bytes.argtypes = [
        *[ctypes.c_int32] * 3,
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.ayaka_split_workspace_bytes.restype = ctypes.c_int64
    for name in _SPLIT_PRODUCTS:
        plain, extended = getattr(lib, name), getattr(lib, f"{name}_ex")
        workspace = [ctypes.c_void_p, ctypes.c_int64]
        extended.argtypes = [*plain.argtypes[:-1], *workspace, plain.argtypes[-1]]
        extended.restype = plain.restype


def _launch_product(
    lib: ctypes.CDLL, symbol: str, x: Tensor, out_features: int, *args: object
) -> int:
    """Launch a product for the rows of ``x``, with scratch memory where it may split its tiles."""
    stream = _current_stream_ptr(x)
    rows, width = int(x.shape[0]), int(x.shape[1])
    counters = ctypes.c_int64()
    size = 0
    if rows in _SPLIT_ROWS and hasattr(lib, f"{symbol}_ex"):
        size = int(
            lib.ayaka_split_workspace_bytes(rows, out_features, width, ctypes.byref(counters))
        )
    if not size:
        return int(getattr(lib, symbol)(*args, ctypes.c_void_p(stream)))
    from ayaka.ops.backends.cuda._workspaces import split_workspace

    memory = split_workspace(x.device, stream, size, counters.value)
    extended = getattr(lib, f"{symbol}_ex")
    return int(extended(*args, ctypes.c_void_p(memory.data_ptr()), size, ctypes.c_void_p(stream)))


def _bind_signatures(lib: ctypes.CDLL) -> None:
    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_f32 = ctypes.c_float

    lib.ayaka_kernels_abi_version.argtypes = []
    lib.ayaka_kernels_abi_version.restype = c_i32

    lib.ayaka_wht_int4_encode.argtypes = [c_vp, c_vp, c_vp, c_i64, c_i32, c_i32, c_vp]
    lib.ayaka_wht_int4_encode.restype = c_i32

    lib.ayaka_wht_int4_decode.argtypes = [c_vp, c_vp, c_vp, c_i64, c_i32, c_i32, c_vp]
    lib.ayaka_wht_int4_decode.restype = c_i32

    lib.ayaka_fp8_host_encode.argtypes = [c_vp, c_vp, c_i64, c_i32, c_i32, c_vp]
    lib.ayaka_fp8_host_encode.restype = c_i32

    lib.ayaka_fp8_host_decode.argtypes = [c_vp, c_vp, c_i64, c_i32, c_i32, c_vp]
    lib.ayaka_fp8_host_decode.restype = c_i32

    lib.ayaka_reshape_and_cache.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_f32,
        c_f32,
        c_vp,
    ]
    lib.ayaka_reshape_and_cache.restype = c_i32

    lib.ayaka_sphere_topk_cofetch.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_vp,
    ]
    lib.ayaka_sphere_topk_cofetch.restype = c_i32
    if hasattr(lib, "ayaka_sphere_select_signed"):
        lib.ayaka_sphere_select_signed.argtypes = [c_vp] * 9 + [c_i32] * 12 + [ctypes.c_float, c_vp]
        lib.ayaka_sphere_select_signed.restype = c_i32
    if hasattr(lib, "ayaka_sphere_select_tiled"):
        lib.ayaka_sphere_select_tiled.argtypes = [c_vp] * 13 + [c_i32] * 12 + [c_f32, c_f32, c_vp]
        lib.ayaka_sphere_select_tiled.restype = c_i32
    if hasattr(lib, "ayaka_sphere_reselect_in_cache"):
        lib.ayaka_sphere_reselect_in_cache.argtypes = [c_vp] * 17 + [c_i32] * 10 + [c_f32, c_vp]
        lib.ayaka_sphere_reselect_in_cache.restype = c_i32

    lib.ayaka_paged_decode_splitkv.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_f32,
        c_f32,
        c_f32,
        c_i32,
        c_vp,
    ]
    lib.ayaka_paged_decode_splitkv.restype = c_i32
    if hasattr(lib, "ayaka_paged_decode_splitkv_ex"):
        lib.ayaka_paged_decode_splitkv_ex.argtypes = (
            [c_vp] * 11 + [c_i32] * 10 + [c_f32] * 3 + [c_i32, c_vp]
        )
        lib.ayaka_paged_decode_splitkv_ex.restype = c_i32

    if hasattr(lib, "ayaka_paged_decode_segments"):
        lib.ayaka_paged_decode_pieces.argtypes = [*([c_i32] * 6), ctypes.c_int64]
        lib.ayaka_paged_decode_pieces.restype = c_i32
        lib.ayaka_paged_decode_segments.argtypes = (
            [c_vp] * 9 + [c_i32] * 10 + [c_f32] * 3 + [c_i32, c_vp]
        )
        lib.ayaka_paged_decode_segments.restype = c_i32

    lib.ayaka_paged_ragged_attention.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_f32,
        c_f32,
        c_f32,
        c_i32,
        c_vp,
    ]
    lib.ayaka_paged_ragged_attention.restype = c_i32
    if hasattr(lib, "ayaka_paged_ragged_attention_ex"):
        lib.ayaka_paged_ragged_workspace_bytes.argtypes = [
            *[c_i32] * 7,
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.ayaka_paged_ragged_workspace_bytes.restype = ctypes.c_int64
        lib.ayaka_paged_ragged_attention_ex.argtypes = [
            *[c_vp] * 9,
            *[c_i32] * 10,
            *[c_f32] * 3,
            c_i32,
            c_vp,
            ctypes.c_int64,
            c_vp,
        ]
        lib.ayaka_paged_ragged_attention_ex.restype = c_i32

    if hasattr(lib, "ayaka_paged_decode_shared"):
        lib.ayaka_paged_decode_shared_workspace_bytes.argtypes = [
            *[c_i32] * 6,
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.ayaka_paged_decode_shared_workspace_bytes.restype = ctypes.c_int64
        lib.ayaka_paged_decode_shared.argtypes = [
            *[c_vp] * 8,
            *[c_i32] * 9,
            *[c_f32] * 3,
            c_vp,
            ctypes.c_int64,
            c_vp,
        ]
        lib.ayaka_paged_decode_shared.restype = c_i32

    lib.ayaka_build_decode_metadata_gpu.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_i32,
        c_i32,
        c_i32,
        c_vp,
    ]
    lib.ayaka_build_decode_metadata_gpu.restype = c_i32

    if hasattr(lib, "ayaka_symm_allreduce_1shot"):
        lib.ayaka_symm_allreduce_1shot.argtypes = [c_vp, c_vp, c_i32, c_i64, c_i32, c_vp]
        lib.ayaka_symm_allreduce_1shot.restype = c_i32
    if hasattr(lib, "ayaka_symm_allreduce_max_f32"):
        lib.ayaka_symm_allreduce_max_f32.argtypes = [c_vp, c_vp, c_i32, c_i64, c_vp]
        lib.ayaka_symm_allreduce_max_f32.restype = c_i32

    if hasattr(lib, "ayaka_sealkv_block_bytes"):
        lib.ayaka_sealkv_block_bytes.argtypes = [c_i32, c_i32]
        lib.ayaka_sealkv_block_bytes.restype = c_i32

        lib.ayaka_sealkv_seal_blocks.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_sealkv_seal_blocks.restype = c_i32

        if hasattr(lib, "ayaka_sealkv_seal_blocks_batched"):
            lib.ayaka_sealkv_seal_blocks_batched.argtypes = [
                c_vp,
                c_vp,
                c_vp,
                c_vp,
                c_vp,
                c_i32,
                c_i32,
                c_i32,
                c_i32,
                c_i32,
                c_i32,
                c_i32,
                c_i64,
                c_i64,
                c_vp,
            ]
            lib.ayaka_sealkv_seal_blocks_batched.restype = c_i32

        if hasattr(lib, "ayaka_sealkv_seal_blocks_batched_indexed"):
            lib.ayaka_sealkv_seal_blocks_batched_indexed.argtypes = (
                [c_vp] * 8 + [c_i32] * 8 + [c_i64] * 4 + [c_vp]
            )
            lib.ayaka_sealkv_seal_blocks_batched_indexed.restype = c_i32

        if hasattr(lib, "ayaka_sphere_index_collapse_heads"):
            lib.ayaka_sphere_index_collapse_heads.argtypes = (
                [c_vp] * 5 + [c_i32] * 5 + [c_i64] * 4 + [c_vp]
            )
            lib.ayaka_sphere_index_collapse_heads.restype = c_i32

        if hasattr(lib, "ayaka_sealkv_superpage_bytes"):
            lib.ayaka_sealkv_superpage_bytes.argtypes = [c_i32, c_i32, c_i32, c_i32]
            lib.ayaka_sealkv_superpage_bytes.restype = c_i32
            lib.ayaka_sealkv_superpage_pack.argtypes = [c_vp] * 4 + [c_i32] * 5 + [c_vp]
            lib.ayaka_sealkv_superpage_pack.restype = c_i32
            lib.ayaka_sealkv_superpage_unpack.argtypes = [c_vp] * 4 + [c_i32] * 5 + [c_vp]
            lib.ayaka_sealkv_superpage_unpack.restype = c_i32

        lib.ayaka_sealkv_unseal_blocks.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_sealkv_unseal_blocks.restype = c_i32

        lib.ayaka_sealkv_rdma_pack_blocks.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_sealkv_rdma_pack_blocks.restype = c_i32

        lib.ayaka_sealkv_rdma_unpack_blocks.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_sealkv_rdma_unpack_blocks.restype = c_i32

        lib.ayaka_sealkv_paged_decode_splitkv.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_f32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_sealkv_paged_decode_splitkv.restype = c_i32

        if hasattr(lib, "ayaka_sealkv_paged_decode_splitkv_ml"):
            lib.ayaka_sealkv_paged_decode_splitkv_ml.argtypes = (
                [c_vp] * 15 + [c_i32] * 10 + [c_f32, c_i32, c_vp]
            )
            lib.ayaka_sealkv_paged_decode_splitkv_ml.restype = c_i32
        if hasattr(lib, "ayaka_sealkv_paged_decode_splitkv_ml_ex"):
            lib.ayaka_sealkv_paged_decode_splitkv_ml_ex.argtypes = (
                [c_vp] * 16 + [c_i32] * 10 + [c_f32, c_i32, c_vp]
            )
            lib.ayaka_sealkv_paged_decode_splitkv_ml_ex.restype = c_i32

        if hasattr(lib, "ayaka_sealkv_cold_smem_attention_v2"):
            lib.ayaka_sealkv_cold_smem_attention_v2.argtypes = (
                [c_vp] * 11 + [c_i32] * 9 + [c_f32, c_vp]
            )
            lib.ayaka_sealkv_cold_smem_attention_v2.restype = c_i32

        if hasattr(lib, "ayaka_flashcore_query_blend_rht"):
            lib.ayaka_flashcore_query_blend_rht.argtypes = [c_vp] * 10 + [c_i32] * 6 + [c_vp]
            lib.ayaka_flashcore_query_blend_rht.restype = c_i32
            lib.ayaka_flashcore_emit_read_cmd.argtypes = (
                [c_vp] * 6 + [ctypes.c_uint64] + [c_vp] * 6 + [c_i32] * 7 + [ctypes.c_uint32, c_vp]
            )
            lib.ayaka_flashcore_emit_read_cmd.restype = c_i32
            lib.ayaka_flashcore_update_controllers.argtypes = (
                [c_vp] * 10 + [c_i32] * 5 + [c_f32, c_f32, c_vp]
            )
            lib.ayaka_flashcore_update_controllers.restype = c_i32
        if hasattr(lib, "ayaka_flashcore_promote_uva_slots"):
            lib.ayaka_flashcore_promote_uva_slots.argtypes = [c_vp] * 6 + [c_i32] * 8 + [c_vp]
            lib.ayaka_flashcore_promote_uva_slots.restype = c_i32
        if hasattr(lib, "ayaka_flashcore_guard_io_error"):
            lib.ayaka_flashcore_guard_io_error.argtypes = [
                ctypes.c_uint64,
                c_vp,
                c_vp,
                c_i32,
                c_vp,
            ]
            lib.ayaka_flashcore_guard_io_error.restype = c_i32

        if hasattr(lib, "ayaka_sealkv_paged_ragged_attention"):
            lib.ayaka_sealkv_paged_ragged_attention.argtypes = [
                c_vp,
                c_vp,
                c_vp,
                c_vp,
                c_vp,
                c_vp,
                c_vp,
                c_vp,
                c_vp,
                c_vp,
                c_vp,
                c_vp,
                c_i32,
                c_i32,
                c_i32,
                c_i32,
                c_i32,
                c_i32,
                c_i32,
                c_i32,
                c_i32,
                c_f32,
                c_i32,
                c_vp,
            ]
            lib.ayaka_sealkv_paged_ragged_attention.restype = c_i32
        if hasattr(lib, "ayaka_sealkv_paged_ragged_attention_ex"):
            lib.ayaka_sealkv_paged_ragged_attention_ex.argtypes = [
                *[c_vp] * 12,
                *[c_i32] * 10,
                c_f32,
                c_i32,
                c_vp,
                ctypes.c_int64,
                c_vp,
            ]
            lib.ayaka_sealkv_paged_ragged_attention_ex.restype = c_i32
            lib.ayaka_sealkv_paged_ragged_workspace_bytes.argtypes = [
                *[c_i32] * 6,
                ctypes.POINTER(ctypes.c_int64),
            ]
            lib.ayaka_sealkv_paged_ragged_workspace_bytes.restype = ctypes.c_int64

    if hasattr(lib, "ayaka_fused_qkv_qknorm_rope_store"):
        lib.ayaka_fused_qkv_qknorm_rope_store.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_f32,
            c_f32,
            c_f32,
            c_vp,
        ]
        lib.ayaka_fused_qkv_qknorm_rope_store.restype = c_i32

    if hasattr(lib, "ayaka_fused_qkv_qknorm_rope_store_i32pos"):
        lib.ayaka_fused_qkv_qknorm_rope_store_i32pos.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_f32,
            c_f32,
            c_f32,
            c_vp,
        ]
        lib.ayaka_fused_qkv_qknorm_rope_store_i32pos.restype = c_i32

    if hasattr(lib, "ayaka_fused_add_rms_norm"):
        lib.ayaka_fused_add_rms_norm.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_f32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_fused_add_rms_norm.restype = c_i32

    if hasattr(lib, "ayaka_fused_rms_norm"):
        lib.ayaka_fused_rms_norm.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_f32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_fused_rms_norm.restype = c_i32

    if hasattr(lib, "ayaka_fused_add_rms_norm_offset"):
        lib.ayaka_fused_add_rms_norm_offset.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_f32,
            c_f32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_fused_add_rms_norm_offset.restype = c_i32

    if hasattr(lib, "ayaka_fused_rms_norm_offset"):
        lib.ayaka_fused_rms_norm_offset.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_f32,
            c_f32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_fused_rms_norm_offset.restype = c_i32

    if hasattr(lib, "ayaka_fused_gated_rms_norm"):
        lib.ayaka_fused_gated_rms_norm.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_f32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_fused_gated_rms_norm.restype = c_i32

    if hasattr(lib, "ayaka_fused_gdn_gate"):
        lib.ayaka_fused_gdn_gate.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_fused_gdn_gate.restype = c_i32

    if hasattr(lib, "ayaka_fused_moe_route"):
        lib.ayaka_fused_moe_route.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_fused_moe_route.restype = c_i32

    if hasattr(lib, "ayaka_fused_moe_weighted_sum"):
        lib.ayaka_fused_moe_weighted_sum.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_fused_moe_weighted_sum.restype = c_i32

    if hasattr(lib, "ayaka_fused_silu_and_mul"):
        lib.ayaka_fused_silu_and_mul.argtypes = [
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_fused_silu_and_mul.restype = c_i32

    if hasattr(lib, "ayaka_fp8_block128_gemv"):
        lib.ayaka_fp8_block128_gemv.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i64,
            c_i64,
            c_i32,
            c_vp,
        ]
        lib.ayaka_fp8_block128_gemv.restype = c_i32

    if hasattr(lib, "ayaka_fp8_block128_gemm"):
        lib.ayaka_fp8_block128_gemm.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i64,
            c_i64,
            c_i32,
            c_vp,
        ]
        lib.ayaka_fp8_block128_gemm.restype = c_i32

    if hasattr(lib, "ayaka_fp8_block128_gemm_fp8"):
        lib.ayaka_fp8_block128_gemm_fp8.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i64,
            c_i64,
            c_i32,
            c_vp,
        ]
        lib.ayaka_fp8_block128_gemm_fp8.restype = c_i32

        lib.ayaka_fp8_block128_scratch_bytes.argtypes = [c_i32, c_i32]
        lib.ayaka_fp8_block128_scratch_bytes.restype = c_i64
    if hasattr(lib, "ayaka_fp8_indexed_moe"):
        lib.ayaka_fp8_indexed_moe.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i64,
            c_i64,
            c_i64,
            c_i64,
            c_i64,
            c_i64,
            c_i64,
            c_i32,
            c_vp,
        ]
        lib.ayaka_fp8_indexed_moe.restype = c_i32

    if hasattr(lib, "ayaka_sampling_uniform") and hasattr(lib, "ayaka_fused_sample"):
        lib.ayaka_sampling_uniform.argtypes = [c_vp] * 4 + [c_i32] * 3 + [c_vp]
        lib.ayaka_sampling_uniform.restype = c_i32
        lib.ayaka_fused_sample.argtypes = [c_vp] * 10 + [c_i32, c_i32, c_vp]
        lib.ayaka_fused_sample.restype = c_i32
    if hasattr(lib, "ayaka_hist_sample") and hasattr(lib, "ayaka_hist_sample_workspace_bytes"):
        lib.ayaka_hist_sample_workspace_bytes.argtypes = [c_i32, c_i32, ctypes.POINTER(c_i32)]
        lib.ayaka_hist_sample_workspace_bytes.restype = c_i64
        lib.ayaka_hist_sample.argtypes = [
            c_vp,
            c_i64,
            c_i32,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_hist_sample.restype = c_i32

    if hasattr(lib, "ayaka_fused_argmax"):
        lib.ayaka_fused_argmax.argtypes = [
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_fused_argmax.restype = c_i32

    if hasattr(lib, "ayaka_pruned_head"):
        lib.ayaka_pruned_head_work_bytes.argtypes = [c_i32, c_i32, c_i32, c_i32]
        lib.ayaka_pruned_head_work_bytes.restype = c_i64
        lib.ayaka_pruned_head.argtypes = [
            *([c_vp] * 14),  # hidden..tier0_rows
            c_i32,  # num_tier0
            *([c_vp] * 7),  # token_bitmask..out_vals
            *([c_i32] * 11),  # batch..zp_offset
            c_f32,  # global_scale
            *([c_i32] * 3),  # planes_tiled, use_rht, force_s8
            c_f32,  # logit_softcap
            c_vp,  # stream
        ]
        lib.ayaka_pruned_head.restype = c_i32
    if hasattr(lib, "ayaka_pruned_head_batched"):
        lib.ayaka_pruned_head_batched_work_bytes.argtypes = [c_i32, c_i32, c_i32, c_i32]
        lib.ayaka_pruned_head_batched_work_bytes.restype = c_i64
        lib.ayaka_pruned_head_batched.argtypes = [
            *([c_vp] * 14),  # hidden..tier0_rows
            c_i32,  # num_tier0
            *([c_vp] * 8),  # token_bitmask..out_vals
            *([c_i32] * 11),  # batch..zp_offset
            c_f32,  # global_scale
            *([c_i32] * 2),  # planes_tiled, use_rht
            c_f32,  # logit_softcap
            c_vp,  # stream
        ]
        lib.ayaka_pruned_head_batched.restype = c_i32
    if hasattr(lib, "ayaka_vocab_tiled_merge_argmax") and hasattr(
        lib, "ayaka_vocab_tiled_merge_topk"
    ):
        lib.ayaka_vocab_tiled_merge_argmax.argtypes = [
            *([c_vp] * 4),
            *([c_i32] * 5),
            c_f32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_vocab_tiled_merge_argmax.restype = c_i32
        lib.ayaka_vocab_tiled_merge_topk.argtypes = [
            *([c_vp] * 5),
            *([c_i32] * 6),
            c_f32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_vocab_tiled_merge_topk.restype = c_i32
    if hasattr(lib, "ayaka_pruned_head_build_chunk"):
        lib.ayaka_pruned_head_build_chunk.argtypes = [
            *([c_vp] * 9),
            *([c_i32] * 6),
            c_f32,
            c_vp,
        ]
        lib.ayaka_pruned_head_build_chunk.restype = c_i32
    if hasattr(lib, "ayaka_host_register_uva"):
        lib.ayaka_host_register_uva.argtypes = [
            c_vp,
            c_i64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(c_i32),
        ]
        lib.ayaka_host_register_uva.restype = c_i32
        lib.ayaka_host_unregister_uva.argtypes = [c_vp]
        lib.ayaka_host_unregister_uva.restype = c_i32

    if hasattr(lib, "ayaka_gdn_decode_fused"):
        lib.ayaka_gdn_decode_fused.argtypes = [
            *([c_vp] * 13),
            *([c_i32] * 6),
            c_f32,
            c_f32,
            *([c_i32] * 5),
            c_vp,
        ]
        lib.ayaka_gdn_decode_fused.restype = c_i32
    if hasattr(lib, "ayaka_gdn_decode_fused_ex"):
        lib.ayaka_gdn_decode_fused_ex.argtypes = [
            *([c_vp] * 14),
            *([c_i32] * 6),
            c_f32,
            c_f32,
            *([c_i32] * 5),
            c_vp,
        ]
        lib.ayaka_gdn_decode_fused_ex.restype = c_i32

    if hasattr(lib, "ayaka_post_combine_rmsnorm"):
        lib.ayaka_post_combine_rmsnorm.argtypes = [
            *([c_vp] * 6),
            c_i32,
            c_i32,
            c_f32,
            c_f32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_post_combine_rmsnorm.restype = c_i32

    if hasattr(lib, "ayaka_set_l2_persist_window"):
        lib.ayaka_set_l2_persist_window.argtypes = [c_vp, ctypes.c_uint64, c_f32, c_vp]
        lib.ayaka_set_l2_persist_window.restype = c_i32
        lib.ayaka_reset_l2_persist_window.argtypes = [c_vp]
        lib.ayaka_reset_l2_persist_window.restype = c_i32

    if hasattr(lib, "ayaka_mxfp4_gemm"):
        lib.ayaka_mxfp4_gemm.argtypes = [c_vp] * 4 + [c_i32] * 4 + [c_vp]
        lib.ayaka_mxfp4_gemm.restype = c_i32
    if hasattr(lib, "ayaka_mxfp4_routed_linear"):
        lib.ayaka_mxfp4_routed_linear.argtypes = [c_vp] * 4 + [c_i32] * 4 + [c_vp]
        lib.ayaka_mxfp4_routed_linear.restype = c_i32
    if hasattr(lib, "ayaka_mxfp4_indexed_moe"):
        lib.ayaka_mxfp4_indexed_moe.argtypes = (
            [c_vp] * 9 + [c_i32] * 3 + [c_i64] * 5 + [c_i32, c_vp]
        )
        lib.ayaka_mxfp4_indexed_moe.restype = c_i32
    if hasattr(lib, "ayaka_nvfp4_gemm"):
        lib.ayaka_nvfp4_gemm.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_f32,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_nvfp4_gemm.restype = c_i32
    if hasattr(lib, "ayaka_nvfp4_indexed_moe"):
        lib.ayaka_nvfp4_indexed_moe.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_f32,
            c_vp,
            c_vp,
            c_f32,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i64,
            c_i64,
            c_i64,
            c_i64,
            c_i64,
            c_i32,
            c_vp,
        ]
        lib.ayaka_nvfp4_indexed_moe.restype = c_i32
    if hasattr(lib, "ayaka_linear_f32"):
        lib.ayaka_linear_f32.argtypes = [c_vp] * 4 + [c_i32] * 3 + [c_vp]
        lib.ayaka_linear_f32.restype = c_i32
    if hasattr(lib, "ayaka_float_gemv"):
        lib.ayaka_float_gemv.argtypes = [c_vp] * 4 + [c_i32] * 4 + [c_vp]
        lib.ayaka_float_gemv.restype = c_i32
    if hasattr(lib, "ayaka_float_indexed_moe"):
        lib.ayaka_float_indexed_moe.argtypes = (
            [c_vp] * 7 + [c_i32] * 3 + [c_i64] * 3 + [c_i32, c_vp]
        )
        lib.ayaka_float_indexed_moe.restype = c_i32
    if hasattr(lib, "ayaka_fp8_channel_gemv"):
        lib.ayaka_fp8_channel_gemv.argtypes = [c_vp] * 5 + [c_i32] * 4 + [c_vp]
        lib.ayaka_fp8_channel_gemv.restype = c_i32
    if hasattr(lib, "ayaka_fp8_channel_indexed_moe"):
        lib.ayaka_fp8_channel_indexed_moe.argtypes = (
            [c_vp] * 9 + [c_i32] * 3 + [c_i64] * 5 + [c_i32, c_vp]
        )
        lib.ayaka_fp8_channel_indexed_moe.restype = c_i32
    if hasattr(lib, "ayaka_int4_gemv"):
        lib.ayaka_int4_gemv.argtypes = [c_vp] * 6 + [c_i32] * 8 + [c_vp]
        lib.ayaka_int4_gemv.restype = c_i32
    if hasattr(lib, "ayaka_int4_gemm"):
        lib.ayaka_int4_gemm.argtypes = [c_vp] * 6 + [c_i32] * 8 + [c_vp]
        lib.ayaka_int4_gemm.restype = c_i32
    if hasattr(lib, "ayaka_int4_indexed_moe"):
        lib.ayaka_int4_indexed_moe.argtypes = (
            [c_vp] * 11 + [c_i32] * 6 + [c_i64] * 7 + [c_i32, c_vp]
        )
        lib.ayaka_int4_indexed_moe.restype = c_i32
    if hasattr(lib, "ayaka_lut2_4d_gemm"):
        lib.ayaka_lut2_4d_gemm.argtypes = [c_vp] * 5 + [c_i32] * 5 + [c_vp]
        lib.ayaka_lut2_4d_gemm.restype = c_i32
    if hasattr(lib, "ayaka_lut3_linear"):
        lib.ayaka_lut3_linear.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_lut3_linear.restype = c_i32

    if hasattr(lib, "ayaka_gdn_verify_factor"):
        lib.ayaka_gdn_verify_factor.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_f32,
            c_i32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_gdn_verify_factor.restype = c_i32

    if hasattr(lib, "ayaka_gdn_commit_factors"):
        lib.ayaka_gdn_commit_factors.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_gdn_commit_factors.restype = c_i32

    if hasattr(lib, "ayaka_gather_host_rows"):
        lib.ayaka_gather_host_rows.argtypes = [c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_vp]
        lib.ayaka_gather_host_rows.restype = c_i32
    if hasattr(lib, "ayaka_gdn_conv_verify"):
        lib.ayaka_gdn_conv_verify.argtypes = [*([c_vp] * 7), *([c_i32] * 5), c_vp]
        lib.ayaka_gdn_conv_verify.restype = c_i32
        lib.ayaka_gdn_conv_commit.argtypes = [*([c_vp] * 5), *([c_i32] * 5), c_vp]
        lib.ayaka_gdn_conv_commit.restype = c_i32
    if hasattr(lib, "ayaka_gdn_conv_prefill"):
        lib.ayaka_gdn_conv_prefill.argtypes = [*([c_vp] * 7), *([c_i32] * 5), c_vp]
        lib.ayaka_gdn_conv_prefill.restype = c_i32
        lib.ayaka_gdn_delta_prefill.argtypes = [
            *([c_vp] * 9),
            *([c_i32] * 5),
            c_f32,
            c_i32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_gdn_delta_prefill.restype = c_i32

    if hasattr(lib, "ayaka_mla_attention"):
        lib.ayaka_mla_attention.argtypes = [*([c_vp] * 10), *([c_i32] * 8), *([c_f32] * 3), c_vp]
        lib.ayaka_mla_attention.restype = c_i32
        lib.ayaka_mla_store.argtypes = [*([c_vp] * 5), *([c_i32] * 3), *([c_f32] * 2), c_vp]
        lib.ayaka_mla_store.restype = c_i32

    if hasattr(lib, "ayaka_sealkv_tiered_available"):
        lib.ayaka_sealkv_tiered_available.argtypes = []
        lib.ayaka_sealkv_tiered_available.restype = c_i32

        lib.ayaka_sealkv_tiered_build_group_index.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_sealkv_tiered_build_group_index.restype = c_i32

        lib.ayaka_sealkv_tiered_slab_decode_partial.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_f32,
            c_vp,
        ]
        lib.ayaka_sealkv_tiered_slab_decode_partial.restype = c_i32

        lib.ayaka_sealkv_tiered_merge_partials.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_vp,
        ]
        lib.ayaka_sealkv_tiered_merge_partials.restype = c_i32

    if hasattr(lib, "ayaka_nvfp4_inkling_moe"):
        lib.ayaka_nvfp4_inkling_moe.argtypes = (
            [c_vp] * 13 + [c_i32] * 4 + [c_f32, c_f32, c_i32, c_vp]
        )
        lib.ayaka_nvfp4_inkling_moe.restype = c_i32

    if hasattr(lib, "ayaka_nvfp4_inkling_moe_grouped"):
        lib.ayaka_nvfp4_inkling_moe_grouped.argtypes = (
            [c_vp] * 16 + [c_i32] * 5 + [ctypes.c_float] * 2 + [c_vp]
        )
        lib.ayaka_nvfp4_inkling_moe_grouped.restype = c_i32
        lib.ayaka_mxfp8_inkling_moe_grouped.argtypes = (
            [c_vp] * 12 + [c_i32] * 5 + [ctypes.c_float] * 2 + [c_vp]
        )
        lib.ayaka_mxfp8_inkling_moe_grouped.restype = c_i32

    if hasattr(lib, "ayaka_nvfp4_inkling_moe_slots"):
        lib.ayaka_nvfp4_inkling_moe_slots.argtypes = (
            [c_vp] * 13 + [c_i32] * 5 + [ctypes.c_float] * 2 + [c_vp]
        )
        lib.ayaka_nvfp4_inkling_moe_slots.restype = c_i32
        lib.ayaka_mxfp8_inkling_moe_slots.argtypes = (
            [c_vp] * 9 + [c_i32] * 5 + [ctypes.c_float] * 2 + [c_vp]
        )
        lib.ayaka_mxfp8_inkling_moe_slots.restype = c_i32

    if hasattr(lib, "ayaka_mxfp8_inkling_moe"):
        lib.ayaka_mxfp8_inkling_moe.argtypes = (
            [c_vp] * 9 + [c_i32] * 4 + [c_f32, c_f32, c_i32, c_vp]
        )
        lib.ayaka_mxfp8_inkling_moe.restype = c_i32

    if hasattr(lib, "ayaka_rel_attn_window_decode"):
        lib.ayaka_rel_attn_window_decode.argtypes = [c_vp] * 8 + [c_i32] * 6 + [c_f32, c_vp]
        lib.ayaka_rel_attn_window_decode.restype = c_i32

    if hasattr(lib, "ayaka_rel_attn_ring_decode"):
        lib.ayaka_rel_attn_ring_decode.argtypes = [c_vp] * 8 + [c_i32] * 7 + [c_f32, c_vp]
        lib.ayaka_rel_attn_ring_decode.restype = c_i32

    if hasattr(lib, "ayaka_rel_attn_paged_decode"):
        lib.ayaka_rel_attn_paged_decode.argtypes = (
            [c_vp] * 11 + [c_i32] * 11 + [c_f32, c_f32, c_f32, c_vp]
        )
        lib.ayaka_rel_attn_paged_decode.restype = c_i32

    if hasattr(lib, "ayaka_rel_attn_window_prefill"):
        lib.ayaka_rel_attn_window_prefill.argtypes = [c_vp] * 6 + [c_i32] * 9 + [c_f32, c_vp]
        lib.ayaka_rel_attn_window_prefill.restype = c_i32

    if hasattr(lib, "ayaka_inkling_residual_attention"):
        lib.ayaka_inkling_residual_attention.argtypes = [c_vp] * 4 + [c_i32] * 4 + [c_f32, c_vp]
        lib.ayaka_inkling_residual_attention.restype = c_i32
        lib.ayaka_inkling_rms_norm.argtypes = (
            [c_vp] * 4 + [c_i32, c_i32, c_f32] + [c_i32] * 3 + [c_vp]
        )
        lib.ayaka_inkling_rms_norm.restype = c_i32
        lib.ayaka_inkling_gate_merge.argtypes = [c_vp] * 6 + [c_i32] * 4 + [c_vp]
        lib.ayaka_inkling_gate_merge.restype = c_i32
        lib.ayaka_inkling_short_conv.argtypes = [c_vp] * 7 + [c_i32] * 6 + [c_f32, c_i32, c_vp]
        lib.ayaka_inkling_short_conv.restype = c_i32
        lib.ayaka_inkling_head_vectors.argtypes = (
            [c_vp] * 4 + [c_i32] * 4 + [c_f32] * 3 + [c_i32, c_vp]
        )
        lib.ayaka_inkling_head_vectors.restype = c_i32
        lib.ayaka_inkling_sigmoid_product.argtypes = [c_vp] * 3 + [c_i64, c_i32, c_vp]
        lib.ayaka_inkling_sigmoid_product.restype = c_i32


def _load_library() -> ctypes.CDLL | None:
    global _lib_cache, _lib_probed
    if _lib_probed:
        return _lib_cache
    _lib_probed = True
    for candidate in _candidate_library_paths():
        if not candidate.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(candidate))
            _bind_signatures(lib)
            _bind_split_signatures(lib)
        except (OSError, AttributeError):
            continue
        _lib_cache = lib
        return lib
    return None


def has_sealkv_pairs() -> bool:
    """Only use tagged pair formats with libraries that implement them."""
    lib = _load_library()
    return (
        lib is not None and hasattr(lib, "ayaka_sealkv_pair_v2") and lib.ayaka_sealkv_pair_v2() == 1
    )


def has_sealkv_tiered() -> bool:
    """Return ``True`` when the compiled native library exposes SealKV Tiered kernels."""
    lib = _load_library()
    return (
        lib is not None
        and hasattr(lib, "ayaka_sealkv_tiered_available")
        and int(lib.ayaka_sealkv_tiered_available()) == 1
    )


def has_signed_sphere() -> bool:
    lib = _load_library()
    return lib is not None and hasattr(lib, "ayaka_sphere_select_signed")


def is_available() -> bool:
    """Return ``True`` when the compiled native CUDA kernel library can be loaded."""
    return _load_library() is not None


def abi_version() -> int:
    """Return compiled native library ABI version (raises if unavailable)."""
    lib = _load_library()
    if lib is None:
        raise BackendError("ayaka_cuda_kernels library is not available")
    return int(lib.ayaka_kernels_abi_version())


def _dtype_code(tensor: Tensor) -> int:
    torch = require_torch(capability="ops.cuda")
    if tensor.dtype == torch.bfloat16:
        return _DTYPE_BF16
    if tensor.dtype == torch.float16:
        return _DTYPE_FP16
    if tensor.dtype == torch.float32:
        return _DTYPE_FP32
    raise BackendError(f"unsupported CUDA kernel tensor dtype: {tensor.dtype}")


def _current_stream_ptr(tensor: Tensor) -> int:
    torch = require_torch(capability="ops.cuda")
    return int(torch.cuda.current_stream(tensor.device).cuda_stream)


def _require_lib() -> ctypes.CDLL:
    lib = _load_library()
    if lib is None:
        raise BackendError("ayaka_cuda_kernels library is not built or not found")
    return lib


def wht_int4_encode(src: Tensor, signs: Tensor, dst: Tensor) -> None:
    """Fused warp-level FWHT + Rademacher sign + symmetric INT4 encode on CUDA."""
    lib = _require_lib()
    src_c = src.contiguous()
    signs_c = signs.contiguous()
    if not dst.is_contiguous():
        raise BackendError("wht_int4_encode requires contiguous dst tensor")
    head_dim = int(src_c.shape[-1])
    num_rows = int(src_c.numel() // head_dim)
    rc = int(
        lib.ayaka_wht_int4_encode(
            ctypes.c_void_p(src_c.data_ptr()),
            ctypes.c_void_p(signs_c.data_ptr()),
            ctypes.c_void_p(dst.data_ptr()),
            num_rows,
            head_dim,
            _dtype_code(src_c),
            ctypes.c_void_p(_current_stream_ptr(src_c)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_wht_int4_encode failed with status {rc}")


def wht_int4_decode(src: Tensor, signs: Tensor, dst: Tensor) -> None:
    """Fused warp-level symmetric INT4 unpack + inverse FWHT + signs decode on CUDA."""
    lib = _require_lib()
    src_c = src.contiguous()
    signs_c = signs.contiguous()
    if not dst.is_contiguous():
        raise BackendError("wht_int4_decode requires contiguous dst tensor")
    head_dim = int(dst.shape[-1])
    num_rows = int(dst.numel() // head_dim)
    rc = int(
        lib.ayaka_wht_int4_decode(
            ctypes.c_void_p(src_c.data_ptr()),
            ctypes.c_void_p(signs_c.data_ptr()),
            ctypes.c_void_p(dst.data_ptr()),
            num_rows,
            head_dim,
            _dtype_code(dst),
            ctypes.c_void_p(_current_stream_ptr(dst)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_wht_int4_decode failed with status {rc}")


def fp8_host_encode(src: Tensor, dst: Tensor) -> None:
    """Fused per-vector FP8 E4M3FN + FP32 scale encode on CUDA."""
    lib = _require_lib()
    src_c = src.contiguous()
    if not dst.is_contiguous():
        raise BackendError("fp8_host_encode requires contiguous dst tensor")
    dim = int(src_c.shape[-1])
    num_rows = int(src_c.numel() // dim)
    rc = int(
        lib.ayaka_fp8_host_encode(
            ctypes.c_void_p(src_c.data_ptr()),
            ctypes.c_void_p(dst.data_ptr()),
            num_rows,
            dim,
            _dtype_code(src_c),
            ctypes.c_void_p(_current_stream_ptr(src_c)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_fp8_host_encode failed with status {rc}")


def fp8_host_decode(src: Tensor, dst: Tensor) -> None:
    """Fused per-vector FP8 E4M3FN + FP32 scale decode on CUDA."""
    lib = _require_lib()
    src_c = src.contiguous()
    if not dst.is_contiguous():
        raise BackendError("fp8_host_decode requires contiguous dst tensor")
    dim = int(dst.shape[-1])
    num_rows = int(dst.numel() // dim)
    rc = int(
        lib.ayaka_fp8_host_decode(
            ctypes.c_void_p(src_c.data_ptr()),
            ctypes.c_void_p(dst.data_ptr()),
            num_rows,
            dim,
            _dtype_code(dst),
            ctypes.c_void_p(_current_stream_ptr(dst)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_fp8_host_decode failed with status {rc}")


def reshape_and_cache(
    k: Tensor,
    v: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    slot_mapping: Tensor,
    *,
    layout: KVLayoutKind,
    is_fp8: bool,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> None:
    """Fused single-launch KV cache store supporting NHD/HND and Raw/FP8 E4M3FN."""
    lib = _require_lib()
    torch = require_torch(capability="ops.cuda")
    k_c = k.contiguous()
    v_c = v.contiguous()
    slots = slot_mapping.to(dtype=torch.int64).contiguous()
    num_tokens, num_kv_heads, head_dim = (
        int(k_c.shape[0]),
        int(k_c.shape[1]),
        int(k_c.shape[2]),
    )
    block_size = int(k_cache.shape[1] if layout is KVLayoutKind.NHD else k_cache.shape[2])
    layout_code = _LAYOUT_NHD if layout is KVLayoutKind.NHD else _LAYOUT_HND
    rc = int(
        lib.ayaka_reshape_and_cache(
            ctypes.c_void_p(k_c.data_ptr()),
            ctypes.c_void_p(v_c.data_ptr()),
            ctypes.c_void_p(k_cache.data_ptr()),
            ctypes.c_void_p(v_cache.data_ptr()),
            ctypes.c_void_p(slots.data_ptr()),
            num_tokens,
            num_kv_heads,
            head_dim,
            block_size,
            layout_code,
            _dtype_code(k_c),
            1 if is_fp8 else 0,
            float(k_scale),
            float(v_scale),
            ctypes.c_void_p(_current_stream_ptr(k_c)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_reshape_and_cache failed with status {rc}")


def sphere_topk_cofetch(
    queries: Tensor,
    centroids: Tensor,
    block_table: Tensor,
    kv_num_blocks: Tensor,
    out_indices: Tensor,
    out_counts: Tensor,
    *,
    top_k: int,
    sink_blocks: int,
    local_blocks: int,
    sealed_centroids: Tensor | None = None,
    radii: Tensor | None = None,
    sealed_radii: Tensor | None = None,
    rope_dim: int = 0,
    beta: float = 0.10,
    cofetch: bool = True,
) -> None:
    """Rank recovered centers plus beta times the split radius margin.

    Positive IDs address raw rows and negatives address sealed rows. Zero
    means padding. The sparse budget includes successors. A count of -1
    requests full attention, -2 denotes invalid metadata. Never prune using
    this ranking score. Radii may be omitted for point summaries.
    """
    lib = _require_lib()
    torch = require_torch(capability="ops.cuda")
    if not hasattr(lib, "ayaka_sphere_select_signed"):
        raise BackendError("signed SphereIndex requires rebuilding the CUDA library")
    if queries.ndim != 2 or not queries.is_cuda or block_table.ndim != 2:
        raise ValueError("expected CUDA queries [batch,D] and table [batch,width]")
    batch, dim = queries.shape
    if (
        min(top_k, sink_blocks, local_blocks, rope_dim) < 0
        or rope_dim > dim
        or not 0 <= beta < float("inf")
    ):
        raise ValueError("invalid SphereIndex parameters")
    if (
        block_table.size(0) != batch
        or kv_num_blocks.shape != (batch,)
        or out_counts.shape != (batch,)
        or out_indices.ndim != 2
        or out_indices.size(0) != batch
    ):
        raise ValueError("inconsistent SphereIndex batch")
    for tensor in (block_table, kv_num_blocks, out_indices, out_counts):
        if (
            tensor.dtype != torch.int32
            or not tensor.is_contiguous()
            or tensor.device != queries.device
        ):
            raise ValueError("expected contiguous int32 table and outputs on query device")
    for pool, radius in ((centroids, radii), (sealed_centroids, sealed_radii)):
        if pool is None:
            if radius is not None:
                raise ValueError("radii require centroids")
            continue
        if (
            pool.device != queries.device
            or pool.dtype != queries.dtype
            or pool.ndim != 2
            or pool.size(1) != dim
            or not pool.is_contiguous()
        ):
            raise ValueError("expected contiguous recovered centroids matching queries")
        if radius is not None and (
            radius.device != queries.device
            or radius.dtype != torch.float16
            or radius.shape != (pool.size(0), 2)
            or not radius.is_contiguous()
        ):
            raise ValueError("expected contiguous FP16 radii [pool,2]")
    q = queries.contiguous()
    buffers = (
        q,
        centroids,
        sealed_centroids,
        radii,
        sealed_radii,
        block_table,
        kv_num_blocks,
        out_indices,
        out_counts,
    )
    rc = lib.ayaka_sphere_select_signed(
        *(None if t is None else ctypes.c_void_p(t.data_ptr()) for t in buffers),
        batch,
        block_table.size(1),
        dim,
        top_k,
        sink_blocks,
        local_blocks,
        out_indices.size(1),
        _dtype_code(q),
        centroids.size(0),
        0 if sealed_centroids is None else sealed_centroids.size(0),
        rope_dim,
        int(cofetch),
        beta,
        ctypes.c_void_p(_current_stream_ptr(q)),
    )
    if rc != 0:
        raise BackendError(f"ayaka_sphere_select_signed failed with status {rc}")


_SINGLE_LAUNCH_DECODE: bool = True


def _decode_split_counters(q: Tensor, stream: int, count: int) -> Tensor:
    from ayaka.ops.backends.cuda._workspaces import counter_workspace

    return counter_workspace(q.device, stream, count)


def has_decode_segments() -> bool:
    """Whether decode attention gives a request the same bits in a batch of any size."""
    lib = _load_library()
    return lib is not None and hasattr(lib, "ayaka_paged_decode_segments")


#: How many blocks share the segments of a request, by everything that decides it. Asking costs more
#: than the launch of a small kernel.
_decode_pieces: dict[tuple[int, ...], int] = {}


def paged_decode_segments(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    kv_lengths: Tensor,
    out: Tensor,
    *,
    block_size: int,
    layout: KVLayoutKind,
    is_fp8: bool,
    scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    window: int | None = None,
    sinks: Tensor | None = None,
    pieces: int | None = None,
) -> bool:
    """Attend one row per request; the result of a request depends on nothing else in the batch.

    ``pieces`` is the number of blocks that share the tokens of a request and a group of its heads.
    It changes the speed and no bit of the result; by default the library chooses it.

    Returns:
        ``False``, with nothing done, if the library or the kernel does not cover these inputs.
    """
    from ayaka.ops.backends.cuda._workspaces import counter_workspace, scratch_workspace

    lib = _require_lib()
    if not hasattr(lib, "ayaka_paged_decode_segments"):
        return False
    batch, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_kv_heads = int(k_cache.shape[2] if layout is KVLayoutKind.NHD else k_cache.shape[1])
    dtype = _dtype_code(q)
    room = int(block_table.shape[1]) * block_size
    shape = (batch, num_heads, num_kv_heads, head_dim, dtype, int(is_fp8), room)
    if pieces is None:
        key = (id(lib), int(q.device.index or 0), *shape)
        known = _decode_pieces.get(key)
        if known is None:
            known = _decode_pieces[key] = int(lib.ayaka_paged_decode_pieces(*shape))
        pieces = known
    if pieces < 1:
        return False
    stream = _current_stream_ptr(q)
    # Held until the launch: during a capture nothing else keeps them, and the second would get the
    # memory of the first.
    partials: Tensor | None = None
    counters: Tensor | None = None
    if pieces > 1:
        count = batch * num_heads
        counters = counter_workspace(q.device, stream, count)
        size = count * _DECODE_SEGMENTS * (head_dim + 2)
        partials = scratch_workspace(q.device, stream, size)
    rc = int(
        lib.ayaka_paged_decode_segments(
            q.data_ptr(),
            k_cache.data_ptr(),
            v_cache.data_ptr(),
            block_table.data_ptr(),
            kv_lengths.data_ptr(),
            None if sinks is None else sinks.data_ptr(),
            None if partials is None else partials.data_ptr(),
            None if counters is None else counters.data_ptr(),
            out.data_ptr(),
            batch,
            num_heads,
            num_kv_heads,
            head_dim,
            int(block_size),
            int(block_table.shape[1]),
            pieces,
            _LAYOUT_NHD if layout is KVLayoutKind.NHD else _LAYOUT_HND,
            dtype,
            int(is_fp8),
            float(scale),
            float(k_scale),
            float(v_scale),
            0 if window is None else int(window),
            stream,
        )
    )
    if rc == _UNSUPPORTED:
        return False
    if rc != 0:
        raise BackendError(f"ayaka_paged_decode_segments failed with status {rc}")
    return True


def has_shared_decode() -> bool:
    """Whether decode attention can read the common tokens of several requests once."""
    lib = _load_library()
    return lib is not None and hasattr(lib, "ayaka_paged_decode_shared")


def paged_decode_shared(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    kv_lengths: Tensor,
    groups: Tensor,
    out: Tensor,
    *,
    block_size: int,
    layout: KVLayoutKind,
    is_fp8: bool,
    scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    sinks: Tensor | None = None,
) -> bool:
    """Attend the rows that ``groups`` names, one per request, and leave the others alone.

    ``groups`` is what :func:`~ayaka.ops.backends.cuda._shared_prefix.shared_places` returns.

    Returns:
        ``False``, with nothing done, if the library or the kernel does not cover these inputs.
    """
    lib = _require_lib()
    if not hasattr(lib, "ayaka_paged_decode_shared"):
        return False
    batch, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_kv_heads = int(k_cache.shape[2] if layout is KVLayoutKind.NHD else k_cache.shape[1])
    stream = _current_stream_ptr(q)
    shape = (num_heads, num_kv_heads, head_dim, int(block_size))
    scratch = _ragged_scratch(lib.ayaka_paged_decode_shared_workspace_bytes, stream, q, *shape)
    rc = int(
        lib.ayaka_paged_decode_shared(
            q.data_ptr(),
            k_cache.data_ptr(),
            v_cache.data_ptr(),
            block_table.data_ptr(),
            kv_lengths.data_ptr(),
            groups.data_ptr(),
            None if sinks is None else sinks.data_ptr(),
            out.data_ptr(),
            batch,
            *shape,
            int(block_table.shape[1]),
            _LAYOUT_NHD if layout is KVLayoutKind.NHD else _LAYOUT_HND,
            _dtype_code(q),
            int(is_fp8),
            float(scale),
            float(k_scale),
            float(v_scale),
            *scratch,
            stream,
        )
    )
    if rc == _UNSUPPORTED:
        return False
    if rc != 0:
        raise BackendError(f"ayaka_paged_decode_shared failed with status {rc}")
    return True


def paged_decode_splitkv(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    kv_lengths: Tensor,
    out: Tensor,
    *,
    block_size: int,
    layout: KVLayoutKind,
    is_fp8: bool,
    scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    window: int | None = None,
    sinks: Tensor | None = None,
    num_splits: int = 1,
    partial_o: Tensor | None = None,
    partial_m: Tensor | None = None,
    partial_l: Tensor | None = None,
    counters: Tensor | None = None,
) -> None:
    """Fused Split-KV FlashDecoding over paged KV buffers (CUDA-Graph safe)."""
    lib = _require_lib()
    batch, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_kv_heads = int(k_cache.shape[2] if layout is KVLayoutKind.NHD else k_cache.shape[1])
    max_blocks = int(block_table.shape[1])
    layout_code = _LAYOUT_NHD if layout is KVLayoutKind.NHD else _LAYOUT_HND
    stream = _current_stream_ptr(q)
    sinks_ptr = ctypes.c_void_p(sinks.data_ptr()) if sinks is not None else ctypes.c_void_p(0)
    po_ptr = ctypes.c_void_p(partial_o.data_ptr()) if partial_o is not None else ctypes.c_void_p(0)
    pm_ptr = ctypes.c_void_p(partial_m.data_ptr()) if partial_m is not None else ctypes.c_void_p(0)
    pl_ptr = ctypes.c_void_p(partial_l.data_ptr()) if partial_l is not None else ctypes.c_void_p(0)
    if num_splits > 1 and _SINGLE_LAUNCH_DECODE and hasattr(lib, "ayaka_paged_decode_splitkv_ex"):
        cnt = counters
        if cnt is None and batch > 0 and num_heads > 0:
            cnt = _decode_split_counters(q, stream, batch * num_heads)
        cnt_ptr = ctypes.c_void_p(cnt.data_ptr()) if cnt is not None else ctypes.c_void_p(0)
        rc = int(
            lib.ayaka_paged_decode_splitkv_ex(
                ctypes.c_void_p(q.data_ptr()),
                ctypes.c_void_p(k_cache.data_ptr()),
                ctypes.c_void_p(v_cache.data_ptr()),
                ctypes.c_void_p(block_table.data_ptr()),
                ctypes.c_void_p(kv_lengths.data_ptr()),
                sinks_ptr,
                po_ptr,
                pm_ptr,
                pl_ptr,
                cnt_ptr,
                ctypes.c_void_p(out.data_ptr()),
                batch,
                num_heads,
                num_kv_heads,
                head_dim,
                int(block_size),
                max_blocks,
                int(num_splits),
                layout_code,
                _dtype_code(q),
                1 if is_fp8 else 0,
                float(scale),
                float(k_scale),
                float(v_scale),
                int(window) if window is not None else 0,
                ctypes.c_void_p(stream),
            )
        )
        if rc != 0:
            raise BackendError(f"ayaka_paged_decode_splitkv_ex failed with status {rc}")
        return
    rc = int(
        lib.ayaka_paged_decode_splitkv(
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_void_p(k_cache.data_ptr()),
            ctypes.c_void_p(v_cache.data_ptr()),
            ctypes.c_void_p(block_table.data_ptr()),
            ctypes.c_void_p(kv_lengths.data_ptr()),
            sinks_ptr,
            po_ptr,
            pm_ptr,
            pl_ptr,
            ctypes.c_void_p(out.data_ptr()),
            batch,
            num_heads,
            num_kv_heads,
            head_dim,
            int(block_size),
            max_blocks,
            int(num_splits),
            layout_code,
            _dtype_code(q),
            1 if is_fp8 else 0,
            float(scale),
            float(k_scale),
            float(v_scale),
            int(window) if window is not None else 0,
            ctypes.c_void_p(stream),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_paged_decode_splitkv failed with status {rc}")


def _ragged_scratch(
    size_of: Callable[..., int], stream: int, q: Tensor, *shape: int
) -> tuple[ctypes.c_void_p, int]:
    """Where the blocks of a step with few rows meet, or nothing for one that is not split."""
    counters = ctypes.c_int64()
    size = int(size_of(int(q.shape[0]), *shape, _dtype_code(q), ctypes.byref(counters)))
    if not size:
        return ctypes.c_void_p(0), 0
    from ayaka.ops.backends.cuda._workspaces import split_workspace

    memory = split_workspace(q.device, stream, size, counters.value, "attention")
    return ctypes.c_void_p(memory.data_ptr()), size


def paged_ragged_attention(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    kv_lengths: Tensor,
    request_of_row: Tensor,
    row_positions: Tensor,
    out: Tensor,
    *,
    block_size: int,
    layout: KVLayoutKind,
    is_fp8: bool,
    scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    window: int | None = None,
    sinks: Tensor | None = None,
) -> None:
    """Unified ragged PagedAttention for PREFILL, VERIFY, and MIXED steps (CUDA-Graph safe).

    Runs on Tensor Cores for BF16 and FP16 queries over blocks of a multiple of 16 tokens.
    """
    lib = _require_lib()
    total_rows, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_kv_heads = int(k_cache.shape[2] if layout is KVLayoutKind.NHD else k_cache.shape[1])
    max_blocks = int(block_table.shape[1])
    layout_code = _LAYOUT_NHD if layout is KVLayoutKind.NHD else _LAYOUT_HND
    sinks_ptr = ctypes.c_void_p(sinks.data_ptr()) if sinks is not None else ctypes.c_void_p(0)
    stream = _current_stream_ptr(q)
    name = "ayaka_paged_ragged_attention"
    requests: tuple[int, ...] = ()
    scratch: tuple[object, ...] = ()
    if hasattr(lib, f"{name}_ex"):
        name = f"{name}_ex"
        requests = (int(kv_lengths.shape[0]),)
        shape = (*requests, num_heads, num_kv_heads, head_dim, int(block_size))
        scratch = _ragged_scratch(lib.ayaka_paged_ragged_workspace_bytes, stream, q, *shape)
    rc = int(
        getattr(lib, name)(
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_void_p(k_cache.data_ptr()),
            ctypes.c_void_p(v_cache.data_ptr()),
            ctypes.c_void_p(block_table.data_ptr()),
            ctypes.c_void_p(kv_lengths.data_ptr()),
            ctypes.c_void_p(request_of_row.data_ptr()),
            ctypes.c_void_p(row_positions.data_ptr()),
            sinks_ptr,
            ctypes.c_void_p(out.data_ptr()),
            total_rows,
            *requests,
            num_heads,
            num_kv_heads,
            head_dim,
            int(block_size),
            max_blocks,
            layout_code,
            _dtype_code(q),
            1 if is_fp8 else 0,
            float(scale),
            float(k_scale),
            float(v_scale),
            int(window) if window is not None else 0,
            *scratch,
            ctypes.c_void_p(stream),
        )
    )
    if rc != 0:
        raise BackendError(f"{name} failed with status {rc}")


def build_decode_metadata_gpu(
    kv_lengths: Tensor,
    block_table: Tensor,
    positions_out: Tensor,
    slot_mapping_out: Tensor,
    *,
    block_size: int,
) -> None:
    """Compute decode ``positions`` and ``slot_mapping`` directly on GPU with 0 host sync."""
    lib = _require_lib()
    batch = int(kv_lengths.shape[0])
    max_blocks = int(block_table.shape[1])
    rc = int(
        lib.ayaka_build_decode_metadata_gpu(
            ctypes.c_void_p(kv_lengths.data_ptr()),
            ctypes.c_void_p(block_table.data_ptr()),
            ctypes.c_void_p(positions_out.data_ptr()),
            ctypes.c_void_p(slot_mapping_out.data_ptr()),
            batch,
            max_blocks,
            int(block_size),
            ctypes.c_void_p(_current_stream_ptr(kv_lengths)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_build_decode_metadata_gpu failed with status {rc}")


def symm_allreduce_1shot(peer_tensors: Sequence[Tensor], out: Tensor) -> None:
    """CUDA-Graph-safe 1-shot symmetric AllReduce (sum) across 2, 4, or 8 peer device buffers."""
    lib = _require_lib()
    world_size = len(peer_tensors)
    if world_size not in (2, 4, 8):
        raise BackendError(f"symm_allreduce_1shot requires 2, 4, or 8 peers, got {world_size}")
    ptrs_arr = (ctypes.c_void_p * world_size)(*(t.data_ptr() for t in peer_tensors))
    rc = int(
        lib.ayaka_symm_allreduce_1shot(
            ctypes.byref(ptrs_arr),
            ctypes.c_void_p(out.data_ptr()),
            world_size,
            int(out.numel()),
            _dtype_code(out),
            ctypes.c_void_p(_current_stream_ptr(out)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_symm_allreduce_1shot failed with status {rc}")


def symm_allreduce_max_f32(peer_tensors: Sequence[Tensor], out: Tensor) -> None:
    """CUDA-Graph-safe 1-shot symmetric AllReduce (max FP32) across 2, 4, or 8 peers."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_symm_allreduce_max_f32"):
        raise BackendError("ayaka_cuda_kernels was built without ayaka_symm_allreduce_max_f32")
    world_size = len(peer_tensors)
    if world_size not in (2, 4, 8):
        raise BackendError(f"symm_allreduce_max_f32 requires 2, 4, or 8 peers, got {world_size}")
    ptrs_arr = (ctypes.c_void_p * world_size)(*(t.data_ptr() for t in peer_tensors))
    rc = int(
        lib.ayaka_symm_allreduce_max_f32(
            ctypes.byref(ptrs_arr),
            ctypes.c_void_p(out.data_ptr()),
            world_size,
            int(out.numel()),
            ctypes.c_void_p(_current_stream_ptr(out)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_symm_allreduce_max_f32 failed with status {rc}")


def sealkv_block_bytes(head_dim: int, bits: int) -> int:
    """Return 16-byte-aligned sealed record size in bytes from the native CUDA library."""
    lib = _require_lib()
    val = int(lib.ayaka_sealkv_block_bytes(int(head_dim), int(bits)))
    if val <= 0:
        raise BackendError(f"ayaka_sealkv_block_bytes rejected head_dim={head_dim}, bits={bits}")
    return val


def sealkv_seal_blocks(
    raw_cache: Tensor,
    signs: Tensor,
    src_block_ids: Tensor,
    dst_block_ids: Tensor,
    sealed_cache: Tensor,
    *,
    layout: KVLayoutKind,
    bits: int,
) -> None:
    """Fused SealKV VRAM block sealing (RHT + pairwise FP32 BMS + Lloyd-Max packing)."""
    lib = _require_lib()
    num_seal = int(src_block_ids.numel())
    if num_seal == 0:
        return
    num_kv_heads = int(raw_cache.shape[2] if layout is KVLayoutKind.NHD else raw_cache.shape[1])
    head_dim = int(raw_cache.shape[3])
    layout_code = _LAYOUT_NHD if layout is KVLayoutKind.NHD else _LAYOUT_HND
    rc = int(
        lib.ayaka_sealkv_seal_blocks(
            ctypes.c_void_p(raw_cache.data_ptr()),
            ctypes.c_void_p(signs.data_ptr()),
            ctypes.c_void_p(src_block_ids.data_ptr()),
            ctypes.c_void_p(dst_block_ids.data_ptr()),
            ctypes.c_void_p(sealed_cache.data_ptr()),
            num_seal,
            num_kv_heads,
            head_dim,
            layout_code,
            _dtype_code(raw_cache),
            int(bits),
            ctypes.c_void_p(_current_stream_ptr(raw_cache)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sealkv_seal_blocks failed with status {rc}")


def sealkv_seal_blocks_batched(
    raw_cache: Tensor,
    signs: Tensor,
    src_block_ids: Tensor,
    dst_block_ids: Tensor,
    sealed_cache: Tensor,
    *,
    layout: KVLayoutKind,
    bits: int,
) -> bool:
    """Seal ``src_block_ids -> dst_block_ids`` across all layers in a single CUDA launch.

    Returns ``True`` when the native batched kernel ran, or ``False`` if the loaded library
    predates ``ayaka_sealkv_seal_blocks_batched`` so callers can fall back to per-layer sealing.
    """
    lib = _require_lib()
    if not hasattr(lib, "ayaka_sealkv_seal_blocks_batched"):
        return False
    num_seal = int(src_block_ids.numel())
    num_layers = int(raw_cache.shape[0])
    if num_seal == 0 or num_layers == 0:
        return True
    num_kv_heads = int(raw_cache.shape[3] if layout is KVLayoutKind.NHD else raw_cache.shape[2])
    head_dim = int(raw_cache.shape[4])
    layout_code = _LAYOUT_NHD if layout is KVLayoutKind.NHD else _LAYOUT_HND
    raw_layer_stride = int(raw_cache.stride(0))
    sealed_layer_stride = int(sealed_cache.stride(0))
    rc = int(
        lib.ayaka_sealkv_seal_blocks_batched(
            ctypes.c_void_p(raw_cache.data_ptr()),
            ctypes.c_void_p(signs.data_ptr()),
            ctypes.c_void_p(src_block_ids.data_ptr()),
            ctypes.c_void_p(dst_block_ids.data_ptr()),
            ctypes.c_void_p(sealed_cache.data_ptr()),
            num_layers,
            num_seal,
            num_kv_heads,
            head_dim,
            layout_code,
            _dtype_code(raw_cache),
            int(bits),
            raw_layer_stride,
            sealed_layer_stride,
            ctypes.c_void_p(_current_stream_ptr(raw_cache)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sealkv_seal_blocks_batched failed with status {rc}")
    return True


def has_tiled_sphere() -> bool:
    """Whether the native library provides FlashCore v2 tiled SphereIndex & SuperPageV2."""
    lib = _load_library()
    return lib is not None and hasattr(lib, "ayaka_sphere_select_tiled")


def sealkv_seal_blocks_batched_indexed(
    raw_cache: Tensor,
    signs: Tensor,
    src_block_ids: Tensor,
    dst_block_ids: Tensor,
    sealed_cache: Tensor,
    index_centroids_q4: Tensor | None,
    index_meta_fp16: Tensor | None,
    *,
    layout: KVLayoutKind,
    bits: int,
    rope_dim: int = 0,
    index_dst_ids: Tensor | None = None,
) -> bool:
    """Seal blocks across all layers and emit persistent INT4 SphereIndex in one CUDA launch."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_sealkv_seal_blocks_batched_indexed"):
        return False
    num_seal = int(src_block_ids.numel())
    num_layers = int(raw_cache.shape[0])
    if num_seal == 0 or num_layers == 0:
        return True
    num_kv_heads = int(raw_cache.shape[3] if layout is KVLayoutKind.NHD else raw_cache.shape[2])
    head_dim = int(raw_cache.shape[4])
    layout_code = _LAYOUT_NHD if layout is KVLayoutKind.NHD else _LAYOUT_HND
    raw_layer_stride = int(raw_cache.stride(0))
    sealed_layer_stride = int(sealed_cache.stride(0))
    idx_dst_ptr = (
        ctypes.c_void_p(index_dst_ids.data_ptr())
        if index_dst_ids is not None
        else ctypes.c_void_p(0)
    )
    idx_c_ptr = (
        ctypes.c_void_p(index_centroids_q4.data_ptr())
        if index_centroids_q4 is not None
        else ctypes.c_void_p(0)
    )
    idx_m_ptr = (
        ctypes.c_void_p(index_meta_fp16.data_ptr())
        if index_meta_fp16 is not None
        else ctypes.c_void_p(0)
    )
    idx_c_stride = int(index_centroids_q4.stride(0)) if index_centroids_q4 is not None else 0
    idx_m_stride = int(index_meta_fp16.stride(0)) if index_meta_fp16 is not None else 0
    rc = int(
        lib.ayaka_sealkv_seal_blocks_batched_indexed(
            ctypes.c_void_p(raw_cache.data_ptr()),
            ctypes.c_void_p(signs.data_ptr()),
            ctypes.c_void_p(src_block_ids.data_ptr()),
            ctypes.c_void_p(dst_block_ids.data_ptr()),
            idx_dst_ptr,
            ctypes.c_void_p(sealed_cache.data_ptr()),
            idx_c_ptr,
            idx_m_ptr,
            num_layers,
            num_seal,
            num_kv_heads,
            head_dim,
            int(rope_dim),
            layout_code,
            _dtype_code(raw_cache),
            int(bits),
            raw_layer_stride,
            sealed_layer_stride,
            idx_c_stride,
            idx_m_stride,
            ctypes.c_void_p(_current_stream_ptr(raw_cache)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sealkv_seal_blocks_batched_indexed failed with status {rc}")
    return True


def sphere_index_collapse_heads(
    src_centroids_q4: Tensor,
    src_meta_fp16: Tensor,
    block_ids: Tensor,
    dst_centroids_q4: Tensor,
    dst_meta_fp16: Tensor,
    *,
    src_uses_item_index: bool = False,
) -> None:
    """Collapse per-KV-head persistent SphereIndex into 1 head-averaged centroid + max radii."""
    lib = _require_lib()
    num_layers = int(src_centroids_q4.shape[0])
    num_blocks = int(block_ids.numel())
    if num_layers == 0 or num_blocks == 0:
        return
    num_kv_heads = int(src_centroids_q4.shape[2])
    head_dim = int(src_centroids_q4.shape[3]) * 2
    rc = int(
        lib.ayaka_sphere_index_collapse_heads(
            ctypes.c_void_p(src_centroids_q4.data_ptr()),
            ctypes.c_void_p(src_meta_fp16.data_ptr()),
            ctypes.c_void_p(block_ids.data_ptr()),
            ctypes.c_void_p(dst_centroids_q4.data_ptr()),
            ctypes.c_void_p(dst_meta_fp16.data_ptr()),
            num_layers,
            num_blocks,
            num_kv_heads,
            head_dim,
            1 if src_uses_item_index else 0,
            int(src_centroids_q4.stride(0)),
            int(src_meta_fp16.stride(0)),
            int(dst_centroids_q4.stride(0)),
            int(dst_meta_fp16.stride(0)),
            ctypes.c_void_p(_current_stream_ptr(src_centroids_q4)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sphere_index_collapse_heads failed with status {rc}")


def sealkv_superpage_bytes(num_kv_heads: int, head_dim: int, k_bits: int, v_bits: int) -> int:
    """Return 4 KiB-aligned SealKVSuperPageV2 byte size from the native CUDA library."""
    lib = _require_lib()
    val = int(
        lib.ayaka_sealkv_superpage_bytes(int(num_kv_heads), int(head_dim), int(k_bits), int(v_bits))
    )
    if val <= 0:
        raise BackendError(
            "ayaka_sealkv_superpage_bytes rejected "
            f"({num_kv_heads}, {head_dim}, {k_bits}, {v_bits})"
        )
    return val


def sealkv_superpage_pack(
    sealed_k: Tensor,
    sealed_v: Tensor,
    block_ids: Tensor,
    superpage_slab: Tensor,
    *,
    num_kv_heads: int,
    k_rec_bytes: int,
    v_rec_bytes: int,
    superpage_bytes: int,
) -> None:
    """Pack sealed K+V blocks interleaved per KV head into a 4 KiB-aligned SuperPageV2 slab."""
    lib = _require_lib()
    num_blocks = int(block_ids.numel())
    if num_blocks == 0:
        return
    rc = int(
        lib.ayaka_sealkv_superpage_pack(
            ctypes.c_void_p(sealed_k.data_ptr()),
            ctypes.c_void_p(sealed_v.data_ptr()),
            ctypes.c_void_p(block_ids.data_ptr()),
            ctypes.c_void_p(superpage_slab.data_ptr()),
            num_blocks,
            int(num_kv_heads),
            int(k_rec_bytes),
            int(v_rec_bytes),
            int(superpage_bytes),
            ctypes.c_void_p(_current_stream_ptr(sealed_k)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sealkv_superpage_pack failed with status {rc}")


def sealkv_superpage_unpack(
    superpage_slab: Tensor,
    block_ids: Tensor,
    sealed_k: Tensor,
    sealed_v: Tensor,
    *,
    num_kv_heads: int,
    k_rec_bytes: int,
    v_rec_bytes: int,
    superpage_bytes: int,
) -> None:
    """Unpack a SuperPageV2 slab directly into paged sealed K and V VRAM blocks."""
    lib = _require_lib()
    num_blocks = int(block_ids.numel())
    if num_blocks == 0:
        return
    rc = int(
        lib.ayaka_sealkv_superpage_unpack(
            ctypes.c_void_p(superpage_slab.data_ptr()),
            ctypes.c_void_p(block_ids.data_ptr()),
            ctypes.c_void_p(sealed_k.data_ptr()),
            ctypes.c_void_p(sealed_v.data_ptr()),
            num_blocks,
            int(num_kv_heads),
            int(k_rec_bytes),
            int(v_rec_bytes),
            int(superpage_bytes),
            ctypes.c_void_p(_current_stream_ptr(sealed_k)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sealkv_superpage_unpack failed with status {rc}")


def sphere_tiled_scratch_elems(batch: int, width: int, top_k: int) -> int:
    """Minimum scratch element count (scores & indices) required by ``sphere_select_tiled``.

    The score of every block comes first. Past 8192 blocks the sums of each tile of 256 blocks and
    the best ``top_k`` of each segment of 8192 scores follow, until one segment is left.
    """
    tiles = max(1, (width + 255) // 256)
    left = tiles * 256
    total = left
    if left > _SPHERE_CANDIDATES:
        total += 2 * tiles
    while left > _SPHERE_CANDIDATES and 0 < top_k <= SPHERE_MAX_SELECTED:
        left = -(-left // _SPHERE_CANDIDATES) * top_k
        total += left
    return max(1, batch * total)


def sphere_select_tiled(
    q_rot: Tensor,
    index_centroids_q4: Tensor,
    index_meta_fp16: Tensor,
    block_table: Tensor,
    kv_num_blocks: Tensor,
    scratch_scores: Tensor,
    scratch_indices: Tensor,
    out_indices: Tensor,
    out_counts: Tensor,
    *,
    top_k: int,
    sink_blocks: int,
    local_blocks: int,
    rope_dim: int = 0,
    cofetch: bool = True,
    beta: float = 1.0,
    tau_max: float = 1.25,
    is_resident: Tensor | None = None,
    d_alpha: Tensor | None = None,
    q_rope_norm: Tensor | None = None,
    q_nope_norm: Tensor | None = None,
) -> None:
    """Select the ``top_k`` best blocks of each request, the lowest positions among equal ones.

    Raises:
        BackendError: If more than ``SPHERE_MAX_SELECTED`` blocks are asked for, or the scratch
            tensors are smaller than ``sphere_tiled_scratch_elems``.
    """
    lib = _require_lib()
    batch = int(q_rot.shape[0])
    idx_heads = int(q_rot.shape[1])
    head_dim = int(q_rot.shape[2])
    width = int(block_table.shape[1])
    pool_blocks = int(index_centroids_q4.shape[0])
    capacity = int(out_indices.shape[1])
    if max(top_k, capacity) > SPHERE_MAX_SELECTED:
        raise BackendError(
            f"sphere_select_tiled: top_k {top_k} and room for {capacity} blocks, at most "
            f"{SPHERE_MAX_SELECTED} are supported"
        )
    needed = sphere_tiled_scratch_elems(batch, width, top_k)
    if min(int(scratch_scores.numel()), int(scratch_indices.numel())) < needed:
        raise BackendError(f"sphere_select_tiled: scratch tensors need {needed} elements")
    q_rn_ptr = (
        ctypes.c_void_p(q_rope_norm.data_ptr()) if q_rope_norm is not None else ctypes.c_void_p(0)
    )
    q_nn_ptr = (
        ctypes.c_void_p(q_nope_norm.data_ptr()) if q_nope_norm is not None else ctypes.c_void_p(0)
    )
    res_ptr = (
        ctypes.c_void_p(is_resident.data_ptr()) if is_resident is not None else ctypes.c_void_p(0)
    )
    alpha_ptr = ctypes.c_void_p(d_alpha.data_ptr()) if d_alpha is not None else ctypes.c_void_p(0)
    rc = int(
        lib.ayaka_sphere_select_tiled(
            ctypes.c_void_p(q_rot.data_ptr()),
            q_rn_ptr,
            q_nn_ptr,
            ctypes.c_void_p(index_centroids_q4.data_ptr()),
            ctypes.c_void_p(index_meta_fp16.data_ptr()),
            ctypes.c_void_p(block_table.data_ptr()),
            ctypes.c_void_p(kv_num_blocks.data_ptr()),
            res_ptr,
            alpha_ptr,
            ctypes.c_void_p(scratch_scores.data_ptr()),
            ctypes.c_void_p(scratch_indices.data_ptr()),
            ctypes.c_void_p(out_indices.data_ptr()),
            ctypes.c_void_p(out_counts.data_ptr()),
            batch,
            width,
            pool_blocks,
            idx_heads,
            head_dim,
            int(rope_dim),
            int(top_k),
            int(sink_blocks),
            int(local_blocks),
            capacity,
            _dtype_code(q_rot),
            1 if cofetch else 0,
            float(beta),
            float(tau_max),
            ctypes.c_void_p(_current_stream_ptr(q_rot)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sphere_select_tiled failed with status {rc}")


def sphere_reselect_in_cache(
    q_rot: Tensor,
    index_centroids_q4: Tensor,
    index_meta_fp16: Tensor,
    cand_logical: Tensor,
    cand_index_ids: Tensor,
    cand_phys_or_slot: Tensor,
    cand_is_uva: Tensor,
    cand_counts: Tensor,
    cold_slots_out: Tensor,
    cold_offsets_out: Tensor,
    *,
    top_k: int,
    rope_dim: int = 0,
    beta: float = 1.0,
    hot_table_out: Tensor | None = None,
    promo_logical_out: Tensor | None = None,
    promo_slots_out: Tensor | None = None,
    promo_counts_out: Tensor | None = None,
    d_survived_out: Tensor | None = None,
    q_rope_norm: Tensor | None = None,
    q_nope_norm: Tensor | None = None,
) -> None:
    """In-cache reselection at Layer L with exact q_L_rot and alpha=0.0 (zero extra SSD reads)."""
    lib = _require_lib()
    batch = int(q_rot.shape[0])
    idx_heads = int(q_rot.shape[1])
    head_dim = int(q_rot.shape[2])
    max_cands = int(cand_logical.shape[1])
    pool_blocks = int(index_centroids_q4.shape[0])
    hot_width = int(hot_table_out.shape[1]) if hot_table_out is not None else 0
    max_cold = int(cold_slots_out.shape[1])
    q_rn_ptr = (
        ctypes.c_void_p(q_rope_norm.data_ptr()) if q_rope_norm is not None else ctypes.c_void_p(0)
    )
    q_nn_ptr = (
        ctypes.c_void_p(q_nope_norm.data_ptr()) if q_nope_norm is not None else ctypes.c_void_p(0)
    )
    rc = int(
        lib.ayaka_sphere_reselect_in_cache(
            ctypes.c_void_p(q_rot.data_ptr()),
            q_rn_ptr,
            q_nn_ptr,
            ctypes.c_void_p(index_centroids_q4.data_ptr()),
            ctypes.c_void_p(index_meta_fp16.data_ptr()),
            ctypes.c_void_p(cand_logical.data_ptr()),
            ctypes.c_void_p(cand_index_ids.data_ptr()),
            ctypes.c_void_p(cand_phys_or_slot.data_ptr()),
            ctypes.c_void_p(cand_is_uva.data_ptr()),
            ctypes.c_void_p(cand_counts.data_ptr()),
            ctypes.c_void_p(hot_table_out.data_ptr())
            if hot_table_out is not None
            else ctypes.c_void_p(0),
            ctypes.c_void_p(cold_slots_out.data_ptr()),
            ctypes.c_void_p(cold_offsets_out.data_ptr()),
            ctypes.c_void_p(promo_logical_out.data_ptr())
            if promo_logical_out is not None
            else ctypes.c_void_p(0),
            ctypes.c_void_p(promo_slots_out.data_ptr())
            if promo_slots_out is not None
            else ctypes.c_void_p(0),
            ctypes.c_void_p(promo_counts_out.data_ptr())
            if promo_counts_out is not None
            else ctypes.c_void_p(0),
            ctypes.c_void_p(d_survived_out.data_ptr())
            if d_survived_out is not None
            else ctypes.c_void_p(0),
            batch,
            max_cands,
            pool_blocks,
            idx_heads,
            head_dim,
            int(rope_dim),
            int(top_k),
            hot_width,
            max_cold,
            _dtype_code(q_rot),
            float(beta),
            ctypes.c_void_p(_current_stream_ptr(q_rot)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sphere_reselect_in_cache failed with status {rc}")


def sealkv_unseal_blocks(
    sealed_cache: Tensor,
    signs: Tensor,
    src_block_ids: Tensor,
    dst_block_ids: Tensor,
    raw_cache: Tensor,
    *,
    layout: KVLayoutKind,
    bits: int,
) -> None:
    """Fused SealKV VRAM block unsealing (Lloyd-Max unpack + BMS add + inverse RHT)."""
    lib = _require_lib()
    num_unseal = int(src_block_ids.numel())
    if num_unseal == 0:
        return
    num_kv_heads = int(raw_cache.shape[2] if layout is KVLayoutKind.NHD else raw_cache.shape[1])
    head_dim = int(raw_cache.shape[3])
    layout_code = _LAYOUT_NHD if layout is KVLayoutKind.NHD else _LAYOUT_HND
    rc = int(
        lib.ayaka_sealkv_unseal_blocks(
            ctypes.c_void_p(sealed_cache.data_ptr()),
            ctypes.c_void_p(signs.data_ptr()),
            ctypes.c_void_p(src_block_ids.data_ptr()),
            ctypes.c_void_p(dst_block_ids.data_ptr()),
            ctypes.c_void_p(raw_cache.data_ptr()),
            num_unseal,
            num_kv_heads,
            head_dim,
            layout_code,
            _dtype_code(raw_cache),
            int(bits),
            ctypes.c_void_p(_current_stream_ptr(raw_cache)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sealkv_unseal_blocks failed with status {rc}")


def sealkv_rdma_pack_blocks(
    sealed_cache: Tensor,
    block_ids: Tensor,
    rdma_slab: Tensor,
    *,
    block_stride_bytes: int,
    aligned_stride_bytes: int,
) -> None:
    """Zero-CPU GPU gather from paged sealed VRAM blocks into a contiguous aligned RDMA slab."""
    lib = _require_lib()
    num_blocks = int(block_ids.numel())
    if num_blocks == 0:
        return
    rc = int(
        lib.ayaka_sealkv_rdma_pack_blocks(
            ctypes.c_void_p(sealed_cache.data_ptr()),
            ctypes.c_void_p(block_ids.data_ptr()),
            ctypes.c_void_p(rdma_slab.data_ptr()),
            num_blocks,
            int(block_stride_bytes),
            int(aligned_stride_bytes),
            ctypes.c_void_p(_current_stream_ptr(sealed_cache)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sealkv_rdma_pack_blocks failed with status {rc}")


def sealkv_rdma_unpack_blocks(
    rdma_slab: Tensor,
    block_ids: Tensor,
    sealed_cache: Tensor,
    *,
    block_stride_bytes: int,
    aligned_stride_bytes: int,
) -> None:
    """Zero-CPU GPU scatter from an aligned RDMA slab into paged sealed VRAM blocks."""
    lib = _require_lib()
    num_blocks = int(block_ids.numel())
    if num_blocks == 0:
        return
    rc = int(
        lib.ayaka_sealkv_rdma_unpack_blocks(
            ctypes.c_void_p(rdma_slab.data_ptr()),
            ctypes.c_void_p(block_ids.data_ptr()),
            ctypes.c_void_p(sealed_cache.data_ptr()),
            num_blocks,
            int(block_stride_bytes),
            int(aligned_stride_bytes),
            ctypes.c_void_p(_current_stream_ptr(sealed_cache)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sealkv_rdma_unpack_blocks failed with status {rc}")


def sealkv_paged_decode_splitkv(
    q: Tensor,
    raw_k: Tensor,
    raw_v: Tensor,
    sealed_k: Tensor,
    sealed_v: Tensor,
    signs: Tensor,
    block_table: Tensor,
    kv_lengths: Tensor,
    out: Tensor,
    *,
    raw_layout: KVLayoutKind,
    k_bits: int,
    v_bits: int,
    scale: float,
    window: int | None = None,
    sinks: Tensor | None = None,
    num_splits: int = 1,
    partial_o: Tensor | None = None,
    partial_m: Tensor | None = None,
    partial_l: Tensor | None = None,
    out_m: Tensor | None = None,
    out_l: Tensor | None = None,
    counters: Tensor | None = None,
) -> None:
    """Fused Split-KV FlashDecoding over mixed Raw (Sink/Window) + Sealed (BMS+RHT) VRAM blocks."""
    lib = _require_lib()
    batch, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_kv_heads = int(raw_k.shape[2] if raw_layout is KVLayoutKind.NHD else raw_k.shape[1])
    max_blocks = int(block_table.shape[1])
    layout_code = _LAYOUT_NHD if raw_layout is KVLayoutKind.NHD else _LAYOUT_HND
    stream = _current_stream_ptr(q)
    sinks_ptr = ctypes.c_void_p(sinks.data_ptr()) if sinks is not None else ctypes.c_void_p(0)
    po_ptr = ctypes.c_void_p(partial_o.data_ptr()) if partial_o is not None else ctypes.c_void_p(0)
    pm_ptr = ctypes.c_void_p(partial_m.data_ptr()) if partial_m is not None else ctypes.c_void_p(0)
    pl_ptr = ctypes.c_void_p(partial_l.data_ptr()) if partial_l is not None else ctypes.c_void_p(0)
    if (
        num_splits > 1
        and _SINGLE_LAUNCH_DECODE
        and hasattr(lib, "ayaka_sealkv_paged_decode_splitkv_ml_ex")
    ):
        om_ptr = ctypes.c_void_p(out_m.data_ptr()) if out_m is not None else ctypes.c_void_p(0)
        ol_ptr = ctypes.c_void_p(out_l.data_ptr()) if out_l is not None else ctypes.c_void_p(0)
        cnt = counters
        if cnt is None and batch > 0 and num_heads > 0:
            cnt = _decode_split_counters(q, stream, batch * num_heads)
        cnt_ptr = ctypes.c_void_p(cnt.data_ptr()) if cnt is not None else ctypes.c_void_p(0)
        rc = int(
            lib.ayaka_sealkv_paged_decode_splitkv_ml_ex(
                ctypes.c_void_p(q.data_ptr()),
                ctypes.c_void_p(raw_k.data_ptr()),
                ctypes.c_void_p(raw_v.data_ptr()),
                ctypes.c_void_p(sealed_k.data_ptr()),
                ctypes.c_void_p(sealed_v.data_ptr()),
                ctypes.c_void_p(signs.data_ptr()),
                ctypes.c_void_p(block_table.data_ptr()),
                ctypes.c_void_p(kv_lengths.data_ptr()),
                sinks_ptr,
                po_ptr,
                pm_ptr,
                pl_ptr,
                cnt_ptr,
                ctypes.c_void_p(out.data_ptr()),
                om_ptr,
                ol_ptr,
                batch,
                num_heads,
                num_kv_heads,
                head_dim,
                max_blocks,
                int(num_splits),
                layout_code,
                _dtype_code(q),
                int(k_bits),
                int(v_bits),
                float(scale),
                int(window) if window is not None else 0,
                ctypes.c_void_p(stream),
            )
        )
        if rc != 0:
            raise BackendError(f"ayaka_sealkv_paged_decode_splitkv_ml_ex failed with status {rc}")
        return
    if (out_m is not None or out_l is not None) and hasattr(
        lib, "ayaka_sealkv_paged_decode_splitkv_ml"
    ):
        om_ptr = ctypes.c_void_p(out_m.data_ptr()) if out_m is not None else ctypes.c_void_p(0)
        ol_ptr = ctypes.c_void_p(out_l.data_ptr()) if out_l is not None else ctypes.c_void_p(0)
        rc = int(
            lib.ayaka_sealkv_paged_decode_splitkv_ml(
                ctypes.c_void_p(q.data_ptr()),
                ctypes.c_void_p(raw_k.data_ptr()),
                ctypes.c_void_p(raw_v.data_ptr()),
                ctypes.c_void_p(sealed_k.data_ptr()),
                ctypes.c_void_p(sealed_v.data_ptr()),
                ctypes.c_void_p(signs.data_ptr()),
                ctypes.c_void_p(block_table.data_ptr()),
                ctypes.c_void_p(kv_lengths.data_ptr()),
                sinks_ptr,
                po_ptr,
                pm_ptr,
                pl_ptr,
                ctypes.c_void_p(out.data_ptr()),
                om_ptr,
                ol_ptr,
                batch,
                num_heads,
                num_kv_heads,
                head_dim,
                max_blocks,
                int(num_splits),
                layout_code,
                _dtype_code(q),
                int(k_bits),
                int(v_bits),
                float(scale),
                int(window) if window is not None else 0,
                ctypes.c_void_p(stream),
            )
        )
        if rc != 0:
            raise BackendError(f"ayaka_sealkv_paged_decode_splitkv_ml failed with status {rc}")
        return
    rc = int(
        lib.ayaka_sealkv_paged_decode_splitkv(
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_void_p(raw_k.data_ptr()),
            ctypes.c_void_p(raw_v.data_ptr()),
            ctypes.c_void_p(sealed_k.data_ptr()),
            ctypes.c_void_p(sealed_v.data_ptr()),
            ctypes.c_void_p(signs.data_ptr()),
            ctypes.c_void_p(block_table.data_ptr()),
            ctypes.c_void_p(kv_lengths.data_ptr()),
            sinks_ptr,
            po_ptr,
            pm_ptr,
            pl_ptr,
            ctypes.c_void_p(out.data_ptr()),
            batch,
            num_heads,
            num_kv_heads,
            head_dim,
            max_blocks,
            int(num_splits),
            layout_code,
            _dtype_code(q),
            int(k_bits),
            int(v_bits),
            float(scale),
            int(window) if window is not None else 0,
            ctypes.c_void_p(stream),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sealkv_paged_decode_splitkv failed with status {rc}")


def sealkv_cold_smem_attention_v2(
    q: Tensor,
    cold_superpage_slab: Tensor,
    cold_slot_ids: Tensor,
    cold_counts: Tensor,
    signs: Tensor,
    out: Tensor,
    *,
    num_kv_heads: int,
    superpage_bytes: int,
    k_format: int,
    v_format: int,
    scale: float,
    hot_o: Tensor | None = None,
    hot_m: Tensor | None = None,
    hot_l: Tensor | None = None,
    out_m: Tensor | None = None,
    out_l: Tensor | None = None,
    slab_dev_ptr: int | None = None,
) -> None:
    """FlashCore v2 GQA-tiled, register-prefetched Cold UVA SuperPageV2 attention + merge."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_sealkv_cold_smem_attention_v2"):
        raise BackendError(
            "ayaka_cuda_kernels was built without ayaka_sealkv_cold_smem_attention_v2"
        )
    batch, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    max_cold = (
        int(cold_slot_ids.shape[1]) if cold_slot_ids.ndim >= 2 else int(cold_slot_ids.numel())
    )
    slab_ptr = (
        slab_dev_ptr
        if (slab_dev_ptr is not None and slab_dev_ptr != 0)
        else cold_superpage_slab.data_ptr()
    )
    rc = int(
        lib.ayaka_sealkv_cold_smem_attention_v2(
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_void_p(slab_ptr),
            ctypes.c_void_p(cold_slot_ids.data_ptr()),
            ctypes.c_void_p(cold_counts.data_ptr()),
            ctypes.c_void_p(signs.data_ptr()),
            ctypes.c_void_p(hot_o.data_ptr()) if hot_o is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(hot_m.data_ptr()) if hot_m is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(hot_l.data_ptr()) if hot_l is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_void_p(out_m.data_ptr()) if out_m is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(out_l.data_ptr()) if out_l is not None else ctypes.c_void_p(0),
            batch,
            num_heads,
            int(num_kv_heads),
            head_dim,
            max_cold,
            int(superpage_bytes),
            int(k_format),
            int(v_format),
            _dtype_code(q),
            float(scale),
            ctypes.c_void_p(_current_stream_ptr(q)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sealkv_cold_smem_attention_v2 failed with status {rc}")


def flashcore_query_blend_rht(
    q_est_pre: Tensor,
    q_prev_pre: Tensor | None,
    d_gamma: Tensor | None,
    signs: Tensor,
    q_rot_out: Tensor,
    *,
    cos_sin_cache: Tensor | None = None,
    positions: Tensor | None = None,
    req_slots: Tensor | None = None,
    q_rope_norm_out: Tensor | None = None,
    q_nope_norm_out: Tensor | None = None,
    rotary_dim: int = 0,
) -> None:
    """Zero-sync on-GPU Pre-RoPE temporal query blend + RoPE + pre-RHT norms + RHT."""
    lib = _require_lib()
    batch, idx_heads, head_dim = (
        int(q_est_pre.shape[0]),
        int(q_est_pre.shape[1]),
        int(q_est_pre.shape[2]),
    )
    max_prev_slots = int(q_prev_pre.shape[0]) if q_prev_pre is not None else batch
    rc = int(
        lib.ayaka_flashcore_query_blend_rht(
            ctypes.c_void_p(q_est_pre.data_ptr()),
            ctypes.c_void_p(q_prev_pre.data_ptr())
            if q_prev_pre is not None
            else ctypes.c_void_p(0),
            ctypes.c_void_p(d_gamma.data_ptr()) if d_gamma is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(signs.data_ptr()),
            ctypes.c_void_p(cos_sin_cache.data_ptr())
            if cos_sin_cache is not None
            else ctypes.c_void_p(0),
            ctypes.c_void_p(positions.data_ptr()) if positions is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(req_slots.data_ptr()) if req_slots is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(q_rot_out.data_ptr()),
            ctypes.c_void_p(q_rope_norm_out.data_ptr())
            if q_rope_norm_out is not None
            else ctypes.c_void_p(0),
            ctypes.c_void_p(q_nope_norm_out.data_ptr())
            if q_nope_norm_out is not None
            else ctypes.c_void_p(0),
            batch,
            idx_heads,
            head_dim,
            int(rotary_dim),
            max_prev_slots,
            _dtype_code(q_est_pre),
            ctypes.c_void_p(_current_stream_ptr(q_est_pre)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_flashcore_query_blend_rht failed with status {rc}")


def flashcore_emit_read_cmd(
    selected_logical: Tensor,
    selected_counts: Tensor,
    index_block_table: Tensor,
    hbm_block_table: Tensor,
    d_index_to_arena_off: Tensor,
    cmd_dev_addr: int,
    cand_logical_out: Tensor,
    cand_index_ids_out: Tensor,
    cand_phys_or_slot_out: Tensor,
    cand_is_uva_out: Tensor,
    cand_counts_out: Tensor,
    *,
    is_resident: Tensor | None = None,
    d_issued_misses_out: Tensor | None = None,
    bank_slot_base: int,
    bank_slot_cap: int,
    superpage_bytes: int,
) -> None:
    """Write miss LBA offsets + ring slots directly into mapped UVA AyakaLayerReadCmd[L]."""
    lib = _require_lib()
    batch = int(selected_logical.shape[0])
    capacity = int(selected_logical.shape[1])
    width = int(index_block_table.shape[1])
    pool_blocks = int(d_index_to_arena_off.shape[0])
    max_cands = int(cand_logical_out.shape[1])
    rc = int(
        lib.ayaka_flashcore_emit_read_cmd(
            ctypes.c_void_p(selected_logical.data_ptr()),
            ctypes.c_void_p(selected_counts.data_ptr()),
            ctypes.c_void_p(index_block_table.data_ptr()),
            ctypes.c_void_p(hbm_block_table.data_ptr()),
            ctypes.c_void_p(is_resident.data_ptr())
            if is_resident is not None
            else ctypes.c_void_p(0),
            ctypes.c_void_p(d_index_to_arena_off.data_ptr()),
            ctypes.c_uint64(cmd_dev_addr),
            ctypes.c_void_p(cand_logical_out.data_ptr()),
            ctypes.c_void_p(cand_index_ids_out.data_ptr()),
            ctypes.c_void_p(cand_phys_or_slot_out.data_ptr()),
            ctypes.c_void_p(cand_is_uva_out.data_ptr()),
            ctypes.c_void_p(cand_counts_out.data_ptr()),
            ctypes.c_void_p(d_issued_misses_out.data_ptr())
            if d_issued_misses_out is not None
            else ctypes.c_void_p(0),
            batch,
            capacity,
            width,
            pool_blocks,
            max_cands,
            int(bank_slot_base),
            int(bank_slot_cap),
            ctypes.c_uint32(superpage_bytes),
            ctypes.c_void_p(_current_stream_ptr(selected_logical)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_flashcore_emit_read_cmd failed with status {rc}")


def flashcore_update_controllers(
    q_real_pre: Tensor | None,
    q_est_pre: Tensor | None,
    q_prev_pre: Tensor | None,
    d_gamma: Tensor | None,
    d_alpha: Tensor | None,
    d_integral: Tensor | None,
    d_issued_misses: Tensor | None,
    d_survived: Tensor | None,
    *,
    req_slots: Tensor | None = None,
    d_reselect_swaps_total: Tensor | None = None,
    target_misses: float,
    tau_max: float = 1.25,
) -> None:
    """On-GPU EMA gamma_L + Scale-Normalized PI alpha_L update (0 host sync, CUDA-Graph-safe)."""
    lib = _require_lib()
    ref_t = q_real_pre if q_real_pre is not None else d_alpha
    if ref_t is None:
        return
    batch = int(q_real_pre.shape[0]) if q_real_pre is not None else 0
    row_elems = int(q_real_pre.numel() // max(1, batch)) if q_real_pre is not None else 0
    max_prev_slots = int(q_prev_pre.shape[0]) if q_prev_pre is not None else batch
    dt_real = _dtype_code(q_real_pre) if q_real_pre is not None else 2
    dt_est = _dtype_code(q_est_pre) if q_est_pre is not None else dt_real
    rc = int(
        lib.ayaka_flashcore_update_controllers(
            ctypes.c_void_p(q_real_pre.data_ptr())
            if q_real_pre is not None
            else ctypes.c_void_p(0),
            ctypes.c_void_p(q_est_pre.data_ptr()) if q_est_pre is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(q_prev_pre.data_ptr())
            if q_prev_pre is not None
            else ctypes.c_void_p(0),
            ctypes.c_void_p(req_slots.data_ptr()) if req_slots is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(d_gamma.data_ptr()) if d_gamma is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(d_alpha.data_ptr()) if d_alpha is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(d_integral.data_ptr())
            if d_integral is not None
            else ctypes.c_void_p(0),
            ctypes.c_void_p(d_issued_misses.data_ptr())
            if d_issued_misses is not None
            else ctypes.c_void_p(0),
            ctypes.c_void_p(d_survived.data_ptr())
            if d_survived is not None
            else ctypes.c_void_p(0),
            ctypes.c_void_p(d_reselect_swaps_total.data_ptr())
            if d_reselect_swaps_total is not None
            else ctypes.c_void_p(0),
            batch,
            row_elems,
            max_prev_slots,
            dt_real,
            dt_est,
            float(target_misses),
            float(tau_max),
            ctypes.c_void_p(_current_stream_ptr(ref_t)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_flashcore_update_controllers failed with status {rc}")


def flashcore_promote_uva_slots(
    uva_superpage_slab: Tensor,
    promo_uva_slots: Tensor,
    admit_hbm_slots: Tensor,
    promo_counts: Tensor,
    sealed_k_layer: Tensor,
    sealed_v_layer: Tensor,
    *,
    superpage_bytes: int,
    total_ring_slots: int,
    slab_dev_ptr: int | None = None,
) -> None:
    """Zero-sync conditional UVA->HBM unpack of CMS ghost hits on ``_promote_stream``."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_flashcore_promote_uva_slots"):
        raise BackendError("ayaka_cuda_kernels was built without ayaka_flashcore_promote_uva_slots")
    batch, max_promos = int(promo_uva_slots.shape[0]), int(promo_uva_slots.shape[1])
    num_sealed_blocks = int(sealed_k_layer.shape[0])
    num_kv_heads = int(sealed_k_layer.shape[1])
    k_rec = int(sealed_k_layer.shape[2])
    v_rec = int(sealed_v_layer.shape[2])
    slab_ptr = (
        slab_dev_ptr
        if (slab_dev_ptr is not None and slab_dev_ptr != 0)
        else uva_superpage_slab.data_ptr()
    )
    rc = int(
        lib.ayaka_flashcore_promote_uva_slots(
            ctypes.c_void_p(slab_ptr),
            ctypes.c_void_p(promo_uva_slots.data_ptr()),
            ctypes.c_void_p(admit_hbm_slots.data_ptr()),
            ctypes.c_void_p(promo_counts.data_ptr()),
            ctypes.c_void_p(sealed_k_layer.data_ptr()),
            ctypes.c_void_p(sealed_v_layer.data_ptr()),
            batch,
            max_promos,
            num_sealed_blocks,
            num_kv_heads,
            k_rec,
            v_rec,
            int(superpage_bytes),
            int(total_ring_slots),
            ctypes.c_void_p(_current_stream_ptr(sealed_k_layer)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_flashcore_promote_uva_slots failed with status {rc}")


def flashcore_guard_io_error(
    doorbell_error_dev_ptr: int,
    cold_counts: Tensor,
    promo_counts: Tensor | None,
) -> None:
    """Zero ``cold_counts`` and ``promo_counts`` on GPU when the layer doorbell reports an error."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_flashcore_guard_io_error"):
        raise BackendError("ayaka_cuda_kernels was built without ayaka_flashcore_guard_io_error")
    batch = int(cold_counts.shape[0])
    rc = int(
        lib.ayaka_flashcore_guard_io_error(
            ctypes.c_uint64(doorbell_error_dev_ptr),
            ctypes.c_void_p(cold_counts.data_ptr()),
            ctypes.c_void_p(promo_counts.data_ptr()) if promo_counts is not None else None,
            batch,
            ctypes.c_void_p(_current_stream_ptr(cold_counts)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_flashcore_guard_io_error failed with status {rc}")


def has_ragged_tiles(block_size: int = 16) -> bool:
    """Whether BF16 and FP16 steps with several rows run on Tensor Cores, raw blocks and sealed."""
    lib = _load_library()
    return (
        lib is not None
        and block_size % 16 == 0
        and hasattr(lib, "ayaka_sealkv_paged_ragged_attention_ex")
    )


def sealkv_paged_ragged_attention(
    q: Tensor,
    raw_k: Tensor,
    raw_v: Tensor,
    sealed_k: Tensor,
    sealed_v: Tensor,
    signs: Tensor,
    block_table: Tensor,
    kv_lengths: Tensor,
    request_of_row: Tensor,
    row_positions: Tensor,
    out: Tensor,
    *,
    raw_layout: KVLayoutKind,
    k_bits: int,
    v_bits: int,
    scale: float,
    window: int | None = None,
    sinks: Tensor | None = None,
    shared_blocks: bool = True,
) -> None:
    """Fused ragged attention (PREFILL/VERIFY/MIXED) over mixed Raw + Sealed VRAM blocks.

    Rows of one request decode a sealed block once together. ``shared_blocks=False`` says that
    every row has a block table of its own, so that there is nothing to share.
    """
    lib = _require_lib()
    total_rows, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_kv_heads = int(raw_k.shape[2] if raw_layout is KVLayoutKind.NHD else raw_k.shape[1])
    max_blocks = int(block_table.shape[1])
    layout_code = _LAYOUT_NHD if raw_layout is KVLayoutKind.NHD else _LAYOUT_HND
    sinks_ptr = ctypes.c_void_p(sinks.data_ptr()) if sinks is not None else ctypes.c_void_p(0)
    stream = _current_stream_ptr(q)
    name = "ayaka_sealkv_paged_ragged_attention"
    requests: tuple[int, ...] = ()
    scratch: tuple[object, ...] = ()
    if shared_blocks and hasattr(lib, f"{name}_ex"):
        name = f"{name}_ex"
        requests = (int(kv_lengths.shape[0]),)
        shape = (*requests, num_heads, num_kv_heads, head_dim)
        scratch = _ragged_scratch(lib.ayaka_sealkv_paged_ragged_workspace_bytes, stream, q, *shape)
    rc = int(
        getattr(lib, name)(
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_void_p(raw_k.data_ptr()),
            ctypes.c_void_p(raw_v.data_ptr()),
            ctypes.c_void_p(sealed_k.data_ptr()),
            ctypes.c_void_p(sealed_v.data_ptr()),
            ctypes.c_void_p(signs.data_ptr()),
            ctypes.c_void_p(block_table.data_ptr()),
            ctypes.c_void_p(kv_lengths.data_ptr()),
            ctypes.c_void_p(request_of_row.data_ptr()),
            ctypes.c_void_p(row_positions.data_ptr()),
            sinks_ptr,
            ctypes.c_void_p(out.data_ptr()),
            total_rows,
            *requests,
            num_heads,
            num_kv_heads,
            head_dim,
            max_blocks,
            layout_code,
            _dtype_code(q),
            int(k_bits),
            int(v_bits),
            float(scale),
            int(window) if window is not None else 0,
            *scratch,
            ctypes.c_void_p(stream),
        )
    )
    if rc != 0:
        raise BackendError(f"{name} failed with status {rc}")


def mxfp4_gemm(x: Tensor, blocks: Tensor, scales: Tensor, out: Tensor) -> bool:
    """Fused E2M1 plus UE8M0 load. Return False when fallback is needed."""
    lib = _load_library()
    torch = require_torch(capability="ops.cuda")
    if (
        lib is None
        or not hasattr(lib, "ayaka_mxfp4_gemm")
        or not x.is_cuda
        or torch.cuda.get_device_capability(x.device)[0] < 8
        or x.data_ptr() % 16
    ):
        return False
    if x.ndim != 2 or blocks.ndim != 3 or x.size(1) % 32:
        raise ValueError("invalid MXFP4 matrices")
    m, k = x.shape
    n = blocks.size(0)
    args = (x, blocks, scales, out)
    if (
        blocks.shape != (n, k // 32, 16)
        or blocks.dtype != torch.uint8
        or scales.shape != (n, k // 32)
        or scales.dtype != torch.uint8
        or out.shape != (m, n)
        or x.dtype not in (torch.bfloat16, torch.float16)
        or out.dtype != x.dtype
        or any(a.device != x.device or not a.is_contiguous() for a in args)
    ):
        raise ValueError("invalid MXFP4 tensors")
    with torch.cuda.device(x.device):
        rc = _launch_product(
            lib, "ayaka_mxfp4_gemm", x, n, *(a.data_ptr() for a in args), m, n, k, _dtype_code(x)
        )
    if rc:
        raise BackendError(f"MXFP4 GEMM failed with status {rc}")
    return True


def lut2_gemm(
    x: Tensor, codes: Tensor, scales: Tensor, book: Tensor, out: Tensor, group: int
) -> bool:
    """Launch optional SM80 LUT2-4D, returning False for unsupported systems."""
    lib = _load_library()
    torch = require_torch(capability="ops.cuda")
    if (
        lib is None
        or not hasattr(lib, "ayaka_lut2_4d_gemm")
        or not x.is_cuda
        or torch.cuda.get_device_capability(x.device)[0] < 8
        or x.data_ptr() % 16
    ):
        return False
    if x.ndim != 2 or codes.ndim != 2 or group <= 0 or group % 32 or x.size(1) % group:
        raise ValueError("invalid LUT2 group or matrix")
    m, k = x.shape
    n = codes.size(0)
    args = (x, codes, scales, book, out)
    if (
        codes.shape != (n, k // 4)
        or codes.dtype != torch.uint8
        or scales.shape != (n, k // group)
        or out.shape != (m, n)
        or book.shape != (256, 4)
        or book.dtype != torch.bfloat16
        or x.dtype not in (torch.bfloat16, torch.float16)
        or scales.dtype != x.dtype
        or out.dtype != x.dtype
        or any(a.device != x.device or not a.is_contiguous() for a in args)
    ):
        raise ValueError("invalid LUT2 tensors")
    with torch.cuda.device(x.device):
        pointers = (a.data_ptr() for a in args)
        rc = _launch_product(
            lib, "ayaka_lut2_4d_gemm", x, n, *pointers, m, n, k, group, _dtype_code(x)
        )
    if rc:
        raise BackendError(f"LUT2-4D GEMM failed with status {rc}")
    return True


def lut3_linear(
    x: Tensor,
    qweight: Tensor,
    scales: Tensor,
    lut: Tensor,
    bias: Tensor | None,
    out: Tensor,
    *,
    group_size: int = 128,
) -> None:
    """Universal-SM 3-bit LUT-3 (W3A16) fused linear projection on CUDA."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_lut3_linear"):
        raise BackendError("ayaka_cuda_kernels was built without ayaka_lut3_linear")
    flat_x = x.reshape(-1, x.shape[-1]).contiguous()
    if flat_x.data_ptr() % 16:  # the kernels read 16 bytes at a time
        flat_x = flat_x.clone()
    flat_out = out.view(-1, out.shape[-1])
    m_dim, k_dim = int(flat_x.shape[0]), int(flat_x.shape[1])
    n_dim = int(qweight.shape[0])
    qw_c = qweight.contiguous()
    sc_c = scales.contiguous()
    lut_c = lut.float().contiguous()
    bias_c = bias.contiguous() if bias is not None else None
    bias_ptr = ctypes.c_void_p(bias_c.data_ptr()) if bias_c is not None else ctypes.c_void_p(0)
    rc = _launch_product(
        lib,
        "ayaka_lut3_linear",
        flat_x,
        n_dim,
        ctypes.c_void_p(flat_x.data_ptr()),
        ctypes.c_void_p(qw_c.data_ptr()),
        ctypes.c_void_p(sc_c.data_ptr()),
        ctypes.c_void_p(lut_c.data_ptr()),
        bias_ptr,
        ctypes.c_void_p(flat_out.data_ptr()),
        m_dim,
        n_dim,
        k_dim,
        int(group_size),
        _dtype_code(flat_x),
    )
    if rc != 0:
        raise BackendError(f"ayaka_lut3_linear failed with status {rc}")


def gdn_verify_factor(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    ssm_state: Tensor,
    state_slots: Tensor,
    cu_seqlens: Tensor,
    parent_idx: Tensor | None,
    stash_u: Tensor,
    stash_k: Tensor,
    stash_g_cum: Tensor,
    stash_g: Tensor,
    out: Tensor,
    *,
    scale: float,
    use_qk_l2norm: bool = True,
) -> None:
    """Varlen GDN speculative verify using fp32 factor buffer (u, k, G, g) without mutating S0."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_gdn_verify_factor"):
        raise BackendError("ayaka_cuda_kernels was built without ayaka_gdn_verify_factor")
    batch = int(state_slots.shape[0])
    num_k_heads, k_dim = int(q.shape[1]), int(q.shape[2])
    num_v_heads, v_dim = int(v.shape[1]), int(v.shape[2])
    p_ptr = (
        ctypes.c_void_p(parent_idx.contiguous().data_ptr())
        if parent_idx is not None
        else ctypes.c_void_p(0)
    )
    rc = int(
        lib.ayaka_gdn_verify_factor(
            ctypes.c_void_p(q.contiguous().data_ptr()),
            ctypes.c_void_p(k.contiguous().data_ptr()),
            ctypes.c_void_p(v.contiguous().data_ptr()),
            ctypes.c_void_p(g.float().contiguous().data_ptr()),
            ctypes.c_void_p(beta.float().contiguous().data_ptr()),
            ctypes.c_void_p(ssm_state.data_ptr()),
            ctypes.c_void_p(state_slots.contiguous().data_ptr()),
            ctypes.c_void_p(cu_seqlens.contiguous().data_ptr()),
            p_ptr,
            ctypes.c_void_p(stash_u.data_ptr()),
            ctypes.c_void_p(stash_k.data_ptr()),
            ctypes.c_void_p(stash_g_cum.data_ptr()),
            ctypes.c_void_p(stash_g.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            batch,
            num_k_heads,
            num_v_heads,
            k_dim,
            v_dim,
            float(scale),
            1 if use_qk_l2norm else 0,
            _dtype_code(q),
            ctypes.c_void_p(_current_stream_ptr(q)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_gdn_verify_factor failed with status {rc}")


def gdn_commit_factors(
    ssm_state: Tensor,
    state_slots: Tensor,
    accepted_counts: Tensor,
    accepted_rows: Tensor,
    stash_u: Tensor,
    stash_k: Tensor,
    stash_g_cum: Tensor,
    stash_g: Tensor,
    *,
    mode: int = 0,
) -> None:
    """Commit accepted path from factor buffer into ssm_state (mode 0=replay, 1=closed_form)."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_gdn_commit_factors"):
        raise BackendError("ayaka_cuda_kernels was built without ayaka_gdn_commit_factors")
    batch = int(state_slots.shape[0])
    num_v_heads = int(ssm_state.shape[1])
    k_dim = int(ssm_state.shape[2])
    v_dim = int(ssm_state.shape[3])
    max_draft = int(accepted_rows.shape[1])
    rc = int(
        lib.ayaka_gdn_commit_factors(
            ctypes.c_void_p(ssm_state.data_ptr()),
            ctypes.c_void_p(state_slots.contiguous().data_ptr()),
            ctypes.c_void_p(accepted_counts.contiguous().data_ptr()),
            ctypes.c_void_p(accepted_rows.contiguous().data_ptr()),
            ctypes.c_void_p(stash_u.data_ptr()),
            ctypes.c_void_p(stash_k.data_ptr()),
            ctypes.c_void_p(stash_g_cum.data_ptr()),
            ctypes.c_void_p(stash_g.data_ptr()),
            batch,
            num_v_heads,
            k_dim,
            v_dim,
            max_draft,
            int(mode),
            ctypes.c_void_p(_current_stream_ptr(ssm_state)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_gdn_commit_factors failed with status {rc}")


def gather_host_rows(table: Tensor, ids: Tensor, out: Tensor) -> bool:
    """Copy the rows ``ids`` of a table in page-locked host memory to ``out`` on the device.

    The kernel reads the ids on the device, so a CUDA graph can replay it. It does not check them.
    Returns ``False`` if the library predates the kernel or a row is not a multiple of 8 bytes.
    """
    lib = _require_lib()
    row_bytes = int(table.shape[1]) * table.element_size()
    if not hasattr(lib, "ayaka_gather_host_rows") or row_bytes % 8:
        return False
    rc = int(
        lib.ayaka_gather_host_rows(
            table.data_ptr(),
            ids.data_ptr(),
            out.data_ptr(),
            int(ids.shape[0]),
            row_bytes,
            ids.element_size(),
            _current_stream_ptr(out),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_gather_host_rows failed with status {rc}")
    return True


def has_gdn_verify() -> bool:
    """Whether the library has every kernel of a GDN verify window and of its delayed commit."""
    lib = _require_lib()
    return all(
        hasattr(lib, name)
        for name in (
            "ayaka_gdn_verify_factor",
            "ayaka_gdn_commit_factors",
            "ayaka_gdn_conv_verify",
            "ayaka_gdn_conv_commit",
        )
    )


def mla_store(
    ckv: Tensor,
    kpe: Tensor,
    ckv_cache: Tensor,
    kpe_cache: Tensor,
    slot_mapping: Tensor,
    *,
    is_fp8: bool,
    ckv_scale: float,
    kpe_scale: float,
) -> bool:
    """Write latent rows of 512 channels and their rotated keys of 64 to the slots of a step.

    Returns:
        ``False``, with nothing done, if the library or the kernel does not cover these inputs.
    """
    torch = require_torch(capability="ops.cuda")
    lib = _require_lib()
    tensors = (ckv, kpe, ckv_cache, kpe_cache, slot_mapping)
    if (
        not hasattr(lib, "ayaka_mla_store")
        or (ckv.shape[1], kpe.shape[1]) != _MLA_CHANNELS
        or slot_mapping.dtype != torch.int64
        or any(not t.is_contiguous() for t in tensors)
    ):
        return False
    rc = int(
        lib.ayaka_mla_store(
            ckv.data_ptr(),
            kpe.data_ptr(),
            ckv_cache.data_ptr(),
            kpe_cache.data_ptr(),
            slot_mapping.data_ptr(),
            int(ckv.shape[0]),
            _dtype_code(ckv),
            int(is_fp8),
            float(ckv_scale),
            float(kpe_scale),
            _current_stream_ptr(ckv),
        )
    )
    if rc == _UNSUPPORTED:
        return False
    if rc != 0:
        raise BackendError(f"ayaka_mla_store failed with status {rc}")
    return True


_sm_counts: dict[int, int] = {}


def _sm_count(device: int) -> int:
    """Streaming multiprocessors of a CUDA device."""
    count = _sm_counts.get(device)
    if count is None:
        torch = require_torch(capability="ops.cuda")
        properties: Any = torch.cuda.get_device_properties(device)
        count = _sm_counts[device] = int(properties.multi_processor_count)
    return count


def mla_splits(q_nope: Tensor) -> int:
    """How many blocks share the tokens of a few query heads in :func:`mla_attention`.

    The number decides how a result is rounded, and a CUDA graph may hold more rows than a step has.
    So it changes with the rows only between 8 and 9, and past ``_MLA_SPLIT_VECTORS`` query vectors.
    """
    rows, heads = int(q_nope.shape[0]), int(q_nope.shape[1])
    if rows * heads > _MLA_SPLIT_VECTORS:
        return 1  # tiles enough to keep every SM busy
    # Four tiles, as 128 heads make, then just fit: a few blocks more would run after all others.
    splits = min(max(_sm_count(int(q_nope.device.index or 0)) // 4, 4), _MLA_MAX_SPLITS)
    return splits if rows <= 8 else splits // 2


def mla_attention(
    q_nope: Tensor,
    q_pe: Tensor,
    ckv_cache: Tensor,
    kpe_cache: Tensor,
    block_table: Tensor,
    kv_lengths: Tensor,
    request_of_row: Tensor,
    row_positions: Tensor,
    out: Tensor,
    *,
    is_fp8: bool,
    scale: float,
    ckv_scale: float = 1.0,
    kpe_scale: float = 1.0,
    splits: int | None = None,
    tile_vectors: int | None = None,
) -> bool:
    """Attend absorbed queries over the paged latent cache, for steps of any kind.

    ``splits`` and ``tile_vectors`` share the work out differently; the defaults follow what was
    fastest on an L4.

    Returns:
        ``False``, with nothing done, if the library or the kernel does not cover these inputs.
    """
    lib = _require_lib()
    rows, heads = int(q_nope.shape[0]), int(q_nope.shape[1])
    tensors = (q_nope, q_pe, ckv_cache, kpe_cache, out)
    indices = (block_table, kv_lengths, request_of_row, row_positions)
    if (
        not hasattr(lib, "ayaka_mla_attention")
        or (q_nope.shape[2], q_pe.shape[2]) != _MLA_CHANNELS
        or any(not t.is_contiguous() for t in tensors)
        or not _int32_contiguous(*indices)
    ):
        return False
    vectors = rows * heads
    if splits is None:
        splits = mla_splits(q_nope)
    if tile_vectors is None:
        tile_vectors = 16 if heads <= 16 else 32
    sums = None
    if splits > 1:
        size = vectors * splits * (_MLA_CHANNELS[0] + 2)
        sums = q_nope.new_empty((size,), dtype=require_torch(capability="ops.cuda").float32)
    rc = int(
        lib.ayaka_mla_attention(
            *(t.data_ptr() for t in tensors[:4]),
            *(t.data_ptr() for t in indices),
            out.data_ptr(),
            None if sums is None else sums.data_ptr(),
            rows,
            heads,
            int(block_table.shape[1]),
            int(ckv_cache.shape[1]),
            splits,
            tile_vectors,
            _dtype_code(q_nope),
            int(is_fp8),
            float(scale),
            float(ckv_scale),
            float(kpe_scale),
            _current_stream_ptr(q_nope),
        )
    )
    if rc == _UNSUPPORTED:
        return False
    if rc != 0:
        raise BackendError(f"ayaka_mla_attention failed with status {rc}")
    return True


def gdn_conv_prefill(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    conv_state: Tensor,
    state_slots: Tensor,
    cu_seqlens: Tensor,
    out: Tensor,
) -> bool:
    """Convolve the rows of a prefill step and keep the last inputs of each request.

    Returns:
        ``False``, with nothing done, if the library or the kernel does not cover these inputs.
    """
    lib = _require_lib()
    tensors = (x, weight, conv_state, out) if bias is None else (x, weight, conv_state, out, bias)
    if (
        not hasattr(lib, "ayaka_gdn_conv_prefill")
        or any(t.dtype != x.dtype or not t.is_contiguous() for t in tensors)
        or not _int32_contiguous(state_slots, cu_seqlens)
    ):
        return False
    rc = int(
        lib.ayaka_gdn_conv_prefill(
            x.data_ptr(),
            weight.data_ptr(),
            None if bias is None else bias.data_ptr(),
            conv_state.data_ptr(),
            state_slots.data_ptr(),
            cu_seqlens.data_ptr(),
            out.data_ptr(),
            int(x.shape[0]),
            int(state_slots.shape[0]),
            int(x.shape[1]),
            int(weight.shape[1]),
            _dtype_code(x),
            _current_stream_ptr(x),
        )
    )
    if rc == _UNSUPPORTED:
        return False
    if rc != 0:
        raise BackendError(f"ayaka_gdn_conv_prefill failed with status {rc}")
    return True


def gdn_delta_prefill(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    ssm_state: Tensor,
    state_slots: Tensor,
    cu_seqlens: Tensor,
    out: Tensor,
    *,
    scale: float,
    use_qk_l2norm: bool,
) -> bool:
    """Run the delta rule over the rows of a prefill step and advance each request's state.

    Returns:
        ``False``, with nothing done, if the library or the kernel does not cover these inputs.
    """
    torch = require_torch(capability="ops.cuda")
    lib = _require_lib()
    if (
        not hasattr(lib, "ayaka_gdn_delta_prefill")
        or any(t.dtype != q.dtype or not t.is_contiguous() for t in (q, k, v, out))
        or ssm_state.dtype != torch.float32
        or not ssm_state.is_contiguous()
        or not _int32_contiguous(state_slots, cu_seqlens)
    ):
        return False
    decay, rate = g.float().contiguous(), beta.float().contiguous()
    rc = int(
        lib.ayaka_gdn_delta_prefill(
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            decay.data_ptr(),
            rate.data_ptr(),
            ssm_state.data_ptr(),
            state_slots.data_ptr(),
            cu_seqlens.data_ptr(),
            out.data_ptr(),
            int(state_slots.shape[0]),
            int(q.shape[1]),
            int(v.shape[1]),
            int(q.shape[2]),
            int(v.shape[2]),
            float(scale),
            int(use_qk_l2norm),
            _dtype_code(q),
            _current_stream_ptr(q),
        )
    )
    if rc == _UNSUPPORTED:
        return False
    if rc != 0:
        raise BackendError(f"ayaka_gdn_delta_prefill failed with status {rc}")
    return True


def gdn_conv_verify(
    x: Tensor,
    weight: Tensor,
    conv_state: Tensor,
    state_slots: Tensor,
    cu_seqlens: Tensor,
    stash_x: Tensor,
    out: Tensor,
) -> bool:
    """Causal convolution and SiLU of ragged verify windows; ``conv_state`` is only read.

    Returns ``False`` if the library predates the kernel or cannot take the given tensors.
    """
    lib = _require_lib()
    tensors = (x, weight, conv_state, stash_x, out)
    if (
        not hasattr(lib, "ayaka_gdn_conv_verify")
        or any(t.dtype != x.dtype or not t.is_contiguous() for t in tensors)
        or not _int32_contiguous(state_slots, cu_seqlens)
    ):
        return False
    rc = int(
        lib.ayaka_gdn_conv_verify(
            x.data_ptr(),
            weight.data_ptr(),
            conv_state.data_ptr(),
            state_slots.data_ptr(),
            cu_seqlens.data_ptr(),
            stash_x.data_ptr(),
            out.data_ptr(),
            int(x.shape[0]),
            int(state_slots.shape[0]),
            int(x.shape[1]),
            int(weight.shape[1]),
            _dtype_code(x),
            _current_stream_ptr(x),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_gdn_conv_verify failed with status {rc}")
    return True


def gdn_conv_commit(
    conv_state: Tensor,
    state_slots: Tensor,
    accepted_counts: Tensor,
    accepted_rows: Tensor,
    stash_x: Tensor,
) -> bool:
    """Shift the accepted rows of ``stash_x`` into ``conv_state``.

    Returns ``False`` if the library predates the kernel or cannot take the given tensors.
    """
    lib = _require_lib()
    if (
        not hasattr(lib, "ayaka_gdn_conv_commit")
        or conv_state.dtype != stash_x.dtype
        or not (conv_state.is_contiguous() and stash_x.is_contiguous())
        or not _int32_contiguous(state_slots, accepted_counts, accepted_rows)
    ):
        return False
    rc = int(
        lib.ayaka_gdn_conv_commit(
            conv_state.data_ptr(),
            state_slots.data_ptr(),
            accepted_counts.data_ptr(),
            accepted_rows.data_ptr(),
            stash_x.data_ptr(),
            int(state_slots.shape[0]),
            int(conv_state.shape[1]),
            int(conv_state.shape[2]),
            int(accepted_rows.shape[1]),
            _dtype_code(conv_state),
            _current_stream_ptr(conv_state),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_gdn_conv_commit failed with status {rc}")
    return True


def _int32_contiguous(*tensors: Tensor) -> bool:
    torch = require_torch(capability="ops.cuda")
    return all(t.dtype == torch.int32 and t.is_contiguous() for t in tensors)


def fused_qkv_qknorm_rope_store(
    qkv: Tensor,
    q_norm_weight: Tensor | None,
    k_norm_weight: Tensor | None,
    cos_sin_cache: Tensor | None,
    positions: Tensor | None,
    slot_mapping: Tensor,
    q_out: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    interleaved: bool,
    layout: KVLayoutKind,
    is_fp8: bool = False,
    eps: float = 1e-6,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> bool:
    """1-launch fused QKV split + head QK-RMSNorm + RoPE + KV cache store on CUDA.

    Returns ``False`` if the loaded native library predates this symbol.
    """
    lib = _require_lib()
    if not hasattr(lib, "ayaka_fused_qkv_qknorm_rope_store"):
        return False
    torch = require_torch(capability="ops.cuda")
    qkv_c = qkv if qkv.is_contiguous() else qkv.contiguous()
    num_rows = int(qkv_c.shape[0])
    if num_rows == 0:
        return True
    block_size = int(k_cache.shape[1] if layout is KVLayoutKind.NHD else k_cache.shape[2])
    layout_code = _LAYOUT_NHD if layout is KVLayoutKind.NHD else _LAYOUT_HND
    use_i32_pos = (
        positions is not None
        and positions.dtype == torch.int32
        and hasattr(lib, "ayaka_fused_qkv_qknorm_rope_store_i32pos")
    )
    if positions is None:
        pos_tensor: Tensor | None = None
    elif use_i32_pos:
        pos_tensor = positions if positions.is_contiguous() else positions.contiguous()
    else:
        pos_tensor = (
            positions
            if (positions.dtype == torch.int64 and positions.is_contiguous())
            else positions.to(dtype=torch.int64).contiguous()
        )
    qn_ptr = (
        (q_norm_weight if q_norm_weight.is_contiguous() else q_norm_weight.contiguous()).data_ptr()
        if q_norm_weight is not None
        else 0
    )
    kn_ptr = (
        (k_norm_weight if k_norm_weight.is_contiguous() else k_norm_weight.contiguous()).data_ptr()
        if k_norm_weight is not None
        else 0
    )
    cs_ptr = (
        (
            cos_sin_cache
            if (cos_sin_cache.dtype == torch.float32 and cos_sin_cache.is_contiguous())
            else cos_sin_cache.float().contiguous()
        ).data_ptr()
        if cos_sin_cache is not None
        else 0
    )
    pos_ptr = pos_tensor.data_ptr() if pos_tensor is not None else 0
    slots_c = (
        slot_mapping
        if (slot_mapping.dtype == torch.int64 and slot_mapping.is_contiguous())
        else slot_mapping.to(dtype=torch.int64).contiguous()
    )
    fn = (
        lib.ayaka_fused_qkv_qknorm_rope_store_i32pos
        if use_i32_pos
        else lib.ayaka_fused_qkv_qknorm_rope_store
    )
    rc = int(
        fn(
            ctypes.c_void_p(qkv_c.data_ptr()),
            ctypes.c_void_p(qn_ptr),
            ctypes.c_void_p(kn_ptr),
            ctypes.c_void_p(cs_ptr),
            ctypes.c_void_p(pos_ptr),
            ctypes.c_void_p(slots_c.data_ptr()),
            ctypes.c_void_p(q_out.data_ptr()),
            ctypes.c_void_p(k_cache.data_ptr()),
            ctypes.c_void_p(v_cache.data_ptr()),
            num_rows,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            1 if interleaved else 0,
            block_size,
            layout_code,
            _dtype_code(qkv_c),
            1 if is_fp8 else 0,
            float(eps),
            float(k_scale),
            float(v_scale),
            ctypes.c_void_p(_current_stream_ptr(qkv_c)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_fused_qkv_qknorm_rope_store failed with status {rc}")
    return True


def fused_add_rms_norm(
    x: Tensor,
    residual: Tensor | None,
    weight: Tensor,
    *,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> bool:
    """Universal SM 80+ 1-pass residual-add + RMSNorm in place on CUDA."""
    lib = _require_lib()
    if weight_offset != 0.0:
        if not hasattr(lib, "ayaka_fused_add_rms_norm_offset"):
            return False
    elif not hasattr(lib, "ayaka_fused_add_rms_norm"):
        return False
    if (
        not x.is_contiguous()
        or x.dtype != weight.dtype
        or (residual is not None and (not residual.is_contiguous() or residual.dtype != x.dtype))
    ):
        return False
    flat_x = x.view(-1, x.shape[-1])
    num_rows, hidden = int(flat_x.shape[0]), int(flat_x.shape[1])
    res_ptr = residual.view(-1, hidden).data_ptr() if residual is not None else 0
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    if weight_offset != 0.0:
        rc = int(
            lib.ayaka_fused_add_rms_norm_offset(
                ctypes.c_void_p(flat_x.data_ptr()),
                ctypes.c_void_p(res_ptr),
                ctypes.c_void_p(w_c.data_ptr()),
                num_rows,
                hidden,
                float(eps),
                float(weight_offset),
                _dtype_code(flat_x),
                ctypes.c_void_p(_current_stream_ptr(flat_x)),
            )
        )
    else:
        rc = int(
            lib.ayaka_fused_add_rms_norm(
                ctypes.c_void_p(flat_x.data_ptr()),
                ctypes.c_void_p(res_ptr),
                ctypes.c_void_p(w_c.data_ptr()),
                num_rows,
                hidden,
                float(eps),
                _dtype_code(flat_x),
                ctypes.c_void_p(_current_stream_ptr(flat_x)),
            )
        )
    if rc != 0:
        raise BackendError(f"ayaka_fused_add_rms_norm failed with status {rc}")
    return True


def fused_rms_norm(
    x: Tensor,
    weight: Tensor,
    out: Tensor,
    *,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> bool:
    """Universal SM 80+ vectorized 1-pass RMSNorm on CUDA."""
    lib = _require_lib()
    if weight_offset != 0.0:
        if not hasattr(lib, "ayaka_fused_rms_norm_offset"):
            return False
    elif not hasattr(lib, "ayaka_fused_rms_norm"):
        return False
    if not out.is_contiguous() or x.dtype != weight.dtype or out.dtype != x.dtype:
        return False
    flat_x = (x if x.is_contiguous() else x.contiguous()).view(-1, x.shape[-1])
    flat_out = out.view(-1, out.shape[-1])
    num_rows, hidden = int(flat_x.shape[0]), int(flat_x.shape[1])
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    if weight_offset != 0.0:
        rc = int(
            lib.ayaka_fused_rms_norm_offset(
                ctypes.c_void_p(flat_x.data_ptr()),
                ctypes.c_void_p(w_c.data_ptr()),
                ctypes.c_void_p(flat_out.data_ptr()),
                num_rows,
                hidden,
                float(eps),
                float(weight_offset),
                _dtype_code(flat_x),
                ctypes.c_void_p(_current_stream_ptr(flat_x)),
            )
        )
    else:
        rc = int(
            lib.ayaka_fused_rms_norm(
                ctypes.c_void_p(flat_x.data_ptr()),
                ctypes.c_void_p(w_c.data_ptr()),
                ctypes.c_void_p(flat_out.data_ptr()),
                num_rows,
                hidden,
                float(eps),
                _dtype_code(flat_x),
                ctypes.c_void_p(_current_stream_ptr(flat_x)),
            )
        )
    if rc != 0:
        raise BackendError(f"ayaka_fused_rms_norm failed with status {rc}")
    return True


def fused_gated_rms_norm(
    x: Tensor,
    z: Tensor,
    weight: Tensor,
    out: Tensor,
    *,
    eps: float = 1e-6,
) -> bool:
    """Fused RMSNorm(x) * weight * SiLU(z) on CUDA."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_fused_gated_rms_norm"):
        return False
    if (
        x.shape != z.shape
        or x.shape != out.shape
        or x.dtype != z.dtype
        or x.dtype != weight.dtype
        or x.dtype != out.dtype
        or weight.ndim != 1
        or weight.shape[0] != x.shape[-1]
        or not out.is_contiguous()
    ):
        return False
    flat_x = (x if x.is_contiguous() else x.contiguous()).view(-1, x.shape[-1])
    flat_z = (z if z.is_contiguous() else z.contiguous()).view(-1, z.shape[-1])
    flat_out = out.view(-1, out.shape[-1])
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    num_rows, hidden = int(flat_x.shape[0]), int(flat_x.shape[1])
    rc = int(
        lib.ayaka_fused_gated_rms_norm(
            ctypes.c_void_p(flat_x.data_ptr()),
            ctypes.c_void_p(flat_z.data_ptr()),
            ctypes.c_void_p(w_c.data_ptr()),
            ctypes.c_void_p(flat_out.data_ptr()),
            num_rows,
            hidden,
            float(eps),
            _dtype_code(flat_x),
            ctypes.c_void_p(_current_stream_ptr(flat_x)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_fused_gated_rms_norm failed with status {rc}")
    return True


def fused_gdn_gate(
    a: Tensor,
    b: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    g_out: Tensor,
    beta_out: Tensor,
) -> bool:
    """Fused GDN decay gate ``g`` and update rate ``beta`` on CUDA."""
    lib = _require_lib()
    torch = require_torch(capability="ops.cuda")
    if not hasattr(lib, "ayaka_fused_gdn_gate"):
        return False
    if (
        a.ndim != 2
        or b.shape != a.shape
        or g_out.shape != a.shape
        or beta_out.shape != a.shape
        or a_log.shape != (a.shape[1],)
        or dt_bias.shape != (a.shape[1],)
        or a.dtype != b.dtype
        or a_log.dtype != dt_bias.dtype
        or g_out.dtype != torch.float32
        or beta_out.dtype != torch.float32
        or not g_out.is_contiguous()
        or not beta_out.is_contiguous()
    ):
        return False
    a_c = a if a.is_contiguous() else a.contiguous()
    b_c = b if b.is_contiguous() else b.contiguous()
    al_c = a_log if a_log.is_contiguous() else a_log.contiguous()
    dt_c = dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()
    num_rows, num_heads = int(a_c.shape[0]), int(a_c.shape[1])
    rc = int(
        lib.ayaka_fused_gdn_gate(
            ctypes.c_void_p(a_c.data_ptr()),
            ctypes.c_void_p(b_c.data_ptr()),
            ctypes.c_void_p(al_c.data_ptr()),
            ctypes.c_void_p(dt_c.data_ptr()),
            ctypes.c_void_p(g_out.data_ptr()),
            ctypes.c_void_p(beta_out.data_ptr()),
            num_rows,
            num_heads,
            _dtype_code(a_c),
            _dtype_code(al_c),
            ctypes.c_void_p(_current_stream_ptr(a_c)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_fused_gdn_gate failed with status {rc}")
    return True


def fused_moe_route(
    logits: Tensor,
    weights: Tensor,
    ids: Tensor,
    *,
    renormalize: bool,
) -> bool:
    """Fused FP32 softmax + deterministic smallest-ID top-k MoE router on CUDA."""
    lib = _require_lib()
    torch = require_torch(capability="ops.cuda")
    if not hasattr(lib, "ayaka_fused_moe_route"):
        return False
    if logits.ndim != 2 or weights.ndim != 2 or ids.ndim != 2:
        return False
    num_rows, num_experts = int(logits.shape[0]), int(logits.shape[1])
    top_k = int(weights.shape[1])
    if (
        num_experts <= 0
        or num_experts > 1024
        or top_k <= 0
        or top_k > 16
        or top_k > num_experts
        or weights.shape != (num_rows, top_k)
        or ids.shape != (num_rows, top_k)
        or weights.dtype != torch.float32
        or ids.dtype != torch.int32
        or not weights.is_contiguous()
        or not ids.is_contiguous()
    ):
        return False
    logits_c = logits if logits.is_contiguous() else logits.contiguous()
    rc = int(
        lib.ayaka_fused_moe_route(
            ctypes.c_void_p(logits_c.data_ptr()),
            ctypes.c_void_p(weights.data_ptr()),
            ctypes.c_void_p(ids.data_ptr()),
            num_rows,
            num_experts,
            top_k,
            int(bool(renormalize)),
            _dtype_code(logits_c),
            ctypes.c_void_p(_current_stream_ptr(logits_c)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_fused_moe_route failed with status {rc}")
    return True


def fused_moe_weighted_sum(
    values: Tensor,
    weights: Tensor,
    out: Tensor,
    *,
    top_k: int,
) -> bool:
    """Fused weighted reduction over ``[num_rows * top_k, hidden]`` expert outputs on CUDA."""
    lib = _require_lib()
    torch = require_torch(capability="ops.cuda")
    if not hasattr(lib, "ayaka_fused_moe_weighted_sum"):
        return False
    if values.ndim != 2 or weights.ndim != 2 or out.ndim != 2:
        return False
    num_rows, hidden = int(out.shape[0]), int(out.shape[1])
    if (
        top_k <= 0
        or values.shape != (num_rows * top_k, hidden)
        or weights.shape != (num_rows, top_k)
        or values.dtype != out.dtype
        or weights.dtype != torch.float32
        or not weights.is_contiguous()
        or not out.is_contiguous()
    ):
        return False
    vals_c = values if values.is_contiguous() else values.contiguous()
    rc = int(
        lib.ayaka_fused_moe_weighted_sum(
            ctypes.c_void_p(vals_c.data_ptr()),
            ctypes.c_void_p(weights.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            num_rows,
            top_k,
            hidden,
            _dtype_code(vals_c),
            ctypes.c_void_p(_current_stream_ptr(vals_c)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_fused_moe_weighted_sum failed with status {rc}")
    return True


def fused_silu_and_mul(gate_up: Tensor, out: Tensor) -> bool:
    """Universal SM 80+ 1-pass SiLU(gate) * up activation on CUDA."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_fused_silu_and_mul"):
        return False
    if not out.is_contiguous():
        return False
    flat_gu = (gate_up if gate_up.is_contiguous() else gate_up.contiguous()).reshape(
        -1, gate_up.shape[-1]
    )
    num_rows = int(flat_gu.shape[0])
    inter = int(flat_gu.shape[1]) // 2
    rc = int(
        lib.ayaka_fused_silu_and_mul(
            ctypes.c_void_p(flat_gu.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            num_rows,
            inter,
            _dtype_code(flat_gu),
            ctypes.c_void_p(_current_stream_ptr(flat_gu)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_fused_silu_and_mul failed with status {rc}")
    return True


def load_sampling() -> SamplingOps:
    """Older optional libraries can still serve all their other families."""
    from ayaka.ops.backends.cuda.sampling import CudaSamplingOps
    from ayaka.ops.backends.torch import sampling

    lib = _load_library()
    if (
        lib is None
        or not hasattr(lib, "ayaka_sampling_uniform")
        or not hasattr(lib, "ayaka_fused_sample")
    ):
        return sampling
    return CudaSamplingOps(lib)


def fused_argmax(logits: Tensor, out: Tensor) -> bool:
    """Universal SM 80+ 1-launch deterministic smallest-id argmax on CUDA."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_fused_argmax"):
        return False
    if not out.is_contiguous():
        return False
    logits_c = logits if logits.is_contiguous() else logits.contiguous()
    num_rows, vocab = int(logits_c.shape[0]), int(logits_c.shape[1])
    rc = int(
        lib.ayaka_fused_argmax(
            ctypes.c_void_p(logits_c.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            num_rows,
            vocab,
            _dtype_code(logits_c),
            ctypes.c_void_p(_current_stream_ptr(logits_c)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_fused_argmax failed with status {rc}")
    return True


def has_pruned_head() -> bool:
    """Whether the native library has the unified :func:`pruned_head` kernel."""
    lib = _load_library()
    return lib is not None and hasattr(lib, "ayaka_pruned_head")


def has_pruned_head_batched() -> bool:
    """Whether the native library has the high-batch :func:`pruned_head_batched` kernel."""
    lib = _load_library()
    return lib is not None and hasattr(lib, "ayaka_pruned_head_batched")


def has_pruned_head_builder() -> bool:
    """Whether the native library has the fused CUDA :func:`pruned_head_build_chunk` builder."""
    lib = _load_library()
    return lib is not None and hasattr(lib, "ayaka_pruned_head_build_chunk")


def host_register_uva(tensor: Tensor) -> tuple[int, bool]:
    """Register a contiguous CPU tensor for zero-copy CUDA UVA reads.

    Returns ``(device_ptr, registered_here)``. Call :func:`host_unregister_uva` on
    ``tensor.data_ptr()`` only when ``registered_here`` is ``True``.
    """
    lib = _require_lib()
    if not hasattr(lib, "ayaka_host_register_uva"):
        raise BackendError("ayaka_cuda_kernels was built without ayaka_host_register_uva")
    if tensor.is_cuda or not tensor.is_contiguous():
        raise ValueError("host_register_uva requires a contiguous CPU tensor")
    dev_ptr = ctypes.c_uint64(0)
    registered = ctypes.c_int32(0)
    rc = int(
        lib.ayaka_host_register_uva(
            ctypes.c_void_p(tensor.data_ptr()),
            ctypes.c_int64(int(tensor.nbytes)),
            ctypes.byref(dev_ptr),
            ctypes.byref(registered),
        )
    )
    if rc != 0 or dev_ptr.value == 0:
        raise BackendError(f"ayaka_host_register_uva failed with status {rc}")
    return int(dev_ptr.value), bool(registered.value)


def host_unregister_uva(host_ptr: int) -> None:
    """Unregister a host pointer previously registered by :func:`host_register_uva`."""
    lib = _load_library()
    if lib is None or not hasattr(lib, "ayaka_host_unregister_uva") or host_ptr == 0:
        return
    lib.ayaka_host_unregister_uva(ctypes.c_void_p(host_ptr))


def pruned_head_build_chunk(
    residual_raw: Tensor,
    c_scale: Tensor,
    slack: Tensor,
    *,
    plane0: Tensor,
    plane1: Tensor,
    plane2: Tensor,
    plane3: Tensor,
    meta1: Tensor,
    meta234: Tensor,
    row_offset: int,
    vocab: int,
    dim: int,
    use_rht: bool,
    planes_tiled: bool,
    norm_slack: float,
) -> None:
    """Run fused CUDA RHT + 4-bit quant + warp-ballot packing + OLS/radii for a vocab chunk."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_pruned_head_build_chunk"):
        raise BackendError("ayaka_cuda_kernels was built without ayaka_pruned_head_build_chunk")
    num_rows = int(residual_raw.shape[0])
    rc = int(
        lib.ayaka_pruned_head_build_chunk(
            ctypes.c_void_p(residual_raw.data_ptr()),
            ctypes.c_void_p(c_scale.data_ptr()),
            ctypes.c_void_p(slack.data_ptr()),
            ctypes.c_void_p(plane0.data_ptr()),
            ctypes.c_void_p(plane1.data_ptr()),
            ctypes.c_void_p(plane2.data_ptr()),
            ctypes.c_void_p(plane3.data_ptr()),
            ctypes.c_void_p(meta1.data_ptr()),
            ctypes.c_void_p(meta234.data_ptr()),
            int(row_offset),
            int(num_rows),
            int(vocab),
            int(dim),
            1 if use_rht else 0,
            1 if planes_tiled else 0,
            ctypes.c_float(float(norm_slack)),
            ctypes.c_void_p(_current_stream_ptr(residual_raw)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_pruned_head_build_chunk failed with status {rc}")


def has_vocab_tiled_head() -> bool:
    """Whether the native library has the Vocab-Tiled merge kernels."""
    lib = _load_library()
    return (
        lib is not None
        and hasattr(lib, "ayaka_vocab_tiled_merge_argmax")
        and hasattr(lib, "ayaka_vocab_tiled_merge_topk")
    )


def pruned_head_batched_work_bytes(
    vocab_size: int, hidden_size: int, rank: int, max_batch: int
) -> int:
    """Size in bytes of the scratch buffer of :func:`pruned_head_batched`."""
    return int(
        _require_lib().ayaka_pruned_head_batched_work_bytes(
            vocab_size, hidden_size, rank, max_batch
        )
    )


def pruned_head_batched(
    hidden: Tensor,
    head: Tensor,
    *,
    head_scales: Tensor | None,
    head_zeros: Tensor | None,
    plane0: Tensor,
    plane1: Tensor,
    plane2: Tensor,
    plane3: Tensor,
    coords: Tensor,
    meta1: Tensor,
    meta234: Tensor,
    basis: Tensor,
    mean: Tensor,
    tier0_rows: Tensor | None,
    token_bitmask: Tensor | None = None,
    temperature: Tensor | None = None,
    min_p: Tensor | None = None,
    work: Tensor,
    state: Tensor,
    overflow_flags: Tensor,
    out_ids: Tensor,
    out_vals: Tensor | None = None,
    batch: int,
    vocab: int,
    dim: int,
    rank: int,
    top_k: int = 1,
    out_width: int = 1,
    weight_format: int = 1,
    group_size: int = 0,
    zp_offset: int = 0,
    global_scale: float = 1.0,
    planes_tiled: bool = False,
    use_rht: bool = False,
    logit_softcap: float = 0.0,
    head_dev_ptr: int | None = None,
    head_scales_dev_ptr: int | None = None,
    head_zeros_dev_ptr: int | None = None,
) -> None:
    """Run Regime 2 high-batch Single-Pass W4A8/W4A16 + Row-Grouped Stage-5 :class:`PrunedHead`."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_pruned_head_batched"):
        raise BackendError("ayaka_cuda_kernels was built without ayaka_pruned_head_batched")
    hidden_dtype = _dtype_code(hidden)
    if hidden_dtype < 0:
        raise ValueError(f"unsupported hidden dtype for pruned_head_batched: {hidden.dtype}")
    scale_dtype = hidden_dtype
    if head_scales is not None and str(head_scales.dtype) in (
        "torch.bfloat16",
        "torch.float16",
        "torch.float32",
    ):
        scale_dtype = _dtype_code(head_scales)
    if batch <= 0 or batch > 65535:
        raise ValueError(f"batch must be in [1, 65535], got {batch}")
    if top_k < 0 or top_k > PRUNED_HEAD_MAX_TOPK or top_k > vocab:
        raise ValueError(f"top_k must be in [0, min({PRUNED_HEAD_MAX_TOPK}, {vocab})], got {top_k}")
    if overflow_flags.numel() < batch or str(overflow_flags.dtype) != "torch.uint8":
        raise ValueError("overflow_flags must be a uint8 CUDA tensor of length >= batch")
    if out_ids.numel() < batch * out_width or str(out_ids.dtype) != "torch.int64":
        raise ValueError("out_ids must be an int64 CUDA tensor of length >= batch * out_width")
    if out_vals is not None and (
        out_vals.numel() < batch * out_width or str(out_vals.dtype) != "torch.float32"
    ):
        raise ValueError("out_vals must be a float32 CUDA tensor of length >= batch * out_width")
    if state.nbytes < batch * PRUNED_HEAD_BATCHED_ROW_STATE_BYTES:
        raise ValueError("state buffer is too small for pruned_head_batched")
    num_tier0 = 0 if tier0_rows is None else int(tier0_rows.numel())
    rc = int(
        lib.ayaka_pruned_head_batched(
            ctypes.c_void_p(hidden.data_ptr()),
            ctypes.c_void_p(head.data_ptr() if head_dev_ptr is None else head_dev_ptr),
            ctypes.c_void_p(
                0
                if head_scales is None
                else (
                    head_scales.data_ptr() if head_scales_dev_ptr is None else head_scales_dev_ptr
                )
            ),
            ctypes.c_void_p(
                0
                if head_zeros is None
                else (head_zeros.data_ptr() if head_zeros_dev_ptr is None else head_zeros_dev_ptr)
            ),
            ctypes.c_void_p(plane0.data_ptr()),
            ctypes.c_void_p(plane1.data_ptr()),
            ctypes.c_void_p(plane2.data_ptr()),
            ctypes.c_void_p(plane3.data_ptr()),
            ctypes.c_void_p(coords.data_ptr()),
            ctypes.c_void_p(meta1.data_ptr()),
            ctypes.c_void_p(meta234.data_ptr()),
            ctypes.c_void_p(basis.data_ptr()),
            ctypes.c_void_p(mean.data_ptr()),
            ctypes.c_void_p(0 if tier0_rows is None else tier0_rows.data_ptr()),
            int(num_tier0),
            ctypes.c_void_p(0 if token_bitmask is None else token_bitmask.data_ptr()),
            ctypes.c_void_p(0 if temperature is None else temperature.data_ptr()),
            ctypes.c_void_p(0 if min_p is None else min_p.data_ptr()),
            ctypes.c_void_p(work.data_ptr()),
            ctypes.c_void_p(state.data_ptr()),
            ctypes.c_void_p(overflow_flags.data_ptr()),
            ctypes.c_void_p(out_ids.data_ptr()),
            ctypes.c_void_p(0 if out_vals is None else out_vals.data_ptr()),
            int(batch),
            int(vocab),
            int(dim),
            int(rank),
            int(top_k),
            int(out_width),
            int(weight_format),
            int(hidden_dtype),
            int(scale_dtype),
            int(group_size),
            int(zp_offset),
            ctypes.c_float(float(global_scale)),
            1 if planes_tiled else 0,
            1 if use_rht else 0,
            ctypes.c_float(float(logit_softcap)),
            ctypes.c_void_p(_current_stream_ptr(hidden)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_pruned_head_batched failed with status {rc}")


def vocab_tiled_merge_argmax(
    tile_logits: Tensor,
    *,
    running_keys: Tensor,
    out_ids: Tensor | None,
    vocab_offset: int,
    total_vocab: int,
    token_bitmask: Tensor | None = None,
    logit_softcap: float = 0.0,
    is_last_tile: bool = False,
) -> None:
    """Merge one ``[batch, tile_vocab]`` logit tile into running exact argmax keys."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_vocab_tiled_merge_argmax"):
        raise BackendError("ayaka_cuda_kernels was built without ayaka_vocab_tiled_merge_argmax")
    dtype_code = _dtype_code(tile_logits)
    if dtype_code < 0:
        raise ValueError(f"unsupported tile_logits dtype: {tile_logits.dtype}")
    batch, tile_vocab = int(tile_logits.shape[0]), int(tile_logits.shape[1])
    rc = int(
        lib.ayaka_vocab_tiled_merge_argmax(
            ctypes.c_void_p(tile_logits.data_ptr()),
            ctypes.c_void_p(0 if token_bitmask is None else token_bitmask.data_ptr()),
            ctypes.c_void_p(running_keys.data_ptr()),
            ctypes.c_void_p(0 if out_ids is None else out_ids.data_ptr()),
            batch,
            tile_vocab,
            int(vocab_offset),
            int(total_vocab),
            dtype_code,
            ctypes.c_float(float(logit_softcap)),
            1 if is_last_tile else 0,
            ctypes.c_void_p(_current_stream_ptr(tile_logits)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_vocab_tiled_merge_argmax failed with status {rc}")


def vocab_tiled_merge_topk(
    tile_logits: Tensor,
    *,
    running_keys: Tensor,
    out_ids: Tensor | None,
    out_vals: Tensor | None,
    vocab_offset: int,
    total_vocab: int,
    top_k: int,
    token_bitmask: Tensor | None = None,
    logit_softcap: float = 0.0,
    is_last_tile: bool = False,
) -> None:
    """Merge one ``[batch, tile_vocab]`` logit tile into running exact ``top_k <= 64`` keys."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_vocab_tiled_merge_topk"):
        raise BackendError("ayaka_cuda_kernels was built without ayaka_vocab_tiled_merge_topk")
    dtype_code = _dtype_code(tile_logits)
    if dtype_code < 0:
        raise ValueError(f"unsupported tile_logits dtype: {tile_logits.dtype}")
    batch, tile_vocab = int(tile_logits.shape[0]), int(tile_logits.shape[1])
    rc = int(
        lib.ayaka_vocab_tiled_merge_topk(
            ctypes.c_void_p(tile_logits.data_ptr()),
            ctypes.c_void_p(0 if token_bitmask is None else token_bitmask.data_ptr()),
            ctypes.c_void_p(running_keys.data_ptr()),
            ctypes.c_void_p(0 if out_ids is None else out_ids.data_ptr()),
            ctypes.c_void_p(0 if out_vals is None else out_vals.data_ptr()),
            batch,
            tile_vocab,
            int(vocab_offset),
            int(total_vocab),
            int(top_k),
            dtype_code,
            ctypes.c_float(float(logit_softcap)),
            1 if is_last_tile else 0,
            ctypes.c_void_p(_current_stream_ptr(tile_logits)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_vocab_tiled_merge_topk failed with status {rc}")


def pruned_head_work_bytes(vocab_size: int, hidden_size: int, rank: int, max_batch: int = 1) -> int:
    """Size in bytes of the scratch buffer of :func:`pruned_head`."""
    return int(
        _require_lib().ayaka_pruned_head_work_bytes(vocab_size, hidden_size, rank, max_batch)
    )


def pruned_head(
    hidden: Tensor,
    head: Tensor,
    *,
    head_scales: Tensor | None,
    head_zeros: Tensor | None,
    plane0: Tensor,
    plane1: Tensor,
    plane2: Tensor,
    plane3: Tensor,
    coords: Tensor,
    meta1: Tensor,
    meta234: Tensor,
    basis: Tensor,
    mean: Tensor,
    tier0_rows: Tensor | None,
    token_bitmask: Tensor | None = None,
    temperature: Tensor | None = None,
    min_p: Tensor | None = None,
    work: Tensor,
    state: Tensor,
    out_ids: Tensor,
    out_vals: Tensor | None = None,
    batch: int,
    vocab: int,
    dim: int,
    rank: int,
    top_k: int = 1,
    out_width: int = 1,
    weight_format: int = 1,
    group_size: int = 0,
    zp_offset: int = 0,
    global_scale: float = 1.0,
    planes_tiled: bool = False,
    use_rht: bool = False,
    force_s8: bool = False,
    logit_softcap: float = 0.0,
    head_dev_ptr: int | None = None,
    head_scales_dev_ptr: int | None = None,
    head_zeros_dev_ptr: int | None = None,
) -> None:
    """Run exact multi-precision :class:`PrunedHead` for ``B = 1..4``, ``top_k`` or ``min_p``."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_pruned_head"):
        raise BackendError("ayaka_cuda_kernels was built without ayaka_pruned_head")
    hidden_dtype = _dtype_code(hidden)
    if hidden_dtype < 0:
        raise ValueError(f"unsupported hidden dtype for pruned_head: {hidden.dtype}")
    scale_dtype = hidden_dtype
    if head_scales is not None and str(head_scales.dtype) in (
        "torch.bfloat16",
        "torch.float16",
        "torch.float32",
    ):
        scale_dtype = _dtype_code(head_scales)
    if batch <= 0 or batch > PRUNED_HEAD_MAX_BATCH:
        raise ValueError(f"batch must be in [1, {PRUNED_HEAD_MAX_BATCH}], got {batch}")
    if top_k < 0 or top_k > PRUNED_HEAD_MAX_TOPK or top_k > vocab:
        raise ValueError(f"top_k must be in [0, min({PRUNED_HEAD_MAX_TOPK}, {vocab})], got {top_k}")
    if out_ids.numel() < batch * out_width or str(out_ids.dtype) != "torch.int64":
        raise ValueError("out_ids must be an int64 CUDA tensor of length >= batch * out_width")
    if out_vals is not None and (
        out_vals.numel() < batch * out_width or str(out_vals.dtype) != "torch.float32"
    ):
        raise ValueError("out_vals must be a float32 CUDA tensor of length >= batch * out_width")
    if state.nbytes < batch * PRUNED_HEAD_ROW_STATE_BYTES:
        raise ValueError("state buffer is too small for pruned_head")
    num_tier0 = 0 if tier0_rows is None else int(tier0_rows.numel())
    rc = int(
        lib.ayaka_pruned_head(
            ctypes.c_void_p(hidden.data_ptr()),
            ctypes.c_void_p(head.data_ptr() if head_dev_ptr is None else head_dev_ptr),
            ctypes.c_void_p(
                0
                if head_scales is None
                else (
                    head_scales.data_ptr() if head_scales_dev_ptr is None else head_scales_dev_ptr
                )
            ),
            ctypes.c_void_p(
                0
                if head_zeros is None
                else (head_zeros.data_ptr() if head_zeros_dev_ptr is None else head_zeros_dev_ptr)
            ),
            ctypes.c_void_p(plane0.data_ptr()),
            ctypes.c_void_p(plane1.data_ptr()),
            ctypes.c_void_p(plane2.data_ptr()),
            ctypes.c_void_p(plane3.data_ptr()),
            ctypes.c_void_p(coords.data_ptr()),
            ctypes.c_void_p(meta1.data_ptr()),
            ctypes.c_void_p(meta234.data_ptr()),
            ctypes.c_void_p(basis.data_ptr()),
            ctypes.c_void_p(mean.data_ptr()),
            ctypes.c_void_p(0 if tier0_rows is None else tier0_rows.data_ptr()),
            int(num_tier0),
            ctypes.c_void_p(0 if token_bitmask is None else token_bitmask.data_ptr()),
            ctypes.c_void_p(0 if temperature is None else temperature.data_ptr()),
            ctypes.c_void_p(0 if min_p is None else min_p.data_ptr()),
            ctypes.c_void_p(work.data_ptr()),
            ctypes.c_void_p(state.data_ptr()),
            ctypes.c_void_p(out_ids.data_ptr()),
            ctypes.c_void_p(0 if out_vals is None else out_vals.data_ptr()),
            int(batch),
            int(vocab),
            int(dim),
            int(rank),
            int(top_k),
            int(out_width),
            int(weight_format),
            int(hidden_dtype),
            int(scale_dtype),
            int(group_size),
            int(zp_offset),
            ctypes.c_float(float(global_scale)),
            1 if planes_tiled else 0,
            1 if use_rht else 0,
            1 if force_s8 else 0,
            ctypes.c_float(float(logit_softcap)),
            ctypes.c_void_p(_current_stream_ptr(hidden)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_pruned_head failed with status {rc}")


def set_l2_persist_window(tensor: Tensor, *, hit_ratio: float = 0.75) -> bool:
    """Pin ``tensor`` bytes into GPU L2 persisting cache lines (no-op if unsupported)."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_set_l2_persist_window"):
        return False
    rc = int(
        lib.ayaka_set_l2_persist_window(
            ctypes.c_void_p(tensor.data_ptr()),
            ctypes.c_uint64(tensor.nbytes),
            float(hit_ratio),
            ctypes.c_void_p(_current_stream_ptr(tensor)),
        )
    )
    return rc == 0


def fp8_block128_gemv(
    x: Tensor,
    weight: Tensor,
    scale: Tensor,
    bias: Tensor | None,
    out: Tensor,
) -> bool:
    """Vectorized ``uint4`` CUDA FP8 block-128x128 GEMV for ``M=1..4`` BF16/FP16 decode."""
    if not 1 <= int(x.shape[0]) <= 4:
        return False
    return _fp8_block128_product("ayaka_fp8_block128_gemv", x, weight, scale, bias, out)


def fp8_block128_gemm(
    x: Tensor,
    weight: Tensor,
    scale: Tensor,
    bias: Tensor | None,
    out: Tensor,
    *,
    fp8_activations: bool = False,
) -> bool:
    """FP8 block-128x128 product on Tensor Cores for any number of BF16/FP16 rows (SM 8.0+).

    ``fp8_activations`` rounds every 128 activations of a row to E4M3 with a scale of their own
    first, which needs SM 8.9 and takes one byte of temporary memory per activation.
    """
    torch = require_torch(capability="cuda_kernels")
    if not x.is_cuda or torch.cuda.get_device_capability(x.device) < (
        8,
        9 if fp8_activations else 0,
    ):
        return False
    symbol = "ayaka_fp8_block128_gemm_fp8" if fp8_activations else "ayaka_fp8_block128_gemm"
    return _fp8_block128_product(symbol, x, weight, scale, bias, out, scratch=fp8_activations)


def _fp8_block128_product(
    symbol: str,
    x: Tensor,
    weight: Tensor,
    scale: Tensor,
    bias: Tensor | None,
    out: Tensor,
    *,
    scratch: bool = False,
) -> bool:
    """Check the tensors of a block-FP8 product and launch it. ``False`` if it is refused."""
    lib = _load_library()
    if lib is None or not hasattr(lib, symbol):
        return False
    if (
        not x.is_cuda
        or not weight.is_cuda
        or not scale.is_cuda
        or not out.is_cuda
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or not out.is_contiguous()
        or (bias is not None and not bias.is_contiguous())
    ):
        return False
    m_dim = int(x.shape[0])
    n_dim, k_dim = int(weight.shape[0]), int(weight.shape[1])
    if m_dim < 1 or k_dim <= 0 or (k_dim & 127) != 0 or n_dim <= 0:
        return False
    dtype_code = _dtype_code(x)
    if dtype_code not in (_DTYPE_BF16, _DTYPE_FP16) or _dtype_code(out) != dtype_code:
        return False
    if bias is not None and _dtype_code(bias) != dtype_code:
        return False
    held: list[Tensor] = []
    if scratch:
        # Freed on return: the allocator hands it out again only to later work on this stream, and a
        # CUDA graph that is being captured keeps it.
        size = int(lib.ayaka_fp8_block128_scratch_bytes(m_dim, k_dim))
        held.append(x.new_empty((size,), dtype=require_torch(capability="cuda_kernels").uint8))
    rc = _launch_product(
        lib,
        symbol,
        x,
        n_dim,
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(weight.data_ptr()),
        ctypes.c_void_p(scale.data_ptr()),
        ctypes.c_void_p(0 if bias is None else bias.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        *(ctypes.c_void_p(tensor.data_ptr()) for tensor in held),
        m_dim,
        n_dim,
        k_dim,
        int(scale.stride(0)),
        int(scale.stride(1)),
        dtype_code,
    )
    return rc == 0


def fp8_indexed_moe(
    rows: Tensor,
    token_ids: Tensor,
    gate_up: Tensor,
    down: Tensor,
    slots: Tensor,
    gate_up_scale: Tensor,
    down_scale: Tensor,
    act: Tensor,
    out: Tensor,
) -> bool:
    """Vectorized ``uint4`` CUDA indexed FP8 block-128x128 MoE decode with ``slot == 0`` skip."""
    lib = _load_library()
    if lib is None or not hasattr(lib, "ayaka_fp8_indexed_moe"):
        return False
    torch = require_torch(capability="cuda_kernels")
    if (
        not rows.is_cuda
        or rows.stride(1) != 1
        or not act.is_contiguous()
        or not out.is_contiguous()
        or gate_up_scale.dtype != torch.float32
        or down_scale.dtype != torch.float32
        or gate_up_scale.stride(2) != 1
        or down_scale.stride(2) != 1
    ):
        return False
    dtype_code = _dtype_code(rows)
    if dtype_code not in (_DTYPE_BF16, _DTYPE_FP16):
        return False
    num_routes = int(slots.numel())
    hidden = int(rows.shape[1])
    inner = int(down.shape[2])
    if num_routes <= 0 or (hidden & 127) != 0 or (inner & 127) != 0:
        return False
    tok32 = (
        token_ids
        if (token_ids.dtype == torch.int32 and token_ids.is_contiguous())
        else token_ids.to(torch.int32).contiguous()
    )
    slots32 = (
        slots
        if (slots.dtype == torch.int32 and slots.is_contiguous())
        else slots.to(torch.int32).contiguous()
    )
    rc = int(
        lib.ayaka_fp8_indexed_moe(
            ctypes.c_void_p(rows.data_ptr()),
            ctypes.c_void_p(gate_up.data_ptr()),
            ctypes.c_void_p(gate_up_scale.data_ptr()),
            ctypes.c_void_p(down.data_ptr()),
            ctypes.c_void_p(down_scale.data_ptr()),
            ctypes.c_void_p(tok32.data_ptr()),
            ctypes.c_void_p(slots32.data_ptr()),
            ctypes.c_void_p(act.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            num_routes,
            hidden,
            inner,
            int(rows.stride(0)),
            int(gate_up.stride(0)),
            int(gate_up_scale.stride(0)),
            int(gate_up_scale.stride(1)),
            int(down.stride(0)),
            int(down_scale.stride(0)),
            int(down_scale.stride(1)),
            dtype_code,
            ctypes.c_void_p(_current_stream_ptr(rows)),
        )
    )
    return rc == 0


def linear_f32(x: Tensor, weight: Tensor, bias: Tensor | None, out: Tensor) -> bool:
    """Project dense FP32 rows with a batch-independent reduction, if supported."""
    lib = _load_library()
    if lib is None or not hasattr(lib, "ayaka_linear_f32"):
        return False
    torch = require_torch(capability="ops.cuda")
    if (
        not x.is_cuda
        or x.dtype != torch.float32
        or x.ndim != 2
        or weight.ndim != 2
        or weight.shape[1] != x.shape[1]
        or not weight.is_contiguous()
        or weight.data_ptr() % 16
        or x.shape[1] % 4
        or out.shape != (x.shape[0], weight.shape[0])
        or any(t.device != x.device or t.dtype != x.dtype for t in (weight, out))
        or (
            bias is not None
            and (
                bias.shape != (weight.shape[0],) or bias.device != x.device or bias.dtype != x.dtype
            )
        )
    ):
        return False
    m, k = x.shape
    n = weight.shape[0]
    if min(m, n, k) <= 0 or max(m, n, k) > 2**31 - 128:
        return False

    # Input/output views can differ between prefill and graph replay. Keep
    # them on the same reduction even for a contiguous slice with an offset.
    x = x.contiguous()
    if x.data_ptr() % 16:
        x = x.clone()
    if bias is not None:
        bias = bias.contiguous()
    dst = out if out.is_contiguous() else torch.empty(out.shape, dtype=x.dtype, device=x.device)
    rc = lib.ayaka_linear_f32(
        x.data_ptr(),
        weight.data_ptr(),
        None if bias is None else bias.data_ptr(),
        dst.data_ptr(),
        m,
        n,
        k,
        _current_stream_ptr(x),
    )
    if rc != 0:
        raise BackendError(f"ayaka_linear_f32 failed with status {rc}")
    if dst is not out:
        out.copy_(dst)
    return True


def float_gemv(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    out: Tensor,
) -> bool:
    """Vectorized 128-bit CUDA FP32/BF16/FP16 GEMV for ``M=1..4`` decode."""
    lib = _load_library()
    if lib is None or not hasattr(lib, "ayaka_float_gemv"):
        return False
    if (
        not x.is_cuda
        or not weight.is_cuda
        or not out.is_cuda
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or not out.is_contiguous()
        or (bias is not None and not bias.is_contiguous())
    ):
        return False
    m_dim = int(x.shape[0])
    n_dim, k_dim = int(weight.shape[0]), int(weight.shape[1])
    if m_dim < 1 or m_dim > 4 or n_dim <= 0 or k_dim <= 0:
        return False
    dtype_code = _dtype_code(x)
    if _dtype_code(weight) != dtype_code or _dtype_code(out) != dtype_code:
        return False
    if bias is not None and _dtype_code(bias) != dtype_code:
        return False
    align = 4 if dtype_code == _DTYPE_FP32 else 8
    if k_dim % align != 0:
        return False
    rc = int(
        lib.ayaka_float_gemv(
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(weight.data_ptr()),
            ctypes.c_void_p(0 if bias is None else bias.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            m_dim,
            n_dim,
            k_dim,
            dtype_code,
            ctypes.c_void_p(_current_stream_ptr(x)),
        )
    )
    return rc == 0


def float_indexed_moe(
    rows: Tensor,
    token_ids: Tensor,
    gate_up: Tensor,
    down: Tensor,
    slots: Tensor,
    act: Tensor,
    out: Tensor,
) -> bool:
    """Vectorized 128-bit CUDA indexed FP32/BF16/FP16 MoE decode with ``slot == 0`` skip."""
    lib = _load_library()
    if lib is None or not hasattr(lib, "ayaka_float_indexed_moe"):
        return False
    torch = require_torch(capability="cuda_kernels")
    if (
        not rows.is_cuda
        or rows.stride(1) != 1
        or not act.is_contiguous()
        or not out.is_contiguous()
        or gate_up.stride(2) != 1
        or down.stride(2) != 1
    ):
        return False
    dtype_code = _dtype_code(rows)
    if _dtype_code(gate_up) != dtype_code or _dtype_code(down) != dtype_code:
        return False
    num_routes = int(slots.numel())
    hidden = int(rows.shape[1])
    inner = int(down.shape[2])
    align = 4 if dtype_code == _DTYPE_FP32 else 8
    if num_routes <= 0 or hidden % align != 0 or inner % align != 0:
        return False
    tok32 = (
        token_ids
        if (token_ids.dtype == torch.int32 and token_ids.is_contiguous())
        else token_ids.to(torch.int32).contiguous()
    )
    slots32 = (
        slots
        if (slots.dtype == torch.int32 and slots.is_contiguous())
        else slots.to(torch.int32).contiguous()
    )
    rc = int(
        lib.ayaka_float_indexed_moe(
            ctypes.c_void_p(rows.data_ptr()),
            ctypes.c_void_p(gate_up.data_ptr()),
            ctypes.c_void_p(down.data_ptr()),
            ctypes.c_void_p(tok32.data_ptr()),
            ctypes.c_void_p(slots32.data_ptr()),
            ctypes.c_void_p(act.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            num_routes,
            hidden,
            inner,
            int(rows.stride(0)),
            int(gate_up.stride(0)),
            int(down.stride(0)),
            dtype_code,
            ctypes.c_void_p(_current_stream_ptr(rows)),
        )
    )
    return rc == 0


def fp8_channel_gemv(
    x: Tensor,
    weight: Tensor,
    scale: Tensor,
    bias: Tensor | None,
    out: Tensor,
) -> bool:
    """Vectorized ``uint4`` CUDA FP8 per-channel GEMV for ``M=1..4`` BF16/FP16 decode."""
    lib = _load_library()
    if lib is None or not hasattr(lib, "ayaka_fp8_channel_gemv"):
        return False
    torch = require_torch(capability="cuda_kernels")
    if (
        not x.is_cuda
        or not weight.is_cuda
        or not scale.is_cuda
        or not out.is_cuda
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or not scale.is_contiguous()
        or not out.is_contiguous()
        or scale.dtype != torch.float32
        or (bias is not None and not bias.is_contiguous())
    ):
        return False
    m_dim = int(x.shape[0])
    n_dim, k_dim = int(weight.shape[0]), int(weight.shape[1])
    if m_dim < 1 or m_dim > 4 or n_dim <= 0 or k_dim <= 0 or (k_dim & 15) != 0:
        return False
    dtype_code = _dtype_code(x)
    if dtype_code not in (_DTYPE_BF16, _DTYPE_FP16) or _dtype_code(out) != dtype_code:
        return False
    if bias is not None and _dtype_code(bias) != dtype_code:
        return False
    rc = int(
        lib.ayaka_fp8_channel_gemv(
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(weight.data_ptr()),
            ctypes.c_void_p(scale.data_ptr()),
            ctypes.c_void_p(0 if bias is None else bias.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            m_dim,
            n_dim,
            k_dim,
            dtype_code,
            ctypes.c_void_p(_current_stream_ptr(x)),
        )
    )
    return rc == 0


def fp8_channel_indexed_moe(
    rows: Tensor,
    token_ids: Tensor,
    gate_up: Tensor,
    down: Tensor,
    slots: Tensor,
    gate_up_scale: Tensor,
    down_scale: Tensor,
    act: Tensor,
    out: Tensor,
) -> bool:
    """Vectorized ``uint4`` CUDA indexed FP8 per-channel MoE decode with ``slot == 0`` skip."""
    lib = _load_library()
    if lib is None or not hasattr(lib, "ayaka_fp8_channel_indexed_moe"):
        return False
    torch = require_torch(capability="cuda_kernels")
    if (
        not rows.is_cuda
        or rows.stride(1) != 1
        or not act.is_contiguous()
        or not out.is_contiguous()
        or gate_up_scale.dtype != torch.float32
        or down_scale.dtype != torch.float32
    ):
        return False
    dtype_code = _dtype_code(rows)
    if dtype_code not in (_DTYPE_BF16, _DTYPE_FP16):
        return False
    num_routes = int(slots.numel())
    hidden = int(rows.shape[1])
    inner = int(down.shape[2])
    if num_routes <= 0 or (hidden & 15) != 0 or (inner & 15) != 0:
        return False
    tok32 = (
        token_ids
        if (token_ids.dtype == torch.int32 and token_ids.is_contiguous())
        else token_ids.to(torch.int32).contiguous()
    )
    slots32 = (
        slots
        if (slots.dtype == torch.int32 and slots.is_contiguous())
        else slots.to(torch.int32).contiguous()
    )
    rc = int(
        lib.ayaka_fp8_channel_indexed_moe(
            ctypes.c_void_p(rows.data_ptr()),
            ctypes.c_void_p(gate_up.data_ptr()),
            ctypes.c_void_p(gate_up_scale.data_ptr()),
            ctypes.c_void_p(down.data_ptr()),
            ctypes.c_void_p(down_scale.data_ptr()),
            ctypes.c_void_p(tok32.data_ptr()),
            ctypes.c_void_p(slots32.data_ptr()),
            ctypes.c_void_p(act.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            num_routes,
            hidden,
            inner,
            int(rows.stride(0)),
            int(gate_up.stride(0)),
            int(gate_up_scale.stride(0)),
            int(down.stride(0)),
            int(down_scale.stride(0)),
            dtype_code,
            ctypes.c_void_p(_current_stream_ptr(rows)),
        )
    )
    return rc == 0


def int4_gemv(
    x: Tensor,
    qweight: Tensor,
    scales: Tensor,
    qzeros: Tensor | None,
    bias: Tensor | None,
    out: Tensor,
    *,
    group_size: int = 128,
    packing: str = "packed_k",
    symmetric: bool = True,
    zp_offset: int = 0,
) -> bool:
    """Vectorized CUDA INT4 W4A16 GEMV for ``M=1..4`` (``packed_k`` & ``marlin``/``gptq``)."""
    if not 1 <= int(x.shape[0]) <= 4:
        return False
    return _int4_product(
        "ayaka_int4_gemv",
        x,
        qweight,
        scales,
        qzeros,
        bias,
        out,
        group_size=group_size,
        packing=packing,
        symmetric=symmetric,
        zp_offset=zp_offset,
    )


def int4_gemm(
    x: Tensor,
    qweight: Tensor,
    scales: Tensor,
    qzeros: Tensor | None,
    bias: Tensor | None,
    out: Tensor,
    *,
    group_size: int = 128,
    packing: str = "packed_k",
    symmetric: bool = True,
    zp_offset: int = 0,
) -> bool:
    """INT4 W4A16 product on Tensor Cores for any number of rows, in the layouts of ``int4_gemv``.

    ``False``, without a launch, for FP32 activations, groups that are not a multiple of 32,
    tensors that are not aligned to 16 bytes and marlin weights with an odd number of rows.
    """
    torch = require_torch(capability="cuda_kernels")
    if not x.is_cuda or torch.cuda.get_device_capability(x.device)[0] < 8:
        return False
    return _int4_product(
        "ayaka_int4_gemm",
        x,
        qweight,
        scales,
        qzeros,
        bias,
        out,
        group_size=group_size,
        packing=packing,
        symmetric=symmetric,
        zp_offset=zp_offset,
    )


def _int4_product(
    symbol: str,
    x: Tensor,
    qweight: Tensor,
    scales: Tensor,
    qzeros: Tensor | None,
    bias: Tensor | None,
    out: Tensor,
    *,
    group_size: int,
    packing: str,
    symmetric: bool,
    zp_offset: int,
) -> bool:
    """Check the tensors of an INT4 product and launch it. ``False`` if the kernel refuses them."""
    lib = _load_library()
    if lib is None or not hasattr(lib, symbol):
        return False
    torch = require_torch(capability="cuda_kernels")
    if (
        not x.is_cuda
        or not qweight.is_cuda
        or not scales.is_cuda
        or not out.is_cuda
        or not x.is_contiguous()
        or not qweight.is_contiguous()
        or not scales.is_contiguous()
        or not out.is_contiguous()
        or qweight.dtype != torch.int32
        or (qzeros is not None and (not qzeros.is_cuda or not qzeros.is_contiguous()))
        or (bias is not None and not bias.is_contiguous())
    ):
        return False
    m_dim = int(x.shape[0])
    k_dim = int(x.shape[1])
    n_dim = int(out.shape[1])
    if m_dim < 1 or n_dim <= 0 or k_dim <= 0 or group_size <= 0:
        return False
    dtype_code = _dtype_code(x)
    if _dtype_code(scales) != dtype_code or _dtype_code(out) != dtype_code:
        return False
    if bias is not None and _dtype_code(bias) != dtype_code:
        return False
    is_sym = symmetric or qzeros is None
    if packing in ("marlin", "gptq"):
        pack_code = 2
        if not is_sym and qzeros is not None and qzeros.dtype != torch.int32:
            return False
    elif packing == "packed_k":
        if is_sym or qzeros is None or qzeros.dtype == torch.uint8:
            pack_code = 0
        elif qzeros.dtype == torch.int32 and qzeros.shape[-1] * 8 == scales.shape[-1]:
            pack_code = 1
        else:
            return False
        if (k_dim & 31) != 0 or (group_size & 31) != 0:
            return False
    else:
        return False
    rc = _launch_product(
        lib,
        symbol,
        x,
        n_dim,
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(qweight.data_ptr()),
        ctypes.c_void_p(scales.data_ptr()),
        ctypes.c_void_p(0 if is_sym or qzeros is None else qzeros.data_ptr()),
        ctypes.c_void_p(0 if bias is None else bias.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        m_dim,
        n_dim,
        k_dim,
        int(group_size),
        pack_code,
        1 if is_sym else 0,
        int(zp_offset),
        dtype_code,
    )
    return rc == 0


def int4_indexed_moe(
    rows: Tensor,
    token_ids: Tensor,
    gate_up: Tensor,
    down: Tensor,
    slots: Tensor,
    gate_up_scale: Tensor,
    down_scale: Tensor,
    act: Tensor,
    out: Tensor,
    *,
    gate_up_zp: Tensor | None = None,
    down_zp: Tensor | None = None,
    group_size: int = 128,
    symmetric: bool = True,
    zp_offset: int = 0,
) -> bool:
    """Vectorized CUDA indexed INT4 ``packed_k`` MoE decode with ``slot == 0`` skip."""
    lib = _load_library()
    if lib is None or not hasattr(lib, "ayaka_int4_indexed_moe"):
        return False
    torch = require_torch(capability="cuda_kernels")
    if (
        not rows.is_cuda
        or rows.stride(1) != 1
        or not act.is_contiguous()
        or not out.is_contiguous()
        or gate_up.dtype != torch.int32
        or down.dtype != torch.int32
    ):
        return False
    is_sym = symmetric or gate_up_zp is None or down_zp is None
    if not is_sym and (
        gate_up_zp is None
        or down_zp is None
        or gate_up_zp.dtype != torch.uint8
        or down_zp.dtype != torch.uint8
    ):
        return False
    dtype_code = _dtype_code(rows)
    if _dtype_code(gate_up_scale) != dtype_code or _dtype_code(down_scale) != dtype_code:
        return False
    num_routes = int(slots.numel())
    hidden = int(rows.shape[1])
    inner = int(down.shape[2]) * 8
    if (
        num_routes <= 0
        or group_size <= 0
        or (group_size & 31) != 0
        or hidden % group_size != 0
        or inner % group_size != 0
    ):
        return False
    tok32 = (
        token_ids
        if (token_ids.dtype == torch.int32 and token_ids.is_contiguous())
        else token_ids.to(torch.int32).contiguous()
    )
    slots32 = (
        slots
        if (slots.dtype == torch.int32 and slots.is_contiguous())
        else slots.to(torch.int32).contiguous()
    )
    rc = int(
        lib.ayaka_int4_indexed_moe(
            ctypes.c_void_p(rows.data_ptr()),
            ctypes.c_void_p(gate_up.data_ptr()),
            ctypes.c_void_p(gate_up_scale.data_ptr()),
            ctypes.c_void_p(0 if is_sym or gate_up_zp is None else gate_up_zp.data_ptr()),
            ctypes.c_void_p(down.data_ptr()),
            ctypes.c_void_p(down_scale.data_ptr()),
            ctypes.c_void_p(0 if is_sym or down_zp is None else down_zp.data_ptr()),
            ctypes.c_void_p(tok32.data_ptr()),
            ctypes.c_void_p(slots32.data_ptr()),
            ctypes.c_void_p(act.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            num_routes,
            hidden,
            inner,
            int(group_size),
            1 if is_sym else 0,
            int(zp_offset),
            int(rows.stride(0)),
            int(gate_up.stride(0)),
            int(gate_up_scale.stride(0)),
            0 if is_sym or gate_up_zp is None else int(gate_up_zp.stride(0)),
            int(down.stride(0)),
            int(down_scale.stride(0)),
            0 if is_sym or down_zp is None else int(down_zp.stride(0)),
            dtype_code,
            ctypes.c_void_p(_current_stream_ptr(rows)),
        )
    )
    return rc == 0


def mxfp4_routed_linear(x: Tensor, blocks: Tensor, scales: Tensor, out: Tensor) -> bool:
    """Single-launch batched per-route MXFP4 linear ``[R, K] @ [R, N, K/32, 16] -> [R, N]``."""
    lib = _load_library()
    torch = require_torch(capability="ops.cuda")
    if (
        lib is None
        or not hasattr(lib, "ayaka_mxfp4_routed_linear")
        or not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float16)
        or out.dtype != x.dtype
        or blocks.dtype != torch.uint8
        or scales.dtype != torch.uint8
    ):
        return False
    num_routes, k = int(x.shape[0]), int(x.shape[1])
    n = int(blocks.shape[1])
    if (
        k % 32 != 0
        or not x.is_contiguous()
        or not blocks.is_contiguous()
        or not scales.is_contiguous()
    ):
        return False
    rc = int(
        lib.ayaka_mxfp4_routed_linear(
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(blocks.data_ptr()),
            ctypes.c_void_p(scales.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            num_routes,
            n,
            k,
            _dtype_code(x),
            ctypes.c_void_p(_current_stream_ptr(x)),
        )
    )
    return rc == 0


def mxfp4_indexed_moe(
    rows: Tensor,
    token_ids: Tensor,
    gate_up_blocks: Tensor,
    down_blocks: Tensor,
    slots: Tensor,
    gate_up_scales: Tensor,
    down_scales: Tensor,
    act: Tensor,
    out: Tensor,
) -> bool:
    """Vectorized CUDA indexed MXFP4 MoE decode with ``slot == 0`` skip."""
    lib = _load_library()
    if lib is None or not hasattr(lib, "ayaka_mxfp4_indexed_moe"):
        return False
    torch = require_torch(capability="cuda_kernels")
    if (
        not rows.is_cuda
        or rows.stride(1) != 1
        or not act.is_contiguous()
        or not out.is_contiguous()
        or gate_up_blocks.dtype != torch.uint8
        or down_blocks.dtype != torch.uint8
        or gate_up_scales.dtype != torch.uint8
        or down_scales.dtype != torch.uint8
    ):
        return False
    dtype_code = _dtype_code(rows)
    if dtype_code not in (_DTYPE_BF16, _DTYPE_FP16):
        return False
    num_routes = int(slots.numel())
    hidden = int(rows.shape[1])
    inner = int(down_blocks.shape[2]) * 2
    if num_routes <= 0 or (hidden % 32) != 0 or (inner % 32) != 0:
        return False
    tok32 = (
        token_ids
        if (token_ids.dtype == torch.int32 and token_ids.is_contiguous())
        else token_ids.to(torch.int32).contiguous()
    )
    slots32 = (
        slots
        if (slots.dtype == torch.int32 and slots.is_contiguous())
        else slots.to(torch.int32).contiguous()
    )
    rc = int(
        lib.ayaka_mxfp4_indexed_moe(
            ctypes.c_void_p(rows.data_ptr()),
            ctypes.c_void_p(gate_up_blocks.data_ptr()),
            ctypes.c_void_p(gate_up_scales.data_ptr()),
            ctypes.c_void_p(down_blocks.data_ptr()),
            ctypes.c_void_p(down_scales.data_ptr()),
            ctypes.c_void_p(tok32.data_ptr()),
            ctypes.c_void_p(slots32.data_ptr()),
            ctypes.c_void_p(act.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            num_routes,
            hidden,
            inner,
            int(rows.stride(0)),
            int(gate_up_blocks.stride(0)),
            int(gate_up_scales.stride(0)),
            int(down_blocks.stride(0)),
            int(down_scales.stride(0)),
            dtype_code,
            ctypes.c_void_p(_current_stream_ptr(rows)),
        )
    )
    return rc == 0


def nvfp4_gemm(
    x: Tensor,
    blocks: Tensor,
    scales: Tensor,
    global_scale: float,
    bias: Tensor | None,
    out: Tensor,
) -> bool:
    """NVFP4 (E2M1 + FP8-E4M3FN block-16 + FP32 global_scale) GEMV/GEMM on SM80+."""
    lib = _load_library()
    torch = require_torch(capability="ops.cuda")
    if (
        lib is None
        or not hasattr(lib, "ayaka_nvfp4_gemm")
        or not x.is_cuda
        or torch.cuda.get_device_capability(x.device)[0] < 8
        or x.dtype not in (torch.bfloat16, torch.float16)
        or out.dtype != x.dtype
        or blocks.dtype != torch.uint8
        or scales.dtype not in (torch.uint8, torch.float8_e4m3fn)
    ):
        return False
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(blocks.shape[0])
    if (
        k <= 0
        or k % 16 != 0
        or not x.is_contiguous()
        or not blocks.is_contiguous()
        or not scales.is_contiguous()
        or not out.is_contiguous()
        or (bias is not None and not bias.is_contiguous())
    ):
        return False
    rc = int(
        lib.ayaka_nvfp4_gemm(
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(blocks.data_ptr()),
            ctypes.c_void_p(scales.data_ptr()),
            float(global_scale),
            ctypes.c_void_p(0 if bias is None else bias.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            m,
            n,
            k,
            _dtype_code(x),
            ctypes.c_void_p(_current_stream_ptr(x)),
        )
    )
    return rc == 0


def nvfp4_indexed_moe(
    rows: Tensor,
    token_ids: Tensor,
    gate_up_blocks: Tensor,
    down_blocks: Tensor,
    slots: Tensor,
    gate_up_scales: Tensor,
    down_scales: Tensor,
    act: Tensor,
    out: Tensor,
    *,
    gate_up_global_scale: float = 1.0,
    down_global_scale: float = 1.0,
) -> bool:
    """Vectorized CUDA indexed NVFP4 MoE decode with ``slot == 0`` skip."""
    lib = _load_library()
    if lib is None or not hasattr(lib, "ayaka_nvfp4_indexed_moe"):
        return False
    torch = require_torch(capability="cuda_kernels")
    if (
        not rows.is_cuda
        or rows.stride(1) != 1
        or not act.is_contiguous()
        or not out.is_contiguous()
        or gate_up_blocks.dtype != torch.uint8
        or down_blocks.dtype != torch.uint8
        or gate_up_scales.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or down_scales.dtype not in (torch.uint8, torch.float8_e4m3fn)
    ):
        return False
    dtype_code = _dtype_code(rows)
    if dtype_code not in (_DTYPE_BF16, _DTYPE_FP16):
        return False
    num_routes = int(slots.numel())
    hidden = int(rows.shape[1])
    inner = int(down_blocks.shape[2]) * 2
    if num_routes <= 0 or (hidden % 32) != 0 or (inner % 32) != 0:
        return False
    tok32 = (
        token_ids
        if (token_ids.dtype == torch.int32 and token_ids.is_contiguous())
        else token_ids.to(torch.int32).contiguous()
    )
    slots32 = (
        slots
        if (slots.dtype == torch.int32 and slots.is_contiguous())
        else slots.to(torch.int32).contiguous()
    )
    rc = int(
        lib.ayaka_nvfp4_indexed_moe(
            ctypes.c_void_p(rows.data_ptr()),
            ctypes.c_void_p(gate_up_blocks.data_ptr()),
            ctypes.c_void_p(gate_up_scales.data_ptr()),
            float(gate_up_global_scale),
            ctypes.c_void_p(down_blocks.data_ptr()),
            ctypes.c_void_p(down_scales.data_ptr()),
            float(down_global_scale),
            ctypes.c_void_p(tok32.data_ptr()),
            ctypes.c_void_p(slots32.data_ptr()),
            ctypes.c_void_p(act.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            num_routes,
            hidden,
            inner,
            int(rows.stride(0)),
            int(gate_up_blocks.stride(0)),
            int(gate_up_scales.stride(0)),
            int(down_blocks.stride(0)),
            int(down_scales.stride(0)),
            dtype_code,
            ctypes.c_void_p(_current_stream_ptr(rows)),
        )
    )
    return rc == 0


def has_gdn_decode_fused() -> bool:
    """Whether the native CUDA library exposes :func:`gdn_decode_fused`."""
    lib = _load_library()
    return lib is not None and hasattr(lib, "ayaka_gdn_decode_fused")


_SINGLE_LAUNCH_GDN: bool = True


def gdn_decode_fused(
    mixed_raw: Tensor,
    z: Tensor,
    a: Tensor,
    b: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    conv1d_weight: Tensor,
    conv1d_bias: Tensor | None,
    norm_weight: Tensor,
    conv_state: Tensor,
    ssm_state: Tensor,
    state_slots: Tensor,
    out: Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
    key_head_dim: int,
    value_head_dim: int,
    conv_kernel_size: int,
    scale: float,
    norm_eps: float,
    use_qk_l2norm: bool = True,
    counters: Tensor | None = None,
) -> bool:
    """Launch the single-kernel fused Gated DeltaNet decode step on CUDA."""
    lib = _load_library()
    if lib is None or not hasattr(lib, "ayaka_gdn_decode_fused"):
        return False
    torch = require_torch(capability="ops.cuda")
    if (
        not mixed_raw.is_cuda
        or not z.is_cuda
        or not a.is_cuda
        or not b.is_cuda
        or not conv_state.is_cuda
        or not ssm_state.is_cuda
        or not state_slots.is_cuda
        or not out.is_cuda
        or ssm_state.dtype != torch.float32
        or a_log.dtype != dt_bias.dtype
        or not conv_state.is_contiguous()
        or not ssm_state.is_contiguous()
        or not out.is_contiguous()
    ):
        return False
    dtype_code = _dtype_code(mixed_raw)
    conv_state_code = _dtype_code(conv_state)
    gate_param_code = _dtype_code(a_log)
    norm_w_code = _dtype_code(norm_weight)
    if (
        dtype_code < 0
        or conv_state_code < 0
        or gate_param_code < 0
        or norm_w_code < 0
        or _dtype_code(z) != dtype_code
        or _dtype_code(a) != dtype_code
        or _dtype_code(b) != dtype_code
        or _dtype_code(conv1d_weight) != dtype_code
        or _dtype_code(out) != dtype_code
        or (conv1d_bias is not None and _dtype_code(conv1d_bias) != dtype_code)
    ):
        return False
    mr_c = mixed_raw if mixed_raw.is_contiguous() else mixed_raw.contiguous()
    z_c = z if z.is_contiguous() else z.contiguous()
    a_c = a if a.is_contiguous() else a.contiguous()
    b_c = b if b.is_contiguous() else b.contiguous()
    al_c = a_log if a_log.is_contiguous() else a_log.contiguous()
    dt_c = dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()
    cw_c = conv1d_weight if conv1d_weight.is_contiguous() else conv1d_weight.contiguous()
    cb_c = (
        None
        if conv1d_bias is None
        else (conv1d_bias if conv1d_bias.is_contiguous() else conv1d_bias.contiguous())
    )
    nw_c = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    slots_c = (
        state_slots
        if (state_slots.dtype == torch.int32 and state_slots.is_contiguous())
        else state_slots.to(torch.int32).contiguous()
    )
    batch = int(mr_c.shape[0])
    stream = _current_stream_ptr(mr_c)
    if (
        _SINGLE_LAUNCH_GDN
        and num_v_heads > num_k_heads
        and batch * num_k_heads < 32
        and hasattr(lib, "ayaka_gdn_decode_fused_ex")
    ):
        cnt = counters
        if cnt is None and batch > 0 and num_k_heads > 0:
            cnt = _decode_split_counters(mr_c, stream, batch * num_k_heads)
        cnt_ptr = ctypes.c_void_p(cnt.data_ptr()) if cnt is not None else ctypes.c_void_p(0)
        rc = int(
            lib.ayaka_gdn_decode_fused_ex(
                ctypes.c_void_p(mr_c.data_ptr()),
                ctypes.c_void_p(z_c.data_ptr()),
                ctypes.c_void_p(a_c.data_ptr()),
                ctypes.c_void_p(b_c.data_ptr()),
                ctypes.c_void_p(al_c.data_ptr()),
                ctypes.c_void_p(dt_c.data_ptr()),
                ctypes.c_void_p(cw_c.data_ptr()),
                ctypes.c_void_p(0 if cb_c is None else cb_c.data_ptr()),
                ctypes.c_void_p(nw_c.data_ptr()),
                ctypes.c_void_p(conv_state.data_ptr()),
                ctypes.c_void_p(ssm_state.data_ptr()),
                ctypes.c_void_p(slots_c.data_ptr()),
                cnt_ptr,
                ctypes.c_void_p(out.data_ptr()),
                batch,
                int(num_k_heads),
                int(num_v_heads),
                int(key_head_dim),
                int(value_head_dim),
                int(conv_kernel_size),
                ctypes.c_float(float(scale)),
                ctypes.c_float(float(norm_eps)),
                1 if use_qk_l2norm else 0,
                dtype_code,
                conv_state_code,
                gate_param_code,
                norm_w_code,
                ctypes.c_void_p(stream),
            )
        )
        return rc == 0
    rc = int(
        lib.ayaka_gdn_decode_fused(
            ctypes.c_void_p(mr_c.data_ptr()),
            ctypes.c_void_p(z_c.data_ptr()),
            ctypes.c_void_p(a_c.data_ptr()),
            ctypes.c_void_p(b_c.data_ptr()),
            ctypes.c_void_p(al_c.data_ptr()),
            ctypes.c_void_p(dt_c.data_ptr()),
            ctypes.c_void_p(cw_c.data_ptr()),
            ctypes.c_void_p(0 if cb_c is None else cb_c.data_ptr()),
            ctypes.c_void_p(nw_c.data_ptr()),
            ctypes.c_void_p(conv_state.data_ptr()),
            ctypes.c_void_p(ssm_state.data_ptr()),
            ctypes.c_void_p(slots_c.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            batch,
            int(num_k_heads),
            int(num_v_heads),
            int(key_head_dim),
            int(value_head_dim),
            int(conv_kernel_size),
            ctypes.c_float(float(scale)),
            ctypes.c_float(float(norm_eps)),
            1 if use_qk_l2norm else 0,
            dtype_code,
            conv_state_code,
            gate_param_code,
            norm_w_code,
            ctypes.c_void_p(stream),
        )
    )
    return rc == 0


def has_post_combine_rmsnorm() -> bool:
    """Whether the native CUDA library exposes :func:`post_combine_rmsnorm`."""
    lib = _load_library()
    return lib is not None and hasattr(lib, "ayaka_post_combine_rmsnorm")


def post_combine_rmsnorm(
    moe_out: Tensor,
    shared_out: Tensor | None,
    shared_gate: Tensor | None,
    residual: Tensor,
    norm_weight: Tensor,
    out_normed: Tensor,
    *,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> bool:
    """Single-pass fused ``residual += moe_out + sigmoid(shared_gate) * shared_out`` + RMSNorm."""
    lib = _load_library()
    if lib is None or not hasattr(lib, "ayaka_post_combine_rmsnorm"):
        return False
    if (
        not moe_out.is_cuda
        or not residual.is_cuda
        or not norm_weight.is_cuda
        or not out_normed.is_cuda
        or not moe_out.is_contiguous()
        or not residual.is_contiguous()
        or not norm_weight.is_contiguous()
        or not out_normed.is_contiguous()
        or moe_out.shape != residual.shape
        or out_normed.shape != residual.shape
        or residual.data_ptr() == out_normed.data_ptr()
    ):
        return False
    dtype_code = _dtype_code(moe_out)
    if (
        dtype_code < 0
        or _dtype_code(residual) != dtype_code
        or _dtype_code(norm_weight) != dtype_code
        or _dtype_code(out_normed) != dtype_code
    ):
        return False
    if shared_out is not None and (
        not shared_out.is_cuda
        or not shared_out.is_contiguous()
        or shared_out.shape != residual.shape
        or _dtype_code(shared_out) != dtype_code
    ):
        return False
    if shared_gate is not None and (
        not shared_gate.is_cuda
        or not shared_gate.is_contiguous()
        or _dtype_code(shared_gate) != dtype_code
    ):
        return False
    hidden_size = int(moe_out.shape[-1])
    num_rows = int(moe_out.numel() // hidden_size) if hidden_size > 0 else 0
    if shared_gate is not None and shared_gate.numel() != num_rows:
        return False
    rc = int(
        lib.ayaka_post_combine_rmsnorm(
            ctypes.c_void_p(moe_out.data_ptr()),
            ctypes.c_void_p(0 if shared_out is None else shared_out.data_ptr()),
            ctypes.c_void_p(0 if shared_gate is None else shared_gate.data_ptr()),
            ctypes.c_void_p(residual.data_ptr()),
            ctypes.c_void_p(norm_weight.data_ptr()),
            ctypes.c_void_p(out_normed.data_ptr()),
            num_rows,
            hidden_size,
            ctypes.c_float(float(eps)),
            ctypes.c_float(float(weight_offset)),
            dtype_code,
            ctypes.c_void_p(_current_stream_ptr(moe_out)),
        )
    )
    return rc == 0


def _tiered_output(
    name: str, value: Tensor, shape: tuple[int, ...], reference: Tensor, *, fp32: bool = True
) -> None:
    torch = require_torch(capability="ops.cuda")
    if (
        not value.is_cuda
        or value.device != reference.device
        or tuple(value.shape) != shape
        or not value.is_contiguous()
        or (fp32 and value.dtype != torch.float32)
    ):
        raise ValueError(
            f"{name} must be contiguous with shape {shape}, the expected dtype "
            "and the same CUDA device as the input"
        )
    if not fp32:
        _dtype_code(value)


def sealkv_tiered_build_group_index(
    sealed_k: Tensor,
    sealed_v: Tensor,
    signs: Tensor,
    group_block_ids: Tensor,
    dst_index_slots: Tensor,
    group_tok_counts: Tensor,
    group_dca_chunks: Tensor,
    index_entries: Tensor,
    *,
    head_dim: int,
    k_format: int,
    v_format: int,
) -> None:
    """Build packed binary-ABI SealKV Tiered group index entries directly from sealed blocks."""
    lib = _require_lib()
    torch = require_torch(capability="ops.cuda")
    if not hasattr(lib, "ayaka_sealkv_tiered_build_group_index"):
        raise BackendError("SealKV Tiered kernels require rebuilding ayaka_cuda_kernels")
    from ayaka.ops.sealkv_tiered import validate_group_index_inputs

    if not sealed_k.is_cuda or index_entries.ndim != 3:
        raise ValueError("expected a CUDA cache and [heads, slots, bytes] index")
    heads, capacity, width = index_entries.shape
    if (
        not index_entries.is_contiguous()
        or index_entries.device != sealed_k.device
        or index_entries.dtype != torch.uint8
        or heads < 1
        or capacity < 2
        or width not in (head_dim + 16, 3 * (head_dim // 2) + 32, 2 * head_dim + 32)
    ):
        raise ValueError("invalid index_entries device, dtype, stride or entry size")
    if sealed_k.ndim != 3 or signs.shape != (head_dim,):
        raise ValueError("invalid sealed cache or signs shape")
    for records, fmt in ((sealed_k, k_format), (sealed_v, v_format)):
        if (
            records.device != sealed_k.device
            or records.dtype != torch.uint8
            or records.shape != (sealed_k.shape[0], heads, sealkv_block_bytes(head_dim, fmt % 100))
        ):
            raise ValueError("invalid sealed record shape, device or dtype")
    sk = sealed_k.contiguous()
    sv = sealed_v.contiguous()
    sg = signs.to(device=sk.device, dtype=torch.float32).contiguous()
    blks = group_block_ids.to(device=sk.device).contiguous()
    slots = dst_index_slots.to(device=sk.device).contiguous()
    counts = group_tok_counts.to(device=sk.device).contiguous()
    dcas = group_dca_chunks.to(device=sk.device).contiguous()
    validate_group_index_inputs(
        blks, slots, counts, dcas, max_slots=capacity, num_blocks=sk.shape[0]
    )
    blks, slots, counts, dcas = blks.int(), slots.int(), counts.to(torch.uint16), dcas.int()
    num_groups = int(blks.shape[0])
    num_kv_heads = int(index_entries.shape[0])
    max_slots = int(index_entries.shape[1])
    entry_bytes = int(index_entries.shape[2])
    rc = int(
        lib.ayaka_sealkv_tiered_build_group_index(
            ctypes.c_void_p(sk.data_ptr()),
            ctypes.c_void_p(sv.data_ptr()),
            ctypes.c_void_p(sg.data_ptr()),
            ctypes.c_void_p(blks.data_ptr()),
            ctypes.c_void_p(slots.data_ptr()),
            ctypes.c_void_p(counts.data_ptr()),
            ctypes.c_void_p(dcas.data_ptr()),
            ctypes.c_void_p(index_entries.data_ptr()),
            num_groups,
            num_kv_heads,
            max_slots,
            int(head_dim),
            int(k_format),
            int(v_format),
            entry_bytes,
            ctypes.c_void_p(_current_stream_ptr(sk)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sealkv_tiered_build_group_index failed with status {rc}")


def sealkv_tiered_slab_decode_partial(
    q: Tensor,
    slab_k: Tensor,
    slab_v: Tensor,
    group_tok_counts: Tensor,
    signs: Tensor,
    *,
    num_kv_heads: int,
    k_format: int,
    v_format: int,
    scale: float,
    out_u: Tensor | None = None,
    out_m: Tensor | None = None,
    out_l: Tensor | None = None,
) -> PartialAttentionState:
    """Fused per-KV-head staged cold slab decode returning unnormalized FP32 ``(u, m, l)``.

    A slab with one batch entry serves every row of ``q``; ``group_tok_counts`` ``[batch, Hkv, G]``
    then chooses the groups of each row.
    """
    from ayaka.ops.sealkv_tiered import PartialAttentionState

    lib = _require_lib()
    torch = require_torch(capability="ops.cuda")
    if not hasattr(lib, "ayaka_sealkv_tiered_slab_decode_partial"):
        raise BackendError("SealKV Tiered kernels require rebuilding ayaka_cuda_kernels")
    if not q.is_cuda or q.ndim != 3 or num_kv_heads <= 0 or q.shape[1] % num_kv_heads:
        raise ValueError("expected CUDA queries [batch, heads, dim] with integral GQA ratio")
    if slab_k.ndim != 4 or signs.shape != (q.shape[-1],):
        raise ValueError("invalid slab or signs shape")
    slab_batch = int(slab_k.shape[0])
    if slab_batch not in (1, q.shape[0]):
        raise ValueError("a slab holds one batch entry per query row, or one for all of them")
    if group_tok_counts.shape != (q.shape[0], num_kv_heads, slab_k.shape[2]):
        raise ValueError("group_tok_counts must match the query rows and the slab heads and groups")
    prefix = (slab_batch, num_kv_heads, slab_k.shape[2])
    for slab, fmt in ((slab_k, k_format), (slab_v, v_format)):
        width = 8 * sealkv_block_bytes(q.shape[-1], fmt % 100)
        if slab.device != q.device or slab.dtype != torch.uint8 or slab.shape != (*prefix, width):
            raise ValueError("invalid slab shape, device or dtype")
    qc = q.contiguous()
    sk = slab_k.contiguous()
    sv = slab_v.contiguous()
    counts = group_tok_counts.to(device=qc.device, dtype=torch.int32).contiguous()
    sg = signs.to(device=qc.device, dtype=torch.float32).contiguous()
    batch, num_heads, head_dim = int(qc.shape[0]), int(qc.shape[1]), int(qc.shape[2])
    num_groups = int(sk.shape[2])
    u_t = (
        out_u
        if out_u is not None
        else torch.empty((batch, num_heads, head_dim), dtype=torch.float32, device=qc.device)
    )
    m_t = (
        out_m
        if out_m is not None
        else torch.empty((batch, num_heads), dtype=torch.float32, device=qc.device)
    )
    l_t = (
        out_l
        if out_l is not None
        else torch.empty((batch, num_heads), dtype=torch.float32, device=qc.device)
    )
    _tiered_output("out_u", u_t, (batch, num_heads, head_dim), q)
    _tiered_output("out_m", m_t, (batch, num_heads), q)
    _tiered_output("out_l", l_t, (batch, num_heads), q)
    if len({u_t.data_ptr(), m_t.data_ptr(), l_t.data_ptr()}) != 3:
        raise ValueError("partial outputs must not alias")
    rc = int(
        lib.ayaka_sealkv_tiered_slab_decode_partial(
            ctypes.c_void_p(qc.data_ptr()),
            ctypes.c_void_p(sk.data_ptr()),
            ctypes.c_void_p(sv.data_ptr()),
            ctypes.c_void_p(counts.data_ptr()),
            ctypes.c_void_p(sg.data_ptr()),
            ctypes.c_void_p(u_t.data_ptr()),
            ctypes.c_void_p(m_t.data_ptr()),
            ctypes.c_void_p(l_t.data_ptr()),
            batch,
            num_heads,
            int(num_kv_heads),
            head_dim,
            num_groups,
            slab_batch,
            _dtype_code(qc),
            int(k_format),
            int(v_format),
            float(scale),
            ctypes.c_void_p(_current_stream_ptr(qc)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sealkv_tiered_slab_decode_partial failed with status {rc}")
    return PartialAttentionState(u=u_t, m=m_t, l=l_t)


def sealkv_tiered_merge_partials(
    parts: Sequence[PartialAttentionState],
    out: Tensor,
    *,
    sinks: Tensor | None = None,
) -> Tensor:
    """Merge stacked FP32 partial triples ``(u, m, l)`` into compute-dtype ``out`` on CUDA."""
    lib = _require_lib()
    torch = require_torch(capability="ops.cuda")
    if not hasattr(lib, "ayaka_sealkv_tiered_merge_partials"):
        raise BackendError("SealKV Tiered kernels require rebuilding ayaka_cuda_kernels")
    if not parts:
        raise ValueError("sealkv_tiered_merge_partials requires at least one partial")
    shape = tuple(parts[0].u.shape)
    if len(shape) != 3:
        raise ValueError("partial numerator must have shape [batch, heads, dim]")
    _tiered_output("out", out, shape, parts[0].u, fp32=False)
    for p in parts:
        if (
            p.u.shape != shape
            or p.m.shape != shape[:2]
            or p.l.shape != shape[:2]
            or any(t.device != out.device for t in (p.u, p.m, p.l))
        ):
            raise ValueError("partial shapes and devices must agree")
    if sinks is not None and sinks.shape != (shape[1],):
        raise ValueError("sinks must contain one logit per query head")
    stacked_u = torch.stack([p.u.float() for p in parts], dim=0).contiguous()
    stacked_m = torch.stack([p.m.float() for p in parts], dim=0).contiguous()
    stacked_l = torch.stack([p.l.float() for p in parts], dim=0).contiguous()
    sinks_c = (
        sinks.to(device=out.device, dtype=torch.float32).contiguous() if sinks is not None else None
    )
    num_parts, batch, num_heads, head_dim = (
        int(stacked_u.shape[0]),
        int(stacked_u.shape[1]),
        int(stacked_u.shape[2]),
        int(stacked_u.shape[3]),
    )
    rc = int(
        lib.ayaka_sealkv_tiered_merge_partials(
            ctypes.c_void_p(stacked_u.data_ptr()),
            ctypes.c_void_p(stacked_m.data_ptr()),
            ctypes.c_void_p(stacked_l.data_ptr()),
            ctypes.c_void_p(0 if sinks_c is None else sinks_c.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            num_parts,
            batch,
            num_heads,
            head_dim,
            _dtype_code(out),
            ctypes.c_void_p(_current_stream_ptr(out)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sealkv_tiered_merge_partials failed with status {rc}")
    return out


def has_inkling_moe() -> bool:
    """Return True if native CUDA Inkling 2 NVFP4/MXFP8 MoE kernels are available."""
    lib = _load_library()
    return (
        lib is not None
        and hasattr(lib, "ayaka_nvfp4_inkling_moe")
        and hasattr(lib, "ayaka_mxfp8_inkling_moe")
    )


def has_relative_attention() -> bool:
    """Return True if native CUDA RelativeAttentionOps decode kernels are available."""
    lib = _load_library()
    return (
        lib is not None
        and hasattr(lib, "ayaka_rel_attn_window_decode")
        and hasattr(lib, "ayaka_rel_attn_paged_decode")
    )


def has_relative_window_prefill() -> bool:
    """Return True if the sliding-window prefill kernel is available."""
    lib = _load_library()
    return lib is not None and hasattr(lib, "ayaka_rel_attn_window_prefill")


#: Routes one item of the grouped kernels multiplies at once (``kItemRoutes``).
_INKLING_ITEM_ROUTES: Final = 16
#: Tokens per grouped launch: bounds its FP32 workspace ``[tokens * top_k, hidden]``.
_INKLING_GROUPED_TOKENS: Final = 256
#: Fewest routes worth grouping, whatever the number of experts; see :func:`_inkling_grouped_fits`.
_INKLING_GROUPED_ROUTES: Final = 32


def _inkling_grouped_fits(
    x: Tensor, weights: tuple[Tensor, Tensor], routes: int, inner: int
) -> bool:
    """Whether the grouped kernels take this step: BF16, SM80+, aligned rows and enough routes.

    Grouping saves reads only when experts repeat. With 128 experts and 8 routes per token on an L4
    it breaks even at 14 to 20 tokens, so a step needs one and a half routes per expert.
    """
    torch = require_torch(capability="ops.cuda")
    experts = int(weights[0].shape[0])
    return (
        routes >= max(_INKLING_GROUPED_ROUTES, experts + experts // 2)
        and x.dtype == torch.bfloat16
        and hasattr(_require_lib(), "ayaka_nvfp4_inkling_moe_grouped")
        and int(x.shape[1]) % 128 == 0
        and inner % 128 == 0
        and all(t.data_ptr() % 16 == 0 for t in (x, *weights))
        and torch.cuda.get_device_capability(x.device) >= (8, 0)
    )


def _inkling_moe_items(expert_ids: Tensor, num_experts: int) -> tuple[Tensor, Tensor, Tensor]:
    """``(sorted experts, order, item starts)`` of the routes ``expert_ids`` ``[routes]``.

    The items cut the sorted routes where the expert changes and every 16 routes of one expert.
    Their number depends on the data, so the list has the length of the worst case and the unused
    tail starts at ``routes``: the shapes are fixed and the host reads nothing.
    """
    torch = require_torch(capability="ops.cuda")
    routes = int(expert_ids.numel())
    if num_experts == 1:
        order = torch.arange(routes, dtype=torch.int32, device=expert_ids.device)
        ends = torch.full((1,), routes, dtype=torch.int32, device=expert_ids.device)
        return expert_ids, order, torch.cat((order[::_INKLING_ITEM_ROUTES], ends))
    bound = min(num_experts, routes) + routes // _INKLING_ITEM_ROUTES
    experts, order = torch.sort(expert_ids, stable=True)
    at = torch.arange(routes, dtype=torch.int64, device=expert_ids.device)
    changes = torch.ones(routes, dtype=torch.bool, device=expert_ids.device)
    changes[1:] = experts[1:] != experts[:-1]
    group_start = torch.where(changes, at, torch.zeros_like(at)).cummax(0).values
    starts = (at - group_start) % _INKLING_ITEM_ROUTES == 0
    # A position that starts no item writes to a spare entry behind the list.
    slot = torch.where(starts, starts.cumsum(0) - 1, torch.full_like(at, bound + 1))
    items = torch.full((bound + 2,), routes, dtype=torch.int32, device=expert_ids.device)
    items.scatter_(0, slot, at.to(torch.int32))
    return experts.to(torch.int32), order.to(torch.int32), items[: bound + 1]


def _inkling_moe_grouped(
    entry: str,
    x: Tensor,
    weights: Sequence[Tensor],
    expert_ids: Tensor,
    route_weights: Tensor,
    out: Tensor,
    *,
    num_experts: int,
    inner: int,
    gate_cap: float,
    up_cap: float,
) -> None:
    """Run a grouped MoE kernel over ``x`` in launches of at most 256 tokens."""
    torch = require_torch(capability="ops.cuda")
    launch = getattr(_require_lib(), entry)
    num_tokens, hidden = int(x.shape[0]), int(x.shape[1])
    top_k = int(expert_ids.shape[1])
    step = min(num_tokens, _INKLING_GROUPED_TOKENS, 65535 // top_k)
    act = torch.empty((step * top_k, inner), dtype=x.dtype, device=x.device)
    parts = torch.empty((step * top_k, hidden), dtype=torch.float32, device=x.device)
    for first in range(0, num_tokens, step):
        rows = slice(first, min(num_tokens, first + step))
        experts, order, items = _inkling_moe_items(expert_ids[rows].reshape(-1), num_experts)
        tensors = (x[rows], *weights, experts, order, items, route_weights[rows], act, parts)
        rc = int(
            launch(
                *(ctypes.c_void_p(t.data_ptr()) for t in (*tensors, out[rows])),
                rows.stop - rows.start,
                top_k,
                hidden,
                inner,
                int(items.numel()) - 1,
                float(gate_cap),
                float(up_cap),
                ctypes.c_void_p(_current_stream_ptr(x)),
            )
        )
        if rc != 0:
            raise BackendError(f"{entry} failed with status {rc}")


def inkling_slots_fit(x: Tensor, inner: int) -> bool:
    """Whether :func:`inkling_moe_slots` takes rows like ``x``: BF16, SM80+ and widths of 128."""
    torch = require_torch(capability="ops.cuda")
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and hasattr(_require_lib(), "ayaka_nvfp4_inkling_moe_slots")
        and int(x.shape[1]) % 128 == 0
        and inner % 128 == 0
        and torch.cuda.get_device_capability(x.device) >= (8, 0)
    )


def _inkling_slot_items(
    routes: Tensor, batches: Sequence[Mapping[int, Sequence[int]]], device: torch.device
) -> tuple[Tensor, Tensor, Tensor, Tensor, list[tuple[int, int]]]:
    """``(weight addresses, sorted experts, order, item starts)`` on ``device``, and the
    ``(first item, items)`` of every batch.

    The routes are sorted by the place of their expert in ``batches``, so the items of a batch are
    neighbours. One copy moves all four lists.
    """
    torch = require_torch(capability="ops.cuda")
    ranked = torch.tensor([expert for batch in batches for expert in batch])
    place = torch.zeros(int(ranked.max()) + 1, dtype=torch.int64)
    place[ranked] = torch.arange(len(ranked))
    keys = place[routes]
    order = torch.argsort(keys, stable=True)
    counts = cast("list[int]", torch.bincount(keys, minlength=len(ranked)).tolist())  # pyright: ignore[reportUnknownMemberType]
    starts: list[int] = []
    table: list[Sequence[int]] = []
    spans: list[tuple[int, int]] = []
    at, sizes = 0, iter(counts)
    for batch in batches:
        first = len(starts)
        for addresses in batch.values():
            size = next(sizes)
            items = range(at, at + size, _INKLING_ITEM_ROUTES)
            starts += items
            table += [addresses] * len(items)
            at += size
        spans.append((first, len(starts) - first))
    count, items_end = len(starts), 32 * len(starts)
    host = torch.empty(items_end + 4 * (2 * at + count + 1), dtype=torch.uint8, pin_memory=True)

    def split(memory: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        lists = memory[items_end:].view(torch.int32)
        return (
            memory[:items_end].view(torch.int64).view(count, 4),
            lists[:at],
            lists[at : 2 * at],
            lists[2 * at :],
        )

    values = (torch.tensor(table), ranked[keys[order]], order, torch.tensor([*starts, at]))
    for target, value in zip(split(host), values, strict=True):
        target.copy_(value)
    return *split(host.to(device, non_blocking=True)), spans


def inkling_moe_slots(
    x: Tensor,
    routes: Tensor,
    route_weights: Tensor,
    batches: Sequence[Mapping[int, Sequence[int]]],
    outer: Sequence[Tensor],
    *,
    inner: int,
    gate_cap: float,
    up_cap: float,
    fill: Callable[[int], None],
) -> Tensor:
    """The Inkling 2 MoE over experts that lie in the slots of a cache.

    One launch computes every expert of a batch; a last kernel adds the results in route order, so
    they do not depend on how the experts were divided.

    Args:
        x: ``[tokens, hidden]`` BF16; see :func:`inkling_slots_fit`.
        routes: ``[tokens * top_k]`` int64 expert ids in host memory.
        route_weights: ``[tokens, top_k]``.
        batches: For each batch ``{expert: device addresses of its gate_up weights and scales and
            its down weights and scales}``, aligned to 16 bytes. Every expert of ``routes`` is in
            one of them.
        outer: The FP32 ``gate_up`` amax and denominator and ``down`` amax and denominator of
            NVFP4 experts; empty for MXFP8.
        inner: Width of an expert.
        gate_cap: Soft cap of the gate.
        up_cap: Soft cap of the up projection.
        fill: Called with the index of a batch before its launch, to copy what is missing.
    """
    torch = require_torch(capability="ops.cuda")
    entry = "ayaka_nvfp4_inkling_moe_slots" if outer else "ayaka_mxfp8_inkling_moe_slots"
    launch = getattr(_require_lib(), entry)
    (tokens, hidden), top_k = (int(d) for d in x.shape), int(route_weights.shape[1])
    if len(routes) != tokens * top_k or len(outer) not in (0, 4):
        raise BackendError(f"{entry}: the arguments do not fit together")
    x, factors = x.contiguous(), route_weights.float().contiguous()
    outer = [t.float().contiguous() for t in outer]
    table, experts, order, starts, spans = _inkling_slot_items(routes, batches, x.device)
    act = torch.empty((tokens * top_k, inner), dtype=x.dtype, device=x.device)
    parts = torch.empty((tokens * top_k, hidden), dtype=torch.float32, device=x.device)
    out = torch.empty_like(x)
    for index, (first, count) in enumerate(spans):
        fill(index)
        last = index == len(spans) - 1
        tensors = (x, table[first:], *outer, experts, order, starts[first:], factors, act, parts)
        rc = int(
            launch(
                *(ctypes.c_void_p(t.data_ptr()) for t in tensors),
                ctypes.c_void_p(out.data_ptr()) if last else None,
                tokens,
                top_k,
                hidden,
                inner,
                count,
                float(gate_cap),
                float(up_cap),
                ctypes.c_void_p(_current_stream_ptr(x)),
            )
        )
        if rc != 0:
            raise BackendError(f"{entry} failed with status {rc}")
    return out


def _validate_inkling_moe_common(
    x: Tensor,
    expert_ids: Tensor,
    route_weights: Tensor,
    out: Tensor | None,
    *,
    align: int,
    name: str,
) -> tuple[int, int, int]:
    """Validate activation, routing, and optional output buffer for Inkling MoE kernels."""
    torch = require_torch(capability="ops.cuda")
    if not x.is_cuda:
        raise ValueError(f"{name}: x must be a CUDA tensor, got device={x.device}")
    if x.ndim != 2:
        raise ValueError(f"{name}: x must be 2D [num_tokens, hidden], got {list(x.shape)}")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"{name}: unsupported x dtype {x.dtype}")
    num_tokens, hidden = int(x.shape[0]), int(x.shape[1])
    if hidden <= 0 or hidden % align != 0:
        raise ValueError(f"{name}: hidden={hidden} must be positive and divisible by {align}")
    if expert_ids.ndim != 2 or not expert_ids.is_cuda or expert_ids.device != x.device:
        raise ValueError(f"{name}: expert_ids must be a 2D CUDA tensor on {x.device}")
    if int(expert_ids.shape[0]) != num_tokens or int(expert_ids.shape[1]) <= 0:
        raise ValueError(
            f"{name}: expert_ids shape {list(expert_ids.shape)} must be [{num_tokens}, top_k>0]"
        )
    top_k = int(expert_ids.shape[1])
    if route_weights.ndim != 2 or not route_weights.is_cuda or route_weights.device != x.device:
        raise ValueError(f"{name}: route_weights must be a 2D CUDA tensor on {x.device}")
    if tuple(int(d) for d in route_weights.shape) != (num_tokens, top_k):
        raise ValueError(
            f"{name}: route_weights shape {list(route_weights.shape)} != [{num_tokens}, {top_k}]"
        )
    if out is not None:
        if not out.is_cuda or out.device != x.device:
            raise ValueError(f"{name}: out must be on {x.device}, got {out.device}")
        if out.dtype != x.dtype:
            raise ValueError(f"{name}: out dtype {out.dtype} must match x dtype {x.dtype}")
        if tuple(int(d) for d in out.shape) != (num_tokens, hidden):
            raise ValueError(
                f"{name}: out shape {list(out.shape)} must match [{num_tokens}, {hidden}]"
            )
    return num_tokens, hidden, top_k


def nvfp4_inkling_moe(
    x: Tensor,
    gu_blocks: Tensor,
    gu_scales: Tensor,
    gu_amax: Tensor,
    gu_denom: Tensor,
    dn_blocks: Tensor,
    dn_scales: Tensor,
    dn_amax: Tensor,
    dn_denom: Tensor,
    expert_ids: Tensor,
    route_weights: Tensor,
    *,
    gate_cap: float,
    up_cap: float,
    out: Tensor | None = None,
) -> Tensor:
    """Fused CUDA NVFP4 Inkling 2 indexed MoE (interleaved softcap SwiGLU + weighted down)."""
    lib = _require_lib()
    torch = require_torch(capability="ops.cuda")
    if not hasattr(lib, "ayaka_nvfp4_inkling_moe"):
        raise BackendError("ayaka_nvfp4_inkling_moe requires rebuilding ayaka_cuda_kernels")
    num_tokens, hidden, top_k = _validate_inkling_moe_common(
        x, expert_ids, route_weights, out, align=16, name="nvfp4_inkling_moe"
    )
    if gu_blocks.ndim != 3 or not gu_blocks.is_cuda or gu_blocks.device != x.device:
        raise ValueError(f"nvfp4_inkling_moe: gu_blocks must be 3D CUDA tensor on {x.device}")
    if gu_blocks.dtype != torch.uint8:
        raise ValueError(f"nvfp4_inkling_moe: gu_blocks must be uint8, got {gu_blocks.dtype}")
    num_experts, gu_rows, gu_k_bytes = (int(d) for d in gu_blocks.shape)
    if num_experts <= 0 or gu_rows <= 0 or gu_rows % 2 != 0 or gu_k_bytes != hidden // 2:
        raise ValueError(
            f"nvfp4_inkling_moe: invalid gu_blocks shape {list(gu_blocks.shape)} "
            f"for hidden={hidden}"
        )
    inner = gu_rows // 2
    if inner % 16 != 0:
        raise ValueError(f"nvfp4_inkling_moe: inner={inner} must be divisible by 16")
    for label, tensor, expected_shape, allowed_dtypes in (
        (
            "gu_scales",
            gu_scales,
            (num_experts, gu_rows, hidden // 16),
            (torch.uint8, torch.float8_e4m3fn),
        ),
        ("gu_amax", gu_amax, (num_experts,), (torch.float32, torch.bfloat16, torch.float16)),
        ("gu_denom", gu_denom, (1,), (torch.float32, torch.bfloat16, torch.float16)),
        ("dn_blocks", dn_blocks, (num_experts, hidden, inner // 2), (torch.uint8,)),
        (
            "dn_scales",
            dn_scales,
            (num_experts, hidden, inner // 16),
            (torch.uint8, torch.float8_e4m3fn),
        ),
        ("dn_amax", dn_amax, (num_experts,), (torch.float32, torch.bfloat16, torch.float16)),
        ("dn_denom", dn_denom, (1,), (torch.float32, torch.bfloat16, torch.float16)),
    ):
        if not tensor.is_cuda or tensor.device != x.device:
            raise ValueError(f"nvfp4_inkling_moe: {label} must be on {x.device}")
        if tuple(int(d) for d in tensor.shape) != expected_shape:
            raise ValueError(
                f"nvfp4_inkling_moe: {label} shape {list(tensor.shape)} != {list(expected_shape)}"
            )
        if tensor.dtype not in allowed_dtypes:
            raise ValueError(
                f"nvfp4_inkling_moe: {label} dtype {tensor.dtype} not in {allowed_dtypes}"
            )
    xc = x.contiguous()
    out_t = (
        out
        if out is not None and out.is_contiguous()
        else torch.empty((num_tokens, hidden), dtype=xc.dtype, device=xc.device)
    )
    if num_tokens == 0:
        if out is not None and out is not out_t:
            out.copy_(out_t)
            return out
        return out_t
    gu_b = gu_blocks.contiguous()
    gu_s = gu_scales.view(torch.uint8).contiguous()
    gu_a = gu_amax.float().contiguous()
    gu_d = gu_denom.float().contiguous()
    dn_b = dn_blocks.contiguous()
    dn_s = dn_scales.view(torch.uint8).contiguous()
    dn_a = dn_amax.float().contiguous()
    dn_d = dn_denom.float().contiguous()
    ids_i32 = expert_ids.to(dtype=torch.int32).contiguous()
    rw_f32 = route_weights.to(dtype=torch.float32).contiguous()
    if _inkling_grouped_fits(xc, (gu_b, dn_b), num_tokens * top_k, inner):
        _inkling_moe_grouped(
            "ayaka_nvfp4_inkling_moe_grouped",
            xc,
            (gu_b, gu_s, gu_a, gu_d, dn_b, dn_s, dn_a, dn_d),
            ids_i32,
            rw_f32,
            out_t,
            num_experts=int(gu_b.shape[0]),
            inner=inner,
            gate_cap=gate_cap,
            up_cap=up_cap,
        )
        if out is not None and out is not out_t:
            out.copy_(out_t)
            return out
        return out_t
    act_buf = torch.empty((num_tokens * top_k, inner), dtype=xc.dtype, device=xc.device)
    rc = int(
        lib.ayaka_nvfp4_inkling_moe(
            ctypes.c_void_p(xc.data_ptr()),
            ctypes.c_void_p(gu_b.data_ptr()),
            ctypes.c_void_p(gu_s.data_ptr()),
            ctypes.c_void_p(gu_a.data_ptr()),
            ctypes.c_void_p(gu_d.data_ptr()),
            ctypes.c_void_p(dn_b.data_ptr()),
            ctypes.c_void_p(dn_s.data_ptr()),
            ctypes.c_void_p(dn_a.data_ptr()),
            ctypes.c_void_p(dn_d.data_ptr()),
            ctypes.c_void_p(ids_i32.data_ptr()),
            ctypes.c_void_p(rw_f32.data_ptr()),
            ctypes.c_void_p(act_buf.data_ptr()),
            ctypes.c_void_p(out_t.data_ptr()),
            num_tokens,
            top_k,
            hidden,
            inner,
            float(gate_cap),
            float(up_cap),
            _dtype_code(xc),
            ctypes.c_void_p(_current_stream_ptr(xc)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_nvfp4_inkling_moe failed with status {rc}")
    if out is not None and out is not out_t:
        out.copy_(out_t)
        return out
    return out_t


def mxfp8_inkling_moe(
    x: Tensor,
    gu_weights: Tensor,
    gu_scales: Tensor,
    dn_weights: Tensor,
    dn_scales: Tensor,
    expert_ids: Tensor,
    route_weights: Tensor,
    *,
    gate_cap: float,
    up_cap: float,
    out: Tensor | None = None,
) -> Tensor:
    """Fused CUDA MXFP8 Inkling 2 indexed MoE (interleaved softcap SwiGLU + weighted down)."""
    lib = _require_lib()
    torch = require_torch(capability="ops.cuda")
    if not hasattr(lib, "ayaka_mxfp8_inkling_moe"):
        raise BackendError("ayaka_mxfp8_inkling_moe requires rebuilding ayaka_cuda_kernels")
    num_tokens, hidden, top_k = _validate_inkling_moe_common(
        x, expert_ids, route_weights, out, align=32, name="mxfp8_inkling_moe"
    )
    if gu_weights.ndim != 3 or not gu_weights.is_cuda or gu_weights.device != x.device:
        raise ValueError(f"mxfp8_inkling_moe: gu_weights must be 3D CUDA tensor on {x.device}")
    if gu_weights.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError(
            f"mxfp8_inkling_moe: gu_weights must be uint8 or float8_e4m3fn, got {gu_weights.dtype}"
        )
    num_experts, gu_rows, gu_k = (int(d) for d in gu_weights.shape)
    if num_experts <= 0 or gu_rows <= 0 or gu_rows % 2 != 0 or gu_k != hidden:
        raise ValueError(
            f"mxfp8_inkling_moe: invalid gu_weights shape {list(gu_weights.shape)} "
            f"for hidden={hidden}"
        )
    inner = gu_rows // 2
    if inner % 32 != 0:
        raise ValueError(f"mxfp8_inkling_moe: inner={inner} must be divisible by 32")
    for label, tensor, expected_shape, allowed_dtypes in (
        ("gu_scales", gu_scales, (num_experts, gu_rows, hidden // 32), (torch.uint8,)),
        (
            "dn_weights",
            dn_weights,
            (num_experts, hidden, inner),
            (torch.uint8, torch.float8_e4m3fn),
        ),
        ("dn_scales", dn_scales, (num_experts, hidden, inner // 32), (torch.uint8,)),
    ):
        if not tensor.is_cuda or tensor.device != x.device:
            raise ValueError(f"mxfp8_inkling_moe: {label} must be on {x.device}")
        if tuple(int(d) for d in tensor.shape) != expected_shape:
            raise ValueError(
                f"mxfp8_inkling_moe: {label} shape {list(tensor.shape)} != {list(expected_shape)}"
            )
        if tensor.dtype not in allowed_dtypes:
            raise ValueError(
                f"mxfp8_inkling_moe: {label} dtype {tensor.dtype} not in {allowed_dtypes}"
            )
    xc = x.contiguous()
    out_t = (
        out
        if out is not None and out.is_contiguous()
        else torch.empty((num_tokens, hidden), dtype=xc.dtype, device=xc.device)
    )
    if num_tokens == 0:
        if out is not None and out is not out_t:
            out.copy_(out_t)
            return out
        return out_t
    gu_w = gu_weights.view(torch.uint8).contiguous()
    gu_s = gu_scales.contiguous()
    dn_w = dn_weights.view(torch.uint8).contiguous()
    dn_s = dn_scales.contiguous()
    ids_i32 = expert_ids.to(dtype=torch.int32).contiguous()
    rw_f32 = route_weights.to(dtype=torch.float32).contiguous()
    if _inkling_grouped_fits(xc, (gu_w, dn_w), num_tokens * top_k, inner):
        _inkling_moe_grouped(
            "ayaka_mxfp8_inkling_moe_grouped",
            xc,
            (gu_w, gu_s, dn_w, dn_s),
            ids_i32,
            rw_f32,
            out_t,
            num_experts=int(gu_w.shape[0]),
            inner=inner,
            gate_cap=gate_cap,
            up_cap=up_cap,
        )
        if out is not None and out is not out_t:
            out.copy_(out_t)
            return out
        return out_t
    act_buf = torch.empty((num_tokens * top_k, inner), dtype=xc.dtype, device=xc.device)
    rc = int(
        lib.ayaka_mxfp8_inkling_moe(
            ctypes.c_void_p(xc.data_ptr()),
            ctypes.c_void_p(gu_w.data_ptr()),
            ctypes.c_void_p(gu_s.data_ptr()),
            ctypes.c_void_p(dn_w.data_ptr()),
            ctypes.c_void_p(dn_s.data_ptr()),
            ctypes.c_void_p(ids_i32.data_ptr()),
            ctypes.c_void_p(rw_f32.data_ptr()),
            ctypes.c_void_p(act_buf.data_ptr()),
            ctypes.c_void_p(out_t.data_ptr()),
            num_tokens,
            top_k,
            hidden,
            inner,
            float(gate_cap),
            float(up_cap),
            _dtype_code(xc),
            ctypes.c_void_p(_current_stream_ptr(xc)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_mxfp8_inkling_moe failed with status {rc}")
    if out is not None and out is not out_t:
        out.copy_(out_t)
        return out
    return out_t


def rel_attn_window_decode(
    q: Tensor,
    kv: Tensor,
    bias: Tensor,
    sinks: Tensor,
    ring: Tensor,
    slots: Tensor,
    positions: Tensor,
    out: Tensor,
    *,
    scale: float,
) -> None:
    """Native CUDA decode step for sliding-window relative attention.

    ``bias`` has one column per visible distance. A ring with more entries than that keeps draft
    rows, and several rows of a step may then share a slot.
    """
    lib = _require_lib()
    torch = require_torch(capability="ops.cuda")
    spare = int(ring.shape[2]) != int(bias.shape[2])
    name = "ayaka_rel_attn_ring_decode" if spare else "ayaka_rel_attn_window_decode"
    if not hasattr(lib, name):
        raise BackendError(f"{name} requires rebuilding ayaka_cuda_kernels")
    if not ring.is_contiguous():
        raise BackendError("rel_attn_window_decode requires contiguous ring buffer")
    qc = q.contiguous()
    kvc = kv.contiguous()
    bias_c = bias.to(dtype=torch.float32).contiguous()
    sinks_c = sinks.to(dtype=torch.float32).contiguous()
    slots_i32 = slots.to(dtype=torch.int32).contiguous()
    pos_i32 = positions.to(dtype=torch.int32).contiguous()
    out_t = out if out.is_contiguous() else torch.empty_like(qc)
    batch, num_heads, head_dim = int(qc.shape[0]), int(qc.shape[1]), int(qc.shape[2])
    num_kv_heads = int(ring.shape[1]) // 2
    window = int(ring.shape[2])
    rc = int(
        getattr(lib, name)(
            ctypes.c_void_p(qc.data_ptr()),
            ctypes.c_void_p(kvc.data_ptr()),
            ctypes.c_void_p(bias_c.data_ptr()),
            ctypes.c_void_p(sinks_c.data_ptr()),
            ctypes.c_void_p(ring.data_ptr()),
            ctypes.c_void_p(slots_i32.data_ptr()),
            ctypes.c_void_p(pos_i32.data_ptr()),
            ctypes.c_void_p(out_t.data_ptr()),
            batch,
            num_heads,
            num_kv_heads,
            window,
            *((int(bias.shape[2]),) if spare else ()),
            head_dim,
            _dtype_code(qc),
            float(scale),
            ctypes.c_void_p(_current_stream_ptr(qc)),
        )
    )
    if rc != 0:
        raise BackendError(f"{name} failed with status {rc}")
    if out_t is not out:
        out.copy_(out_t)


def rel_attn_window_prefill(
    q: Tensor,
    kv: Tensor,
    bias: Tensor,
    sinks: Tensor,
    ring: Tensor,
    out: Tensor,
    *,
    slot: int,
    start: int,
    scale: float,
) -> None:
    """Attend from consecutive rows of one request, from position ``start``, then store them.

    ``bias`` is FP32 ``[rows, heads, distances]`` and ``sinks`` FP32 ``[rows, heads]``. ``q``,
    ``kv``, ``ring`` and ``out`` are as in ``RelativeAttentionOps.attend_window``.
    """
    lib = _require_lib()
    torch = require_torch(capability="ops.cuda")
    name = "ayaka_rel_attn_window_prefill"
    if not hasattr(lib, name):
        raise BackendError(f"{name} requires rebuilding ayaka_cuda_kernels")
    rows, heads, head_dim = (int(d) for d in q.shape)
    _, both, entries, _ = (int(d) for d in ring.shape)
    tensors = (q, kv, bias, sinks, ring, out)
    if (
        not 0 <= slot < int(ring.shape[0])
        or tuple(kv.shape) != (rows, both, head_dim)
        or tuple(sinks.shape) != (rows, heads)
        or tuple(bias.shape[:2]) != (rows, heads)
        or out.shape != q.shape
        or bias.dtype != torch.float32
        or sinks.dtype != torch.float32
        or any(t.dtype != q.dtype for t in (kv, ring, out))
        or not all(t.is_cuda and t.is_contiguous() for t in tensors)
    ):
        raise BackendError(f"{name}: the arguments do not fit together")
    rc = int(
        getattr(lib, name)(
            *(ctypes.c_void_p(t.data_ptr()) for t in tensors),
            slot,
            rows,
            start,
            heads,
            both // 2,
            entries,
            int(bias.shape[2]),
            head_dim,
            _dtype_code(q),
            float(scale),
            ctypes.c_void_p(_current_stream_ptr(q)),
        )
    )
    if rc != 0:
        raise BackendError(f"{name} failed with status {rc}")


def rel_attn_paged_decode(
    q: Tensor,
    bias: Tensor,
    sinks: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    kv_lengths: Tensor,
    out: Tensor,
    *,
    num_kv_heads: int,
    block_size: int,
    layout: KVLayoutKind,
    is_fp8_cache: bool,
    scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> None:
    """Native CUDA decode step for full causal paged relative attention."""
    lib = _require_lib()
    torch = require_torch(capability="ops.cuda")
    if not hasattr(lib, "ayaka_rel_attn_paged_decode"):
        raise BackendError("ayaka_rel_attn_paged_decode requires rebuilding ayaka_cuda_kernels")
    qc = q.contiguous()
    bias_c = bias.to(dtype=torch.float32).contiguous()
    sinks_c = sinks.to(dtype=torch.float32).contiguous()
    kc = k_cache.contiguous()
    vc = v_cache.contiguous()
    bt = block_table.to(dtype=torch.int32).contiguous()
    lens = kv_lengths.to(dtype=torch.int32).contiguous()
    out_t = out if out.is_contiguous() else torch.empty_like(qc)
    batch, num_heads, head_dim = int(qc.shape[0]), int(qc.shape[1]), int(qc.shape[2])
    max_blocks = int(bt.shape[1])
    extent = int(bias_c.shape[2])
    layout_code = _LAYOUT_NHD if layout is KVLayoutKind.NHD else _LAYOUT_HND
    # Static graph-safe Split-KV selection targeting ~256 blocks across GPU SMs.
    if max_blocks >= 8 and batch > 0 and num_heads > 0:
        num_splits = min(32, max(1, min(max_blocks, 256 // max(1, batch * num_heads))))
    else:
        num_splits = 1
    if num_splits > 1:
        po = torch.empty(
            (batch, num_heads, num_splits, head_dim), dtype=torch.float32, device=qc.device
        )
        pm = torch.empty((batch, num_heads, num_splits), dtype=torch.float32, device=qc.device)
        pl = torch.empty((batch, num_heads, num_splits), dtype=torch.float32, device=qc.device)
        po_ptr, pm_ptr, pl_ptr = po.data_ptr(), pm.data_ptr(), pl.data_ptr()
    else:
        po_ptr = pm_ptr = pl_ptr = 0
    rc = int(
        lib.ayaka_rel_attn_paged_decode(
            ctypes.c_void_p(qc.data_ptr()),
            ctypes.c_void_p(0 if extent == 0 else bias_c.data_ptr()),
            ctypes.c_void_p(sinks_c.data_ptr()),
            ctypes.c_void_p(kc.data_ptr()),
            ctypes.c_void_p(vc.data_ptr()),
            ctypes.c_void_p(bt.data_ptr()),
            ctypes.c_void_p(lens.data_ptr()),
            ctypes.c_void_p(po_ptr),
            ctypes.c_void_p(pm_ptr),
            ctypes.c_void_p(pl_ptr),
            ctypes.c_void_p(out_t.data_ptr()),
            batch,
            num_heads,
            int(num_kv_heads),
            head_dim,
            int(block_size),
            max_blocks,
            num_splits,
            extent,
            layout_code,
            _dtype_code(qc),
            1 if is_fp8_cache else 0,
            float(scale),
            float(k_scale),
            float(v_scale),
            ctypes.c_void_p(_current_stream_ptr(qc)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_rel_attn_paged_decode failed with status {rc}")
    if out_t is not out:
        out.copy_(out_t)


#: Most blocks :func:`inkling_residual_attention` mixes (``AYAKA_INKLING_MAX_BLOCKS``).
INKLING_MAX_BLOCKS: Final[int] = 16
#: Numbers of queries it has a kernel for.
_INKLING_QUERIES: Final = (1, 3, 4)
#: Numbers of taps :func:`inkling_short_conv` has a kernel for.
INKLING_TAPS: Final = (2, 3, 4, 5)


def has_inkling_layer_ops() -> bool:
    """Return True if the fused small operations of an Inkling 2 layer are available."""
    lib = _load_library()
    return lib is not None and hasattr(lib, "ayaka_inkling_residual_attention")


def _inkling_pointer(
    op: str, name: str, tensor: Tensor, shape: tuple[int, ...], *dtypes: torch.dtype
) -> ctypes.c_void_p:
    """The address of a contiguous CUDA tensor of ``shape`` and one of ``dtypes``."""
    if (
        tuple(tensor.shape) != shape
        or tensor.dtype not in dtypes
        or not tensor.is_cuda
        or not tensor.is_contiguous()
    ):
        raise BackendError(
            f"{op}: {name} must be a contiguous CUDA tensor {list(shape)} of "
            f"{' or '.join(map(str, dtypes))}, got {list(tensor.shape)} {tensor.dtype} "
            f"on {tensor.device}",
            context={"op": op, "argument": name},
        )
    return ctypes.c_void_p(tensor.data_ptr())


def _inkling_launch(op: str, like: Tensor, *arguments: object) -> None:
    lib = _require_lib()
    if not hasattr(lib, op):
        raise BackendError(f"{op} requires rebuilding ayaka_cuda_kernels")
    rc = int(getattr(lib, op)(*arguments, ctypes.c_void_p(_current_stream_ptr(like))))
    if rc != 0:
        raise BackendError(f"{op} failed with status {rc}")


def inkling_residual_attention(query: Tensor, blocks: Sequence[Tensor], *, eps: float) -> Tensor:
    """``[Q, N, H]`` FP32: per query, the softmax-weighted sum of the RMS-normalized ``blocks``.

    ``query`` is ``[Q, H]`` FP32 with one, three or four rows; each block ``[N, H]`` BF16 or FP32.
    """
    torch = require_torch(capability="ops.cuda")
    op = "ayaka_inkling_residual_attention"
    count, hidden = int(query.shape[0]), int(query.shape[1])
    if count not in _INKLING_QUERIES or not 0 < len(blocks) <= INKLING_MAX_BLOCKS:
        raise BackendError(f"{op}: no kernel for {count} queries over {len(blocks)} blocks")
    rows = int(blocks[0].shape[0])
    pointers = (ctypes.c_void_p * len(blocks))(
        *(
            _inkling_pointer(op, "blocks", b, (rows, hidden), torch.bfloat16, torch.float32)
            for b in blocks
        )
    )
    dtypes = (ctypes.c_int32 * len(blocks))(*(_dtype_code(b) for b in blocks))
    out = torch.empty((count, rows, hidden), dtype=torch.float32, device=query.device)
    if rows:
        _inkling_launch(
            op,
            query,
            ctypes.cast(pointers, ctypes.c_void_p),
            ctypes.cast(dtypes, ctypes.c_void_p),
            _inkling_pointer(op, "query", query, (count, hidden), torch.float32),
            ctypes.c_void_p(out.data_ptr()),
            len(blocks),
            count,
            rows,
            hidden,
            eps,
        )
    return out


def inkling_rms_norm(
    x: Tensor,
    second: Tensor | None = None,
    *,
    gain: Tensor | None = None,
    eps: float,
    dtype: torch.dtype,
) -> Tensor:
    """``x`` ``[N, H]`` RMS-normalized in FP32, times ``gain`` ``[H]``, rounded to ``dtype``.

    With ``second``, the result is ``[N, 2 * H]``: both, side by side.
    """
    torch = require_torch(capability="ops.cuda")
    op = "ayaka_inkling_rms_norm"
    rows, hidden = int(x.shape[0]), int(x.shape[1])
    held = (torch.bfloat16, torch.float32)
    parts = 1 if second is None else 2
    out = torch.empty((rows, parts * hidden), dtype=dtype, device=x.device)
    if rows:
        _inkling_launch(
            op,
            x,
            _inkling_pointer(op, "x", x, (rows, hidden), *held),
            None
            if second is None
            else _inkling_pointer(op, "second", second, (rows, hidden), *held),
            None if gain is None else _inkling_pointer(op, "gain", gain, (hidden,), dtype),
            ctypes.c_void_p(out.data_ptr()),
            rows,
            hidden,
            eps,
            _dtype_code(x),
            _dtype_code(x if second is None else second),
            _dtype_code(out),
        )
    return out


def inkling_gate_merge(
    low: Tensor, forget: Tensor, gain: Tensor, x: Tensor, message: Tensor
) -> Tensor:
    """``(1 - tanh(forget @ low)) * x + tanh(gain @ low) * message``, FP32 ``[N, H]``.

    ``low`` is ``[N, R]``; ``forget`` and ``gain`` ``[H, R]``; ``x`` and ``message`` FP32.
    """
    torch = require_torch(capability="ops.cuda")
    op = "ayaka_inkling_gate_merge"
    (rows, hidden), rank = (int(d) for d in x.shape), int(low.shape[1])
    out = torch.empty_like(x)
    if rows:
        _inkling_launch(
            op,
            x,
            _inkling_pointer(op, "low", low, (rows, rank), low.dtype),
            _inkling_pointer(op, "forget", forget, (hidden, rank), low.dtype),
            _inkling_pointer(op, "gain", gain, (hidden, rank), low.dtype),
            _inkling_pointer(op, "x", x, (rows, hidden), torch.float32),
            _inkling_pointer(op, "message", message, (rows, hidden), torch.float32),
            ctypes.c_void_p(out.data_ptr()),
            rows,
            hidden,
            rank,
            _dtype_code(low),
        )
    return out


def inkling_short_conv(
    x: Tensor,
    taps: Tensor,
    dynamic_taps: Tensor | None,
    state: Tensor,
    slots: Tensor,
    row_bounds: Tensor | None,
    *,
    first_channel: int,
    heads: int,
    num_taps: int,
    factor: float,
) -> Tensor:
    """``factor * (convolution + x)`` of ``x`` ``[N, C]``, and move ``state`` on by its rows.

    Args:
        x: The inputs, in the compute dtype.
        taps: ``[C, K]``, oldest first; with ``dynamic_taps`` ``[K, C]``, the current token first.
        dynamic_taps: ``[N, heads * K]``, the current token first, or ``None``.
        state: ``[slots, channels, K - 1]``, of which the convolution owns ``C`` channels.
        slots: ``[B]`` int32 state slot of each request.
        row_bounds: ``[B + 1]`` int32 first row of each request, or ``None`` for one row each.
        first_channel: Where its channels start in ``state``.
        heads: Heads of the dynamic form.
        num_taps: ``K``, 2 to 5.
        factor: What the sum is multiplied by.
    """
    torch = require_torch(capability="ops.cuda")
    op = "ayaka_inkling_short_conv"
    rows, channels = int(x.shape[0]), int(x.shape[1])
    if num_taps not in INKLING_TAPS:
        raise BackendError(f"{op}: no kernel for {num_taps} taps")
    requests = int(slots.shape[0])
    if row_bounds is None and requests != rows:
        raise BackendError(f"{op}: {rows} rows need as many slots, got {requests}")
    layout = (channels, num_taps) if dynamic_taps is None else (num_taps, channels)
    out = torch.empty_like(x)
    if rows:
        _inkling_launch(
            op,
            x,
            _inkling_pointer(op, "x", x, (rows, channels), x.dtype),
            _inkling_pointer(op, "taps", taps, layout, x.dtype),
            None
            if dynamic_taps is None
            else _inkling_pointer(
                op, "dynamic_taps", dynamic_taps, (rows, heads * num_taps), x.dtype
            ),
            _inkling_pointer(
                op, "state", state, (*map(int, state.shape[:2]), num_taps - 1), x.dtype
            ),
            _inkling_pointer(op, "slots", slots, (requests,), torch.int32),
            None
            if row_bounds is None
            else _inkling_pointer(op, "row_bounds", row_bounds, (requests + 1,), torch.int32),
            ctypes.c_void_p(out.data_ptr()),
            requests,
            channels,
            int(state.shape[1]),
            first_channel,
            heads,
            num_taps,
            factor,
            _dtype_code(x),
        )
    return out


def inkling_head_vectors(
    x: Tensor,
    *,
    gain: Tensor | None = None,
    clip: float | None = None,
    eps: float = 0.0,
    positions: Tensor | None = None,
    growth: tuple[float, float] = (1.0, 0.0),
) -> Tensor:
    """``[N, heads, D]`` vectors, clipped or normalized, and rounded.

    Args:
        x: The vectors, in the compute dtype.
        gain: ``[heads, D]`` factors, or ``None``.
        clip: Scale longer vectors down to this L2 norm; ``None`` divides by the RMS instead.
        eps: Epsilon of the RMS norm.
        positions: ``[N]`` int64: the rounded vectors grow with the logarithm of the position.
        growth: ``(floor, alpha)`` of ``1 + alpha * log(max((position + 1) / floor, 1))``.
    """
    torch = require_torch(capability="ops.cuda")
    op = "ayaka_inkling_head_vectors"
    rows, heads, dim = (int(d) for d in x.shape)
    out = torch.empty_like(x)
    if rows:
        _inkling_launch(
            op,
            x,
            _inkling_pointer(op, "x", x, (rows, heads, dim), x.dtype),
            None if gain is None else _inkling_pointer(op, "gain", gain, (heads, dim), x.dtype),
            None
            if positions is None
            else _inkling_pointer(op, "positions", positions, (rows,), torch.int64),
            ctypes.c_void_p(out.data_ptr()),
            rows,
            heads,
            dim,
            int(clip is not None),
            eps if clip is None else clip,
            *growth,
            _dtype_code(x),
        )
    return out


def inkling_sigmoid_product(a: Tensor, b: Tensor) -> Tensor:
    """``a * sigmoid(b)`` in FP32, rounded to the dtype both have."""
    torch = require_torch(capability="ops.cuda")
    op = "ayaka_inkling_sigmoid_product"
    out = torch.empty_like(a)
    if a.numel():
        shape = tuple(int(d) for d in a.shape)
        _inkling_launch(
            op,
            a,
            _inkling_pointer(op, "a", a, shape, a.dtype),
            _inkling_pointer(op, "b", b, shape, a.dtype),
            ctypes.c_void_p(out.data_ptr()),
            int(a.numel()),
            _dtype_code(a),
        )
    return out
