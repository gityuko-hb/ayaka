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
from typing import TYPE_CHECKING, Final

from ayaka.core.errors import BackendError
from ayaka.core.types import KVLayoutKind
from ayaka.utils.torch_utils import require_torch

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

__all__ = [
    "abi_version",
    "alloc_pinned_host",
    "batch_copy_slabs",
    "build_decode_metadata_gpu",
    "fp8_host_decode",
    "fp8_host_encode",
    "free_pinned_host",
    "fused_add_rms_norm",
    "fused_argmax",
    "fused_gated_rms_norm",
    "fused_gdn_gate",
    "fused_moe_route",
    "fused_moe_weighted_sum",
    "fused_qkv_qknorm_rope_store",
    "fused_rms_norm",
    "fused_silu_and_mul",
    "gdn_commit_factors",
    "gdn_verify_factor",
    "is_available",
    "lut3_linear",
    "paged_decode_splitkv",
    "paged_pool_assign_and_copy",
    "paged_pool_clear",
    "paged_pool_create",
    "paged_pool_destroy",
    "paged_pool_get_counters",
    "paged_pool_pull_state",
    "paged_pool_push_state",
    "paged_ragged_attention",
    "reshape_and_cache",
    "sealkv_block_bytes",
    "sealkv_paged_decode_splitkv",
    "sealkv_paged_ragged_attention",
    "sealkv_rdma_pack_blocks",
    "sealkv_rdma_unpack_blocks",
    "sealkv_seal_blocks",
    "sealkv_unseal_blocks",
    "set_l2_persist_window",
    "sphere_topk_cofetch",
    "symm_allreduce_1shot",
    "wht_int4_decode",
    "wht_int4_encode",
]

_DTYPE_BF16: Final[int] = 0
_DTYPE_FP16: Final[int] = 1
_DTYPE_FP32: Final[int] = 2

_LAYOUT_NHD: Final[int] = 0
_LAYOUT_HND: Final[int] = 1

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

    if hasattr(lib, "ayaka_set_l2_persist_window"):
        lib.ayaka_set_l2_persist_window.argtypes = [c_vp, ctypes.c_uint64, c_f32, c_vp]
        lib.ayaka_set_l2_persist_window.restype = c_i32
        lib.ayaka_reset_l2_persist_window.argtypes = [c_vp]
        lib.ayaka_reset_l2_persist_window.restype = c_i32

    if hasattr(lib, "ayaka_alloc_pinned_host"):
        lib.ayaka_alloc_pinned_host.argtypes = [ctypes.c_uint64]
        lib.ayaka_alloc_pinned_host.restype = c_vp
        lib.ayaka_free_pinned_host.argtypes = [c_vp]
        lib.ayaka_free_pinned_host.restype = None

    if hasattr(lib, "ayaka_batch_copy_slabs"):
        lib.ayaka_batch_copy_slabs.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i64,
            c_vp,
        ]
        lib.ayaka_batch_copy_slabs.restype = c_i32

    if hasattr(lib, "ayaka_paged_pool_create"):
        lib.ayaka_paged_pool_create.argtypes = [c_i32, c_i32, c_i32, c_f32]
        lib.ayaka_paged_pool_create.restype = c_vp

        lib.ayaka_paged_pool_destroy.argtypes = [c_vp]
        lib.ayaka_paged_pool_destroy.restype = None

        lib.ayaka_paged_pool_clear.argtypes = [c_vp]
        lib.ayaka_paged_pool_clear.restype = None

        lib.ayaka_paged_pool_push_state.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i64,
            c_i64,
            c_i64,
            c_i64,
        ]
        lib.ayaka_paged_pool_push_state.restype = c_i32

        lib.ayaka_paged_pool_pull_state.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
        ]
        lib.ayaka_paged_pool_pull_state.restype = c_i32

        lib.ayaka_paged_pool_get_counters.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
        ]
        lib.ayaka_paged_pool_get_counters.restype = c_i32

        lib.ayaka_paged_pool_assign_and_copy.argtypes = [
            c_vp,
            c_i32,
            c_vp,
            c_i32,
            c_vp,
            c_vp,
            c_vp,
            c_i64,
            c_vp,
        ]
        lib.ayaka_paged_pool_assign_and_copy.restype = c_i32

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
        except OSError:
            continue
        _lib_cache = lib
        return lib
    return None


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
) -> None:
    """CUDA-Graph-safe centroid scoring + top-k + 1-hop co-fetch into static buffers."""
    lib = _require_lib()
    torch = require_torch(capability="ops.cuda")
    q_c = queries.contiguous()
    c_c = centroids.contiguous()
    bt_c = block_table.to(dtype=torch.int32).contiguous()
    nb_c = kv_num_blocks.to(dtype=torch.int32).contiguous()
    batch, max_blocks = int(bt_c.shape[0]), int(bt_c.shape[1])
    dim = int(q_c.shape[-1])
    max_selected = int(out_indices.shape[1])
    rc = int(
        lib.ayaka_sphere_topk_cofetch(
            ctypes.c_void_p(q_c.data_ptr()),
            ctypes.c_void_p(c_c.data_ptr()),
            ctypes.c_void_p(bt_c.data_ptr()),
            ctypes.c_void_p(nb_c.data_ptr()),
            ctypes.c_void_p(out_indices.data_ptr()),
            ctypes.c_void_p(out_counts.data_ptr()),
            batch,
            max_blocks,
            dim,
            int(top_k),
            int(sink_blocks),
            int(local_blocks),
            max_selected,
            _dtype_code(q_c),
            ctypes.c_void_p(_current_stream_ptr(q_c)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sphere_topk_cofetch failed with status {rc}")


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
) -> None:
    """Fused Split-KV FlashDecoding over paged KV buffers (CUDA-Graph safe)."""
    lib = _require_lib()
    batch, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_kv_heads = int(k_cache.shape[2] if layout is KVLayoutKind.NHD else k_cache.shape[1])
    max_blocks = int(block_table.shape[1])
    layout_code = _LAYOUT_NHD if layout is KVLayoutKind.NHD else _LAYOUT_HND
    sinks_ptr = ctypes.c_void_p(sinks.data_ptr()) if sinks is not None else ctypes.c_void_p(0)
    po_ptr = ctypes.c_void_p(partial_o.data_ptr()) if partial_o is not None else ctypes.c_void_p(0)
    pm_ptr = ctypes.c_void_p(partial_m.data_ptr()) if partial_m is not None else ctypes.c_void_p(0)
    pl_ptr = ctypes.c_void_p(partial_l.data_ptr()) if partial_l is not None else ctypes.c_void_p(0)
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
            ctypes.c_void_p(_current_stream_ptr(q)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_paged_decode_splitkv failed with status {rc}")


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
    """Unified ragged PagedAttention for PREFILL, VERIFY, and MIXED steps (CUDA-Graph safe)."""
    lib = _require_lib()
    total_rows, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_kv_heads = int(k_cache.shape[2] if layout is KVLayoutKind.NHD else k_cache.shape[1])
    max_blocks = int(block_table.shape[1])
    layout_code = _LAYOUT_NHD if layout is KVLayoutKind.NHD else _LAYOUT_HND
    sinks_ptr = ctypes.c_void_p(sinks.data_ptr()) if sinks is not None else ctypes.c_void_p(0)
    rc = int(
        lib.ayaka_paged_ragged_attention(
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
            ctypes.c_void_p(_current_stream_ptr(q)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_paged_ragged_attention failed with status {rc}")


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
) -> None:
    """Fused Split-KV FlashDecoding over mixed Raw (Sink/Window) + Sealed (BMS+RHT) VRAM blocks."""
    lib = _require_lib()
    batch, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_kv_heads = int(raw_k.shape[2] if raw_layout is KVLayoutKind.NHD else raw_k.shape[1])
    max_blocks = int(block_table.shape[1])
    layout_code = _LAYOUT_NHD if raw_layout is KVLayoutKind.NHD else _LAYOUT_HND
    sinks_ptr = ctypes.c_void_p(sinks.data_ptr()) if sinks is not None else ctypes.c_void_p(0)
    po_ptr = ctypes.c_void_p(partial_o.data_ptr()) if partial_o is not None else ctypes.c_void_p(0)
    pm_ptr = ctypes.c_void_p(partial_m.data_ptr()) if partial_m is not None else ctypes.c_void_p(0)
    pl_ptr = ctypes.c_void_p(partial_l.data_ptr()) if partial_l is not None else ctypes.c_void_p(0)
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
            ctypes.c_void_p(_current_stream_ptr(q)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sealkv_paged_decode_splitkv failed with status {rc}")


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
) -> None:
    """Fused ragged attention (PREFILL/VERIFY/MIXED) over mixed Raw + Sealed VRAM blocks."""
    lib = _require_lib()
    total_rows, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_kv_heads = int(raw_k.shape[2] if raw_layout is KVLayoutKind.NHD else raw_k.shape[1])
    max_blocks = int(block_table.shape[1])
    layout_code = _LAYOUT_NHD if raw_layout is KVLayoutKind.NHD else _LAYOUT_HND
    sinks_ptr = ctypes.c_void_p(sinks.data_ptr()) if sinks is not None else ctypes.c_void_p(0)
    rc = int(
        lib.ayaka_sealkv_paged_ragged_attention(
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
            ctypes.c_void_p(_current_stream_ptr(q)),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_sealkv_paged_ragged_attention failed with status {rc}")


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
    flat_out = out.view(-1, out.shape[-1])
    m_dim, k_dim = int(flat_x.shape[0]), int(flat_x.shape[1])
    n_dim = int(qweight.shape[0])
    qw_c = qweight.contiguous()
    sc_c = scales.contiguous()
    lut_c = lut.float().contiguous()
    bias_c = bias.contiguous() if bias is not None else None
    bias_ptr = ctypes.c_void_p(bias_c.data_ptr()) if bias_c is not None else ctypes.c_void_p(0)
    rc = int(
        lib.ayaka_lut3_linear(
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
            ctypes.c_void_p(_current_stream_ptr(flat_x)),
        )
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


def alloc_pinned_host(nbytes: int) -> int | None:
    """Allocate exact ``nbytes`` of page-locked host memory without power-of-2 padding."""
    lib = _require_lib()
    if nbytes <= 0 or not hasattr(lib, "ayaka_alloc_pinned_host"):
        return None
    ptr = lib.ayaka_alloc_pinned_host(ctypes.c_uint64(nbytes))
    return int(ptr) if ptr else None


def free_pinned_host(ptr: int) -> None:
    """Release memory returned by :func:`alloc_pinned_host`."""
    lib = _load_library()
    if lib is not None and hasattr(lib, "ayaka_free_pinned_host") and ptr:
        lib.ayaka_free_pinned_host(ctypes.c_void_p(ptr))


def batch_copy_slabs(
    dst_slab: Tensor,
    src_slab: Tensor,
    dst_slots: Sequence[int],
    src_eids: Sequence[int],
    *,
    slab_bytes: int,
    stream_ptr: int,
) -> bool:
    """Copy ``count`` packed expert slabs from pinned host to GPU in one C call."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_batch_copy_slabs"):
        return False
    count = len(dst_slots)
    if count == 0:
        return True
    if count != len(src_eids):
        raise ValueError("dst_slots and src_eids length mismatch")
    arr_t = ctypes.c_int32 * count
    dst_arr = arr_t(*dst_slots)
    src_arr = arr_t(*src_eids)
    rc = int(
        lib.ayaka_batch_copy_slabs(
            ctypes.c_void_p(dst_slab.data_ptr()),
            ctypes.c_void_p(src_slab.data_ptr()),
            ctypes.cast(dst_arr, ctypes.c_void_p),
            ctypes.cast(src_arr, ctypes.c_void_p),
            count,
            int(slab_bytes),
            ctypes.c_void_p(stream_ptr),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_batch_copy_slabs failed with status {rc}")
    return True


def paged_pool_create(
    capacity: int, num_layers: int, num_experts: int, ema_decay: float
) -> int | None:
    """Create a native C++ PagedExpertPool controller handle if supported."""
    lib = _require_lib()
    if not hasattr(lib, "ayaka_paged_pool_create"):
        return None
    handle = lib.ayaka_paged_pool_create(capacity, num_layers, num_experts, float(ema_decay))
    return int(handle) if handle else None


def paged_pool_destroy(handle: int) -> None:
    """Destroy a native C++ PagedExpertPool handle."""
    lib = _load_library()
    if lib is not None and hasattr(lib, "ayaka_paged_pool_destroy") and handle:
        lib.ayaka_paged_pool_destroy(ctypes.c_void_p(handle))


def paged_pool_clear(handle: int) -> None:
    """Clear slot mappings and eviction heap in the native C++ controller."""
    lib = _require_lib()
    if hasattr(lib, "ayaka_paged_pool_clear") and handle:
        lib.ayaka_paged_pool_clear(ctypes.c_void_p(handle))


def paged_pool_push_state(
    handle: int,
    key_to_slot: Tensor,
    ema_scores: Tensor,
    last_touch: Tensor,
    pinned: Tensor,
    *,
    step_clock: int,
    hits: int,
    misses: int,
    evictions: int,
) -> None:
    """Push Python pool state into the native C++ controller."""
    lib = _require_lib()
    rc = int(
        lib.ayaka_paged_pool_push_state(
            ctypes.c_void_p(handle),
            ctypes.c_void_p(key_to_slot.data_ptr()),
            ctypes.c_void_p(ema_scores.data_ptr()),
            ctypes.c_void_p(last_touch.data_ptr()),
            ctypes.c_void_p(pinned.data_ptr()),
            int(step_clock),
            int(hits),
            int(misses),
            int(evictions),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_paged_pool_push_state failed with status {rc}")


def paged_pool_pull_state(
    handle: int,
    key_to_slot: Tensor,
    ema_scores: Tensor,
    last_touch: Tensor,
) -> tuple[int, int, int, int]:
    """Pull slot mappings, EMA state, and counters from the native C++ controller."""
    lib = _require_lib()
    c_clock = ctypes.c_int64(0)
    c_hits = ctypes.c_int64(0)
    c_misses = ctypes.c_int64(0)
    c_evict = ctypes.c_int64(0)
    rc = int(
        lib.ayaka_paged_pool_pull_state(
            ctypes.c_void_p(handle),
            ctypes.c_void_p(key_to_slot.data_ptr()),
            ctypes.c_void_p(ema_scores.data_ptr()),
            ctypes.c_void_p(last_touch.data_ptr()),
            ctypes.byref(c_clock),
            ctypes.byref(c_hits),
            ctypes.byref(c_misses),
            ctypes.byref(c_evict),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_paged_pool_pull_state failed with status {rc}")
    return int(c_clock.value), int(c_hits.value), int(c_misses.value), int(c_evict.value)


def paged_pool_get_counters(handle: int) -> tuple[int, int, int, int, int]:
    """Read (occupied, pinned, hits, misses, evictions) from the C++ controller."""
    lib = _require_lib()
    c_occ = ctypes.c_int32(0)
    c_pin = ctypes.c_int32(0)
    c_hits = ctypes.c_int64(0)
    c_misses = ctypes.c_int64(0)
    c_evict = ctypes.c_int64(0)
    rc = int(
        lib.ayaka_paged_pool_get_counters(
            ctypes.c_void_p(handle),
            ctypes.byref(c_occ),
            ctypes.byref(c_pin),
            ctypes.byref(c_hits),
            ctypes.byref(c_misses),
            ctypes.byref(c_evict),
        )
    )
    if rc != 0:
        raise BackendError(f"ayaka_paged_pool_get_counters failed with status {rc}")
    return (
        int(c_occ.value),
        int(c_pin.value),
        int(c_hits.value),
        int(c_misses.value),
        int(c_evict.value),
    )


def paged_pool_assign_and_copy(
    handle: int,
    layer_idx: int,
    routed_ptr: int,
    active: int,
    chosen_ptr: int,
    dst_slab_ptr: int,
    src_slab_ptr: int,
    slab_bytes: int,
    stream_ptr: int,
) -> int:
    """Assign slots and queue single-slab H2D copies in C++; return C error code."""
    lib = _require_lib()
    return int(
        lib.ayaka_paged_pool_assign_and_copy(
            ctypes.c_void_p(handle),
            int(layer_idx),
            ctypes.c_void_p(routed_ptr),
            int(active),
            ctypes.c_void_p(chosen_ptr),
            ctypes.c_void_p(dst_slab_ptr),
            ctypes.c_void_p(src_slab_ptr),
            int(slab_bytes),
            ctypes.c_void_p(stream_ptr),
        )
    )
