# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportMissingParameterType=false, reportInvalidTypeForm=false
# Triton 3.8 kernel DSL has no bundled stubs and requires ``tl.constexpr`` type forms.
"""Fast per-tensor and per-row FP8 Tensor Core GEMM on CUDA ``sm_89``+ via ``torch._scaled_mm``.

Uses a single fused Triton activation-quantization kernel when ``triton`` is installed (or
in-place PyTorch quantization when it is not) writing into a pre-allocated per-device activation
scratch buffer so CUDA graph capture and replay perform zero allocations and zero CPU-GPU syncs.
"""

from __future__ import annotations

import functools
import importlib.util
import warnings
from typing import Any, Final, cast

import torch

from ayaka.utils.dtypes import FP8_E4M3_MAX
from ayaka.utils.import_utils import require_module

__all__ = [
    "can_use_scaled_mm",
    "clear_act_workspaces",
    "device_compute_capability",
    "has_triton",
    "scaled_mm_linear",
]

_FP8_MIN_EPS: Final[float] = 1.0e-12
_SCALED_MM_ALIGN: Final[int] = 16
#: Max rows kept in reusable CUDA-graph activation scratch; larger eager prefills use temporaries.
_GRAPH_ACT_MAX_ROWS: Final[int] = 64

# Populated lazily by `_triton_kernels()` so importing this module never imports `triton`.
tl: Any = None

#: Cached (major, minor) per CUDA device index so hot paths never query driver APIs.
_sm_cache: dict[int, tuple[int, int]] = {}
#: Per-device activation scratch (x_fp8 1-D, x_scale 1-D) for CUDA graphs.
_act_workspaces: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
#: Retired workspaces kept alive while captured CUDA graphs may still reference their addresses.
_retired_act_workspaces: dict[torch.device, list[tuple[torch.Tensor, torch.Tensor]]] = {}


def clear_act_workspaces() -> None:
    """Release cached FP8 activation workspaces after all captured CUDA graphs are dropped."""
    _act_workspaces.clear()
    _retired_act_workspaces.clear()


def device_compute_capability(device: torch.device) -> tuple[int, int] | None:
    """Cached ``(major, minor)`` for a CUDA device, or ``None`` on CPU."""
    if device.type != "cuda":
        return None
    raw_index = cast("int | None", device.index)
    index = 0 if raw_index is None else int(raw_index)
    found = _sm_cache.get(index)
    if found is None:
        major, minor = torch.cuda.get_device_capability(index)
        found = (int(major), int(minor))
        _sm_cache[index] = found
    return found


@functools.cache
def has_triton() -> bool:
    """Whether the optional ``triton`` package is installed in this environment."""
    return importlib.util.find_spec("triton") is not None


def _quant_dynamic_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    k_dim,
    stride_xm,
    stride_om,
    fp8_max: tl.constexpr,
    eps: tl.constexpr,
    block_k: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    amax = tl.zeros((), dtype=tl.float32)
    for off in range(0, k_dim, block_k):
        cols = off + tl.arange(0, block_k)
        mask = cols < k_dim
        val = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(val), axis=0))
    scale = tl.maximum(amax / fp8_max, eps)
    inv_scale = 1.0 / scale
    tl.store(scale_ptr + row, scale)
    for off in range(0, k_dim, block_k):
        cols = off + tl.arange(0, block_k)
        mask = cols < k_dim
        val = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(val * inv_scale, -fp8_max, fp8_max).to(tl.float8e4nv)
        tl.store(out_ptr + row * stride_om + cols, q, mask=mask)


def _quant_static_kernel(
    x_ptr,
    input_scale_ptr,
    out_ptr,
    scale_ptr,
    k_dim,
    stride_xm,
    stride_om,
    fp8_max: tl.constexpr,
    eps: tl.constexpr,
    block_k: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    scale = tl.maximum(tl.load(input_scale_ptr).to(tl.float32), eps)
    inv_scale = 1.0 / scale
    tl.store(scale_ptr + row, scale)
    for off in range(0, k_dim, block_k):
        cols = off + tl.arange(0, block_k)
        mask = cols < k_dim
        val = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(val * inv_scale, -fp8_max, fp8_max).to(tl.float8e4nv)
        tl.store(out_ptr + row * stride_om + cols, q, mask=mask)


@functools.cache
def _triton_kernels() -> tuple[Any, Any, Any]:
    triton = require_module(
        "triton",
        capability="ops.triton",
        remedy="install it on Linux with `uv sync --extra cu130 --extra triton`",
    )
    globals()["tl"] = require_module(
        "triton.language",
        capability="ops.triton",
        remedy="install it on Linux with `uv sync --extra cu130 --extra triton`",
    )
    return (
        triton,
        triton.jit(_quant_dynamic_kernel),
        triton.jit(_quant_static_kernel),
    )


def _act_workspace(device: torch.device, rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-device ``(x_fp8 [rows, cols], x_scale [rows, 1])`` scratch views, safe for CUDA graphs.

    Large eager prefills (``rows > _GRAPH_ACT_MAX_ROWS``) that exceed the current scratch allocate
    an eager temporary rather than replacing the cached buffer. When the graph-sized workspace
    does grow, the previous buffer is retained in ``_retired_act_workspaces`` so any already-
    captured CUDA graph keeps valid GPU addresses until :func:`clear_act_workspaces` runs.
    """
    need_elems = rows * cols
    found = _act_workspaces.get(device)
    if found is not None and found[0].numel() >= need_elems and found[1].numel() >= rows:
        return found[0][:need_elems].view(rows, cols), found[1][:rows].view(rows, 1)

    capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    if capturing or (found is not None and rows > _GRAPH_ACT_MAX_ROWS):
        return (
            torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((rows, 1), dtype=torch.float32, device=device),
        )

    elems = max(need_elems, found[0].numel() if found is not None else 0)
    scales = max(rows, found[1].numel() if found is not None else 0)
    grown = (
        torch.empty(elems, dtype=torch.float8_e4m3fn, device=device),
        torch.empty(scales, dtype=torch.float32, device=device),
    )
    if found is not None:
        _retired_act_workspaces.setdefault(device, []).append(found)
    _act_workspaces[device] = grown
    return grown[0][:need_elems].view(rows, cols), grown[1][:rows].view(rows, 1)


def can_use_scaled_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    block: tuple[int, int] | None,
) -> bool:
    """Whether ``torch._scaled_mm`` can run this per-tensor / per-row FP8 projection."""
    if block is not None:
        return False
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16):
        return False
    if weight.dtype != torch.float8_e4m3fn:
        return False
    if not weight.is_contiguous() or not scale.is_contiguous():
        return False
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    if in_features % _SCALED_MM_ALIGN != 0 or out_features % _SCALED_MM_ALIGN != 0:
        return False
    cc = device_compute_capability(x.device)
    return cc is not None and cc >= (8, 9)


def _quantize_activations(
    flat_x: torch.Tensor,
    input_scale: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``flat_x [M, K]`` to ``(x_fp8 [M, K], x_scale [M, 1])`` in pre-allocated scratch."""
    rows, cols = int(flat_x.shape[0]), int(flat_x.shape[1])
    src = flat_x if flat_x.stride(1) == 1 else flat_x.contiguous()
    x_fp8, x_scale = _act_workspace(src.device, rows, cols)

    if has_triton():
        triton_mod, dyn_kernel, static_kernel = _triton_kernels()
        block_k = min(4096, int(triton_mod.next_power_of_2(cols)))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*AnnAssign.*", category=DeprecationWarning)
            if input_scale is None:
                dyn_kernel[(rows,)](
                    src,
                    x_fp8,
                    x_scale,
                    cols,
                    src.stride(0),
                    x_fp8.stride(0),
                    fp8_max=FP8_E4M3_MAX,
                    eps=_FP8_MIN_EPS,
                    block_k=block_k,
                )
            else:
                static_kernel[(rows,)](
                    src,
                    input_scale,
                    x_fp8,
                    x_scale,
                    cols,
                    src.stride(0),
                    x_fp8.stride(0),
                    fp8_max=FP8_E4M3_MAX,
                    eps=_FP8_MIN_EPS,
                    block_k=block_k,
                )
        return x_fp8, x_scale

    # Pure-PyTorch fallback (e.g. Windows sm_89+ without Triton).
    if input_scale is None:
        x_scale.copy_(src.abs().amax(dim=-1, keepdim=True))
        x_scale.div_(FP8_E4M3_MAX).clamp_min_(_FP8_MIN_EPS)
    else:
        x_scale.copy_(input_scale.reshape(1, 1).clamp_min(_FP8_MIN_EPS).expand(rows, 1))
    q = (src.to(torch.float32) / x_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    x_fp8.copy_(q.to(torch.float8_e4m3fn))
    return x_fp8, x_scale


def scaled_mm_linear(
    flat_x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    flat_out: torch.Tensor,
    *,
    input_scale: torch.Tensor | None = None,
) -> None:
    """Run ``flat_x @ (scale * weight).T + bias`` on ``sm_89``+ FP8 Tensor Cores."""
    rows = int(flat_x.shape[0])
    out_features = int(weight.shape[0])
    if rows == 0 or out_features == 0:
        return
    if int(flat_x.shape[1]) == 0:
        if bias is None:
            flat_out.zero_()
        else:
            flat_out.copy_(bias.unsqueeze(0).expand_as(flat_out))
        return
    x_fp8, x_scale = _quantize_activations(flat_x, input_scale)
    torch._scaled_mm(  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage] -- PyTorch FP8 GEMM op
        x_fp8,
        weight.t(),
        scale_a=x_scale,
        scale_b=scale.reshape(1, out_features),
        bias=bias,
        out_dtype=flat_x.dtype,
        use_fast_accum=False,
        out=flat_out,
    )
