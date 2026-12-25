# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportMissingParameterType=false, reportInvalidTypeForm=false, reportUntypedFunctionDecorator=false
# Triton kernel DSL has no bundled stubs and uses ``tl.constexpr`` type forms.
"""Tier-2 Triton fused kernels for CUDA when native ``ayaka_cuda_kernels`` is absent.

Provides CUDA-graph-safe, zero-FP32-bloat kernels for:
- ``fused_add_rms_norm`` (1-pass residual add + RMSNorm in FP32)
- ``rms_norm`` (1-pass RMSNorm in FP32)
- ``silu_and_mul`` (1-pass SiLU(gate) * up without FP32 full-tensor copy)
- ``qkv_qknorm_rope_store`` (1-launch QKV split + head QK-RMSNorm + NeoX RoPE + KV cache store)

Never imports ``triton`` at module top level; probes lazily on first CUDA call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ayaka.core.types import KVLayoutKind

if TYPE_CHECKING:
    import torch

__all__ = [
    "is_available",
    "triton_fused_add_rms_norm",
    "triton_qkv_qknorm_rope_store",
    "triton_rms_norm",
    "triton_silu_and_mul",
]

_probed: bool = False
_available: bool = False
_kernels: dict[str, Any] = {}


def _init_triton() -> bool:
    global _probed, _available
    if _probed:
        return _available
    _probed = True
    try:
        import triton  # pyright: ignore[reportMissingImports, reportMissingTypeStubs]
        import triton.language as tl  # pyright: ignore[reportMissingImports, reportMissingTypeStubs]
    except Exception:
        _available = False
        return False

    triton_mod: Any = triton

    @triton_mod.jit
    def _rms_norm_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        stride_x,
        stride_out,
        hidden_dim,
        eps,
        weight_offset,
        block_size: tl.constexpr,  # type: ignore[valid-type]
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, block_size)
        mask = cols < hidden_dim
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + weight_offset
        var = tl.sum(x * x, axis=0) / hidden_dim
        rstd = tl.rsqrt(var + eps)
        tl.store(out_ptr + row * stride_out + cols, x * rstd * w, mask=mask)

    @triton_mod.jit
    def _fused_add_rms_norm_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        stride_x,
        stride_res,
        hidden_dim,
        eps,
        weight_offset,
        block_size: tl.constexpr,  # type: ignore[valid-type]
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, block_size)
        mask = cols < hidden_dim
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
        s = x + r
        tl.store(res_ptr + row * stride_res + cols, s, mask=mask)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + weight_offset
        var = tl.sum(s * s, axis=0) / hidden_dim
        rstd = tl.rsqrt(var + eps)
        tl.store(x_ptr + row * stride_x + cols, s * rstd * w, mask=mask)

    @triton_mod.jit
    def _silu_and_mul_kernel(
        gu_ptr,
        out_ptr,
        inter_size,
        total_elems,
        block_size: tl.constexpr,  # type: ignore[valid-type]
    ):
        pid = tl.program_id(0)
        offsets = pid * block_size + tl.arange(0, block_size)
        mask = offsets < total_elems
        row = offsets // inter_size
        col = offsets % inter_size
        row_base = row * (inter_size * 2)
        g = tl.load(gu_ptr + row_base + col, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + row_base + inter_size + col, mask=mask, other=0.0).to(tl.float32)
        y = (g * tl.sigmoid(g)) * u
        tl.store(out_ptr + offsets, y, mask=mask)

    @triton_mod.jit
    def _qkv_qknorm_rope_store_kernel(
        qkv_ptr,
        qn_ptr,
        kn_ptr,
        cs_ptr,
        pos_ptr,
        slot_ptr,
        q_out_ptr,
        k_cache_ptr,
        v_cache_ptr,
        num_heads,
        num_kv_heads,
        block_size,
        eps,
        has_qn: tl.constexpr,  # type: ignore[valid-type]
        has_kn: tl.constexpr,  # type: ignore[valid-type]
        has_rope: tl.constexpr,  # type: ignore[valid-type]
        is_nhd: tl.constexpr,  # type: ignore[valid-type]
        head_dim: tl.constexpr,  # type: ignore[valid-type]
        half_dim: tl.constexpr,  # type: ignore[valid-type]
    ):
        pid = tl.program_id(0)
        total_heads = num_heads + 2 * num_kv_heads
        row = pid // total_heads
        h_idx = pid % total_heads
        src_base = (row.to(tl.int64) * total_heads + h_idx) * head_dim

        if h_idx >= num_heads + num_kv_heads:
            slot = tl.load(slot_ptr + row).to(tl.int64)
            if slot < 0:
                return
            kv_h = h_idx - num_heads - num_kv_heads
            blk = slot // block_size
            off = slot % block_size
            if is_nhd:
                v_dst_base = ((blk * block_size + off) * num_kv_heads + kv_h) * head_dim
            else:
                v_dst_base = ((blk * num_kv_heads + kv_h) * block_size + off) * head_dim
            d = tl.arange(0, head_dim)
            v = tl.load(qkv_ptr + src_base + d)
            tl.store(v_cache_ptr + v_dst_base + d, v)
            return

        is_q = h_idx < num_heads
        slot = tl.load(slot_ptr + row).to(tl.int64)
        if (not is_q) and (slot < 0):
            return

        d_lo = tl.arange(0, half_dim)
        d_hi = d_lo + half_dim
        x0 = tl.load(qkv_ptr + src_base + d_lo).to(tl.float32)
        x1 = tl.load(qkv_ptr + src_base + d_hi).to(tl.float32)

        if is_q:
            if has_qn:
                ss = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / head_dim
                rstd = tl.rsqrt(ss + eps)
                w0 = tl.load(qn_ptr + d_lo).to(tl.float32)
                w1 = tl.load(qn_ptr + d_hi).to(tl.float32)
                x0 = x0 * rstd * w0
                x1 = x1 * rstd * w1
        else:
            if has_kn:
                ss = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / head_dim
                rstd = tl.rsqrt(ss + eps)
                w0 = tl.load(kn_ptr + d_lo).to(tl.float32)
                w1 = tl.load(kn_ptr + d_hi).to(tl.float32)
                x0 = x0 * rstd * w0
                x1 = x1 * rstd * w1

        if has_rope:
            pos = tl.load(pos_ptr + row).to(tl.int64)
            cs_base = pos * head_dim
            c = tl.load(cs_ptr + cs_base + d_lo).to(tl.float32)
            s = tl.load(cs_ptr + cs_base + half_dim + d_lo).to(tl.float32)
            nx0 = x0 * c - x1 * s
            nx1 = x1 * c + x0 * s
            x0 = nx0
            x1 = nx1

        if is_q:
            q_dst_base = (row.to(tl.int64) * num_heads + h_idx) * head_dim
            tl.store(q_out_ptr + q_dst_base + d_lo, x0)
            tl.store(q_out_ptr + q_dst_base + d_hi, x1)
        else:
            kv_h = h_idx - num_heads
            blk = slot // block_size
            off = slot % block_size
            if is_nhd:
                k_dst_base = ((blk * block_size + off) * num_kv_heads + kv_h) * head_dim
            else:
                k_dst_base = ((blk * num_kv_heads + kv_h) * block_size + off) * head_dim
            tl.store(k_cache_ptr + k_dst_base + d_lo, x0)
            tl.store(k_cache_ptr + k_dst_base + d_hi, x1)

    _kernels["triton"] = triton
    _kernels["rms_norm"] = _rms_norm_kernel
    _kernels["fused_add_rms_norm"] = _fused_add_rms_norm_kernel
    _kernels["silu_and_mul"] = _silu_and_mul_kernel
    _kernels["qkv_qknorm_rope_store"] = _qkv_qknorm_rope_store_kernel
    _available = True
    return True


def is_available() -> bool:
    """Return ``True`` when Triton is installed and kernels compiled lazily."""
    return _init_triton()


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def triton_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    *,
    eps: float,
    weight_offset: float = 0.0,
) -> bool:
    """1-pass Triton RMSNorm; returns ``False`` if unsupported."""
    if not (x.is_cuda and _init_triton()):
        return False
    hidden = int(x.shape[-1])
    if hidden == 0 or hidden > 16384 or not out.is_contiguous():
        return False
    flat_x = (x if x.is_contiguous() else x.contiguous()).view(-1, hidden)
    flat_out = out.view(-1, hidden)
    rows = int(flat_x.shape[0])
    if rows == 0:
        return True
    block = max(64, _next_pow2(hidden))
    num_warps = 4 if block <= 2048 else 8
    _kernels["rms_norm"][(rows,)](
        flat_x,
        weight if weight.is_contiguous() else weight.contiguous(),
        flat_out,
        flat_x.stride(0),
        flat_out.stride(0),
        hidden,
        float(eps),
        float(weight_offset),
        block_size=block,
        num_warps=num_warps,
    )
    return True


def triton_fused_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float,
    weight_offset: float = 0.0,
) -> bool:
    """1-pass Triton fused residual-add + RMSNorm in place; returns ``False`` if unsupported."""
    if not (x.is_cuda and residual.is_cuda and _init_triton()):
        return False
    hidden = int(x.shape[-1])
    if hidden == 0 or hidden > 16384 or not (x.is_contiguous() and residual.is_contiguous()):
        return False
    flat_x = x.view(-1, hidden)
    flat_r = residual.view(-1, hidden)
    rows = int(flat_x.shape[0])
    if rows == 0:
        return True
    block = max(64, _next_pow2(hidden))
    num_warps = 4 if block <= 2048 else 8
    _kernels["fused_add_rms_norm"][(rows,)](
        flat_x,
        flat_r,
        weight if weight.is_contiguous() else weight.contiguous(),
        flat_x.stride(0),
        flat_r.stride(0),
        hidden,
        float(eps),
        float(weight_offset),
        block_size=block,
        num_warps=num_warps,
    )
    return True


def triton_silu_and_mul(gate_up: torch.Tensor, out: torch.Tensor) -> bool:
    """1-pass Triton SiLU(gate) * up; returns ``False`` if unsupported."""
    if not (gate_up.is_cuda and _init_triton()):
        return False
    if not out.is_contiguous():
        return False
    flat_gu = (gate_up if gate_up.is_contiguous() else gate_up.contiguous()).reshape(
        -1, gate_up.shape[-1]
    )
    rows = int(flat_gu.shape[0])
    inter = int(flat_gu.shape[1]) // 2
    total = rows * inter
    if total == 0:
        return True
    block = 1024
    grid = ((total + block - 1) // block,)
    _kernels["silu_and_mul"][grid](flat_gu, out, inter, total, block_size=block, num_warps=4)
    return True


def triton_qkv_qknorm_rope_store(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor | None,
    k_norm_weight: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    positions: torch.Tensor | None,
    slot_mapping: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    interleaved: bool,
    layout: KVLayoutKind,
    is_fp8: bool,
    eps: float,
) -> bool:
    """1-launch Triton QKV split + head QK-RMSNorm + NeoX RoPE + raw KV cache store."""
    if is_fp8 or interleaved or not (qkv.is_cuda and _init_triton()):
        return False
    if head_dim not in (64, 128, 256):
        return False
    if cos_sin_cache is not None and (rotary_dim != head_dim or positions is None):
        return False
    qkv_c = qkv if qkv.is_contiguous() else qkv.contiguous()
    rows = int(qkv_c.shape[0])
    if rows == 0:
        return True
    block_size = int(k_cache.shape[1] if layout is KVLayoutKind.NHD else k_cache.shape[2])
    total_heads = num_heads + 2 * num_kv_heads
    grid = (rows * total_heads,)
    _kernels["qkv_qknorm_rope_store"][grid](
        qkv_c,
        q_norm_weight if q_norm_weight is not None else qkv_c,
        k_norm_weight if k_norm_weight is not None else qkv_c,
        cos_sin_cache if cos_sin_cache is not None else qkv_c,
        positions if positions is not None else slot_mapping,
        slot_mapping if slot_mapping.is_contiguous() else slot_mapping.contiguous(),
        q_out,
        k_cache,
        v_cache,
        num_heads,
        num_kv_heads,
        block_size,
        float(eps),
        has_qn=q_norm_weight is not None,
        has_kn=k_norm_weight is not None,
        has_rope=cos_sin_cache is not None,
        is_nhd=layout is KVLayoutKind.NHD,
        head_dim=head_dim,
        half_dim=head_dim // 2,
        num_warps=2 if head_dim <= 128 else 4,
    )
    return True
