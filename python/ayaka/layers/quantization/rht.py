"""Orthonormal Block Randomized Hadamard Transform (Block-RHT) for low-bit linear quantization.

For any input ``x`` of width ``K`` divisible by power-of-two ``block_size`` (e.g. 128), defines
the exact orthonormal block matrix ``Q_b = diag(s) @ (I_{K/b} ⊗ H_b)`` where ``s`` is a
platform-independent deterministic Rademacher sign vector (SplitMix64) and ``H_b`` is the
normalized Sylvester Walsh-Hadamard matrix (``H_b @ H_b.T = I_b``).

Because ``Q_b @ Q_b.T = I_K``, rotating both activations and weights preserves the linear map
exactly up to floating-point rounding::

    x @ W.T == (x @ Q_b) @ (W @ Q_b).T

while spreading heavy-tailed weight outliers evenly across each block so group distributions
closely follow ``N(0, sigma^2)``, making Gaussian Lloyd-Max 3-bit centroids near-optimal.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Final

import torch

__all__ = ["RHT_DEFAULT_SEED", "block_rht", "block_rht_inverse"]

#: Default deterministic Rademacher sign seed (matches SealKV's 0x5A17 seed).
RHT_DEFAULT_SEED: Final = 0x5A17

_MAX_CACHE_ENTRIES: Final = 64
_SIGN_CACHE: OrderedDict[tuple[int, int, str, torch.dtype], torch.Tensor] = OrderedDict()
_HADAMARD_CACHE: OrderedDict[tuple[int, str, torch.dtype], torch.Tensor] = OrderedDict()


def _validate_rht_block_size(block_size: int, width: int) -> None:
    if block_size < 2 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"rht block_size must be a power of 2 >= 2, got {block_size}")
    if width <= 0 or width % block_size != 0:
        raise ValueError(
            f"width ({width}) must be a positive multiple of block_size ({block_size})"
        )


def _rademacher_signs(width: int, seed: int) -> list[float]:
    """Deterministic +/-1 sign vector via SplitMix64 (bit-identical across OS, CPU, and GPU)."""
    mask = (1 << 64) - 1
    out: list[float] = []
    state = seed & mask
    for i in range(width):
        z = (state + ((i + 1) * 0x9E3779B97F4A7C15)) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z = z ^ (z >> 31)
        out.append(1.0 if (z & 1) == 0 else -1.0)
    return out


def _cached_signs(width: int, seed: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (width, seed, str(device), dtype)
    cached = _SIGN_CACHE.get(key)
    if cached is not None:
        _SIGN_CACHE.move_to_end(key)
        return cached
    tensor = torch.tensor(_rademacher_signs(width, seed), dtype=dtype, device=device)
    _SIGN_CACHE[key] = tensor
    if len(_SIGN_CACHE) > _MAX_CACHE_ENTRIES:
        _SIGN_CACHE.popitem(last=False)
    return tensor


def _cached_hadamard(block_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (block_size, str(device), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        _HADAMARD_CACHE.move_to_end(key)
        return cached
    h = torch.ones((1, 1), dtype=torch.float64)
    size = 1
    while size < block_size:
        top = torch.cat((h, h), dim=1)
        bot = torch.cat((h, -h), dim=1)
        h = torch.cat((top, bot), dim=0)
        size *= 2
    h = (h * (1.0 / math.sqrt(block_size))).to(device=device, dtype=dtype)
    _HADAMARD_CACHE[key] = h
    if len(_HADAMARD_CACHE) > _MAX_CACHE_ENTRIES:
        _HADAMARD_CACHE.popitem(last=False)
    return h


def block_rht(
    x: torch.Tensor,
    *,
    block_size: int = 128,
    seed: int = RHT_DEFAULT_SEED,
) -> torch.Tensor:
    """Apply forward Block-RHT ``x @ Q_b = (x * s) @ (I ⊗ H_b)`` along the last dimension.

    CUDA-graph safe (single cached small-matrix GEMM, no dynamic host synchronization).
    """
    width = int(x.shape[-1])
    _validate_rht_block_size(block_size, width)
    compute_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    signs = _cached_signs(width, seed, x.device, compute_dtype)
    h_mat = _cached_hadamard(block_size, x.device, compute_dtype)
    signed = x.to(compute_dtype) * signs
    orig_shape = x.shape
    blocks = signed.reshape(-1, width // block_size, block_size)
    rotated = torch.matmul(blocks, h_mat)
    return rotated.reshape(orig_shape).to(x.dtype)


def block_rht_inverse(
    y: torch.Tensor,
    *,
    block_size: int = 128,
    seed: int = RHT_DEFAULT_SEED,
) -> torch.Tensor:
    """Apply exact inverse Block-RHT ``y @ Q_b.T = (y @ (I ⊗ H_b)) * s`` along last dim."""
    width = int(y.shape[-1])
    _validate_rht_block_size(block_size, width)
    compute_dtype = torch.float64 if y.dtype == torch.float64 else torch.float32
    signs = _cached_signs(width, seed, y.device, compute_dtype)
    h_mat = _cached_hadamard(block_size, y.device, compute_dtype)
    orig_shape = y.shape
    blocks = y.to(compute_dtype).reshape(-1, width // block_size, block_size)
    unrotated = torch.matmul(blocks, h_mat).reshape(orig_shape) * signs
    return unrotated.to(y.dtype)
