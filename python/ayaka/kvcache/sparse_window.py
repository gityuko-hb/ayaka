"""Opt-in bounded-VRAM sparse KV window controller with SphereIndex and 1-hop co-fetch.

Summarizes each KV block by an orthonormal WHT-rotated INT4 centroid, an FP32 scale, and
two FP16 Euclidean radii ``(r_rope, r_nope)`` (``head_dim // 2 + 8`` bytes/block; 136 B at
``head_dim = 256``). Block selection combines SphereIndex scoring with a zero-VRAM,
CUDA-graph-safe 1-hop successor co-fetch pass:

    score'(b + 1) = max(score(b + 1), nextafter(score(b), -inf))

read strictly from the immutable score array so propagation never chains past one hop,
ensuring multi-token agentic delimiters (such as ``<tool_call>\\n<function=`` straddling
block offsets 14..15 and 0..1) are always fetched together.

Importing this module does not import torch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from ayaka.utils.validation import require_int, require_number

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "SparseWindowController",
    "SparseWindowSelection",
    "SphereBlockSummary",
    "apply_successor_cofetch",
    "build_sphere_index",
    "sphere_score_blocks",
]

type SparseScoreMode = Literal["sphere", "minmax"]


def _wht_block_size(head_dim: int) -> int:
    return head_dim & -head_dim


def _fwht_numpy(x: NDArray[np.float32]) -> NDArray[np.float32]:
    """Orthonormal block-diagonal Sylvester Walsh-Hadamard transform along the last axis."""
    dim = int(x.shape[-1])
    block = _wht_block_size(dim)
    orig_shape = x.shape
    y = x.reshape(*orig_shape[:-1], dim // block, block).astype(np.float32, copy=True)
    stride = 1
    while stride < block:
        y = y.reshape(*y.shape[:-1], block // (2 * stride), 2, stride)
        left = y[..., 0, :].copy()
        right = y[..., 1, :].copy()
        y[..., 0, :] = left + right
        y[..., 1, :] = left - right
        y = y.reshape(*orig_shape[:-1], dim // block, block)
        stride *= 2
    y *= np.float32(1.0 / math.sqrt(block))
    return y.reshape(orig_shape)


def _rademacher_signs_numpy(head_dim: int, seed: int) -> NDArray[np.float32]:
    """Deterministic Rademacher sign vector ``s in {-1, +1}^head_dim``."""
    rng = np.random.default_rng(seed ^ (head_dim * 0x9E3779B1))
    bits = rng.integers(0, 2, size=head_dim, dtype=np.int8)
    return (bits.astype(np.float32) * np.float32(2.0)) - np.float32(1.0)


@dataclass(frozen=True, slots=True)
class SphereBlockSummary:
    """Compact SphereIndex summary for a sequence of KV blocks.

    Attributes:
        packed_centroids: Packed signed INT4 WHT-rotated centroids of shape
            ``[num_blocks, head_dim // 2]`` (``uint8``).
        scales: Per-block FP32 dequantization scales of shape ``[num_blocks]``.
        r_rope: Per-block FP16 Euclidean radius over rotary dimensions ``[num_blocks]``.
        r_nope: Per-block FP16 Euclidean radius over non-rotary dimensions ``[num_blocks]``.
        head_dim: Head width ``D`` (even positive integer).
        rope_dim: Leading rotary dimensions ``0 <= rope_dim <= head_dim``.
        seed: Rademacher sign seed matching the WHT rotation.
        min_keys: Optional per-block min vectors ``[num_blocks, head_dim]`` for min/max mode.
        max_keys: Optional per-block max vectors ``[num_blocks, head_dim]`` for min/max mode.
    """

    packed_centroids: NDArray[np.uint8]
    scales: NDArray[np.float32]
    r_rope: NDArray[np.float16]
    r_nope: NDArray[np.float16]
    head_dim: int
    rope_dim: int = 0
    seed: int = 0x5A17
    min_keys: NDArray[np.float32] | None = None
    max_keys: NDArray[np.float32] | None = None

    @property
    def num_blocks(self) -> int:
        """Number of summarized blocks."""
        return int(self.packed_centroids.shape[0])

    @property
    def bytes_per_block(self) -> int:
        """Compact SphereIndex size in bytes per block (``D // 2 + 8``)."""
        return self.head_dim // 2 + 4 + 2 + 2

    def dequantized_rotated_centroids(self) -> NDArray[np.float32]:
        """Unpack INT4 WHT-rotated centroids into float32 ``[num_blocks, head_dim]``."""
        lo = (self.packed_centroids & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
        hi = ((self.packed_centroids >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
        q = np.stack((lo, hi), axis=-1).reshape(self.num_blocks, self.head_dim).astype(np.float32)
        return q * self.scales[:, None]


@dataclass(frozen=True, slots=True)
class SparseWindowSelection:
    """Selected resident block indices and scores from :class:`SparseWindowController`."""

    sink_indices: tuple[int, ...]
    sparse_indices: tuple[int, ...]
    local_indices: tuple[int, ...]
    raw_scores: NDArray[np.float32]
    scores: NDArray[np.float32]

    @property
    def all_indices(self) -> tuple[int, ...]:
        """Sorted, deduplicated resident block indices across sink, sparse, and local zones."""
        return tuple(sorted({*self.sink_indices, *self.sparse_indices, *self.local_indices}))


def build_sphere_index(
    keys: NDArray[np.float32],
    *,
    rope_dim: int = 0,
    seed: int = 0x5A17,
    include_minmax: bool = False,
) -> SphereBlockSummary:
    """Build a :class:`SphereBlockSummary` from key blocks ``[num_blocks, block_size, D]``."""
    arr = np.asarray(keys, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(
            f"keys must have shape [num_blocks, block_size, head_dim], got {arr.shape}"
        )
    num_blocks, _block_size, head_dim = arr.shape
    if head_dim < 2 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be an even integer >= 2, got {head_dim}")
    require_int(rope_dim, "rope_dim", minimum=0)
    if rope_dim > head_dim:
        raise ValueError(f"rope_dim ({rope_dim}) must be <= head_dim ({head_dim})")
    require_int(seed, "seed", minimum=0)

    centroids = arr.mean(axis=1, dtype=np.float32)
    deltas = arr - centroids[:, None, :]
    if rope_dim > 0:
        r_rope_f32 = np.linalg.norm(deltas[:, :, :rope_dim], axis=-1).max(axis=1)
    else:
        r_rope_f32 = np.zeros((num_blocks,), dtype=np.float32)
    if rope_dim < head_dim:
        r_nope_f32 = np.linalg.norm(deltas[:, :, rope_dim:], axis=-1).max(axis=1)
    else:
        r_nope_f32 = np.zeros((num_blocks,), dtype=np.float32)

    signs = _rademacher_signs_numpy(head_dim, seed)
    rotated = _fwht_numpy(centroids * signs[None, :])
    amax = np.abs(rotated).max(axis=-1)
    scales = np.where(amax > 0.0, amax / np.float32(7.0), np.float32(1.0)).astype(np.float32)
    q = np.clip(np.rint(rotated / scales[:, None]), -7.0, 7.0).astype(np.int8)
    u = (q + np.int8(8)).astype(np.uint8)
    packed = (u[:, 0::2] & np.uint8(0x0F)) | ((u[:, 1::2] & np.uint8(0x0F)) << np.uint8(4))

    min_keys = arr.min(axis=1).astype(np.float32) if include_minmax else None
    max_keys = arr.max(axis=1).astype(np.float32) if include_minmax else None
    return SphereBlockSummary(
        packed_centroids=packed,
        scales=scales,
        r_rope=r_rope_f32.astype(np.float16),
        r_nope=r_nope_f32.astype(np.float16),
        head_dim=head_dim,
        rope_dim=rope_dim,
        seed=seed,
        min_keys=min_keys,
        max_keys=max_keys,
    )


def sphere_score_blocks(
    query: NDArray[np.float32],
    summary: SphereBlockSummary,
    *,
    beta: float = 0.10,
    alpha: float = 0.25,
    mode: SparseScoreMode = "sphere",
) -> NDArray[np.float32]:
    """Score every summarized block against a query vector ``q`` of shape ``[head_dim]``.

    - ``mode="sphere"``: ``(R q) . dequant(mu_b) + beta * (||q_rope|| r_rope + ||q_nope|| r_nope)``
      with default ``beta = 0.10``.
    - ``mode="minmax"``: ``(1 - alpha) * mean_dot + alpha * upper_bound`` using ``min_keys``/
      ``max_keys`` with default ``alpha = 0.25``.
    """
    q = np.asarray(query, dtype=np.float32)
    if q.shape != (summary.head_dim,):
        raise ValueError(f"query must have shape ({summary.head_dim},), got {q.shape}")
    beta_val = float(require_number(beta, "beta"))
    alpha_val = float(require_number(alpha, "alpha"))
    if beta_val < 0.0:
        raise ValueError(f"beta must be >= 0, got {beta_val}")
    if alpha_val < 0.0:
        raise ValueError(f"alpha must be >= 0, got {alpha_val}")

    if mode == "minmax":
        if summary.min_keys is None or summary.max_keys is None:
            raise ValueError("minmax scoring requires summary built with include_minmax=True")
        mid = np.float32(0.5) * (summary.min_keys + summary.max_keys)
        upper = np.where(q[None, :] >= 0.0, summary.max_keys, summary.min_keys)
        mean_dot = mid @ q
        max_dot = (upper * q[None, :]).sum(axis=-1, dtype=np.float32)
        return (np.float32(1.0 - alpha_val) * mean_dot + np.float32(alpha_val) * max_dot).astype(
            np.float32
        )

    signs = _rademacher_signs_numpy(summary.head_dim, summary.seed)
    q_rot = _fwht_numpy(q * signs)
    centroids_rot = summary.dequantized_rotated_centroids()
    dot = centroids_rot @ q_rot

    rope_dim = summary.rope_dim
    q_rope_norm = float(np.linalg.norm(q[:rope_dim])) if rope_dim > 0 else 0.0
    q_nope_norm = float(np.linalg.norm(q[rope_dim:])) if rope_dim < summary.head_dim else 0.0
    radius_term = np.float32(q_rope_norm) * summary.r_rope.astype(np.float32) + np.float32(
        q_nope_norm
    ) * summary.r_nope.astype(np.float32)
    return (dot + np.float32(beta_val) * radius_term).astype(np.float32)


def apply_successor_cofetch(
    scores: NDArray[np.float32],
    *,
    sink_blocks: int = 0,
    local_blocks: int = 0,
) -> NDArray[np.float32]:
    """Apply zero-VRAM, 1-hop successor co-fetch over an immutable block score array.

    For every finite sparse-zone block ``b`` in ``[sink_blocks, N - local_blocks - 1)`` whose
    successor ``b + 1`` is not ``NaN``:

        out[b + 1] = max(scores[b + 1], nextafter(scores[b], -inf))

    Reading strictly from ``scores`` guarantees propagation never chains beyond 1 hop, and
    sink/local zones as well as ``-inf``/``+inf``/``NaN`` entries are never promoted.
    """
    src = np.asarray(scores, dtype=np.float32)
    if src.ndim != 1:
        raise ValueError(f"scores must be a 1D float32 array, got shape {src.shape}")
    require_int(sink_blocks, "sink_blocks", minimum=0)
    require_int(local_blocks, "local_blocks", minimum=0)

    out = src.copy()
    n = int(src.shape[0])
    sparse_end = n - local_blocks
    if sparse_end - sink_blocks <= 1:
        return out

    prev_slice = src[sink_blocks : sparse_end - 1]
    next_slice = src[sink_blocks + 1 : sparse_end]
    valid = np.isfinite(prev_slice) & ~np.isnan(next_slice)
    if np.any(valid):
        boosted = np.nextafter(prev_slice, np.float32(-np.inf))
        merged = np.maximum(next_slice, boosted)
        target = out[sink_blocks + 1 : sparse_end]
        target[valid] = merged[valid]
    return out


class SparseWindowController:
    """Opt-in bounded-VRAM resident KV window controller (sink + sparse + local + 1-hop co-fetch).

    Default layout (``block_size=16, sink_blocks=4, sparse_blocks=112, local_blocks=12``) holds
    a fixed 2,048-token resident window while scoring long-context historical blocks via
    :func:`sphere_score_blocks` and :func:`apply_successor_cofetch`.
    """

    def __init__(
        self,
        *,
        block_size: int = 16,
        sink_blocks: int = 4,
        sparse_blocks: int = 112,
        local_blocks: int = 12,
        beta: float = 0.10,
        alpha: float = 0.25,
        cofetch_hops: int = 1,
        score_mode: SparseScoreMode = "sphere",
    ) -> None:
        self._block_size = require_int(block_size, "block_size", minimum=1)
        self._sink_blocks = require_int(sink_blocks, "sink_blocks", minimum=0)
        self._sparse_blocks = require_int(sparse_blocks, "sparse_blocks", minimum=1)
        self._local_blocks = require_int(local_blocks, "local_blocks", minimum=0)
        beta_val = float(require_number(beta, "beta"))
        alpha_val = float(require_number(alpha, "alpha"))
        if beta_val < 0.0 or alpha_val < 0.0:
            raise ValueError("alpha and beta must be >= 0")
        self._beta = beta_val
        self._alpha = alpha_val
        self._cofetch_hops = require_int(cofetch_hops, "cofetch_hops", minimum=0)
        if score_mode not in ("sphere", "minmax"):
            raise ValueError(f"score_mode must be 'sphere' or 'minmax', got {score_mode!r}")
        self._score_mode: SparseScoreMode = score_mode

    @property
    def resident_window_blocks(self) -> int:
        """Maximum blocks held resident on GPU (``sink + sparse + local``)."""
        return self._sink_blocks + self._sparse_blocks + self._local_blocks

    @property
    def resident_window_tokens(self) -> int:
        """Maximum tokens held resident on GPU."""
        return self.resident_window_blocks * self._block_size

    def select_blocks(
        self,
        query: NDArray[np.float32],
        summary: SphereBlockSummary,
    ) -> SparseWindowSelection:
        """Select resident sink, top-k sparse (with optional 1-hop co-fetch), and local blocks."""
        total = summary.num_blocks
        raw_scores = sphere_score_blocks(
            query, summary, beta=self._beta, alpha=self._alpha, mode=self._score_mode
        )
        sink_end = min(self._sink_blocks, total)
        local_start = max(sink_end, total - self._local_blocks)
        sink_indices = tuple(range(0, sink_end))
        local_indices = tuple(range(local_start, total))

        if local_start <= sink_end:
            return SparseWindowSelection(
                sink_indices=sink_indices,
                sparse_indices=(),
                local_indices=local_indices,
                raw_scores=raw_scores,
                scores=raw_scores.copy(),
            )

        adjusted = raw_scores
        for _ in range(self._cofetch_hops):
            adjusted = apply_successor_cofetch(
                adjusted, sink_blocks=sink_end, local_blocks=total - local_start
            )

        candidates = list(range(sink_end, local_start))
        finite_candidates = [idx for idx in candidates if not math.isnan(float(adjusted[idx]))]
        finite_candidates.sort(key=lambda idx: (-float(adjusted[idx]), idx))
        chosen = tuple(sorted(finite_candidates[: self._sparse_blocks]))
        return SparseWindowSelection(
            sink_indices=sink_indices,
            sparse_indices=chosen,
            local_indices=local_indices,
            raw_scores=raw_scores,
            scores=adjusted,
        )
