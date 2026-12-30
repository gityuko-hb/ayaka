"""Preallocated scratch for zero-mutation GDN speculative verification.

Stores only ``(u, k, G_cum, g)`` per verified token across all linear-attention layers instead
of full ``[HV, K, V]`` state snapshots — ~63.75x smaller VRAM footprint (e.g. 18.1 MiB vs
1.125 GiB for D=8 on Qwen3.8-27B's 48 GDN layers) — and the token's convolution inputs. Supports
SpecLA-style delayed commit where accepted rows are committed before the next step.

A state whose matrix is a ring needs no factors: only its convolution inputs are kept and
committed.

Importing this module does not import torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ayaka.utils.torch_utils import require_torch
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch import Tensor

    from ayaka.kvcache.storage.spec import RecurrentStateSpec
    from ayaka.ops.linear_attention import LinearAttentionOps, RecurrentStateBuffers

__all__ = [
    "LayerFactorBuffers",
    "LinearVerifyScratch",
    "LinearVerifyStepAdapter",
    "PendingGDNCommit",
    "factor_bytes_per_token",
    "snapshot_bytes_per_token",
]


def factor_bytes_per_token(spec: RecurrentStateSpec) -> int:
    """Total fp32 bytes stashed per verified token across all linear-attention layers.

    Each token stores ``u [HV, V]``, ``k [HV, K]``, ``g_cum [HV]``, and ``g [HV]`` in fp32.
    """
    if spec.ring:
        return 0
    floats_per_layer = spec.num_v_heads * (spec.value_head_dim + spec.key_head_dim + 2)
    return spec.num_layers * floats_per_layer * 4


def snapshot_bytes_per_token(spec: RecurrentStateSpec) -> int:
    """Bytes a naive per-token fp32 SSM snapshot would consume across all linear layers."""
    return spec.num_layers * spec.num_v_heads * spec.key_head_dim * spec.value_head_dim * 4


@dataclass(frozen=True, slots=True)
class LayerFactorBuffers:
    """Per-layer buffers indexed by flat verified row ``[0..max_rows)``."""

    stash_u: Tensor  # [max_rows, HV, V] fp32
    stash_k: Tensor  # [max_rows, HV, K] fp32
    stash_g_cum: Tensor  # [max_rows, HV] fp32
    stash_g: Tensor  # [max_rows, HV] fp32
    stash_x: Tensor  # [max_rows, conv_dim] in the dtype of the conv state


@dataclass(slots=True)
class PendingGDNCommit:
    """Delayed commit record queued after rejection sampling accepts ``m`` draft tokens."""

    state_slot: int
    accepted_rows: tuple[int, ...]


class LinearVerifyScratch:
    """Preallocated device buffers and delayed-commit ledger for hybrid GDN verify."""

    def __init__(
        self,
        spec: RecurrentStateSpec,
        *,
        max_verify_rows: int,
        device: str = "cpu",
        layer_ids: Sequence[int] | None = None,
    ) -> None:
        torch = require_torch()
        self.spec = spec
        self.max_verify_rows = require_int(max_verify_rows, "max_verify_rows", minimum=1)
        dev = torch.device(device)
        self._device = dev
        factor_rows = 0 if spec.ring else max_verify_rows
        ids = tuple(range(spec.num_layers)) if layer_ids is None else tuple(layer_ids)
        if len(ids) != spec.num_layers:
            raise ValueError(
                f"layer_ids length ({len(ids)}) must match spec.num_layers ({spec.num_layers})"
            )
        self._layer_ids: tuple[int, ...] = ids
        self._layer_id_to_idx: dict[int, int] = {lid: idx for idx, lid in enumerate(ids)}
        self._layers: tuple[LayerFactorBuffers, ...] = tuple(
            LayerFactorBuffers(
                stash_u=torch.empty(
                    (factor_rows, spec.num_v_heads, spec.value_head_dim),
                    dtype=torch.float32,
                    device=dev,
                ),
                stash_k=torch.empty(
                    (factor_rows, spec.num_v_heads, spec.key_head_dim),
                    dtype=torch.float32,
                    device=dev,
                ),
                stash_g_cum=torch.empty(
                    (factor_rows, spec.num_v_heads),
                    dtype=torch.float32,
                    device=dev,
                ),
                stash_g=torch.empty(
                    (factor_rows, spec.num_v_heads),
                    dtype=torch.float32,
                    device=dev,
                ),
                stash_x=torch.empty(
                    (max_verify_rows, spec.conv_dim),
                    dtype=spec.conv_dtype.torch_dtype,
                    device=dev,
                ),
            )
            for _ in range(spec.num_layers)
        )
        self._pending: dict[int, PendingGDNCommit] = {}
        if spec.ring:
            for buffers in self._layers:
                # A run may leave channels unused; what is committed there must not be garbage.
                buffers.stash_x.zero_()

    @property
    def device(self) -> object:
        """Device holding the preallocated factor buffers."""
        return self._device

    @property
    def total_bytes(self) -> int:
        """Exact VRAM/RAM bytes allocated by this scratch buffer."""
        conv_inputs = self.spec.conv_dtype.nbytes(self.spec.num_layers * self.spec.conv_dim)
        return self.max_verify_rows * (factor_bytes_per_token(self.spec) + conv_inputs)

    @property
    def compression_ratio_vs_snapshot(self) -> float:
        """How many times smaller factor buffers are than full fp32 state snapshots."""
        return snapshot_bytes_per_token(self.spec) / factor_bytes_per_token(self.spec)

    @property
    def has_any_pending(self) -> bool:
        """Return True if any state slot has an unapplied delayed commit."""
        return bool(self._pending)

    def layer(self, layer_index: int) -> LayerFactorBuffers:
        """Return preallocated factor buffers for 0-based ``layer_index``."""
        return self._layers[layer_index]

    def layer_by_id(self, layer_id: int) -> LayerFactorBuffers:
        """Return preallocated factor buffers for decoder ``layer_id``."""
        return self._layers[self._layer_id_to_idx[layer_id]]

    @property
    def pending(self) -> tuple[PendingGDNCommit, ...]:
        """The commits that are not applied yet."""
        return tuple(self._pending.values())

    def queue_commit(self, state_slot: int, accepted_rows: tuple[int, ...]) -> None:
        """Queue a delayed commit for ``state_slot`` (applied before the next step runs)."""
        if state_slot > 0 and accepted_rows:
            self._pending[state_slot] = PendingGDNCommit(state_slot, accepted_rows)

    def commit_layer(
        self,
        layer_id: int,
        ops: LinearAttentionOps,
        state: RecurrentStateBuffers,
        slots: Tensor,
        counts: Tensor,
        rows: Tensor,
    ) -> None:
        """Commit ``rows[r, :counts[r]]`` of the last verify step into the state ``slots[r]``."""
        buffers = self.layer_by_id(layer_id)
        if not self.spec.ring:
            ops.gated_delta_commit_factors(
                state.ssm_state,
                slots,
                counts,
                rows,
                buffers.stash_u,
                buffers.stash_k,
                buffers.stash_g_cum,
                buffers.stash_g,
                mode="replay",
            )
        ops.causal_conv1d_commit(state.conv_state, slots, counts, rows, buffers.stash_x)

    def pop_pending(self, state_slot: int) -> PendingGDNCommit | None:
        """Pop and return any pending delayed commit for ``state_slot``."""
        return self._pending.pop(state_slot, None)

    def discard_all(self) -> None:
        """Drop every pending commit: the caller has applied them."""
        self._pending.clear()

    def discard_slot(self, state_slot: int) -> None:
        """Drop any unapplied delayed commit for a finished or aborted ``state_slot``."""
        self._pending.pop(state_slot, None)

    def has_pending(self, state_slot: int) -> bool:
        """Return True if ``state_slot`` has an unapplied delayed commit."""
        return state_slot in self._pending

    def make_step_view(self) -> LinearVerifyStepAdapter:
        """Build a per-step adapter carrying any pending delayed commits into forward."""
        return LinearVerifyStepAdapter(scratch=self, commits=self.pending)

    def make_graph_view(self) -> LinearVerifyStepAdapter:
        """Build the adapter of a captured step, before which every commit is applied."""
        return LinearVerifyStepAdapter(scratch=self, commits=())

    def flush_all(
        self,
        ops: LinearAttentionOps,
        state_buffers: Mapping[int, RecurrentStateBuffers],
    ) -> None:
        """Eagerly flush every pending delayed commit into ``state_buffers`` across all layers."""
        if not self._pending:
            return
        view = self.make_step_view()
        torch = require_torch()
        dummy_slots = torch.empty((0,), dtype=torch.int32, device=self._device)
        for layer_id in self._layer_ids:
            buf = state_buffers.get(layer_id)
            if buf is not None:
                view.flush_layer_commits(layer_id, ops, buf, dummy_slots)
        view.finish_flushes()


class LinearVerifyStepAdapter:
    """Implements :class:`~ayaka.ops.linear_attention.LinearVerifyStepView` for one step."""

    def __init__(
        self,
        *,
        scratch: LinearVerifyScratch,
        commits: tuple[PendingGDNCommit, ...],
    ) -> None:
        self._scratch = scratch
        self._commits = commits
        self._slots_t: Tensor | None = None
        self._counts_t: Tensor | None = None
        self._rows_t: Tensor | None = None
        if commits:
            torch = require_torch()
            max_m = max(len(c.accepted_rows) for c in commits)
            dev = scratch.device
            slots = [c.state_slot for c in commits]
            counts = [len(c.accepted_rows) for c in commits]
            rows = [list(c.accepted_rows) + [0] * (max_m - len(c.accepted_rows)) for c in commits]
            self._slots_t = torch.tensor(slots, dtype=torch.int32, device=dev)
            self._counts_t = torch.tensor(counts, dtype=torch.int32, device=dev)
            self._rows_t = torch.tensor(rows, dtype=torch.int32, device=dev)

    def flush_layer_commits(
        self,
        layer_id: int,
        ops: LinearAttentionOps,
        state: RecurrentStateBuffers,
        state_slots: Tensor,
    ) -> None:
        """Commit every pending delayed verify record into ``state`` for ``layer_id``."""
        del state_slots
        if (
            not self._commits
            or self._slots_t is None
            or self._counts_t is None
            or self._rows_t is None
        ):
            return
        self._scratch.commit_layer(
            layer_id, ops, state, self._slots_t, self._counts_t, self._rows_t
        )

    def factor_buffers(self, layer_id: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        fb = self._scratch.layer_by_id(layer_id)
        return fb.stash_u, fb.stash_k, fb.stash_g_cum, fb.stash_g

    def conv_inputs(self, layer_id: int) -> Tensor:
        return self._scratch.layer_by_id(layer_id).stash_x

    def finish_flushes(self) -> None:
        """Clear every commit that was flushed during this forward pass."""
        for commit in self._commits:
            self._scratch.pop_pending(commit.state_slot)
