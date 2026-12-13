"""Preallocated fp32 factor-buffer scratch for zero-mutation GDN speculative verification.

Stores only ``(u, k, G_cum, g)`` per verified token across all linear-attention layers instead
of full ``[HV, K, V]`` state snapshots — ~63.75x smaller VRAM footprint (e.g. 18.1 MiB vs
1.125 GiB for D=8 on Qwen3.8-27B's 48 GDN layers). Supports SpecLA-style delayed commit where
accepted rows are committed on the next step's prologue.

Importing this module does not import torch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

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


def _conv_tail_from_verify(
    prev_conv: Tensor,
    req_x: Tensor,
    accepted_len: int,
    kernel_size: int,
) -> Tensor:
    """Construct exact ``[conv_dim, K]`` conv ring buffer after ``accepted_len`` rows."""
    torch = require_torch()
    if accepted_len >= kernel_size:
        return (
            req_x[accepted_len - kernel_size : accepted_len]
            .transpose(0, 1)
            .to(prev_conv.dtype)
            .contiguous()
        )
    take_prev = kernel_size - accepted_len
    tail_x = req_x[:accepted_len].transpose(0, 1).to(prev_conv.dtype)
    return torch.cat([prev_conv[:, -take_prev:], tail_x], dim=-1).contiguous()


def factor_bytes_per_token(spec: RecurrentStateSpec) -> int:
    """Total fp32 bytes stashed per verified token across all linear-attention layers.

    Each token stores ``u [HV, V]``, ``k [HV, K]``, ``g_cum [HV]``, and ``g [HV]`` in fp32.
    """
    floats_per_layer = spec.num_v_heads * (spec.value_head_dim + spec.key_head_dim + 2)
    return spec.num_layers * floats_per_layer * 4


def snapshot_bytes_per_token(spec: RecurrentStateSpec) -> int:
    """Bytes a naive per-token fp32 SSM snapshot would consume across all linear layers."""
    return spec.num_layers * spec.num_v_heads * spec.key_head_dim * spec.value_head_dim * 4


@dataclass(frozen=True, slots=True)
class LayerFactorBuffers:
    """Per-layer fp32 factor-buffer views indexed by flat verified row ``[0..max_rows)``."""

    stash_u: Tensor      # [max_rows, HV, V] fp32
    stash_k: Tensor      # [max_rows, HV, K] fp32
    stash_g_cum: Tensor  # [max_rows, HV] fp32
    stash_g: Tensor      # [max_rows, HV] fp32


def _empty_conv_tails() -> dict[int, Tensor]:
    return {}


@dataclass(slots=True)
class PendingGDNCommit:
    """Delayed commit record queued after rejection sampling accepts ``m`` draft tokens."""

    state_slot: int
    accepted_rows: tuple[int, ...]
    conv_tail: Tensor | None = None
    conv_tails_by_layer: dict[int, Tensor] = field(default_factory=_empty_conv_tails)


class LinearVerifyScratch:
    """Preallocated device factor buffers and delayed-commit ledger for hybrid GDN verify."""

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
                    (max_verify_rows, spec.num_v_heads, spec.value_head_dim),
                    dtype=torch.float32,
                    device=dev,
                ),
                stash_k=torch.empty(
                    (max_verify_rows, spec.num_v_heads, spec.key_head_dim),
                    dtype=torch.float32,
                    device=dev,
                ),
                stash_g_cum=torch.empty(
                    (max_verify_rows, spec.num_v_heads),
                    dtype=torch.float32,
                    device=dev,
                ),
                stash_g=torch.empty(
                    (max_verify_rows, spec.num_v_heads),
                    dtype=torch.float32,
                    device=dev,
                ),
            )
            for _ in range(spec.num_layers)
        )
        self._pending: dict[int, PendingGDNCommit] = {}
        # Latest verify step's conv inputs per layer_id for exact delayed conv_state advance.
        self._last_conv: dict[int, tuple[Tensor, Tensor, tuple[int, ...], tuple[int, ...]]] = {}

    @property
    def device(self) -> object:
        """Device holding the preallocated factor buffers."""
        return self._device

    @property
    def total_bytes(self) -> int:
        """Exact VRAM/RAM bytes allocated by this scratch buffer."""
        return self.max_verify_rows * factor_bytes_per_token(self.spec)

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

    def record_conv_inputs(
        self,
        layer_id: int,
        prev_conv: Tensor,
        mixed_raw: Tensor,
        cu_seqlens: Tensor,
        state_slots: Tensor,
    ) -> None:
        """Capture pre-verify conv ring buffers and inputs for ``layer_id``."""
        cu = tuple(int(x) for x in cast("list[int]", cu_seqlens.detach().cpu().tolist()))  # pyright: ignore[reportUnknownMemberType]
        slots = tuple(int(x) for x in cast("list[int]", state_slots.detach().cpu().tolist()))  # pyright: ignore[reportUnknownMemberType]
        self._last_conv[layer_id] = (prev_conv.detach(), mixed_raw.detach().clone(), cu, slots)

    def queue_commit(
        self,
        state_slot: int,
        accepted_rows: tuple[int, ...],
        *,
        conv_tail: Tensor | None = None,
        req_index_in_verify: int | None = None,
    ) -> None:
        """Queue a delayed commit for ``state_slot`` (applied before the next verify/decode)."""
        if state_slot <= 0 or not accepted_rows:
            return
        conv_tails_by_layer: dict[int, Tensor] = {}
        accepted_len = len(accepted_rows)
        for layer_id, (prev_conv, mixed_raw, cu, slots) in self._last_conv.items():
            req_idx = req_index_in_verify
            if req_idx is None:
                for idx, s in enumerate(slots):
                    if s == state_slot:
                        req_idx = idx
                        break
            if req_idx is None or req_idx >= len(slots) or slots[req_idx] != state_slot:
                continue
            start = cu[req_idx]
            stop = cu[req_idx + 1]
            req_x = mixed_raw[start:stop]
            conv_tails_by_layer[layer_id] = _conv_tail_from_verify(
                prev_conv[req_idx], req_x, accepted_len, self.spec.conv_kernel_size
            )
        self._pending[state_slot] = PendingGDNCommit(
            state_slot=state_slot,
            accepted_rows=accepted_rows,
            conv_tail=conv_tail,
            conv_tails_by_layer=conv_tails_by_layer,
        )

    def pop_pending(self, state_slot: int) -> PendingGDNCommit | None:
        """Pop and return any pending delayed commit for ``state_slot``."""
        return self._pending.pop(state_slot, None)

    def discard_slot(self, state_slot: int) -> None:
        """Drop any unapplied delayed commit for a finished or aborted ``state_slot``."""
        self._pending.pop(state_slot, None)

    def has_pending(self, state_slot: int) -> bool:
        """Return True if ``state_slot`` has an unapplied delayed commit."""
        return state_slot in self._pending

    def make_step_view(self) -> LinearVerifyStepAdapter:
        """Build a per-step adapter carrying any pending delayed commits into forward."""
        return LinearVerifyStepAdapter(
            scratch=self,
            commits=tuple(self._pending.values()),
        )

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
        fb = self._scratch.layer_by_id(layer_id)
        ops.gated_delta_commit_factors(
            state.ssm_state,
            self._slots_t,
            self._counts_t,
            self._rows_t,
            fb.stash_u,
            fb.stash_k,
            fb.stash_g_cum,
            fb.stash_g,
            mode="replay",
        )
        for commit in self._commits:
            tail = commit.conv_tails_by_layer.get(layer_id)
            if tail is not None:
                state.conv_state[commit.state_slot].copy_(tail)

    def factor_buffers(self, layer_id: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        fb = self._scratch.layer_by_id(layer_id)
        return fb.stash_u, fb.stash_k, fb.stash_g_cum, fb.stash_g

    def record_conv_inputs(
        self,
        layer_id: int,
        prev_conv: Tensor,
        mixed_raw: Tensor,
        cu_seqlens: Tensor,
        state_slots: Tensor,
    ) -> None:
        self._scratch.record_conv_inputs(layer_id, prev_conv, mixed_raw, cu_seqlens, state_slots)

    def finish_flushes(self) -> None:
        """Clear every commit that was flushed during this forward pass."""
        for commit in self._commits:
            self._scratch.pop_pending(commit.state_slot)
