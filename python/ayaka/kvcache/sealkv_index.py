"""Resident GPU Group Index, GQA Round-Robin Ranker, Guard, and Tiered Executor for SealKV Tiered.

Each 128-token cold group (8 SealKV blocks) is indexed ONCE at sealing time from the
dequantized (post-seal) K/V records so index statistics live in the exact same coordinate
space as the cold attention decode kernel.

Packed 16-byte-aligned binary ABI (for ``head_dim = D``, ``Q = D // 2``; exact 144/224/288 B
at ``D = 128``), shared verbatim with ``csrc/include/ayaka_sealkv_tiered.cuh``:

- ``[0 .. Q)``             ``center_k_q4``    (INT4 offset-binary +8, range [-7..7])
- ``[Q .. Q+2)``           ``center_k_scale`` (FP16)
- ``[Q+2 .. 2Q+2)``        ``anchor_k_q4``    (furthest key from center, INT4 +8)
- ``[2Q+2 .. 2Q+4)``       ``anchor_k_scale`` (FP16)
- ``[2Q+4 .. 2Q+6)``       ``r_k``            (FP16 Euclidean radius rounded UP)
- ``[2Q+6 .. 2Q+8)``       ``tok_count``      (uint16 valid tokens in 0..128)
- ``[2Q+8 .. 2Q+12)``      ``dca_chunk_id``   (int32 DCA chunk index)
- ``[2Q+12 .. 2Q+16)``     ``flags``          (uint32: bit0=has_tail, bit1=has_box4)
- ``[2Q+16 .. 3Q+16)``     ``mean_v_q4``      (INT4 +8, present when entry >= tail)
- ``[3Q+16 .. 3Q+18)``     ``mean_v_scale``   (FP16)
- ``[3Q+18 .. 3Q+20)``     ``r_v``            (FP16 max ||v - mean_v||_2 rounded UP)
- ``[3Q+20 .. 3Q+22)``     ``eps_v``          (FP16 ||true_mean_v - mean_v||_2 rounded UP)
- ``[3Q+22 .. 3Q+24)``     ``hw_k_scale``     (FP16 conservative box scale rounded UP)
- ``[3Q+24 .. 3Q+32)``     ``pad_tail``       (8 zero bytes)
- ``[3Q+32 .. 4Q+32)``     ``hw_k_u4``        (UINT4 half-width box [0..15] rounded UP)

Importing this module does not import torch.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from ayaka.kvcache.sealkv import (
    SealKVSpec,
    sealkv_record_bytes,
    sealkv_unseal_reference,
)
from ayaka.kvcache.sealkv_tiered_memory import (
    SEALKV_TIERED_GROUP_BLOCKS,
    SEALKV_TIERED_GROUP_TOKENS,
    sealkv_tiered_entry_bytes,
)
from ayaka.ops.sealkv_tiered import (
    PartialAttentionState,
    empty_partial,
    finalize_partial,
    merge_partials_fp32,
    partial_from_scores,
)
from ayaka.utils.torch_utils import require_torch, resolve_device
from ayaka.utils.validation import require_int, require_number

if TYPE_CHECKING:
    from torch import Tensor

    from ayaka.configs.model import DualChunkAttentionConfig
    from ayaka.kvcache.sealkv_host_tier import ActiveColdSlabStore

__all__ = [
    "SEALKV_TIERED_FLAG_HAS_BOX4",
    "SEALKV_TIERED_FLAG_HAS_TAIL",
    "GroupIndexPool",
    "GroupSelection",
    "GuardDecision",
    "GuardPolicy",
    "IndexLayout",
    "ReadMode",
    "TieredAttendStats",
    "TieredSealKVExecutor",
    "sealkv_tiered_index_entry_bytes",
    "sealkv_tiered_slab_decode_reference",
]

type GuardPolicy = Literal["certified", "certified_mass", "certified_tail", "calibrated"]
type ReadMode = Literal["full", "guard", "tail", "drop"]
type IndexLayout = Literal["compact", "tail", "guard_box4"]

SEALKV_TIERED_FLAG_HAS_TAIL: Final[int] = 1
SEALKV_TIERED_FLAG_HAS_BOX4: Final[int] = 2


def sealkv_tiered_index_entry_bytes(head_dim: int, layout: IndexLayout = "guard_box4") -> int:
    """Return 16-byte-aligned binary ABI size of one ``(layer, kv_head, slot)`` index entry."""
    return sealkv_tiered_entry_bytes(head_dim, layout)


def _mask_partial_heads(part: PartialAttentionState, active_q: Tensor) -> PartialAttentionState:
    """Keep ``part`` on query heads where ``active_q`` is True and zero inactive heads."""
    torch = require_torch(capability="sealkv_tiered")
    return PartialAttentionState(
        u=torch.where(active_q.unsqueeze(-1), part.u, torch.zeros_like(part.u)),
        m=torch.where(active_q, part.m, torch.full_like(part.m, float("-inf"))),
        l=torch.where(active_q, part.l, torch.zeros_like(part.l)),
    )


def _l2_norm(x: Tensor, *, keepdim: bool = False) -> Tensor:
    """Strictly typed Euclidean norm along the last dimension."""
    return x.square().sum(dim=-1, keepdim=keepdim).sqrt()


def _round_up_fp16(x: Tensor) -> Tensor:
    torch = require_torch(capability="sealkv_tiered")
    h = x.half()
    return torch.where(
        h.float() < x,
        torch.nextafter(h, torch.full_like(h, float("inf"))),
        h,
    )


def _pack_sym_q4(x: Tensor) -> tuple[Tensor, Tensor]:
    """Pack ``[..., D]`` FP32 vectors into offset-binary INT4 (``[-7..7] + 8``) + FP16 scale."""
    torch = require_torch(capability="sealkv_tiered")
    step = (x.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-6).half()
    code = (x / step.float()).round().clamp(-7, 7).to(torch.int32) + 8
    code_u8 = code.to(torch.uint8)
    packed = (code_u8[..., 0::2] & 0x0F) | ((code_u8[..., 1::2] & 0x0F) << 4)
    return packed.contiguous(), step.squeeze(-1).contiguous()


def _unpack_sym_q4(packed: Tensor, scale: Tensor, head_dim: int) -> Tensor:
    torch = require_torch(capability="sealkv_tiered")
    lo = (packed & 0x0F).to(torch.int32) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int32) - 8
    vals = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], head_dim).float()
    return vals * scale.float().unsqueeze(-1)


def _pack_ceil_u4(delta: Tensor) -> tuple[Tensor, Tensor]:
    """Conservatively pack non-negative ``[..., D]`` deviations rounding UP (dequant >= delta)."""
    torch = require_torch(capability="sealkv_tiered")
    amax = delta.clamp_min(0.0).amax(dim=-1, keepdim=True)
    raw_step = (amax / 15.0).clamp_min(1e-6)
    step = _round_up_fp16(raw_step)
    code = torch.ceil(delta.clamp_min(0.0) / step.float()).clamp(0, 15).to(torch.uint8)
    packed = (code[..., 0::2] & 0x0F) | ((code[..., 1::2] & 0x0F) << 4)
    return packed.contiguous(), step.squeeze(-1).contiguous()


def _unpack_ceil_u4(packed: Tensor, scale: Tensor, head_dim: int) -> Tensor:
    torch = require_torch(capability="sealkv_tiered")
    lo = (packed & 0x0F).to(torch.float32)
    hi = ((packed >> 4) & 0x0F).to(torch.float32)
    vals = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], head_dim)
    return vals * scale.float().unsqueeze(-1)


def _select_gqa_round_robin(rank: Tensor, valid_mask: Tensor, budget: int) -> Tensor:
    """Select up to ``budget`` group indices per ``(batch, kv_head)`` via fair GQA round-robin.

    Args:
        rank: ``[batch, Hkv, group_size, M]`` float32 scores (``-inf`` for invalid groups).
        valid_mask: ``[batch, M]`` bool mask of non-padding candidate slots.
        budget: Maximum groups selected per KV head.

    Returns:
        ``[batch, Hkv, K]`` long indices into ``0..M-1`` (sorted ascending per KV head),
        where ``K = min(budget, M)``.
    """
    torch = require_torch(capability="sealkv_tiered")
    batch, h_kv, _group_size, num_groups = rank.shape
    k_out = min(budget, num_groups)
    dev = rank.device
    out = torch.zeros((batch, h_kv, k_out), dtype=torch.long, device=dev)
    if k_out == 0:
        return out

    masked_rank = torch.where(
        valid_mask[:, None, None, :], rank, torch.full_like(rank, float("-inf"))
    )
    for b in range(batch):
        for h in range(h_kv):
            r_bh = masked_rank[b, h]  # [group_size, M]
            order = r_bh.argsort(dim=1, descending=True, stable=True)[:, :k_out].T.flatten()
            priority = torch.full((num_groups,), order.numel(), device=dev, dtype=torch.long)
            priority.scatter_reduce_(
                0, order, torch.arange(order.numel(), device=dev, dtype=torch.long), reduce="amin"
            )
            chosen = priority.topk(k_out, largest=False).indices.sort().values
            out[b, h] = chosen
    return out


@dataclass(frozen=True, slots=True)
class GroupSelection:
    """Output of scoring resident GPU indices and picking per-KV-head candidate groups."""

    selected_positions: Tensor  # [batch, Hkv, K] indices into candidate_slots dim
    selected_slots: Tensor  # [batch, Hkv, K] physical slots (0 = pad)
    selected_tok_counts: Tensor  # [batch, Hkv, K] uint16/int32 token counts
    s_center: Tensor  # [batch, Hq, M] center logits
    rank: Tensor  # [batch, Hq, M] center + anchor rank scores
    upper: Tensor  # [batch, Hq, M] certified logit upper bounds (min(box4, sphere))
    lower: Tensor  # [batch, Hq, M] certified logit lower bounds
    tok_counts: Tensor  # [batch, Hkv, M] token counts of all candidate slots


@dataclass(frozen=True, slots=True)
class GuardDecision:
    """Result of evaluating the certified or calibrated SealKV Tiered guard."""

    passed: bool
    passed_q: Tensor  # [batch, Hq] per-query-head pass mask
    use_tail_q: Tensor  # [batch, Hq] query heads authorized to merge tail_partial
    mass_hi: Tensor  # [batch, Hq] certified worst-case missing mass
    err_tail_hi: Tensor | None  # [batch, Hq] certified L2 output error bound for tail
    est_miss: Tensor  # [batch, Hq] calibrated rank-estimated missing mass
    tail_partial: PartialAttentionState | None


@dataclass(frozen=True, slots=True)
class TieredAttendStats:
    """Telemetry recorded by one tiered SealKV Tiered decode/attention step.

    ``max_mass_hi``, ``max_est_miss``, and ``max_err_tail_hi`` reflect the final
    post-fallback state; ``pre_fallback_*`` retain the last pre-fallback evaluation.
    """

    mode: ReadMode
    guard_policy: GuardPolicy
    groups_total: int
    groups_read_max: int
    # Totals count (request row, KV head, group) triples, excluding padding.
    groups_requested_total: int
    groups_read_total: int
    escalations: int
    full_fallback: bool
    max_mass_hi: float
    max_est_miss: float
    max_err_tail_hi: float | None
    pre_fallback_max_mass_hi: float = 0.0
    pre_fallback_max_est_miss: float = 0.0
    pre_fallback_max_err_tail_hi: float | None = None


class GroupIndexPool:
    """Resident GPU binary-ABI index pool for SealKV Tiered cold groups.

    Stores ``entries[num_layers, num_kv_heads, max_slots, entry_bytes]`` as packed ``uint8``.
    Slot ``0`` is reserved as an all-zero padding sentinel.
    """

    def __init__(
        self,
        spec: SealKVSpec,
        *,
        max_slots: int,
        layout: IndexLayout = "guard_box4",
        device: object = "cpu",
    ) -> None:
        require_int(max_slots, "max_slots", minimum=2)
        torch = require_torch(capability="sealkv_tiered")
        dev = resolve_device(device)

        self._torch = torch
        self._spec = spec
        self._device = dev
        self._max_slots = max_slots
        self._layout: IndexLayout = layout
        self._entry_bytes = sealkv_tiered_index_entry_bytes(spec.head_dim, layout)
        self._q = spec.head_dim // 2
        self._entries: Tensor = torch.zeros(
            (spec.num_layers, spec.num_kv_heads, max_slots, self._entry_bytes),
            dtype=torch.uint8,
            device=dev,
        )

    @property
    def spec(self) -> SealKVSpec:
        return self._spec

    @property
    def layout(self) -> IndexLayout:
        return self._layout

    @property
    def entry_bytes(self) -> int:
        return self._entry_bytes

    @property
    def max_slots(self) -> int:
        return self._max_slots

    @property
    def nbytes(self) -> int:
        return int(self._entries.nbytes)

    @property
    def entries_tensor(self) -> Tensor:
        """Raw packed binary-ABI buffer ``[num_layers, num_kv_heads, max_slots, entry_bytes]``."""
        return self._entries

    def layer_entries(self, layer_idx: int) -> Tensor:
        """Return ``[num_kv_heads, max_slots, entry_bytes]`` view for ``layer_idx``."""
        return self._entries[layer_idx]

    @property
    def has_tail(self) -> bool:
        return self._layout in ("tail", "guard_box4")

    @property
    def has_box4(self) -> bool:
        return self._layout == "guard_box4"

    def build_from_keys_values(
        self,
        layer_idx: int,
        slots: Sequence[int] | Tensor,
        keys: Tensor,
        values: Tensor,
        *,
        tok_counts: Sequence[int] | Tensor | None = None,
        dca_chunk_ids: Sequence[int] | Tensor | None = None,
    ) -> None:
        """Build packed binary index entries for ``G`` groups from dequantized ``K/V``.

        Args:
            layer_idx: Layer index in ``[0, num_layers)``.
            slots: ``G`` destination slot indices in ``[1, max_slots - 1]``.
            keys: ``[G, 128, num_kv_heads, head_dim]`` post-seal dequantized keys.
            values: ``[G, 128, num_kv_heads, head_dim]`` post-seal dequantized values.
            tok_counts: Optional ``[G]`` valid token counts in ``1..128`` (defaults to 128).
            dca_chunk_ids: Optional ``[G]`` DCA chunk IDs (defaults to 0).
        """
        torch = self._torch
        num_groups, group_toks, h_kv, head_dim = keys.shape
        if (
            group_toks != SEALKV_TIERED_GROUP_TOKENS
            or h_kv != self._spec.num_kv_heads
            or head_dim != self._spec.head_dim
        ):
            raise ValueError(
                f"expected keys shape [G, {SEALKV_TIERED_GROUP_TOKENS}, {self._spec.num_kv_heads}, "
                f"{self._spec.head_dim}], got {tuple(keys.shape)}"
            )
        if values.shape != keys.shape:
            raise ValueError("values must match keys shape")

        slot_t: Tensor = (
            torch.tensor(list(slots), device=self._device, dtype=torch.long)
            if isinstance(slots, Sequence)
            else slots.to(device=self._device, dtype=torch.long)
        )
        if slot_t.numel() != num_groups:
            raise ValueError("slots length must match num_groups")
        if num_groups == 0:
            return
        if int(slot_t.min().item()) <= 0 or int(slot_t.max().item()) >= self._max_slots:
            raise ValueError("group index slot out of valid range [1, max_slots - 1]")

        counts_t: Tensor = (
            torch.full(
                (num_groups,), SEALKV_TIERED_GROUP_TOKENS, dtype=torch.int32, device=self._device
            )
            if tok_counts is None
            else (
                torch.tensor(list(tok_counts), device=self._device, dtype=torch.int32)
                if isinstance(tok_counts, Sequence)
                else tok_counts.to(device=self._device, dtype=torch.int32)
            )
        )
        dca_t: Tensor = (
            torch.zeros((num_groups,), dtype=torch.int32, device=self._device)
            if dca_chunk_ids is None
            else (
                torch.tensor(list(dca_chunk_ids), device=self._device, dtype=torch.int32)
                if isinstance(dca_chunk_ids, Sequence)
                else dca_chunk_ids.to(device=self._device, dtype=torch.int32)
            )
        )

        # Transpose to [Hkv, G, 128, D] in FP32 on index device
        kf = keys.to(device=self._device, dtype=torch.float32).permute(2, 0, 1, 3).contiguous()
        vf = values.to(device=self._device, dtype=torch.float32).permute(2, 0, 1, 3).contiguous()

        # Mask out any padding tail tokens when tok_count < 128
        tok_idx = torch.arange(SEALKV_TIERED_GROUP_TOKENS, device=self._device)[None, :]  # [1, 128]
        valid_tok = tok_idx < counts_t[:, None]  # [G, 128]
        valid_f = valid_tok.float()[None, :, :, None]  # [1, G, 128, 1]
        denom = counts_t.clamp_min(1).float()[None, :, None]  # [1, G, 1]

        k_mean = (kf * valid_f).sum(dim=2) / denom  # [Hkv, G, D]
        ck_packed, ck_scale = _pack_sym_q4(k_mean)
        ck_rec = _unpack_sym_q4(ck_packed, ck_scale, head_dim)

        diff = (kf - ck_rec.unsqueeze(2)) * valid_f  # [Hkv, G, 128, D]
        dists = _l2_norm(diff)  # [Hkv, G, 128]
        dists = torch.where(valid_tok[None, :, :], dists, torch.full_like(dists, -1.0))
        rad_k, far_ix = dists.max(dim=-1)  # [Hkv, G]
        rad_k_f16 = _round_up_fp16(rad_k.clamp_min(0.0))

        # Gather furthest anchor key per (head, group)
        gather_ix = far_ix.unsqueeze(-1).unsqueeze(-1).expand(h_kv, num_groups, 1, head_dim)
        anchor_k = kf.gather(2, gather_ix).squeeze(2)  # [Hkv, G, D]
        ak_packed, ak_scale = _pack_sym_q4(anchor_k)

        q = self._q
        packed = torch.zeros(
            (h_kv, num_groups, self._entry_bytes), dtype=torch.uint8, device=self._device
        )
        packed[:, :, 0:q].copy_(ck_packed)
        packed[:, :, q : q + 2].copy_(ck_scale.view(torch.uint8).reshape(h_kv, num_groups, 2))
        packed[:, :, q + 2 : 2 * q + 2].copy_(ak_packed)
        packed[:, :, 2 * q + 2 : 2 * q + 4].copy_(
            ak_scale.view(torch.uint8).reshape(h_kv, num_groups, 2)
        )
        packed[:, :, 2 * q + 4 : 2 * q + 6].copy_(
            rad_k_f16.view(torch.uint8).reshape(h_kv, num_groups, 2)
        )
        counts_u16 = counts_t.to(torch.uint16).unsqueeze(0).expand(h_kv, num_groups).contiguous()
        packed[:, :, 2 * q + 6 : 2 * q + 8].copy_(
            counts_u16.view(torch.uint8).reshape(h_kv, num_groups, 2)
        )
        dca_i32 = dca_t.unsqueeze(0).expand(h_kv, num_groups).contiguous()
        packed[:, :, 2 * q + 8 : 2 * q + 12].copy_(
            dca_i32.view(torch.uint8).reshape(h_kv, num_groups, 4)
        )
        flags_val = (SEALKV_TIERED_FLAG_HAS_TAIL if self.has_tail else 0) | (
            SEALKV_TIERED_FLAG_HAS_BOX4 if self.has_box4 else 0
        )
        flags_u32 = torch.full(
            (h_kv, num_groups), flags_val, dtype=torch.int32, device=self._device
        )
        packed[:, :, 2 * q + 12 : 2 * q + 16].copy_(
            flags_u32.view(torch.uint8).reshape(h_kv, num_groups, 4)
        )

        if self.has_tail:
            v_true_mean = (vf * valid_f).sum(dim=2) / denom
            vm_packed, vm_scale = _pack_sym_q4(v_true_mean)
            vm_rec = _unpack_sym_q4(vm_packed, vm_scale, head_dim)
            eps_v = _round_up_fp16(_l2_norm(v_true_mean - vm_rec))
            v_diff = (vf - vm_rec.unsqueeze(2)) * valid_f
            r_v = _round_up_fp16(_l2_norm(v_diff).amax(dim=-1))

            off_v = 2 * q + 16
            packed[:, :, off_v : off_v + q].copy_(vm_packed)
            packed[:, :, off_v + q : off_v + q + 2].copy_(
                vm_scale.view(torch.uint8).reshape(h_kv, num_groups, 2)
            )
            packed[:, :, off_v + q + 2 : off_v + q + 4].copy_(
                r_v.view(torch.uint8).reshape(h_kv, num_groups, 2)
            )
            packed[:, :, off_v + q + 4 : off_v + q + 6].copy_(
                eps_v.view(torch.uint8).reshape(h_kv, num_groups, 2)
            )

        if self.has_box4:
            max_abs_dev = diff.abs().amax(dim=2)  # [Hkv, G, D]
            hw_packed, hw_scale = _pack_ceil_u4(max_abs_dev)
            packed[:, :, 3 * q + 22 : 3 * q + 24].copy_(
                hw_scale.view(torch.uint8).reshape(h_kv, num_groups, 2)
            )
            packed[:, :, 3 * q + 32 : 4 * q + 32].copy_(hw_packed)

        self._entries[layer_idx, :, slot_t] = packed

    def build_from_sealed(
        self,
        layer_idx: int,
        slots: Sequence[int] | Tensor,
        sealed_k: Tensor,
        sealed_v: Tensor,
        signs: Tensor,
        block_ids: Tensor,
        *,
        tok_counts: Sequence[int] | Tensor | None = None,
        dca_chunk_ids: Sequence[int] | Tensor | None = None,
    ) -> None:
        """Build resident index entries directly from sealed SealKV K/V records.

        Uses the fused CUDA ``ayaka_sealkv_tiered_build_group_index`` kernel when built and running
        on CUDA, falling back to exact PyTorch unseal + pack otherwise.
        """
        from ayaka.ops.sealkv_tiered import validate_group_index_inputs

        torch = self._torch
        if not 0 <= layer_idx < self._spec.num_layers:
            raise ValueError("layer_idx out of range")
        if block_ids.ndim != 2 or block_ids.shape[1] != SEALKV_TIERED_GROUP_BLOCKS:
            raise ValueError("expected block_ids shape [groups, 8]")
        num_groups = int(block_ids.shape[0])
        if num_groups == 0:
            return
        if sealed_k.ndim != 3 or signs.shape != (self._spec.head_dim,):
            raise ValueError("invalid sealed cache or signs shape")
        for records, width in (
            (sealed_k, self._spec.k_record_bytes),
            (sealed_v, self._spec.v_record_bytes),
        ):
            if (
                records.shape != (sealed_k.shape[0], self._spec.num_kv_heads, width)
                or records.dtype != torch.uint8
                or records.device != sealed_k.device
            ):
                raise ValueError("invalid sealed cache records")

        def metadata(value: Sequence[int] | Tensor | None, default: int) -> Tensor:
            if value is None:
                return torch.full((num_groups,), default, device=self._device, dtype=torch.int32)
            return (
                torch.tensor(list(value), device=self._device)
                if isinstance(value, Sequence)
                else value.to(device=self._device).contiguous()
            )

        slot_t = metadata(slots, 0)
        counts_t = metadata(tok_counts, SEALKV_TIERED_GROUP_TOKENS)
        dca_t = metadata(dca_chunk_ids, 0)
        block_ids = block_ids.to(device=self._device)

        if self._device.type == "cuda" and sealed_k.is_cuda:
            from ayaka.ops.backends.cuda import kernels as cuda_kernels

            if cuda_kernels.has_sealkv_tiered():
                cuda_kernels.sealkv_tiered_build_group_index(
                    sealed_k,
                    sealed_v,
                    signs,
                    block_ids,
                    slot_t,
                    counts_t,
                    dca_t,
                    self._entries[layer_idx],
                    head_dim=self._spec.head_dim,
                    k_format=self._spec.native_format(self._spec.k_bits),
                    v_format=self._spec.native_format(self._spec.v_bits),
                )
                return

        # Pure PyTorch fallback: exact unseal of the 8 blocks per group, then pack index.
        validate_group_index_inputs(
            block_ids,
            slot_t,
            counts_t,
            dca_t,
            max_slots=self._max_slots,
            num_blocks=sealed_k.shape[0],
        )
        flat_ids = block_ids.reshape(-1).long()
        k_rec = sealkv_unseal_reference(
            sealed_k[flat_ids],
            signs,
            head_dim=self._spec.head_dim,
            bits=self._spec.k_bits,
            dtype=torch.float32,
            codec=self._spec.codec,
        ).reshape(
            num_groups, SEALKV_TIERED_GROUP_TOKENS, self._spec.num_kv_heads, self._spec.head_dim
        )
        v_rec = sealkv_unseal_reference(
            sealed_v[flat_ids],
            signs,
            head_dim=self._spec.head_dim,
            bits=self._spec.v_bits,
            dtype=torch.float32,
            codec=self._spec.codec,
        ).reshape(
            num_groups, SEALKV_TIERED_GROUP_TOKENS, self._spec.num_kv_heads, self._spec.head_dim
        )
        self.build_from_keys_values(
            layer_idx,
            slot_t.long(),
            k_rec,
            v_rec,
            tok_counts=counts_t.to(torch.int32),
            dca_chunk_ids=dca_t,
        )

    def unpack_entries(self, layer_idx: int, slots: Tensor) -> dict[str, Tensor]:
        """Decode packed entries for ``slots`` ``[batch, M]`` into structured FP32 tensors.

        Returns tensors with leading dimensions ``[batch, Hkv, M, ...]``.
        """
        torch = self._torch
        batch, m_cnt = int(slots.shape[0]), int(slots.shape[1])
        h_kv = self._spec.num_kv_heads
        d = self._spec.head_dim
        q = self._q

        layer_buf = self._entries[layer_idx]  # [Hkv, max_slots, entry_bytes]
        flat = slots.to(device=self._device, dtype=torch.long).reshape(-1)
        raw = layer_buf.index_select(1, flat).reshape(h_kv, batch, m_cnt, self._entry_bytes)
        raw = raw.permute(1, 0, 2, 3).contiguous()  # [B, Hkv, M, entry_bytes]

        ck_s = raw[..., q : q + 2].contiguous().view(torch.float16).squeeze(-1)
        center_k = _unpack_sym_q4(raw[..., 0:q], ck_s, d)

        ak_s = raw[..., 2 * q + 2 : 2 * q + 4].contiguous().view(torch.float16).squeeze(-1)
        anchor_k = _unpack_sym_q4(raw[..., q + 2 : 2 * q + 2], ak_s, d)

        r_k = raw[..., 2 * q + 4 : 2 * q + 6].contiguous().view(torch.float16).squeeze(-1).float()
        tok_counts = (
            raw[..., 2 * q + 6 : 2 * q + 8]
            .contiguous()
            .view(torch.uint16)
            .squeeze(-1)
            .to(torch.int32)
        )
        dca_chunk_id = raw[..., 2 * q + 8 : 2 * q + 12].contiguous().view(torch.int32).squeeze(-1)

        out: dict[str, Tensor] = {
            "center_k": center_k,
            "anchor_k": anchor_k,
            "r_k": r_k,
            "tok_counts": tok_counts,
            "dca_chunk_id": dca_chunk_id,
        }
        if self.has_tail:
            off_v = 2 * q + 16
            vm_s = raw[..., off_v + q : off_v + q + 2].contiguous().view(torch.float16).squeeze(-1)
            out["mean_v"] = _unpack_sym_q4(raw[..., off_v : off_v + q], vm_s, d)
            out["r_v"] = (
                raw[..., off_v + q + 2 : off_v + q + 4]
                .contiguous()
                .view(torch.float16)
                .squeeze(-1)
                .float()
            )
            out["eps_v"] = (
                raw[..., off_v + q + 4 : off_v + q + 6]
                .contiguous()
                .view(torch.float16)
                .squeeze(-1)
                .float()
            )
        if self.has_box4:
            hw_s = raw[..., 3 * q + 22 : 3 * q + 24].contiguous().view(torch.float16).squeeze(-1)
            out["hw_k"] = _unpack_ceil_u4(raw[..., 3 * q + 32 : 4 * q + 32], hw_s, d)
        return out

    def unpack_metadata(self, layer_idx: int, slots: Tensor) -> tuple[Tensor, Tensor]:
        """Fast metadata-only read returning ``(tok_counts, dca_chunk_id)`` ``[B, Hkv, M]``."""
        torch = self._torch
        batch, m_cnt = int(slots.shape[0]), int(slots.shape[1])
        h_kv = self._spec.num_kv_heads
        q = self._q
        layer_buf = self._entries[layer_idx]
        flat = slots.to(device=self._device, dtype=torch.long).reshape(-1)
        # Slice only the 6 metadata bytes [2Q+6 .. 2Q+12) before gather!
        meta = (
            layer_buf[:, :, 2 * q + 6 : 2 * q + 12]
            .index_select(1, flat)
            .reshape(h_kv, batch, m_cnt, 6)
            .permute(1, 0, 2, 3)
            .contiguous()
        )
        tok_counts = meta[..., 0:2].contiguous().view(torch.uint16).squeeze(-1).to(torch.int32)
        dca_chunk_id = (
            meta[..., 2:6]
            .clone(memory_format=torch.contiguous_format)
            .view(torch.int32)
            .squeeze(-1)
        )
        return tok_counts, dca_chunk_id

    def score_and_select(
        self,
        layer_idx: int,
        q: Tensor,
        candidate_slots: Tensor,
        *,
        budget: int,
        scale: float,
        q_succ: Tensor | None = None,
        q_inter: Tensor | None = None,
        q_positions: Tensor | None = None,
        dca: DualChunkAttentionConfig | None = None,
        decoded: dict[str, Tensor] | None = None,
    ) -> GroupSelection:
        """Score resident group indices and select up to ``budget`` groups per KV head.

        Args:
            q: ``[batch, num_heads, head_dim]`` query tensor (or ``q_intra`` when DCA active).
            candidate_slots: ``[batch, M]`` int32 physical group slots (0 = padding).
        """
        torch = self._torch
        require_int(budget, "budget", minimum=1)
        batch, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
        h_kv = self._spec.num_kv_heads
        group_size = num_heads // h_kv
        m_cnt = int(candidate_slots.shape[1])

        slots_dev = candidate_slots.to(device=self._device, dtype=torch.int32)
        dec = decoded if decoded is not None else self.unpack_entries(layer_idx, slots_dev)
        center_k = dec["center_k"]  # [B, Hkv, M, D]
        anchor_k = dec["anchor_k"]
        r_k = dec["r_k"]  # [B, Hkv, M]
        tok_counts = dec["tok_counts"]  # [B, Hkv, M]
        dca_chunks = dec["dca_chunk_id"]  # [B, Hkv, M]
        hw_k = dec.get("hw_k")

        # Group queries by KV head: [B, Hkv, G_q, D]
        qf = q.to(device=self._device, dtype=torch.float32).reshape(
            batch, h_kv, group_size, head_dim
        )

        def _score_with_query(q_grp: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
            # [B, Hkv, G_q, M]
            sc = torch.einsum("bhgd,bhmd->bhgm", q_grp, center_k) * scale
            sa = torch.einsum("bhgd,bhmd->bhgm", q_grp, anchor_k) * scale
            qn = _l2_norm(q_grp, keepdim=True)
            eps_cush = 1e-4
            u = sc + qn * r_k.unsqueeze(2) * scale + eps_cush
            lo = sc - qn * r_k.unsqueeze(2) * scale - eps_cush
            if hw_k is not None:
                dev = torch.einsum("bhgd,bhmd->bhgm", q_grp.abs(), hw_k) * scale + eps_cush
                u = torch.minimum(u, sc + dev)
                lo = torch.maximum(lo, sc - dev)
            return sc, sa, u, lo

        s_c, s_a, upper, lower = _score_with_query(qf)

        # Dual Chunk Attention: substitute q_succ / q_inter scores for earlier DCA chunks!
        if (
            dca is not None
            and q_succ is not None
            and q_inter is not None
            and q_positions is not None
        ):
            q_pos_dev = q_positions.to(device=self._device, dtype=torch.int64)
            q_chunk = (q_pos_dev // dca.chunk_len)[:, None, None]  # [B, 1, 1]
            q_off = (q_pos_dev % dca.chunk_len)[:, None, None]  # [B, 1, 1]
            is_succ = (q_off < dca.local_size) & (dca_chunks == (q_chunk - 1))
            is_inter = (dca_chunks < q_chunk) & (~is_succ)

            if bool(is_succ.any().item()):
                qs_f = q_succ.to(device=self._device, dtype=torch.float32).reshape(
                    batch, h_kv, group_size, head_dim
                )
                sc_s, sa_s, u_s, lo_s = _score_with_query(qs_f)
                m_s = is_succ.unsqueeze(2)
                s_c = torch.where(m_s, sc_s, s_c)
                s_a = torch.where(m_s, sa_s, s_a)
                upper = torch.where(m_s, u_s, upper)
                lower = torch.where(m_s, lo_s, lower)

            if bool(is_inter.any().item()):
                qi_f = q_inter.to(device=self._device, dtype=torch.float32).reshape(
                    batch, h_kv, group_size, head_dim
                )
                sc_i, sa_i, u_i, lo_i = _score_with_query(qi_f)
                m_i = is_inter.unsqueeze(2)
                s_c = torch.where(m_i, sc_i, s_c)
                s_a = torch.where(m_i, sa_i, s_a)
                upper = torch.where(m_i, u_i, upper)
                lower = torch.where(m_i, lo_i, lower)

        # Two-point rank: logaddexp(log(max(n_g - 1, 1)) + s_c, s_a)
        n_minus_1 = (tok_counts - 1).clamp_min(1).float().log().unsqueeze(2)
        rank = torch.logaddexp(s_c + n_minus_1, s_a)

        valid_slot = (slots_dev > 0) & (tok_counts[:, 0, :] > 0)  # [B, M]
        sel_pos = _select_gqa_round_robin(rank, valid_slot, budget)  # [B, Hkv, K]

        # Gather selected physical slots and token counts per KV head
        slots_exp = slots_dev.unsqueeze(1).expand(batch, h_kv, m_cnt)
        sel_slots = slots_exp.gather(2, sel_pos)
        sel_counts = tok_counts.gather(2, sel_pos)
        # Mask out any padding positions that got picked when K > valid count
        sel_valid = sel_slots > 0
        sel_counts = torch.where(sel_valid, sel_counts, torch.zeros_like(sel_counts))

        return GroupSelection(
            selected_positions=sel_pos,
            selected_slots=sel_slots,
            selected_tok_counts=sel_counts,
            s_center=s_c.reshape(batch, num_heads, m_cnt),
            rank=rank.reshape(batch, num_heads, m_cnt),
            upper=upper.reshape(batch, num_heads, m_cnt),
            lower=lower.reshape(batch, num_heads, m_cnt),
            tok_counts=tok_counts,
        )

    def evaluate_guard(
        self,
        layer_idx: int,
        candidate_slots: Tensor,
        selection: GroupSelection,
        kept_state: PartialAttentionState,
        selected_mask_kv: Tensor,
        *,
        guard_policy: GuardPolicy,
        eps: float,
        eps_tail: float | None = None,
        decoded: dict[str, Tensor] | None = None,
    ) -> GuardDecision:
        """Evaluate certified (Box4 ∩ Sphere / Tail-V) and calibrated missing-mass guards.

        - ``"certified_mass"``: requires ``mass_hi <= eps`` (dimensionless probability mass)
          on every query head and never merges ``tail_partial``.
        - ``"certified_tail"``: requires ``err_tail_hi <= eps_tail`` (L2 output error,
          defaulting ``eps_tail = eps``) on a tail-capable layout and merges ``tail_partial``.
        - ``"certified"``: passes a query head if ``mass_hi <= eps`` OR (when tail is
          available) ``err_tail_hi <= eps_tail``, and merges ``tail_partial`` only on missed
          heads where ``err_tail_hi <= eps_tail`` is actually certified.
        - ``"calibrated"``: heuristic ``est_miss <= eps`` (diagnostic/shadow mode).

        Args:
            selected_mask_kv: ``[batch, Hkv, M]`` bool mask of groups already included in
                ``kept_state``.
        """
        torch = self._torch
        batch, num_heads, _ = kept_state.u.shape
        h_kv = self._spec.num_kv_heads
        group_size = num_heads // h_kv
        slots_dev = candidate_slots.to(device=self._device, dtype=torch.int32)

        if guard_policy == "certified_tail" and not self.has_tail:
            raise ValueError(
                "guard_policy='certified_tail' requires an index layout with tail statistics"
            )
        tail_limit = eps if eps_tail is None else float(require_number(eps_tail, "eps_tail"))
        if tail_limit < 0.0:
            raise ValueError(f"eps_tail must be >= 0, got {tail_limit}")

        valid_kv = (slots_dev[:, None, :] > 0) & (selection.tok_counts > 0)
        missed_kv = valid_kv & (~selected_mask_kv)  # [B, Hkv, M]
        missed_q = missed_kv.repeat_interleave(group_size, dim=1)  # [B, Hq, M]

        # Nothing missed -> trivially exact!
        if not bool(missed_q.any().item()):
            zeros = torch.zeros((batch, num_heads), dtype=torch.float32, device=self._device)
            all_pass = torch.ones((batch, num_heads), dtype=torch.bool, device=self._device)
            no_tail = torch.zeros((batch, num_heads), dtype=torch.bool, device=self._device)
            return GuardDecision(
                passed=True,
                passed_q=all_pass,
                use_tail_q=no_tail,
                mass_hi=zeros,
                err_tail_hi=zeros if self.has_tail else None,
                est_miss=zeros,
                tail_partial=None,
            )

        tok_q = selection.tok_counts.repeat_interleave(group_size, dim=1).clamp_min(1).float()
        log_n = tok_q.log()
        neg_inf = torch.full_like(selection.upper, float("-inf"))

        log_w_hi = torch.where(missed_q, selection.upper + log_n, neg_inf)
        log_w_lo = torch.where(missed_q, selection.lower + log_n, neg_inf)
        log_w_tail = torch.where(missed_q, selection.s_center + log_n, neg_inf)
        log_rank_miss = torch.where(missed_q, selection.rank, neg_inf)

        kept_active = kept_state.l > 0.0
        log_kept = torch.where(
            kept_active,
            kept_state.m + kept_state.l.clamp_min(1e-30).log(),
            torch.full_like(kept_state.m, float("-inf")),
        )

        # Certified worst-case missing probability mass
        log_rest_hi = log_w_hi.logsumexp(dim=-1)
        mass_hi = (log_rest_hi - log_kept).sigmoid()
        mass_hi = torch.where(torch.isfinite(mass_hi), mass_hi, torch.ones_like(mass_hi))

        # Calibrated rank-estimated missing probability mass
        log_rest_est = log_rank_miss.logsumexp(dim=-1)
        est_miss = (log_rest_est - log_kept).sigmoid()
        est_miss = torch.where(torch.isfinite(est_miss), est_miss, torch.ones_like(est_miss))

        tail_partial: PartialAttentionState | None = None
        err_tail_hi: Tensor | None = None

        if self.has_tail:
            dec = decoded if decoded is not None else self.unpack_entries(layer_idx, slots_dev)
            mean_v_kv = dec["mean_v"]  # [B, Hkv, M, D] (never expanded to Hq!)
            r_v = dec["r_v"].repeat_interleave(group_size, dim=1)  # [B, Hq, M]
            eps_v = dec["eps_v"].repeat_interleave(group_size, dim=1)  # [B, Hq, M]

            # Build tail partial (u_tail, m_tail, l_tail) directly via GQA einsum (0x Hq expansion!)
            m_tail = log_w_tail.amax(dim=-1)  # [B, Hq]
            has_tail_row = torch.isfinite(m_tail)
            safe_m_tail = torch.where(has_tail_row, m_tail, torch.zeros_like(m_tail))
            w_tail_rel = torch.where(missed_q, (log_w_tail - safe_m_tail.unsqueeze(-1)).exp(), 0.0)
            l_tail = torch.where(has_tail_row, w_tail_rel.sum(dim=-1), torch.zeros_like(m_tail))
            u_tail = torch.einsum(
                "bhgm,bhmd->bhgd",
                w_tail_rel.reshape(batch, h_kv, group_size, -1),
                mean_v_kv,
            ).reshape(batch, num_heads, self._spec.head_dim)
            tail_partial = PartialAttentionState(u=u_tail, m=m_tail, l=l_tail)
            merged_tail = merge_partials_fp32((kept_state, tail_partial))
            y_tail = finalize_partial(merged_tail, dtype=torch.float32)  # [B, Hq, D]

            # Certified L2 error bound on ||y_full - y_tail||_2 without expanding mean_v to Hq:
            # ||mean_v - y_tail||^2 = ||mean_v||^2 + ||y_tail||^2 - 2 * <y_tail, mean_v>
            m_hi_max = torch.where(
                torch.isfinite(log_w_hi.amax(dim=-1)),
                log_w_hi.amax(dim=-1),
                torch.full_like(kept_state.m, float("-inf")),
            )
            m_ref = torch.maximum(torch.maximum(kept_state.m, m_tail), m_hi_max)
            safe_m_ref = torch.where(torch.isfinite(m_ref), m_ref, torch.zeros_like(m_ref))

            z_s_sh = torch.where(
                kept_active,
                kept_state.l * (kept_state.m - safe_m_ref).exp(),
                torch.zeros_like(kept_state.l),
            )
            w_tail_sh = torch.where(missed_q, (log_w_tail - safe_m_ref.unsqueeze(-1)).exp(), 0.0)
            w_hi_sh = torch.where(missed_q, (log_w_hi - safe_m_ref.unsqueeze(-1)).exp(), 0.0)
            w_lo_sh = torch.where(missed_q, (log_w_lo - safe_m_ref.unsqueeze(-1)).exp(), 0.0)

            dw_max = torch.maximum(
                (w_hi_sh - w_tail_sh).clamp_min(0.0), (w_tail_sh - w_lo_sh).clamp_min(0.0)
            )
            mv_sq = mean_v_kv.square().sum(dim=-1)  # [B, Hkv, M]
            yt_grp = y_tail.reshape(batch, h_kv, group_size, self._spec.head_dim)
            yt_sq = yt_grp.square().sum(dim=-1, keepdim=True)  # [B, Hkv, G_q, 1]
            dot_yv = torch.einsum("bhgd,bhmd->bhgm", yt_grp, mean_v_kv)
            dist_vy = (
                (mv_sq.unsqueeze(2) + yt_sq - 2.0 * dot_yv)
                .clamp_min(0.0)
                .sqrt()
                .reshape(batch, num_heads, -1)
            )
            num_err = (
                (w_tail_sh * eps_v).sum(dim=-1)
                + (dw_max * r_v).sum(dim=-1)
                + (dw_max * dist_vy).sum(dim=-1)
            )
            z_full_lo = (z_s_sh + w_lo_sh.sum(dim=-1)).clamp_min(1e-30)
            err_tail_hi = num_err / z_full_lo

        has_missed_head = missed_q.any(dim=-1)
        mass_ok = torch.isfinite(mass_hi) & (mass_hi <= eps)
        tail_ok = (
            torch.isfinite(err_tail_hi) & (err_tail_hi <= tail_limit)
            if err_tail_hi is not None
            else torch.zeros_like(mass_ok)
        )

        if guard_policy == "calibrated":
            passed_q = torch.isfinite(est_miss) & (est_miss <= eps)
            use_tail_q = (
                passed_q & has_missed_head
                if tail_partial is not None
                else torch.zeros_like(passed_q)
            )
        elif guard_policy == "certified_mass":
            passed_q = mass_ok
            use_tail_q = torch.zeros_like(passed_q)
        elif guard_policy == "certified_tail":
            passed_q = tail_ok
            use_tail_q = tail_ok & has_missed_head
        else:
            passed_q = mass_ok | tail_ok
            use_tail_q = tail_ok & has_missed_head

        passed = bool(passed_q.all().item())

        return GuardDecision(
            passed=passed,
            passed_q=passed_q,
            use_tail_q=use_tail_q,
            mass_hi=mass_hi,
            err_tail_hi=err_tail_hi,
            est_miss=est_miss,
            tail_partial=tail_partial,
        )


def sealkv_tiered_slab_decode_reference(
    q: Tensor,
    slab_k: Tensor,
    slab_v: Tensor,
    group_tok_counts: Tensor,
    signs: Tensor,
    *,
    num_kv_heads: int,
    k_bits: int,
    v_bits: int,
    codec: str,
    scale: float,
) -> PartialAttentionState:
    """Exact PyTorch reference for staged cold slab decode -> FP32 partial ``(u, m, l)``.

    Args:
        q: ``[batch, num_heads, head_dim]`` query tensor.
        slab_k: ``[batch, Hkv, G, 8 * k_rec_bytes]`` uint8 staged sealed K records.
        slab_v: ``[batch, Hkv, G, 8 * v_rec_bytes]`` uint8 staged sealed V records.
        group_tok_counts: ``[batch, Hkv, G]`` integer valid token counts (0 = padding group).
        signs: ``[head_dim]`` FP32 Rademacher signs.
    """
    torch = require_torch(capability="sealkv_tiered")
    batch, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    group_size = num_heads // num_kv_heads
    num_groups = int(slab_k.shape[2])
    if num_groups == 0:
        return empty_partial(batch, num_heads, head_dim, device=q.device)

    k_rec = sealkv_record_bytes(head_dim, k_bits)
    v_rec = sealkv_record_bytes(head_dim, v_bits)
    total_blks = batch * num_kv_heads * num_groups * SEALKV_TIERED_GROUP_BLOCKS

    # Unseal all staged blocks in one vectorized call: [B*Hkv*G*8, 1, rec_bytes]
    k_flat = slab_k.reshape(total_blks, 1, k_rec)
    v_flat = slab_v.reshape(total_blks, 1, v_rec)
    k_un = sealkv_unseal_reference(
        k_flat, signs, head_dim=head_dim, bits=k_bits, dtype=torch.float32, codec=codec
    ).reshape(batch, num_kv_heads, num_groups, SEALKV_TIERED_GROUP_TOKENS, head_dim)
    v_un = sealkv_unseal_reference(
        v_flat, signs, head_dim=head_dim, bits=v_bits, dtype=torch.float32, codec=codec
    ).reshape(batch, num_kv_heads, num_groups, SEALKV_TIERED_GROUP_TOKENS, head_dim)

    # Build token validity mask [B, Hkv, G, 128]
    tok_idx = torch.arange(SEALKV_TIERED_GROUP_TOKENS, device=q.device)[None, None, None, :]
    valid_tok = tok_idx < group_tok_counts.to(device=q.device, dtype=torch.int32).unsqueeze(-1)
    valid_q = valid_tok.reshape(batch, num_kv_heads, num_groups * SEALKV_TIERED_GROUP_TOKENS)

    k_seq = k_un.reshape(batch, num_kv_heads, num_groups * SEALKV_TIERED_GROUP_TOKENS, head_dim)
    v_seq = v_un.reshape(batch, num_kv_heads, num_groups * SEALKV_TIERED_GROUP_TOKENS, head_dim)

    qf = q.float().reshape(batch, num_kv_heads, group_size, head_dim) * scale
    scores = torch.einsum("bhgd,bhtd->bhgt", qf, k_seq)
    scores = torch.where(
        valid_q.unsqueeze(2),
        scores,
        torch.full_like(scores, float("-inf")),
    )
    scores_flat = scores.reshape(batch, num_heads, num_groups * SEALKV_TIERED_GROUP_TOKENS)
    v_exp = v_seq.repeat_interleave(group_size, dim=1)
    return partial_from_scores(scores_flat, v_exp)


class TieredSealKVExecutor:
    """End-to-end per-layer tiered decode engine combining Hot GPU + Cold RAM + Index + Guard.

    Supports ``full``, ``drop``, ``tail``, and ``guard`` (both ``certified`` and ``calibrated``
    with iterative escalation ``B -> 2B -> 4B -> full``), plus Dual Chunk Attention 3-domain
    queries. Automatically uses fused CUDA kernels when built and falls back to exact PyTorch
    on CPU or uncompiled environments.
    """

    def __init__(
        self,
        spec: SealKVSpec,
        host_store: ActiveColdSlabStore,
        index_pool: GroupIndexPool,
        signs: Tensor,
    ) -> None:
        self._spec = spec
        self._host = host_store
        self._index = index_pool
        self._signs = signs

    def _decode_slab(
        self,
        q: Tensor,
        slab_k: Tensor,
        slab_v: Tensor,
        tok_counts: Tensor,
        *,
        scale: float,
    ) -> PartialAttentionState:
        if q.is_cuda and slab_k.is_cuda:
            from ayaka.ops.backends.cuda import kernels as cuda_kernels

            if cuda_kernels.has_sealkv_tiered():
                return cuda_kernels.sealkv_tiered_slab_decode_partial(
                    q,
                    slab_k,
                    slab_v,
                    tok_counts,
                    self._signs,
                    num_kv_heads=self._spec.num_kv_heads,
                    k_format=self._spec.native_format(self._spec.k_bits),
                    v_format=self._spec.native_format(self._spec.v_bits),
                    scale=scale,
                )
        return sealkv_tiered_slab_decode_reference(
            q,
            slab_k,
            slab_v,
            tok_counts,
            self._signs,
            num_kv_heads=self._spec.num_kv_heads,
            k_bits=self._spec.k_bits,
            v_bits=self._spec.v_bits,
            codec=self._spec.codec,
            scale=scale,
        )

    def _scan_slot_batches(
        self,
        layer_idx: int,
        q: Tensor,
        slots_kv: Tensor,
        tok_counts_kv: Tensor,
        *,
        scale: float,
        slab_base: int = 0,
    ) -> PartialAttentionState:
        """Stream arbitrary ``[batch, Hkv, G]`` slots through double-buffered staging slabs."""
        batch, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
        total_g = int(slots_kv.shape[2])
        if total_g == 0:
            return empty_partial(batch, num_heads, head_dim, device=q.device)

        chunk = self._host.max_stage_groups
        partials: list[PartialAttentionState] = []
        slab_idx = slab_base & 1

        # Pipeline: stage chunk 0, then overlap prefetch of chunk c+1 with compute of chunk c!
        starts = list(range(0, total_g, chunk))
        first_end = min(total_g, chunk)
        cur_k, cur_v, cur_ev = self._host.stage_layer_slab(
            layer_idx, slab_idx, slots_kv[:, :, 0:first_end]
        )
        for i, start in enumerate(starts):
            end = min(total_g, start + chunk)
            nxt_k = nxt_v = nxt_ev = None
            nxt_slab = slab_idx ^ 1
            if i + 1 < len(starts):
                n_start = starts[i + 1]
                n_end = min(total_g, n_start + chunk)
                nxt_k, nxt_v, nxt_ev = self._host.stage_layer_slab(
                    layer_idx, nxt_slab, slots_kv[:, :, n_start:n_end]
                )
            self._host.wait_slab(cur_ev)
            partials.append(
                self._decode_slab(q, cur_k, cur_v, tok_counts_kv[:, :, start:end], scale=scale)
            )
            self._host.mark_slab_consumed(slab_idx)
            if nxt_k is not None and nxt_v is not None:
                cur_k, cur_v, cur_ev = nxt_k, nxt_v, nxt_ev
                slab_idx = nxt_slab
        return merge_partials_fp32(partials)

    def attend_layer(
        self,
        layer_idx: int,
        q: Tensor,
        hot_partial: PartialAttentionState,
        candidate_slots: Tensor,
        *,
        budget: int,
        scale: float,
        mode: ReadMode = "guard",
        guard_policy: GuardPolicy = "calibrated",
        eps: float = 0.05,
        eps_tail: float | None = None,
        sinks: Tensor | None = None,
        escalation_multipliers: Sequence[int] = (1, 2, 4),
        q_succ: Tensor | None = None,
        q_inter: Tensor | None = None,
        q_positions: Tensor | None = None,
        dca: DualChunkAttentionConfig | None = None,
    ) -> tuple[Tensor, TieredAttendStats]:
        """Execute one tiered decode attention step for ``layer_idx``.

        Args:
            q: ``[batch, num_heads, head_dim]`` query tensor (``q_intra`` under DCA).
            hot_partial: Precomputed FP32 :class:`PartialAttentionState` over GPU hot BF16 tokens.
            candidate_slots: ``[batch, M]`` int32 cold group slots (0 = padding).
        """
        torch = require_torch(capability="sealkv_tiered")
        require_int(budget, "budget", minimum=1)
        eps_val = float(require_number(eps, "eps"))
        if not 0.0 <= eps_val < 1.0:
            raise ValueError(f"eps must be in [0, 1), got {eps_val}")

        batch = int(q.shape[0])
        h_kv = self._spec.num_kv_heads
        m_cnt = int(candidate_slots.shape[1])

        if m_cnt == 0:
            merged = merge_partials_fp32((hot_partial,), sinks=sinks)
            return finalize_partial(merged, dtype=q.dtype), TieredAttendStats(
                mode=mode,
                guard_policy=guard_policy,
                groups_total=0,
                groups_read_max=0,
                groups_requested_total=0,
                groups_read_total=0,
                escalations=0,
                full_fallback=False,
                max_mass_hi=0.0,
                max_est_miss=0.0,
                max_err_tail_hi=0.0 if self._index.has_tail else None,
            )

        slots_dev = candidate_slots.to(device=q.device, dtype=torch.int32)
        decoded_counts, decoded_dca = self._index.unpack_metadata(layer_idx, slots_dev)
        valid_kv = (slots_dev[:, None, :] > 0) & (decoded_counts > 0)
        requested = int(valid_kv.sum().item())

        def _scan_with_dca(
            sel_slots: Tensor, sel_counts: Tensor, sel_dca: Tensor
        ) -> PartialAttentionState:
            if dca is None or q_succ is None or q_inter is None or q_positions is None:
                return self._scan_slot_batches(layer_idx, q, sel_slots, sel_counts, scale=scale)
            # Split staged groups cleanly across DCA domains (intra, succ, inter) so each
            # group is scored with its exact DCA query without mixing domains.
            q_pos_d = q_positions.to(device=q.device, dtype=torch.int64)
            q_chk = (q_pos_d // dca.chunk_len)[:, None, None]
            q_off = (q_pos_d % dca.chunk_len)[:, None, None]
            is_intra = sel_dca == q_chk
            is_succ = (q_off < dca.local_size) & (sel_dca == (q_chk - 1))
            is_inter = (sel_dca < q_chk) & (~is_succ)

            dom_parts: list[PartialAttentionState] = []
            for dom_q, dom_mask in ((q, is_intra), (q_succ, is_succ), (q_inter, is_inter)):
                if not bool((dom_mask & (sel_counts > 0)).any().item()):
                    continue
                masked_counts = torch.where(dom_mask, sel_counts, torch.zeros_like(sel_counts))
                dom_parts.append(
                    self._scan_slot_batches(
                        layer_idx,
                        dom_q,
                        sel_slots.masked_fill(~dom_mask, 0),
                        masked_counts,
                        scale=scale,
                    )
                )
            if not dom_parts:
                return empty_partial(batch, int(q.shape[1]), int(q.shape[2]), device=q.device)
            return merge_partials_fp32(dom_parts)

        # Mode "full" or budget covers all candidate groups -> exact full cold scan
        if mode == "full" or budget >= m_cnt:
            all_slots = slots_dev.unsqueeze(1).expand(batch, h_kv, m_cnt).contiguous()
            cold_part = _scan_with_dca(all_slots, decoded_counts, decoded_dca)
            merged = merge_partials_fp32((hot_partial, cold_part), sinks=sinks)
            return finalize_partial(merged, dtype=q.dtype), TieredAttendStats(
                mode=mode,
                guard_policy=guard_policy,
                groups_total=m_cnt,
                groups_read_max=int(valid_kv.sum(-1).max().item()),
                groups_requested_total=requested,
                groups_read_total=requested,
                escalations=0,
                full_fallback=False,
                max_mass_hi=0.0,
                max_est_miss=0.0,
                max_err_tail_hi=0.0 if self._index.has_tail else None,
            )

        # Unpack resident GPU index ONCE and reuse across scoring + all guard iterations!
        decoded_index = self._index.unpack_entries(layer_idx, slots_dev)
        sel = self._index.score_and_select(
            layer_idx,
            q,
            slots_dev,
            budget=budget,
            scale=scale,
            q_succ=q_succ,
            q_inter=q_inter,
            q_positions=q_positions,
            dca=dca,
            decoded=decoded_index,
        )
        sel_dca = decoded_dca.gather(2, sel.selected_positions)
        cold_state = _scan_with_dca(sel.selected_slots, sel.selected_tok_counts, sel_dca)
        kept_state = merge_partials_fp32((hot_partial, cold_state))

        selected_mask_kv = torch.zeros((batch, h_kv, m_cnt), dtype=torch.bool, device=q.device)
        selected_mask_kv.scatter_(2, sel.selected_positions, sel.selected_slots > 0)

        decision = self._index.evaluate_guard(
            layer_idx,
            slots_dev,
            sel,
            kept_state,
            selected_mask_kv,
            guard_policy=guard_policy,
            eps=eps_val,
            eps_tail=eps_tail,
            decoded=decoded_index,
        )

        def _make_stats(
            final_d: GuardDecision,
            pre_d: GuardDecision,
            *,
            esc: int,
            fallback: bool,
        ) -> TieredAttendStats:
            return TieredAttendStats(
                mode=mode,
                guard_policy=guard_policy,
                groups_total=m_cnt,
                groups_read_max=int(selected_mask_kv.sum(-1).max().item()),
                groups_requested_total=requested,
                groups_read_total=int(selected_mask_kv.sum().item()),
                escalations=esc,
                full_fallback=fallback,
                max_mass_hi=float(final_d.mass_hi.max().item()),
                max_est_miss=float(final_d.est_miss.max().item()),
                max_err_tail_hi=(
                    float(final_d.err_tail_hi.max().item())
                    if final_d.err_tail_hi is not None
                    else None
                ),
                pre_fallback_max_mass_hi=float(pre_d.mass_hi.max().item()),
                pre_fallback_max_est_miss=float(pre_d.est_miss.max().item()),
                pre_fallback_max_err_tail_hi=(
                    float(pre_d.err_tail_hi.max().item()) if pre_d.err_tail_hi is not None else None
                ),
            )

        if mode == "drop":
            merged = merge_partials_fp32((kept_state,), sinks=sinks)
            return finalize_partial(merged, dtype=q.dtype), _make_stats(
                decision, decision, esc=0, fallback=False
            )

        if mode == "tail":
            parts = (
                (kept_state, decision.tail_partial)
                if decision.tail_partial is not None
                else (kept_state,)
            )
            merged = merge_partials_fp32(parts, sinks=sinks)
            return finalize_partial(merged, dtype=q.dtype), _make_stats(
                decision, decision, esc=0, fallback=False
            )

        # Mode "guard": iterative escalation B -> 2B -> 4B -> full (never re-reads read groups!)
        groups_read = int(sel.selected_slots.shape[2])
        escalations = 0
        full_fallback = False

        # Rank remaining groups by certified upper bound (or rank under calibrated policy)
        group_size = int(q.shape[1]) // h_kv
        priority_scores = (
            sel.rank.reshape(batch, h_kv, group_size, m_cnt)
            if guard_policy == "calibrated"
            else sel.upper.reshape(batch, h_kv, group_size, m_cnt)
        )

        def _failed_kv_mask(dec: GuardDecision) -> Tensor:
            return (~dec.passed_q).reshape(batch, h_kv, group_size).any(dim=2)  # [B, Hkv]

        if not decision.passed:
            for mult in escalation_multipliers:
                target_b = min(m_cnt, budget * mult)
                if target_b <= groups_read:
                    continue
                delta = target_b - groups_read
                failed_kv = _failed_kv_mask(decision)
                rem_mask_kv = valid_kv & (~selected_mask_kv) & failed_kv.unsqueeze(-1)
                if not bool(rem_mask_kv.any().item()):
                    break
                # Pick next delta highest-priority unread groups ONLY for failed KV heads
                rem_scores = torch.where(
                    rem_mask_kv.unsqueeze(2),
                    priority_scores,
                    torch.full_like(priority_scores, float("-inf")),
                )
                extra_pos = _select_gqa_round_robin(rem_scores, (slots_dev > 0), delta)
                extra_slots = slots_dev.unsqueeze(1).expand(batch, h_kv, m_cnt).gather(2, extra_pos)
                # Zero out any group already read or belonging to a KV head that already passed
                keep_extra = (~selected_mask_kv.gather(2, extra_pos)) & failed_kv.unsqueeze(-1)
                extra_slots = torch.where(keep_extra, extra_slots, torch.zeros_like(extra_slots))
                extra_counts = torch.where(
                    extra_slots > 0,
                    decoded_counts.gather(2, extra_pos),
                    torch.zeros_like(extra_slots),
                )
                extra_dca = decoded_dca.gather(2, extra_pos)
                extra_part = _scan_with_dca(extra_slots, extra_counts, extra_dca)
                kept_state = merge_partials_fp32((kept_state, extra_part))
                # A passing head can have a previously read slot at a padded top-k position.
                already_read = selected_mask_kv.gather(2, extra_pos)
                selected_mask_kv.scatter_(2, extra_pos, already_read | (extra_slots > 0))
                groups_read = int(selected_mask_kv.sum(dim=-1).max().item())
                escalations += 1

                decision = self._index.evaluate_guard(
                    layer_idx,
                    slots_dev,
                    sel,
                    kept_state,
                    selected_mask_kv,
                    guard_policy=guard_policy,
                    eps=eps_val,
                    eps_tail=eps_tail,
                    decoded=decoded_index,
                )
                if decision.passed:
                    break

        def _merge_with_gated_tail(
            state: PartialAttentionState, dec: GuardDecision
        ) -> PartialAttentionState:
            if dec.tail_partial is not None and bool(dec.use_tail_q.any().item()):
                gated_tail = _mask_partial_heads(dec.tail_partial, dec.use_tail_q)
                return merge_partials_fp32((state, gated_tail), sinks=sinks)
            return merge_partials_fp32((state,), sinks=sinks)

        pre_fallback_dec = decision
        if not decision.passed:
            # Final fallback: read remaining unread groups ONLY for still-failed KV heads!
            failed_kv = _failed_kv_mask(decision)
            rem_mask_kv = valid_kv & (~selected_mask_kv) & failed_kv.unsqueeze(-1)
            rem_counts_per_bh = rem_mask_kv.sum(dim=-1)
            max_rem = int(rem_counts_per_bh.max().item())
            if max_rem > 0:
                rem_slots = torch.zeros((batch, h_kv, max_rem), dtype=torch.int32, device=q.device)
                rem_toks = torch.zeros((batch, h_kv, max_rem), dtype=torch.int32, device=q.device)
                rem_dca = torch.zeros((batch, h_kv, max_rem), dtype=torch.int32, device=q.device)
                for b in range(batch):
                    for h in range(h_kv):
                        idx_r = rem_mask_kv[b, h].nonzero(as_tuple=False).flatten()
                        n_r = int(idx_r.numel())
                        if n_r > 0:
                            rem_slots[b, h, :n_r] = slots_dev[b, idx_r]
                            rem_toks[b, h, :n_r] = decoded_counts[b, h, idx_r]
                            rem_dca[b, h, :n_r] = decoded_dca[b, h, idx_r]
                rem_part = _scan_with_dca(rem_slots, rem_toks, rem_dca)
                kept_state = merge_partials_fp32((kept_state, rem_part))
                selected_mask_kv = selected_mask_kv | rem_mask_kv
                groups_read = int(selected_mask_kv.sum(dim=-1).max().item())
                full_fallback = True
            # Passed KV heads keep certified tail_partial; failed heads now have 0 missed groups!
            final_dec = self._index.evaluate_guard(
                layer_idx,
                slots_dev,
                sel,
                kept_state,
                selected_mask_kv,
                guard_policy=guard_policy,
                eps=eps_val,
                eps_tail=eps_tail,
                decoded=decoded_index,
            )
            merged = _merge_with_gated_tail(kept_state, final_dec)
            report_dec = final_dec
        else:
            merged = _merge_with_gated_tail(kept_state, decision)
            report_dec = decision

        return finalize_partial(merged, dtype=q.dtype), _make_stats(
            report_dec, pre_fallback_dec, esc=escalations, fallback=full_fallback
        )
