"""Declarative weight roles and pure-integer placement planning for single-GPU consumer hosts.

Separates *what a tensor is for* (:class:`WeightRole`) from *where it lives*
(:class:`PlacementTier`). Like :func:`~ayaka.memory.budget.plan_budget`,
:func:`plan_placement` is a pure function of integers with zero torch or CUDA imports,
so ``ayaka plan``, engine startup, and dynamic placement checks share one source of truth.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "PlacementInputs",
    "PlacementPlan",
    "PlacementTier",
    "TensorPlacement",
    "TensorWeightSpec",
    "WeightRole",
    "plan_placement",
]


class WeightRole(enum.StrEnum):
    """Semantic role and access frequency of a model parameter tensor."""

    GDN_GATE = "gdn_gate"        # in_proj_a/b, A_log, dt_bias, conv1d — keep BF16 in VRAM
    GDN_PROJ = "gdn_proj"        # in_proj_qkv/z, out_proj — read every token
    ATTN = "attn"                # full-attention q/k/v/o — read every token
    FFN_GATE_UP = "ffn_gate_up"  # dense SwiGLU gate/up — tileable, largest footprint
    FFN_DOWN = "ffn_down"        # dense SwiGLU down — tileable, slightly more sensitive
    EXPERT = "expert"            # MoE routed experts — router-dependent, pageable
    EMBED = "embed"              # input token embeddings — 1-row gather/token, host-friendly
    LM_HEAD = "lm_head"          # untied output head — read every token, keep in VRAM
    VISION = "vision"            # multimodal encoder — lazy / released after media prefill
    MTP = "mtp"                  # speculative MTP / draft layers


class PlacementTier(enum.StrEnum):
    """Physical residency tier assigned to a weight tensor or tile."""

    VRAM = "vram"
    PINNED_HOST = "pinned_host"
    NVME = "nvme"
    SPLIT_CPU_GPU = "split_cpu_gpu"


#: Resident priority order (higher priority stays in VRAM first).
_VRAM_PRIORITY: dict[WeightRole, int] = {
    WeightRole.GDN_GATE: 100,
    WeightRole.LM_HEAD: 95,
    WeightRole.ATTN: 90,
    WeightRole.GDN_PROJ: 85,
    WeightRole.MTP: 80,
    WeightRole.FFN_DOWN: 60,
    WeightRole.FFN_GATE_UP: 50,
    WeightRole.EXPERT: 30,
    WeightRole.VISION: 20,
    WeightRole.EMBED: 10,
}


@dataclass(frozen=True, slots=True)
class TensorWeightSpec:
    """Pure-integer description of one model weight tensor (or FFN/MoE tile group)."""

    name: str
    role: WeightRole
    nbytes: int
    tileable: bool = False

    def __post_init__(self) -> None:
        require_int(self.nbytes, "nbytes", minimum=0)


@dataclass(frozen=True, slots=True)
class TensorPlacement:
    """Placement assignment for one tensor or tile group."""

    name: str
    role: WeightRole
    tier: PlacementTier
    vram_bytes: int
    host_bytes: int
    nvme_bytes: int = 0


@dataclass(frozen=True, slots=True)
class PlacementInputs:
    """Integer budgets governing weight placement across VRAM, pinned RAM, and NVMe."""

    vram_weight_budget_bytes: int
    pinned_host_budget_bytes: int
    nvme_budget_bytes: int = 0
    offload_embed_to_host: bool = True
    allow_dense_spill: bool = True

    def __post_init__(self) -> None:
        require_int(self.vram_weight_budget_bytes, "vram_weight_budget_bytes", minimum=0)
        require_int(self.pinned_host_budget_bytes, "pinned_host_budget_bytes", minimum=0)
        require_int(self.nvme_budget_bytes, "nvme_budget_bytes", minimum=0)


@dataclass(frozen=True, slots=True)
class PlacementPlan:
    """Complete placement plan produced by :func:`plan_placement`."""

    assignments: tuple[TensorPlacement, ...]
    vram_used_bytes: int
    host_used_bytes: int
    nvme_used_bytes: int
    spilled_dense_bytes: int
    spilled_expert_bytes: int
    host_embedding: bool

    @property
    def is_fully_resident(self) -> bool:
        """True when all active per-token weights (excluding host embed/vision) fit in VRAM."""
        return self.spilled_dense_bytes == 0 and self.spilled_expert_bytes == 0


def plan_placement(
    specs: Sequence[TensorWeightSpec],
    inputs: PlacementInputs,
) -> PlacementPlan:
    """Assign each tensor to VRAM, pinned host RAM, split CPU/GPU, or NVMe deterministically.

    Follows the Roofline priority:
      1. Offload ``EMBED`` to pinned host first when enabled (1-row gather = ~10 KiB/token).
      2. Pin ``GDN_GATE``, ``LM_HEAD``, ``ATTN``, ``GDN_PROJ``, ``MTP`` in VRAM.
      3. Fill remaining VRAM with ``FFN_DOWN`` and ``FFN_GATE_UP`` (splitting tileable FFN
         tensors only when VRAM runs out and ``allow_dense_spill`` is enabled).
      4. Overflow ``EXPERT`` tensors to pinned host, then NVMe.
    """
    vram_left = inputs.vram_weight_budget_bytes
    host_left = inputs.pinned_host_budget_bytes
    nvme_left = inputs.nvme_budget_bytes

    ordered = sorted(
        enumerate(specs),
        key=lambda item: (-_VRAM_PRIORITY[item[1].role], item[0]),
    )
    placed: dict[int, TensorPlacement] = {}
    spilled_dense = 0
    spilled_expert = 0
    host_embed = False

    for orig_idx, spec in ordered:
        size = spec.nbytes
        if spec.role is WeightRole.EMBED and inputs.offload_embed_to_host and host_left >= size:
            host_left -= size
            host_embed = True
            placed[orig_idx] = TensorPlacement(
                name=spec.name,
                role=spec.role,
                tier=PlacementTier.PINNED_HOST,
                vram_bytes=0,
                host_bytes=size,
            )
            continue

        if spec.role is WeightRole.VISION and host_left >= size and vram_left < size:
            host_left -= size
            placed[orig_idx] = TensorPlacement(
                name=spec.name,
                role=spec.role,
                tier=PlacementTier.PINNED_HOST,
                vram_bytes=0,
                host_bytes=size,
            )
            continue

        if vram_left >= size:
            vram_left -= size
            placed[orig_idx] = TensorPlacement(
                name=spec.name,
                role=spec.role,
                tier=PlacementTier.VRAM,
                vram_bytes=size,
                host_bytes=0,
            )
            continue

        # Partial split for tileable FFN weights when some VRAM remains
        if (
            spec.tileable
            and inputs.allow_dense_spill
            and spec.role in (WeightRole.FFN_GATE_UP, WeightRole.FFN_DOWN)
            and vram_left > 0
            and host_left >= (size - vram_left)
        ):
            vram_part = vram_left
            host_part = size - vram_part
            vram_left = 0
            host_left -= host_part
            spilled_dense += host_part
            placed[orig_idx] = TensorPlacement(
                name=spec.name,
                role=spec.role,
                tier=PlacementTier.SPLIT_CPU_GPU,
                vram_bytes=vram_part,
                host_bytes=host_part,
            )
            continue

        # Full spill to pinned host RAM
        if host_left >= size:
            host_left -= size
            if spec.role in (
                WeightRole.FFN_GATE_UP,
                WeightRole.FFN_DOWN,
                WeightRole.ATTN,
                WeightRole.GDN_PROJ,
            ):
                spilled_dense += size
            elif spec.role is WeightRole.EXPERT:
                spilled_expert += size
            elif spec.role is WeightRole.EMBED:
                host_embed = True
            placed[orig_idx] = TensorPlacement(
                name=spec.name,
                role=spec.role,
                tier=PlacementTier.PINNED_HOST,
                vram_bytes=0,
                host_bytes=size,
            )
            continue

        # Final spill to NVMe (primarily cold experts)
        if nvme_left >= size:
            nvme_left -= size
            if spec.role is WeightRole.EXPERT:
                spilled_expert += size
            else:
                spilled_dense += size
            placed[orig_idx] = TensorPlacement(
                name=spec.name,
                role=spec.role,
                tier=PlacementTier.NVME,
                vram_bytes=0,
                host_bytes=0,
                nvme_bytes=size,
            )
            continue

        raise ValueError(
            f"insufficient VRAM/host/NVMe budget for {spec.name!r} ({spec.role.value}, "
            f"{size} bytes; remaining vram={vram_left}, host={host_left}, nvme={nvme_left})"
        )

    assignments = tuple(placed[i] for i in range(len(specs)))
    return PlacementPlan(
        assignments=assignments,
        vram_used_bytes=inputs.vram_weight_budget_bytes - vram_left,
        host_used_bytes=inputs.pinned_host_budget_bytes - host_left,
        nvme_used_bytes=inputs.nvme_budget_bytes - nvme_left,
        spilled_dense_bytes=spilled_dense,
        spilled_expert_bytes=spilled_expert,
        host_embedding=host_embed,
    )
