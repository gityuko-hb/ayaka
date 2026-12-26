"""Which memory tier holds each weight of a model, decided from integers alone.

A model declares its weights as units (:meth:`~ayaka.models.base.CausalLM.weight_units`): what
one is, how a step reads it (:class:`WeightAccess`) and which parameter rows it covers.
:func:`plan_placement` gives every unit exactly one owner (:class:`WeightTier`). It is a pure
function, like :func:`~ayaka.memory.budget.plan_budget`: it knows sizes and access patterns, not
architectures, and reads no device, no file and no tensor.

The copies a step makes of units it does not own on the device go through staging buffers. Their
size comes from the units (:class:`StagingPlan`), so a model with wider layers gets wider buffers.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from itertools import accumulate
from typing import TYPE_CHECKING, Final

from ayaka.core.errors import CapacityError
from ayaka.utils.math_utils import div_ceil
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

__all__ = [
    "SLICE_ALIGNMENT",
    "PlacementLimits",
    "StagingPlan",
    "WeightAccess",
    "WeightPlacement",
    "WeightRole",
    "WeightSlice",
    "WeightTier",
    "WeightUnit",
    "plan_placement",
]

#: Alignment of a slice inside the contiguous bytes of its unit, on the host and on the device.
SLICE_ALIGNMENT: Final = 16
#: Bytes of one entry of the table that maps an expert to its device slot.
_SLOT_ENTRY_BYTES: Final = 4


class WeightRole(enum.StrEnum):
    """Semantic role of a model parameter tensor."""

    GDN_GATE = "gdn_gate"  # in_proj_a/b, A_log, dt_bias, conv1d — keep BF16 in VRAM
    GDN_PROJ = "gdn_proj"  # in_proj_qkv/z, out_proj — read every token
    ATTN = "attn"  # full-attention q/k/v/o — read every token
    FFN_GATE_UP = "ffn_gate_up"  # dense SwiGLU gate/up — tileable, largest footprint
    FFN_DOWN = "ffn_down"  # dense SwiGLU down — tileable, slightly more sensitive
    EXPERT = "expert"  # MoE routed experts — router-dependent, pageable
    EMBED = "embed"  # input token embeddings — 1-row gather/token, host-friendly
    LM_HEAD = "lm_head"  # untied output head — read every token, keep in VRAM
    VISION = "vision"  # multimodal encoder — lazy / released after media prefill
    MTP = "mtp"  # speculative MTP / draft layers


class WeightAccess(enum.StrEnum):
    """How the steps of a model read a unit; it decides where the unit may live."""

    #: Every step, by an operator that reads it in place: attention, norms, the router, the head.
    ALWAYS = "always"
    #: Every step, and as a whole, so that it can be copied to the device just before its use.
    BLOCK = "block"
    #: Only by the steps that a router sends to it.
    ROUTED = "routed"
    #: One row per token id.
    ROWS = "rows"


class WeightTier(enum.StrEnum):
    """The one place that owns a unit. A staging buffer holds a copy, never the unit."""

    DEVICE = "device"
    HOST = "host"
    FILE = "file"


@dataclass(frozen=True, slots=True)
class WeightSlice:
    """Rows ``start`` to ``start + rows`` of a parameter, which belong to one unit."""

    parameter: str
    start: int
    rows: int
    nbytes: int


@dataclass(frozen=True, slots=True)
class WeightUnit:
    """The smallest part of a model that is placed, copied and owned as one.

    Attributes:
        name: Unique in the model.
        access: How a step reads it.
        slices: The parameter rows it covers.
        layer: Position of its module among the modules of the same access, from 0.
        index: Position within that module: the expert's number, else 0.
        pooled: Whether only a slot of the expert pool holds it in ``nbytes``; a module's own
            parameter would hold it unpacked and larger.
    """

    name: str
    access: WeightAccess
    slices: tuple[WeightSlice, ...]
    layer: int = 0
    index: int = 0
    pooled: bool = False

    @property
    def nbytes(self) -> int:
        """Bytes of its weights."""
        return sum(part.nbytes for part in self.slices)

    @property
    def slab_bytes(self) -> int:
        """Bytes of its slices laid out one after the other, each at an aligned offset."""
        return sum(_aligned(part.nbytes) for part in self.slices)

    @property
    def offsets(self) -> tuple[int, ...]:
        """Where each slice starts in that layout."""
        sizes = (_aligned(part.nbytes) for part in self.slices)
        return tuple(accumulate(sizes, initial=0))[:-1]


def _aligned(nbytes: int) -> int:
    """``nbytes`` rounded up to :data:`SLICE_ALIGNMENT`."""
    return div_ceil(nbytes, SLICE_ALIGNMENT) * SLICE_ALIGNMENT


def _pinned_bytes(nbytes: int) -> int:
    """What the host allocator takes for one page-locked ring: the next power of two."""
    return 0 if nbytes == 0 else 1 << (nbytes - 1).bit_length()


@dataclass(frozen=True, slots=True)
class PlacementLimits:
    """What the weights of one model may take.

    Attributes:
        device_bytes: Device memory for weights and their staging buffers, after the cache, the
            recurrent state and the runtime had their share.
        host_bytes: Host RAM for weights and page-locked staging, after what is kept free.
        file_tier: Whether a unit may stay in the checkpoint file and be read when it is used.
        block_buffers: Most device buffers for :attr:`WeightAccess.BLOCK` units. Two let one be
            filled while the other is read.
        routed_slots: Device slots for copies of :attr:`WeightAccess.ROUTED` units.
    """

    device_bytes: int
    host_bytes: int
    file_tier: bool = False
    block_buffers: int = 2
    routed_slots: int = 16

    def __post_init__(self) -> None:
        require_int(self.device_bytes, "device_bytes", minimum=0)
        require_int(self.host_bytes, "host_bytes", minimum=0)
        require_int(self.block_buffers, "block_buffers", minimum=1)
        require_int(self.routed_slots, "routed_slots", minimum=1)


@dataclass(frozen=True, slots=True)
class StagingPlan:
    """The buffers that units pass through on their way to an operator.

    ``block_bytes`` and ``routed_bytes`` are the largest unit of each kind, so every unit fits.
    Zero buffers means that no unit of the kind is staged.
    """

    block_buffers: int = 0
    block_bytes: int = 0
    routed_slots: int = 0
    routed_bytes: int = 0

    @property
    def device_bytes(self) -> int:
        """Device memory of the buffers and slots."""
        return self.block_buffers * self.block_bytes + self.routed_slots * self.routed_bytes

    @property
    def pinned_bytes(self) -> int:
        """Host memory of the page-locked rings, one for blocks and one for experts."""
        return _pinned_bytes(self.block_buffers * self.block_bytes) + _pinned_bytes(
            self.routed_slots * self.routed_bytes
        )


@dataclass(frozen=True, slots=True)
class WeightPlacement:
    """Every unit of a model with its owner. Immutable: the plan and the load use the same one.

    Attributes:
        units: The units, in the order the model declares them.
        tiers: The owner of each unit.
        staging: The buffers for the units the device does not own.
        device_bytes: Weights the device owns, with the expert cache's zero slot and slot table.
        host_bytes: Weights the host's RAM owns.
        file_bytes: Weights that stay in the checkpoint file.
    """

    units: tuple[WeightUnit, ...] = field(repr=False)
    tiers: tuple[WeightTier, ...] = field(repr=False)
    staging: StagingPlan
    device_bytes: int
    host_bytes: int
    file_bytes: int

    def select(
        self, access: WeightAccess, *tiers: WeightTier
    ) -> tuple[tuple[WeightUnit, WeightTier], ...]:
        """The units read by ``access``, with their owners; only those of ``tiers`` when given."""
        wanted = tiers or tuple(WeightTier)
        return tuple(
            (unit, tier)
            for unit, tier in zip(self.units, self.tiers, strict=True)
            if unit.access is access and tier in wanted
        )

    @property
    def is_resident(self) -> bool:
        """Whether the model runs as if it had no placement: all on the device, nothing staged."""
        return not self.staging.device_bytes and all(
            tier is WeightTier.DEVICE for tier in self.tiers
        )

    @property
    def device_total_bytes(self) -> int:
        """Device memory of the weights and of the staging buffers."""
        return self.device_bytes + self.staging.device_bytes

    @property
    def host_total_bytes(self) -> int:
        """Host memory of the weights and of the page-locked staging buffers."""
        return self.host_bytes + self.staging.pinned_bytes

    def step_bytes(self, *tiers: WeightTier, routed_per_layer: int) -> int:
        """Most bytes one decoded token copies from ``tiers`` to the device.

        Every staged block is copied once per step. Of the experts, at most ``routed_per_layer``
        of a layer are, when the router picks only ones that ``tiers`` own.
        """
        blocks = sum(unit.nbytes for unit, _ in self.select(WeightAccess.BLOCK, *tiers))
        per_layer: dict[int, list[int]] = {}
        for unit, _ in self.select(WeightAccess.ROUTED, *tiers):
            per_layer.setdefault(unit.layer, []).append(unit.nbytes)
        routed = sum(
            sum(sorted(sizes, reverse=True)[:routed_per_layer]) for sizes in per_layer.values()
        )
        return blocks + routed


def plan_placement(
    units: Sequence[WeightUnit],
    limits: PlacementLimits,
    *,
    ranking: Mapping[str, float] | None = None,
) -> WeightPlacement:
    """Give every unit one owner within ``limits``.

    When everything fits the device it owns everything. Otherwise the device owns what every
    token reads, then as many whole blocks as fit beside the staging buffers, then experts. A
    resident block saves its copy in every step, an expert only when it is routed to. Experts are
    taken layer by layer in turn, or by ``ranking`` (higher first). What is left goes to host RAM
    and then, with ``limits.file_tier``, stays in the file. Lookup tables are read by row on the
    host, so they are the first to leave the device and never go to the file.

    Units that need the expert pool (:attr:`WeightUnit.pooled`) are planned the second way even
    when everything fits.

    One staging buffer replaces two when the second one does not fit.

    Raises:
        CapacityError: If the units cannot be placed. The context has ``tier``, ``need``, ``have``
            and ``short`` in bytes.
    """
    resident = sum(unit.nbytes for unit in units)
    if resident <= limits.device_bytes and not any(unit.pooled for unit in units):
        return WeightPlacement(
            units=tuple(units),
            tiers=(WeightTier.DEVICE,) * len(units),
            staging=StagingPlan(),
            device_bytes=resident,
            host_bytes=0,
            file_bytes=0,
        )
    order = _resident_order(units, ranking or {})
    failure: CapacityError | None = None
    for buffers in range(limits.block_buffers, 0, -1):
        try:
            return _place(units, order, limits, buffers)
        except CapacityError as exc:
            failure = exc
    raise failure or _short(WeightTier.DEVICE, resident, limits.device_bytes)


def _short(tier: WeightTier, need: int, have: int) -> CapacityError:
    where = "device memory" if tier is WeightTier.DEVICE else "host RAM"
    return CapacityError(
        f"{where} for the weights: need {need} bytes, have {have}, short {need - have}",
        context={
            "what": f"{where} for the weights",
            "tier": tier.value,
            "need": need,
            "have": have,
            "short": need - have,
        },
    )


def _resident_order(
    units: Sequence[WeightUnit], ranking: Mapping[str, float]
) -> dict[WeightAccess, list[int]]:
    """Positions of the units of each access, the ones to keep closest to the device first."""
    order: dict[WeightAccess, list[int]] = {access: [] for access in WeightAccess}
    for position, unit in enumerate(units):
        order[unit.access].append(position)
    order[WeightAccess.ROUTED].sort(
        key=lambda at: (-ranking.get(units[at].name, 0.0), units[at].index, units[at].layer)
    )
    return order


def _place(
    units: Sequence[WeightUnit],
    order: Mapping[WeightAccess, Sequence[int]],
    limits: PlacementLimits,
    buffers: int,
) -> WeightPlacement:
    """The placement with ``buffers`` block buffers, when some unit has to leave the device."""

    def largest(positions: Iterable[int]) -> int:
        return max((units[at].slab_bytes for at in positions), default=0)

    blocks, routed = order[WeightAccess.BLOCK], order[WeightAccess.ROUTED]
    tiers: dict[int, WeightTier] = dict.fromkeys(order[WeightAccess.ALWAYS], WeightTier.DEVICE)
    used = sum(units[at].nbytes for at in order[WeightAccess.ALWAYS])

    # Cached experts live in the pool: one zero slot, the slot table and the slots for copies.
    slot_bytes = largest(routed)
    pool_bytes = (limits.routed_slots + 1) * slot_bytes + len(routed) * _SLOT_ENTRY_BYTES
    block_total = sum(units[at].nbytes for at in blocks)
    routed_total = sum(units[at].nbytes for at in routed)
    pooled = any(units[at].pooled for at in routed) or (
        bool(routed) and used + block_total + routed_total > limits.device_bytes
    )
    reserved = pool_bytes if pooled else 0

    if used + reserved + block_total <= limits.device_bytes:
        tiers.update(dict.fromkeys(blocks, WeightTier.DEVICE))
        used += block_total
        block_buffers = block_bytes = 0
    else:
        block_buffers, block_bytes = buffers, largest(blocks)
        reserved += block_buffers * block_bytes
        for at in blocks:
            if used + reserved + units[at].nbytes <= limits.device_bytes:
                tiers[at] = WeightTier.DEVICE
                used += units[at].nbytes
    if used + reserved > limits.device_bytes:
        raise _short(WeightTier.DEVICE, used + reserved, limits.device_bytes)
    for at in routed:
        # In the pool every expert takes a slot of the largest one's size.
        cost = slot_bytes if pooled else units[at].nbytes
        if used + reserved + cost > limits.device_bytes:
            break
        tiers[at] = WeightTier.DEVICE
        used += cost

    staging = StagingPlan(
        block_buffers=block_buffers,
        block_bytes=block_bytes,
        routed_slots=limits.routed_slots if pooled else 0,
        routed_bytes=slot_bytes if pooled else 0,
    )
    table_bytes = reserved - staging.device_bytes  # the zero slot and the slot table
    on_host = staging.pinned_bytes
    in_file = 0
    leaving = [*order[WeightAccess.ROWS], *(at for at in (*blocks, *routed) if at not in tiers)]
    for at in leaving:
        unit = units[at]
        size = unit.nbytes if unit.access is WeightAccess.ROWS else unit.slab_bytes
        if on_host + size <= limits.host_bytes:
            tiers[at] = WeightTier.HOST
            on_host += size
        elif limits.file_tier and unit.access is not WeightAccess.ROWS:
            tiers[at] = WeightTier.FILE
            in_file += unit.nbytes
        else:
            need = staging.pinned_bytes + sum(
                units[i].nbytes if units[i].access is WeightAccess.ROWS else units[i].slab_bytes
                for i in (order[WeightAccess.ROWS] if limits.file_tier else leaving)
            )
            raise _short(WeightTier.HOST, need, limits.host_bytes)
    if on_host > limits.host_bytes:
        raise _short(WeightTier.HOST, on_host, limits.host_bytes)
    return WeightPlacement(
        units=tuple(units),
        tiers=tuple(tiers[at] for at in range(len(units))),
        staging=staging,
        device_bytes=used + table_bytes,
        host_bytes=on_host - staging.pinned_bytes,
        file_bytes=in_file,
    )
