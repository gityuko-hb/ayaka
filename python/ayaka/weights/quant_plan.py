"""Ordered module-specific overrides for a checkpoint quantization recipe."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ayaka.utils.dtypes import DType
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Mapping

    from torch import Tensor

    from ayaka.weights.quant import QuantFormat

__all__ = [
    "ModuleQuantRule",
    "QuantBytes",
    "QuantChoice",
    "QuantPlan",
    "profile_format",
    "quant_bytes",
    "sensitivity",
    "solve_quant_plan",
]


@dataclass(frozen=True, slots=True)
class ModuleQuantRule:
    """Per-module quantization rule matching canonical model parameter prefixes."""

    pattern: str
    quant: QuantFormat | None

    def __post_init__(self) -> None:
        if not self.pattern:
            raise ValueError("empty module pattern")
        try:
            re.compile(self.pattern)
        except re.error as error:
            raise ValueError(f"invalid module pattern {self.pattern!r}") from error

    def matches(self, module_name: str) -> bool:
        """Return True when ``pattern`` fully matches ``module_name``."""
        return re.fullmatch(self.pattern, module_name) is not None


@dataclass(frozen=True, slots=True)
class QuantPlan:
    """Sensitivity-aware per-module quantization plan for hybrid and dense checkpoints.

    Rules are checked in order; the first matching rule decides the module's
    :class:`QuantFormat` (``None`` keeps the module in the compute dtype, e.g. BF16
    for GDN decay/update gates ``in_proj_a`` / ``in_proj_b``). Unmatched modules
    inherit ``default``.
    """

    default: QuantFormat | None = None
    rules: tuple[ModuleQuantRule, ...] = ()
    version: int = 1

    def __post_init__(self) -> None:
        if self.version != 1:
            raise ValueError("unsupported QuantPlan version")
        if len({rule.pattern for rule in self.rules}) != len(self.rules):
            raise ValueError("duplicate module pattern")

    @classmethod
    def uniform(cls, quant: QuantFormat | None) -> QuantPlan:
        """Build a single-recipe plan identical to legacy uniform checkpoints."""
        return cls(default=quant, rules=())

    def format_for(self, module_name: str) -> QuantFormat | None:
        """Resolve the :class:`QuantFormat` assigned to ``module_name``."""
        for rule in self.rules:
            if rule.matches(module_name):
                return rule.quant
        return self.default

    def unused_patterns(self, module_names: tuple[str, ...]) -> tuple[str, ...]:
        """Return unmatched or shadowed patterns in declaration order for loader diagnostics."""
        used: set[str] = set()
        for name in module_names:
            for rule in self.rules:
                if rule.matches(name):
                    used.add(rule.pattern)
                    break
        return tuple(rule.pattern for rule in self.rules if rule.pattern not in used)

    @property
    def producers(self) -> frozenset[str]:
        """All distinct quantization producers referenced by this plan."""
        out: set[str] = set()
        if self.default is not None:
            out.add(self.default.producer)
        for rule in self.rules:
            if rule.quant is not None:
                out.add(rule.quant.producer)
        return frozenset(out)

    def validate(self, shapes: Mapping[str, tuple[int, ...]]) -> None:
        if unused := self.unused_patterns(tuple(shapes)):
            raise ValueError(f"unmatched or shadowed rules {unused}")
        for name, shape in shapes.items():
            recipe = self.format_for(name)
            if recipe is not None:
                if len(shape) != 2:
                    raise ValueError(f"{name} requires a matrix")
                quant_bytes(shape[0], shape[1], recipe)


@dataclass(frozen=True, slots=True)
class QuantBytes:
    """Logical tensor allocations. File headers and allocator fragmentation are separate."""

    payload: int
    scales: int = 0
    zeros: int = 0
    table: int = 0
    padding: int = 0
    exceptions: int = 0

    @property
    def total(self) -> int:
        return self.payload + self.scales + self.zeros + self.table + self.padding + self.exceptions


def profile_format(bits: int, group_size: int = 128) -> QuantFormat | None:
    """Formats emitted by the offline writer."""
    from ayaka.weights.quant import QuantFormat

    if bits == 16:
        return None
    if bits == 8:
        return QuantFormat("compressed-tensors", DType.FP8_E4M3, "channel", None, "weight_scale")
    if bits == 4:
        return QuantFormat(
            "compressed-tensors",
            DType.INT4,
            "group",
            None,
            "weight_scale",
            group_size=group_size,
            weight_name="weight_packed",
            packing="packed_k",
        )
    if bits in (2, 3):
        kind = "lut3" if bits == 3 else "lut2"
        return QuantFormat(
            kind,
            DType.INT3 if bits == 3 else DType.INT2,
            "group",
            None,
            "weight_scale",
            group_size=group_size,
            weight_name="weight",
            zero_point_name="weight_zero_point",
            symmetric=True,
            packing=kind,
        )
    raise ValueError(f"unsupported precision A{bits}")


def quant_bytes(
    rows: int,
    cols: int,
    recipe: QuantFormat | None,
    *,
    alignment: int = 1,
    exceptions: int = 0,
    compute_bytes: int = 2,
) -> QuantBytes:
    """Count packed rows, group scales, packed zero points, tables and record padding."""
    for name, value in (
        ("rows", rows),
        ("cols", cols),
        ("alignment", alignment),
        ("compute_bytes", compute_bytes),
    ):
        require_int(value, name, minimum=1)
    require_int(exceptions, "exceptions", minimum=0)
    size = rows * cols * compute_bytes
    scales = zeros = table = 0
    if recipe:
        size = recipe.weight_dtype.nbytes(rows * cols)
        if recipe.producer == "mxfp4":
            if cols % 32:
                raise ValueError("MXFP4 requires groups of 32")
            scales = rows * (cols // 32)
        elif recipe.producer == "nvfp4":
            if cols % 16:
                raise ValueError("NVFP4 requires groups of 16")
            scales = rows * (cols // 16)
        elif recipe.group_size:
            group = recipe.group_size
            if cols % group or group % (32 if recipe.bits in (2, 3) else 8):
                raise ValueError("invalid group or packed shape")
            groups = cols // group
            scales = rows * groups * compute_bytes
            if recipe.producer == "awq" and rows % 8:
                raise ValueError("AWQ needs whole output words")
            if recipe.zero_point_name and recipe.producer not in ("lut2", "lut3"):
                if rows % 8:
                    raise ValueError("packed zero points require whole words")
                zeros = groups * (rows // 8) * 4
            if recipe.producer == "lut3":
                table = 32
            if recipe.producer == "lut2":
                table = 2048
        elif recipe.block:
            a, b = recipe.block
            scales = ((rows + a - 1) // a) * ((cols + b - 1) // b) * 4
        else:
            scales = 4 * (rows if recipe.scale_layout == "channel" else 1)
    pad = (-(size + scales + zeros + table + exceptions)) % alignment
    return QuantBytes(size, scales, zeros, table, pad, exceptions)


def sensitivity(weight: Tensor, restored: Tensor, samples: Tensor) -> float:
    """Mean squared output-vector error per activation row, in FP32."""
    if (
        weight.ndim != 2
        or weight.shape != restored.shape
        or samples.ndim != 2
        or not samples.shape[0]
        or weight.shape[1] != samples.shape[1]
    ):
        raise ValueError("incompatible weight or calibration shape")
    error = (weight.float() - restored.float()) @ samples.float().T
    return float(error.square().double().sum().item()) / samples.shape[0]


@dataclass(frozen=True, slots=True)
class QuantChoice:
    recipe: QuantFormat | None
    nbytes: int
    loss: float
    routes: int | None = None

    def __post_init__(self) -> None:
        require_int(self.nbytes, "nbytes", minimum=0)
        if not math.isfinite(self.loss) or self.loss < 0:
            raise ValueError("invalid sensitivity")
        if self.routes is not None:
            require_int(self.routes, "routes", minimum=0)

    @property
    def bits(self) -> int:
        return 16 if self.recipe is None else self.recipe.bits


def solve_quant_plan(
    choices: Mapping[str, tuple[QuantChoice, ...]],
    budget: int,
    *,
    floor: int = 0,
    min_routes: int = 16,
) -> QuantPlan:
    """Exact multiple-choice knapsack over the nondominated byte/loss frontier."""
    if floor not in (0, 2, 3, 4, 8, 16):
        raise ValueError("unsupported precision floor")
    require_int(min_routes, "min_routes", minimum=0)
    options: dict[str, tuple[QuantChoice, ...]] = {}
    for name, group in choices.items():
        allowed = tuple(
            c
            for c in group
            if c.bits >= floor and (c.routes is None or c.routes >= min_routes or c.bits == 16)
        )
        if not allowed:
            raise ValueError(f"unsupported profile or shape for {name}")
        options[name] = allowed
    lower = sum(min(c.nbytes for c in group) for group in options.values())
    if budget < lower:
        raise ValueError(
            f"need {lower} weight bytes, available {budget}, short by {lower - budget} bytes"
        )
    # A cheaper state with no higher loss dominates every extension of this state.
    frontier: dict[int, tuple[float, tuple[QuantChoice, ...]]] = {0: (0.0, ())}
    for group in options.values():
        lower -= min(c.nbytes for c in group)
        merged: dict[int, tuple[float, tuple[QuantChoice, ...]]] = {}
        for size, (loss, path) in frontier.items():
            for c in group:
                cost = size + c.nbytes
                score = loss + c.loss
                if cost + lower <= budget and (cost not in merged or score < merged[cost][0]):
                    merged[cost] = (score, (*path, c))
        frontier = {}
        best = math.inf
        for cost, state in sorted(merged.items()):
            if state[0] < best:
                best = state[0]
                frontier[cost] = state
    selected = frontier[max(frontier)][1]
    return QuantPlan(
        rules=tuple(
            ModuleQuantRule(re.escape(name), choice.recipe)
            for name, choice in zip(options, selected, strict=True)
        )
    )
