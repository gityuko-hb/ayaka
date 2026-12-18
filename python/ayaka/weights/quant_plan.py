"""Ordered module-specific overrides for a checkpoint quantization recipe."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ayaka.weights.quant import QuantFormat

__all__ = ["ModuleQuantRule", "QuantPlan"]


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

    def __post_init__(self) -> None:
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
