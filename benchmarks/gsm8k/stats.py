"""Statistics of #226: intervals for one run, paired comparisons and what they can detect.

Every function takes counts or values read from run files. Nothing here knows an engine.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

BOOTSTRAP_SEED = 226
BOOTSTRAP_RESAMPLES = 10_000
_NORMAL = statistics.NormalDist()


def wilson(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """The Wilson score interval of a proportion."""
    if total < 1 or not 0 <= successes <= total:
        raise ValueError(f"need 0 <= successes <= total and total >= 1, got {successes}/{total}")
    z = _NORMAL.inv_cdf(0.5 + confidence / 2)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    # Rounding must not push the exact bounds at 0 and n past 0 and 1.
    low = 0.0 if successes == 0 else center - half
    high = 1.0 if successes == total else center + half
    return low, high


def sign_test(wins: int, losses: int) -> float:
    """The exact two-sided sign test (McNemar's exact test) over the discordant pairs."""
    discordant = wins + losses
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**discordant)


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm's step-down adjusted p-values, in the input order."""
    count = len(p_values)
    adjusted = [0.0] * count
    running = 0.0
    for rank, index in enumerate(sorted(range(count), key=lambda i: p_values[i])):
        running = max(running, min(1.0, (count - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def mde(discordant: int, total: int, *, alpha: float = 0.05, power: float = 0.8) -> float:
    """The smallest paired accuracy difference a run of ``total`` questions detects.

    A fraction, from the normal approximation of McNemar's test at the observed share of
    discordant pairs. It covers question sampling only, not run-to-run variation.
    """
    if total < 1 or not 0 <= discordant <= total:
        raise ValueError(f"need 0 <= discordant <= total, got {discordant}/{total}")
    z = _NORMAL.inv_cdf(1 - alpha / 2) + _NORMAL.inv_cdf(power)
    return z * math.sqrt(discordant) / total


def quartiles(values: Sequence[float]) -> tuple[float, float, float]:
    """First quartile, median and third quartile (linear interpolation)."""
    q1, q2, q3 = np.percentile(np.asarray(values, dtype=np.float64), [25, 50, 75])
    return float(q1), float(q2), float(q3)


@dataclass(frozen=True, slots=True)
class Paired:
    """A paired comparison of two runs over the same questions, A minus B."""

    wins: int
    losses: int
    total: int
    difference: float
    low: float
    high: float
    p_value: float
    detectable: float


def paired(a: Sequence[bool], b: Sequence[bool]) -> Paired:
    """Compare two runs question by question.

    The 95% interval resamples questions (seed 226, 10,000 resamples). Drawing the three paired
    outcomes from a multinomial is the same as resampling the questions with replacement.
    """
    if len(a) != len(b) or not a:
        raise ValueError(f"need two runs over the same questions, got {len(a)} and {len(b)}")
    total = len(a)
    wins = sum(x and not y for x, y in zip(a, b, strict=True))
    losses = sum(y and not x for x, y in zip(a, b, strict=True))
    shares = [wins / total, losses / total, (total - wins - losses) / total]
    draws = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        total, shares, size=BOOTSTRAP_RESAMPLES
    )
    low, high = np.percentile((draws[:, 0] - draws[:, 1]) / total, [2.5, 97.5])
    return Paired(
        wins=wins,
        losses=losses,
        total=total,
        difference=(wins - losses) / total,
        low=float(low),
        high=float(high),
        p_value=sign_test(wins, losses),
        detectable=mde(wins + losses, total),
    )


def first_divergence(a: Sequence[int], b: Sequence[int]) -> int | None:
    """Index of the first differing token, or ``None`` when the sequences are equal.

    When one sequence is a prefix of the other, they diverge where the shorter one ends.
    """
    for index, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return index
    return None if len(a) == len(b) else min(len(a), len(b))
