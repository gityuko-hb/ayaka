"""GDN-aware DSpark ragged verification controller with Sequential Temperature Scaling (STS).

Implements:
- :class:`SequentialTempCalibrator`: per-position temperature scaling turning raw drafter
  confidences into calibrated acceptance probabilities (ECE ~1-2%).
- :class:`DSparkGDNCostModel`: additive verification wall-time model including the linear-
  attention recurrence cost term ``c_gdn * M`` and weight-read term ``theta_w(M)`` (flat
  under PCIe streaming, compute-scaled above the GPU ridge point).
- :class:`DSparkGDNController`: greedy max-heap ragged batch allocator selecting per-request
  draft window lengths ``l_r`` to maximize ``E[tokens] / T(bs, M)`` across all active requests
  in a batch (auto-shrinking ``K`` at high resident concurrency, auto-extending under spill).

Pure Python (imports no torch).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayaka.speculative.proposer import Proposal

__all__ = [
    "DSparkGDNController",
    "DSparkGDNCostModel",
    "RaggedBatchPlan",
    "SequentialTempCalibrator",
    "expected_calibration_error",
]


def _clamp_prob(p: float) -> float:
    return min(1.0 - 1e-6, max(1e-6, p))


def _logit(p: float) -> float:
    c = _clamp_prob(p)
    return math.log(c / (1.0 - c))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def expected_calibration_error(
    probs: Sequence[float],
    accepted: Sequence[bool],
    *,
    num_bins: int = 10,
) -> float:
    """Compute binned Expected Calibration Error (ECE) over ``(prob, accepted)`` pairs."""
    n = len(probs)
    if n == 0 or n != len(accepted):
        return 0.0
    bins_sum_p = [0.0] * num_bins
    bins_sum_y = [0.0] * num_bins
    bins_cnt = [0] * num_bins
    for p, y in zip(probs, accepted, strict=True):
        c = min(1.0, max(0.0, float(p)))
        idx = min(num_bins - 1, int(c * num_bins))
        bins_sum_p[idx] += c
        bins_sum_y[idx] += 1.0 if y else 0.0
        bins_cnt[idx] += 1
    ece = 0.0
    for sp, sy, cnt in zip(bins_sum_p, bins_sum_y, bins_cnt, strict=True):
        if cnt > 0:
            ece += (cnt / n) * abs((sy / cnt) - (sp / cnt))
    return ece


class SequentialTempCalibrator:
    """Per-position Sequential Temperature Scaling (STS) calibrator."""

    def __init__(self, max_positions: int = 16, *, lr: float = 0.05) -> None:
        self._max_pos = require_int(max_positions, "max_positions", minimum=1)
        self._lr = float(lr)
        # Store log_temp so temperature T_j = exp(log_temp_j) stays strictly positive
        self._log_temps: list[float] = [0.0] * self._max_pos

    def temperature(self, position: int) -> float:
        """Current calibration temperature at 0-based draft ``position``."""
        idx = min(max(0, position), self._max_pos - 1)
        return math.exp(self._log_temps[idx])

    def calibrate(self, position: int, raw_prob: float) -> float:
        """Map raw drafter confidence at ``position`` to a calibrated acceptance probability."""
        t = self.temperature(position)
        return _sigmoid(_logit(raw_prob) / t)

    def survival_probs(self, raw_probs: Sequence[float]) -> tuple[float, ...]:
        """Calibrated cumulative survival probabilities ``a_j = prod_{i <= j} c_i``."""
        out: list[float] = []
        prod = 1.0
        for pos, p in enumerate(raw_probs):
            prod *= self.calibrate(pos, p)
            out.append(prod)
        return tuple(out)

    def update(self, raw_probs: Sequence[float], accepted_count: int) -> None:
        """Online NLL gradient step updating temperature at each observed draft position."""
        for pos, p in enumerate(raw_probs):
            if pos >= self._max_pos:
                break
            # Observe outcome at pos iff all prior draft tokens were accepted.
            if pos > accepted_count:
                break
            y = 1.0 if pos < accepted_count else 0.0
            logit = _logit(p)
            t = self.temperature(pos)
            pred = _sigmoid(logit / t)
            # d NLL / d log_t = (y - pred) * (logit / t)
            grad = (y - pred) * (logit / t)
            self._log_temps[pos] = max(-2.0, min(2.0, self._log_temps[pos] - self._lr * grad))


@dataclass(frozen=True, slots=True)
class DSparkGDNCostModel:
    """Additive verification latency model ``T(bs, M)`` in milliseconds."""

    bias_ms: float = 1.0
    alpha_per_req_ms: float = 0.25
    weight_base_ms: float = 14.0      # resident ~14 ms; spilled 8 GB Gen5 ~151.5 ms
    weight_ridge_tokens: int = 24     # RTX 5070 Ti W4A16 VRAM ridge ~24.5; PCIe5 ~416
    weight_slope_ms: float = 0.55     # compute slope above ridge
    c_gdn_per_token_ms: float = 0.15  # varlen GDN verify cost per row
    c_commit_ms: float = 0.35         # delayed factor-buffer commit

    def step_time_ms(self, batch_size: int, total_rows: int) -> float:
        """Predict verification step latency in milliseconds for ``(batch_size, M)``."""
        excess = max(0, total_rows - self.weight_ridge_tokens)
        theta_w = self.weight_base_ms + self.weight_slope_ms * excess
        return (
            self.bias_ms
            + self.alpha_per_req_ms * batch_size
            + theta_w
            + self.c_gdn_per_token_ms * total_rows
            + self.c_commit_ms
        )


@dataclass(frozen=True, slots=True)
class RaggedBatchPlan:
    """Per-request draft lengths ``lengths`` and rounded CUDA-graph verification tier."""

    lengths: tuple[int, ...]
    total_rows: int
    graph_tier: int
    expected_tokens: float
    predicted_ms: float


class DSparkGDNController:
    """Greedy max-heap ragged verify window allocator with GDN cost awareness."""

    def __init__(
        self,
        cost_model: DSparkGDNCostModel | None = None,
        *,
        calibrator: SequentialTempCalibrator | None = None,
        graph_tiers: Sequence[int] = (8, 12, 16, 24, 32, 48, 64),
    ) -> None:
        self.cost_model = cost_model or DSparkGDNCostModel()
        self.calibrator = calibrator or SequentialTempCalibrator()
        self._tiers = tuple(sorted(set(graph_tiers)))
        self.max_allowed_rows: int | None = None
        self._rounds = 0
        self._total_drafts = 0
        self._total_accepted = 0

    def proposal_probs(self, proposal: Proposal, limit: int) -> tuple[float, ...]:
        """Extract raw per-position draft probabilities from ``proposal`` (up to ``limit``)."""
        n = min(len(proposal.tokens), limit)
        if n <= 0:
            return ()
        if proposal.probs:
            return tuple(float(p) for p in proposal.probs[:n])
        # Heuristic prior for lookup/suffix match-length proposals without explicit logits.
        base = min(0.95, 0.55 + 0.04 * max(0, proposal.confidence))
        return tuple(max(0.10, base * (0.92**pos)) for pos in range(n))

    def choose_k(
        self,
        proposal: Proposal,
        max_k: int,
        *,
        batch_size: int,
        context_len: int,
    ) -> int:
        """Single-request ``DraftController`` adapter over :meth:`allocate_windows`."""
        del context_len
        cap = min(len(proposal.tokens), max_k)
        if self.max_allowed_rows is not None:
            per_req = max(0, (self.max_allowed_rows // max(1, batch_size)) - 1)
            cap = min(cap, per_req)
        if cap <= 0:
            return 0
        probs = self.proposal_probs(proposal, cap)
        plan = self.allocate_windows([probs], max_k_per_request=[cap])
        return plan.lengths[0]

    def observe(
        self,
        *,
        source: str,
        confidence: int,
        k: int,
        accepted: int,
        batch_size: int,
        context_len: int,
        round_seconds: float,
    ) -> None:
        """Update online STS calibration and acceptance statistics after a completed round."""
        del source, batch_size, context_len, round_seconds
        if k <= 0:
            return
        self._rounds += 1
        self._total_drafts += k
        self._total_accepted += accepted
        base = min(0.95, 0.55 + 0.04 * max(0, confidence))
        raw = [max(0.10, base * (0.92**pos)) for pos in range(k)]
        self.calibrator.update(raw, accepted)

    def stats(self) -> dict[str, int]:
        """Return acceptance summary counters."""
        return {
            "rounds": self._rounds,
            "total_drafts": self._total_drafts,
            "total_accepted": self._total_accepted,
        }

    def round_to_tier(self, total_rows: int) -> int:
        """Round ``total_rows`` up to the nearest captured CUDA-graph verification tier."""
        for tier in self._tiers:
            if total_rows <= tier:
                return tier
        return total_rows

    def allocate_windows(
        self,
        per_request_probs: Sequence[Sequence[float]],
        *,
        max_k_per_request: Sequence[int] | None = None,
    ) -> RaggedBatchPlan:
        """Select per-request draft counts ``l_r`` maximizing ``E[tokens] / T(bs, M)``."""
        bs = len(per_request_probs)
        if bs == 0:
            return RaggedBatchPlan((), 0, 0, 0.0, 0.0)

        survivals = [self.calibrator.survival_probs(probs) for probs in per_request_probs]
        limits = (
            [min(len(s), int(lim)) for s, lim in zip(survivals, max_k_per_request, strict=True)]
            if max_k_per_request is not None
            else [len(s) for s in survivals]
        )

        lengths = [0] * bs
        total_rows = bs
        tau = float(bs)  # each request always emits at least 1 bonus/target token

        # Max-heap via negative expected marginal token gain
        heap: list[tuple[float, int]] = []
        for r in range(bs):
            if limits[r] > 0:
                heapq.heappush(heap, (-survivals[r][0], r))

        while heap:
            neg_gain, r = heapq.heappop(heap)
            gain = -neg_gain
            cur_tps = tau / self.cost_model.step_time_ms(bs, total_rows)
            nxt_tps = (tau + gain) / self.cost_model.step_time_ms(bs, total_rows + 1)
            if nxt_tps <= cur_tps:
                break
            lengths[r] += 1
            total_rows += 1
            tau += gain
            if lengths[r] < limits[r]:
                heapq.heappush(heap, (-survivals[r][lengths[r]], r))

        tier = self.round_to_tier(total_rows)
        return RaggedBatchPlan(
            lengths=tuple(lengths),
            total_rows=total_rows,
            graph_tier=tier,
            expected_tokens=tau,
            predicted_ms=self.cost_model.step_time_ms(bs, total_rows),
        )
