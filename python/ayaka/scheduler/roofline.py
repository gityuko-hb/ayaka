"""Estimate host execution, transfer and hybrid costs for spilled weights."""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass

from ayaka.utils.validation import require_int

__all__ = [
    "ExecutionPath",
    "HardwareProfile",
    "OnlineRooflineSwitcher",
    "RooflineDecision",
    "SpilledSegment",
    "crossover_batch_size",
]


class ExecutionPath(enum.StrEnum):
    """Execution strategy selected for spilled weight segments on a step."""

    CPU = "cpu"
    STREAM = "stream"
    HYBRID = "hybrid"


@dataclass(frozen=True, slots=True)
class SpilledSegment:
    """Description of a spilled dense tile group or MoE miss payload."""

    nbytes: int
    bits: float
    num_sync_points: int = 64
    is_moe: bool = False
    miss_rate: float = 1.0
    gpu_cache_fraction: float = 0.0

    def __post_init__(self) -> None:
        require_int(self.nbytes, "nbytes", minimum=0)
        require_int(self.num_sync_points, "num_sync_points", minimum=0)
        if not math.isfinite(self.bits) or self.bits <= 0.0:
            raise ValueError(f"bits must be positive, got {self.bits}")

    @property
    def num_params(self) -> float:
        """Approximate parameter count implied by ``nbytes`` and ``bits``."""
        return (8.0 * self.nbytes) / self.bits


@dataclass(frozen=True, slots=True, init=False)
class HardwareProfile:
    """Observed or probed host/link throughput in SI units (bytes/s, FLOP/s, seconds)."""

    pcie_bytes_per_second: float
    host_bytes_per_second: float
    shared_bytes_per_second: float
    cpu_flops_per_second: float
    sync_seconds: float

    def __init__(
        self,
        pcie_bytes_per_second: float | None = None,
        host_bytes_per_second: float | None = None,
        shared_bytes_per_second: float | None = None,
        cpu_flops_per_second: float | None = None,
        sync_seconds: float | None = None,
        *,
        bw_pcie_bps: float | None = None,
        bw_cpu_bps: float | None = None,
        bw_dram_total_bps: float | None = None,
        f_cpu_flops: float | None = None,
        t_sync_s: float | None = None,
    ) -> None:
        if bw_pcie_bps is not None:
            if pcie_bytes_per_second is not None:
                raise ValueError("duplicate pcie_bytes_per_second")
            pcie_bytes_per_second = bw_pcie_bps
        if pcie_bytes_per_second is None:
            raise TypeError("missing pcie_bytes_per_second")
        object.__setattr__(self, "pcie_bytes_per_second", pcie_bytes_per_second)
        if bw_cpu_bps is not None:
            if host_bytes_per_second is not None:
                raise ValueError("duplicate host_bytes_per_second")
            host_bytes_per_second = bw_cpu_bps
        if host_bytes_per_second is None:
            raise TypeError("missing host_bytes_per_second")
        object.__setattr__(self, "host_bytes_per_second", host_bytes_per_second)
        if bw_dram_total_bps is not None:
            if shared_bytes_per_second is not None:
                raise ValueError("duplicate shared_bytes_per_second")
            shared_bytes_per_second = bw_dram_total_bps
        if shared_bytes_per_second is None:
            raise TypeError("missing shared_bytes_per_second")
        object.__setattr__(self, "shared_bytes_per_second", shared_bytes_per_second)
        if f_cpu_flops is not None:
            if cpu_flops_per_second is not None:
                raise ValueError("duplicate cpu_flops_per_second")
            cpu_flops_per_second = f_cpu_flops
        if cpu_flops_per_second is None:
            raise TypeError("missing cpu_flops_per_second")
        object.__setattr__(self, "cpu_flops_per_second", cpu_flops_per_second)
        if t_sync_s is not None:
            if sync_seconds is not None:
                raise ValueError("duplicate sync_seconds")
            sync_seconds = t_sync_s
        if sync_seconds is None:
            sync_seconds = 6e-6
        object.__setattr__(self, "sync_seconds", sync_seconds)
        self.__post_init__()

    @property
    def bw_pcie_bps(self) -> float:
        return self.pcie_bytes_per_second

    @property
    def bw_cpu_bps(self) -> float:
        return self.host_bytes_per_second

    @property
    def bw_dram_total_bps(self) -> float:
        return self.shared_bytes_per_second

    @property
    def f_cpu_flops(self) -> float:
        return self.cpu_flops_per_second

    @property
    def t_sync_s(self) -> float:
        return self.sync_seconds

    def __post_init__(self) -> None:
        rates = (
            self.pcie_bytes_per_second,
            self.host_bytes_per_second,
            self.shared_bytes_per_second,
            self.cpu_flops_per_second,
        )
        if any(not math.isfinite(rate) or rate <= 0 for rate in rates):
            raise ValueError("throughput must be finite and positive")
        if not math.isfinite(self.sync_seconds) or self.sync_seconds < 0:
            raise ValueError("synchronization time must be finite and nonnegative")


def _decision_field[T](name: str, value: T | None, alias: T | None = None) -> T:
    if alias is not None:
        if value is not None:
            raise TypeError(f"duplicate {name}")
        return alias
    if value is None:
        raise TypeError(f"missing {name}")
    return value


@dataclass(frozen=True, slots=True, init=False)
class RooflineDecision:
    """Per-step execution choice returned by :class:`OnlineRooflineSwitcher`."""

    path: ExecutionPath
    stream_fraction: float  # PCIe share in [0.0, 1.0] (1.0 for STREAM, 0.0 for CPU)
    effective_rows: int
    crossover_rows: float  # Ideal compute/transfer crossover, excluding synchronization.
    est_cpu_s: float
    est_stream_s: float
    est_hybrid_s: float
    switched: bool

    def __init__(
        self,
        path: ExecutionPath,
        stream_fraction: float | None = None,
        effective_rows: int | None = None,
        crossover_rows: float | None = None,
        est_cpu_s: float | None = None,
        est_stream_s: float | None = None,
        est_hybrid_s: float | None = None,
        switched: bool | None = None,
        *,
        q_star: float | None = None,
        b_eff: int | None = None,
        b_star: float | None = None,
    ) -> None:
        """Accept q_star, b_eff and b_star as aliases for the corresponding fields."""
        fraction = _decision_field("stream_fraction", stream_fraction, q_star)
        rows = _decision_field("effective_rows", effective_rows, b_eff)
        crossover = _decision_field("crossover_rows", crossover_rows, b_star)
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "stream_fraction", fraction)
        object.__setattr__(self, "effective_rows", rows)
        object.__setattr__(self, "crossover_rows", crossover)
        object.__setattr__(self, "est_cpu_s", _decision_field("est_cpu_s", est_cpu_s))
        object.__setattr__(self, "est_stream_s", _decision_field("est_stream_s", est_stream_s))
        object.__setattr__(self, "est_hybrid_s", _decision_field("est_hybrid_s", est_hybrid_s))
        object.__setattr__(self, "switched", _decision_field("switched", switched))

    @property
    def b_eff(self) -> int:
        return self.effective_rows

    @property
    def q_star(self) -> float:
        return self.stream_fraction

    @property
    def b_star(self) -> float:
        return self.crossover_rows


def crossover_batch_size(profile: HardwareProfile, bits: float) -> float:
    """Ideal crossover between GPU PCIe streaming and CPU tile compute.

    This estimate excludes synchronization, segment size, hybrid execution and
    hysteresis. Use the decision's path and timing estimates for a specific segment.

    For a faster link the crossover is one row. Otherwise:
    ``B* = F_cpu * bits / (16 * BW_pcie)``.
    """
    if not math.isfinite(bits) or bits <= 0.0:
        raise ValueError("bits must be finite and positive")
    if profile.pcie_bytes_per_second >= profile.host_bytes_per_second:
        return 1.0
    return (profile.cpu_flops_per_second * bits) / (16.0 * profile.pcie_bytes_per_second)


class OnlineRooflineSwitcher:
    """Stateful EMA + hysteresis switcher between CPU split, PCIe stream, and hybrid ``q*``."""

    def __init__(
        self,
        initial: HardwareProfile,
        *,
        ema_alpha: float = 0.15,
        hysteresis_steps: int = 3,
        min_switch_gain: float = 0.10,
    ) -> None:
        if not 0 < ema_alpha <= 1 or not 0 <= min_switch_gain <= 1:
            raise ValueError("invalid smoothing factor or switching threshold")
        self._bw_pcie = initial.pcie_bytes_per_second
        self._bw_cpu = initial.host_bytes_per_second
        self._bw_dram = initial.shared_bytes_per_second
        self._f_cpu = initial.cpu_flops_per_second
        self._t_sync = initial.sync_seconds
        self._alpha = ema_alpha
        self._hysteresis = require_int(hysteresis_steps, "hysteresis_steps", minimum=1)
        self._min_gain = min_switch_gain
        self._active_path: ExecutionPath | None = None
        self._candidate_path: ExecutionPath | None = None
        self._candidate_streak: int = 0

    @property
    def profile(self) -> HardwareProfile:
        """Current EMA-smoothed hardware profile."""
        return HardwareProfile(
            pcie_bytes_per_second=self._bw_pcie,
            host_bytes_per_second=self._bw_cpu,
            shared_bytes_per_second=self._bw_dram,
            cpu_flops_per_second=self._f_cpu,
            sync_seconds=self._t_sync,
        )

    def observe(
        self,
        *,
        pcie_bps: float | None = None,
        cpu_bps: float | None = None,
        dram_total_bps: float | None = None,
        cpu_flops: float | None = None,
    ) -> None:
        """Update bandwidth/compute EMAs from actual measured step timings."""
        samples = (pcie_bps, cpu_bps, dram_total_bps, cpu_flops)
        if any(value is not None and not math.isfinite(value) for value in samples):
            raise ValueError("observations must be finite")
        smoothing = self._alpha
        if pcie_bps is not None and pcie_bps > 0:
            self._bw_pcie = (1.0 - smoothing) * self._bw_pcie + smoothing * pcie_bps
        if cpu_bps is not None and cpu_bps > 0:
            self._bw_cpu = (1.0 - smoothing) * self._bw_cpu + smoothing * cpu_bps
        if dram_total_bps is not None and dram_total_bps > 0:
            self._bw_dram = (1.0 - smoothing) * self._bw_dram + smoothing * dram_total_bps
        if cpu_flops is not None and cpu_flops > 0:
            self._f_cpu = (1.0 - smoothing) * self._f_cpu + smoothing * cpu_flops

    def decide(
        self,
        segment: SpilledSegment,
        *,
        effective_rows: int | None = None,
        b_eff: int | None = None,
        is_prefill: bool = False,
    ) -> RooflineDecision:
        """Select ``CPU``, ``STREAM``, or ``HYBRID(q*)`` with hysteresis."""
        if effective_rows is None:
            effective_rows = b_eff
        elif b_eff is not None:
            raise ValueError("duplicate effective row count")
        if effective_rows is None:
            raise TypeError("missing effective row count")
        require_int(effective_rows, "effective_rows", minimum=1)
        profile = self.profile
        crossover_rows = crossover_batch_size(profile, segment.bits)

        if segment.nbytes == 0:
            return RooflineDecision(
                path=ExecutionPath.STREAM,
                stream_fraction=1.0,
                effective_rows=effective_rows,
                crossover_rows=crossover_rows,
                est_cpu_s=0.0,
                est_stream_s=0.0,
                est_hybrid_s=0.0,
                switched=False,
            )

        transfer_seconds = segment.nbytes / self._bw_pcie
        cpu_seconds = (
            max(
                segment.nbytes / self._bw_cpu,
                (2.0 * segment.num_params * effective_rows) / self._f_cpu,
            )
            + segment.num_sync_points * self._t_sync
        )

        bw_cpu_eff = min(self._bw_cpu, (self._f_cpu * segment.bits) / (16.0 * effective_rows))
        stream_fraction = self._bw_pcie / (self._bw_pcie + bw_cpu_eff)
        hybrid_seconds = (
            max(
                segment.nbytes / (self._bw_pcie + bw_cpu_eff),
                segment.nbytes / self._bw_dram,
            )
            + segment.num_sync_points * self._t_sync
        )

        times = {
            ExecutionPath.CPU: cpu_seconds,
            ExecutionPath.STREAM: transfer_seconds,
            ExecutionPath.HYBRID: hybrid_seconds,
        }
        # Prefill uses a separate policy and must not change the decode streak.
        if is_prefill:
            return RooflineDecision(
                path=ExecutionPath.STREAM,
                stream_fraction=1.0,
                effective_rows=effective_rows,
                crossover_rows=crossover_rows,
                est_cpu_s=cpu_seconds,
                est_stream_s=transfer_seconds,
                est_hybrid_s=hybrid_seconds,
                switched=False,
            )
        chosen = min(times, key=times.__getitem__)
        switched = False
        if self._active_path is None:
            self._active_path = chosen
            switched = True
        elif chosen != self._active_path:
            cur_t = times[self._active_path]
            new_t = times[chosen]
            gain = (cur_t - new_t) / cur_t if cur_t > 0 else 0.0
            if gain >= self._min_gain:
                if chosen == self._candidate_path:
                    self._candidate_streak += 1
                else:
                    self._candidate_path = chosen
                    self._candidate_streak = 1
                if self._candidate_streak >= self._hysteresis:
                    self._active_path = chosen
                    self._candidate_path = None
                    self._candidate_streak = 0
                    switched = True
            else:
                self._candidate_path = None
                self._candidate_streak = 0
        else:
            self._candidate_path = None
            self._candidate_streak = 0

        final_path = self._active_path
        final_q = (
            1.0
            if final_path is ExecutionPath.STREAM
            else (0.0 if final_path is ExecutionPath.CPU else stream_fraction)
        )
        return RooflineDecision(
            path=final_path,
            stream_fraction=final_q,
            effective_rows=effective_rows,
            crossover_rows=crossover_rows,
            est_cpu_s=cpu_seconds,
            est_stream_s=transfer_seconds,
            est_hybrid_s=hybrid_seconds,
            switched=switched,
        )

    def should_speculate_on_moe(
        self,
        *,
        num_experts: int,
        top_k: int,
        verify_rows: int,
        expected_accept: float,
        miss_rate: float,
    ) -> bool:
        """Return False when MoE offload unique-expert expansion outweighs speculative gain."""
        if miss_rate <= 0.05:
            return True
        # Expected unique experts per layer under uniform routing: E * (1 - (1 - k/E)^B)
        unique_1 = float(top_k)
        unique_v = num_experts * (1.0 - (1.0 - top_k / num_experts) ** verify_rows)
        expansion = unique_v / max(unique_1, 1.0)
        # Speculation pays off only if accepted tokens exceed the miss-weighted transfer expansion
        effective_cost_mult = 1.0 + miss_rate * (expansion - 1.0)
        return expected_accept > effective_cost_mult * 1.05
