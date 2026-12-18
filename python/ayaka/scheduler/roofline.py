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

    def __post_init__(self) -> None:
        require_int(self.nbytes, "nbytes", minimum=0)
        require_int(self.num_sync_points, "num_sync_points", minimum=0)
        if not math.isfinite(self.bits) or self.bits <= 0.0:
            raise ValueError(f"bits must be positive, got {self.bits}")

    @property
    def num_params(self) -> float:
        """Approximate parameter count implied by ``nbytes`` and ``bits``."""
        return (8.0 * self.nbytes) / self.bits


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    """Observed or probed host/link throughput in SI units (bytes/s, FLOP/s, seconds)."""

    pcie_bytes_per_second: float
    host_bytes_per_second: float
    shared_bytes_per_second: float
    cpu_flops_per_second: float
    sync_seconds: float = 6e-6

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


@dataclass(frozen=True, slots=True)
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
        effective_rows: int,
        is_prefill: bool = False,
    ) -> RooflineDecision:
        """Select ``CPU``, ``STREAM``, or ``HYBRID(q*)`` with hysteresis."""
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
