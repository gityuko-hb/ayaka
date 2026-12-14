"""Online Roofline execution switcher for spilled dense tiles and MoE experts.

Computes the exact crossover batch size ``B* = F_cpu * bits / (16 * BW_pcie)`` and
bandwidth-optimal hybrid split fraction ``q*(B_eff)`` as a function of the effective
step token count ``B_eff = sum(1 + K_r)`` (counting every speculative verification row).
Updates hardware bandwidth EMAs continuously from observed transfers and enforces
hysteresis so CUDA-graph plan tiers never thrash.

Pure Python (no torch or CUDA imports).
"""

from __future__ import annotations

import enum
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
        if self.bits <= 0.0:
            raise ValueError(f"bits must be positive, got {self.bits}")

    @property
    def num_params(self) -> float:
        """Approximate parameter count implied by ``nbytes`` and ``bits``."""
        return (8.0 * self.nbytes) / self.bits


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    """Observed or probed host/link throughput in SI units (bytes/s, FLOP/s, seconds)."""

    bw_pcie_bps: float  # e.g. 52.8e9 (PCIe Gen5) or 25.0e9 (PCIe Gen4)
    bw_cpu_bps: float  # e.g. 62.0e9 (DDR5 effective CPU GEMV read)
    bw_dram_total_bps: float  # e.g. 80.0e9 (shared DRAM ceiling under concurrent DMA+CPU)
    f_cpu_flops: float  # e.g. 1.5e12 (desktop Zen 5 quantized GEMV compute)
    t_sync_s: float = 6e-6  # doorbell cuStreamWaitValue64 latency (~6 us/layer)


@dataclass(frozen=True, slots=True)
class RooflineDecision:
    """Per-step execution choice returned by :class:`OnlineRooflineSwitcher`."""

    path: ExecutionPath
    q_star: float  # PCIe share in [0.0, 1.0] (1.0 for STREAM, 0.0 for CPU)
    b_eff: int
    b_star: float
    est_cpu_s: float
    est_stream_s: float
    est_hybrid_s: float
    switched: bool


def crossover_batch_size(profile: HardwareProfile, bits: float) -> float:
    """Closed-form crossover ``B*`` where GPU PCIe streaming beats CPU tile compute.

    When ``BW_pcie >= BW_cpu``, GPU streaming wins from ``B_eff = 1``. Otherwise:
    ``B* = F_cpu * bits / (16 * BW_pcie)``.
    """
    if profile.bw_pcie_bps >= profile.bw_cpu_bps:
        return 1.0
    return (profile.f_cpu_flops * bits) / (16.0 * profile.bw_pcie_bps)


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
        self._bw_pcie = initial.bw_pcie_bps
        self._bw_cpu = initial.bw_cpu_bps
        self._bw_dram = initial.bw_dram_total_bps
        self._f_cpu = initial.f_cpu_flops
        self._t_sync = initial.t_sync_s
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
            bw_pcie_bps=self._bw_pcie,
            bw_cpu_bps=self._bw_cpu,
            bw_dram_total_bps=self._bw_dram,
            f_cpu_flops=self._f_cpu,
            t_sync_s=self._t_sync,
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
        a = self._alpha
        if pcie_bps is not None and pcie_bps > 0:
            self._bw_pcie = (1.0 - a) * self._bw_pcie + a * pcie_bps
        if cpu_bps is not None and cpu_bps > 0:
            self._bw_cpu = (1.0 - a) * self._bw_cpu + a * cpu_bps
        if dram_total_bps is not None and dram_total_bps > 0:
            self._bw_dram = (1.0 - a) * self._bw_dram + a * dram_total_bps
        if cpu_flops is not None and cpu_flops > 0:
            self._f_cpu = (1.0 - a) * self._f_cpu + a * cpu_flops

    def decide(
        self,
        segment: SpilledSegment,
        *,
        b_eff: int,
        is_prefill: bool = False,
    ) -> RooflineDecision:
        """Select ``CPU``, ``STREAM``, or ``HYBRID(q*)`` with hysteresis."""
        require_int(b_eff, "b_eff", minimum=1)
        prof = self.profile
        b_star = crossover_batch_size(prof, segment.bits)

        if segment.nbytes == 0:
            return RooflineDecision(
                path=ExecutionPath.STREAM,
                q_star=1.0,
                b_eff=b_eff,
                b_star=b_star,
                est_cpu_s=0.0,
                est_stream_s=0.0,
                est_hybrid_s=0.0,
                switched=False,
            )

        t_stream = segment.nbytes / self._bw_pcie
        t_cpu = (
            max(
                segment.nbytes / self._bw_cpu,
                (2.0 * segment.num_params * b_eff) / self._f_cpu,
            )
            + segment.num_sync_points * self._t_sync
        )

        bw_cpu_eff = min(self._bw_cpu, (self._f_cpu * segment.bits) / (16.0 * b_eff))
        q_star = self._bw_pcie / (self._bw_pcie + bw_cpu_eff)
        t_hybrid = (
            max(
                segment.nbytes / (self._bw_pcie + bw_cpu_eff),
                segment.nbytes / self._bw_dram,
            )
            + segment.num_sync_points * self._t_sync
        )

        # Prefill always streams spilled weights to GPU (amortizes bytes across chunk).
        if is_prefill:
            chosen = ExecutionPath.STREAM
        else:
            candidates = {
                ExecutionPath.CPU: t_cpu,
                ExecutionPath.STREAM: t_stream,
                ExecutionPath.HYBRID: t_hybrid,
            }
            chosen = min(candidates, key=lambda p: candidates[p])

        times = {
            ExecutionPath.CPU: t_cpu,
            ExecutionPath.STREAM: t_stream,
            ExecutionPath.HYBRID: t_hybrid,
        }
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
            else (0.0 if final_path is ExecutionPath.CPU else q_star)
        )
        return RooflineDecision(
            path=final_path,
            q_star=final_q,
            b_eff=b_eff,
            b_star=b_star,
            est_cpu_s=t_cpu,
            est_stream_s=t_stream,
            est_hybrid_s=t_hybrid,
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
