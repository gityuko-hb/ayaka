"""Unit tests for OnlineRooflineSwitcher (EMA bandwidth tracking, hysteresis)."""

from __future__ import annotations

import pytest

from ayaka.scheduler.roofline import (
    ExecutionPath,
    HardwareProfile,
    OnlineRooflineSwitcher,
    RooflineDecision,
    SpilledSegment,
    crossover_batch_size,
)

pytestmark = pytest.mark.unit


def _gen5_profile() -> HardwareProfile:
    return HardwareProfile(
        pcie_bytes_per_second=52.8e9,
        host_bytes_per_second=62.0e9,
        shared_bytes_per_second=62.0e9,
        cpu_flops_per_second=1.5e12,
    )


def test_crossover_batch_size_and_hysteresis_switching() -> None:
    profile = _gen5_profile()
    crossover_rows = crossover_batch_size(profile, bits=4.25)
    assert 7.0 < crossover_rows < 8.0

    gibibyte = 1024**3
    switcher = OnlineRooflineSwitcher(profile, hysteresis_steps=3)
    segment = SpilledSegment(nbytes=8 * gibibyte, bits=4.25, num_sync_points=64)

    # Low batch (B_eff = 1): CPU beats PCIe streaming.
    first_decision = switcher.decide(segment, effective_rows=1)
    assert first_decision.path is ExecutionPath.CPU

    # Verify window (B_eff = 12 > B*): requires 3 consecutive hysteresis steps to flip.
    assert switcher.decide(segment, effective_rows=12).path is ExecutionPath.CPU
    assert switcher.decide(segment, effective_rows=12).path is ExecutionPath.CPU
    switched_decision = switcher.decide(segment, effective_rows=12)
    assert switched_decision.path is ExecutionPath.HYBRID
    assert 0.55 < switched_decision.stream_fraction < 0.70
    assert switched_decision.est_stream_s < switched_decision.est_cpu_s
    assert switched_decision.switched is True

    # Prefill streams the weights regardless of the decode policy.
    switcher_pf = OnlineRooflineSwitcher(profile, hysteresis_steps=1)
    assert (
        switcher_pf.decide(segment, effective_rows=512, is_prefill=True).path
        is ExecutionPath.STREAM
    )


def test_ema_bandwidth_observations_adapt_profile() -> None:
    profile = _gen5_profile()
    switcher = OnlineRooflineSwitcher(profile, ema_alpha=0.5, hysteresis_steps=1)
    before = switcher.profile.pcie_bytes_per_second
    switcher.observe(pcie_bps=10e9)
    assert switcher.profile.pcie_bytes_per_second < before

    before_cpu = switcher.profile.host_bytes_per_second
    switcher.observe(cpu_bps=20e9)
    assert switcher.profile.host_bytes_per_second < before_cpu


def test_prefill_bypasses_decode_hysteresis_without_replacing_the_decode_choice() -> None:
    switcher = OnlineRooflineSwitcher(_gen5_profile(), hysteresis_steps=3)
    segment = SpilledSegment(nbytes=8 * 1024**3, bits=4.25)
    assert switcher.decide(segment, effective_rows=1).path is ExecutionPath.CPU
    assert (
        switcher.decide(segment, effective_rows=512, is_prefill=True).path is ExecutionPath.STREAM
    )
    assert switcher.decide(segment, effective_rows=1).path is ExecutionPath.CPU


def test_invalid_samples_leave_the_previous_profile_intact() -> None:
    switcher = OnlineRooflineSwitcher(_gen5_profile())
    with pytest.raises(ValueError, match="observations"):
        switcher.observe(pcie_bps=100, cpu_flops=float("inf"))
    assert switcher.profile == _gen5_profile()
    with pytest.raises(ValueError, match="smoothing"):
        OnlineRooflineSwitcher(_gen5_profile(), ema_alpha=2.0)
    with pytest.raises(ValueError, match="throughput"):
        HardwareProfile(0, 1, 1, 1)


def test_sync_cost_can_make_streaming_optimal_before_ideal_crossover() -> None:
    profile = HardwareProfile(
        pcie_bytes_per_second=1e9,
        host_bytes_per_second=2e9,
        shared_bytes_per_second=2e9,
        cpu_flops_per_second=1e12,
        sync_seconds=6e-6,
    )
    switcher = OnlineRooflineSwitcher(profile, hysteresis_steps=1)
    result = switcher.decide(
        SpilledSegment(nbytes=4096, bits=4, num_sync_points=64), effective_rows=1
    )
    assert result.crossover_rows == pytest.approx(250)
    assert result.path is ExecutionPath.STREAM
    assert result.est_stream_s == pytest.approx(4.096e-6)
    assert result.est_cpu_s == pytest.approx(386.048e-6)
    empty = switcher.decide(SpilledSegment(nbytes=0, bits=4, num_sync_points=64), effective_rows=1)
    assert empty.est_cpu_s == empty.est_stream_s == empty.est_hybrid_s == 0


def test_roofline_decision_accepts_both_sets_of_field_names() -> None:
    legacy = RooflineDecision(
        path=ExecutionPath.HYBRID,
        q_star=0.25,
        b_eff=4,
        b_star=8.5,
        est_cpu_s=2.0,
        est_stream_s=3.0,
        est_hybrid_s=1.0,
        switched=False,
    )
    current = RooflineDecision(
        path=ExecutionPath.HYBRID,
        stream_fraction=0.25,
        effective_rows=4,
        crossover_rows=8.5,
        est_cpu_s=2.0,
        est_stream_s=3.0,
        est_hybrid_s=1.0,
        switched=False,
    )
    assert legacy == current == RooflineDecision(ExecutionPath.HYBRID, 0.25, 4, 8.5, 2, 3, 1, False)
    assert (current.q_star, current.b_eff, current.b_star) == (0.25, 4, 8.5)


def test_roofline_decision_rejects_ambiguous_or_missing_fields() -> None:
    with pytest.raises(TypeError, match="stream_fraction"):
        RooflineDecision(ExecutionPath.CPU, 0, 1, 4, 0, 0, 0, False, q_star=1)
    with pytest.raises(TypeError, match="switched"):
        RooflineDecision(ExecutionPath.CPU, 0, 1, 4, 0, 0, 0)
