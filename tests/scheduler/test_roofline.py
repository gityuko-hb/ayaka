"""Unit tests for OnlineRooflineSwitcher (EMA bandwidth tracking, hysteresis, MoE spec guard)."""

from __future__ import annotations

import pytest

from ayaka.scheduler.roofline import (
    ExecutionPath,
    HardwareProfile,
    OnlineRooflineSwitcher,
    SpilledSegment,
    crossover_batch_size,
)

pytestmark = pytest.mark.unit


def _gen5_profile() -> HardwareProfile:
    return HardwareProfile(
        bw_pcie_bps=52.8e9,
        bw_cpu_bps=62.0e9,
        bw_dram_total_bps=62.0e9,
        f_cpu_flops=1.5e12,
    )


def test_crossover_batch_size_and_hysteresis_switching() -> None:
    prof = _gen5_profile()
    b_star = crossover_batch_size(prof, bits=4.25)
    assert 7.0 < b_star < 8.0

    gb = 1024**3
    switcher = OnlineRooflineSwitcher(prof, hysteresis_steps=3)
    seg = SpilledSegment(nbytes=8 * gb, bits=4.25, num_sync_points=64)

    # Low batch (B_eff = 1): CPU beats PCIe streaming.
    d1 = switcher.decide(seg, b_eff=1)
    assert d1.path is ExecutionPath.CPU

    # Verify window (B_eff = 12 > B*): requires 3 consecutive hysteresis steps to flip.
    assert switcher.decide(seg, b_eff=12).path is ExecutionPath.CPU
    assert switcher.decide(seg, b_eff=12).path is ExecutionPath.CPU
    d_flip = switcher.decide(seg, b_eff=12)
    assert d_flip.path is ExecutionPath.HYBRID
    assert 0.55 < d_flip.q_star < 0.70
    assert d_flip.est_stream_s < d_flip.est_cpu_s
    assert d_flip.switched is True

    # Prefill always streams spilled weights to GPU once hysteresis allows.
    switcher_pf = OnlineRooflineSwitcher(prof, hysteresis_steps=1)
    assert switcher_pf.decide(seg, b_eff=512, is_prefill=True).path is ExecutionPath.STREAM


def test_ema_bandwidth_observations_adapt_profile() -> None:
    prof = _gen5_profile()
    switcher = OnlineRooflineSwitcher(prof, ema_alpha=0.5, hysteresis_steps=1)
    before = switcher.profile.bw_pcie_bps
    switcher.observe(pcie_bps=10e9)
    assert switcher.profile.bw_pcie_bps < before

    before_cpu = switcher.profile.bw_cpu_bps
    switcher.observe(cpu_bps=20e9)
    assert switcher.profile.bw_cpu_bps < before_cpu


def test_moe_speculation_guard_blocks_high_miss_expansion() -> None:
    switcher = OnlineRooflineSwitcher(_gen5_profile(), hysteresis_steps=1)
    # High miss rate (1.0) causes 8.2x expert expansion > expected_accept=4.0 -> block speculation.
    assert not switcher.should_speculate_on_moe(
        num_experts=256,
        top_k=6,
        verify_rows=9,
        expected_accept=4.0,
        miss_rate=1.0,
    )
    # Warm expert cache (miss_rate=0.02) keeps expansion well under expected_accept -> allow.
    assert switcher.should_speculate_on_moe(
        num_experts=256,
        top_k=6,
        verify_rows=9,
        expected_accept=4.0,
        miss_rate=0.02,
    )
