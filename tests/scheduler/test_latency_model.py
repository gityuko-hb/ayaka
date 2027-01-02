"""The measured prefill and decode costs, and how ``slo_slack`` orders the queue by them."""

from __future__ import annotations

from dataclasses import replace

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.types import FinishReason
from ayaka.scheduler.queue import RequestQueue, by_slo_slack
from ayaka.scheduler.request import Request
from ayaka.scheduler.roofline import HardwareProfile, OnlineRooflineSwitcher, SpilledSegment
from ayaka.scheduler.scheduler import Scheduler
from ayaka.scheduler.slo_admission import OnlineLatencyModel, PrefillWork, TransferRates
from fake_runner import BLOCK_SIZE, FakeRunner, StepLoop, make_kv, make_request, rid

pytestmark = pytest.mark.unit


def _work(tokens: int) -> PrefillWork:
    return PrefillWork.between(0, tokens)


def test_nothing_is_estimated_before_a_measurement() -> None:
    model = OnlineLatencyModel()

    assert model.prefill_seconds(_work(1000)) is None
    assert model.decode_step_seconds is None


def test_a_long_prefill_outweighs_the_remainder_of_a_cached_prompt() -> None:
    model = OnlineLatencyModel()
    model.observe_prefill(_work(8000), 2.0)
    for _ in range(3):
        model.observe_prefill(_work(64), 0.064)  # four times slower per token: mostly fixed cost

    rate = model.prefill_seconds_per_token

    assert rate == pytest.approx(2.0 / 8000, rel=0.1)


def test_the_estimates_follow_a_change_of_speed() -> None:
    model = OnlineLatencyModel()
    model.observe_prefill(_work(1000), 1.0)
    model.observe_decode(0.010)
    for _ in range(40):
        model.observe_prefill(_work(1000), 3.0)
        model.observe_decode(0.030)

    assert model.prefill_seconds(_work(1000)) == pytest.approx(3.0, rel=0.01)
    assert model.decode_step_seconds == pytest.approx(0.030, rel=0.01)


def test_deep_tokens_cost_more_once_prompts_of_different_lengths_were_measured() -> None:
    model = OnlineLatencyModel()

    def seconds(work: PrefillWork) -> float:
        return 3e-4 * work.tokens + 1e-8 * work.squares

    for tokens in (512, 8192, 1024, 4096, 2048, 8192):
        model.observe_prefill(_work(tokens), seconds(_work(tokens)))

    for work in (_work(24_000), PrefillWork.between(20_000, 24_000), _work(300)):
        assert model.prefill_seconds(work) == pytest.approx(seconds(work), rel=1e-6)


def test_prompts_of_one_length_give_a_flat_rate() -> None:
    model = OnlineLatencyModel()
    for tokens, seconds in ((1000, 0.30), (1010, 0.33), (990, 0.31), (1005, 0.29)):
        model.observe_prefill(_work(tokens), seconds)

    # Noise between equal prompts must not become a term that grows with the square.
    assert model.prefill_seconds(_work(20_000)) == pytest.approx(6.1, rel=0.1)


def test_samples_that_say_nothing_about_speed_are_ignored() -> None:
    model = OnlineLatencyModel()
    model.observe_prefill(_work(63), 1.0)
    model.observe_prefill(_work(1000), 0.0)
    model.observe_decode(0.0)

    assert model.prefill_samples == 0
    assert model.decode_step_seconds is None


@pytest.mark.parametrize("alpha", [0.0, 1.5])
def test_the_weight_is_checked(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        OnlineLatencyModel(alpha=alpha)


def _queued(name: str, length: int, *, target: float | None, seconds: float | None) -> Request:
    request = replace(make_request(name, length), ttft_slo_ms=target)
    live = Request.from_tokenized(request, arrival=0.0)
    live.prefill_seconds = seconds
    return live


def test_targets_and_limits_count_from_when_the_caller_sent_the_request() -> None:
    request = replace(make_request("r", 4), ttft_slo_ms=3000.0, timeout_s=10.0)

    live = Request.from_tokenized(request, arrival=100.0, waited=2.0)

    assert (live.arrival, live.ttft_target, live.deadline) == (100.0, 101.0, 108.0)


def test_slo_slack_subtracts_the_measured_prefill_from_the_target() -> None:
    queue = RequestQueue(by_slo_slack, max_bypasses=8)
    queue.push(_queued("untimed", 10, target=None, seconds=None))
    queue.push(_queued("short", 10, target=2000.0, seconds=0.1))
    queue.push(_queued("long", 10, target=3000.0, seconds=2.5))

    assert [str(r.request_id) for r in queue] == ["long", "short", "untimed"]


def test_the_earlier_of_target_and_deadline_orders_the_queue() -> None:
    queue = RequestQueue(by_slo_slack, max_bypasses=8)
    both = replace(make_request("both", 4), ttft_slo_ms=9000.0, timeout_s=1.0)
    queue.push(_queued("target", 4, target=5000.0, seconds=None))
    queue.push(Request.from_tokenized(both, arrival=0.0))

    assert [str(r.request_id) for r in queue] == ["both", "target"]


def test_the_scheduler_discounts_what_the_prefix_cache_holds() -> None:
    kv = make_kv(prefix=True)
    scheduler = Scheduler(SchedulerConfig(policy="slo_slack"), kv)
    loop = StepLoop(scheduler, FakeRunner(), kv)
    first = make_request("aa", 5 * BLOCK_SIZE, max_tokens=1)
    scheduler.add_request(first)
    loop.run()
    scheduler.latency.observe_prefill(_work(100), 1.0)  # 10 ms per token

    again = replace(make_request("bb", 5 * BLOCK_SIZE), prompt_token_ids=first.prompt_token_ids)
    scheduler.add_request(again)
    scheduler.add_request(make_request("c", 5 * BLOCK_SIZE))

    warm, cold = scheduler.get(again.request_id), scheduler.get(rid("c"))
    assert warm is not None
    assert cold is not None
    # The last block is computed again: its logits give the first token.
    assert warm.prefill_seconds == pytest.approx(0.01 * BLOCK_SIZE)
    assert cold.prefill_seconds == pytest.approx(0.01 * 5 * BLOCK_SIZE)


def test_a_time_limit_ends_the_request_and_a_missed_target_does_not() -> None:
    now = [0.0]
    kv = make_kv()
    scheduler = Scheduler(SchedulerConfig(max_running=1), kv, clock=lambda: now[0])
    loop = StepLoop(scheduler, FakeRunner(), kv)
    scheduler.add_request(make_request("first", 4, max_tokens=3))
    scheduler.add_request(replace(make_request("limited", 4, max_tokens=1), timeout_s=2.0))
    scheduler.add_request(replace(make_request("aimed", 4, max_tokens=1), ttft_slo_ms=2000.0))
    loop.step()

    now[0] = 3.0
    loop.run()

    ends = {str(e.request_id): e.finish_reason for e in loop.events if e.finished}
    assert ends == {
        "first": FinishReason.LENGTH,
        "limited": FinishReason.TIMEOUT,
        "aimed": FinishReason.LENGTH,
    }


def test_transfer_two_chain_ewma_tracks_wire_and_effective_rates() -> None:
    model = OnlineLatencyModel(alpha=0.5)
    assert model.transfer_rates("ram") == TransferRates()
    assert model.promote_seconds() == 0.0
    # Conservative defaults apply only when bytes > 0 before any measurement.
    assert model.promote_seconds(ram_bytes=8_000_000_000) == pytest.approx(1.0)
    assert model.promote_seconds(ssd_bytes=1_200_000_000) == pytest.approx(1.0)
    assert model.promote_seconds(net_bytes=1_000_000_000) == pytest.approx(1.0)

    # First sample sets both chains directly: 10 GB/s wire vs 2 GB/s effective (queueing).
    model.observe_transfer("ram", 10_000_000, busy_seconds=0.001, total_seconds=0.005)
    rates = model.transfer_rates("ram")
    assert rates.samples == 1
    assert rates.wire_bps == pytest.approx(10e9)
    assert rates.effective_bps == pytest.approx(2e9)

    # Second sample blends with alpha=0.5: wire -> 15 GB/s, effective -> 3 GB/s.
    model.observe_transfer("ram", 20_000_000, busy_seconds=0.001, total_seconds=0.005)
    rates2 = model.transfer_rates("ram")
    assert rates2.samples == 2
    assert rates2.wire_bps == pytest.approx(15e9)
    assert rates2.effective_bps == pytest.approx(3e9)

    # SSD + Net samples combine cleanly in promote_seconds.
    model.observe_transfer("ssd", 4_000_000, busy_seconds=0.002, total_seconds=0.004)  # eff 1 GB/s
    model.observe_transfer("net", 2_000_000, busy_seconds=0.001, total_seconds=0.002)  # eff 1 GB/s
    assert model.promote_seconds(
        ram_bytes=3_000_000_000, ssd_bytes=1_000_000_000, net_bytes=500_000_000
    ) == pytest.approx(1.0 + 1.0 + 0.5)
    assert model.promote_seconds(ram_bytes=15_000_000_000, use_effective=False) == pytest.approx(
        1.0
    )

    # Invalid / non-finite / non-positive observations are ignored; unknown tier raises.
    model.observe_transfer("ram", 0, busy_seconds=0.01)
    model.observe_transfer("ram", 1024, busy_seconds=0.0)
    model.observe_transfer("ram", 1024, busy_seconds=float("nan"))
    model.observe_transfer("ram", 1024, busy_seconds=0.01, total_seconds=float("inf"))
    assert model.transfer_rates("ram").samples == 2
    with pytest.raises(ValueError, match="unknown transfer tier"):
        model.observe_transfer("tape", 1024, busy_seconds=0.01)  # type: ignore[arg-type]


def test_roofline_hook_provides_step_floors_without_mutating_hysteresis() -> None:
    model = OnlineLatencyModel()
    assert model.roofline_decode_floor_seconds(effective_rows=4) == 0.0
    assert model.roofline_prefill_step_floor_seconds(effective_rows=64) == 0.0

    profile = HardwareProfile(
        bw_pcie_bps=20e9,
        bw_cpu_bps=40e9,
        bw_dram_total_bps=50e9,
        f_cpu_flops=1e12,
        t_sync_s=0.0,
    )
    switcher = OnlineRooflineSwitcher(profile, ema_alpha=1.0, hysteresis_steps=3)
    seg = SpilledSegment(nbytes=100_000_000, bits=16.0, num_sync_points=0, is_moe=True)
    model.attach_roofline(switcher, decode_segment=seg, prefill_segment=seg)

    before_decode = model.roofline_decode_floor_seconds(effective_rows=1)
    before_prefill = model.roofline_prefill_step_floor_seconds(effective_rows=64)
    assert before_prefill == pytest.approx(100_000_000 / 20e9)
    assert 0.0 < before_decode <= before_prefill
    # Querying floors must not mutate the switcher's decode hysteresis state.
    assert switcher._active_path is None  # pyright: ignore[reportPrivateUsage]
    assert switcher._candidate_streak == 0  # pyright: ignore[reportPrivateUsage]

    # Halving observed PCIe bandwidth doubles the streaming prefill floor.
    switcher.observe(pcie_bps=10e9)
    assert model.roofline_prefill_step_floor_seconds(effective_rows=64) == pytest.approx(
        100_000_000 / 10e9
    )

    model.attach_roofline(None)
    assert model.roofline_decode_floor_seconds(effective_rows=1) == 0.0
    assert model.roofline_prefill_step_floor_seconds(effective_rows=64) == 0.0
