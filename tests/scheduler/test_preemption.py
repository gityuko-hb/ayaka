"""Unit tests for KV pressure watermarks, victim selection, preemption, and timeouts."""

from __future__ import annotations

import pytest
from prometheus_client import generate_latest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.types import FinishReason, ForwardMode, KVLayoutKind, RequestId
from ayaka.kvcache.host_store import HostKVStore
from ayaka.kvcache.manager import KVCacheManager
from ayaka.kvcache.prefix.hash_cache import HashPrefixCache
from ayaka.kvcache.prefix.hashing import ChainRoot
from ayaka.kvcache.state_slots import StateCheckpointStore, StateSlotPool
from ayaka.kvcache.storage.pool import KVPool, RecurrentStatePool
from ayaka.kvcache.storage.spec import (
    KVGroup,
    KVSpec,
    RecurrentStateGroup,
    RecurrentStateSpec,
)
from ayaka.metrics.loggers import PrometheusStatLogger
from ayaka.metrics.stats import IterationStats
from ayaka.scheduler.preemption import (
    DropRecomputePolicy,
    PreemptionPolicy,
    SwapToHostPolicy,
    select_victim,
)
from ayaka.scheduler.request import Request, RequestStatus
from ayaka.scheduler.scheduler import Scheduler
from ayaka.utils.dtypes import DType
from fake_runner import BLOCK_SIZE, FakeRunner, StepLoop, expected_tokens, make_kv, make_request

pytestmark = pytest.mark.unit


class _Clock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def test_select_victim_respects_priority_and_policy() -> None:
    r1 = Request.from_tokenized(make_request("r1", 4, max_tokens=4, priority=2), arrival=1.0)
    r2 = Request.from_tokenized(make_request("r2", 8, max_tokens=4, priority=0), arrival=2.0)
    r2.computed = 8
    r2.output.extend([1, 2, 3])
    r3 = Request.from_tokenized(make_request("r3", 4, max_tokens=4, priority=0), arrival=3.0)
    r3.computed = 4
    r3.output.extend([4])

    # Lowest priority wins first, even if newer requests have higher priority.
    assert select_victim([r2, r3, r1], "newest").request_id == RequestId("r3")
    assert select_victim([r2, r3, r1], "lowest_progress").request_id == RequestId("r3")

    # With equal priority, "lowest_progress" picks fewer emitted tokens even if arrived earlier.
    r2.priority = r3.priority = 1
    r2.arrival = 10.0  # newer arrival, more progress
    r3.arrival = 5.0  # older arrival, less progress
    assert select_victim([r3, r2], "newest").request_id == RequestId("r2")
    assert select_victim([r3, r2], "lowest_progress").request_id == RequestId("r3")


@pytest.mark.unit
def test_select_victim_single_pass_tie_breaking_and_empty_error() -> None:
    r1 = Request.from_tokenized(make_request("r1", 4, max_tokens=4, priority=0), arrival=5.0)
    r2 = Request.from_tokenized(make_request("r2", 4, max_tokens=4, priority=0), arrival=5.0)
    r3 = Request.from_tokenized(make_request("r3", 4, max_tokens=4, priority=0), arrival=5.0)

    # Exact ties pick the last candidate in iteration order (most recently admitted),
    # even when passed as a one-shot generator.
    assert select_victim((r for r in (r1, r2, r3)), "newest").request_id == RequestId("r3")
    assert select_victim((r for r in (r1, r2, r3)), "lowest_progress").request_id == RequestId("r3")

    with pytest.raises(ValueError, match="empty"):
        select_victim((), "newest")
    with pytest.raises(ValueError, match="empty"):
        select_victim((), "lowest_progress")


def test_pressure_watermark_pauses_admission_then_resumes() -> None:
    # 11 blocks = 10 usable blocks (block_size=4). At 0.60 high threshold, >= 6 blocks pauses.
    kv = make_kv(num_blocks=11, max_requests=4, max_blocks=10)
    clock = _Clock()
    scheduler = Scheduler(
        SchedulerConfig(max_tokens_per_step=128, pressure_high=0.60, pressure_critical=0.90),
        kv,
        clock=clock,
    )
    runner = FakeRunner(kv)
    loop = StepLoop(scheduler, runner, kv)

    first = make_request("first", 24, max_tokens=2)  # 6 blocks -> utilization 0.60 -> HIGH
    second = make_request("second", 4, max_tokens=2)
    scheduler.add_request(first)
    scheduler.add_request(second)

    step1 = loop.step()
    assert step1 is not None
    assert step1.request_ids == (first.request_id,)
    assert scheduler.num_running == 1
    assert scheduler.num_waiting == 1

    # While "first" is running at high pressure, "second" stays waiting even though 4 blocks remain.
    step2 = loop.step()
    assert step2 is not None
    assert step2.mode is ForwardMode.DECODE
    assert step2.request_ids == (first.request_id,)
    assert scheduler.num_waiting == 1
    second_live = scheduler.get(second.request_id)
    assert second_live is not None
    assert second_live.status is RequestStatus.WAITING

    # Once "first" finishes and releases KV, utilization drops to 0.0 and "second" is admitted.
    loop.run()
    assert loop.tokens(first.request_id) == expected_tokens(first)[0]
    assert loop.tokens(second.request_id) == expected_tokens(second)[0]
    kv.check_integrity()


def test_recompute_preemption_with_exact_block_multiple_and_prefix_cache() -> None:
    # 5 blocks = 4 usable blocks (16 tokens). Two requests each take 8-token prompts (2 blocks)
    # and decode 8 tokens (prompt + output = 16, exact multiple of block_size=4).
    kv = make_kv(num_blocks=5, max_requests=4, max_blocks=8, prefix=True)
    clock = _Clock()
    scheduler = Scheduler(
        SchedulerConfig(
            max_running=2,
            max_tokens_per_step=128,
            preemption_policy="lowest_progress",
            pressure_high=0.80,
            pressure_critical=0.95,
        ),
        kv,
        clock=clock,
    )
    runner = FakeRunner(kv)
    loop = StepLoop(scheduler, runner, kv)

    high = make_request("high", 8, max_tokens=8, priority=1)
    low = make_request("low", 8, max_tokens=8, priority=0)
    scheduler.add_request(high)
    clock.now += 1.0
    scheduler.add_request(low)

    loop.run()

    assert loop.tokens(high.request_id) == expected_tokens(high)[0]
    assert loop.tokens(low.request_id) == expected_tokens(low)[0]
    assert kv.stats().num_requests == 0
    kv.check_integrity()


def test_preemption_timeout_expires_starved_request() -> None:
    kv = make_kv(num_blocks=5, max_requests=4, max_blocks=8)
    clock = _Clock(start=10.0)
    scheduler = Scheduler(
        SchedulerConfig(
            max_running=2,
            max_tokens_per_step=128,
            preemption_timeout=2.0,
            pressure_high=0.90,
            pressure_critical=0.95,
        ),
        kv,
        clock=clock,
    )
    runner = FakeRunner(kv)
    loop = StepLoop(scheduler, runner, kv)

    keep = make_request("keep", 8, max_tokens=6, priority=1)
    victim = make_request("victim", 8, max_tokens=6, priority=0)
    scheduler.add_request(keep)
    clock.now += 0.1
    scheduler.add_request(victim)

    # Run until "victim" is preempted while "keep" holds the pool.
    preempted_seen = False
    for _ in range(10):
        step = loop.step()
        if step is None:
            break
        live = scheduler.get(victim.request_id)
        if live is not None and live.status is RequestStatus.PREEMPTED:
            preempted_seen = True
            break
    assert preempted_seen
    assert scheduler.num_preempted == 1

    # Advance past preemption_timeout while pool stays too tight to resume victim.
    clock.now += 3.0
    loop.step()
    victim_events = [e for e in loop.events if e.request_id == victim.request_id and e.finished]
    assert len(victim_events) == 1
    assert victim_events[0].finish_reason is FinishReason.TIMEOUT
    assert victim_events[0].error is not None
    assert victim_events[0].error.code == "preempted_timeout"

    loop.run()
    assert loop.tokens(keep.request_id) == expected_tokens(keep)[0]
    kv.check_integrity()


def test_prometheus_logger_records_preemptions_and_pressure() -> None:
    logger = PrometheusStatLogger()
    logger.record(
        IterationStats(
            step_id=1,
            num_running=2,
            num_waiting=1,
            num_preempted=3,
            num_scheduled_tokens=8,
            num_new_tokens=2,
            num_finished=0,
            num_aborted=0,
            num_failed=0,
            num_settled=0,
            step_seconds=0.01,
            pressure_level="critical",
            num_oom_recoveries=2,
        )
    )
    text = generate_latest(logger.registry).decode("utf-8")
    assert "ayaka_engine_preemptions_total 3.0" in text
    assert "ayaka_engine_kv_pressure_level 2.0" in text
    assert "ayaka_engine_oom_recoveries_total 2.0" in text


def _make_hybrid_kv(num_blocks: int = 7, *, stride_blocks: int = 1) -> KVCacheManager:
    kv_groups = [
        KVGroup(
            layer_ids=(0, 1),
            spec=KVSpec(
                num_layers=2,
                num_kv_heads=2,
                head_dim=4,
                block_size=BLOCK_SIZE,
                dtype=DType.FP32,
                layout=KVLayoutKind.NHD,
            ),
        )
    ]
    return KVCacheManager(
        kv_groups,
        [num_blocks],
        max_requests=4,
        max_blocks_per_request=16,
        prefix=HashPrefixCache(
            ChainRoot(model_id="fake-hybrid", dtype="fp32", codec="raw", block_size=BLOCK_SIZE)
        ),
        state_slots=StateSlotPool(5),
        state_checkpoints=StateCheckpointStore(1024 * 1024, stride_blocks=stride_blocks),
    )


def test_hybrid_preemption_resume_sets_state_restore_digest_on_prefix_hit() -> None:
    kv = _make_hybrid_kv(num_blocks=7, stride_blocks=1)
    assert kv.state_checkpoints is not None
    clock = _Clock()
    scheduler = Scheduler(
        SchedulerConfig(
            max_running=2,
            max_tokens_per_step=128,
            preemption_policy="lowest_progress",
            pressure_high=0.90,
            pressure_critical=0.95,
        ),
        kv,
        clock=clock,
    )
    runner = FakeRunner(kv)
    victim = make_request("victim", 8, max_tokens=8, priority=0)
    keep = make_request("keep", 16, max_tokens=1, priority=1)
    scheduler.add_request(victim)

    for _ in range(2):
        step = scheduler.schedule()
        assert step is not None
        for targets in step.state_checkpoint_targets:
            for _, digest in targets:
                kv.state_checkpoints.put(digest, b"state", 5)
        scheduler.update(runner.execute(step))
        scheduler.take_events()

    clock.now += 1.0
    scheduler.add_request(keep)
    for _ in range(10):
        step = scheduler.schedule()
        if step is not None:
            scheduler.update(runner.execute(step))
            scheduler.take_events()
        if scheduler.num_preempted == 1:
            break
    assert scheduler.num_preempted == 1

    while scheduler.get(keep.request_id) is not None:
        s = scheduler.schedule()
        assert s is not None
        scheduler.update(runner.execute(s))
        scheduler.take_events()

    resume_step = scheduler.schedule()
    assert resume_step is not None
    assert resume_step.mode is ForwardMode.PREFILL
    assert resume_step.request_ids == (victim.request_id,)
    assert resume_step.start_positions == (8,)
    assert len(resume_step.state_slots) == 1
    assert resume_step.state_slots[0] >= 1
    live_victim = scheduler.get(victim.request_id)
    assert live_victim is not None
    expected_match = kv.match_prefix(live_victim.prefill_tokens(), victim.cache_salt)
    assert expected_match is not None
    assert expected_match.checkpoint_digest is not None
    assert resume_step.state_restore_digests == (expected_match.checkpoint_digest,)
    scheduler.update(runner.execute(resume_step))
    StepLoop(scheduler, runner, kv).run()
    kv.check_integrity()


def test_hybrid_preemption_resume_clears_state_restore_digest_on_miss() -> None:
    kv = _make_hybrid_kv(num_blocks=7, stride_blocks=1)
    assert kv.state_checkpoints is not None
    clock = _Clock()
    scheduler = Scheduler(
        SchedulerConfig(
            max_running=2,
            max_tokens_per_step=128,
            preemption_policy="lowest_progress",
            pressure_high=0.90,
            pressure_critical=0.95,
        ),
        kv,
        clock=clock,
    )
    runner = FakeRunner(kv)
    victim = make_request("victim", 8, max_tokens=8, priority=0)
    keep = make_request("keep", 16, max_tokens=1, priority=1)
    scheduler.add_request(victim)

    for _ in range(2):
        step = scheduler.schedule()
        assert step is not None
        for targets in step.state_checkpoint_targets:
            for _, digest in targets:
                kv.state_checkpoints.put(digest, b"state", 5)
        scheduler.update(runner.execute(step))
        scheduler.take_events()

    clock.now += 1.0
    scheduler.add_request(keep)
    for _ in range(10):
        step = scheduler.schedule()
        if step is not None:
            scheduler.update(runner.execute(step))
            scheduler.take_events()
        if scheduler.num_preempted == 1:
            break
    assert scheduler.num_preempted == 1

    kv.state_checkpoints.clear()
    while scheduler.get(keep.request_id) is not None:
        s = scheduler.schedule()
        assert s is not None
        scheduler.update(runner.execute(s))
        scheduler.take_events()

    resume_step = scheduler.schedule()
    assert resume_step is not None
    assert resume_step.mode is ForwardMode.PREFILL
    assert resume_step.request_ids == (victim.request_id,)
    assert resume_step.start_positions == (0,)
    assert len(resume_step.state_slots) == 1
    assert resume_step.state_slots[0] >= 1
    assert resume_step.state_restore_digests == (None,)
    scheduler.update(runner.execute(resume_step))
    StepLoop(scheduler, runner, kv).run()
    kv.check_integrity()


@pytest.mark.unit
def test_swap_to_host_policy_preserves_full_tail_kv_and_hybrid_state() -> None:
    torch = pytest.importorskip("torch")
    kv_group = KVGroup(
        layer_ids=(0, 1),
        spec=KVSpec(
            num_layers=2,
            num_kv_heads=2,
            head_dim=4,
            block_size=BLOCK_SIZE,
            dtype=DType.FP32,
            layout=KVLayoutKind.NHD,
        ),
    )
    state_group = RecurrentStateGroup(
        layer_ids=(0,),
        spec=RecurrentStateSpec(
            num_layers=1,
            num_v_heads=2,
            key_head_dim=4,
            value_head_dim=4,
            conv_dim=4,
            conv_kernel_size=3,
            state_dtype=DType.FP32,
            conv_dtype=DType.FP32,
        ),
    )
    kv_pool = KVPool(kv_group, 8, device="cpu")
    state_pool = RecurrentStatePool(state_group, 5, device="cpu")
    host = HostKVStore([kv_group], capacity_blocks=8, pinned=False, allow_pageable=True)
    ckpts = StateCheckpointStore(1024 * 1024, stride_blocks=1)
    kv = KVCacheManager(
        [kv_group],
        [8],
        max_requests=4,
        max_blocks_per_request=8,
        prefix=HashPrefixCache(
            ChainRoot(model_id="hybrid", dtype="fp32", codec="raw", block_size=BLOCK_SIZE)
        ),
        host_store=host,
        pools=[kv_pool],
        state_slots=StateSlotPool(5),
        state_checkpoints=ckpts,
    )
    policy = SwapToHostPolicy(min_swap_tokens=4, state_pool=state_pool)
    assert isinstance(policy, PreemptionPolicy)
    assert isinstance(DropRecomputePolicy(), PreemptionPolicy)
    try:
        # 6 computed tokens = 1 full block (4) + 1 partial tail block (2).
        req = Request.from_tokenized(make_request("swap-req", 6, max_tokens=4), arrival=1.0)
        req.output.append(99)
        req.resuming = True
        assert kv.allocate(req.request_id, 6)
        kv.commit(req.request_id, 6)
        req.computed = 6
        blocks = kv.blocks(req.request_id)[0]
        assert len(blocks) == 2

        torch.manual_seed(123)
        k0, v0 = kv_pool.block_tensors(blocks[0])
        k1, v1 = kv_pool.block_tensors(blocks[1])
        k0.copy_(torch.randn_like(k0))
        v0.copy_(torch.randn_like(v0))
        k1.copy_(torch.randn_like(k1))
        v1.copy_(torch.randn_like(v1))
        expected_blocks = [(k0.clone(), v0.clone()), (k1.clone(), v1.clone())]

        slot = kv.state_slot(req.request_id)
        bufs = state_pool.buffers(0)
        bufs.ssm_state[slot].copy_(torch.randn_like(bufs.ssm_state[slot]))
        bufs.conv_state[slot].copy_(torch.randn_like(bufs.conv_state[slot]))
        expected_ssm = bufs.ssm_state[slot].clone()
        expected_conv = bufs.conv_state[slot].clone()

        state = policy.evict(req, kv, now=20.0)
        assert state.mode == "swap_to_host"
        assert state.swap_handle is not None
        assert state.swap_handle.token_count == 6
        assert len(state.swap_handle.block_digests) == 2
        assert state.swap_handle.checkpoint_digest is not None
        assert not kv.has(req.request_id)

        # Zero device storage to prove resume truly restores from host RAM + state checkpoints.
        kv_pool._k.zero_()
        kv_pool._v.zero_()
        state_pool.zero_slot(slot)

        match, chunk = policy.try_resume(req, kv, budget=16)
        assert match is not None
        assert match.num_tokens == 6
        assert chunk == 1
        assert kv.num_committed(req.request_id) == 6
        restored_blocks = kv.blocks(req.request_id)[0]
        for idx, (exp_k, exp_v) in enumerate(expected_blocks):
            got_k, got_v = kv_pool.block_tensors(restored_blocks[idx])
            assert torch.equal(got_k, exp_k)
            assert torch.equal(got_v, exp_v)
        new_slot = kv.state_slot(req.request_id)
        assert torch.equal(bufs.ssm_state[new_slot], expected_ssm)
        assert torch.equal(bufs.conv_state[new_slot], expected_conv)
        assert policy.swap_handle(req.request_id) is None
        kv.free(req.request_id)
        kv.check_integrity()
    finally:
        host.close()


@pytest.mark.unit
def test_swap_to_host_falls_back_to_drop_recompute_when_swap_pool_full_or_short() -> None:
    kv_group = KVGroup(
        layer_ids=(0, 1),
        spec=KVSpec(
            num_layers=2,
            num_kv_heads=2,
            head_dim=4,
            block_size=BLOCK_SIZE,
            dtype=DType.FP32,
            layout=KVLayoutKind.NHD,
        ),
    )
    kv_pool = KVPool(kv_group, 8, device="cpu")
    host = HostKVStore([kv_group], capacity_blocks=2, pinned=False, allow_pageable=True)
    kv = KVCacheManager(
        [kv_group],
        [8],
        max_requests=4,
        max_blocks_per_request=8,
        host_store=host,
        pools=[kv_pool],
    )
    policy = SwapToHostPolicy(min_swap_tokens=5, max_swap_blocks=2)
    try:
        # Below min_swap_tokens -> drop_recompute fallback.
        short_req = Request.from_tokenized(make_request("short", 4, max_tokens=4), arrival=1.0)
        assert kv.allocate(short_req.request_id, 4)
        kv.commit(short_req.request_id, 4)
        short_req.computed = 4
        s_short = policy.evict(short_req, kv, now=5.0)
        assert s_short.mode == "drop_recompute"
        assert s_short.swap_handle is None

        # First long request uses 2 swap blocks (filling capacity=2).
        long1 = Request.from_tokenized(make_request("long1", 8, max_tokens=4), arrival=2.0)
        assert kv.allocate(long1.request_id, 8)
        kv.commit(long1.request_id, 8)
        long1.computed = 8
        s1 = policy.evict(long1, kv, now=6.0)
        assert s1.mode == "swap_to_host"
        assert s1.swap_handle is not None

        # Second long request exceeds swap pool capacity -> falls back cleanly to drop_recompute.
        long2 = Request.from_tokenized(make_request("long2", 8, max_tokens=4), arrival=3.0)
        assert kv.allocate(long2.request_id, 8)
        kv.commit(long2.request_id, 8)
        long2.computed = 8
        s2 = policy.evict(long2, kv, now=7.0)
        assert s2.mode == "drop_recompute"
        assert s2.swap_handle is None
        assert not kv.has(long2.request_id)
        kv.check_integrity()
    finally:
        host.close()
