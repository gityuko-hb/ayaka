"""``RequestQueue`` and the policies: service order against a plain reference."""

from __future__ import annotations

import random

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import EngineError
from ayaka.scheduler.queue import RequestQueue, by_priority, by_slo_slack, fcfs, resolve_policy
from ayaka.scheduler.request import Request
from ayaka.scheduler.scheduler import Scheduler
from fake_runner import FakeRunner, make_kv, make_request, rid

pytestmark = pytest.mark.unit


def _request(name: str | int, priority: int = 0) -> Request:
    return Request.from_tokenized(make_request(name, 3, priority=priority), arrival=0.0)


def _names(queue: RequestQueue) -> list[str]:
    return [str(r.request_id) for r in queue]


def test_fcfs_serves_in_arrival_order_whatever_the_priority() -> None:
    queue = RequestQueue(fcfs)

    for name, priority in (("a", 0), ("b", 9), ("c", -3)):
        queue.push(_request(name, priority))

    assert _names(queue) == ["a", "b", "c"]


def test_priority_serves_higher_first_and_ties_in_arrival_order() -> None:
    queue = RequestQueue(by_priority)

    for name, priority in (("a", 0), ("b", 2), ("c", 0), ("d", 2), ("e", 1)):
        queue.push(_request(name, priority))

    assert _names(queue) == ["b", "d", "e", "a", "c"]


@pytest.mark.parametrize(
    ("name", "policy"),
    [("fcfs", fcfs), ("priority", by_priority), ("slo_slack", by_slo_slack)],
)
def test_resolve_policy_names_the_functions(name: str, policy: object) -> None:
    assert resolve_policy(name) is policy  # pyright: ignore[reportArgumentType]


def test_peek_does_not_remove_and_pop_does() -> None:
    queue = RequestQueue()
    queue.push(_request("a"))
    queue.push(_request("b"))

    peeked = queue.peek()

    assert peeked is not None
    assert peeked.request_id == rid("a")
    assert len(queue) == 2
    assert queue.pop().request_id == rid("a")
    assert queue.pop().request_id == rid("b")
    assert queue.peek() is None
    with pytest.raises(IndexError):
        queue.pop()


def test_remove_takes_a_request_out_of_the_middle() -> None:
    queue = RequestQueue()
    for name in "abc":
        queue.push(_request(name))

    removed = queue.remove(rid("b"))

    assert removed.request_id == rid("b")
    assert rid("b") not in queue
    assert _names(queue) == ["a", "c"]
    with pytest.raises(KeyError):
        queue.remove(rid("b"))


def test_removing_the_head_moves_peek_on() -> None:
    queue = RequestQueue()
    queue.push(_request("a"))
    queue.push(_request("b"))

    queue.remove(rid("a"))

    head = queue.peek()
    assert head is not None
    assert head.request_id == rid("b")


def test_pushing_an_id_that_is_queued_is_refused() -> None:
    queue = RequestQueue()
    queue.push(_request("a"))

    with pytest.raises(EngineError, match="already queued"):
        queue.push(_request("a"))

    assert len(queue) == 1


def test_an_id_can_be_queued_again_after_it_left() -> None:
    queue = RequestQueue()
    queue.push(_request("a"))
    queue.remove(rid("a"))

    queue.push(_request("a"))

    assert _names(queue) == ["a"]
    assert queue.pop().request_id == rid("a")
    assert queue.peek() is None


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("policy", [fcfs, by_priority], ids=["fcfs", "priority"])
def test_random_operations_match_a_sorted_reference(seed: int, policy: object) -> None:
    rng = random.Random(seed)  # noqa: S311  # a reproducible workload, not a secret
    queue = RequestQueue(policy)  # pyright: ignore[reportArgumentType]
    reference: list[tuple[tuple[int, ...], int, Request]] = []
    counter = 0

    for _ in range(300):
        action = rng.choice(("push", "push", "pop", "remove"))
        if action == "push":
            counter += 1
            request = _request(counter, rng.randint(-2, 2))
            queue.push(request)
            reference.append((policy(request), counter, request))  # pyright: ignore[reportCallIssue,reportUnknownMemberType]
        elif action == "pop" and reference:
            reference.sort(key=lambda entry: entry[:2])
            assert queue.pop() is reference.pop(0)[2]
        elif action == "remove" and reference:
            victim = rng.choice(reference)
            reference.remove(victim)
            assert queue.remove(victim[2].request_id) is victim[2]
        reference.sort(key=lambda entry: entry[:2])
        assert [r.request_id for r in queue] == [e[2].request_id for e in reference]
        assert len(queue) == len(reference)


def test_first_lists_the_head_in_service_order_and_skips_removed_requests() -> None:
    queue = RequestQueue(by_priority)
    for name, priority in (("a", 0), ("b", 2), ("c", 1)):
        queue.push(_request(name, priority))
    queue.remove(rid("c"))

    assert [str(r.request_id) for r in queue.first(5)] == ["b", "a"]
    assert [str(r.request_id) for r in queue.first(1)] == ["b"]
    assert queue.first(0) == []


def test_cache_aware_keeps_the_queue_in_arrival_order() -> None:
    assert resolve_policy("cache_aware") is fcfs


@pytest.mark.unit
def test_slo_slack_orders_by_priority_lane_then_tightest_slack() -> None:
    queue = RequestQueue(by_slo_slack, max_bypasses=8)
    loose = Request.from_tokenized(
        make_request("loose", 10, priority=0), arrival=0.0, deadline=10.0
    )
    tight = Request.from_tokenized(make_request("tight", 10, priority=0), arrival=0.0, deadline=2.0)
    long_same_dl = Request.from_tokenized(
        make_request("long_tight", 5000, priority=0), arrival=0.0, deadline=2.0
    )
    no_dl = Request.from_tokenized(
        make_request("no_dl", 10, priority=0), arrival=0.0, deadline=None
    )
    hi_prio = Request.from_tokenized(
        make_request("hi_prio", 10, priority=1), arrival=0.0, deadline=100.0
    )

    for req in (loose, no_dl, tight, long_same_dl, hi_prio):
        queue.push(req)

    # Priority lane 1 first; lane 0 ordered by tightest slack; no deadline last.
    assert _names(queue) == ["hi_prio", "long_tight", "tight", "loose", "no_dl"]


@pytest.mark.unit
def test_slo_slack_anti_starvation_promotes_request_after_max_bypasses() -> None:
    queue = RequestQueue(by_slo_slack, max_bypasses=2)
    starving = Request.from_tokenized(
        make_request("starving", 10, priority=0), arrival=0.0, deadline=50.0
    )
    fast1 = Request.from_tokenized(make_request("fast1", 10, priority=0), arrival=1.0, deadline=5.0)
    fast2 = Request.from_tokenized(make_request("fast2", 10, priority=0), arrival=2.0, deadline=4.0)
    fast3 = Request.from_tokenized(make_request("fast3", 10, priority=0), arrival=3.0, deadline=3.0)
    hi_prio = Request.from_tokenized(
        make_request("hi_prio", 10, priority=1), arrival=4.0, deadline=100.0
    )

    queue.push(starving)
    queue.push(fast1)
    assert queue.pop().request_id == rid("fast1")
    assert queue.bypass_count(rid("starving")) == 1

    queue.push(fast2)
    assert queue.pop().request_id == rid("fast2")
    assert queue.bypass_count(rid("starving")) == 2

    # Starving has reached max_bypasses=2 -> promoted to head of lane 0 ahead of even tighter fast3.
    queue.push(fast3)
    head = queue.peek()
    assert head is not None
    assert head.request_id == rid("starving")

    # Higher priority lane still beats promoted lower-priority requests.
    queue.push(hi_prio)
    assert queue.pop().request_id == rid("hi_prio")
    assert queue.pop().request_id == rid("starving")
    assert queue.pop().request_id == rid("fast3")


@pytest.mark.unit
def test_scheduler_slo_slack_promotes_starved_request_through_admission() -> None:
    kv = make_kv(num_blocks=16, max_requests=2, max_blocks=8)
    now = 0.0
    scheduler = Scheduler(
        SchedulerConfig(max_running=1, max_tokens_per_step=16, policy="slo_slack", max_bypasses=2),
        kv,
        clock=lambda: now,
    )
    runner = FakeRunner(kv)

    # Queue starving request first, then tighter-deadline fast1.
    scheduler.add_request(make_request("starving", 4, max_tokens=1), deadline=50.0)
    scheduler.add_request(make_request("fast1", 4, max_tokens=1), deadline=5.0)

    # Admission 1: fast1 goes first -> starving bypass count becomes 1.
    s1 = scheduler.schedule()
    assert s1 is not None
    assert s1.request_ids == (rid("fast1"),)
    scheduler.update(runner.execute(s1))

    # Admission 2: fast2 goes ahead -> starving reaches max_bypasses=2 and is promoted.
    scheduler.add_request(make_request("fast2", 4, max_tokens=1), deadline=4.0)
    s2 = scheduler.schedule()
    assert s2 is not None
    assert s2.request_ids == (rid("fast2"),)
    scheduler.update(runner.execute(s2))

    # Admission 3: even with an even tighter fast3 arriving, promoted starving runs next.
    scheduler.add_request(make_request("fast3", 4, max_tokens=1), deadline=3.0)
    s3 = scheduler.schedule()
    assert s3 is not None
    assert s3.request_ids == (rid("starving"),)
    scheduler.update(runner.execute(s3))

    s4 = scheduler.schedule()
    assert s4 is not None
    assert s4.request_ids == (rid("fast3"),)
    scheduler.update(runner.execute(s4))
    kv.check_integrity()
