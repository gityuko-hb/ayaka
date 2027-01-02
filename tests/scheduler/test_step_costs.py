"""The cost of steps by size, learned from the steps that ran."""

from __future__ import annotations

import pytest

from ayaka.scheduler.step_costs import DecodeWork, StepCosts

pytestmark = pytest.mark.unit


def test_sizes_are_powers_of_two_and_know_only_what_was_measured() -> None:
    costs = StepCosts()
    assert costs.decode_seconds(DecodeWork(1, 10)) is None
    costs.observe(DecodeWork(1, 10), 0.061)
    costs.observe(DecodeWork(1, 10), 0.068, prompt_tokens=15)
    costs.observe(DecodeWork(1, 10), 0.073, prompt_tokens=31)

    assert costs.seconds(DecodeWork(4, 10), prompt_tokens=12) == pytest.approx(0.068)
    assert costs.seconds(DecodeWork(1, 10), prompt_tokens=16) == pytest.approx(0.073)
    assert costs.seconds(DecodeWork(1, 10), prompt_tokens=32) is None
    # Decoding alone is a guess from the nearest size until it was measured.
    assert costs.seconds(DecodeWork(3, 10)) is None
    assert costs.decode_seconds(DecodeWork(3, 10)) == pytest.approx(0.061)


def test_the_cost_of_context_is_told_from_steps_of_one_size() -> None:
    """On an L4 a decode row reads its KV at 0.6 µs a token; 6000 of them are 3.6 ms."""
    costs = StepCosts()
    for context in (1000, 6000, 2000, 9000, 1000, 5000) * 4:
        costs.observe(DecodeWork(1, context), 0.060 + 6e-7 * context)
    assert costs.context_seconds == pytest.approx(6e-7, rel=0.02)
    assert costs.seconds(DecodeWork(1, 20_000)) == pytest.approx(0.072, rel=0.02)
    # It holds for sizes that never saw other contexts.
    costs.observe(DecodeWork(4, 4000), 0.066)
    assert costs.decode_seconds(DecodeWork(4, 24_000)) == pytest.approx(0.078, rel=0.02)


def test_context_that_hardly_differs_says_nothing_about_its_cost() -> None:
    costs = StepCosts()
    for step in range(200):
        costs.observe(DecodeWork(1, 1000 + step), 0.060 + 0.001 * (step % 3))
    assert costs.context_seconds == 0.0


def test_one_hiccup_is_not_a_cost_and_a_change_is() -> None:
    costs = StepCosts()
    for _ in range(5):
        costs.observe(DecodeWork(1, 10), 0.060)
    costs.observe(DecodeWork(1, 10), 0.460)
    assert costs.seconds(DecodeWork(1, 10)) == pytest.approx(0.060)
    costs.observe(DecodeWork(1, 10), 0.061)
    for _ in range(20):
        costs.observe(DecodeWork(1, 10), 0.120)
    assert costs.seconds(DecodeWork(1, 10)) == pytest.approx(0.120, rel=0.02)


def test_the_first_step_of_a_size_may_have_been_the_hiccup() -> None:
    """It may capture a graph or start a kernel; the next one of its size is what steps cost."""
    costs = StepCosts()
    costs.observe(DecodeWork(1, 10), 0.315, prompt_tokens=1)
    assert costs.samples(DecodeWork(1, 10), prompt_tokens=1) == 1
    costs.observe(DecodeWork(1, 10), 0.066, prompt_tokens=1)
    assert costs.seconds(DecodeWork(1, 10), prompt_tokens=1) == pytest.approx(0.066)


def test_hiccups_do_not_bend_the_cost_of_context() -> None:
    costs = StepCosts()
    for step in range(60):
        context = (1000, 7000, 13_000)[step % 3]
        seconds = 0.0634 + 5.8e-7 * context
        costs.observe(DecodeWork(2, context), seconds + (0.3 if step % 20 == 7 else 0.0))
    assert costs.context_seconds == pytest.approx(5.8e-7, rel=0.05)


def test_a_step_that_does_not_fill_its_size_says_little_about_it() -> None:
    costs = StepCosts()
    costs.observe(DecodeWork(1, 10), 0.065, prompt_tokens=16)  # 17 rows of up to 32
    assert costs.seconds(DecodeWork(1, 10), prompt_tokens=31) is None
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        costs.observe(DecodeWork(1, 10), bad)
    costs.observe(DecodeWork(), 0.5, prompt_tokens=64)
    assert costs.decode_seconds(DecodeWork(1, 10)) is None
