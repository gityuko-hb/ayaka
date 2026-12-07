"""The host time of an engine cycle reaches Prometheus as two histograms of its own."""

from __future__ import annotations

import pytest
from prometheus_client import generate_latest

from ayaka.metrics.loggers import PrometheusStatLogger
from ayaka.metrics.stats import IterationStats

pytestmark = pytest.mark.unit


def test_the_schedule_and_output_seconds_are_observed_apart_from_the_step() -> None:
    logger = PrometheusStatLogger()
    logger.record(
        IterationStats(step_id=1, step_seconds=0.02, schedule_seconds=0.0003, output_seconds=0.0012)
    )

    body = generate_latest(logger.registry).decode()
    assert "ayaka_engine_schedule_seconds_count 1.0" in body
    assert "ayaka_engine_schedule_seconds_sum 0.0003" in body
    assert "ayaka_engine_output_seconds_count 1.0" in body
    assert "ayaka_engine_output_seconds_sum 0.0012" in body
    assert "ayaka_engine_step_seconds_sum 0.02" in body
