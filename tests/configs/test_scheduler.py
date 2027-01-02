from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import ConfigError


@pytest.mark.unit
class TestSchedulerConfig:
    def test_defaults(self) -> None:
        config = SchedulerConfig()

        assert config.max_running is None
        assert config.max_tokens_per_step == 8192
        assert config.max_waiting == 1024
        assert config.policy == "fcfs"
        assert config.max_consecutive_prefills == 2

    def test_is_frozen(self) -> None:
        with pytest.raises(FrozenInstanceError):
            SchedulerConfig().max_waiting = 1  # type: ignore[misc]  # frozen dataclass

    def test_serialization_and_fingerprint(self) -> None:
        config = SchedulerConfig(max_running=4, policy="priority")

        assert config.to_dict()["policy"] == "priority"
        assert config.to_dict()["max_running"] == 4
        assert config.fingerprint != SchedulerConfig(max_running=4).fingerprint

    @pytest.mark.parametrize("policy", ["priority", "fcfs", "cache_aware", "slo_slack"])
    def test_accepts_all_policies(self, policy: str) -> None:
        assert SchedulerConfig(policy=policy).policy == policy  # type: ignore[arg-type]  # str narrowed by the check

    def test_max_bypasses_default_and_validation(self) -> None:
        assert SchedulerConfig().max_bypasses == 8
        assert SchedulerConfig(policy="slo_slack", max_bypasses=4).max_bypasses == 4
        with pytest.raises(ValueError, match=r"scheduler\.max_bypasses must be >= 1"):
            SchedulerConfig(max_bypasses=0)

    def test_max_in_flight_default_and_validation(self) -> None:
        assert SchedulerConfig().max_in_flight == 1
        assert SchedulerConfig(max_in_flight=3).max_in_flight == 3
        with pytest.raises(ValueError, match=r"scheduler\.max_in_flight must be >= 1"):
            SchedulerConfig(max_in_flight=0)

    @pytest.mark.parametrize("policy", ["lifo", "", "FCFS", None])
    def test_rejects_unknown_policy(self, policy: object) -> None:
        with pytest.raises(ConfigError) as caught:
            SchedulerConfig(policy=policy)  # type: ignore[arg-type]  # deliberately wrong type

        assert caught.value.code == "INVALID_CHOICE"
        assert caught.value.path == "scheduler.policy"

    @pytest.mark.parametrize(
        "field", ["max_running", "max_tokens_per_step", "max_waiting", "max_consecutive_prefills"]
    )
    @pytest.mark.parametrize("value", [0, -1])
    def test_limits_must_be_positive(self, field: str, value: int) -> None:
        with pytest.raises(ValueError, match=rf"scheduler\.{field} must be >= 1"):
            SchedulerConfig(**{field: value})  # type: ignore[arg-type]  # keyword names are fields

    @pytest.mark.parametrize(
        "field", ["max_running", "max_tokens_per_step", "max_waiting", "max_consecutive_prefills"]
    )
    @pytest.mark.parametrize("value", [True, 2.0, "2"])
    def test_limits_must_be_integers(self, field: str, value: object) -> None:
        with pytest.raises(TypeError, match=rf"scheduler\.{field} must be an integer"):
            SchedulerConfig(**{field: value})  # type: ignore[arg-type]  # keyword names are fields

    def test_step_composer_and_tpot_slo_defaults_and_validation(self) -> None:
        default = SchedulerConfig()
        assert default.step_composer == "strict_split"
        assert default.tpot_slo_ms is None
        assert default.uses_mixed_steps is False

        mixed_cfg = SchedulerConfig(step_composer="mixed_budget", tpot_slo_ms=75.0)
        assert mixed_cfg.step_composer == "mixed_budget"
        assert mixed_cfg.tpot_slo_ms == 75.0
        assert mixed_cfg.uses_mixed_steps is True
        assert SchedulerConfig(mixed_batches=True).uses_mixed_steps is True

        with pytest.raises(ConfigError) as bad_choice:
            SchedulerConfig(step_composer="unknown")  # type: ignore[arg-type]
        assert bad_choice.value.code == "INVALID_CHOICE"
        assert bad_choice.value.path == "scheduler.step_composer"

        for bad_tpot in (0.0, -5.0, float("inf")):
            with pytest.raises(ConfigError) as bad_range:
                SchedulerConfig(tpot_slo_ms=bad_tpot)
            assert bad_range.value.code == "INVALID_RANGE"
            assert bad_range.value.path == "scheduler.tpot_slo_ms"
        with pytest.raises(ValueError, match=r"scheduler\.tpot_slo_ms must not be NaN"):
            SchedulerConfig(tpot_slo_ms=float("nan"))
