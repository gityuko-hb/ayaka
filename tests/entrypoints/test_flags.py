"""The shared engine flags: what each spelling of ``--cuda-graph`` hands to the config."""

from __future__ import annotations

import pytest

from ayaka.configs.device import DeviceConfig
from ayaka.entrypoints.cli._flags import build_parser

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("command", ["run", "serve", "plan", "bench"])
def test_every_engine_command_takes_both_spellings(command: str) -> None:
    parser = build_parser()
    for argv, flag in (((), None), (("--cuda-graph",), True), (("--no-cuda-graph",), False)):
        assert parser.parse_args([command, "m", *argv]).cuda_graph is flag


def _graph_flag(*argv: str) -> bool | None:
    return build_parser().parse_args(["run", "m", *argv]).cuda_graph


@pytest.mark.parametrize(
    ("argv", "flag", "on_gpu"),
    [((), None, True), (("--cuda-graph",), True, True), (("--no-cuda-graph",), False, False)],
    ids=["default", "on", "off"],
)
def test_the_graph_flag_is_on_by_default_on_a_gpu_and_can_be_turned_off(
    argv: tuple[str, ...], flag: bool | None, on_gpu: bool
) -> None:
    parsed = _graph_flag(*argv)

    assert parsed is flag
    assert DeviceConfig(device="cuda", cuda_graph=parsed).uses_cuda_graph is on_gpu


def test_the_default_leaves_the_cpu_eager() -> None:
    assert not DeviceConfig(device="cpu", cuda_graph=_graph_flag()).uses_cuda_graph


@pytest.mark.parametrize("command", ["run", "serve", "plan", "bench"])
def test_every_engine_command_takes_the_scheduling_flags(command: str) -> None:
    from ayaka.entrypoints.cli.command import _engine_config  # pyright: ignore[reportPrivateUsage]

    args = build_parser().parse_args(
        [
            command,
            "m",
            "--max-model-len",
            "4096",
            "--max-tokens-per-step",
            "512",
            "--scheduling-policy",
            "priority",
            "--preemption-policy",
            "lowest_progress",
        ]
    )
    config = _engine_config(args)

    assert config.max_model_len == 4096
    assert config.scheduler.max_tokens_per_step == 512
    assert config.scheduler.policy == "priority"
    assert config.scheduler.preemption_policy == "lowest_progress"


def test_the_admission_flags_reach_the_scheduler_config() -> None:
    from ayaka.entrypoints.cli.command import _engine_config  # pyright: ignore[reportPrivateUsage]

    args = build_parser().parse_args(
        [
            "serve",
            "m",
            "--slo-admission",
            "--ttft-slo-ms",
            "2500",
            "--step-composer",
            "mixed_budget",
            "--tpot-slo-ms",
            "75",
        ]
    )
    config = _engine_config(args)

    assert config.scheduler.slo_admission is True
    assert config.scheduler.default_ttft_slo_ms == 2500.0
    assert config.scheduler.step_composer == "mixed_budget"
    assert config.scheduler.tpot_slo_ms == 75.0


def test_mixed_batches_conflicts_with_explicit_strict_split() -> None:
    from ayaka.core.errors import ConfigError
    from ayaka.entrypoints.cli.command import _engine_config  # pyright: ignore[reportPrivateUsage]

    args = build_parser().parse_args(
        ["serve", "m", "--mixed-batches", "--step-composer", "strict_split"]
    )
    with pytest.raises(ConfigError) as caught:
        _engine_config(args)
    assert caught.value.code == "MIXED_COMPOSER_CONFLICT"


def test_the_scheduling_defaults_are_the_config_defaults() -> None:
    from ayaka.configs.scheduler import SchedulerConfig
    from ayaka.entrypoints.cli.command import _engine_config  # pyright: ignore[reportPrivateUsage]

    config = _engine_config(build_parser().parse_args(["serve", "m"]), max_running=None)

    assert config.max_model_len is None
    assert config.scheduler == SchedulerConfig()


@pytest.mark.parametrize("flag", ["--scheduling-policy", "--preemption-policy", "--step-composer"])
def test_an_unknown_policy_is_a_usage_error(flag: str) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["serve", "m", flag, "random"])
