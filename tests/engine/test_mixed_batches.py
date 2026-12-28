"""``mixed_batches`` on the tiny GPT-2: decode rows inside prefill steps change no token.

A request decodes while a longer one arrives and prefills in chunks; with mixing on, the decoding
request's rows ride in those prefill steps. Every token is checked against ``greedy_reference``,
GPT-2's formulas in plain torch with no KV cache.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.speculative import SpeculativeConfig  # noqa: E402
from ayaka.core.params import SamplingParams  # noqa: E402
from ayaka.core.request import GenerateRequest  # noqa: E402
from ayaka.core.types import ForwardMode, RequestId  # noqa: E402
from ayaka.engine.build import build_engine  # noqa: E402
from ayaka.scheduler.scheduler import Scheduler  # noqa: E402
from tiny_model import (  # noqa: E402  # needs the importorskip above
    TinyCheckpoint,
    greedy_reference,
    prompt_ids,
    tiny_engine_config,
    tiny_tokenizer,
    write_tiny_gpt2,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ayaka.scheduler.step import StepInput, StepOutput

pytestmark = pytest.mark.unit

_SHORT = "Hi there"
_LONG = "A much longer prompt that takes several prefill chunks to compute."


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> TinyCheckpoint:
    return write_tiny_gpt2(tmp_path_factory.mktemp("tiny-gpt2"))


def _request(name: str, prompt: str, count: int) -> GenerateRequest:
    return GenerateRequest(
        request_id=RequestId(name),
        prompt=prompt,
        sampling=SamplingParams(max_tokens=count, temperature=0.0, ignore_eos=True),
    )


def _run(
    checkpoint: TinyCheckpoint, *, mixed: bool, spec: SpeculativeConfig | None = None
) -> tuple[dict[str, list[int]], int]:
    """The tokens of each request, and how many steps carried decode and prefill rows at once."""
    config = tiny_engine_config(checkpoint.directory, mixed_batches=mixed)
    if spec is not None:
        from dataclasses import replace

        config = replace(config, speculative=spec)
    engine = build_engine(config, tokenizer=tiny_tokenizer())
    mixed_steps = 0
    execute = engine.runner.execute

    def counting(step: StepInput, drafts: Sequence[Sequence[int]] | None = None) -> StepOutput:
        nonlocal mixed_steps
        rows = step.rows_per_request
        if step.mode is ForwardMode.PREFILL and 1 in rows and max(rows) > 1:
            mixed_steps += 1
        return execute(step, drafts)

    engine.runner.execute = counting
    tokens: dict[str, list[int]] = {}
    try:
        engine.add_request(_request("short", _SHORT, 24), stream=True)
        for _ in range(2):
            for output in engine.step():
                tokens.setdefault(output.request_id, []).extend(output.outputs[0].token_ids)
        engine.add_request(_request("long", _LONG, 8), stream=True)
        while engine.has_unfinished:
            for output in engine.step():
                tokens.setdefault(output.request_id, []).extend(output.outputs[0].token_ids)
    finally:
        engine.shutdown()
    return tokens, mixed_steps


def test_every_token_matches_torch_with_mixed_steps(checkpoint: TinyCheckpoint) -> None:
    tokens, mixed_steps = _run(checkpoint, mixed=True)

    assert mixed_steps >= 2
    for name, prompt, count in (("short", _SHORT, 24), ("long", _LONG, 8)):
        want = greedy_reference(checkpoint.state, checkpoint.config, prompt_ids(prompt), count)
        assert tokens[name] == want, name


def test_without_the_option_no_step_is_mixed(checkpoint: TinyCheckpoint) -> None:
    _, mixed_steps = _run(checkpoint, mixed=False)

    assert mixed_steps == 0


def test_mixed_steps_with_speculation(checkpoint: TinyCheckpoint) -> None:
    tokens, count = _run(
        checkpoint, mixed=True, spec=SpeculativeConfig(enabled=True, method="lookup")
    )
    assert count >= 2
    assert tokens == _run(checkpoint, mixed=False)[0]


def test_cycle_single_skips_lookahead_when_defer_drafts(
    checkpoint: TinyCheckpoint, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tiny_engine_config(checkpoint.directory, mixed_batches=True)
    from dataclasses import replace

    config = replace(config, speculative=SpeculativeConfig(enabled=True, method="lookup"))
    engine = build_engine(config, tokenizer=tiny_tokenizer())
    calls = 0
    orig_plan = engine.runner.plan_lookahead

    def spy_plan() -> Mapping[RequestId, int]:
        nonlocal calls
        calls += 1
        return orig_plan()

    monkeypatch.setattr(engine.runner, "plan_lookahead", spy_plan)
    try:
        assert isinstance(engine.scheduler, Scheduler)
        engine.add_request(_request("short", _SHORT, 8), stream=True)
        # Complete prefill so short enters decode.
        engine.step()
        engine.add_request(_request("long", _LONG, 4), stream=True)
        assert engine.scheduler.defer_drafts() is True
        before = calls
        engine.step()
        assert calls == before
    finally:
        engine.shutdown()


def test_mixed_batches_with_multi_in_flight_parity(checkpoint: TinyCheckpoint) -> None:
    from dataclasses import replace

    base = tiny_engine_config(checkpoint.directory, mixed_batches=True)
    config = replace(base, scheduler=replace(base.scheduler, max_in_flight=2))
    engine = build_engine(config, tokenizer=tiny_tokenizer())
    modes: list[ForwardMode] = []
    orig_launch = engine.runner.launch_step

    def spy_launch(step: StepInput, drafts: Sequence[Sequence[int]] | None = None) -> Any:
        modes.append(step.mode)
        return orig_launch(step, drafts)

    engine.runner.launch_step = spy_launch  # type: ignore[method-assign]
    tokens: dict[str, list[int]] = {}
    try:
        engine.add_request(_request("short", _SHORT, 24), stream=True)
        for _ in range(2):
            for output in engine.step():
                tokens.setdefault(output.request_id, []).extend(output.outputs[0].token_ids)
        engine.add_request(_request("long", _LONG, 8), stream=True)
        while engine.has_unfinished:
            for output in engine.step():
                tokens.setdefault(output.request_id, []).extend(output.outputs[0].token_ids)
    finally:
        engine.shutdown()

    assert ForwardMode.MIXED in modes
    for name, prompt, count in (("short", _SHORT, 24), ("long", _LONG, 8)):
        want = greedy_reference(checkpoint.state, checkpoint.config, prompt_ids(prompt), count)
        assert tokens[name] == want, name
