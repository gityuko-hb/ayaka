"""``prompt_logprobs`` on the tiny GPT-2: every prompt token after the first, against plain torch.

The oracle is ``reference_hidden``: GPT-2's formulas in float32 torch over the whole prompt at once,
sharing no code with the engine. The engine prefills in chunks of 16 tokens, so a prompt of 40 has
targets that cross chunk boundaries.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from ayaka.core.errors import InvalidRequestError
from ayaka.core.params import SamplingParams

torch: Any = pytest.importorskip("torch")

from ayaka.core.outputs import TokenLogprob  # noqa: E402
from ayaka.engine.build import build_engine  # noqa: E402
from ayaka.engine.llm import LLM  # noqa: E402
from ayaka.scheduler.request import Request  # noqa: E402
from tiny_model import (  # noqa: E402  # needs the importorskip above
    TinyCheckpoint,
    prompt_ids,
    reference_hidden,
    tiny_engine_config,
    tiny_tokenizer,
    write_tiny_gpt2,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayaka.core.outputs import RequestOutput

pytestmark = pytest.mark.unit

_TEXT = "The quick brown fox jumps over the lazy dog!"  # 44 bytes, 45 ids with the BOS


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> TinyCheckpoint:
    return write_tiny_gpt2(tmp_path_factory.mktemp("tiny-gpt2"))


@pytest.fixture
def llm(checkpoint: TinyCheckpoint) -> Any:
    with LLM(
        build_engine(tiny_engine_config(checkpoint.directory), tokenizer=tiny_tokenizer())
    ) as llm:
        yield llm


def _reference(checkpoint: TinyCheckpoint, prompt: Sequence[int], top: int) -> list[TokenLogprob]:
    hidden = reference_hidden(checkpoint.state, checkpoint.config, torch.tensor(list(prompt)))
    logits = hidden @ checkpoint.state["transformer.wte.weight"].T
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    entries: list[TokenLogprob] = []
    for position in range(1, len(prompt)):
        row = logprobs[position - 1]
        target = prompt[position]
        values, ids = row.topk(top)
        entries.append(
            TokenLogprob(
                token_id=target,
                logprob=float(row[target]),
                rank=int((row > row[target]).sum()) + 1,
                top=tuple(zip(ids.tolist(), values.tolist(), strict=True)),
            )
        )
    return entries


def _check(got: Sequence[TokenLogprob] | None, want: Sequence[TokenLogprob]) -> None:
    assert got is not None
    assert [entry.token_id for entry in got] == [entry.token_id for entry in want]
    assert [entry.rank for entry in got] == [entry.rank for entry in want]
    for a, b in zip(got, want, strict=True):
        assert a.logprob == pytest.approx(b.logprob, abs=1e-4)
        assert [token for token, _ in a.top] == [token for token, _ in b.top]


def _sampling(top: int = 2) -> SamplingParams:
    return SamplingParams(max_tokens=3, temperature=0, prompt_logprobs=top)


class TestPromptLogprobs:
    def test_every_prompt_token_after_the_first_matches_torch(
        self, llm: Any, checkpoint: TinyCheckpoint
    ) -> None:
        output: RequestOutput = llm.generate(_TEXT, _sampling())

        _check(output.prompt_logprobs, _reference(checkpoint, prompt_ids(_TEXT), 2))

    def test_each_entry_carries_its_text(self, llm: Any) -> None:
        output: RequestOutput = llm.generate(_TEXT, _sampling(1))

        assert output.prompt_logprobs is not None
        assert "".join(entry.decoded or "" for entry in output.prompt_logprobs) == _TEXT
        assert all(len(entry.top_decoded) == 1 for entry in output.prompt_logprobs)

    def test_zero_alternatives_still_gives_each_token_its_logprob_and_rank(
        self, llm: Any, checkpoint: TinyCheckpoint
    ) -> None:
        output: RequestOutput = llm.generate(_TEXT, _sampling(0))

        assert output.prompt_logprobs is not None
        assert all(entry.top == () for entry in output.prompt_logprobs)
        want = _reference(checkpoint, prompt_ids(_TEXT), 1)
        assert [entry.rank for entry in output.prompt_logprobs] == [entry.rank for entry in want]

    def test_a_cached_prompt_is_computed_again(self, llm: Any, checkpoint: TinyCheckpoint) -> None:
        llm.generate(_TEXT, SamplingParams(max_tokens=2, temperature=0))
        output: RequestOutput = llm.generate(_TEXT, _sampling())

        assert output.usage.cached_tokens == 0
        _check(output.prompt_logprobs, _reference(checkpoint, prompt_ids(_TEXT), 2))

    def test_a_stream_carries_them_once(self, llm: Any, checkpoint: TinyCheckpoint) -> None:
        outputs: list[RequestOutput] = list(llm.stream(_TEXT, _sampling()))

        carrying = [output for output in outputs if output.prompt_logprobs is not None]
        assert len(carrying) == 1
        _check(carrying[0].prompt_logprobs, _reference(checkpoint, prompt_ids(_TEXT), 2))

    def test_without_the_parameter_there_are_none(self, llm: Any) -> None:
        output: RequestOutput = llm.generate(_TEXT, SamplingParams(max_tokens=2, temperature=0))

        assert output.prompt_logprobs is None

    def test_several_sequences_share_one_list(self, llm: Any, checkpoint: TinyCheckpoint) -> None:
        sampling = SamplingParams(max_tokens=2, temperature=1.0, seed=3, n=2, prompt_logprobs=1)
        output: RequestOutput = llm.generate(_TEXT, sampling)

        assert len(output.outputs) == 2
        _check(output.prompt_logprobs, _reference(checkpoint, prompt_ids(_TEXT), 1))

    @pytest.mark.parametrize("top", [21, -1])
    def test_more_than_twenty_alternatives_are_refused(self, llm: Any, top: int) -> None:
        with pytest.raises(InvalidRequestError, match="prompt_logprobs"):
            llm.generate(_TEXT, _sampling(top))


class TestRecomputedPrompts:
    def test_a_position_already_kept_is_not_kept_twice(self) -> None:
        request = Request(
            request_id="r",  # type: ignore[arg-type]  # a plain id is enough here
            prompt=(1, 2, 3, 4),
            params=SamplingParams(prompt_logprobs=0),
        )
        first = [TokenLogprob(token_id=token, logprob=-1.0) for token in (2, 3)]
        again = [TokenLogprob(token_id=token, logprob=-2.0) for token in (2, 3, 4)]

        request.record_prompt_logprobs(0, first)
        request.record_prompt_logprobs(0, again)

        assert request.prompt_logprobs == [*first, again[2]]
