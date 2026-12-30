"""Output written as messages between special tokens (Inkling 2): parsing and constraints."""

from __future__ import annotations

import json
import random
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import pytest

from ayaka.core.constraints import ConstraintKind, StructuredParams, ToolSchema
from ayaka.core.errors import ConfigError
from ayaka.core.outputs import CompletionOutput, RequestOutput, Usage
from ayaka.core.types import FinishReason, RequestId
from ayaka.entrypoints.conversation import Collected, collect
from ayaka.entrypoints.parsers.formats import suggest_tool_call_parser
from ayaka.entrypoints.parsers.output import OutputFormat
from ayaka.entrypoints.parsers.output_grammar import OutputGrammarContext, build_tool_constraint
from ayaka.entrypoints.parsers.unified import OutputInterpretation
from ayaka.entrypoints.render.models.hooks import select_render_hook
from inkling_tokenizer import CHAT_TEMPLATE, MARKERS, InklingTokenizer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayaka.entrypoints.conversation import OutputEvent

pytestmark = pytest.mark.unit

THINK = "<|message_model|><|content_thinking|>"
TEXT = "<|message_model|><|content_text|>"
END = "<|end_message|>"
STOP = "<|content_model_end_sampling|>"
CALL = (
    '<|message_model|>weather<|content_invoke_tool_json|>{"name":"weather","args":{"city":"Huế"}}'
    + END
)

_WEATHER = ToolSchema(
    "weather",
    {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
)


def _format() -> OutputFormat:
    return OutputFormat.resolve(
        reasoning="inkling", tool_calls="inkling", tokenizer=InklingTokenizer()
    )


def _outputs(tokens: Sequence[int], cuts: Sequence[int], reason: FinishReason) -> list[Any]:
    """The tokens as the engine reports them: a character is emitted once it is complete."""
    tokenizer = InklingTokenizer()
    outputs: list[RequestOutput] = []
    sent = 0
    bounds = [0, *cuts, len(tokens)]
    for start, stop in pairwise(bounds):
        last = stop == len(tokens)
        text = tokenizer.decode(tokens[:stop])
        ready = text if last else text.rstrip("\ufffd")
        outputs.append(
            RequestOutput(
                request_id=RequestId("r"),
                outputs=(
                    CompletionOutput(
                        index=0,
                        token_ids=tuple(tokens[start:stop]),
                        text=ready[sent:],
                        finish_reason=reason if last else None,
                    ),
                ),
                finished=last,
                usage=Usage(prompt_tokens=1, completion_tokens=len(tokens) if last else 0),
            )
        )
        sent = len(ready)
    return outputs


def _read(
    text: str,
    *,
    cuts: Sequence[int] = (),
    reason: FinishReason = FinishReason.STOP,
    tools: bool = True,
    **interpretation: Any,
) -> Collected:
    processor = _format().processor(
        OutputInterpretation(tools=tools, **interpretation), call_id_prefix="call"
    )
    events: list[OutputEvent] = []
    for output in _outputs(InklingTokenizer().encode(text), cuts, reason):
        events += processor.feed(output)
    return collect(events)


class TestParsing:
    def test_a_turn_of_every_kind_of_message(self) -> None:
        found = _read(f"{THINK}Let me look.{END}{TEXT}One moment.{END}{CALL}{STOP}")

        assert found.reasoning == "Let me look."
        assert found.text == "One moment."
        [call] = found.tool_calls
        assert (call.name, json.loads(call.arguments), call.valid) == (
            "weather",
            {"city": "Huế"},
            True,
        )
        assert found.finish is not None
        assert found.finish.tool_calls

    def test_where_the_stream_is_cut_changes_nothing(self) -> None:
        text = f"{THINK}Đợi chút 🌊{END}{TEXT}Đây: < | >{END}{CALL}{CALL}{STOP}"
        count = len(InklingTokenizer().encode(text))
        whole = _read(text)
        rng = random.Random(0)  # noqa: S311  # a fixed seed, not security
        assert _read(text, cuts=range(1, count)) == whole
        for _ in range(100):
            cuts = sorted(rng.sample(range(1, count), rng.randrange(1, 12)))
            assert _read(text, cuts=cuts) == whole
        assert whole.reasoning == "Đợi chút 🌊"
        assert whole.text == "Đây: < | >"
        assert len(whole.tool_calls) == 2

    def test_an_answer_without_reasoning(self) -> None:
        found = _read(f"{TEXT}Hi.{END}{STOP}")
        assert (found.reasoning, found.text) == ("", "Hi.")

    def test_reasoning_in_several_messages_is_joined(self) -> None:
        found = _read(f"{THINK}a {END}{THINK}b{END}{TEXT}c{END}{STOP}")
        assert (found.reasoning, found.text) == ("a b", "c")

    def test_an_output_cut_inside_reasoning_has_no_answer(self) -> None:
        found = _read(f"{THINK}still thinking", reason=FinishReason.LENGTH)
        assert (found.reasoning, found.text) == ("still thinking", "")

    def test_reasoning_turned_off_does_not_turn_the_markers_into_text(self) -> None:
        found = _read(f"{TEXT}Hi.{END}{STOP}", force_reasoning=False)
        assert found.text == "Hi."

    def test_a_prefilled_answer_continues_as_text(self) -> None:
        found = _read(f" world{END}{STOP}", previous_content="Hello")
        assert found.text == " world"

    def test_an_answer_that_ends_without_its_end_marker(self) -> None:
        """What a JSON grammar leaves: the value, then the end of the turn."""
        found = _read(f'{TEXT}{{"a": 1}}{STOP}')
        assert found.text == '{"a": 1}'

    def test_output_with_no_marker_at_all_is_not_lost(self) -> None:
        assert _read("plain").text == "plain"

    def test_a_name_in_the_header_is_not_text(self) -> None:
        found = _read(f"<|message_model|>someone<|content_text|>Hi.{END}{STOP}")
        assert found.text == "Hi."

    def test_markers_spelled_with_ordinary_tokens_stay_text(self) -> None:
        tokenizer = InklingTokenizer()
        spelled = list(END.encode())
        tokens = [*tokenizer.encode(f"{TEXT}The marker "), *spelled, *tokenizer.encode(END + STOP)]
        processor = _format().processor(OutputInterpretation(), call_id_prefix="call")
        events: list[OutputEvent] = []
        for output in _outputs(tokens, range(1, len(tokens)), FinishReason.STOP):
            events += processor.feed(output)
        assert collect(events).text == f"The marker {END}"

    def test_reasoning_tokens_exclude_the_markers(self) -> None:
        processor = _format().processor(OutputInterpretation(), call_id_prefix="call")
        text = f"{THINK}abcd{END}{TEXT}ef{END}{STOP}"
        for output in _outputs(InklingTokenizer().encode(text), (3, 8), FinishReason.STOP):
            processor.feed(output)
        assert processor.reasoning_tokens == 4


class TestFormat:
    def test_both_parsers_read_the_same_model(self) -> None:
        with pytest.raises(ConfigError, match="different models"):
            OutputFormat.resolve(reasoning="think", tool_calls="inkling")
        with pytest.raises(ConfigError, match="different models"):
            OutputFormat.resolve(reasoning="inkling", tool_calls="hermes")
        assert OutputFormat.resolve(reasoning="inkling").messages is not None

    def test_the_template_is_recognised(self) -> None:
        assert suggest_tool_call_parser(CHAT_TEMPLATE) == "inkling"
        hook = select_render_hook("my-model", CHAT_TEMPLATE)
        assert hook.family == "inkling"
        assert hook.include_reasoning_in_history
        # A user who writes <think> has not opened a reasoning block.
        assert not hook.detect_starts_inside(f"what is <think>?{END}", thinking_enabled=None)

    def test_a_schema_waits_for_the_answer(self) -> None:
        for thinking in (True, False, None):
            assert _format().constraint_start(thinking_enabled=thinking) == (
                MARKERS["<|content_text|>"],
                None,
            )


class TestConstraints:
    """The grammars of tool calls, compiled and walked token by token."""

    def _matcher(self, params: StructuredParams) -> Any:
        pytest.importorskip("llguidance")
        from ayaka.sampling.structured.compiler import GrammarCompiler

        tokenizer = InklingTokenizer()
        compiler = GrammarCompiler(
            tokenizer, vocab_size=tokenizer.vocab_size, eos_token_ids=tokenizer.eos_token_ids
        )
        return compiler.matcher(compiler.compile(params), params)

    def _tools(self, choice: str, **context: Any) -> StructuredParams:
        params = build_tool_constraint(
            OutputGrammarContext(
                output_format=_format(),
                tools=(_WEATHER, ToolSchema("other")),
                tool_choice=choice,
                strict_request=True,
                **context,
            )
        )
        assert params is not None
        return params

    @staticmethod
    def _allows(matcher: Any, token: int) -> bool:
        mask = matcher.mask()
        return mask is None or bool(mask[token // 32] >> (token % 32) & 1)

    def _walk(self, matcher: Any, text: str) -> None:
        for token in InklingTokenizer().encode(text):
            assert self._allows(matcher, token), text
            matcher.accept([token])

    @pytest.mark.parametrize("choice", ["weather", "required"])
    def test_a_forced_call_is_a_whole_message(self, choice: str) -> None:
        params = self._tools(choice, start_after=MARKERS["<|content_text|>"])
        assert params.kind is ConstraintKind.STRUCTURAL_TAG
        matcher = self._matcher(params)

        assert not self._allows(matcher, MARKERS["<|content_text|>"])
        self._walk(matcher, '<|message_model|>weather<|content_invoke_tool_json|>{"name"')
        self._walk(matcher, ': "weather", "args": {"city"')
        assert not self._allows(matcher, ord("}"))
        self._walk(matcher, ': "Hue"}}' + END + STOP)

    def test_a_forced_call_may_come_after_reasoning(self) -> None:
        """The template asks for reasoning; without room for it the model calls again and again."""
        call = '<|message_model|>weather<|content_invoke_tool_json|>{"name": "weather", '
        call += '"args": {"city": "Hue"}}' + END
        matcher = self._matcher(self._tools("required"))
        self._walk(matcher, f"{THINK}a < b,\n{{ so{END}")
        assert not self._allows(matcher, MARKERS[STOP])  # reasoning alone is not a call
        self._walk(matcher, call + STOP)

    def test_reasoning_that_is_off_stays_off_beside_requests_that_reason(self) -> None:
        """One compiler serves both, and must not hand one the other's cached grammar."""
        pytest.importorskip("llguidance")
        from ayaka.sampling.structured.compiler import GrammarCompiler

        tokenizer = InklingTokenizer()
        compiler = GrammarCompiler(
            tokenizer, vocab_size=tokenizer.vocab_size, eos_token_ids=tokenizer.eos_token_ids
        )
        for thinking in (None, False, True, False):
            params = self._tools("required", thinking_enabled=thinking)
            matcher = compiler.matcher(compiler.compile(params), params)
            matcher.accept([MARKERS["<|message_model|>"]])
            allowed = self._allows(matcher, MARKERS["<|content_thinking|>"])
            assert allowed is (thinking is not False)

    def test_a_named_tool_excludes_the_others(self) -> None:
        matcher = self._matcher(self._tools("weather"))
        matcher.accept([MARKERS["<|message_model|>"]])
        assert not self._allows(matcher, ord("o"))
        matcher = self._matcher(self._tools("required"))
        matcher.accept([MARKERS["<|message_model|>"]])
        assert self._allows(matcher, ord("o"))

    def test_an_optional_call_is_checked_from_its_marker(self) -> None:
        matcher = self._matcher(self._tools("auto", start_after=MARKERS["<|content_text|>"]))
        self._walk(matcher, f"{THINK}anything {{ at all{END}<|message_model|>weather")
        assert matcher.mask() is None
        self._walk(matcher, "<|content_invoke_tool_json|>")
        assert not self._allows(matcher, ord("x"))
        self._walk(matcher, '{"name": "weather", "args": {"city": "Hue"}}' + END)
        assert matcher.mask() is None

    def test_a_schema_starts_after_the_answer_marker(self) -> None:
        start_after, reasoning_open = _format().constraint_start()
        matcher = self._matcher(
            StructuredParams(
                kind=ConstraintKind.JSON_OBJECT,
                start_after=start_after,
                reasoning_open=reasoning_open,
            )
        )
        self._walk(matcher, f"{THINK}hm{END}<|message_model|>")
        assert matcher.mask() is None
        self._walk(matcher, "<|content_text|>")
        assert not self._allows(matcher, ord("x"))
        self._walk(matcher, "{}" + STOP)

    def test_no_marker_fits_inside_a_json_string(self) -> None:
        """It would end the message for the parser while the grammar still reads the string."""
        start_after, _ = _format().constraint_start()
        matcher = self._matcher(
            StructuredParams(kind=ConstraintKind.JSON_OBJECT, start_after=start_after)
        )
        self._walk(matcher, '<|content_text|>{"a": "b')
        assert self._allows(matcher, ord("<"))
        assert not any(self._allows(matcher, token) for token in MARKERS.values())
