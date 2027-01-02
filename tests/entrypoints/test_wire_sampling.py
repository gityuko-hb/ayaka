"""One sampling reader for every generation endpoint: the same fields reach ``SamplingParams``.

The four protocols used to read their sampling fields each in their own way, and the Responses and
Messages endpoints read only a few. These tests hold the shared reader to the wire policy table and
check that every extension field gets from a request body of every endpoint to ``SamplingParams``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from ayaka.core.errors import InvalidRequestError
from ayaka.core.params import SamplingParams
from ayaka.entrypoints.server.anthropic.protocol import parse_messages_request
from ayaka.entrypoints.server.openai.protocol import parse_chat_request, parse_completion_request
from ayaka.entrypoints.wire.policy import ENDPOINTS, Rule
from ayaka.entrypoints.wire.reader import JsonObject
from ayaka.entrypoints.wire.sampling import (
    ENDPOINT_SAMPLING,
    EXTENSION_FIELDS,
    read_priority,
    read_sampling,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from ayaka.entrypoints.wire.reader import SamplingFields

pytestmark = pytest.mark.unit

#: A value for every extension field, and what it becomes in ``SamplingParams``.
_EXTENSIONS: dict[str, tuple[object, object]] = {
    "top_k": (7, 7),
    "min_p": (0.05, 0.05),
    "presence_penalty": (0.5, 0.5),
    "frequency_penalty": (0.25, 0.25),
    "repetition_penalty": (1.1, 1.1),
    "seed": (42, 42),
    "stop_token_ids": ([3, 5], frozenset({3, 5})),
    "logit_bias": ({"9": 2.5}, ((9, 2.5),)),
    "min_tokens": (2, 2),
    "ignore_eos": (True, True),
    "include_stop_str_in_output": (True, True),
    "allowed_token_ids": ([1, 2, 3], frozenset({1, 2, 3})),
}

_USER = [{"role": "user", "content": "hi"}]


def _chat(extra: dict[str, object]) -> tuple[SamplingFields, int]:
    request = parse_chat_request(JsonObject({"messages": _USER, **extra}))
    return request.sampling, request.priority


def _completion(extra: dict[str, object]) -> tuple[SamplingFields, int]:
    request = parse_completion_request(JsonObject({"prompt": "hi", **extra}))
    return request.sampling, request.priority


def _responses(extra: dict[str, object]) -> tuple[SamplingFields, int]:
    pytest.importorskip("aiohttp")
    from ayaka.entrypoints.server.openai.responses import parse_responses_request

    request = parse_responses_request(JsonObject({"input": "hi", **extra}))
    return request.sampling, request.priority


def _messages(extra: dict[str, object]) -> tuple[SamplingFields, int]:
    request = parse_messages_request(JsonObject({"messages": _USER, "max_tokens": 8, **extra}))
    return request.sampling, request.priority


def _generate(extra: dict[str, object]) -> tuple[SamplingFields, int]:
    body = JsonObject({"prompt_token_ids": [1, 2], **extra})
    return read_sampling(body, "/generate"), read_priority(body)


_READERS: dict[str, Callable[[dict[str, object]], tuple[SamplingFields, int]]] = {
    "/generate": _generate,
    "/v1/chat/completions": _chat,
    "/v1/completions": _completion,
    "/v1/responses": _responses,
    "/v1/messages": _messages,
}


def test_every_generation_endpoint_has_a_reader_here() -> None:
    assert set(_READERS) == set(ENDPOINT_SAMPLING)


def test_the_extension_table_here_covers_every_extension_field() -> None:
    assert set(_EXTENSIONS) == set(EXTENSION_FIELDS)


@pytest.mark.parametrize("endpoint", sorted(ENDPOINT_SAMPLING))
def test_the_policy_reads_every_sampling_field_the_endpoint_takes(endpoint: str) -> None:
    policy = ENDPOINTS[endpoint]
    for name in (
        *ENDPOINT_SAMPLING[endpoint],
        "priority",
        "ttft_slo_ms",
        "tbt_slo_ms",
        "timeout_s",
    ):
        rule = policy.rule(name)
        assert rule is not None, f"{endpoint} has no rule for {name}"
        assert rule.rule is Rule.READ, f"{endpoint}: {name} is {rule.rule}"


@pytest.mark.parametrize("endpoint", sorted(ENDPOINT_SAMPLING))
def test_every_extension_field_reaches_the_sampling_params(endpoint: str) -> None:
    body = {name: value for name, (value, _) in _EXTENSIONS.items()}
    sampling, _ = _READERS[endpoint](body)

    params = sampling.build(max_tokens=8)

    for name, (_, expected) in _EXTENSIONS.items():
        assert getattr(params, name) == expected, f"{endpoint}: {name}"


@pytest.mark.parametrize("endpoint", sorted(ENDPOINT_SAMPLING))
def test_every_endpoint_reads_the_priority(endpoint: str) -> None:
    _, priority = _READERS[endpoint]({"priority": -3})
    _, default = _READERS[endpoint]({})

    assert (priority, default) == (-3, 0)


@pytest.mark.parametrize("endpoint", sorted(ENDPOINT_SAMPLING))
def test_a_request_without_sampling_fields_keeps_the_defaults(endpoint: str) -> None:
    sampling, _ = _READERS[endpoint]({})

    assert sampling.build(max_tokens=8) == SamplingParams(max_tokens=8)


def test_messages_reads_stop_sequences_as_stop() -> None:
    sampling, _ = _messages({"stop_sequences": ["END", "STOP"]})

    assert sampling.build(max_tokens=8).stop == ("END", "STOP")


def test_responses_reads_stop_as_a_string_or_an_array() -> None:
    one, _ = _responses({"stop": "END"})
    two, _ = _responses({"stop": ["A", "B"]})

    assert (one.build(8).stop, two.build(8).stop) == (("END",), ("A", "B"))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("stop_token_ids", [1, "x"], "stop_token_ids: must be an array of token ids"),
        ("stop_token_ids", 3, "stop_token_ids: must be an array"),
        ("logit_bias", {"a": 1}, "logit_bias: keys must be token ids"),
        ("logit_bias", {"\u00b2": 1}, "logit_bias: keys must be token ids"),
        ("ignore_eos", "yes", "ignore_eos: must be true or false"),
        ("stop", 5, "stop: must be a string or an array of strings"),
        ("priority", 1.5, "priority: must be an integer"),
        ("ttft_slo_ms", "fast", "ttft_slo_ms: must be a number"),
        ("tbt_slo_ms", "smooth", "tbt_slo_ms: must be a number"),
        ("timeout_s", True, "timeout_s: must be a number"),
    ],
)
def test_a_wrong_type_names_the_field(field: str, value: object, message: str) -> None:
    with pytest.raises(InvalidRequestError, match=message):
        _chat({field: value})


def test_a_value_out_of_range_is_an_invalid_request() -> None:
    sampling = read_sampling(JsonObject({"min_p": 2.0}), "/v1/messages")

    with pytest.raises(InvalidRequestError, match="min_p"):
        sampling.build(max_tokens=8)


def test_latency_fields_read_tbt_slo_ms() -> None:
    from ayaka.entrypoints.wire.sampling import read_latency

    latency = read_latency(JsonObject({"ttft_slo_ms": 500, "tbt_slo_ms": 40.5, "timeout_s": 10}))
    assert (latency.ttft_slo_ms, latency.tbt_slo_ms, latency.timeout_s) == (500.0, 40.5, 10.0)
    chat = parse_chat_request(JsonObject({"messages": _USER, "tbt_slo_ms": 35}))
    assert chat.latency.tbt_slo_ms == 35.0


class TestResponsesLogprobs:
    def test_top_logprobs_asks_for_that_many_alternatives(self) -> None:
        sampling, _ = _responses({"top_logprobs": 3})

        assert sampling.build(8).logprobs == 3

    def test_include_alone_asks_for_the_chosen_tokens_only(self) -> None:
        sampling, _ = _responses({"include": ["message.output_text.logprobs"]})

        assert sampling.build(8).logprobs == 0

    def test_other_include_values_ask_for_nothing(self) -> None:
        sampling, _ = _responses({"include": ["reasoning.encrypted_content"]})

        assert sampling.build(8).logprobs is None
