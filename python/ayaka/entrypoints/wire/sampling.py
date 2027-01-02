"""The sampling fields of a generation request, read the same way on every endpoint.

Each endpoint names the request fields it takes in :data:`ENDPOINT_SAMPLING`, and
:func:`read_sampling` reads exactly those into a
:class:`~ayaka.entrypoints.wire.reader.SamplingFields`. A field added to :data:`EXTENSION_FIELDS`
is read by every endpoint at once, so the four protocols cannot drift apart again;
``tests/entrypoints/test_wire_sampling.py`` checks that the wire policy
(:mod:`ayaka.entrypoints.wire.policy`) reads every field listed here.

Besides the fields of each protocol's own specification, every endpoint reads the same
**extension** fields: the knobs of ``SamplingParams`` that OpenAI-compatible servers accept as extra
body fields (``top_k``, ``min_p``, ``repetition_penalty``, ``stop_token_ids``...). A client sends
them through its SDK's ``extra_body``.

Nothing here imports aiohttp.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast

from ayaka.core.errors import InvalidRequestError
from ayaka.entrypoints.wire.reader import JsonObject, SamplingFields

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "ENDPOINT_SAMPLING",
    "EXTENSION_FIELDS",
    "LatencyFields",
    "read_latency",
    "read_priority",
    "read_sampling",
]


def _stop(body: JsonObject, key: str) -> tuple[str, ...] | None:
    value = body.raw(key)
    if value is None:
        return None
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list) and all(
        isinstance(item, str) for item in cast("list[object]", value)
    ):
        return tuple(cast("list[str]", value))
    raise InvalidRequestError(
        f"{body.where(key)}: must be a string or an array of strings",
        context={"param": body.where(key)},
    )


def _logit_bias(body: JsonObject, key: str) -> dict[int, float] | None:
    bias = body.child(key)
    if bias is None:
        return None
    result: dict[int, float] = {}
    for token, value in bias.data.items():
        if (
            not (token.isascii() and token.isdigit())
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
        ):
            raise InvalidRequestError(
                f"{body.where(key)}: keys must be token ids and values numbers",
                context={"param": body.where(key)},
            )
        result[int(token)] = float(value)
    return result


def _token_ids(body: JsonObject, key: str) -> frozenset[int] | None:
    value = body.array(key)
    if value is None:
        return None
    if not all(isinstance(item, int) and not isinstance(item, bool) for item in value):
        raise InvalidRequestError(
            f"{body.where(key)}: must be an array of token ids", context={"param": body.where(key)}
        )
    return frozenset(cast("list[int]", value))


def _flag(body: JsonObject, key: str) -> bool | None:
    return body.flag(key) if body.has(key) else None


type _Reader = Callable[[JsonObject, str], object]

#: Request field -> (``SamplingParams`` field, how it is read).
_READERS: Final[dict[str, tuple[str, _Reader]]] = {
    "n": ("n", JsonObject.integer),
    "temperature": ("temperature", JsonObject.number),
    "top_p": ("top_p", JsonObject.number),
    "top_k": ("top_k", JsonObject.integer),
    "min_p": ("min_p", JsonObject.number),
    "presence_penalty": ("presence_penalty", JsonObject.number),
    "frequency_penalty": ("frequency_penalty", JsonObject.number),
    "repetition_penalty": ("repetition_penalty", JsonObject.number),
    "seed": ("seed", JsonObject.integer),
    "stop": ("stop", _stop),
    "stop_sequences": ("stop", _stop),
    "stop_token_ids": ("stop_token_ids", _token_ids),
    "logit_bias": ("logit_bias", _logit_bias),
    "min_tokens": ("min_tokens", JsonObject.integer),
    "ignore_eos": ("ignore_eos", _flag),
    "include_stop_str_in_output": ("include_stop_str_in_output", _flag),
    "allowed_token_ids": ("allowed_token_ids", _token_ids),
}

#: The fields every generation endpoint reads beyond its own specification.
EXTENSION_FIELDS: Final = (
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "seed",
    "stop_token_ids",
    "logit_bias",
    "min_tokens",
    "ignore_eos",
    "include_stop_str_in_output",
    "allowed_token_ids",
)

#: The sampling fields each generation endpoint reads.
ENDPOINT_SAMPLING: Final[dict[str, tuple[str, ...]]] = {
    "/v1/chat/completions": ("n", "temperature", "top_p", "stop", *EXTENSION_FIELDS),
    "/v1/completions": ("n", "temperature", "top_p", "stop", *EXTENSION_FIELDS),
    "/v1/responses": ("temperature", "top_p", "stop", *EXTENSION_FIELDS),
    "/v1/messages": ("temperature", "top_p", "stop_sequences", *EXTENSION_FIELDS),
    "/generate": ("n", "temperature", "top_p", "stop", *EXTENSION_FIELDS),
}


def read_sampling(
    body: JsonObject,
    endpoint: str,
    *,
    logprobs: int | None = None,
    prompt_logprobs: int | None = None,
) -> SamplingFields:
    """The sampling fields ``endpoint`` reads from ``body``; ``max_tokens`` comes later.

    Args:
        body: The request body.
        endpoint: A key of :data:`ENDPOINT_SAMPLING`.
        logprobs: Alternatives per output token, as the endpoint spells the request for them.
        prompt_logprobs: Alternatives per prompt token, or ``None``.

    Raises:
        InvalidRequestError: For a field of the wrong type, naming it.
    """
    values: dict[str, object] = {}
    for name in ENDPOINT_SAMPLING[endpoint]:
        target, reader = _READERS[name]
        value = reader(body, name)
        if value is not None:
            values[target] = value
    if logprobs is not None:
        values["logprobs"] = logprobs
    if prompt_logprobs is not None:
        values["prompt_logprobs"] = prompt_logprobs
    return SamplingFields(values)


@dataclass(frozen=True, slots=True)
class LatencyFields:
    """When the caller wants an answer; the engine checks the values.

    Attributes:
        ttft_slo_ms: Milliseconds to the first token the caller aims for, or ``None``.
        timeout_s: Seconds after which the request ends with a timeout, or ``None``.
        tbt_slo_ms: Milliseconds between generated tokens the caller aims for, or ``None``.
    """

    ttft_slo_ms: float | None = None
    timeout_s: float | None = None
    tbt_slo_ms: float | None = None


def read_latency(body: JsonObject) -> LatencyFields:
    """The request's first-token target, inter-token target, and time limit; all absent by default.

    Raises:
        InvalidRequestError: If one is not a number.
    """
    return LatencyFields(
        ttft_slo_ms=body.number("ttft_slo_ms"),
        timeout_s=body.number("timeout_s"),
        tbt_slo_ms=body.number("tbt_slo_ms"),
    )


def read_priority(body: JsonObject) -> int:
    """The request's scheduler priority (higher first); 0 when absent.

    It orders the waiting queue when the engine runs with ``--scheduling-policy priority``; under
    any policy the request with the lowest priority is the first one preempted.

    Raises:
        InvalidRequestError: If it is not an integer.
    """
    value = body.integer("priority")
    return 0 if value is None else value
