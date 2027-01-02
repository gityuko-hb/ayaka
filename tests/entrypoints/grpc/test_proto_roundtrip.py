"""Tests for protobuf frame round-trips, error mapping, 64 MiB limits, and lazy imports."""

from __future__ import annotations

import dataclasses
import subprocess
import sys

import pytest

from ayaka.core.constraints import (
    ConstraintKind,
    StructuralTagItem,
    StructuralTagSpec,
    StructuredParams,
    ToolCallSyntax,
    ToolSchema,
)
from ayaka.core.errors import (
    ContextLengthError,
    EngineDeadError,
    ErrorInfo,
    InvalidRequestError,
    OverloadedError,
    UnsupportedFeatureError,
)
from ayaka.core.multimodal import ImageInput, ImageSpan, VisionSpec
from ayaka.core.outputs import CompletionOutput, RequestMetrics, RequestOutput, TokenLogprob, Usage
from ayaka.core.params import LogprobMode, SamplingParams
from ayaka.core.request import GenerateRequest
from ayaka.core.types import FinishReason, RequestId
from ayaka.engine.seam import EngineHealth, EngineInfo, EngineState
from ayaka.entrypoints.conversation import (
    FinishEvent,
    ReasoningDelta,
    TextDelta,
    ToolCallDelta,
    ToolCallEnd,
    ToolCallStart,
    UsageEvent,
)
from ayaka.entrypoints.grpc.errors import (
    METADATA_ERROR_KEY,
    error_from_rpc,
    error_from_wire,
    error_to_wire,
)
from ayaka.entrypoints.grpc.messages import (
    MAX_GRPC_MESSAGE_BYTES,
    decode_chat_event,
    decode_engine_health,
    decode_engine_info,
    decode_generate_request,
    decode_request_output,
    deserialize_proto,
    encode_chat_event,
    encode_engine_health,
    encode_engine_info,
    encode_generate_request,
    encode_request_output,
    grpc_options,
    serialize_proto,
)
from ayaka.multimodal.png import make_ide_screenshot_png

pytestmark = pytest.mark.unit


def test_grpc_options_default_to_64_mib() -> None:
    assert MAX_GRPC_MESSAGE_BYTES == 64 * 1024 * 1024
    opts = dict(grpc_options())
    assert opts["grpc.max_send_message_length"] == 64 * 1024 * 1024
    assert opts["grpc.max_receive_message_length"] == 64 * 1024 * 1024


def test_protobuf_roundtrip_for_requests_outputs_and_all_seven_constraints() -> None:
    pytest.importorskip("google.protobuf")

    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    constraints = [
        StructuredParams(kind=ConstraintKind.JSON_SCHEMA, schema=schema),
        StructuredParams(kind=ConstraintKind.JSON_OBJECT),
        StructuredParams(
            kind=ConstraintKind.TOOL_CALL,
            tools=(ToolSchema("get_weather", schema),),
            syntax=ToolCallSyntax("<tool_call>", "</tool_call>", open_token=260, close_token=261),
            tool_choice="required",
            strict=True,
        ),
        StructuredParams(kind=ConstraintKind.REGEX, pattern="[a-z]+"),
        StructuredParams(kind=ConstraintKind.CHOICE, choices=("yes", "no")),
        StructuredParams(kind=ConstraintKind.GRAMMAR, grammar='start: "ok"\n'),
        StructuredParams(
            kind=ConstraintKind.STRUCTURAL_TAG,
            structural_tag=StructuralTagSpec(
                tags=(
                    StructuralTagItem(
                        begin="<tool_call><function=get_weather>",
                        schema=schema,
                        end="</function></tool_call>",
                    ),
                ),
                triggers=("<tool_call>",),
                at_least_one=True,
                stop_after_first=True,
                preamble=StructuralTagItem(begin="<think>", grammar="start: /.*/", end="</think>"),
            ),
        ),
    ]

    sample_img = ImageInput(make_ide_screenshot_png(32, 32))
    sample_span = ImageSpan(image_index=0, token_offset=1, token_count=4, grid_thw=(1, 2, 2))
    for idx, structured in enumerate(constraints):
        req = GenerateRequest(
            request_id=RequestId(f"req-{idx}"),
            prompt=(10, 20, 30),
            sampling=SamplingParams(
                temperature=0.6,
                max_tokens=64,
                seed=2**45 + idx,
                allowed_token_ids=frozenset({1, 2, 3}),
                logit_bias={5: -1.5},
                logprobs=2,
                logprob_mode=LogprobMode.SAMPLING,
            ),
            structured=structured,
            client_request_id=f"client-{idx}",
            priority=idx,
            cache_salt="salt-a",
            prefix_cache=False,
            images=(sample_img,),
            image_spans=(sample_span,),
            prediction="predicted text" if idx % 2 else (7, 8, 9),
            ttft_slo_ms=250.5 if idx % 2 else None,
            tbt_slo_ms=65.5 if idx % 2 else None,
            timeout_s=30.0 if idx % 2 else None,
        )
        wire = serialize_proto(encode_generate_request(req))
        decoded = decode_generate_request(deserialize_proto(wire))
        assert decoded == req
        for field in dataclasses.fields(GenerateRequest):
            assert getattr(decoded, field.name) == getattr(req, field.name)

    out = RequestOutput(
        request_id=RequestId("req-0"),
        outputs=(
            CompletionOutput(
                index=0,
                text="ok",
                token_ids=(12, 13),
                finish_reason=FinishReason.STOP,
                logprobs=(
                    TokenLogprob(
                        token_id=12,
                        logprob=-0.1,
                        rank=1,
                        top=((12, -0.1),),
                    ),
                ),
                token_ids_logprobs=(
                    TokenLogprob(
                        token_id=12,
                        logprob=-0.1,
                        rank=1,
                        top=((65, -0.4), (66, -1.2)),
                    ),
                ),
            ),
        ),
        finished=True,
        usage=Usage(
            prompt_tokens=3,
            completion_tokens=2,
            cached_tokens=2,
            accepted_prediction_tokens=4,
            rejected_prediction_tokens=1,
        ),
        metrics=RequestMetrics(arrival_time=1.0, prefill_time=0.2, decode_time=0.3),
        error=ErrorInfo(code="INTERNAL", message="ok", retryable=False),
    )
    out_dec = decode_request_output(deserialize_proto(serialize_proto(encode_request_output(out))))
    assert out_dec == out

    # Step 1 codec contract: omitting prompt_token_ids keeps wire frame constant-sized while
    # restoring the cached reference on decode.
    prompt_short = tuple(range(16))
    prompt_long = tuple(range(4096))
    out_short = RequestOutput(
        request_id=RequestId("req-short"),
        prompt_token_ids=prompt_short,
        outputs=(CompletionOutput(index=0, text="x", token_ids=(99,)),),
        finished=False,
        usage=Usage(prompt_tokens=len(prompt_short), completion_tokens=1),
    )
    out_long = RequestOutput(
        request_id=RequestId("req-short"),
        prompt_token_ids=prompt_long,
        outputs=(CompletionOutput(index=0, text="x", token_ids=(99,)),),
        finished=False,
        usage=Usage(prompt_tokens=len(prompt_short), completion_tokens=1),
    )
    wire_full = serialize_proto(encode_request_output(out_long, include_prompt_token_ids=True))
    wire_short_omitted = serialize_proto(
        encode_request_output(out_short, include_prompt_token_ids=False)
    )
    wire_long_omitted = serialize_proto(
        encode_request_output(out_long, include_prompt_token_ids=False)
    )
    assert len(wire_long_omitted) == len(wire_short_omitted)
    assert len(wire_long_omitted) < len(wire_full) // 20
    restored = decode_request_output(
        deserialize_proto(wire_long_omitted), default_prompt_token_ids=prompt_long
    )
    assert restored.prompt_token_ids is prompt_long
    assert restored == out_long

    health = EngineHealth(state=EngineState.RUNNING, progress_at=12.5, busy=True)
    assert (
        decode_engine_health(deserialize_proto(serialize_proto(encode_engine_health(health))))
        == health
    )
    observed_payload = deserialize_proto(
        serialize_proto(encode_engine_health(health, observed_at=20.0))
    )
    assert observed_payload["observed_at"] == 20.0
    assert observed_payload["progress_age_seconds"] == 7.5
    assert decode_engine_health(observed_payload) == health
    info = EngineInfo(
        max_model_len=8192,
        max_context_tokens=4096,
        prefix_caching=True,
        device="cuda",
        dtype="bf16",
        backends=("flashinfer", "torch"),
        cuda_graph=True,
        vision=VisionSpec(
            family="qwen3_5",
            image_token_id=260,
            boi_token_id=261,
            eoi_token_id=262,
            patch_size=16,
            temporal_patch_size=2,
            spatial_merge_size=2,
            min_pixels=4096,
            max_pixels=65536,
            max_soft_tokens=280,
            mrope_section=(24, 20, 20),
        ),
    )
    assert decode_engine_info(deserialize_proto(serialize_proto(encode_engine_info(info)))) == info


def test_error_wire_mapping_and_chat_events_roundtrip() -> None:
    errors = [
        InvalidRequestError("bad field", context={"param": "temperature"}),
        ContextLengthError(prompt_tokens=100, output_tokens=20, max_context_tokens=64),
        UnsupportedFeatureError("missing", context={"features": ["grpc"]}),
        OverloadedError("busy"),
        EngineDeadError("dead"),
    ]
    for err in errors:
        restored = error_from_wire(error_to_wire(err))
        assert type(restored) is type(err)
        assert restored.message == err.message

    events = [
        ReasoningDelta("step"),
        TextDelta("hi"),
        ToolCallStart(0, "c0", "fn"),
        ToolCallDelta(0, '{"a": 1}'),
        ToolCallEnd(0, valid=True),
        UsageEvent(
            prompt_tokens=4,
            completion_tokens=3,
            reasoning_tokens=1,
            cached_tokens=2,
            cache_written_tokens=8,
            accepted_prediction_tokens=2,
            rejected_prediction_tokens=1,
        ),
        FinishEvent(FinishReason.STOP, tool_calls=True),
    ]
    for ev in events:
        assert decode_chat_event(encode_chat_event(ev)) == ev


def test_error_from_rpc_ignores_malformed_metadata_json() -> None:
    grpc = pytest.importorskip("grpc")

    class FakeRpcError:
        def __init__(self, metadata: tuple[tuple[str, str | bytes], ...]) -> None:
            self._metadata = metadata

        def trailing_metadata(self) -> tuple[tuple[str, str | bytes], ...]:
            return self._metadata

        def code(self) -> object:
            return grpc.StatusCode.INVALID_ARGUMENT

        def details(self) -> str:
            return "bad field"

    err_bad_json = error_from_rpc(FakeRpcError(((METADATA_ERROR_KEY, "{not-valid-json"),)))
    assert isinstance(err_bad_json, InvalidRequestError)
    assert err_bad_json.message == "bad field"

    err_bad_utf8 = error_from_rpc(FakeRpcError(((METADATA_ERROR_KEY, b"\xff\xfe"),)))
    assert isinstance(err_bad_utf8, InvalidRequestError)
    assert err_bad_utf8.message == "bad field"


def test_import_ayaka_loads_no_heavy_or_grpc_modules() -> None:
    code = (
        "import sys, ayaka\n"
        "heavy = ('torch', 'aiohttp', 'llguidance', 'xgrammar', 'grpc', 'google.protobuf')\n"
        "bad = [m for m in heavy if m in sys.modules]\n"
        "assert not bad, f'unexpected eager imports: {bad}'\n"
    )
    subprocess.check_call([sys.executable, "-c", code])  # noqa: S603  # fixed python probe
