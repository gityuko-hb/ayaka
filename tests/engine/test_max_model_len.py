"""``EngineConfig.max_model_len``: a context shorter than the model's, in every layer reading it."""

from __future__ import annotations

import dataclasses

import pytest

from ayaka.configs.engine import EngineConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.core.errors import ConfigError, ContextLengthError, InvalidRequestError

pytest.importorskip("torch")

from ayaka.core.params import SamplingParams
from ayaka.engine.build import build_engine, plan_engine
from ayaka.engine.llm import LLM
from tiny_model import (  # needs the importorskip above
    MAX_POSITIONS,
    TinyCheckpoint,
    tiny_engine_config,
    tiny_tokenizer,
    write_tiny_gpt2,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> TinyCheckpoint:
    return write_tiny_gpt2(tmp_path_factory.mktemp("tiny-gpt2"))


def _config(checkpoint: TinyCheckpoint, max_model_len: int | None) -> EngineConfig:
    return dataclasses.replace(
        tiny_engine_config(checkpoint.directory), max_model_len=max_model_len
    )


@pytest.mark.parametrize("value", [0, -1])
def test_a_length_below_one_is_refused(value: int) -> None:
    with pytest.raises(ValueError, match="max_model_len"):
        EngineConfig(source=ModelSourceConfig("m"), max_model_len=value)


def test_the_engine_serves_the_shorter_context(checkpoint: TinyCheckpoint) -> None:
    core = build_engine(_config(checkpoint, 48), tokenizer=tiny_tokenizer())
    try:
        assert core.info.max_model_len == 48
        assert core.info.max_context_tokens <= 48
    finally:
        core.shutdown()


def test_the_plan_sizes_one_request_for_the_shorter_context(checkpoint: TinyCheckpoint) -> None:
    full = plan_engine(_config(checkpoint, None))
    short = plan_engine(_config(checkpoint, 32))

    assert (full.context, short.context) == (MAX_POSITIONS, 32)
    assert short.max_blocks_per_request < full.max_blocks_per_request
    assert short.max_context_tokens <= 32


def test_a_length_above_the_models_is_refused(checkpoint: TinyCheckpoint) -> None:
    with pytest.raises(ConfigError, match="MAX_MODEL_LEN_EXCEEDS_CONTEXT"):
        plan_engine(_config(checkpoint, MAX_POSITIONS + 1))


def test_a_prompt_beyond_the_shorter_context_is_refused(checkpoint: TinyCheckpoint) -> None:
    with (
        LLM(build_engine(_config(checkpoint, 24), tokenizer=tiny_tokenizer())) as llm,
        pytest.raises((ContextLengthError, InvalidRequestError)),
    ):
        llm.generate("x" * 40, SamplingParams(max_tokens=2, temperature=0))
