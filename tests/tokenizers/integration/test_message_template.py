"""A template and a vocabulary laid out like Inkling 2's, through the real Hugging Face classes."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

import pytest

from ayaka.configs.tokenizer import DetokenizeParams
from ayaka.entrypoints.conversation import ConversationBuilder, ToolCall, ToolSpec
from ayaka.entrypoints.render.reasoning import ReasoningEffort, ThinkingRequest
from ayaka.entrypoints.render.selection import PromptRenderer, RenderRequest
from ayaka.tokenizers.decoding.incremental import IncrementalDetokenizer
from ayaka.tokenizers.factory import DefaultTokenizerFactory
from ayaka.tokenizers.service import TokenizerService
from inkling_tokenizer import CHAT_TEMPLATE, MARKERS
from real_tokenizers import CORPUS, hf_config

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def service(tmp_path_factory: pytest.TempPathFactory) -> TokenizerService:
    tokenizers: Any = import_module("tokenizers")
    transformers: Any = import_module("transformers")
    trained = tokenizers.Tokenizer(tokenizers.models.BPE())
    trained.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    trained.decoder = tokenizers.decoders.ByteLevel()
    trainer = tokenizers.trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=["<|endoftext|>", *MARKERS],
        initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet(),
    )
    trained.train_from_iterator([CORPUS * 5] * 20, trainer)
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=trained,
        eos_token="<|content_model_end_sampling|>",
        pad_token="<|endoftext|>",
    )
    fast.chat_template = CHAT_TEMPLATE
    directory: Path = tmp_path_factory.mktemp("messages")
    fast.save_pretrained(directory)
    config = hf_config(directory)
    loaded = DefaultTokenizerFactory.from_config(config)
    return TokenizerService(config, max_model_len=4096, model_vocab_size=400, loaded=loaded)


def _render(service: TokenizerService, effort: ReasoningEffort | None) -> str:
    builder = ConversationBuilder()
    builder.system("Be brief.")
    builder.tool(ToolSpec("weather", None, {"type": "object"}))
    builder.user("hi")
    builder.assistant("", reasoning="look")
    builder.tool_call(ToolCall("c1", "weather", {"city": "Huế"}))
    builder.tool_result("c1", "hot")
    chat = PromptRenderer(service, model_name="m").render(
        RenderRequest(builder.build(), thinking=ThinkingRequest(effort=effort))
    )
    return chat.prompt_text


def test_a_conversation_renders_as_messages(service: TokenizerService) -> None:
    """The ``generation`` tag is understood, and earlier reasoning and calls stay in the prompt."""
    text = _render(service, None)

    assert text.startswith("<|message_system|>tool_declare<|content_xml|>[")
    assert "<|message_system|><|content_text|>Be brief.<|end_message|>" in text
    assert "<|message_model|><|content_thinking|>look<|end_message|>" in text
    assert '<|content_invoke_tool_json|>{"name":"weather","args":{"city": "Huế"}}' in text
    assert text.endswith("<|content_text|>hot<|end_message|>")  # no generation prompt


@pytest.mark.parametrize(
    ("effort", "level"),
    [(None, "0.9"), (ReasoningEffort.NONE, "0.0"), (ReasoningEffort.LOW, "0.2")],
)
def test_the_effort_reaches_the_template(
    service: TokenizerService, effort: ReasoningEffort | None, level: str
) -> None:
    assert f"Effort: {level}<|end_message|>" in _render(service, effort)


def test_special_tokens_stay_in_the_text_only_on_request(service: TokenizerService) -> None:
    tokenizer = service.tokenizer
    assert tokenizer is not None
    text = "<|message_model|><|content_text|>hello wörld 🌊<|end_message|>"
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert set(MARKERS) <= set(tokenizer.all_special_tokens)

    def decoded(*, skip: bool) -> str:
        stream = IncrementalDetokenizer.create(
            tokenizer, DetokenizeParams(skip_special_tokens=skip)
        )
        return "".join(stream.update([token]).delta for token in ids) + stream.finish().delta

    assert decoded(skip=False) == text
    assert decoded(skip=True) == "hello wörld 🌊"
