"""A byte tokenizer with Inkling 2's special tokens, and a chat template laid out like its own.

The template here is written for the tests: it has the structure of the published one (every
message between special tokens, the thinking effort as a system message, no generation prompt,
the ``generation`` tag) but not its text or its input checks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from tokenizer_fakes import FakeTokenizer

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ayaka.tokenizers.ports import DecodeStreamLike

__all__ = ["CHAT_TEMPLATE", "MARKERS", "InklingTokenizer"]

#: The special tokens the parser and the template use; ids follow the 256 bytes.
MARKERS: Final = {
    text: 256 + index
    for index, text in enumerate(
        (
            "<|message_user|>",
            "<|message_model|>",
            "<|message_system|>",
            "<|message_tool|>",
            "<|content_text|>",
            "<|content_thinking|>",
            "<|content_tool_error|>",
            "<|content_invoke_tool_json|>",
            "<|content_invoke_tool_text|>",
            "<|content_xml|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
        )
    )
}
_TABLE = (*(bytes([i]) for i in range(256)), *(text.encode() for text in MARKERS))

CHAT_TEMPLATE: Final = """\
{%- set levels = {"none": 0.0, "low": 0.2, "medium": 0.7, "high": 0.9, "max": 0.99} -%}
{%- set state = namespace(told=false) -%}
{%- macro effort() -%}
<|message_system|><|content_text|>Effort: {{ levels[reasoning_effort | default("high")] }}\
<|end_message|>
{%- endmacro -%}
{%- if tools -%}
<|message_system|>tool_declare<|content_xml|>{{ tools | tojson }}<|end_message|>
{%- endif -%}
{%- for message in messages -%}
{%- if message.role != "system" and not state.told -%}
{%- set state.told = true -%}{{- effort() -}}
{%- endif -%}
{%- if message.role == "assistant" -%}
{%- generation -%}
{%- if message.reasoning_content -%}
<|message_model|><|content_thinking|>{{ message.reasoning_content }}<|end_message|>
{%- endif -%}
{%- if message.content -%}
<|message_model|><|content_text|>{{ message.content }}<|end_message|>
{%- endif -%}
{%- for call in message.tool_calls or [] -%}
<|message_model|>{{ call.function.name }}<|content_invoke_tool_json|>\
{"name":{{ call.function.name | tojson }},"args":{{ call.function.arguments | tojson }}}\
<|end_message|>
{%- endfor -%}
<|content_model_end_sampling|>
{%- endgeneration -%}
{%- else -%}
<|message_{{ message.role }}|>{{ message.name or "" }}<|content_text|>{{ message.content }}\
<|end_message|>
{%- endif -%}
{%- endfor -%}
"""


class InklingTokenizer(FakeTokenizer):
    """Bytes and :data:`MARKERS`; renders a prompt as :data:`CHAT_TEMPLATE` does, without Jinja."""

    chat_template = CHAT_TEMPLATE

    @property
    def eos_token_id(self) -> int | None:
        return MARKERS["<|content_model_end_sampling|>"]

    @property
    def eos_token_ids(self) -> frozenset[int]:
        return frozenset({MARKERS["<|content_model_end_sampling|>"]})

    @property
    def bos_token_id(self) -> int | None:
        return None

    @property
    def all_special_ids(self) -> frozenset[int]:
        return frozenset(MARKERS.values())

    @property
    def all_special_tokens(self) -> tuple[str, ...]:
        return tuple(MARKERS)

    @property
    def vocab_size(self) -> int:
        return len(_TABLE)

    @property
    def max_token_id(self) -> int:
        return len(_TABLE) - 1

    @property
    def valid_token_ids(self) -> frozenset[int]:
        return frozenset(range(len(_TABLE)))

    @property
    def max_chars_per_token(self) -> int:
        return max(map(len, MARKERS))

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        self.encode_calls += 1
        ids: list[int] = []
        start = 0
        while start < len(text):
            marker = next((m for m in MARKERS if text.startswith(m, start)), None)
            ids.extend([MARKERS[marker]] if marker else text[start].encode())
            start += len(marker) if marker else 1
        return ids

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        chat_template: str | None = None,
        **kwargs: Any,
    ) -> str:
        del add_generation_prompt, chat_template
        names = ",".join(str(tool["function"]["name"]) for tool in tools or ())
        head = f"<|message_system|>tool_declare<|content_xml|>{names}<|end_message|>"
        effort = kwargs.get("reasoning_effort", "high")
        parts = [head if names else ""]
        parts.append(f"<|message_system|><|content_text|>Effort: {effort}<|end_message|>")
        for message in messages:
            role = "model" if message["role"] == "assistant" else message["role"]
            if message.get("reasoning_content"):
                parts.append(
                    f"<|message_{role}|><|content_thinking|>{message['reasoning_content']}"
                    "<|end_message|>"
                )
            parts.append(f"<|message_{role}|><|content_text|>{message['content']}<|end_message|>")
        return "".join(parts)

    def decode(
        self,
        ids: Sequence[int] | int,
        *,
        skip_special_tokens: bool = False,
        spaces_between_special_tokens: bool = True,
    ) -> str:
        del spaces_between_special_tokens
        sequence = [ids] if isinstance(ids, int) else list(ids)
        kept = (_TABLE[i] for i in sequence if not (skip_special_tokens and i >= 256))
        return b"".join(kept).decode("utf-8", errors="replace")

    def new_decode_stream(self, *, skip_special_tokens: bool = False) -> DecodeStreamLike | None:
        del skip_special_tokens
        return None

    def get_vocab(self) -> dict[str, int]:
        return {**{str(i): i for i in range(256)}, **MARKERS}

    def get_added_vocab(self) -> dict[str, int]:
        return dict(MARKERS)

    def get_decoded_vocab(self) -> tuple[bytes, ...]:
        return _TABLE

    def token_bytes_table(self) -> tuple[bytes, ...]:
        return _TABLE
