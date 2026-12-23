"""One stream for the prompts of one Completions request.

The engine runs every prompt as a request of its own. :class:`PromptBatch` reads their streams and
puts what they say into one :class:`~ayaka.engine.async_llm.RequestStream`, as if a single request
had ``prompts * choices`` sequences: sequence ``c`` of prompt ``p`` becomes ``p * choices + c``.
Everything after it (the parser of several choices, the event stream with its keepalives and slow
clients, the whole answer) works as for one request with ``n > 1``.

The prompts run at the same time, and the first one that fails ends the answer: a client cannot use
half of a batch.
"""

from __future__ import annotations

import asyncio
from dataclasses import fields, replace
from typing import TYPE_CHECKING, Final

from ayaka.core.errors import ErrorInfo
from ayaka.core.outputs import RequestOutput, Usage
from ayaka.core.types import FinishReason
from ayaka.engine.async_llm import RequestStream

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayaka.core.outputs import TokenLogprob
    from ayaka.core.types import RequestId
    from ayaka.engine.seam import EngineClient

__all__ = ["PromptBatch"]

#: Reasons that end a sequence without an answer.
_FAILED: Final = frozenset({FinishReason.ERROR, FinishReason.TIMEOUT, FinishReason.CANCELLED})


class PromptBatch:
    """Reads the streams of several requests as one; make it on the event loop.

    Args:
        request_id: What the joined stream is called.
        members: The stream of each prompt, in request order.
        choices: Sequences per prompt.

    Attributes:
        stream: The joined stream.
        prompt_logprobs: Each prompt's logprobs, once it reported them.
    """

    def __init__(
        self, request_id: RequestId, members: Sequence[RequestStream], *, choices: int
    ) -> None:
        self.stream = RequestStream(request_id)
        self.prompt_logprobs: list[tuple[TokenLogprob, ...] | None] = [None] * len(members)
        self._members = tuple(members)
        self._choices = choices
        self._running = len(members)
        self._usage = [Usage()] * len(members)
        self._readers = [
            asyncio.create_task(self._read(prompt, member))
            for prompt, member in enumerate(self._members)
        ]

    async def _read(self, prompt: int, member: RequestStream) -> None:
        ended = False
        try:
            async for output in member:
                self.stream.put(self._joined(prompt, output))
                ended = output.finished
        finally:
            if not ended:  # the engine closed it, or reading failed: the answer cannot end well
                self.stream.close()

    def _joined(self, prompt: int, output: RequestOutput) -> RequestOutput:
        """``output`` of one prompt as an output of the whole batch."""
        self._usage[prompt] = output.usage
        if output.prompt_logprobs is not None:
            self.prompt_logprobs[prompt] = output.prompt_logprobs
        error = output.error
        failed = False
        if output.finished:
            self._running -= 1
            failed = any(piece.finish_reason in _FAILED for piece in output.outputs) or (
                error is not None and not output.outputs
            )
            if failed and error is None:
                error = ErrorInfo("engine_error", f"prompt {prompt} of the request failed")
        finished = failed or self._running == 0
        return RequestOutput(
            request_id=self.stream.request_id,
            outputs=tuple(
                replace(piece, index=prompt * self._choices + piece.index)
                for piece in output.outputs
            ),
            finished=finished,
            usage=_total(self._usage) if finished else Usage(),
            error=error if finished else None,
        )

    def release(self, llm: EngineClient | None) -> None:
        """Stop reading, and cancel in the engine every prompt that has not ended."""
        for reader in self._readers:
            reader.cancel()
        for member in self._members:
            if not member.finished and llm is not None:
                llm.abort(member.request_id)


def _total(usages: Sequence[Usage]) -> Usage:
    return Usage(
        **{item.name: sum(getattr(usage, item.name) for usage in usages) for item in fields(Usage)}
    )
