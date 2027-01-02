"""A request as the scheduler tracks it: live state, status and the events it emits.

:class:`Request` is the scheduler's own mutable record of one
:class:`~ayaka.core.request.TokenizedRequest`. Only the scheduler writes it. Nothing outside the
package holds one across a step: a :class:`~ayaka.scheduler.step.StepInput` copies what it needs,
so changing a ``Request`` after ``schedule()`` cannot change a step that is already out.

There are four statuses and a fixed table of moves between them. A move that is not in the table
is a programming error and raises, so a test that records every move proves the state machine.
Whether a request is prefilling or decoding is derived from ``computed``, not a status.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Final

from ayaka.core.errors import EngineError
from ayaka.core.types import FinishReason

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from ayaka.core.errors import ErrorInfo
    from ayaka.core.multimodal import ImageInput, ImageSpan
    from ayaka.core.outputs import TokenLogprob
    from ayaka.core.params import SamplingParams
    from ayaka.core.request import TokenizedRequest
    from ayaka.core.types import RequestId, TokenId

__all__ = ["LEGAL_TRANSITIONS", "Request", "RequestEvent", "RequestStatus"]


class RequestStatus(StrEnum):
    """Where a request is in the scheduler.

    Attributes:
        WAITING: In the queue, holds no KV.
        RUNNING: Holds KV; prefilling or decoding.
        PREEMPTED: Gave its KV back under pressure or step-level out-of-memory recovery
            and waits to resume by recomputing its computed prefix.
        FINISHED: Done; carries a finish reason.
    """

    WAITING = "waiting"
    RUNNING = "running"
    PREEMPTED = "preempted"
    FINISHED = "finished"


#: Every move a request may make; anything else raises.
LEGAL_TRANSITIONS: Final[frozenset[tuple[RequestStatus, RequestStatus]]] = frozenset(
    {
        (RequestStatus.WAITING, RequestStatus.RUNNING),
        (RequestStatus.WAITING, RequestStatus.FINISHED),
        (RequestStatus.RUNNING, RequestStatus.PREEMPTED),
        (RequestStatus.RUNNING, RequestStatus.FINISHED),
        (RequestStatus.PREEMPTED, RequestStatus.RUNNING),
        (RequestStatus.PREEMPTED, RequestStatus.FINISHED),
    }
)


@dataclass(frozen=True, slots=True)
class RequestEvent:
    """What the engine must tell the outside about one request after a scheduler call.

    An event carries the tokens a step added and, on the last event of a request, why it ended.
    Events come out of :meth:`~ayaka.scheduler.scheduler.Scheduler.take_events` in the order they
    happened. A request that is cancelled, times out or is stopped by the engine ends without any
    step, so the engine learns of it only here.

    Attributes:
        request_id: The request.
        token_ids: Tokens emitted since the previous event; may be empty on a bare finish. When a
            stop token ends the request it is the last token here, and ``stop_reason`` is its id.
        finish_reason: ``None`` while the request goes on.
        stop_reason: The stop token id that ended the request, if one did.
        error: Why the request ended with ``ERROR``, ``TIMEOUT``, or ``LENGTH`` because of memory.
        logprobs: Logprobs of ``token_ids`` when the runner supplied them.
        prompt_logprobs: With ``prompt_logprobs``, the logprob of every prompt token after the
            first, once: on the first event after the whole prompt was computed.
        cached_tokens: Prompt tokens whose KV came from the prefix cache; known once the
            request runs, 0 before.
        cache_written_tokens: Prompt tokens this request computed and registered in the prefix
            cache so far, so later requests can read them (whole blocks only).
    """

    request_id: RequestId
    token_ids: tuple[TokenId, ...] = ()
    finish_reason: FinishReason | None = None
    stop_reason: TokenId | None = None
    error: ErrorInfo | None = None
    logprobs: tuple[TokenLogprob, ...] | None = None
    prompt_logprobs: tuple[TokenLogprob, ...] | None = None
    cached_tokens: int = 0
    cache_written_tokens: int = 0
    accepted_prediction_tokens: int = 0
    rejected_prediction_tokens: int = 0

    @property
    def finished(self) -> bool:
        """Whether this is the last event of the request."""
        return self.finish_reason is not None


def _empty_logprobs() -> list[TokenLogprob]:
    return []


@dataclass(slots=True, eq=False, kw_only=True)
class Request:
    """The live state of one request. Only the scheduler changes it.

    Attributes:
        request_id: Identity; never changes.
        prompt: Prompt token ids; never changes.
        params: Sampling parameters; frozen.
        priority: Higher runs first under the ``priority`` policy.
        arrival: Clock reading when the scheduler accepted the request.
        deadline: Absolute clock reading after which the request times out, or ``None``.
        ttft_target: Absolute clock reading by which the caller wants the first token, or
            ``None``. It orders the queue under ``slo_slack`` and ends nothing when it passes.
        prefill_seconds: Estimated prefill time of what the prefix cache did not hold when the
            request was queued; ``None`` when the engine had measured nothing yet.
        output: Tokens emitted so far, the pending one included.
        row: The request's row in the block table and in the batch; ``-1`` until it runs. It is
            kept until the request finishes, so a request keeps its row between steps.
        computed: Tokens whose KV is real and committed.
        pending: The last sampled token: emitted, but not yet run through the model.
        abort_reason: Set by ``abort`` while the request is inside a step; applied at ``update``.
        finish_reason: Set when the request finishes.
        cache_salt: Isolation salt of the prefix cache.
        prefix_cache: Whether the request may reuse and share cached blocks.
        cached_tokens: Prompt tokens whose KV was attached from the prefix cache at admission.
        cache_written_tokens: Prompt tokens this request computed and registered in the prefix
            cache; a block another request registered first is not counted.
        sequence_index: Which output sequence of a parent with ``n > 1`` this request is.
        blocked_on: A sibling whose prompt prefill this request waits for, so it can attach the
            shared prefix instead of computing it again; ``None`` for no wait.
        prompt_logprobs: With ``prompt_logprobs``, the logprobs of the prompt tokens computed so
            far: entry ``i`` is for prompt position ``i + 1``. ``None`` once they were reported.
        passed_over: Under the ``cache_aware`` policy, how often a later request was admitted
            before this one because more of its prompt was cached.
    """

    request_id: RequestId
    prompt: tuple[TokenId, ...]
    params: SamplingParams
    priority: int = 0
    arrival: float = 0.0
    deadline: float | None = None
    ttft_target: float | None = None
    tbt_slo_ms: float | None = None
    prefill_seconds: float | None = None
    output: list[TokenId] = field(default_factory=list[int])
    row: int = -1
    computed: int = 0
    inflight_rows: int = 0
    pending: TokenId | None = None
    abort_reason: FinishReason | None = None
    finish_reason: FinishReason | None = None
    cache_salt: str | None = None
    prefix_cache: bool = True
    cached_tokens: int = 0
    cache_written_tokens: int = 0
    pending_state_restore: bytes | None = None
    accepted_prediction_tokens: int = 0
    rejected_prediction_tokens: int = 0
    sequence_index: int = 0
    blocked_on: RequestId | None = None
    preempted_count: int = 0
    preempted_since: float | None = None
    preempted_seconds: float = 0.0
    resuming: bool = False
    images: tuple[ImageInput, ...] = ()
    image_spans: tuple[ImageSpan, ...] = ()
    prompt_logprobs: list[TokenLogprob] | None = field(default_factory=_empty_logprobs)
    passed_over: int = 0
    _status: RequestStatus = field(default=RequestStatus.WAITING, init=False)

    @classmethod
    def from_tokenized(
        cls,
        request: TokenizedRequest,
        *,
        arrival: float,
        deadline: float | None = None,
        blocked_on: RequestId | None = None,
        waited: float = 0.0,
    ) -> Request:
        """Start tracking a request that passed admission.

        ``deadline`` defaults to the request's own ``timeout_s``, counted like its first-token
        target from when the caller sent it, ``waited`` seconds before ``arrival``.
        """
        sent = arrival - waited
        if deadline is None and request.timeout_s is not None:
            deadline = sent + request.timeout_s
        target = request.ttft_slo_ms
        return cls(
            request_id=request.request_id,
            prompt=request.prompt_token_ids,
            params=request.sampling,
            priority=request.priority,
            arrival=arrival,
            deadline=deadline,
            ttft_target=None if target is None else sent + target / 1000.0,
            tbt_slo_ms=request.tbt_slo_ms,
            cache_salt=_with_image_salt(request.cache_salt, request.images),
            prefix_cache=request.prefix_cache,
            sequence_index=request.sequence_index,
            blocked_on=blocked_on,
            images=request.images,
            image_spans=request.image_spans,
        )

    @property
    def status(self) -> RequestStatus:
        """The current status; change it only through :meth:`move_to`."""
        return self._status

    def record_prompt_logprobs(self, start: int, entries: Sequence[TokenLogprob]) -> None:
        """Keep the logprobs of the prompt tokens after position ``start``, once each.

        A request that is preempted and resumed computes its prompt again; the entries for
        positions it already has are dropped.
        """
        kept = self.prompt_logprobs
        if kept is None:
            return
        for offset, entry in enumerate(entries):
            if start + offset == len(kept):
                kept.append(entry)

    def take_prompt_logprobs(self) -> tuple[TokenLogprob, ...] | None:
        """The prompt logprobs to report now: all of them, once the prompt is computed."""
        if self.params.prompt_logprobs is None or self.prompt_logprobs is None:
            return None
        if self.is_prefilling:
            return None
        entries, self.prompt_logprobs = tuple(self.prompt_logprobs), None
        return entries

    @property
    def prompt_length(self) -> int:
        """Number of prompt tokens."""
        return len(self.prompt)

    @property
    def prefill_target(self) -> int:
        """Total tokens that must hold KV before decoding resumes."""
        return len(self.prompt) + len(self.output) if self.resuming else len(self.prompt)

    @property
    def is_prefilling(self) -> bool:
        """Whether part of the prompt (or recompute prefix) still has no KV."""
        return self.computed < self.prefill_target

    def prefill_tokens(self) -> tuple[TokenId, ...]:
        """Tokens to prefill (prompt only, or prompt plus emitted output when resuming)."""
        return self.prompt + tuple(self.output) if self.resuming else self.prompt

    @property
    def abort_requested(self) -> bool:
        """Whether an abort is waiting for the step that holds this request to end."""
        return self.abort_reason is not None

    def tokens_between(self, start: int, stop: int) -> tuple[TokenId, ...]:
        """Tokens ``start .. stop`` of the prompt followed by the output."""
        prompt = self.prompt
        if stop <= len(prompt):
            return prompt[start:stop]
        tail = tuple(self.output[max(0, start - len(prompt)) : stop - len(prompt)])
        return prompt[start:] + tail if start < len(prompt) else tail

    def move_to(self, status: RequestStatus) -> None:
        """Change the status along a move of :data:`LEGAL_TRANSITIONS`.

        Raises:
            EngineError: If the move is not in the table.
        """
        if (self._status, status) not in LEGAL_TRANSITIONS:
            raise EngineError(
                f"request {self.request_id!r} cannot move from {self._status} to {status}"
            )
        self._status = status

    def tokens_left(self, max_model_len: int | None) -> int:
        """Tokens the request may still emit before its own limits end it; at least 1."""
        limits = [sys.maxsize]
        if self.params.max_tokens is not None:
            limits.append(self.params.max_tokens - len(self.output))
        if max_model_len is not None:
            limits.append(max_model_len - len(self.prompt) - len(self.output))
        return max(1, min(limits))

    def accept(
        self, produced: tuple[TokenId, ...], eos: Collection[TokenId], max_model_len: int | None
    ) -> tuple[tuple[TokenId, ...], FinishReason | None, TokenId | None]:
        """Take the tokens a step produced: cut them at the first stop token and at the limits.

        A stop token ends the request and is kept as its last token. It counts only once at least
        ``min_tokens`` tokens exist before it. ``eos`` is ignored when the request sets
        ``ignore_eos``; ``stop_token_ids`` never is. The kept tokens become the output and the last
        one becomes ``pending``.

        Args:
            produced: Tokens the runner emitted for this request, at least one.
            eos: End-of-sequence ids of the model.
            max_model_len: The model context, or ``None``.

        Returns:
            ``(kept tokens, finish reason or None, stop token or None)``.
        """
        params = self.params
        left = self.tokens_left(max_model_len)
        stops = params.stop_token_ids if params.ignore_eos else params.stop_token_ids | set(eos)
        kept: list[TokenId] = []
        reason: FinishReason | None = None
        stop: TokenId | None = None
        for token in produced:
            kept.append(token)
            if token in stops and len(self.output) + len(kept) > params.min_tokens:
                reason, stop = FinishReason.STOP, token
                break
            if len(kept) == left:
                reason = FinishReason.LENGTH
                break
        self.output.extend(kept)
        self.pending = kept[-1]
        return tuple(kept), reason, stop


def _with_image_salt(cache_salt: str | None, images: tuple[ImageInput, ...]) -> str | None:
    if not images:
        return cache_salt
    digest = hashlib.sha256()
    if cache_salt is not None:
        digest.update(cache_salt.encode("utf-8"))
    digest.update(b"\x00")
    for image in images:
        digest.update(hashlib.sha256(image.data).digest())
    return f"img:{digest.hexdigest()}"
