"""The asynchronous face of the engine: many callers on an event loop, one engine thread.

::

    llm = AsyncLLM(build_engine(config))
    llm.start()                                    # inside a running event loop
    stream = await llm.add(request)                # admission errors are raised here
    async for output in stream:                    # one fragment per step, the last has finished
        ...

:class:`EngineCore` is not thread safe and is driven from exactly one thread. :class:`AsyncLLM`
owns that thread. Callers on the event loop never touch the engine: they send commands (add,
abort, stop) through a queue. With ``output_thread=True``, outputs are made on a third thread
(:meth:`EngineCore.start_output_thread`): the engine thread hands each step's events over and goes
back to scheduling, and the output thread detokenizes them and hands the outputs to the loop in one
batch per step. A request is validated and tokenized on a worker thread
(:meth:`EngineCore.prepare`) before its add command is sent, so the engine thread only queues it
and the time between two steps does not grow with the length of a prompt that arrives. Each
request reads its outputs from its own :class:`RequestStream`.
:class:`AsyncLLM` implements :class:`~ayaka.engine.seam.EngineClient`, the only face of the engine
the server uses; the guarantees of that contract are kept here.

The engine never waits for a caller. A stream holds at most ``max_pending`` undelivered outputs;
when a caller falls behind, the outputs after those are kept as a list and merged into one when
it is read, so a slow reader costs memory and time in proportion to its own text, never a stalled
step. Deciding that a
reader is too slow, and cancelling it, belongs to whoever writes to the client.

Failure and life cycle:

* An admission error (``InvalidRequestError``, ``UnsupportedFeatureError``, ``OverloadedError``)
  is raised from :meth:`AsyncLLM.add`; the request never existed.
* A request that ends in error ends its stream with an output that carries the error.
* If the engine dies, every open stream ends with an ``engine_dead`` error output, and every later
  call raises :class:`~ayaka.core.errors.EngineDeadError`.
* Every admitted request ends with exactly one output whose ``finished`` is true:
  :meth:`RequestStream.put` refuses what comes after it.
* :meth:`AsyncLLM.abort` cancels at the next step boundary and closes the stream at once: the
  caller gets nothing more for that request, not even the cancelled output.
  :meth:`AsyncLLM.abort_all` cancels every request and the streams end with
  ``FinishReason.CANCELLED``.
* :meth:`AsyncLLM.shutdown` stops admission, lets running requests finish within a timeout,
  cancels the rest at a step boundary, then stops the thread and the engine.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, replace
from queue import Empty, SimpleQueue
from typing import TYPE_CHECKING, Final, Self

from prometheus_client import CollectorRegistry, Histogram

from ayaka.core.errors import EngineDeadError, EngineError, ErrorInfo
from ayaka.core.outputs import CompletionOutput, RequestOutput, TokenLogprob
from ayaka.core.types import FinishReason
from ayaka.engine.seam import EngineHealth, EngineState

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable

    from ayaka.configs.engine import EngineConfig
    from ayaka.core.request import GenerateRequest, TokenizedRequest
    from ayaka.core.types import RequestId
    from ayaka.engine.core import EngineCore
    from ayaka.engine.seam import EngineInfo
    from ayaka.tokenizers.contracts import LoadedTokenizer

__all__ = ["AsyncLLM", "RequestStream", "merge_outputs"]

_LOG = logging.getLogger("ayaka.engine.async")

#: Seconds a thread may keep the interpreter while the engine's waits for it. With Python's own 5 ms
#: the engine comes back from the device and then stands still that long, in the middle of every
#: running answer, whenever the event loop or a tokenizer thread is at work.
_SWITCH_SECONDS = 0.0005

#: Undelivered outputs a stream keeps before it merges new ones into the newest.
DEFAULT_MAX_PENDING: Final = 64


def merge_outputs(first: RequestOutput, *more: RequestOutput) -> RequestOutput:
    """One streaming fragment that says what ``first`` then each of ``more`` said, in order.

    The text and token ids of each sequence are concatenated, sequence by sequence (a request
    with ``n > 1`` has fragments of several); a sequence's finish reason comes from its newest
    fragment, and everything that describes the end of the request (finished, usage, metrics,
    error) comes from the last output. The pieces are joined once, so merging ``k`` fragments
    costs time in proportion to their total length, not ``k`` times it.
    """
    if not more:
        return first
    prompt_token_ids = next(
        (
            output.prompt_token_ids
            for output in (first, *more)
            if output.prompt_token_ids is not None
        ),
        None,
    )
    prompt_logprobs = next(
        (output.prompt_logprobs for output in (first, *more) if output.prompt_logprobs is not None),
        None,
    )
    newest: dict[int, CompletionOutput] = {}
    token_ids: dict[int, list[int]] = {}
    texts: dict[int, list[str]] = {}
    logprobs: dict[int, list[TokenLogprob]] = {}
    token_ids_logprobs: dict[int, list[TokenLogprob]] = {}
    for output in (first, *more):
        for piece in output.outputs:
            index = piece.index
            newest[index] = piece
            token_ids.setdefault(index, []).extend(piece.token_ids)
            texts.setdefault(index, []).append(piece.text)
            if piece.logprobs:
                logprobs.setdefault(index, []).extend(piece.logprobs)
            if piece.token_ids_logprobs:
                token_ids_logprobs.setdefault(index, []).extend(piece.token_ids_logprobs)
    if not newest:
        return replace(
            more[-1],
            prompt_token_ids=prompt_token_ids,
            outputs=(CompletionOutput(index=0),),
            prompt_logprobs=prompt_logprobs,
        )
    return replace(
        more[-1],
        prompt_token_ids=prompt_token_ids,
        prompt_logprobs=prompt_logprobs,
        outputs=tuple(
            replace(
                newest[index],
                token_ids=tuple(token_ids[index]),
                text="".join(texts[index]),
                logprobs=tuple(logprobs[index]) if index in logprobs else None,
                token_ids_logprobs=(
                    tuple(token_ids_logprobs[index]) if index in token_ids_logprobs else None
                ),
            )
            for index in sorted(newest)
        ),
    )


class RequestStream:
    """The outputs of one request, in order, as an asynchronous iterator.

    Made by :meth:`AsyncLLM.add`. Iteration ends after the output whose ``finished`` is true.
    Only the event loop thread touches a stream.

    Args:
        request_id: The request this stream belongs to.
        max_pending: Undelivered outputs kept before new ones are merged into the newest.
    """

    def __init__(self, request_id: RequestId, *, max_pending: int = DEFAULT_MAX_PENDING) -> None:
        if max_pending < 1:
            raise ValueError("max_pending must be >= 1")
        self.request_id = request_id
        self._max_pending = max_pending
        self._pending: deque[RequestOutput] = deque()
        # The newest output and what arrived after it while the queue was full, in order: one
        # output in waiting, merged when it is read.
        self._overflow: list[RequestOutput] = []
        self._ready = asyncio.Event()
        self._finished = False
        self._closed = False
        self._delivered_final = False
        self.merged = 0
        """How many outputs were merged into another because the reader fell behind."""

    @property
    def finished(self) -> bool:
        """Whether the final output has arrived (it may not have been read yet)."""
        return self._finished

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` ended the stream without a final output."""
        return self._closed

    @property
    def pending(self) -> int:
        """Outputs waiting to be read (what overflowed counts as the one it will be merged into)."""
        return len(self._pending) + (1 if self._overflow else 0)

    def put(self, output: RequestOutput) -> None:
        """Queue an output; merge it into the newest one when the stream is full.

        The merge is deferred: the pieces are kept in a list and joined once, when read. Nothing
        is queued after the final output or after :meth:`close`.
        """
        if self._finished or self._closed:
            return
        if self._overflow:
            self._overflow.append(output)
            self.merged += 1
        elif len(self._pending) >= self._max_pending:
            self._overflow = [self._pending.pop(), output]
            self.merged += 1
        else:
            self._pending.append(output)
        self._finished = output.finished
        self._ready.set()

    def close(self) -> None:
        """End the stream with no final output: what is waiting is dropped, nothing more arrives."""
        self._closed = True
        self._pending.clear()
        self._overflow.clear()
        self._ready.set()

    def wake(self) -> None:
        """Make :meth:`wait` return without an output, so the reader can check on something else.

        The writer to the client uses it to send a keepalive or to give up on a slow client.
        """
        self._ready.set()

    def get_nowait(self) -> RequestOutput | None:
        """The next output if one is waiting; ``None`` otherwise."""
        if not self._pending:
            if not self._overflow:
                return None
            self._pending.append(merge_outputs(*self._overflow))
            self._overflow.clear()
        output = self._pending.popleft()
        if not self._pending and not self._overflow:
            self._ready.clear()
        if output.finished:
            self._delivered_final = True
        return output

    def drain_nowait(self) -> RequestOutput | None:
        """Every waiting output merged into one; ``None`` if nothing is waiting."""
        if not self._pending and not self._overflow:
            return None
        waiting = [*self._pending, *self._overflow]
        self._pending.clear()
        self._overflow.clear()
        self._ready.clear()
        output = merge_outputs(*waiting)
        if output.finished:
            self._delivered_final = True
        return output

    async def wait(self) -> None:
        """Return once an output is waiting, after :meth:`wake`, or once :meth:`close` ran."""
        if self._closed:
            return
        await self._ready.wait()
        if not self._closed and not self._pending and not self._overflow:
            self._ready.clear()  # a wake is used up; it is not an output

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> RequestOutput:
        if self._delivered_final or self._closed:
            raise StopAsyncIteration
        while not self._pending and not self._overflow:
            self._ready.clear()  # a wake with nothing waiting is not an output
            await self._ready.wait()
            if self._closed:
                raise StopAsyncIteration
        output = self.get_nowait()
        assert output is not None  # noqa: S101  # the loop above waited for one
        return output


@dataclass(frozen=True, slots=True)
class _Add:
    request: TokenizedRequest
    future: Future[None]
    sent: float


@dataclass(frozen=True, slots=True)
class _Abort:
    request_id: RequestId


@dataclass(frozen=True, slots=True)
class _AbortAll:
    pass


@dataclass(frozen=True, slots=True)
class _Stop:
    pass


type _Command = _Add | _Abort | _AbortAll | _Stop


class AsyncLLM:
    """Runs an engine on its own thread and serves it to coroutines.

    While it runs, Python switches between threads after half a millisecond instead of five
    (``sys.setswitchinterval``, which is one setting for the whole process).

    Args:
        engine: A built engine; this object owns it from now on and shuts it down.
        max_pending: Undelivered outputs each stream keeps before merging (see
            :class:`RequestStream`).
        output_thread: Make outputs on a thread of their own, so detokenizing does not delay the
            next step; opt-in (``False`` by default) until L4/A100 before/after measurements
            clear the default gate (#156).
    """

    def __init__(
        self,
        engine: EngineCore,
        *,
        max_pending: int = DEFAULT_MAX_PENDING,
        registry: CollectorRegistry | None = None,
        output_thread: bool = False,
    ) -> None:
        self._engine = engine
        self._use_output_thread = output_thread
        self._max_pending = max_pending
        self.registry = registry if registry is not None else CollectorRegistry()
        self._step_gap = Histogram(
            "ayaka_engine_step_gap_seconds",
            "Seconds between the end of one engine step and the start of the next",
            buckets=(
                0.00005,
                0.0001,
                0.00025,
                0.0005,
                0.001,
                0.0025,
                0.005,
                0.01,
                0.025,
                0.05,
                0.1,
                0.25,
                0.5,
                1.0,
            ),
            registry=self.registry,
        )
        self._commands: SimpleQueue[_Command] = SimpleQueue()
        self._wake = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._idle_lock = threading.Lock()
        self._streams: dict[RequestId, RequestStream] = {}
        # Admitted, not yet finished: added by the engine thread, removed by the thread that
        # makes the outputs (the engine thread, or the output thread).
        self._admitted: set[RequestId] = set()
        self._admitted_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._accepting = True
        self._switch_seconds = sys.getswitchinterval()  # what :meth:`shutdown` goes back to
        self._dead: EngineDeadError | None = None
        self._stopped = threading.Event()
        self._progress_at = time.monotonic()  # written by the engine thread only
        self._busy_since = self._progress_at  # written under _idle_lock when work ends an idle

    @classmethod
    def from_config(
        cls,
        config: EngineConfig,
        *,
        tokenizer: LoadedTokenizer | None = None,
        registry: CollectorRegistry | None = None,
    ) -> AsyncLLM:
        """Build an engine and wrap it; this blocks for as long as the build takes.

        Raises:
            ModelLoadError, ConfigError, CapabilityError, CapacityError: As ``build_engine``.
        """
        from ayaka.engine.build import build_engine

        return cls(build_engine(config, tokenizer=tokenizer), registry=registry)

    # -- state -----------------------------------------------------------------------------

    @property
    def engine(self) -> EngineCore:
        """The engine; read-only use only, since its thread owns it."""
        return self._engine

    @property
    def info(self) -> EngineInfo:
        """What the loaded engine allows, reflecting live KV capacity and CUDA graph state."""
        return self._engine.info

    def health(self) -> EngineHealth:
        """Where the engine is in its life, whether it has work and when it last made progress.

        Work that arrives while the engine is idle counts as progress, so the time between its
        arrival and the engine thread waking up is never read as a stuck step.
        """
        if self._dead is not None:
            state = EngineState.DEAD
        elif self._thread is not None and self._thread.is_alive() and self._accepting:
            state = EngineState.RUNNING
        else:
            state = EngineState.STOPPED
        busy = not self._idle.is_set()
        return EngineHealth(state, max(self._progress_at, self._busy_since), busy)

    @property
    def num_streams(self) -> int:
        """Requests whose stream is still open."""
        return len(self._streams)

    # -- life cycle ------------------------------------------------------------------------

    def start(self) -> None:
        """Start the engine thread, bound to the running event loop.

        Raises:
            RuntimeError: If no event loop is running or the thread was already started.
        """
        if self._thread is not None:
            raise RuntimeError("the engine thread was already started")
        self._loop = asyncio.get_running_loop()
        self._switch_seconds = sys.getswitchinterval()
        sys.setswitchinterval(min(self._switch_seconds, _SWITCH_SECONDS))
        if self._use_output_thread:
            self._engine.start_output_thread(self._outputs_made)
        self._thread = threading.Thread(target=self._run, name="ayaka-engine", daemon=True)
        self._thread.start()

    async def drain(self, within: float | None = None) -> bool:
        """Wait until the engine has no unfinished request.

        Args:
            within: Seconds to wait at most; ``None`` waits as long as it takes.

        Returns:
            ``True`` if the engine became idle, ``False`` on timeout.
        """
        if self._dead is not None or self._thread is None:
            return True
        return await asyncio.to_thread(self._idle.wait, within)

    async def shutdown(self, grace: float = 0.0) -> None:
        """Stop admission, finish or cancel the requests in flight and stop the engine.

        Requests still running after ``grace`` seconds are cancelled at the next step
        boundary, so their streams end with ``FinishReason.CANCELLED``. Safe to call twice.

        Args:
            grace: Seconds the running requests get to finish on their own.
        """
        self._accepting = False
        thread = self._thread
        if thread is None:
            self._engine.shutdown()
            return
        if grace > 0:
            await self.drain(grace)
        self.abort_all()
        await self.drain()
        self._send(_Stop())
        await asyncio.to_thread(thread.join)
        sys.setswitchinterval(self._switch_seconds)

    # -- requests --------------------------------------------------------------------------

    async def add(self, request: GenerateRequest) -> RequestStream:
        """Admit a request and return the stream of its outputs.

        Raises:
            UnsupportedFeatureError, InvalidRequestError, OverloadedError: As
                ``EngineCore.add_request``; the request never ran.
            EngineDeadError: If the engine died.
            EngineError: If the engine is shutting down or was not started.
        """
        self._require_accepting()
        request_id = request.request_id
        if request_id in self._streams:
            raise EngineError(f"request {request_id!r} is already running")
        stream = RequestStream(request_id, max_pending=self._max_pending)
        self._streams[request_id] = stream
        sent = time.monotonic()
        try:
            prepared = await asyncio.to_thread(self._engine.prepare, request)
            # Shutdown may have begun while the request was prepared: checked again, in the same
            # turn of the loop as the send, so the add never lands after the stop command.
            self._require_accepting()
        except BaseException:
            self._streams.pop(request_id, None)
            raise
        future: Future[None] = Future()
        with self._idle_lock:
            if self._idle.is_set():
                self._busy_since = time.monotonic()
            self._idle.clear()
            self._send(_Add(prepared, future, sent))
        try:
            await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            # The caller left while the engine was admitting: whatever happened, end it.
            self.abort(request_id)
            raise
        except BaseException:
            self._streams.pop(request_id, None)
            raise
        return stream

    async def generate(self, request: GenerateRequest) -> AsyncGenerator[RequestOutput]:
        """Admit a request and yield its outputs; leaving early cancels it.

        Raises:
            As :meth:`add`.
        """
        stream = await self.add(request)
        try:
            async for output in stream:
                yield output
        finally:
            if not stream.finished:
                self.abort(request.request_id)

    def abort(self, request_id: RequestId) -> None:
        """Cancel a request at the next step boundary and close its stream now.

        The caller gets nothing more for the request: what was waiting in the stream is dropped
        and the cancelled output the engine makes later is discarded. Unknown or finished
        requests are ignored. Call from the event loop thread, by whoever reads the stream.
        """
        stream = self._streams.pop(request_id, None)
        if stream is not None:
            stream.close()
        if self._dead is None and self._thread is not None:
            self._send(_Abort(request_id))

    def abort_all(self) -> None:
        """Cancel every admitted request at the next step boundary; their streams end CANCELLED."""
        if self._dead is None and self._thread is not None:
            self._send(_AbortAll())

    # -- the event loop side ---------------------------------------------------------------

    def _require_accepting(self) -> None:
        if self._dead is not None:
            raise self._dead
        if self._thread is None:
            raise EngineError("the engine thread was not started")
        if not self._accepting or not self._thread.is_alive():
            raise EngineError("the engine is shutting down")

    def _send(self, command: _Command) -> None:
        self._commands.put(command)
        self._wake.set()

    def _outputs_made(self, outputs: list[RequestOutput]) -> None:
        """Send outputs to the loop (on the thread that made them)."""
        with self._admitted_lock:
            for output in outputs:
                if output.finished:
                    self._admitted.discard(output.request_id)
        self._post(self._deliver, outputs)

    def _deliver(self, outputs: list[RequestOutput]) -> None:
        """Hand the outputs of a step to their streams (on the loop thread)."""
        for output in outputs:
            stream = self._streams.get(output.request_id)
            if stream is None:
                continue
            stream.put(output)
            if output.finished:
                del self._streams[output.request_id]

    def _fail_streams(self, error: EngineDeadError) -> None:
        """End every open stream with the engine's death (on the loop thread)."""
        info = ErrorInfo(error.code, error.message)
        for request_id, stream in tuple(self._streams.items()):
            stream.put(
                RequestOutput(
                    request_id=request_id,
                    outputs=(CompletionOutput(index=0, finish_reason=FinishReason.ERROR),),
                    finished=True,
                    error=info,
                )
            )
        self._streams.clear()

    def _post(self, callback: Callable[..., object], *args: object) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):  # the loop closed between the check and the call
            loop.call_soon_threadsafe(callback, *args)

    # -- the engine thread -----------------------------------------------------------------

    def _run(self) -> None:
        engine = self._engine
        stopping = False
        last_step_end: float | None = None
        try:
            while True:
                stopping = self._execute_commands() or stopping
                if stopping and not engine.has_unfinished:
                    break
                if engine.has_unfinished:
                    began = time.monotonic()
                    outputs = engine.step()
                    now = time.monotonic()
                    self._progress_at = now
                    if engine.ran_step:
                        if last_step_end is not None:
                            self._step_gap.observe(max(0.0, began - last_step_end))
                        last_step_end = now
                    # A cycle that only waited for the output thread is not a step; it does not
                    # end the run of steps either.
                    if outputs:
                        self._outputs_made(outputs)
                    continue
                last_step_end = None
                with self._idle_lock:
                    if self._commands.empty():
                        self._idle.set()
                self._progress_at = time.monotonic()
                self._wake.wait()
                self._wake.clear()
        except BaseException as exc:
            dead = exc if isinstance(exc, EngineDeadError) else None
            if dead is None:
                _LOG.exception("the engine thread stopped on an unexpected error")
                dead = EngineDeadError(f"the engine thread stopped: {exc}")
            self._dead = dead
            self._post(self._fail_streams, dead)
            self._refuse_pending(dead)
        finally:
            self._idle.set()
            with contextlib.suppress(Exception):
                engine.shutdown()
            self._stopped.set()

    def _execute_commands(self) -> bool:
        """Run every queued command; return whether a stop was requested."""
        engine = self._engine
        stop = False
        while True:
            try:
                command = self._commands.get_nowait()
            except Empty:
                return stop
            match command:
                case _Add(request, future, sent):
                    if not future.set_running_or_notify_cancel():
                        continue
                    try:
                        engine.admit(request, stream=True, waited=time.monotonic() - sent)
                    except EngineDeadError:
                        future.set_exception(EngineDeadError("the engine died"))
                        raise
                    except Exception as exc:
                        future.set_exception(exc)
                    else:
                        with self._admitted_lock:
                            self._admitted.add(request.request_id)
                        future.set_result(None)
                case _Abort(request_id):
                    engine.abort(request_id)
                case _AbortAll():
                    with self._admitted_lock:
                        admitted = tuple(self._admitted)
                    for request_id in admitted:
                        engine.abort(request_id)
                case _Stop():
                    stop = True

    def _refuse_pending(self, error: EngineDeadError) -> None:
        """Fail the admissions still queued when the engine died."""
        while True:
            try:
                command = self._commands.get_nowait()
            except Empty:
                return
            if isinstance(command, _Add) and command.future.set_running_or_notify_cancel():
                command.future.set_exception(error)
