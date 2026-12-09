"""Output processing on a thread of its own, off the engine loop.

Detokenizing and matching stop strings (:class:`~ayaka.engine.output.OutputProcessor`) is host work
the device does not need: while it runs on the engine thread, the next step waits for it. An
:class:`OutputThread` owns the processor and runs it on a worker thread, so the engine thread goes
back to scheduling as soon as it has handed over a step's events. On a GPU the worker mostly runs
while the engine thread waits for the step's tokens, a wait that releases the interpreter lock.

Everything the processor is told goes through one queue, in the order the engine thread said it:
a request is registered before its first event arrives, and a discard follows the registration it
undoes. The worker hands its outputs to a callback.

Two things the processor does reach back into the engine, and both are deferred:

* A stop string, a decoding failure or a failed sibling ends a request in the scheduler. The
  worker queues those aborts and the engine thread applies them at the start of its next cycle
  (:meth:`OutputThread.take_aborts`), so a request whose stop string matched may run a step or two
  longer. The tokens of those steps are never shown: the processor has already ended the sequence
  and ignores its later events, so the text, the token ids and the usage are what they would be
  without the thread.
* An exception in the processor is kept and raised on the engine thread by
  :meth:`OutputThread.raise_if_failed`, which kills the engine as any other loop error does.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from ayaka.core.errors import EngineError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ayaka.core.outputs import RequestOutput
    from ayaka.core.request import TokenizedRequest
    from ayaka.core.types import FinishReason, RequestId
    from ayaka.engine.output import OutputProcessor
    from ayaka.scheduler.request import RequestEvent

__all__ = ["OutputThread"]

#: Seconds :meth:`OutputThread.join` waits for the worker to stop.
_JOIN_SECONDS: Final = 5.0
#: Maximum queued items before :meth:`_put` applies backpressure to the engine thread.
_MAX_QUEUED_ITEMS: Final = 64


@dataclass(frozen=True, slots=True)
class _Register:
    parent: RequestId
    sequences: tuple[TokenizedRequest, ...]
    stream: bool


@dataclass(frozen=True, slots=True)
class _Discard:
    request_id: RequestId


@dataclass(frozen=True, slots=True)
class _Events:
    events: tuple[RequestEvent, ...]


type _Item = _Register | _Discard | _Events


class OutputThread:
    """Runs an :class:`~ayaka.engine.output.OutputProcessor` on a worker thread.

    Args:
        processor: The processor; from now on only the worker calls it. Its aborts are redirected
            to :meth:`take_aborts`.
        deliver: Called on the worker with the outputs of each batch of events that made any.
    """

    def __init__(
        self,
        processor: OutputProcessor,
        deliver: Callable[[list[RequestOutput]], None],
    ) -> None:
        self._processor = processor
        self._deliver = deliver
        self._items: deque[_Item] = deque()
        self._aborts: deque[tuple[RequestId, FinishReason]] = deque()
        self._lock = threading.Condition()
        self._working = False
        self._closed = False
        self._failure: BaseException | None = None
        processor.redirect_abort(self._abort)
        self._thread = threading.Thread(target=self._run, name="ayaka-output", daemon=True)
        self._thread.start()

    # -- the engine thread -----------------------------------------------------------------

    def register(
        self, parent: RequestId, sequences: Sequence[TokenizedRequest], *, stream: bool
    ) -> None:
        """Start tracking a request (``sequences`` are its siblings with ``n > 1``)."""
        self._put(_Register(parent, tuple(sequences), stream))

    def discard(self, request_id: RequestId) -> None:
        """Forget a request that never reached the scheduler, with its siblings."""
        self._put(_Discard(request_id))

    def submit(self, events: Sequence[RequestEvent]) -> None:
        """Hand over a batch of scheduler events, in order."""
        if events:
            self._put(_Events(tuple(events)))

    def take_aborts(self) -> list[tuple[RequestId, FinishReason]]:
        """The scheduler aborts the processor asked for since the last call."""
        with self._lock:
            taken = list(self._aborts)
            self._aborts.clear()
        return taken

    @property
    def busy(self) -> bool:
        """Whether work, an untaken abort, or an unraised failure is still pending."""
        with self._lock:
            return (
                bool(self._items)
                or self._working
                or bool(self._aborts)
                or self._failure is not None
            )

    def wait_idle(self, timeout: float) -> None:
        """Wait up to ``timeout`` seconds for the worker to process what it was handed."""
        with self._lock:
            self._lock.wait_for(
                lambda: (not self._items and not self._working) or self._failure is not None,
                timeout,
            )

    def raise_if_failed(self) -> None:
        """Raise, on the engine thread, the error that stopped the worker.

        Raises:
            EngineError: If the processor raised; the cause is chained.
        """
        with self._lock:
            failure = self._failure
        if failure is not None:
            raise EngineError(f"output processing failed: {failure}") from failure

    def close(self, *, drain: bool = True) -> None:
        """Stop the worker, draining queued items first unless ``drain=False``."""
        with self._lock:
            if not drain:
                self._items.clear()
            self._closed = True
            self._lock.notify_all()
        if self._thread is not threading.current_thread():
            self._thread.join(_JOIN_SECONDS)

    def _put(self, item: _Item) -> None:
        with self._lock:
            self._lock.wait_for(
                lambda: (
                    len(self._items) < _MAX_QUEUED_ITEMS
                    or self._closed
                    or self._failure is not None
                )
            )
            if self._failure is not None:
                raise EngineError(f"output processing failed: {self._failure}") from self._failure
            if self._closed:
                raise EngineError("the output thread is closed")
            self._items.append(item)
            self._lock.notify_all()

    # -- the worker ------------------------------------------------------------------------

    def _abort(self, request_id: RequestId, reason: FinishReason) -> bool:
        with self._lock:
            self._aborts.append((request_id, reason))
            self._lock.notify_all()
        return True

    def _run(self) -> None:
        processor = self._processor
        while True:
            with self._lock:
                self._lock.wait_for(lambda: bool(self._items) or self._closed)
                if not self._items:
                    return
                item = self._items.popleft()
                self._working = True
                self._lock.notify_all()
            try:
                match item:
                    case _Register(parent, sequences, stream):
                        processor.register_family(parent, sequences, stream=stream)
                    case _Discard(request_id):
                        processor.discard(request_id)
                    case _Events(events):
                        outputs = processor.process(events)
                        if outputs:
                            self._deliver(outputs)
            except BaseException as exc:
                with self._lock:
                    self._failure = exc
                    self._working = False
                    self._items.clear()
                    self._lock.notify_all()
                return
            with self._lock:
                self._working = False
                self._lock.notify_all()
