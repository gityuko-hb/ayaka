"""The engine loop: one thread, one step at a time, from requests in to outputs out.

:class:`EngineCore` owns the scheduler, the model runner, the KV cache manager and the two
processors, and runs the loop the scheduler and the runner were designed around::

    lookahead = runner.plan_lookahead()
    step = scheduler.schedule(lookahead)          # None: nothing to do
    output = runner.execute(step)
    scheduler.update(output)
    outputs = output_processor.process(scheduler.take_events())

It is not thread safe and takes no locks: the caller that owns the engine calls it from one thread.
:class:`~ayaka.engine.llm.LLM` is the synchronous caller; an asynchronous one would put a queue in
front of it. The one exception is :meth:`EngineCore.prepare`, which validates and tokenizes a
request without touching engine state and may run on any thread, so that work whose cost grows with
the prompt stays off the thread that runs the steps; :meth:`EngineCore.admit` then queues the result
on the engine's own thread.

A request with ``n > 1`` is tokenized once and queued as ``n`` sibling requests, ``<id>:0`` to
``<id>:<n-1>``, that share the prompt, the seed and every other parameter and differ only in their
sequence index, which picks an independent random stream. With the prefix cache the siblings wait
for the first one to prefill the prompt and then attach it. The outputs carry the parent id, and
aborting the parent aborts every sibling.

After every step the scheduler's counts and the time the runner took go to the stat loggers, when
the engine has them; an idle cycle records nothing.

The runner's penalty counts follow the requests: a request that uses a penalty gets its counts
when it is queued, every token it emits is counted before the next step, and the counts are
dropped when it ends.

Failure follows two rules. A request that fails, by a backend error in its step, a deadline or a
decoding problem, ends with an error in its own output and the engine goes on, as long as the KV
bookkeeping still passes its integrity check. Anything else, an exception nobody planned for or a
broken cache, makes the engine dead: it raises :class:`~ayaka.core.errors.EngineDeadError` from the
call that found out and from every call after it, rather than keep running on state it cannot check.
"""

from __future__ import annotations

import contextlib
import gc
import threading
import time
from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final

from ayaka.core.errors import EngineDeadError, EngineError, InvalidRequestError
from ayaka.core.params import SamplingParams
from ayaka.core.request import TokenizedRequest
from ayaka.core.types import FinishReason, ForwardMode, RequestId
from ayaka.engine.output_thread import OutputThread
from ayaka.engine.seam import EngineInfo
from ayaka.metrics.stats import IterationStats
from ayaka.sampling.rng import resolve_seed
from ayaka.scheduler.slo_admission import PrefillWork

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ayaka.configs.model import ModelConfig
    from ayaka.core.outputs import RequestOutput
    from ayaka.core.request import GenerateRequest
    from ayaka.core.types import TokenId
    from ayaka.engine.input import InputProcessor
    from ayaka.engine.output import OutputProcessor
    from ayaka.engine.profile import StartupReport
    from ayaka.engine.recorder import SessionRecorder
    from ayaka.execution.async_overlap import PendingStep
    from ayaka.execution.pipeline import LaunchedStep
    from ayaka.execution.runner import ModelRunner
    from ayaka.kvcache.manager import KVCacheManager
    from ayaka.memory.budget import BudgetPlan
    from ayaka.metrics.manager import StatLoggerManager
    from ayaka.scheduler.native import NativeScheduler
    from ayaka.scheduler.scheduler import Scheduler
    from ayaka.scheduler.stats import SchedulerStats
    from ayaka.scheduler.step import StepInput, StepOutput
    from ayaka.tokenizers.contracts import ChatMessage
    from ayaka.tokenizers.service import TokenizerService

__all__ = ["EngineCore"]

#: Seconds an idle cycle waits for the output thread before the loop looks at its commands again.
_OUTPUT_WAIT_SECONDS: Final = 0.05


class EngineCore:
    """Admits requests, runs steps and reports outputs.

    ``build_engine`` makes one; the arguments are the parts it wired together.

    Args:
        scheduler: Decides each step.
        runner: Executes each step on the model.
        kv: The cache manager the scheduler uses; checked after a step fails.
        input_processor: Validates and tokenizes requests.
        output_processor: Detokenizes and applies the stop rules.
        tokenizer: The tokenizer service, closed by :meth:`shutdown`.
        model_config: The architecture of the loaded model.
        plan: The memory plan the cache was sized from.
        startup: What the start-up run measured and reserved on a GPU; ``None`` on the CPU.
        stats: The stat loggers each step is recorded to, or ``None``.
        recorder: Writes every finished request as token ids (``--record``), or ``None``; it is
            closed by :meth:`shutdown`.
        clock: A monotonic clock in seconds, for the step time.
    """

    def __init__(
        self,
        *,
        scheduler: Scheduler | NativeScheduler,
        runner: ModelRunner,
        kv: KVCacheManager,
        input_processor: InputProcessor,
        output_processor: OutputProcessor,
        tokenizer: TokenizerService,
        model_config: ModelConfig,
        plan: BudgetPlan,
        startup: StartupReport | None = None,
        stats: StatLoggerManager | None = None,
        recorder: SessionRecorder | None = None,
        async_scheduling: bool = False,
        clock: Callable[[], float] = time.perf_counter,
        device: str = "",
        dtype: str = "",
        backends: tuple[str, ...] = (),
        cuda_graph: bool = False,
        metric_collectors: tuple[tuple[Any, Any], ...] = (),
    ) -> None:
        self._scheduler = scheduler
        self._runner: ModelRunner | None = runner
        self._kv = kv
        self._input = input_processor
        self._output = output_processor
        self._tokenizer = tokenizer
        self.model_config = model_config
        self.plan = plan
        self.startup = startup
        self._stats = stats
        self._clock = clock
        self._device = device
        self._dtype = dtype
        self._backends = backends
        self._cuda_graph = cuda_graph
        self._metric_collectors = metric_collectors
        self._families: dict[RequestId, tuple[RequestId, ...]] = {}
        self._families_lock = threading.Lock()
        self._recorder = recorder
        self._record_lock = threading.Lock()
        self._output_thread: OutputThread | None = None
        self._on_outputs: Callable[[list[RequestOutput]], None] | None = None
        self._last_host_offloads = 0
        self._last_host_promotions = 0
        self._dead: EngineDeadError | None = None
        self._closed = False
        self._ran_step = False
        # Rows and start of the prefill chunks whose GPU work no step has waited for yet.
        self._prefill_rows = 0
        self._prefill_squares = 0
        self._prefill_since = 0.0
        # When the last answer came back: a step launched before then waited for the one ahead.
        self._answered_at = 0.0
        self._async_scheduling = async_scheduling
        # The decode step launched ahead and not read yet, and when it was launched.
        self._launched: LaunchedStep | None = None
        self._launched_at = 0.0
        self._pending: deque[tuple[PendingStep, float]] = deque()
        self._buffered_outputs: list[RequestOutput] = []

    @property
    def ran_step(self) -> bool:
        """Whether the last :meth:`step` ran a step on the model (an idle cycle did not)."""
        return self._ran_step

    def start_output_thread(self, deliver: Callable[[list[RequestOutput]], None]) -> None:
        """Process outputs on a worker thread from now on (detokenizing, stop strings).

        :meth:`step` then returns no outputs: each batch goes to ``deliver``, called on the
        worker. The tokens, the text and the usage of every request are the ones :meth:`step`
        would have returned; a request cut by a stop string may run a step or two longer before
        its abort reaches the scheduler. See :mod:`ayaka.engine.output_thread`.

        Raises:
            EngineError: If the thread was already started, or the engine is shut down.
        """
        self._require_running()
        if self._output_thread is not None:
            raise EngineError("the output thread was already started")
        self._on_outputs = deliver
        self._output_thread = OutputThread(self._output, self._settled_on_worker)

    def _settled_on_worker(self, outputs: list[RequestOutput]) -> None:
        self._settle(outputs)
        deliver = self._on_outputs
        if deliver is not None:
            deliver(outputs)

    def _settle(self, outputs: list[RequestOutput]) -> None:
        """Forget finished families and record what was delivered."""
        with self._families_lock:
            if self._families:
                for output in outputs:
                    if output.finished:
                        self._families.pop(output.request_id, None)
        if self._recorder is not None:
            with self._record_lock:
                for output in outputs:
                    self._recorder.observed(output)

    def _register_output(
        self, parent: RequestId, sequences: Sequence[TokenizedRequest], stream: bool
    ) -> None:
        if self._output_thread is not None:
            self._output_thread.register(parent, sequences, stream=stream)
        else:
            self._output.register_family(parent, sequences, stream=stream)

    def _discard_output(self, request_id: RequestId) -> None:
        if self._output_thread is not None:
            self._output_thread.discard(request_id)
        else:
            self._output.discard(request_id)

    @property
    def tokenizer(self) -> TokenizerService:
        """The engine's tokenizer service."""
        return self._tokenizer

    @property
    def info(self) -> EngineInfo:
        """What a server needs to know about this engine."""
        longest = self._tokenizer.max_model_len
        runner = self._runner
        if runner is not None and hasattr(runner, "capture_graphs"):
            graph = runner.graph
            cuda_graph = bool(graph is not None and graph.captured)
        else:
            cuda_graph = self._cuda_graph
        return EngineInfo(
            max_model_len=longest,
            max_context_tokens=min(longest, self._kv.max_context_tokens),
            prefix_caching=self._kv.prefix_caching,
            device=self._device,
            dtype=self._dtype,
            backends=self._backends,
            cuda_graph=cuda_graph,
            vision=self.model_config.vision_spec,
        )

    @property
    def scheduler(self) -> Scheduler | NativeScheduler:
        """The scheduler, for reading its counters; requests go through the engine."""
        return self._scheduler

    @property
    def runner(self) -> ModelRunner:
        """The model runner, for reading what it captured; steps go through the engine."""
        if self._runner is None:
            raise EngineError("the engine is shut down")
        return self._runner

    @property
    def kv(self) -> KVCacheManager:
        """The cache manager, for reading its statistics and checking its integrity."""
        return self._kv

    @property
    def stats(self) -> StatLoggerManager | None:
        """The stat loggers each step is recorded to."""
        return self._stats

    @property
    def num_in_flight(self) -> int:
        """Number of asynchronously launched steps awaiting resolution."""
        return len(self._pending)

    @property
    def has_unfinished(self) -> bool:
        """Whether any request is waiting, running or has output still to be delivered."""
        thread = self._output_thread
        return (
            bool(self._pending)
            or bool(self._buffered_outputs)
            or self._scheduler.has_unfinished
            or self._output.num_active > 0
            or self._launched is not None
            or (thread is not None and thread.busy)
        )

    # -- requests --------------------------------------------------------------------------

    def add_request(self, request: GenerateRequest, *, stream: bool = False) -> None:
        """Validate, tokenize and queue a request.

        Args:
            request: The request.
            stream: Deliver one output per step with only the new text and tokens, instead of one
                output with everything when the request ends.

        Raises:
            UnsupportedFeatureError: If the request needs a feature the engine does not have.
            InvalidRequestError: If it does not fit the model or its id is in use.
            OverloadedError: If the tokenizer or the waiting queue is full.
            EngineDeadError: If the engine died.
            EngineError: If the engine is shut down.
        """
        self._require_running()
        self._admit(self._input.process(request), stream)

    def prepare(self, request: GenerateRequest) -> TokenizedRequest:
        """Validate and tokenize a request for :meth:`admit`; safe to call from any thread.

        Raises:
            UnsupportedFeatureError, InvalidRequestError, OverloadedError: As
                :meth:`add_request`.
            EngineDeadError: If the engine died.
            EngineError: If the engine is shut down.
        """
        self._require_running()
        return self._input.process(request)

    def admit(
        self, request: TokenizedRequest, *, stream: bool = False, waited: float = 0.0
    ) -> None:
        """Queue a request :meth:`prepare` made; on the engine's thread.

        Args:
            request: The prepared request.
            stream: As in :meth:`add_request`.
            waited: Seconds since the caller sent it. A step that runs meanwhile delays this
                call, and the request's first-token target and time limit count that too.

        Raises:
            InvalidRequestError: If its id is in use or it does not fit the KV cache.
            OverloadedError: If the waiting queue is full.
            EngineDeadError: If the engine died.
            EngineError: If the engine is shut down.
        """
        self._require_running()
        self._admit(request, stream, waited=waited)

    def add_chat(
        self,
        request_id: RequestId,
        messages: Sequence[ChatMessage],
        sampling: SamplingParams | None = None,
        *,
        stream: bool = False,
    ) -> None:
        """Render a conversation with the model's chat template and queue it.

        Raises:
            As :meth:`add_request`, and ``InvalidRequestError`` for an empty conversation.
        """
        self._require_running()
        self._admit(self._input.process_chat(request_id, messages, sampling), stream)

    def abort(self, request_id: RequestId) -> bool:
        """Cancel a request. Its final output, with ``FinishReason.CANCELLED``, comes from the
        next :meth:`step`.

        Returns:
            ``False`` if the request is unknown or already finished.
        """
        self._require_running()
        with self._families_lock:
            siblings = self._families.get(request_id)
        if siblings is None:
            return self._scheduler.abort(request_id, FinishReason.CANCELLED)
        found = [self._scheduler.abort(sibling, FinishReason.CANCELLED) for sibling in siblings]
        return any(found)

    def _admit(
        self,
        request: TokenizedRequest,
        stream: bool,
        *,
        may_refuse: bool = True,
        waited: float = 0.0,
    ) -> None:
        if request.sampling.n > 1:
            self._admit_family(request, stream, waited, may_refuse=may_refuse)
            return
        with self._families_lock:
            if request.request_id in self._families:
                raise InvalidRequestError(f"request id {request.request_id!r} is already in use")
        # The scheduler checks the id first: registering a duplicate would replace the output
        # state of the request that already has it.
        self._scheduler.add_request(request, may_refuse=may_refuse, waited=waited)
        try:
            self._register_output(request.request_id, (request,), stream)
            self.runner.penalties.admit(
                request.request_id, request.prompt_token_ids, request.sampling
            )
            self._admit_constraint(request)
            self.runner.admit_speculative(
                request.request_id,
                request.prompt_token_ids,
                sampling=request.sampling,
                has_constraint=(
                    request.constraint_id is not None or request.reasoning_budget is not None
                ),
                prediction=request.prediction_token_ids,
            )
            self.runner.register_sealkv_prompt(
                request.request_id,
                request.prompt_token_ids,
                salt=request.cache_salt,
            )
        except BaseException:
            self.runner.constraints.drop(request.request_id)
            self.runner.reasoning_budgets.drop(request.request_id)
            self.runner.release_sealkv(request.request_id)
            self.runner.release_speculative(request.request_id)
            self._scheduler.abort(request.request_id, FinishReason.CANCELLED)
            self._discard_output(request.request_id)
            raise
        if self._recorder is not None:
            with self._record_lock:
                self._recorder.admitted(request)

    def _admit_constraint(self, request: TokenizedRequest) -> None:
        """Start the request's output constraint and reasoning budget, if present."""
        if request.constraint_id is not None and request.structured is not None:
            budget = request.reasoning_budget
            start_marker = None
            if budget is not None and budget.starts_inside:
                # A closing marker of several tokens has no ``start_after`` id: without this the
                # grammar would run inside the reasoning block and refuse the forced marker.
                from ayaka.sampling.spelled import SpelledMarker

                start_marker = SpelledMarker.of(budget.close_token_ids, self._input.token_text)
            matcher = self._input.compiler.matcher(
                request.constraint_id, request.structured, start_marker=start_marker
            )
            self.runner.constraints.admit(request.request_id, matcher)
        if request.reasoning_budget is not None:
            from ayaka.sampling.reasoning_budget import ReasoningBudgetController

            controller = ReasoningBudgetController(
                request.reasoning_budget,
                self.runner.model.config.vocab_size,
                token_text=self._input.token_text,
            )
            self.runner.reasoning_budgets.admit(request.request_id, controller)

    def _admit_family(
        self,
        request: TokenizedRequest,
        stream: bool,
        waited: float,
        *,
        may_refuse: bool = True,
    ) -> None:
        """Queue the ``n`` sequences of a request as siblings; all of them or none."""
        parent = request.request_id
        with self._families_lock:
            in_families = parent in self._families
        if in_families or self._scheduler.get(parent) is not None:
            raise InvalidRequestError(f"request id {parent!r} is already in use")
        sampling = replace(request.sampling, n=1, seed=resolve_seed(parent, request.sampling.seed))
        sibling_sampling = (
            replace(sampling, prompt_logprobs=None)
            if sampling.prompt_logprobs is not None
            else sampling
        )
        children = tuple(
            replace(
                request,
                request_id=RequestId(f"{parent}:{index}"),
                sampling=sampling if index == 0 else sibling_sampling,
                sequence_index=index,
            )
            for index in range(request.sampling.n)
        )
        # Waiting for the first sibling only pays when the others can attach its prompt.
        wait = self._kv.prefix_caching and request.prefix_cache
        added: list[RequestId] = []
        try:
            for child in children:
                blocked_on = children[0].request_id if wait and added else None
                self._scheduler.add_request(
                    child,
                    blocked_on=blocked_on,
                    may_refuse=may_refuse and not added,
                    waited=waited,
                )
                added.append(child.request_id)
            self._register_output(parent, children, stream)
            for child in children:
                self.runner.penalties.admit(
                    child.request_id, child.prompt_token_ids, child.sampling
                )
                self._admit_constraint(child)
                self.runner.admit_speculative(
                    child.request_id,
                    child.prompt_token_ids,
                    sampling=child.sampling,
                    has_constraint=(
                        child.constraint_id is not None or child.reasoning_budget is not None
                    ),
                    prediction=child.prediction_token_ids,
                )
                self.runner.register_sealkv_prompt(
                    child.request_id,
                    child.prompt_token_ids,
                    salt=child.cache_salt,
                )
        except BaseException:
            for child_id in added:
                self.runner.constraints.drop(child_id)
                self.runner.reasoning_budgets.drop(child_id)
                self.runner.release_sealkv(child_id)
                self.runner.release_speculative(child_id)
                self._scheduler.abort(child_id, FinishReason.CANCELLED)
            self._discard_output(children[0].request_id)
            raise
        with self._families_lock:
            self._families[parent] = tuple(added)
        if self._recorder is not None:
            with self._record_lock:
                self._recorder.admitted(request)  # the family's outputs carry the parent's id

    # -- the loop --------------------------------------------------------------------------

    def prewarm(
        self,
        prompt_token_ids: Sequence[TokenId],
        *,
        salt: str | None = None,
        pin: bool = False,
    ) -> int:
        """Prefill and cache full blocks of ``prompt_token_ids``, optionally pinning in VRAM.

        Returns:
            Number of full prefix blocks cached (and pinned when ``pin=True``).

        Raises:
            UnsupportedFeatureError: If the Rust scheduler owns the KV pool.
        """
        self._require_running()
        self._kv.require_local_ledger("prewarm")
        if not self._kv.prefix_caching or len(prompt_token_ids) < self._kv.block_size:
            return 0
        req_id = RequestId(f"__prewarm__:{time.monotonic_ns()}")
        request = TokenizedRequest(
            request_id=req_id,
            prompt_token_ids=tuple(prompt_token_ids),
            sampling=SamplingParams(temperature=0.0, max_tokens=1),
            cache_salt=salt,
            prefix_cache=True,
        )
        self._admit(request, stream=False, may_refuse=False)
        while self._scheduler.get(req_id) is not None:
            self.step()
        if pin:
            return self._kv.pin_prefix(prompt_token_ids, salt)
        return self._kv.cached_prefix_blocks(prompt_token_ids, salt)

    def resize_kv_pool(self, new_num_blocks: int | Sequence[int]) -> tuple[int, ...]:
        """Atomically resize the engine's KV pool and rebind the model runner.

        Raises:
            EngineError: If a step is currently in flight or the engine is shut down/dead.
            UnsupportedFeatureError: If the Rust scheduler or SealKV is active.
            CapacityError: If the requested size cannot fit active and pinned blocks.
            OutOfMemoryError: If reallocating storage fails (previous pool stays intact).
        """
        self._require_running()
        self._kv.require_local_ledger("resize_kv_pool")
        if self.runner.sealkv_manager is not None:
            from ayaka.core.errors import UnsupportedFeatureError

            raise UnsupportedFeatureError(
                "resizing the KV pool dynamically is not supported while SealKV is active",
                context={"features": ("resize_kv_pool", "sealkv")},
            )
        if self._pending:
            self._buffered_outputs.extend(self._drain_pending())
        if self._scheduler.in_flight:
            raise EngineError("cannot resize KV pool while a step is in flight")
        targets = (
            (new_num_blocks,) * len(self._kv.groups)
            if isinstance(new_num_blocks, int)
            else tuple(new_num_blocks)
        )
        new_pools = self._kv.resize(targets)
        if new_pools:
            self.runner.rebind_kv_pools(new_pools)
            graph = getattr(self.runner, "graph", None)
            self._cuda_graph = bool(graph is not None and getattr(graph, "captured", False))
        return self._kv.usable_counts

    def step(self) -> list[RequestOutput]:
        """Run one cycle of the loop and return the outputs it produced.

        An idle cycle, with nothing to run, still returns the outputs of requests that ended
        without a step: cancelled, timed out, or cut by a stop string. A step that ends requests
        with an error returns their outputs and leaves the engine running.

        Raises:
            EngineDeadError: If the engine is dead or dies in this cycle.
            EngineError: If the engine is shut down.
        """
        self._require_running()
        try:
            return self._cycle()
        except Exception as exc:
            raise self._die(exc) from exc

    def drain(self) -> list[RequestOutput]:
        """Resolve every in-flight overlapped step in FIFO order and return all outputs."""
        self._require_running()
        try:
            outputs = list(self._buffered_outputs)
            self._buffered_outputs.clear()
            outputs += self._drain_pending()
            return outputs
        except Exception as exc:
            raise self._die(exc) from exc

    def _cycle(self) -> list[RequestOutput]:
        if self._scheduler.max_in_flight > 1 or self._pending or self._buffered_outputs:
            return self._cycle_overlap()
        return self._cycle_single()

    def _cycle_single(self) -> list[RequestOutput]:
        scheduler = self._scheduler
        runner = self.runner
        thread = self._output_thread
        if thread is not None:
            thread.raise_if_failed()
            for request_id, reason in thread.take_aborts():
                scheduler.abort(request_id, reason)
        self._ran_step = False
        launched = self._launched
        if launched is not None:
            self._launched = None
            self._ran_step = True
            # A history-based proposer needs both committed tokens before drafting again.
            return self._overlap(
                launched, self._launched_at, 0.0, [], allow_ahead=runner.proposer is None
            )
        planned = self._clock()
        defer = getattr(scheduler, "defer_drafts", None)
        lookahead = None if (defer and defer()) else runner.plan_lookahead()
        step = scheduler.schedule(lookahead)
        schedule_seconds = self._clock() - planned
        outputs = self._deliver()
        if step is None:
            if thread is not None:
                thread.raise_if_failed()
                if thread.busy:
                    # The worker still has outputs to make, or aborts to hand back: wait for it.
                    thread.wait_idle(_OUTPUT_WAIT_SECONDS)
                    thread.raise_if_failed()
                    return outputs
            if not outputs and self.has_unfinished:
                raise EngineError(
                    f"the scheduler has nothing to run but {self._output.num_active} "
                    "requests are unfinished"
                )
            return outputs
        self._ran_step = True
        started = self._clock()
        if self._async_scheduling and runner.launchable(step):
            return self._overlap(runner.launch(step), started, schedule_seconds, outputs)
        answer = runner.execute(step)
        seconds = self._clock() - started
        self._note_step(step, seconds, failed=answer.error is not None)
        if answer.error is not None and answer.error.code == "out_of_memory":
            scheduler.recover_from_oom(answer.error)
            self._record_iteration(scheduler.take_stats(), seconds)
            outputs += self._deliver()
            self._kv.check_integrity()
            return outputs
        applied = self._clock()
        scheduler.update(answer)
        counts = scheduler.take_stats()
        outputs += self._deliver()
        self._record_iteration(
            counts,
            seconds,
            answer,
            schedule_seconds=schedule_seconds,
            output_seconds=self._clock() - applied,
        )
        if answer.error is not None:
            self._kv.check_integrity()
        return outputs

    def _overlap(
        self,
        launched: LaunchedStep,
        started: float,
        schedule_seconds: float,
        outputs: list[RequestOutput],
        *,
        allow_ahead: bool = True,
    ) -> list[RequestOutput]:
        """Answer a launched decode step, planning and launching the next one before reading it.

        The next step reads its input tokens on the device, so the host plans it, and then
        applies this step's answer and hands its events over, while the device still runs. A
        failed step drops the step launched behind it: that step's inputs are the failed step's.
        """
        scheduler = self._scheduler
        runner = self.runner
        ahead: LaunchedStep | None = None
        ahead_at = 0.0
        if allow_ahead and launched.failed is None:
            planned = self._clock()
            following = scheduler.run_ahead(runner.can_run_ahead)
            schedule_seconds += self._clock() - planned
            if following is not None:
                ahead_at = self._clock()
                ahead = runner.launch(following)
        answer = runner.collect(launched)
        seconds = self._clock() - started
        self._note_step(launched.step, seconds, failed=answer.error is not None)
        if answer.error is not None:
            if ahead is not None:
                runner.collect(ahead)
                scheduler.drop_ahead(ahead.step.step_id)
                ahead = None
            scheduler.retreat()
            if answer.error.code == "out_of_memory":
                scheduler.recover_from_oom(answer.error)
                self._record_iteration(scheduler.take_stats(), seconds)
                outputs += self._deliver()
                self._kv.check_integrity()
                return outputs
        applied = self._clock()
        scheduler.update(answer)
        counts = scheduler.take_stats()
        outputs += self._deliver()
        self._record_iteration(
            counts,
            seconds,
            answer,
            schedule_seconds=schedule_seconds,
            output_seconds=self._clock() - applied,
        )
        if answer.error is not None:
            self._kv.check_integrity()
        if ahead is not None:
            self._launched = ahead
            self._launched_at = ahead_at
        return outputs

    def _cycle_overlap(self) -> list[RequestOutput]:
        scheduler = self._scheduler
        runner = self.runner
        thread = self._output_thread
        if thread is not None:
            thread.raise_if_failed()
            for request_id, reason in thread.take_aborts():
                scheduler.abort(request_id, reason)
        self._ran_step = False
        outputs: list[RequestOutput] = []
        if self._buffered_outputs:
            outputs.extend(self._buffered_outputs)
            self._buffered_outputs.clear()

        made_progress = False
        while self._pending and self._pending[0][0].is_ready():
            outputs += self._resolve_oldest()
            made_progress = True

        while len(self._pending) < scheduler.max_in_flight:
            if self._pending and runner.has_overlap_barrier():
                break
            defer = getattr(scheduler, "defer_drafts", None)
            lookahead = (
                runner.plan_lookahead() if not self._pending and not (defer and defer()) else None
            )
            step = scheduler.schedule(lookahead)
            outputs += self._deliver()
            if step is None:
                break
            made_progress = True
            self._ran_step = True
            if not self._pending and not runner.can_overlap(step):
                started = self._clock()
                answer = runner.execute(step)
                outputs += self._apply_answer(answer, self._clock() - started, step=step)
                return outputs
            started = self._clock()
            self._pending.append((runner.launch_step(step), started))
            if not runner.can_overlap(step):
                break

        if not outputs and self._pending:
            outputs += self._resolve_oldest()
            made_progress = True

        if not made_progress and not outputs and not self._pending:
            if thread is not None:
                thread.raise_if_failed()
                if thread.busy:
                    thread.wait_idle(_OUTPUT_WAIT_SECONDS)
                    thread.raise_if_failed()
                    return outputs
            if self.has_unfinished:
                raise EngineError(
                    f"the scheduler has nothing to run but {self._output.num_active} "
                    "requests are unfinished"
                )
        return outputs

    def _drain_pending(self) -> list[RequestOutput]:
        outputs: list[RequestOutput] = []
        while self._pending:
            outputs += self._resolve_oldest()
        return outputs

    def _resolve_oldest(self) -> list[RequestOutput]:
        pending, started = self._pending.popleft()
        answer = self.runner.resolve(pending)
        return self._apply_answer(answer, self._clock() - started, step=pending.step)

    def _note_step(self, step: StepInput, seconds: float, *, failed: bool) -> None:
        """Tell the scheduler, and the disk cache if there is one, what a step cost.

        A chunk that ends no prompt samples nothing, so its step returns before the GPU is done.
        The time of a run of chunks is only known at the one that does, and a decode step that
        follows an unfinished run is not measured: it waited for those chunks too. A step
        launched behind another one is counted from the answer of that one.
        """
        now = self._clock()
        began = max(now - seconds, self._answered_at)
        self._answered_at = now
        if failed or step.mode in (ForwardMode.DECODE, ForwardMode.VERIFY):
            if not (failed or self._prefill_rows) and step.mode is ForwardMode.DECODE:
                elapsed = now - began
                self._scheduler.latency.observe_decode(elapsed)
                self._scheduler.observe_step(
                    decode_batch=step.num_requests,
                    prefill_tokens=0,
                    step_ms=elapsed * 1000.0,
                )
            self._prefill_rows = 0
            return
        if not self._prefill_rows:
            self._prefill_since = began
            self._prefill_squares = 0
        prefill_limit = step.prefill_count if step.mode is ForwardMode.MIXED else step.num_requests
        decode_batch = (
            max(0, step.num_requests - step.prefill_count) if step.mode is ForwardMode.MIXED else 0
        )
        for index in range(prefill_limit):
            rows = step.rows_per_request[index]
            # ``_plan_mixed`` emits ``ForwardMode.PREFILL`` with 1-row decode entries ahead of
            # prefill chunks; skip those decode rows so they do not skew quadratic prefill costs.
            if (
                step.mode is ForwardMode.PREFILL
                and rows == 1
                and step.output_length(index) > 0
                and step.need_logits[index]
            ):
                decode_batch += 1
                continue
            start = step.start_positions[index]
            self._prefill_rows += rows
            self._prefill_squares += rows * (2 * start + rows)
        if any(step.need_logits):
            elapsed = now - self._prefill_since
            self._scheduler.latency.observe_prefill(
                PrefillWork(self._prefill_rows, self._prefill_squares), elapsed
            )
            if self._prefill_rows > 0:
                self._scheduler.observe_step(
                    decode_batch=decode_batch,
                    prefill_tokens=self._prefill_rows,
                    step_ms=elapsed * 1000.0,
                )
            disk = self._kv.disk_prefix
            if disk is not None and self._prefill_rows >= 64:
                disk.record_prefill_rate(self._prefill_rows, elapsed)
            self._prefill_rows = 0

    def _apply_answer(
        self, answer: StepOutput, seconds: float, *, step: StepInput | None = None
    ) -> list[RequestOutput]:
        scheduler = self._scheduler
        if step is not None:
            self._note_step(step, seconds, failed=answer.error is not None)
        if answer.error is not None and answer.error.code == "out_of_memory":
            while self._pending:
                later, _ = self._pending.popleft()
                self.runner.resolve(later)
            scheduler.recover_from_oom(answer.error)
            self._record_iteration(scheduler.take_stats(), seconds)
            outputs = self._deliver()
            self._kv.check_integrity()
            return outputs
        applied = self._clock()
        scheduler.update(answer)
        counts = scheduler.take_stats()
        outputs = self._deliver()
        self._record_iteration(
            counts,
            seconds,
            answer,
            output_seconds=self._clock() - applied,
        )
        if answer.error is not None:
            self._kv.check_integrity()
        return outputs

    def _record_iteration(
        self,
        counts: SchedulerStats | None,
        seconds: float,
        answer: StepOutput | None = None,
        *,
        schedule_seconds: float = 0.0,
        output_seconds: float = 0.0,
    ) -> None:
        if self._stats is None or counts is None:
            return
        host_stored = offloads_delta = promotions_delta = 0
        host_store = self._kv.host_store
        if host_store is not None:
            hs = host_store.stats()
            host_stored = hs.stored_blocks
            offloads_delta = max(0, hs.offloads - self._last_host_offloads)
            promotions_delta = max(0, hs.promotions - self._last_host_promotions)
            self._last_host_offloads = hs.offloads
            self._last_host_promotions = hs.promotions
        self._stats.record(
            _iteration(
                counts,
                seconds,
                answer,
                host_stored=host_stored,
                host_offloads=offloads_delta,
                host_promotions=promotions_delta,
                schedule_seconds=schedule_seconds,
                output_seconds=output_seconds,
            )
        )
        self._stats.maybe_log()

    def _deliver(self) -> list[RequestOutput]:
        """Turn the scheduler's events into outputs, until the processors stop reacting.

        A stop string aborts its request, which queues one more event; looping lets that event be
        taken and ignored in the same cycle instead of surfacing a cycle later.
        """
        outputs: list[RequestOutput] = []
        runner = self.runner
        penalties = runner.penalties
        constraints = runner.constraints
        budgets = runner.reasoning_budgets
        has_spec = runner.proposer is not None
        has_sealkv = runner.sealkv_manager is not None
        while events := self._scheduler.take_events():
            if len(penalties) or len(constraints) or len(budgets) or has_spec or has_sealkv:
                for event in events:
                    if event.finished:
                        penalties.drop(event.request_id)
                        constraints.drop(event.request_id)
                        budgets.drop(event.request_id)
                        runner.release_speculative(event.request_id)
                        runner.release_sealkv(event.request_id)
                    elif event.token_ids:
                        penalties.commit(event.request_id, event.token_ids)
                        constraints.accept(event.request_id, event.token_ids)
                        budgets.accept(event.request_id, event.token_ids)
                        runner.commit_speculative(event.request_id, event.token_ids)
                        runner.commit_sealkv(event.request_id, event.token_ids)
            if self._output_thread is not None:
                self._output_thread.submit(events)
            else:
                outputs += self._output.process(events)
        self._settle(outputs)
        return outputs

    # -- life cycle ------------------------------------------------------------------------

    def shutdown(self) -> None:
        """Stop accepting work, release device buffers and close the tokenizer."""
        if self._closed:
            return
        if self._pending and self._runner is not None:
            while self._pending:
                later, _ = self._pending.popleft()
                self._runner.resolve(later)
        self._buffered_outputs.clear()
        self._closed = True
        self._launched = None
        if self._output_thread is not None:
            self._output_thread.close(drain=self._dead is None)
        runner = self._runner
        self._runner = None
        if runner is not None:
            runner.release_all_speculative()
            # Synchronize in-flight async kernels/DMA and drop graphs before detaching KV pools.
            runner.release()
        self._cuda_graph = False
        if self._recorder is not None:
            self._recorder.close()
        host_store = self._kv.host_store
        if host_store is not None:
            host_store.close()
        disk_prefix = self._kv.disk_prefix
        if disk_prefix is not None:
            disk_prefix.close()
        self._kv.detach_storage()
        for registry, collector in self._metric_collectors:
            with contextlib.suppress(KeyError):
                registry.unregister(collector)
        self._metric_collectors = ()
        self._input.compiler.close()
        self._tokenizer.close()
        mmap_lease = getattr(getattr(runner, "model", None), "_aypk_mmap_lease", None)
        if runner is not None:
            runner_cls = type(runner)
            del runner
            gc.collect()
            if mmap_lease is not None:
                with contextlib.suppress(BufferError):
                    mmap_lease.close()
            runner_cls.clear_device_cache()

    def _require_running(self) -> None:
        if self._dead is not None:
            raise self._dead
        if self._closed:
            raise EngineError("the engine is shut down")

    def _die(self, cause: Exception) -> EngineDeadError:
        error = EngineDeadError(f"the engine stopped after an unexpected error: {cause}")
        self._dead = error
        return error


def _iteration(
    counts: SchedulerStats,
    seconds: float,
    answer: StepOutput | None = None,
    *,
    host_stored: int = 0,
    host_offloads: int = 0,
    host_promotions: int = 0,
    schedule_seconds: float = 0.0,
    output_seconds: float = 0.0,
) -> IterationStats:
    """The loggers' record of a step: the scheduler's counts and the runner's time."""
    spec_drafted = sum(answer.spec_drafted) if answer is not None and answer.spec_drafted else 0
    spec_accepted = sum(answer.accepted) if answer is not None and answer.accepted else 0
    spec_rounds = 1 if spec_drafted > 0 else 0
    spec_disabled = answer.spec_disabled if answer is not None else ()
    return IterationStats(
        step_id=counts.step_id,
        num_running=counts.num_running,
        num_waiting=counts.num_waiting,
        num_preempted=counts.num_preempted,
        num_scheduled_tokens=counts.num_scheduled_tokens,
        num_new_tokens=counts.num_new_tokens,
        num_finished=counts.num_finished,
        num_aborted=counts.num_aborted,
        num_failed=counts.num_failed,
        num_settled=counts.num_settled,
        step_seconds=seconds,
        schedule_seconds=schedule_seconds,
        output_seconds=output_seconds,
        pressure_level=counts.pressure_level,
        num_oom_recoveries=counts.num_oom_recoveries,
        host_kv_stored_blocks=host_stored,
        host_kv_offloads=host_offloads,
        host_kv_promotions=host_promotions,
        spec_draft_tokens=spec_drafted,
        spec_accepted_tokens=spec_accepted,
        spec_rounds=spec_rounds,
        spec_disabled=spec_disabled,
    )
