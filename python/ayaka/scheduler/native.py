"""Rust-backed scheduler driving :class:`~ayaka.engine.core.EngineCore` via ``ayaka_native``.

Runs queue management, prefix-cache matching, KV block ledger allocation, step composition,
preemption, and async run-ahead in ``ayaka_native.NativeSchedulerCore`` while writing dirty
block-table ranges zero-copy into :attr:`~ayaka.kvcache.table.BlockTable.rows`.

Importing this module never loads torch.
"""

from __future__ import annotations

import importlib
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np

from ayaka.core.errors import EngineError, ErrorInfo, InvalidRequestError, OverloadedError
from ayaka.core.types import FinishReason, ForwardMode, RequestId
from ayaka.scheduler.composer import DEFAULT_TPOT_SLO_MS
from ayaka.scheduler.planning import check_context, check_kv_capacity, prompt_targets
from ayaka.scheduler.request import Request, RequestEvent
from ayaka.scheduler.slo_admission import AdmissionGate, OnlineLatencyModel, PrefillWork
from ayaka.scheduler.stats import SchedulerStats
from ayaka.scheduler.step import StepInput, StepOutput, placeholder_token

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from numpy.typing import NDArray

    from ayaka.configs.scheduler import SchedulerConfig
    from ayaka.core.params import SamplingParams
    from ayaka.core.request import TokenizedRequest
    from ayaka.core.types import TokenId
    from ayaka.kvcache.manager import KVCacheManager, KVCacheStats

__all__ = ["NativeScheduler"]

_MODE_MAP: dict[str, ForwardMode] = {
    "prefill": ForwardMode.PREFILL,
    "decode": ForwardMode.DECODE,
    "verify": ForwardMode.VERIFY,
    "mixed": ForwardMode.MIXED,
}

_FINISH_MAP: dict[str, FinishReason] = {
    "stop": FinishReason.STOP,
    "length": FinishReason.LENGTH,
    "cancelled": FinishReason.CANCELLED,
    "timeout": FinishReason.TIMEOUT,
    "error": FinishReason.ERROR,
}


class _NativeEntryProto(Protocol):
    @property
    def request_id(self) -> str: ...
    @property
    def row(self) -> int: ...
    @property
    def rows(self) -> int: ...
    @property
    def start_pos(self) -> int: ...
    @property
    def need_logits(self) -> bool: ...
    @property
    def is_prefill(self) -> bool: ...


class _NativePlanProto(Protocol):
    @property
    def step_id(self) -> int: ...
    @property
    def mode(self) -> str: ...
    @property
    def prefill_count(self) -> int: ...
    @property
    def entries(self) -> list[_NativeEntryProto]: ...
    @property
    def table_updates(self) -> list[tuple[int, int, int, int]]: ...


class _NativeEventProto(Protocol):
    @property
    def request_id(self) -> str: ...
    @property
    def token_ids(self) -> list[int]: ...
    @property
    def finish_reason(self) -> str | None: ...
    @property
    def cached_tokens(self) -> int: ...


class _NativeSnapshotProto(Protocol):
    @property
    def num_waiting(self) -> int: ...
    @property
    def num_running(self) -> int: ...
    @property
    def num_preempted(self) -> int: ...
    @property
    def free_blocks(self) -> list[int]: ...
    @property
    def cached_blocks(self) -> list[int]: ...
    @property
    def evictions(self) -> int: ...
    @property
    def lookups(self) -> int: ...
    @property
    def hit_tokens(self) -> int: ...
    @property
    def prefill_streak(self) -> int: ...


class _NativeSchedulerCoreProto(Protocol):
    @property
    def has_unfinished(self) -> bool: ...
    @property
    def in_flight(self) -> bool: ...

    def add_request(
        self,
        request_id: str,
        tokens: NDArray[np.uint32],
        max_tokens: int,
        priority: int = 0,
        arrival_us: int = 0,
        deadline_us: int | None = None,
        prefix_cache: bool = True,
        cache_salt: str | None = None,
        ignore_eos: bool = False,
        min_tokens: int = 0,
        stop_token_ids: list[int] | None = None,
        tbt_slo_ms: float | None = None,
        ttft_target_us: int | None = None,
        est_prefill_us: int | None = None,
    ) -> None: ...

    def abort_with_reason(self, request_id: str, reason: str) -> bool: ...

    def take_events(self) -> list[_NativeEventProto]: ...

    def schedule_step(
        self,
        now_us: int,
        lookahead: dict[str, int] | None = None,
        table_out: NDArray[np.int32] | None = None,
    ) -> _NativePlanProto | None: ...

    def run_ahead_step(
        self,
        now_us: int,
        blocked_ids: list[str] | None = None,
        table_out: NDArray[np.int32] | None = None,
    ) -> _NativePlanProto | None: ...

    def fail_step(self, step_id: int) -> None: ...
    def retreat(self) -> None: ...

    def drop_ahead(self, step_id: int) -> None: ...

    def update_step(
        self,
        step_id: int,
        emitted_per_req: list[list[int]],
        now_us: int,
    ) -> list[_NativeEventProto]: ...

    @property
    def num_waiting(self) -> int: ...

    def check_integrity(self) -> None: ...

    def cached_prefix_blocks(self, tokens: list[int], salt: str | None) -> int: ...

    def snapshot(self) -> _NativeSnapshotProto: ...


@dataclass(frozen=True, slots=True)
class _NativeLedger:
    core: _NativeSchedulerCoreProto
    usable: tuple[int, ...]

    def check_integrity(self) -> None:
        self.core.check_integrity()

    def cached_prefix_blocks(self, token_ids: Sequence[TokenId], salt: str | None) -> int:
        return self.core.cached_prefix_blocks(list(token_ids), salt)

    def stats(self) -> KVCacheStats:
        from ayaka.kvcache.manager import KVCacheStats

        snap = self.core.snapshot()
        return KVCacheStats(
            num_requests=snap.num_running,
            usable_blocks=self.usable,
            free_blocks=tuple(snap.free_blocks),
            cached_blocks=tuple(snap.cached_blocks),
            evictions=snap.evictions,
            lookups=snap.lookups,
            hit_tokens=snap.hit_tokens,
        )


@dataclass(slots=True)
class _FlightMeta:
    step_id: int
    mode: ForwardMode
    request_ids: tuple[RequestId, ...]
    rows: tuple[int, ...]
    starts: tuple[int, ...]
    advanced: bool = False


class NativeScheduler:
    """Drop-in Rust-backed scheduler implementing the :class:`Scheduler` contract."""

    def __init__(
        self,
        config: SchedulerConfig,
        kv: KVCacheManager,
        *,
        max_model_len: int | None = None,
        max_chunk_tokens: int | None = None,
        eos_token_ids: Collection[TokenId] = (),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        mod: Any = importlib.import_module("ayaka_native")
        core_cls: Any = mod.NativeSchedulerCore

        self._config = config
        self._kv = kv
        self._clock = clock
        self._max_model_len = max_model_len
        self._budget = (
            min(config.max_tokens_per_step, max_chunk_tokens)
            if max_chunk_tokens is not None
            else config.max_tokens_per_step
        )
        self._effective_budget = self._budget
        self._max_running = (
            min(config.max_running, kv.table.max_requests)
            if config.max_running is not None
            else kv.table.max_requests
        )

        num_blocks_per_group = [int(c) + 1 for c in kv.usable_counts]
        composer_name = "mixed_budget" if config.uses_mixed_steps else "strict_split"
        preempt_name = (
            "lowest_progress" if config.preemption_policy == "lowest_progress" else "newest"
        )
        self._core: _NativeSchedulerCoreProto = core_cls(
            num_blocks_per_group=num_blocks_per_group,
            block_size=int(kv.block_size),
            max_running=int(self._max_running),
            table_requests=kv.table.max_requests,
            max_blocks_per_request=int(kv.table.max_blocks_per_request),
            max_waiting=int(config.max_waiting),
            max_tokens_per_step=int(self._budget),
            max_model_len=int(max_model_len) if max_model_len is not None else None,
            policy=str(config.policy),
            max_bypasses=int(config.max_bypasses),
            composer=composer_name,
            max_consecutive_prefills=int(config.max_consecutive_prefills),
            tpot_slo_ms=float(
                DEFAULT_TPOT_SLO_MS if config.tpot_slo_ms is None else config.tpot_slo_ms
            ),
            preemption_policy=preempt_name,
            pressure_high=float(config.pressure_high),
            prefix_model_id="native" if kv.prefix_caching else None,
            eos_token_ids=[int(t) for t in eos_token_ids],
        )
        kv.bind_external_ledger(_NativeLedger(self._core, kv.usable_counts))
        self._table_rows: NDArray[np.int32] = kv.table.rows
        self._meta: dict[RequestId, Request] = {}
        self._blocked: dict[RequestId, list[TokenizedRequest]] = {}
        self._flights: list[_FlightMeta] = []
        self._events: list[RequestEvent] = []
        self._last_stats: SchedulerStats | None = None
        self._finished = self._aborted = self._failed = self._settled = 0
        self._queue_delay = 0.0
        self._deferred: set[RequestId] = set()
        self._latency = OnlineLatencyModel()
        mixed_chunk_cb: Callable[[int], int] | None = None
        core_chunk_fn: Callable[[int, int, int], int] | None = getattr(
            self._core, "prefill_chunk_budget", None
        )
        if config.step_composer == "mixed_budget" and callable(core_chunk_fn):
            budget = self._budget
            chunk_fn = core_chunk_fn

            def _mixed_chunk_budget(batch: int) -> int:
                return int(chunk_fn(batch, batch, budget))

            mixed_chunk_cb = _mixed_chunk_budget
        self._gate = (
            AdmissionGate(
                config,
                self._latency,
                token_budget=self._budget,
                max_running=self._max_running,
                block_size=kv.block_size,
                clock=clock,
                mixed_chunk_budget=mixed_chunk_cb,
            )
            if config.slo_admission
            else None
        )
        kv.set_promote_observer(self._observe_promote)

    # -- properties matching Scheduler -----------------------------------------------------

    @property
    def max_running(self) -> int:
        return self._max_running

    def observe_step(self, *, decode_batch: int, prefill_tokens: int, step_ms: float) -> None:
        """Forward a synchronized step duration to the native composer when available."""
        observe_fn: Callable[[int, int, float], None] | None = getattr(
            self._core, "observe_step", None
        )
        if callable(observe_fn):
            observe_fn(int(decode_batch), int(prefill_tokens), float(step_ms))

    def _observe_promote(
        self,
        tier: Literal["ram", "ssd"],
        nbytes: int,
        busy_seconds: float,
        total_seconds: float,
    ) -> None:
        self._latency.observe_transfer(
            tier,
            nbytes,
            busy_seconds=busy_seconds,
            total_seconds=total_seconds,
        )

    @property
    def max_in_flight(self) -> int:
        return 1

    @property
    def latency(self) -> OnlineLatencyModel:
        return self._latency

    @property
    def token_budget(self) -> int:
        return self._budget

    @property
    def has_unfinished(self) -> bool:
        return self._core.has_unfinished or bool(self._blocked)

    @property
    def in_flight(self) -> bool:
        return self._core.in_flight

    @property
    def num_in_flight(self) -> int:
        return len(self._flights)

    @property
    def num_awaiting_release(self) -> int:
        return len(self._deferred)

    @property
    def num_waiting(self) -> int:
        return self._core.num_waiting + sum(map(len, self._blocked.values()))

    @property
    def num_running(self) -> int:
        return self._core.snapshot().num_running

    @property
    def num_preempted(self) -> int:
        return self._core.snapshot().num_preempted

    def get(self, request_id: RequestId) -> Request | None:
        return self._meta.get(request_id)

    # -- lifecycle -------------------------------------------------------------------------

    def _now_us(self) -> int:
        return int(self._clock() * 1_000_000)

    def add_request(
        self,
        request: TokenizedRequest,
        *,
        deadline: float | None = None,
        blocked_on: RequestId | None = None,
        may_refuse: bool = True,
        waited: float = 0.0,
    ) -> None:
        rid = request.request_id
        if rid in self._meta or rid in self._deferred:
            raise InvalidRequestError(f"request {rid!r} is already live")
        if request.images or request.image_spans:
            raise InvalidRequestError("image inputs require the Python scheduler")
        check_context(request, self._max_model_len)
        check_kv_capacity(request, self._kv)
        if self.num_waiting >= self._config.max_waiting:
            raise OverloadedError("waiting queue is full")
        live = Request.from_tokenized(
            request, arrival=self._clock(), deadline=deadline, waited=waited
        )
        if live.ttft_target is None and self._config.default_ttft_slo_ms is not None:
            live.ttft_target = live.arrival - waited + self._config.default_ttft_slo_ms / 1000.0
        parent = self._meta.get(blocked_on) if blocked_on is not None else None
        if self._gate is not None or (
            self._config.policy == "slo_slack" and self._latency.prefill_samples
        ):
            self._evaluate_admission(
                request, live, may_refuse=may_refuse, sibling=blocked_on is not None, waited=waited
            )
        if parent is not None and parent.is_prefilling:
            self._blocked.setdefault(parent.request_id, []).append(request)
            self._meta[rid] = live
            return
        try:
            self._admit_native(request, live)
        except BaseException:
            if self._gate is not None:
                self._gate.ended(rid, observe=False)
            raise

    def _evaluate_admission(
        self,
        request: TokenizedRequest,
        live: Request,
        *,
        may_refuse: bool,
        sibling: bool,
        waited: float,
    ) -> None:
        promote_ram_bytes = 0
        promote_ssd_bytes = 0
        if sibling:
            tail = min(live.prompt_length, self._kv.block_size)
            own = PrefillWork.between(live.prompt_length - tail, live.prompt_length)
        else:
            cached = 0
            if live.prefix_cache:
                lookup = self._kv.cached_prefix_lookup(live.prompt, live.cache_salt)
                cached = lookup.total_tokens
                promote_ram_bytes = lookup.ram_bytes
                promote_ssd_bytes = lookup.disk_bytes
            own = PrefillWork.between(cached, live.prompt_length)
        prefill_s = self._latency.prefill_seconds(own)
        live.prefill_seconds = (
            None
            if prefill_s is None
            else prefill_s
            + self._latency.promote_seconds(
                ram_bytes=promote_ram_bytes, ssd_bytes=promote_ssd_bytes
            )
        )
        gate = self._gate
        if gate is None:
            return
        snap = self._core.snapshot()
        usable = self._kv.usable_counts
        load = gate.load(
            priority=live.priority,
            own=own,
            running=snap.num_running,
            preempted=snap.num_preempted,
            decoding=any(m.pending is not None for m in self._meta.values()),
            kv_utilization=max(
                (
                    (total - free) / total
                    for total, free in zip(usable, snap.free_blocks, strict=True)
                    if total > 0
                ),
                default=0.0,
            ),
            pool_tokens=min(usable, default=0) * self._kv.block_size,
            waited=waited,
            promote_ram_bytes=promote_ram_bytes,
            promote_ssd_bytes=promote_ssd_bytes,
        )
        gate.admit(
            live.request_id,
            load,
            priority=live.priority,
            ttft_slo_ms=request.ttft_slo_ms,
            may_refuse=may_refuse,
            sibling=sibling,
        )

    def _unblock(self, rid: RequestId) -> None:
        for child in self._blocked.pop(rid, []):
            child_meta = self._meta[child.request_id]
            try:
                self._admit_native(child, child_meta)
            except BaseException:
                self._meta.pop(child.request_id, None)
                if self._gate is not None:
                    self._gate.ended(child.request_id, observe=False)
                raise

    def _admit_native(self, request: TokenizedRequest, live: Request) -> None:
        rid = request.request_id
        params = request.sampling
        max_tok = params.max_tokens
        if max_tok is None:
            if self._max_model_len is not None:
                max_tok = max(1, self._max_model_len - len(request.prompt_token_ids))
            else:
                max_tok = self._kv.max_tokens_per_request
        now_us = int(live.arrival * 1_000_000)
        toks_arr = np.asarray(request.prompt_token_ids, dtype=np.uint32)
        ttft_target_us = int(live.ttft_target * 1_000_000) if live.ttft_target is not None else None
        est_prefill_us = (
            int(live.prefill_seconds * 1_000_000) if live.prefill_seconds is not None else None
        )
        try:
            self._core.add_request(
                str(rid),
                toks_arr,
                int(max_tok),
                int(request.priority),
                now_us,
                int(live.deadline * 1_000_000) if live.deadline is not None else None,
                bool(request.prefix_cache and params.prompt_logprobs is None),
                request.cache_salt,
                bool(params.ignore_eos),
                params.min_tokens,
                list(params.stop_token_ids),
                request.tbt_slo_ms,
                ttft_target_us,
                est_prefill_us,
            )
        except (ValueError, RuntimeError) as exc:
            if "waiting queue is full" in str(exc) or "max_waiting" in str(exc):
                raise OverloadedError(str(exc)) from exc
            raise EngineError(str(exc)) from exc
        self._meta[rid] = live

    def abort(self, request_id: RequestId, reason: FinishReason = FinishReason.CANCELLED) -> bool:
        for parent, children in list(self._blocked.items()):
            kept = [c for c in children if c.request_id != request_id]
            if len(kept) != len(children):
                if kept:
                    self._blocked[parent] = kept
                else:
                    del self._blocked[parent]
                self._meta.pop(request_id, None)
                if self._gate is not None:
                    self._gate.ended(request_id, observe=False)
                self._aborted += 1
                self._unblock(request_id)
                self._events.append(RequestEvent(request_id=request_id, finish_reason=reason))
                return True
        aborted = self._core.abort_with_reason(request_id, reason.value)
        if aborted:
            self._drain_native_events(self._core.take_events())
        return aborted

    # -- step planning ---------------------------------------------------------------------

    def _plan_to_step(self, plan: _NativePlanProto, *, ahead: bool = False) -> StepInput:
        mode = _MODE_MAP[plan.mode.lower()]
        entries = plan.entries
        req_ids: list[RequestId] = []
        batch_rows: list[int] = []
        rows_per_req: list[int] = []
        start_pos: list[int] = []
        tokens_list: list[tuple[TokenId, ...]] = []
        need_logits: list[bool] = []
        params_list: list[SamplingParams] = []
        seq_indices: list[int] = []
        output_lens: list[int] = []

        first_flight = self._flights[0] if (ahead and self._flights) else None
        index_in_first: dict[RequestId, int] = (
            {rid: i for i, rid in enumerate(first_flight.request_ids)}
            if first_flight is not None
            else {}
        )

        for entry in entries:
            rid = RequestId(entry.request_id)
            meta = self._meta[rid]
            req_ids.append(rid)
            batch_rows.append(int(entry.row))
            rows_per_req.append(int(entry.rows))
            sp = int(entry.start_pos)
            start_pos.append(sp)
            need_logits.append(bool(entry.need_logits))
            params_list.append(meta.params)
            seq_indices.append(meta.sequence_index)
            output_lens.append(len(meta.output) + int(ahead))
            if entry.is_prefill:
                if meta.row < 0:
                    self._queue_delay = max(self._queue_delay, self._clock() - meta.arrival)
                meta.row = int(entry.row)
                meta.computed = sp
                if self._gate is not None:
                    # A preempted request computes its output again too.
                    total = meta.prompt_length + len(meta.output)
                    self._gate.planned(rid, left=PrefillWork.between(sp + int(entry.rows), total))
                tokens_list.append(meta.tokens_between(sp, sp + int(entry.rows)))
            elif ahead:
                tokens_list.append((placeholder_token(index_in_first[rid]),))
            else:
                if meta.pending is None:
                    raise EngineError(f"decode request {rid!r} has no pending token")
                tokens_list.append((meta.pending,))

        t_req_ids = tuple(req_ids)
        t_rows = tuple(rows_per_req)
        self._flights.append(
            _FlightMeta(
                step_id=int(plan.step_id),
                mode=mode,
                request_ids=t_req_ids,
                rows=t_rows,
                starts=tuple(start_pos),
            )
        )
        return StepInput(
            step_id=int(plan.step_id),
            mode=mode,
            request_ids=t_req_ids,
            batch_rows=tuple(batch_rows),
            rows_per_request=t_rows,
            start_positions=tuple(start_pos),
            tokens=tuple(tokens_list),
            need_logits=tuple(need_logits),
            sampling_params=tuple(params_list),
            table_updates=tuple(
                (int(g), int(r), int(a), int(b)) for g, r, a, b in plan.table_updates
            ),
            sequence_indices=tuple(seq_indices),
            output_lengths=tuple(output_lens),
            prompt_targets=tuple(
                prompt_targets(self._meta[rid], rows) if entry.is_prefill else ()
                for rid, rows, entry in zip(req_ids, t_rows, entries, strict=True)
            )
            if any(params.prompt_logprobs is not None for params in params_list)
            else (),
            prefill_count=int(plan.prefill_count) if mode is ForwardMode.MIXED else -1,
        )

    def schedule(self, lookahead: Mapping[RequestId, int] | None = None) -> StepInput | None:
        la = {str(k): int(v) for k, v in lookahead.items() if v > 0} if lookahead else None
        plan = self._core.schedule_step(self._now_us(), la, self._table_rows)
        take_preempted: Callable[[], list[tuple[str, int]]] | None = getattr(
            self._core, "take_preempted", None
        )
        if callable(take_preempted):
            for rid_str, target in take_preempted():
                rid = RequestId(rid_str)
                meta = self._meta.get(rid)
                if meta is not None:
                    meta.row = -1
                    meta.computed = 0
                    meta.pending = None
                if self._gate is not None:
                    self._gate.backlog.start(rid, left=PrefillWork.between(0, int(target)))
        self._drain_native_events(self._core.take_events())
        if plan is None:
            return None
        return self._plan_to_step(plan, ahead=False)

    def run_ahead(self, can_run: Callable[[RequestId], bool]) -> StepInput | None:
        if len(self._flights) != 1:
            return None
        first = self._flights[0]
        if first.mode is not ForwardMode.DECODE or first.advanced:
            return None
        blocked = [rid for rid in first.request_ids if not can_run(rid)]
        if blocked:
            return None
        plan = self._core.run_ahead_step(self._now_us(), None, self._table_rows)
        if plan is None:
            return None
        first.advanced = True
        return self._plan_to_step(plan, ahead=True)

    def retreat(self) -> None:
        if not self._flights or not self._flights[0].advanced:
            return
        if len(self._flights) != 1:
            raise EngineError("drop the newer step before retreating")
        self._core.retreat()
        self._flights[0].advanced = False

    def drop_ahead(self, step_id: int) -> None:
        if len(self._flights) != 2 or self._flights[-1].step_id != step_id:
            raise EngineError(f"step {step_id} is not a step planned ahead")
        self._core.drop_ahead(step_id)
        self._flights.pop()

    # -- step completion -------------------------------------------------------------------

    def update(self, output: StepOutput) -> None:
        if not self._flights:
            raise EngineError("update() called without a step in flight")
        flight = self._flights[0]
        if output.step_id != flight.step_id or output.request_ids != flight.request_ids:
            raise EngineError(f"update() got step {output.step_id}, expected {flight.step_id}")
        if output.error is not None:
            self._fail(flight, output.error)
            return

        native_events = self._core.update_step(
            flight.step_id, [list(tokens) for tokens in output.tokens], self._now_us()
        )
        self._retire(flight)
        for index, rid in enumerate(flight.request_ids):
            meta = self._meta.get(rid)
            if meta is not None:
                start = flight.starts[index]
                if output.prompt_logprobs:
                    meta.record_prompt_logprobs(start, output.prompt_logprobs[index])
                meta.computed = start + flight.rows[index]
        self._drain_native_events(native_events, output=output)
        self._record_stats(flight, emitted=sum(len(ev.token_ids) for ev in native_events))

    def _retire(self, flight: _FlightMeta) -> None:
        self._flights.pop(0)
        for rid in flight.request_ids:
            if rid in self._deferred:
                self._deferred.remove(rid)
                self._settled += 1

    def _fail(self, flight: _FlightMeta, error: ErrorInfo) -> None:
        if len(self._flights) != 1:
            raise EngineError("drop the newer step before failing the current step")
        self._core.fail_step(flight.step_id)
        self._retire(flight)
        self._drain_native_events(self._core.take_events(), error=error)
        self._record_stats(flight, emitted=0)

    def recover_from_oom(self, error: ErrorInfo) -> bool:
        if not self._flights:
            raise EngineError("recover_from_oom() called without a step in flight")
        self._fail(self._flights[0], error)
        return False

    def _drain_native_events(
        self,
        native_events: list[_NativeEventProto],
        *,
        output: StepOutput | None = None,
        error: ErrorInfo | None = None,
    ) -> None:
        lp_by_req = (
            {rid: output.logprobs[i] for i, rid in enumerate(output.request_ids)}
            if (output is not None and output.logprobs)
            else None
        )
        for ev in native_events:
            rid = RequestId(ev.request_id)
            reason = (
                _FINISH_MAP.get(ev.finish_reason.lower()) if ev.finish_reason is not None else None
            )
            meta = self._meta[rid]
            toks = tuple(int(t) for t in ev.token_ids)
            if toks:
                meta.output.extend(toks)
                meta.pending = toks[-1]
            if toks or reason is not None:
                self._unblock(rid)
            stop_reason: TokenId | None = None
            if reason is FinishReason.STOP and toks:
                stop_reason = toks[-1]
            lp = lp_by_req.get(rid) if lp_by_req is not None else None
            self._events.append(
                RequestEvent(
                    request_id=rid,
                    token_ids=toks,
                    finish_reason=reason,
                    stop_reason=stop_reason,
                    logprobs=lp,
                    cached_tokens=int(ev.cached_tokens),
                    prompt_logprobs=meta.take_prompt_logprobs(),
                    error=error if reason is FinishReason.ERROR else None,
                )
            )
            if reason is not None:
                self._meta.pop(rid)
                if self._gate is not None:
                    self._gate.ended(
                        rid, observe=reason in (FinishReason.STOP, FinishReason.LENGTH)
                    )
                if reason in (FinishReason.ERROR, FinishReason.TIMEOUT):
                    self._failed += 1
                elif reason is FinishReason.CANCELLED:
                    self._aborted += 1
                else:
                    self._finished += 1
                if any(rid in pending.request_ids for pending in self._flights):
                    self._deferred.add(rid)
                elif meta.row >= 0:
                    self._settled += 1

    def _record_stats(self, flight: _FlightMeta, *, emitted: int) -> None:
        snap = self._core.snapshot()
        self._last_stats = SchedulerStats(
            step_id=flight.step_id,
            mode=flight.mode,
            num_running=int(snap.num_running),
            num_waiting=int(snap.num_waiting) + sum(map(len, self._blocked.values())),
            num_preempted=int(snap.num_preempted),
            num_scheduled_tokens=sum(flight.rows),
            num_new_tokens=emitted,
            num_finished=self._finished,
            num_aborted=self._aborted,
            num_failed=self._failed,
            num_settled=self._settled,
            prefill_streak=int(snap.prefill_streak),
            max_queue_delay=self._queue_delay,
            kv_free_blocks=tuple(int(b) for b in snap.free_blocks),
        )

        self._finished = self._aborted = self._failed = self._settled = 0
        self._queue_delay = 0.0

    def take_events(self) -> list[RequestEvent]:
        out = self._events
        self._events = []
        return out

    def take_stats(self) -> SchedulerStats | None:
        stats = self._last_stats
        self._last_stats = None
        return stats
