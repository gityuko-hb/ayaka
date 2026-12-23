"""The runner and the scheduler together, on the tiny GPT-2, against the plain GPT-2 formulas.

The oracle is ``greedy_reference``: the formulas of GPT-2 over the whole sequence, with no cache,
re-run for every token. The runner sees the same requests in chunks and one token per step through
a paged cache, with two requests interleaved, and must choose exactly the same tokens.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from ayaka.core.errors import BackendError, ConfigError, EngineError
from ayaka.core.params import SamplingParams
from ayaka.core.request import TokenizedRequest
from ayaka.core.types import FinishReason, ForwardMode, RequestId
from ayaka.kvcache.sealkv import SEALKV_K4V2_CODEC, SealKVPool, SealKVSpec
from ayaka.kvcache.sealkv_manager import SealKVSessionManager
from ayaka.kvcache.storage.spec import KVGroup
from ayaka.utils.dtypes import DType

torch: Any = pytest.importorskip("torch")

from ayaka.execution.runner import ModelRunner  # noqa: E402
from tiny_model import (  # noqa: E402  # needs the importorskip above
    MAX_POSITIONS,
    TinyStack,
    build_tiny_stack,
    greedy_reference,
    tiny_gpt2_config,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayaka.core.types import TokenId
    from ayaka.scheduler.step import StepInput

pytestmark = pytest.mark.unit


def _request(
    name: str, prompt: Sequence[int], *, max_tokens: int, stop: frozenset[int] = frozenset()
) -> TokenizedRequest:
    return TokenizedRequest(
        request_id=RequestId(name),
        prompt_token_ids=tuple(prompt),
        sampling=SamplingParams(temperature=0.0, max_tokens=max_tokens, stop_token_ids=stop),
    )


def _prompt(seed: int, length: int) -> list[int]:
    generator = torch.Generator().manual_seed(seed)
    return [int(t) for t in torch.randint(32, 127, (length,), generator=generator)]


def _run(stack: TinyStack, *, max_steps: int = 500) -> dict[str, list[TokenId]]:
    """The engine loop in miniature; returns the tokens each request emitted."""
    emitted: dict[str, list[TokenId]] = {}
    for _ in range(max_steps):
        step = stack.scheduler.schedule()
        for event in stack.scheduler.take_events():
            emitted.setdefault(event.request_id, []).extend(event.token_ids)
        if step is None:
            return emitted
        stack.scheduler.update(stack.runner.execute(step))
        for event in stack.scheduler.take_events():
            emitted.setdefault(event.request_id, []).extend(event.token_ids)
        stack.kv.check_integrity()
    raise AssertionError("the loop did not finish")


def _build_sealkv_stack(
    *,
    max_tokens_per_step: int = 16,
    max_in_flight: int = 1,
) -> tuple[TinyStack, SealKVSessionManager]:
    cfg = tiny_gpt2_config(
        hidden_size=256,
        head_dim=64,
        num_attention_heads=4,
        num_kv_heads=4,
    )
    base = build_tiny_stack(
        num_blocks=32,
        max_running=2,
        max_tokens_per_step=max_tokens_per_step,
        block_size=16,
        config=cfg,
    )
    group = base.pool.group
    assert isinstance(group, KVGroup)
    sealkv_spec = SealKVSpec(
        num_layers=group.spec.num_layers,
        num_kv_heads=group.spec.num_kv_heads,
        head_dim=group.spec.head_dim,
        dtype=group.spec.dtype,
        layout=group.spec.layout,
        codec=SEALKV_K4V2_CODEC,
        sink_blocks=1,
        window_blocks=1,
    )
    sealkv_pool = SealKVPool(sealkv_spec, num_raw_blocks=16, num_sealed_blocks=16, device="cpu")
    sealkv_mgr = SealKVSessionManager(sealkv_pool, model_id="tiny-gpt2")
    runner = ModelRunner(
        base.model,
        [base.pool],
        base.kv.table,
        max_rows=ModelRunner.required_rows(
            token_budget=base.scheduler.token_budget,
            max_running=2,
            lookahead=3,
        ),
        device="cpu",
        sealkv_manager=sealkv_mgr,
        sealkv_layer_ids=group.layer_ids,
        max_in_flight=max_in_flight,
    )
    return replace(base, runner=runner), sealkv_mgr


class TestRequiredRows:
    def test_a_prefill_budget_larger_than_the_decode_window_wins(self) -> None:
        assert ModelRunner.required_rows(token_budget=64, max_running=4, lookahead=0) == 64

    def test_lookahead_gives_each_running_request_its_extra_rows(self) -> None:
        assert ModelRunner.required_rows(token_budget=4, max_running=4, lookahead=3) == 16

    def test_a_negative_lookahead_is_refused(self) -> None:
        with pytest.raises(ValueError, match="lookahead"):
            ModelRunner.required_rows(token_budget=64, max_running=4, lookahead=-1)


class TestAgainstTheReference:
    def test_chunk_without_logits_fences_pinned_inputs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stack = build_tiny_stack(max_tokens_per_step=8)
        stack.scheduler.add_request(_request("a", _prompt(5, 17), max_tokens=1))
        events: list[str] = []
        readback = stack.runner._readback
        monkeypatch.setattr(readback, "staged", lambda: events.append("record"))
        monkeypatch.setattr(readback, "wait_staged", lambda: events.append("wait"))
        _run(stack)
        assert events[:5] == ["wait", "record", "wait", "record", "wait"]

    def test_sealkv_chunk_without_logits_fences_before_model_and_seal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stack, sealkv_mgr = _build_sealkv_stack(max_tokens_per_step=16)
        prompt = _prompt(15, 48)
        rid = RequestId("a")
        stack.scheduler.add_request(_request("a", prompt, max_tokens=1))
        stack.runner.admit_sealkv(rid, prompt)

        events: list[str] = []
        readback = stack.runner._readback
        orig_build = stack.runner.builder.build
        orig_forward = stack.runner._model.forward
        orig_seal = sealkv_mgr.seal_eligible

        def trace_build(*args: Any, **kwargs: Any) -> Any:
            events.append("build")
            return orig_build(*args, **kwargs)

        def trace_forward(*args: Any, **kwargs: Any) -> Any:
            events.append("model")
            return orig_forward(*args, **kwargs)

        def trace_seal(*args: Any, **kwargs: Any) -> int:
            events.append("seal")
            return orig_seal(*args, **kwargs)

        monkeypatch.setattr(readback, "wait_staged", lambda: events.append("wait"))
        monkeypatch.setattr(readback, "staged", lambda: events.append("record"))
        monkeypatch.setattr(stack.runner.builder, "build", trace_build)
        monkeypatch.setattr(stack.runner._model, "forward", trace_forward)
        monkeypatch.setattr(sealkv_mgr, "seal_eligible", trace_seal)

        _run(stack)

        assert events == [
            "wait",
            "build",
            "record",
            "model",
            "seal",
            "wait",
            "build",
            "record",
            "model",
            "seal",
            "wait",
            "build",
            "model",
            "seal",
        ]
        assert sealkv_mgr.stats().total_sealed_transitions >= 1

    def test_sealkv_chunk_without_logits_with_ring_skips_readback_staged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stack, sealkv_mgr = _build_sealkv_stack(max_tokens_per_step=16, max_in_flight=2)
        prompt = _prompt(16, 48)
        rid = RequestId("a")
        stack.scheduler.add_request(_request("a", prompt, max_tokens=1))
        stack.runner.admit_sealkv(rid, prompt)

        ring = stack.runner._ensure_ring()
        events: list[str] = []
        readback = stack.runner._readback
        orig_build = stack.runner.builder.build
        orig_forward = stack.runner._model.forward
        orig_seal = sealkv_mgr.seal_eligible

        def trace_build(*args: Any, **kwargs: Any) -> Any:
            events.append("build")
            return orig_build(*args, **kwargs)

        def trace_forward(*args: Any, **kwargs: Any) -> Any:
            events.append("model")
            return orig_forward(*args, **kwargs)

        def trace_seal(*args: Any, **kwargs: Any) -> int:
            events.append("seal")
            return orig_seal(*args, **kwargs)

        monkeypatch.setattr(readback, "staged", lambda: events.append("readback_record"))
        monkeypatch.setattr(ring, "wait_builder_h2d", lambda: events.append("ring_wait"))
        monkeypatch.setattr(ring, "record_builder_h2d", lambda: events.append("ring_record"))
        monkeypatch.setattr(stack.runner.builder, "build", trace_build)
        monkeypatch.setattr(stack.runner._model, "forward", trace_forward)
        monkeypatch.setattr(sealkv_mgr, "seal_eligible", trace_seal)

        step = stack.scheduler.schedule()
        assert step is not None
        assert not any(step.need_logits)
        pending = stack.runner.launch_step(step)
        output = stack.runner.resolve(pending)
        stack.scheduler.update(output)

        assert output.error is None
        assert events == ["ring_wait", "build", "ring_record", "model", "seal"]
        assert "readback_record" not in events

    def test_one_request_with_one_chunk(self) -> None:
        stack = build_tiny_stack(max_tokens_per_step=64)
        prompt = _prompt(1, 9)
        stack.scheduler.add_request(_request("a", prompt, max_tokens=6))

        emitted = _run(stack)

        assert emitted["a"] == greedy_reference(stack.state, stack.config, prompt, 6)

    def test_chunked_prefill_matches_the_whole_prompt(self) -> None:
        stack = build_tiny_stack(max_tokens_per_step=5)  # 23 prompt tokens in five chunks
        prompt = _prompt(2, 23)
        stack.scheduler.add_request(_request("a", prompt, max_tokens=7))

        emitted = _run(stack)

        assert emitted["a"] == greedy_reference(stack.state, stack.config, prompt, 7)

    def test_two_interleaved_requests_each_match_their_own_reference(self) -> None:
        stack = build_tiny_stack(max_tokens_per_step=6)
        first, second = _prompt(3, 14), _prompt(4, 19)
        stack.scheduler.add_request(_request("a", first, max_tokens=9))
        stack.scheduler.add_request(_request("b", second, max_tokens=5))

        steps: list[StepInput] = []
        emitted: dict[str, list[TokenId]] = {}
        while (step := stack.scheduler.schedule()) is not None:
            steps.append(step)
            stack.scheduler.update(stack.runner.execute(step))
            for event in stack.scheduler.take_events():
                emitted.setdefault(event.request_id, []).extend(event.token_ids)

        assert emitted["a"] == greedy_reference(stack.state, stack.config, first, 9)
        assert emitted["b"] == greedy_reference(stack.state, stack.config, second, 5)
        # The point of the test: some step really carried both requests, and prefill was chunked.
        assert any(step.num_requests == 2 and step.mode is ForwardMode.DECODE for step in steps)
        assert sum(step.mode is ForwardMode.PREFILL for step in steps) > 2

    def test_a_request_that_stops_on_a_token_ends_with_that_token(self) -> None:
        stack = build_tiny_stack(max_tokens_per_step=8)
        prompt = _prompt(5, 6)
        expected = greedy_reference(stack.state, stack.config, prompt, 8)
        stop = expected[3]
        stack.scheduler.add_request(_request("a", prompt, max_tokens=8, stop=frozenset({stop})))

        emitted = _run(stack)

        assert emitted["a"] == expected[: expected.index(stop) + 1]
        stack.kv.check_integrity()

    def test_a_request_that_reuses_a_freed_row_and_blocks_is_still_right(self) -> None:
        stack = build_tiny_stack(max_running=1, max_tokens_per_step=8)
        first, second = _prompt(6, 11), _prompt(7, 13)
        stack.scheduler.add_request(_request("a", first, max_tokens=4))
        stack.scheduler.add_request(_request("b", second, max_tokens=4))

        emitted = _run(stack)

        assert emitted["a"] == greedy_reference(stack.state, stack.config, first, 4)
        assert emitted["b"] == greedy_reference(stack.state, stack.config, second, 4)


class TestFixedBuffers:
    def test_no_input_buffer_moves_across_steps(self) -> None:
        stack = build_tiny_stack(max_tokens_per_step=5)
        stack.scheduler.add_request(_request("a", _prompt(8, 13), max_tokens=5))
        stack.scheduler.add_request(_request("b", _prompt(9, 8), max_tokens=5))
        buffers = stack.runner.builder.buffers
        before = {name: tensor.data_ptr() for name, tensor in buffers.items()}

        steps = 0
        while (step := stack.scheduler.schedule()) is not None:
            stack.scheduler.update(stack.runner.execute(step))
            stack.scheduler.take_events()
            steps += 1
            assert {n: t.data_ptr() for n, t in stack.runner.builder.buffers.items()} == before

        assert steps > 6
        assert before.keys() >= {"tokens", "block_table", "block_rows", "seeds", "sampled"}

    def test_the_inputs_of_a_step_are_views_of_the_buffers(self) -> None:
        stack = build_tiny_stack(max_tokens_per_step=64)
        stack.scheduler.add_request(_request("a", _prompt(10, 7), max_tokens=2))
        step = stack.scheduler.schedule()
        assert step is not None

        inputs = stack.runner.builder.build(step)

        buffers = stack.runner.builder.buffers
        assert inputs.token_ids.data_ptr() == buffers["tokens"].data_ptr()
        assert inputs.sampled.data_ptr() == buffers["sampled"].data_ptr()
        assert inputs.sampling.seeds.data_ptr() == buffers["seeds"].data_ptr()
        assert inputs.token_ids.tolist() == list(step.tokens[0])

    def test_a_step_larger_than_the_buffers_is_refused(self) -> None:
        stack = build_tiny_stack(max_tokens_per_step=64)
        stack.scheduler.add_request(_request("a", _prompt(11, 20), max_tokens=2))
        step = stack.scheduler.schedule()
        assert step is not None
        small = build_tiny_stack(max_tokens_per_step=4, max_running=1)

        with pytest.raises(EngineError, match="buffers hold"):
            small.runner.builder.build(step)


class TestBlockTableMirror:
    def test_the_device_mirror_follows_the_host_table(self) -> None:
        stack = build_tiny_stack(max_tokens_per_step=5, max_running=3)
        for index, length in enumerate((9, 14, 6)):
            stack.scheduler.add_request(
                _request(str(index), _prompt(20 + index, length), max_tokens=6)
            )
        mirror = stack.runner.builder.buffers["block_table"]

        while (step := stack.scheduler.schedule()) is not None:
            stack.scheduler.update(stack.runner.execute(step))
            stack.scheduler.take_events()
            for row in step.batch_rows:
                host = torch.from_numpy(stack.kv.table.rows[0, row])
                # The step just ran with this mirror; a request that is still running must match.
                if stack.kv.table.lengths[0, row]:
                    assert mirror[row].tolist() == host.tolist()

    def test_a_failed_build_makes_the_next_step_copy_the_whole_table(self) -> None:
        stack = build_tiny_stack(max_tokens_per_step=8)
        prompt = _prompt(30, 6)
        stack.scheduler.add_request(_request("a", prompt, max_tokens=3))
        step = stack.scheduler.schedule()
        assert step is not None
        with pytest.raises(EngineError):
            stack.runner.builder.build(step, drafts=[(1, 2)])  # the step has no draft rows
        # Pretend the updates of the failed build never reached the device.
        stack.runner.builder.buffers["block_table"].zero_()

        output = stack.runner.execute(step)

        assert output.error is None
        assert output.tokens == ((greedy_reference(stack.state, stack.config, prompt, 1)[0],),)


class TestMultiRowWindows:
    """A decode request with draft rows, built by hand: the shape a draft proposer will use."""

    def _decoding(self) -> tuple[TinyStack, list[int], list[int]]:
        stack = build_tiny_stack(max_tokens_per_step=64)
        prompt = _prompt(40, 10)
        expected = greedy_reference(stack.state, stack.config, prompt, 8)
        stack.scheduler.add_request(_request("a", prompt, max_tokens=8))
        first = stack.scheduler.schedule()
        assert first is not None
        stack.scheduler.update(stack.runner.execute(first))
        stack.scheduler.take_events()
        return stack, prompt, expected

    def test_correct_drafts_are_all_accepted(self) -> None:
        stack, _, expected = self._decoding()
        step = stack.scheduler.schedule({RequestId("a"): 3})
        assert step is not None
        assert step.mode is ForwardMode.VERIFY
        assert step.rows_per_request == (4,)

        output = stack.runner.execute(step, drafts=[expected[1:4]])

        # The pending token is expected[0]; row j draws expected[j + 1], and every draft matched.
        assert output.tokens == (tuple(expected[1:5]),)
        assert output.accepted == (3,)

    def test_a_wrong_draft_stops_acceptance_at_the_first_mismatch(self) -> None:
        stack, _, expected = self._decoding()
        step = stack.scheduler.schedule({RequestId("a"): 3})
        assert step is not None
        wrong = (expected[1], (expected[2] + 1) % 300, expected[3])

        output = stack.runner.execute(step, drafts=[wrong])

        assert output.tokens == (tuple(expected[1:3]),)
        assert output.accepted == (1,)

    def test_a_missing_draft_is_filled_and_the_output_is_still_the_plain_one(self) -> None:
        stack, _, expected = self._decoding()
        step = stack.scheduler.schedule({RequestId("a"): 2})
        assert step is not None

        output = stack.runner.execute(step)

        assert output.tokens[0][: 1 + output.accepted[0]] == tuple(
            expected[1 : 2 + output.accepted[0]]
        )

    def test_verified_steps_finish_with_the_plain_decoding_tokens(self) -> None:
        stack, prompt, expected = self._decoding()
        emitted: list[int] = [expected[0]]
        reason: FinishReason | None = None
        while reason is None:
            step = stack.scheduler.schedule({RequestId("a"): 2})
            assert step is not None
            # Drafts taken from the reference: the best a proposer could do.
            have = len(emitted)
            drafts = [expected[have : have + step.draft_slots[0]]]
            stack.scheduler.update(stack.runner.execute(step, drafts=drafts))
            for event in stack.scheduler.take_events():
                emitted.extend(event.token_ids)
                reason = event.finish_reason

        assert emitted == expected
        assert reason is FinishReason.LENGTH
        assert len(prompt) + len(emitted) <= MAX_POSITIONS


class TestStepErrors:
    def test_a_backend_error_becomes_a_step_error_and_the_engine_goes_on(self) -> None:
        stack = build_tiny_stack(max_tokens_per_step=64)
        prompt = _prompt(50, 6)
        stack.scheduler.add_request(_request("a", prompt, max_tokens=3))
        step = stack.scheduler.schedule()
        assert step is not None
        # The step reaches the runner without its table updates, so the mirror is empty and the
        # backend refuses a request whose blocks are the padding block.

        output = stack.runner.execute(replace(step, table_updates=()))

        assert output.error is not None
        assert output.error.code == "backend_error"
        stack.scheduler.update(output)
        [event] = stack.scheduler.take_events()
        assert event.finish_reason is FinishReason.ERROR
        stack.kv.check_integrity()

    @pytest.mark.parametrize("fail_in", ["build", "model"])
    def test_backend_error_fences_readback_when_ring_is_none(
        self, monkeypatch: pytest.MonkeyPatch, fail_in: str
    ) -> None:
        stack = build_tiny_stack(max_tokens_per_step=64)
        stack.scheduler.add_request(_request("a", _prompt(51, 6), max_tokens=2))
        step = stack.scheduler.schedule()
        assert step is not None
        assert any(step.need_logits)

        events: list[str] = []
        monkeypatch.setattr(stack.runner._readback, "staged", lambda: events.append("record"))

        def raise_backend(*args: Any, **kwargs: Any) -> Any:
            raise BackendError("boom")

        if fail_in == "build":
            monkeypatch.setattr(stack.runner.builder, "build", raise_backend)
        else:
            monkeypatch.setattr(stack.runner._model, "forward", raise_backend)

        output = stack.runner.execute(step)

        assert output.error is not None
        assert output.error.code == "backend_error"
        assert events == ["record"]

    @pytest.mark.parametrize("fail_in", ["build", "model"])
    def test_backend_error_fences_ring_when_ring_is_active(
        self, monkeypatch: pytest.MonkeyPatch, fail_in: str
    ) -> None:
        stack = build_tiny_stack(max_tokens_per_step=64)
        stack.scheduler.add_request(_request("a", _prompt(52, 6), max_tokens=2))
        step = stack.scheduler.schedule()
        assert step is not None

        ring = stack.runner._ensure_ring()
        events: list[str] = []
        monkeypatch.setattr(stack.runner._readback, "staged", lambda: events.append("readback"))
        monkeypatch.setattr(ring, "record_builder_h2d", lambda: events.append("ring_record"))

        def raise_backend(*args: Any, **kwargs: Any) -> Any:
            raise BackendError("boom")

        if fail_in == "build":
            monkeypatch.setattr(stack.runner.builder, "build", raise_backend)
        else:
            monkeypatch.setattr(stack.runner._model, "forward", raise_backend)

        pending = stack.runner.launch_step(step)
        output = stack.runner.resolve(pending)

        assert output.error is not None
        assert output.error.code == "backend_error"
        assert events == ["ring_record"]


def test_full_queue_rejects_launch_before_input_staging(monkeypatch: pytest.MonkeyPatch) -> None:
    stack = build_tiny_stack(max_tokens_per_step=64)
    scheduler, runner = stack.scheduler, stack.runner
    prompt = _prompt(31, 7)
    scheduler.add_request(_request("a", prompt, max_tokens=5))
    prefill = scheduler.schedule()
    assert prefill is not None
    scheduler.update(runner.execute(prefill))
    first = scheduler.schedule()
    assert first is not None
    launched = runner.launch(first)
    ahead = scheduler.run_ahead(runner.can_run_ahead)
    assert ahead is not None
    second = runner.launch(ahead)

    rng = torch.random.get_rng_state().clone()
    table = stack.kv.table.rows.copy()
    cache = [(buf.k.clone(), buf.v.clone()) for buf in runner.kv_buffers.values()]

    def unexpected_staging(*args: object, **kwargs: object) -> None:
        pytest.fail("full queue reached input staging")

    with monkeypatch.context() as patch:
        patch.setattr(type(runner.builder), "build", unexpected_staging)
        with pytest.raises(EngineError, match="unread"):
            runner.launch(ahead)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert (stack.kv.table.rows == table).all()
    for buf, (keys, values) in zip(runner.kv_buffers.values(), cache, strict=True):
        torch.testing.assert_close(buf.k, keys, equal_nan=True)
        torch.testing.assert_close(buf.v, values, equal_nan=True)
    with pytest.raises(EngineError, match="oldest"):
        runner.collect(second)
    scheduler.update(runner.collect(launched))
    scheduler.update(runner.collect(second))
    with pytest.raises(EngineError, match="oldest"):
        runner.collect(launched)
    next_step = scheduler.schedule()
    assert next_step is not None
    scheduler.update(runner.collect(runner.launch(next_step)))
    stack.kv.check_integrity()
    assert _run(stack)["a"] == greedy_reference(stack.state, stack.config, prompt, 5)


def test_sealkv_graph_auto_keeps_eager_without_native_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from ayaka.ops.backends.cuda import kernels

    runner = build_tiny_stack().runner
    spec = SealKVSpec(num_layers=1, num_kv_heads=1, head_dim=64, dtype=DType.BF16)
    monkeypatch.setattr(runner, "_device", torch.device("cuda", 0))
    monkeypatch.setattr(runner, "_sealkv_manager", SimpleNamespace(spec=spec))
    monkeypatch.setattr(kernels, "is_available", lambda: False)
    # Plenty of free VRAM: auto mode must still keep eager because torch-fallback graphs are slower.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (16 * 1024**3, 24 * 1024**3))

    assert runner.capture_graphs((1, 2, 4), allow_eager_fallback=True) == []


@pytest.mark.parametrize(("free", "expected"), [(0, ()), (8, (1,)), (32, (1, 2, 4))])
def test_sealkv_graph_fallback_respects_workspace(
    monkeypatch: pytest.MonkeyPatch, free: int, expected: tuple[int, ...]
) -> None:
    from types import SimpleNamespace

    from ayaka.execution import runner as runner_module
    from ayaka.ops.backends.cuda import kernels

    runner = build_tiny_stack().runner
    spec = SealKVSpec(num_layers=1, num_kv_heads=1, head_dim=64, dtype=DType.BF16)
    tokens = runner.builder.max_blocks * spec.block_size
    kv_elements = tokens * spec.num_kv_heads * spec.head_dim
    row_bytes = (
        44 + spec.dtype.nbytes(1)
    ) * kv_elements + 8 * tokens * runner.model.config.num_attention_heads
    monkeypatch.setattr(runner, "_device", torch.device("cuda", 0))
    monkeypatch.setattr(runner, "_sealkv_manager", SimpleNamespace(spec=spec))
    monkeypatch.setattr(kernels, "is_available", lambda: False)
    # free_bytes = free * row_bytes // 2 -> budget = free // 4 = free * row_bytes // 8.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free * row_bytes // 2, 2**30))
    if not expected:
        assert runner.capture_graphs((1, 2, 4), allow_eager_fallback=True) == []
        with pytest.raises(ConfigError) as exc_info:
            runner.capture_graphs((1, 2, 4), allow_eager_fallback=False)
        assert exc_info.value.code == "GRAPH_BUCKETS_INVALID"
        return

    class CapturedError(Exception):
        pass

    def capture(*args: Any, **kwargs: Any) -> None:
        assert tuple(kwargs["buckets"]) == expected
        raise CapturedError

    monkeypatch.setattr(runner_module, "GraphRunner", capture)
    with pytest.raises(CapturedError):
        runner.capture_graphs((1, 2, 4), allow_eager_fallback=False)


def test_sealkv_graph_allows_8b_8k_workspace_without_256mib_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from ayaka.execution import runner as runner_module
    from ayaka.ops.backends.cuda import kernels

    runner = build_tiny_stack().runner
    spec = SealKVSpec(num_layers=32, num_kv_heads=8, head_dim=128, dtype=DType.BF16)
    monkeypatch.setattr(runner, "_device", torch.device("cuda", 0))
    monkeypatch.setattr(
        runner.model,
        "config",
        replace(runner.model.config, num_attention_heads=32, num_kv_heads=8, head_dim=128),
    )
    monkeypatch.setattr(runner.builder, "_graph_rows", (torch.zeros((1, 512), dtype=torch.int32),))
    monkeypatch.setattr(runner, "_sealkv_manager", SimpleNamespace(spec=spec))
    monkeypatch.setattr(kernels, "is_available", lambda: False)
    # 16 GiB free VRAM on a 24 GiB L4 -> budget = 4 GiB; 8B 8K per_row is ~370 MiB (> 256 MiB).
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (16 * 1024**3, 24 * 1024**3))

    captured_buckets: list[tuple[int, ...]] = []

    class CapturedError(Exception):
        pass

    def capture(*args: Any, **kwargs: Any) -> None:
        captured_buckets.append(tuple(kwargs["buckets"]))
        raise CapturedError

    monkeypatch.setattr(runner_module, "GraphRunner", capture)
    with pytest.raises(CapturedError):
        runner.capture_graphs((1, 2, 4, 8, 16), allow_eager_fallback=False)
    assert captured_buckets == [(1, 2, 4, 8)]


def test_sealkv_graph_non_cuda_device_skips_mem_get_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from ayaka.ops.backends.cuda import kernels

    runner = build_tiny_stack().runner
    spec = SealKVSpec(num_layers=1, num_kv_heads=1, head_dim=64, dtype=DType.BF16)
    monkeypatch.setattr(runner, "_sealkv_manager", SimpleNamespace(spec=spec))
    monkeypatch.setattr(kernels, "is_available", lambda: False)

    def fail_mem_get_info(device: object) -> tuple[int, int]:
        raise AssertionError(f"mem_get_info should not be called on non-CUDA device {device}")

    monkeypatch.setattr(torch.cuda, "mem_get_info", fail_mem_get_info)
    with pytest.raises(ConfigError) as exc_info:
        runner.capture_graphs((1, 2))
    assert exc_info.value.code in ("GRAPH_NEEDS_CUDA", "GRAPH_NEEDS_GRAPH_SAFE_OPS")


def test_sealkv_graph_explicit_cuda_graph_raises_when_workspace_exceeds_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from ayaka.ops.backends.cuda import kernels

    runner = build_tiny_stack().runner
    spec = SealKVSpec(num_layers=1, num_kv_heads=1, head_dim=64, dtype=DType.BF16)
    monkeypatch.setattr(runner, "_device", torch.device("cuda", 0))
    monkeypatch.setattr(runner, "_sealkv_manager", SimpleNamespace(spec=spec))
    monkeypatch.setattr(kernels, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0, 2**30))

    assert runner.capture_graphs((1, 2, 4), allow_eager_fallback=True) == []
    with pytest.raises(ConfigError) as exc_info:
        runner.capture_graphs((1, 2, 4), allow_eager_fallback=False)
    assert exc_info.value.code == "GRAPH_BUCKETS_INVALID"
