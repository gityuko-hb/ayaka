"""Unit and CPU-engine tests for ReasoningBudget, ReasoningBudgetController, and build_controls."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from ayaka.configs.server import DEFAULT_REASONING_EFFORT_BUDGETS, ServerConfig
from ayaka.core.errors import ConfigError, InvalidRequestError
from ayaka.core.params import SamplingParams
from ayaka.core.reasoning import ReasoningBudget
from ayaka.core.request import GenerateRequest
from ayaka.core.types import RequestId
from ayaka.entrypoints.parsers.output import OutputFormat
from ayaka.entrypoints.render.reasoning import ReasoningEffort, ThinkingRequest
from ayaka.sampling.reasoning_budget import (
    BudgetPhase,
    ReasoningBudgetController,
    ReasoningBudgetRuntime,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


def _allowed_ids(mask: np.ndarray, vocab_size: int) -> list[int]:
    """Decode allowed token ids from a uint32 bitmask."""
    out: list[int] = []
    for tok in range(vocab_size):
        if int(mask[tok // 32]) & (1 << (tok % 32)):
            out.append(tok)
    return out


class TestReasoningBudgetContract:
    def test_validation(self) -> None:
        budget = ReasoningBudget(
            max_reasoning_tokens=16,
            open_token_ids=(10,),
            close_token_ids=(11,),
            starts_inside=False,
        )
        assert budget.max_reasoning_tokens == 16
        assert budget.close_token_ids == (11,)

        with pytest.raises(ValueError, match="max_reasoning_tokens"):
            ReasoningBudget(max_reasoning_tokens=-1, close_token_ids=(11,))
        with pytest.raises(InvalidRequestError, match="close_token_ids"):
            ReasoningBudget(max_reasoning_tokens=4, close_token_ids=())

    def test_server_config_effort_budgets(self) -> None:
        cfg = ServerConfig()
        assert cfg.reasoning_effort_budgets == DEFAULT_REASONING_EFFORT_BUDGETS
        assert cfg.reasoning_budget_for_effort("low") == 512
        assert cfg.reasoning_budget_for_effort("medium") == 2048
        assert cfg.reasoning_budget_for_effort("high") == 8192
        assert cfg.reasoning_budget_for_effort("max") == 16384
        assert cfg.reasoning_budget_for_effort("none") is None

        mapped = ServerConfig.from_mapping({"reasoning_effort_budgets": {"low": 64, "high": 1024}})
        assert mapped.reasoning_budget_for_effort("low") == 64
        assert mapped.reasoning_budget_for_effort("high") == 1024
        assert mapped.reasoning_budget_for_effort("medium") is None

        with pytest.raises(ConfigError, match="effort"):
            ServerConfig(reasoning_effort_budgets=(("turbo", 100),))
        with pytest.raises(ConfigError, match="duplicate"):
            ServerConfig(reasoning_effort_budgets=(("low", 10), ("low", 20)))


class TestReasoningBudgetController:
    def test_single_token_close_starts_inside_and_zero_budget(self) -> None:
        vocab = 128
        # max_reasoning_tokens=0 immediately forces </think> (token 42)
        zero = ReasoningBudgetController(
            ReasoningBudget(max_reasoning_tokens=0, close_token_ids=(42,), starts_inside=True),
            vocab,
        )
        assert zero.phase is BudgetPhase.FORCING_CLOSE
        assert zero.active
        mask = zero.mask()
        assert mask is not None
        assert _allowed_ids(mask, vocab) == [42]
        zero.accept_one(42)
        assert zero.phase is BudgetPhase.CLOSED
        assert not zero.active
        assert zero.mask() is None

        # max_reasoning_tokens=3 allows 3 free tokens, then forces 42, then frees
        ctrl = ReasoningBudgetController(
            ReasoningBudget(max_reasoning_tokens=3, close_token_ids=(42,), starts_inside=True),
            vocab,
        )
        for tok in (5, 6, 7):
            assert ctrl.phase is BudgetPhase.IN_REASONING
            assert ctrl.mask() is None
            ctrl.accept_one(tok)
        assert ctrl.reasoning_tokens == 3
        assert ctrl.phase is BudgetPhase.FORCING_CLOSE
        mask = ctrl.mask()
        assert mask is not None
        assert _allowed_ids(mask, vocab) == [42]
        ctrl.accept_one(42)
        assert ctrl.phase is BudgetPhase.CLOSED
        assert ctrl.mask() is None

    def test_natural_close_before_budget_never_masks(self) -> None:
        vocab = 64
        ctrl = ReasoningBudgetController(
            ReasoningBudget(
                max_reasoning_tokens=5,
                open_token_ids=(10,),
                close_token_ids=(11,),
                starts_inside=False,
            ),
            vocab,
        )
        assert ctrl.phase is BudgetPhase.BEFORE_OPEN
        ctrl.accept([10])
        assert ctrl.phase is BudgetPhase.IN_REASONING
        ctrl.accept([20, 21, 11])
        assert ctrl.phase is BudgetPhase.CLOSED
        assert ctrl.mask() is None
        assert ctrl.reasoning_tokens == 2

    def test_before_open_expires_when_turn_starts_with_answer_text(self) -> None:
        vocab = 64
        ctrl = ReasoningBudgetController(
            ReasoningBudget(
                max_reasoning_tokens=2,
                open_token_ids=(10,),
                close_token_ids=(11,),
                starts_inside=False,
            ),
            vocab,
        )
        # First token diverges from open marker -> permanently CLOSED; later <think> is literal text
        ctrl.accept([1, 10, 20, 21, 22])
        assert ctrl.phase is BudgetPhase.CLOSED
        assert ctrl.mask() is None

    def test_multi_token_open_and_close_markers_with_partial_prefix(self) -> None:
        vocab = 128
        # Open = (10, 11), Close = (20, 21, 22), budget = 3
        ctrl = ReasoningBudgetController(
            ReasoningBudget(
                max_reasoning_tokens=3,
                open_token_ids=(10, 11),
                close_token_ids=(20, 21, 22),
                starts_inside=False,
            ),
            vocab,
        )
        ctrl.accept([10, 11])
        assert ctrl.phase is BudgetPhase.IN_REASONING

        # Emit 2 normal tokens + partial close prefix token 20 on token #3 ->
        # controller must force ONLY the remaining close tokens (21, then 22), never duplicate 20!
        ctrl.accept([30, 31, 20])
        assert ctrl.phase is BudgetPhase.FORCING_CLOSE
        m1 = ctrl.mask()
        assert m1 is not None
        assert _allowed_ids(m1, vocab) == [21]
        ctrl.accept_one(21)
        assert ctrl.phase is BudgetPhase.FORCING_CLOSE
        m2 = ctrl.mask()
        assert m2 is not None
        assert _allowed_ids(m2, vocab) == [22]
        ctrl.accept_one(22)
        assert ctrl.phase is BudgetPhase.CLOSED
        assert ctrl.mask() is None

    def test_rollback_and_speculative_window_masks_are_exact(self) -> None:
        vocab = 128
        ctrl = ReasoningBudgetController(
            ReasoningBudget(
                max_reasoning_tokens=2,
                close_token_ids=(50, 51),
                starts_inside=True,
            ),
            vocab,
        )
        # Draft window [7, 8, 50, 51, 9]:
        # pos 0 (before 7): free
        # pos 1 (after 7): free
        # pos 2 (after 7, 8): FORCING_CLOSE -> 50
        # pos 3 (after 7, 8, 50): FORCING_CLOSE -> 51
        # pos 4 (after 7, 8, 50, 51): CLOSED -> free
        # pos 5 (after 7, 8, 50, 51, 9): CLOSED -> free
        masks = ctrl.window_masks([7, 8, 50, 51, 9])
        assert len(masks) == 6
        assert masks[0] is None
        assert masks[1] is None
        assert masks[2] is not None
        assert _allowed_ids(masks[2], vocab) == [50]
        assert masks[3] is not None
        assert _allowed_ids(masks[3], vocab) == [51]
        assert masks[4] is None
        assert masks[5] is None
        # Committed state must be untouched after window_masks!
        assert ctrl.phase is BudgetPhase.IN_REASONING
        assert ctrl.reasoning_tokens == 0

        # validate_tokens accepts valid speculative continuation and rejects budget violation
        assert ctrl.validate_tokens([7, 8, 50, 51, 9]) is True
        assert ctrl.validate_tokens([7, 8, 99]) is False
        assert ctrl.phase is BudgetPhase.IN_REASONING
        assert ctrl.reasoning_tokens == 0

        # Exact O(k) rollback restores state across phase transitions
        ctrl.accept([7, 8, 50, 51])
        assert ctrl.phase is BudgetPhase.CLOSED
        ctrl.rollback(2)
        assert ctrl.phase is BudgetPhase.FORCING_CLOSE
        assert ctrl.reasoning_tokens == 2
        m = ctrl.mask()
        assert m is not None
        assert _allowed_ids(m, vocab) == [50]
        ctrl.rollback(2)
        assert ctrl.phase is BudgetPhase.IN_REASONING
        assert ctrl.reasoning_tokens == 0


class TestLogitControlsAndEngineIntegration:
    def test_build_controls_zero_overhead_when_inactive_and_masks_when_forcing(self) -> None:
        pytest.importorskip("torch")
        from ayaka.sampling.logits import LogitRow, build_controls

        vocab = 64
        rid = RequestId("req-1")
        runtime = ReasoningBudgetRuntime()
        ctrl = ReasoningBudgetController(
            ReasoningBudget(max_reasoning_tokens=1, close_token_ids=(17,), starts_inside=True),
            vocab,
        )
        runtime.admit(rid, ctrl)
        rows = [LogitRow(rid, SamplingParams(), produced=0)]

        # Before reaching budget: build_controls returns None (zero overhead short path!)
        assert (
            build_controls(
                rows,
                vocab_size=vocab,
                eos_token_ids=(),
                penalties=None,
                device="cpu",
                reasoning_budgets=runtime,
            )
            is None
        )

        # After 1 reasoning token: build_controls produces a bitmask allowing ONLY token 17
        runtime.accept(rid, (3,))
        controls = build_controls(
            rows,
            vocab_size=vocab,
            eos_token_ids=(),
            penalties=None,
            device="cpu",
            reasoning_budgets=runtime,
        )
        assert controls is not None
        assert controls.bitmask is not None
        row_mask = controls.bitmask[0].numpy().view(np.uint32)
        assert _allowed_ids(row_mask, vocab) == [17]

        # After close token committed: back to None (zero overhead)
        runtime.accept(rid, (17,))
        assert (
            build_controls(
                rows,
                vocab_size=vocab,
                eos_token_ids=(),
                penalties=None,
                device="cpu",
                reasoning_budgets=runtime,
            )
            is None
        )

    def test_engine_forces_close_token_sequence_end_to_end(self, tmp_path: Path) -> None:
        pytest.importorskip("torch")
        from ayaka.configs.device import DeviceConfig
        from ayaka.configs.engine import EngineConfig
        from ayaka.configs.model_source import ModelSourceConfig
        from ayaka.engine.llm import LLM
        from ayaka.utils.dtypes import DType
        from tiny_model import tiny_tokenizer, write_tiny_gpt2

        checkpoint = write_tiny_gpt2(tmp_path / "tiny-gpt2")
        engine_cfg = EngineConfig(
            source=ModelSourceConfig(model=str(checkpoint.directory)),
            device=DeviceConfig(device="cpu", dtype=DType.FP32),
        )
        close_seq = (33, 34)  # ASCII '!' '"' inside tiny gpt2's 256-byte vocab
        budget = ReasoningBudget(
            max_reasoning_tokens=2,
            close_token_ids=close_seq,
            starts_inside=True,
        )
        with LLM.from_config(engine_cfg, tokenizer=tiny_tokenizer()) as llm:
            outputs = llm.generate(
                [
                    GenerateRequest(
                        request_id=RequestId("budget-e2e"),
                        prompt=(65, 66, 67),
                        sampling=SamplingParams(temperature=0.0, max_tokens=6),
                        reasoning_budget=budget,
                    )
                ]
            )
        assert isinstance(outputs, list)
        tokens = outputs[0].outputs[0].token_ids
        assert len(tokens) == 6
        # Tokens 2 and 3 MUST be the forced closing marker sequence (33, 34)
        # unless the model closed naturally earlier (index <= max_reasoning_tokens=2).
        assert any(tokens[i : i + 2] == close_seq for i in range(3)), (
            f"close sequence {close_seq} not emitted within budget of 2 tokens: {tokens}"
        )

    def test_serving_resolves_budget_from_effort_and_budget_tokens(self) -> None:
        pytest.importorskip("aiohttp")
        from ayaka.entrypoints.server.serving import Serving

        serving = Serving(
            ServerConfig(reasoning_effort_budgets=(("low", 256), ("high", 4096))),
            model_name="tiny",
        )
        serving.output_format = OutputFormat.resolve(reasoning="deepseek_r1")

        # Attach a minimal fake tokenizer for spelled marker encoding
        class _FakeTok:
            def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
                del add_special_tokens
                return [ord(ch) for ch in text]

        class _FakeTokService:
            tokenizer = _FakeTok()

        serving.tokenizer = _FakeTokService()  # type: ignore[assignment]

        # Effort lookup
        b_low = serving.reasoning_budget(ThinkingRequest(effort=ReasoningEffort.LOW))
        assert b_low is not None
        assert b_low.max_reasoning_tokens == 256
        assert b_low.close_token_ids == tuple(ord(c) for c in "</think>")

        # Explicit budget_tokens overrides effort
        b_explicit = serving.reasoning_budget(
            ThinkingRequest(enabled=True, effort=ReasoningEffort.HIGH, budget_tokens=1500)
        )
        assert b_explicit is not None
        assert b_explicit.max_reasoning_tokens == 1500

        # Disabled thinking returns None
        assert serving.reasoning_budget(ThinkingRequest(enabled=False, budget_tokens=1500)) is None
        assert serving.reasoning_budget(ThinkingRequest(effort=ReasoningEffort.NONE)) is None
        # Default (no budget, no effort) returns None
        assert serving.reasoning_budget(ThinkingRequest()) is None

    def test_oov_close_id_and_empty_open_when_not_starts_inside_are_rejected(self) -> None:
        with pytest.raises(InvalidRequestError, match="open_token_ids"):
            ReasoningBudget(max_reasoning_tokens=4, close_token_ids=(5,), starts_inside=False)
        budget = ReasoningBudget(max_reasoning_tokens=1, close_token_ids=(100,), starts_inside=True)
        with pytest.raises(InvalidRequestError, match="out-of-vocabulary"):
            ReasoningBudgetController(budget, vocab_size=64)

    def test_disjoint_constraint_and_budget_masks_never_produce_empty_row(self) -> None:
        torch = pytest.importorskip("torch")
        import numpy as np

        from ayaka.sampling.logits import LogitRow, _merge_window_masks, build_controls

        vocab = 64
        rid = RequestId("disjoint")
        budget_rt = ReasoningBudgetRuntime()
        budget_rt.admit(
            rid,
            ReasoningBudgetController(
                ReasoningBudget(max_reasoning_tokens=0, close_token_ids=(10,), starts_inside=True),
                vocab,
            ),
        )
        # Simulate an active constraint mask allowing ONLY token 20 (disjoint from close token 10)
        c_mask = np.zeros(2, dtype=np.uint32)
        c_mask[0] = np.uint32(1 << 20)
        structural: list[np.ndarray[tuple[int, ...], np.dtype[np.uint32]] | None] = [c_mask]
        row = LogitRow(
            request_id=rid,
            params=SamplingParams(max_tokens=4, allowed_token_ids=frozenset({20})),
            produced=0,
        )
        _merge_window_masks(structural, [row], budget_rt, None)
        assert structural[0] is not None
        assert bool(structural[0].any())
        assert _allowed_ids(structural[0], vocab) == [10]

        # Even when allowed_token_ids={20} contradicts close_token_ids=(10,), mask stays non-empty
        controls = build_controls(
            [row],
            vocab_size=vocab,
            eos_token_ids=(),
            penalties=None,
            device=torch.device("cpu"),
            reasoning_budgets=budget_rt,
        )
        assert controls is not None
        assert controls.bitmask is not None
        assert int(controls.bitmask.any().item()) == 1

    def test_grpc_generate_request_round_trips_reasoning_budget(self) -> None:
        from ayaka.entrypoints.grpc.messages import (
            decode_generate_request,
            encode_generate_request,
        )

        budget = ReasoningBudget(
            max_reasoning_tokens=512,
            open_token_ids=(10, 11),
            close_token_ids=(20, 21),
            starts_inside=False,
        )
        req = GenerateRequest(
            request_id=RequestId("grpc-rb"),
            prompt=(1, 2, 3),
            sampling=SamplingParams(max_tokens=32),
            reasoning_budget=budget,
        )
        restored = decode_generate_request(encode_generate_request(req))
        assert restored.reasoning_budget == budget
