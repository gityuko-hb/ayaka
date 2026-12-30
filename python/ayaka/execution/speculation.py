"""The speculative state of the requests a runner serves: who drafts, what, and why not.

:class:`SpeculationState` owns the proposer and the controller of a :class:`ModelRunner`, one
record per admitted request, the drafts planned for the next step and the reasons requests drafted
nothing, and the hooks a drafter with weights reads (the last hidden states, the features of
some layers). The runner delegates its ``admit_speculative``, ``commit_speculative``,
``release_speculative`` and ``plan_lookahead`` to it, and hands it each step's features.

A request with a grammar speculates: each row of its verify window is masked by the grammar after
the drafts before it (``ConstraintRuntime.window_masks``), a proposal is cut before the first token
the grammar refuses (``ConstraintRuntime.validate_tokens``), and only accepted tokens ever advance
the committed grammar state (``ConstraintRuntime.accept``, from the engine). A request with a
penalty does not speculate, because a penalty counts every earlier token, drafts included.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from ayaka.core.types import ForwardMode
from ayaka.execution.drafts import PlannedDraft
from ayaka.layers.context import FeatureSink
from ayaka.sampling.penalties import uses_penalties
from ayaka.speculative.confidence import DSparkGDNController
from ayaka.speculative.dflash import DFlashProposer
from ayaka.speculative.mtp import MTPProposer

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ayaka.configs.speculative import SpeculativeConfig
    from ayaka.core.params import SamplingParams
    from ayaka.core.types import RequestId, TokenId
    from ayaka.execution.graph import GraphRunner
    from ayaka.execution.inputs import InputBuilder
    from ayaka.sampling.reasoning_budget import ReasoningBudgetRuntime
    from ayaka.sampling.structured.runtime import ConstraintRuntime
    from ayaka.scheduler.step import StepInput, StepOutput
    from ayaka.speculative.policy import DraftController
    from ayaka.speculative.proposer import Proposal, Proposer

__all__ = ["SpeculationState"]

_LOG = logging.getLogger(__name__)

#: Draft tokens per round when no configuration says.
_DEFAULT_MAX_DRAFT_TOKENS = 8


@dataclass(slots=True)
class _RequestState:
    context_len: int
    disable_reason: str | None = None
    has_prediction: bool = False
    constrained: bool = False


class SpeculationState:
    """The proposer, the controller and the per-request draft state of one runner."""

    def __init__(
        self,
        constraints: ConstraintRuntime,
        *,
        reasoning_budgets: ReasoningBudgetRuntime | None = None,
        speculative: SpeculativeConfig | None = None,
        proposer: Proposer | None = None,
        controller: DraftController | None = None,
    ) -> None:
        self._constraints = constraints
        self._reasoning_budgets = reasoning_budgets
        self.speculative = speculative
        self._proposer = proposer
        self.controller = controller
        self.failed = False
        self._requests: dict[RequestId, _RequestState] = {}
        self.planned: dict[RequestId, PlannedDraft] = {}
        self.pending_disabled: dict[str, int] = {}
        self.needs_hidden = False
        self.feature_order: tuple[int, ...] = ()
        self.feature_sink: FeatureSink | None = None
        self._configure_hooks()

    def _configure_hooks(self) -> None:
        proposer = self._proposer
        self.needs_hidden = isinstance(proposer, MTPProposer) or bool(
            getattr(proposer, "needs_hidden", False)
        )
        order = tuple(getattr(proposer, "target_layer_ids", ()))
        self.feature_order = order
        self.feature_sink = FeatureSink(layer_ids=frozenset(order)) if order else None

    @property
    def proposer(self) -> Proposer | None:
        """The proposer, or ``None`` when there is none or it failed."""
        return None if self.failed else self._proposer

    @property
    def configured_proposer(self) -> Proposer | None:
        """The proposer as configured, even after it failed (it is still released)."""
        return self._proposer

    def replace(
        self,
        proposer: Proposer | None,
        controller: DraftController | None,
        speculative: SpeculativeConfig | None,
    ) -> None:
        """Install another proposer and controller; plans and counts start over."""
        self._proposer = proposer
        self.controller = controller
        if speculative is not None:
            self.speculative = speculative
        self.failed = False
        self.planned.clear()
        self.pending_disabled.clear()
        self._configure_hooks()

    def verify_graphs_captured(self, max_rows: int) -> None:
        """Let the controller choose windows up to the widest captured verify graph."""
        if self.controller is None:
            return
        if max_rows > 0:
            self.controller.max_allowed_rows = max_rows
        else:
            _LOG.warning("no verify CUDA graph bucket could be captured; verify steps run eagerly")

    def fail(self, where: str, exc: Exception) -> None:
        """Stop using the proposer for the life of the process; requests go on without drafts."""
        _LOG.warning("disabling speculative proposer after %s error: %s", where, exc)
        self.failed = True

    def admit(
        self,
        request_id: RequestId,
        prompt: Sequence[TokenId],
        *,
        sampling: SamplingParams,
        has_constraint: bool,
        prediction: Sequence[TokenId],
    ) -> None:
        """Register a request with the proposer and record whether it may draft."""
        proposer = self.proposer
        if proposer is None:
            return
        reason = "penalty" if uses_penalties(sampling) else None
        state = _RequestState(
            context_len=len(prompt),
            disable_reason=reason,
            has_prediction=bool(prediction),
            constrained=has_constraint,
        )
        self._requests[request_id] = state
        if reason is not None:
            return
        try:
            proposer.on_admit(
                request_id,
                prompt,
                prediction=prediction,
                allowed_tokens=sampling.allowed_token_ids,
            )
        except Exception as exc:
            self.fail("on_admit", exc)
            state.disable_reason = "proposer_error"

    def commit(self, request_id: RequestId, tokens: Sequence[TokenId]) -> None:
        """Feed committed tokens to the proposer; unverified drafts never enter."""
        state = self._requests.get(request_id)
        if state is None:
            return
        state.context_len += len(tokens)
        proposer = self.proposer
        if proposer is None or state.disable_reason is not None:
            return
        try:
            proposer.on_commit(request_id, tokens)
        except Exception as exc:
            self.fail("on_commit", exc)

    def release(self, request_id: RequestId) -> None:
        """Drop a request that finished or was aborted."""
        self._requests.pop(request_id, None)
        self.planned.pop(request_id, None)
        if self._proposer is not None:
            try:
                self._proposer.release(request_id)
            except Exception as exc:
                _LOG.warning("speculative proposer release failed for %r: %s", request_id, exc)

    def release_all(self) -> None:
        """Release every request (on shutdown)."""
        for request_id in tuple(self._requests):
            self.release(request_id)

    def plan(self) -> Mapping[RequestId, int]:
        """Ask the proposer and the controller for the draft rows of every request."""
        self.planned.clear()
        self.pending_disabled.clear()
        proposer = self.proposer
        if proposer is None or not self._requests:
            return {}
        max_k = (
            self.speculative.max_draft_tokens
            if self.speculative is not None
            else _DEFAULT_MAX_DRAFT_TOKENS
        )
        batch_size = len(self._requests)
        plan: dict[RequestId, int] = {}
        batched = None
        if isinstance(proposer, DFlashProposer) and batch_size > 1:
            eligible_ids = [
                rid for rid, state in self._requests.items() if state.disable_reason is None
            ]
            try:
                batched = proposer.propose_batch(eligible_ids, max_k)
            except Exception as exc:
                self.fail("propose_batch", exc)
                self._disabled("proposer_error")
                return {}
        eligible: list[tuple[RequestId, _RequestState, Proposal]] = []
        for request_id, state in tuple(self._requests.items()):
            if state.disable_reason is not None:
                self._disabled(state.disable_reason)
                continue
            try:
                proposal = (
                    proposer.propose(request_id, max_k) if batched is None else batched[request_id]
                )
            except Exception as exc:
                self.fail("propose", exc)
                self._disabled("proposer_error")
                break
            if proposal.tokens and state.constrained:
                proposal = self._grammar_prefix(request_id, proposal)
                if not proposal.tokens:
                    self._disabled("grammar")
                    continue
            if not proposal.tokens:
                self._disabled("no_proposal")
                continue
            eligible.append((request_id, state, proposal))

        if isinstance(self.controller, DSparkGDNController) and eligible:
            probs_batch = [self.controller.proposal_probs(prop, max_k) for _, _, prop in eligible]
            caps = [min(len(prop.tokens), max_k) for _, _, prop in eligible]
            ragged = self.controller.allocate_windows(probs_batch, max_k_per_request=caps)
            max_rows = self.controller.max_allowed_rows
            used_rows = batch_size
            for (request_id, _state, proposal), raw_k in zip(eligible, ragged.lengths, strict=True):
                k = max(0, min(raw_k, len(proposal.tokens), max_k))
                if max_rows is not None:
                    k = min(k, max(0, max_rows - used_rows))
                if k == 0:
                    self._disabled("controller")
                    continue
                used_rows += k
                self.planned[request_id] = PlannedDraft(proposal=proposal, requested_k=k)
                plan[request_id] = k
            return plan

        for request_id, state, proposal in eligible:
            if self.controller is not None:
                k = self.controller.choose_k(
                    proposal, max_k, batch_size=batch_size, context_len=state.context_len
                )
            else:
                k = min(len(proposal.tokens), max_k)
            k = max(0, min(k, len(proposal.tokens), max_k))
            if k == 0:
                self._disabled("controller")
                continue
            self.planned[request_id] = PlannedDraft(proposal=proposal, requested_k=k)
            plan[request_id] = k
        return plan

    def window_masked(self, step: StepInput, drafts: Sequence[Sequence[TokenId]]) -> bool:
        """Whether any row of a verify window has a grammar or reasoning-budget mask.

        A lazy grammar or reasoning budget may be free at the first row and start inside the
        drafts, so every row is checked, not only the first. A captured verify graph applies no
        mask, so such a window runs eagerly, where each row gets its mask.
        """
        constraints = self._constraints
        budgets = self._reasoning_budgets
        has_constraints = bool(len(constraints))
        has_budgets = budgets is not None and bool(len(budgets))
        if not has_constraints and not has_budgets:
            return False
        for index, request_id in enumerate(step.request_ids):
            given = drafts[index] if index < len(drafts) else ()
            if has_constraints and request_id in constraints:
                window = constraints.window_masks(request_id, given)
                if window is not None and any(mask is not None for mask in window):
                    return True
            if has_budgets and budgets is not None and request_id in budgets:
                window = budgets.window_masks(request_id, given)
                if window is not None and any(mask is not None for mask in window):
                    return True
        return False

    def capture_draft_graphs(self, builder: InputBuilder, pool: object) -> int:
        """Capture a drafter's own draft step in CUDA graphs; the bytes they took (0 for none)."""
        proposer = self.proposer
        if not isinstance(proposer, MTPProposer):
            return 0
        return proposer.capture_graphs(
            max_requests=builder.max_requests, max_blocks=builder.max_blocks, pool=pool
        )

    def notify(
        self,
        step: StepInput,
        output: StepOutput,
        hidden: torch.Tensor | None,
        graph: GraphRunner | None,
        *,
        builder: InputBuilder,
    ) -> None:
        """Hand a step's hidden states and layer features to a drafter that reads them.

        ``hidden`` is the final hidden state of every row (the multi-token-prediction drafter
        predicts from it). ``graph`` is the graph runner when the step replayed a graph (the
        features are in the graph's buffers), ``None`` when it ran eagerly (they are in
        :attr:`feature_sink`). The features are forgotten after the call.
        """
        proposer = self.proposer
        sink = self.feature_sink
        try:
            if isinstance(proposer, MTPProposer) and hidden is not None:
                block_tables = builder.active_block_tables(step)
                emitted = output.tokens if output.tokens else ((),) * step.num_requests
                if step.mode is ForwardMode.PREFILL:
                    proposer.observe_prefill(
                        step.request_ids,
                        step.start_positions,
                        step.rows_per_request,
                        emitted,
                        hidden,
                        block_tables,
                    )
                elif step.mode is ForwardMode.MIXED:
                    prefill = step.prefill_count
                    prefill_rows = sum(step.rows_per_request[:prefill])
                    proposer.observe_prefill(
                        step.request_ids[:prefill],
                        step.start_positions[:prefill],
                        step.rows_per_request[:prefill],
                        emitted[:prefill],
                        hidden[:prefill_rows],
                        block_tables[:prefill],
                    )
                    proposer.observe_decode_like(
                        step.request_ids[prefill:],
                        step.start_positions[prefill:],
                        step.rows_per_request[prefill:],
                        emitted[prefill:],
                        hidden[prefill_rows:],
                        block_tables[prefill:],
                    )
                else:
                    proposer.observe_decode_like(
                        step.request_ids,
                        step.start_positions,
                        step.rows_per_request,
                        emitted,
                        hidden,
                        block_tables,
                    )
            if (
                proposer is not None
                and self.feature_order
                and hasattr(proposer, "observe_features")
            ):
                if graph is not None:
                    feats = graph.features_view(self.feature_order, step.num_rows)
                elif sink is not None:
                    feats = torch.cat([sink.get(lid) for lid in self.feature_order], dim=-1)
                else:
                    feats = None
                if feats is not None:
                    emitted = output.tokens if output.tokens else ((),) * step.num_requests
                    proposer.observe_features(  # type: ignore[attr-defined]  # duck-typed block-drafter hook
                        step.request_ids,
                        step.start_positions,
                        step.rows_per_request,
                        emitted,
                        feats,
                    )
        except Exception as exc:
            self.fail("step update", exc)
        finally:
            if sink is not None:
                sink.clear()

    def _valid_draft_prefix(self, request_id: RequestId, tokens: Sequence[TokenId]) -> bool:
        if not self._constraints.validate_tokens(request_id, tokens):
            return False
        budgets = self._reasoning_budgets
        return True if budgets is None else budgets.validate_tokens(request_id, tokens)

    def _grammar_prefix(self, request_id: RequestId, proposal: Proposal) -> Proposal:
        """``proposal`` cut before its first token the request's grammar or budget refuses.

        A refused draft would be rejected by verification anyway (its row's mask excludes it);
        cutting it here saves the rows. ``validate_tokens`` leaves the committed state as it
        was, and a prefix of a valid continuation is valid, so a binary search finds the
        longest valid prefix.
        """
        tokens = proposal.tokens
        if self._valid_draft_prefix(request_id, tokens):
            return proposal
        valid, invalid = 0, len(tokens)
        while invalid - valid > 1:
            middle = (valid + invalid) // 2
            if self._valid_draft_prefix(request_id, tokens[:middle]):
                valid = middle
            else:
                invalid = middle
        return replace(proposal, tokens=tokens[:valid], probs=proposal.probs[:valid])

    def _disabled(self, reason: str) -> None:
        self.pending_disabled[reason] = self.pending_disabled.get(reason, 0) + 1
