"""Runs one step on the model: build the inputs, forward, sample, answer the scheduler.

:class:`ModelRunner` is the executor half of the engine loop::

    step = scheduler.schedule(runner.plan_lookahead())
    output = runner.execute(step)          # or launch_step(step) + resolve(pending)
    scheduler.update(output)

It owns :class:`~ayaka.execution.inputs.InputBuilder`, the sampler, per-request penalty counts and
output constraints (:attr:`penalties`, :attr:`constraints`), and optional CUDA graphs
(:class:`~ayaka.execution.graph.GraphRunner`) plus :class:`RingStaging` for multi-in-flight async
overlap.

With asynchronous scheduling a plain decode step is split in two: :meth:`ModelRunner.launch` queues
it and returns, :meth:`ModelRunner.collect` waits for its tokens (:mod:`ayaka.execution.pipeline`).
Between the two the engine plans and launches the next step, whose placeholder input tokens are
copied from the sampled buffer on the device.

This module imports torch. Import it through ``ayaka.execution``, which loads it on first use.
"""

from __future__ import annotations

import gc
import logging
import time
from collections import OrderedDict
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from ayaka.core.errors import BackendError, ConfigError, EngineError, OutOfMemoryError
from ayaka.core.types import ForwardMode
from ayaka.execution.answers import answer_step, answer_verify, logit_rows
from ayaka.execution.async_overlap import PendingStep, RingStaging
from ayaka.execution.drafts import (
    observe_decode,
    observe_step,
    prepare_step_drafts,
)
from ayaka.execution.graph import GraphRunner, make_flashcore_layer_end_hook
from ayaka.execution.inputs import InputBuilder
from ayaka.execution.layer_grouped_prefill import (
    LayerGroup,
    LayerGroupedPrefillPlan,
    plan_layer_grouped_prefill,
    run_layer_grouped_prefill,
)
from ayaka.execution.measurement import draw_for_measurement
from ayaka.execution.multimodal import prepare_multimodal_inputs
from ayaka.execution.piecewise_graph import PiecewiseDecoder
from ayaka.execution.pipeline import LaunchedStep, Readback
from ayaka.execution.prefill_states import prepare_prefill_states, save_prefill_checkpoints
from ayaka.execution.prompt_logprobs import prompt_logprobs
from ayaka.execution.speculation import SpeculationState
from ayaka.kvcache.storage.pool import KVPool, LatentKVPool
from ayaka.layers.context import ForwardContext, StateCheckpointCapture
from ayaka.sampling.logits import build_controls, needs_controls
from ayaka.sampling.penalties import PenaltyStates
from ayaka.sampling.reasoning_budget import ReasoningBudgetRuntime
from ayaka.sampling.sampler import Sampler
from ayaka.sampling.structured.runtime import ConstraintRuntime
from ayaka.scheduler.step import StepOutput
from ayaka.speculative.proposer import KVReadingProposer
from ayaka.utils.torch_memory import empty_cache
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    import numpy as np
    from numpy.typing import NDArray

    from ayaka.configs.speculative import SpeculativeConfig
    from ayaka.core.outputs import TokenLogprob
    from ayaka.core.params import SamplingParams
    from ayaka.core.types import RequestId, TokenId
    from ayaka.execution.graph import CapturedBucket
    from ayaka.execution.staged import ModelInputs
    from ayaka.kvcache.sealkv_manager import SealKVSessionManager, SealKVStepAdapter
    from ayaka.kvcache.state_slots import StateCheckpointStore
    from ayaka.kvcache.state_verify import LinearVerifyScratch
    from ayaka.kvcache.storage.pool import RecurrentStatePool
    from ayaka.kvcache.table import BlockTable
    from ayaka.layers.embedding.pruned import PrunedHead
    from ayaka.models.base import CausalLM
    from ayaka.ops.kvcache import KVBuffers, LatentKVBuffers, SealKVStepView
    from ayaka.ops.linear_attention import (
        LinearVerifyStepView,
        RecurrentStateBuffers,
    )
    from ayaka.sampling.logits import LogitControls
    from ayaka.scheduler.step import StepInput
    from ayaka.speculative.policy import DraftController
    from ayaka.speculative.proposer import Proposer

__all__ = ["ModelRunner"]


class ModelRunner:
    """Executes :class:`~ayaka.scheduler.step.StepInput` steps on one model and one cache.

    Args:
        model: The model, with its weights loaded; its ``ops`` are the backend the step uses.
        pools: The cache tensors, one pool per KV group. Exactly one group runs today.
        table: The host block table the scheduler writes; the runner mirrors it on the device.
        max_rows: Most rows (tokens) one step can have: at least the scheduler's prefill budget
            and its running requests times one plus the look-ahead.
        device: The device of the model and the cache.
        eos_token_ids: The model's end-of-sequence ids, which ``min_tokens`` bans until enough
            tokens exist.

    Raises:
        EngineError: If the model has more than one KV group.
    """

    @staticmethod
    def required_rows(*, token_budget: int, max_running: int, lookahead: int = 0) -> int:
        """Rows the fixed input buffers must hold for the largest step.

        A prefill step carries at most ``token_budget`` rows; a decode step carries one
        row per running request plus, with a draft proposer, ``lookahead`` draft rows.

        Args:
            token_budget: Largest number of tokens a prefill step may carry.
            max_running: Most requests that run at once.
            lookahead: Draft rows per request the runner may ask for; ``0`` today.

        Raises:
            TypeError: If a value is not an ``int``.
            ValueError: If a value is below zero (one for the two limits).
        """
        return max(
            require_int(token_budget, "token_budget", minimum=1),
            require_int(max_running, "max_running", minimum=1)
            * (1 + require_int(lookahead, "lookahead")),
        )

    def __init__(
        self,
        model: CausalLM,
        pools: Sequence[KVPool | LatentKVPool],
        table: BlockTable,
        *,
        max_rows: int,
        device: torch.device | str,
        eos_token_ids: Collection[TokenId] = (),
        state_pool: RecurrentStatePool | None = None,
        state_checkpoints: StateCheckpointStore | None = None,
        sealkv_manager: SealKVSessionManager | None = None,
        sealkv_layer_ids: Sequence[int] = (),
        verify_scratch: LinearVerifyScratch | None = None,
        release_vision_after_prefill: bool = False,
        speculative: SpeculativeConfig | None = None,
        proposer: Proposer | None = None,
        controller: DraftController | None = None,
        max_in_flight: int = 1,
        piecewise_graph: bool = False,
        sphere_blocks: int = 0,
        share_prefixes: bool = False,
    ) -> None:
        self._model = model
        self._sampler = Sampler(model.ops.sampling)
        self._device = torch.device(device)
        self._eos = frozenset(eos_token_ids)
        self._vocab = model.config.vocab_size
        self._penalties = PenaltyStates(self._vocab, self._device)
        self._constraints = ConstraintRuntime()
        self._reasoning_budgets = ReasoningBudgetRuntime()
        self._buffers: dict[int, KVBuffers] = {}
        self._latent_buffers: dict[int, LatentKVBuffers] = {}
        self._group_layers: tuple[tuple[int, ...], ...] = tuple(
            pool.group.layer_ids for pool in pools
        )
        for pool in pools:
            if isinstance(pool, LatentKVPool):
                for layer_id in pool.group.layer_ids:
                    self._latent_buffers[layer_id] = pool.buffers(layer_id)
            else:
                for layer_id in pool.group.layer_ids:
                    self._buffers[layer_id] = pool.buffers(layer_id)
        self._state_pool = state_pool
        self._state_checkpoints = state_checkpoints
        self._sealkv_manager = sealkv_manager
        self._sealkv_layer_id_to_idx: dict[int, int] = {
            lid: idx for idx, lid in enumerate(sealkv_layer_ids)
        }
        self._verify_scratch = verify_scratch
        self._slot_by_request: dict[RequestId, int] = {}
        self._release_vision_after_prefill = release_vision_after_prefill
        self._state_buffers: dict[int, RecurrentStateBuffers] = {}
        if state_pool is not None:
            for layer_id in state_pool.group.layer_ids:
                self._state_buffers[layer_id] = state_pool.buffers(layer_id)
        spec = pools[0].group.spec
        self._builder = InputBuilder(
            attention=model.ops.attention,
            table=table,
            block_size=spec.block_size,
            max_rows=max_rows,
            device=device,
            has_linear_attention=state_pool is not None,
            share_prefixes=share_prefixes,
        )
        self._graph: GraphRunner | None = None
        self.piecewise: PiecewiseDecoder | None = None
        if piecewise_graph and self._device.type == "cuda":
            from ayaka.layers.ffn.moe import paged_experts
            from ayaka.models.llama import LlamaForCausalLM
            from ayaka.models.qwen2 import Qwen2ForCausalLM
            from ayaka.models.qwen3 import Qwen3ForCausalLM
            from ayaka.models.qwen3_5 import (
                Qwen3_5ForConditionalGeneration,
                Qwen3_5MoeForConditionalGeneration,
            )

            # Never capture PiecewiseDecoder when experts are paged off-GPU: PagedExpertPool
            # host staging inside a piecewise MLP graph segment would fail CUDA Graph capture.
            if (
                isinstance(
                    model,
                    (
                        LlamaForCausalLM,
                        Qwen2ForCausalLM,
                        Qwen3ForCausalLM,
                        Qwen3_5ForConditionalGeneration,
                        Qwen3_5MoeForConditionalGeneration,
                    ),
                )
                and len(model.layers)
                and paged_experts(model) is None
            ):
                self.piecewise = PiecewiseDecoder(model, max_rows, self._device)
        if sphere_blocks:
            if self._sealkv_manager is None:
                raise ValueError("SphereIndex requires SealKV")
            self._sealkv_manager.pool.enable_sphere(sphere_blocks)
        self._vision_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._spec = SpeculationState(
            self._constraints,
            reasoning_budgets=self._reasoning_budgets,
            speculative=speculative,
            proposer=proposer,
            controller=controller,
        )
        self._extra_graph_bytes = 0
        self._readback = Readback(max_rows, self._device)
        self._max_in_flight = require_int(max_in_flight, "max_in_flight", minimum=1)
        self._ring: RingStaging | None = None

    @property
    def extra_graph_bytes(self) -> int:
        """CUDA graph bytes a drafter captured for itself (the MTP draft step's graphs)."""
        return self._extra_graph_bytes

    @property
    def builder(self) -> InputBuilder:
        """The input builder, whose fixed buffers tests inspect."""
        return self._builder

    @property
    def model(self) -> CausalLM:
        """The model this runner executes."""
        return self._model

    @property
    def kv_buffers(self) -> Mapping[int, KVBuffers]:
        """The cache tensors of each layer, by layer id."""
        return self._buffers

    @property
    def latent_kv_buffers(self) -> Mapping[int, LatentKVBuffers]:
        """Compressed MLA latent KV cache tensors by layer id."""
        return self._latent_buffers

    @property
    def state_buffers(self) -> Mapping[int, RecurrentStateBuffers]:
        """Recurrent linear-attention state tensors by layer id."""
        return self._state_buffers

    @property
    def group_layers(self) -> tuple[tuple[int, ...], ...]:
        """Layer ids assigned to each KV or latent KV group."""
        return self._group_layers

    @property
    def penalties(self) -> PenaltyStates:
        """The penalty counts of the requests that use a penalty."""
        return self._penalties

    @property
    def constraints(self) -> ConstraintRuntime:
        """The running output constraints of the requests that have one."""
        return self._constraints

    @property
    def reasoning_budgets(self) -> ReasoningBudgetRuntime:
        """The active reasoning token budget controllers of requests that set one."""
        return self._reasoning_budgets

    @property
    def sealkv_manager(self) -> SealKVSessionManager | None:
        """The VRAM SealKV lifecycle manager, when SealKV compression is active."""
        return self._sealkv_manager

    @property
    def sealkv_pool_bytes(self) -> int:
        """Total VRAM bytes held by the active SealKVPool, or 0 when SealKV is inactive."""
        return self._sealkv_manager.pool.nbytes if self._sealkv_manager is not None else 0

    @property
    def verify_scratch(self) -> LinearVerifyScratch | None:
        """The GDN factor-buffer verify scratch and delayed-commit ledger, if active."""
        return self._verify_scratch

    def register_sealkv_prompt(
        self,
        request_id: RequestId,
        prompt: Sequence[TokenId],
        *,
        salt: str | None = None,
    ) -> None:
        """Register prompt metadata lazily with SealKV without allocating raw VRAM blocks."""
        if self._sealkv_manager is not None:
            self._sealkv_manager.register_pending(request_id, prompt, salt=salt)

    def admit_sealkv(
        self,
        request_id: RequestId,
        prompt: Sequence[TokenId],
        *,
        salt: str | None = None,
    ) -> None:
        """Register ``request_id`` with the SealKV session manager if active."""
        if self._sealkv_manager is not None and not self._sealkv_manager.has_request(request_id):
            self._sealkv_manager.admit(request_id, prompt, salt=salt)

    def commit_sealkv(self, request_id: RequestId, tokens: Sequence[TokenId]) -> int:
        """Append committed tokens, trim tail blocks, and seal eligible middle blocks."""
        mgr = self._sealkv_manager
        if mgr is None or not mgr.has_request(request_id):
            return 0
        if tokens:
            mgr.append_tokens(request_id, tokens)
        mgr.trim_tail(request_id)
        return mgr.seal_eligible(request_id)

    def release_sealkv(self, request_id: RequestId) -> None:
        """Release all raw and sealed blocks held by ``request_id``."""
        if self._sealkv_manager is not None:
            self._sealkv_manager.release(request_id)

    def flush_verify_commits(self) -> None:
        """Flush any delayed GDN verify commits into live recurrent state buffers."""
        scratch = self._verify_scratch
        if scratch is None or not scratch.has_any_pending:
            return
        if self._graph is None or not self._graph.commit_state():
            scratch.flush_all(self._model.ops.linear_attention, self._state_buffers)

    def draw_for_measurement(self, logits: torch.Tensor) -> None:
        """Sample ``logits`` at the sampler's costliest, for the start-up run's measured peak."""
        draw_for_measurement(self._sampler, logits, device=self._device, eos_token_ids=self._eos)

    @property
    def graph(self) -> GraphRunner | None:
        """The decode graphs, once :meth:`capture_graphs` has run."""
        return self._graph

    def capture_graphs(
        self,
        buckets: Sequence[int],
        *,
        verify_buckets: Sequence[int] = (),
        allow_eager_fallback: bool = True,
    ) -> list[CapturedBucket]:
        """Capture decode steps (and verify row buckets when given) for graph replay.

        The model's ops must have been loaded with ``cuda_graph=True``.

        Raises:
            ConfigError: If the ops are not graph-safe, the model is not on a GPU, or no bucket
                fits the buffers (or workspace budget when ``allow_eager_fallback=False``).
        """
        if self._sealkv_manager is not None:
            from ayaka.ops.backends.cuda import kernels

            log = logging.getLogger(__name__)
            if kernels.is_available() and (
                not self._sealkv_manager.spec.paired or kernels.has_sealkv_pairs()
            ):
                log.info("SealKV CUDA Graph using native kernels for buckets %s", buckets)
            elif self._device.type == "cuda":
                if allow_eager_fallback:
                    log.warning(
                        "SealKV native CUDA kernels unavailable; keeping eager decode "
                        "because the torch fallback graph is slower than eager"
                    )
                    return []
                # The torch fallback expands the signed table into dense FP32 K/V and
                # unpacking scratch. Bound explicit --cuda-graph before warm-up or capture.
                spec = self._sealkv_manager.spec
                tokens = self._builder.max_blocks * spec.block_size
                kv_elements = tokens * spec.num_kv_heads * spec.head_dim
                raw_bytes = spec.dtype.nbytes(1)
                num_heads = self._model.config.num_attention_heads
                # Peak simultaneously-live bytes per row in _tensor_attention:
                # live FP32 K+V (8 * kv_elements), gather scratch for V while K is live
                # (raw_bytes + 36 bytes per element across plain/merged/indices/residuals/WHT),
                # plus FP32 attention scores and probabilities.
                per_row = (44 + raw_bytes) * kv_elements + 8 * tokens * num_heads
                free, _ = torch.cuda.mem_get_info(self._device)
                budget = free // 4
                requested = tuple(buckets)
                buckets = tuple(size for size in requested if size * per_row <= budget)
                log.info(
                    "SealKV native kernels unavailable, torch graph buckets %s of %s "
                    "(estimated scratch %d bytes per row, budget %d)",
                    buckets,
                    requested,
                    per_row,
                    budget,
                )
                if not buckets:
                    if not allow_eager_fallback:
                        raise ConfigError(
                            "device.cuda_graph",
                            "GRAPH_BUCKETS_INVALID",
                            f"SealKV torch graph workspace ({per_row} bytes/row) exceeds "
                            f"available CUDA budget ({budget} bytes) for requested buckets "
                            f"{requested}; build native CUDA kernels or pass --no-cuda-graph",
                        )
                    log.warning("SealKV graph workspace exceeds budget, using eager decode")
                    return []
        graph = GraphRunner(
            self._model,
            self._builder,
            self._buffers,
            buckets=buckets,
            latent_kv_buffers=self._latent_buffers,
            state_buffers=self._state_buffers,
            group_layers=self._group_layers,
            device=self._device,
            verify_buckets=verify_buckets,
            save_hidden=self._spec.needs_hidden,
            feature_layer_ids=frozenset(self._spec.feature_order),
            sealkv_manager=self._sealkv_manager,
            sealkv_layer_id_to_idx=self._sealkv_layer_id_to_idx,
            verify_scratch=self._verify_scratch,
        )
        captured = graph.capture()
        self._graph = graph
        self._extra_graph_bytes = self._spec.capture_draft_graphs(self._builder, graph.pool)
        if verify_buckets:
            self._spec.verify_graphs_captured(graph.max_verify_rows)
        return captured

    def rebind_kv_pools(self, pools: Sequence[KVPool | LatentKVPool]) -> None:
        """Point the runner at freshly reallocated KV pools and drop stale graph/table caches."""
        buffers: dict[int, KVBuffers] = {}
        latent_buffers: dict[int, LatentKVBuffers] = {}
        for pool in pools:
            if isinstance(pool, LatentKVPool):
                for layer_id in pool.group.layer_ids:
                    latent_buffers[layer_id] = pool.buffers(layer_id)
            else:
                for layer_id in pool.group.layer_ids:
                    buffers[layer_id] = pool.buffers(layer_id)
        self._buffers = buffers
        self._latent_buffers = latent_buffers
        if self._graph is not None:
            self._graph.release()
            self._graph = None
        self._extra_graph_bytes = 0
        self._builder.mark_stale()
        proposer = self._spec.proposer
        if isinstance(proposer, KVReadingProposer):
            proposer.rebind_kv_buffers(buffers)

    def release(self) -> None:
        """Synchronize in-flight device work, then drop graphs, cache views, and state pools."""
        if self._device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        self._readback.reset()
        if self._graph is not None:
            self._graph.release()
            self._graph = None
        self.piecewise = None
        self._buffers.clear()
        self._latent_buffers.clear()
        self._state_buffers.clear()
        self._state_pool = None
        self._state_checkpoints = None
        if self._sealkv_manager is not None:
            self._sealkv_manager.close()
            self._sealkv_manager = None
        self._verify_scratch = None
        self._slot_by_request.clear()
        self._vision_cache.clear()
        self._ring = None
        self._model.release_vision()

    @staticmethod
    def clear_device_cache() -> None:
        """Reclaim unreferenced host/device memory after dropping an engine runner."""
        import sys

        fp8_mod = sys.modules.get("ayaka.ops.backends.torch.fp8_gemm")
        if fp8_mod is not None:
            fp8_mod.clear_act_workspaces()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    @property
    def proposer(self) -> Proposer | None:
        """The active speculative proposer, if any."""
        return self._spec.proposer

    @property
    def controller(self) -> DraftController | None:
        """The speculative draft-length controller, if any."""
        return self._spec.controller

    def set_speculative(
        self,
        proposer: Proposer | None,
        controller: DraftController | None = None,
        speculative: SpeculativeConfig | None = None,
    ) -> None:
        """Install or replace the speculative proposer and controller (primarily for tests)."""
        self._spec.replace(proposer, controller, speculative)

    def admit_speculative(
        self,
        request_id: RequestId,
        prompt: Sequence[TokenId],
        *,
        sampling: SamplingParams,
        has_constraint: bool = False,
        prediction: Sequence[TokenId] = (),
    ) -> None:
        """Register ``request_id`` with the speculative proposer and record eligibility."""
        self._spec.admit(
            request_id,
            prompt,
            sampling=sampling,
            has_constraint=has_constraint,
            prediction=prediction,
        )

    def commit_speculative(self, request_id: RequestId, tokens: Sequence[TokenId]) -> None:
        """Feed committed tokens to the proposer; unverified drafts never enter."""
        self._spec.commit(request_id, tokens)

    def release_speculative(self, request_id: RequestId) -> None:
        """Drop per-request speculative state when a request finishes or is aborted."""
        self._spec.release(request_id)
        slot = self._slot_by_request.pop(request_id, None)
        if slot is not None and self._verify_scratch is not None:
            self._verify_scratch.discard_slot(slot)

    def release_all_speculative(self) -> None:
        """Release every active request's speculative state (e.g., on shutdown)."""
        self._spec.release_all()

    def plan_lookahead(self) -> Mapping[RequestId, int]:
        """Ask the speculative proposer and controller for draft rows per active request."""
        return self._spec.plan()

    def has_overlap_barrier(self) -> bool:
        """Whether active constraints, reasoning budgets, penalties, SealKV, verify scratch,
        or speculation require synchronous drain."""
        return bool(
            len(self._constraints)
            or len(self._reasoning_budgets)
            or len(self._penalties)
            or self._spec.proposer is not None
            or self._sealkv_manager is not None
            or self._verify_scratch is not None
        )

    def can_overlap(self, step: StepInput) -> bool:
        """Whether ``step`` can safely execute overlapped with another in-flight step."""
        if self.has_overlap_barrier() or step.mode is ForwardMode.VERIFY:
            return False
        if step.prompt_targets:
            return False
        if step.images and self._model.uses_multimodal_decode_offsets():
            return False
        return not self._needs_controls(step)

    def _ensure_ring(self) -> RingStaging:
        if self._ring is None:
            self._ring = RingStaging(
                max_rows=self._builder.max_rows,
                max_requests=self._builder.max_requests,
                device=self._device,
                num_slots=max(2, self._max_in_flight),
            )
        return self._ring

    def launch_step(
        self, step: StepInput, drafts: Sequence[Sequence[TokenId]] | None = None
    ) -> PendingStep:
        """Enqueue ``step`` on the device without waiting for sampled token readback."""
        return self._launch_step(step, drafts, async_readback=True)

    def resolve(self, pending: PendingStep) -> StepOutput:
        """Wait for ``pending``'s sampled tokens (if async) and build its :class:`StepOutput`."""
        if pending.ready_output is not None:
            return pending.ready_output
        drawn = (
            pending.drawn_tokens
            if pending.drawn_tokens is not None
            else (pending.pending_tokens.resolve() if pending.pending_tokens is not None else [])
        )
        step = pending.step
        elapsed = time.perf_counter() - pending.started
        if pending.kind == "graph_decode":
            observe_decode(self._spec.controller, step, elapsed)
            output = StepOutput(
                step_id=step.step_id,
                request_ids=step.request_ids,
                tokens=tuple((token,) for token in drawn),
                accepted=(0,) * step.num_requests,
                spec_disabled=pending.disabled,
            )
            if self._graph is not None and (self._spec.needs_hidden or self._spec.feature_order):
                self._notify_proposer(
                    step, output, self._graph.hidden_view(step.num_rows), from_graph=True
                )
            return output
        inputs = pending.inputs
        if inputs is None:
            raise EngineError(f"pending step {step.step_id} is missing staged inputs")
        output = answer_step(
            step,
            inputs,
            drawn,
            pending.logprobs,
            prompt_logprobs=pending.prompt_logprobs,
            draft_valid=pending.draft_valid,
            vocab_size=self._vocab,
            used_proposals=pending.used_proposals,
            disabled=pending.disabled,
        )
        if step.mode is ForwardMode.VERIFY:
            self._queue_state_commits(step, output)
        self._notify_proposer(step, output, pending.hidden, from_graph=False)
        observe_step(self._spec.controller, step, output, pending.used_proposals, elapsed)
        return output

    def _queue_state_commits(self, step: StepInput, output: StepOutput) -> None:
        """Remember which rows of a verify step the recurrent state must still take in."""
        scratch = self._verify_scratch
        if scratch is None or not step.state_slots:
            return
        row = 0
        for idx, (slot, rows) in enumerate(
            zip(step.state_slots, step.rows_per_request, strict=True)
        ):
            accepted = output.accepted[idx] if idx < len(output.accepted) else 0
            # The first row is the pending input token; the accepted drafts follow it.
            scratch.queue_commit(slot, tuple(range(row, row + min(rows, accepted + 1))))
            row += rows

    def execute(
        self, step: StepInput, drafts: Sequence[Sequence[TokenId]] | None = None
    ) -> StepOutput:
        """Run one step synchronously and return its :class:`StepOutput`."""
        return self.resolve(self._launch_step(step, drafts, async_readback=False))

    def _launch_step(
        self,
        step: StepInput,
        drafts: Sequence[Sequence[TokenId]] | None,
        *,
        async_readback: bool,
    ) -> PendingStep:
        started = time.perf_counter()
        self._readback.wait_staged()
        resolved_drafts, used_proposals, draft_valid, disabled = prepare_step_drafts(
            step,
            drafts,
            plans=self._spec.planned,
            pending_disabled=self._spec.pending_disabled,
            vocab=self._vocab,
        )
        # The graphs know the position of a row from its request's length alone.
        can_use_graph = not (step.images and self._model.uses_multimodal_decode_offsets())
        ring = self._ensure_ring() if (async_readback or step.prev_token_sources) else None
        try:
            with torch.inference_mode():
                if (
                    can_use_graph
                    and drafts is None
                    and step.mode is ForwardMode.DECODE
                    and self._graph is not None
                    and self._graph.bucket_for(step)
                    and not self._needs_controls(step)
                    and not (
                        self._sealkv_manager is not None
                        and self._sealkv_manager.has_cold_groups(step.request_ids)
                    )
                ):
                    self.flush_verify_commits()
                    masks = self._structural_masks(step)
                    pending_tokens = None
                    drawn_g: list[TokenId] | None = None
                    if not async_readback and not step.prev_token_sources:
                        if self._ring is not None:
                            self._ring.wait_builder_h2d()
                        h2d_fenced = False
                        try:
                            drawn_g = self._graph.run(step, masks)
                            h2d_fenced = True
                        finally:
                            if not h2d_fenced:
                                self._readback.staged()
                    else:
                        active_ring = ring if ring is not None else self._ensure_ring()
                        active_ring.wait_builder_h2d()
                        h2d_fenced = False

                        def _on_staged() -> None:
                            nonlocal h2d_fenced
                            if step.prev_token_sources:
                                active_ring.chain_prev_tokens(
                                    self._builder.buffers["tokens"], step.prev_token_sources
                                )
                            active_ring.record_builder_h2d()
                            h2d_fenced = True

                        try:
                            staged = self._graph.launch(step, masks, on_staged=_on_staged)
                        finally:
                            if not h2d_fenced:
                                active_ring.record_builder_h2d()
                        pending_tokens = active_ring.copy_sampled_into_slot(
                            active_ring.slot_index(step.step_id),
                            self._builder.buffers["sampled"],
                            staged.count,
                        )
                    return PendingStep(
                        step=step,
                        started=started,
                        kind="graph_decode",
                        pending_tokens=pending_tokens,
                        drawn_tokens=drawn_g,
                        disabled=disabled,
                    )
                if (
                    can_use_graph
                    and drafts is None
                    and step.mode is ForwardMode.VERIFY
                    and resolved_drafts is not None
                    and self._graph is not None
                    and self._graph.bucket_for(step)
                    and not self._needs_controls(step)
                    and not self._spec.window_masked(step, resolved_drafts)
                ):
                    self.flush_verify_commits()
                    if ring is not None:
                        ring.wait_builder_h2d()
                    elif self._ring is not None:
                        self._ring.wait_builder_h2d()
                    h2d_fenced = False
                    try:
                        staged_v, sampled = self._graph.run_verify(step, resolved_drafts)
                        h2d_fenced = True
                    finally:
                        if not h2d_fenced:
                            if ring is not None:
                                ring.record_builder_h2d()
                            else:
                                self._readback.staged()
                    elapsed = time.perf_counter() - started
                    output = answer_verify(
                        step,
                        staged_v.logit_counts,
                        staged_v.draft_tokens,
                        sampled,
                        draft_valid=draft_valid,
                        vocab_size=self._vocab,
                        used_proposals=used_proposals,
                        disabled=disabled,
                    )
                    self._queue_state_commits(step, output)
                    self._notify_proposer(
                        step, output, self._graph.hidden_view(step.num_rows), from_graph=True
                    )
                    observe_step(self._spec.controller, step, output, used_proposals, elapsed)
                    return PendingStep(
                        step=step, started=started, kind="ready", ready_output=output
                    )
                if ring is not None:
                    ring.wait_builder_h2d()
                elif self._ring is not None:
                    self._ring.wait_builder_h2d()
                h2d_fenced = False
                try:
                    inputs = self._builder.build(step, resolved_drafts)
                    if ring is not None:
                        if step.prev_token_sources:
                            ring.chain_prev_tokens(
                                inputs.token_ids,
                                step.prev_token_sources,
                                rows_per_request=step.rows_per_request,
                            )
                        ring.record_builder_h2d()
                        h2d_fenced = True
                    elif not any(inputs.logit_counts):
                        # A non-final prefill chunk has no sampled-token readback. Its pinned
                        # input buffers may still be in flight when the next step reuses them.
                        self._readback.staged()
                        h2d_fenced = True
                    if async_readback and ring is not None and not step.prompt_targets:
                        count, logprobs, step_hidden = self._forward_logits(step, inputs)
                        pending_eager = ring.copy_sampled_into_slot(
                            ring.slot_index(step.step_id), inputs.sampled, count
                        )
                        drawn_eager: list[TokenId] | None = None
                        prompt: tuple[tuple[TokenLogprob, ...], ...] = ()
                    else:
                        drawn_eager, logprobs, step_hidden = self._forward(step, inputs)
                        h2d_fenced = True
                        pending_eager = None
                        prompt = prompt_logprobs(
                            self._model, step_hidden, step, vocab_size=self._vocab
                        )
                finally:
                    if not h2d_fenced:
                        if ring is not None:
                            ring.record_builder_h2d()
                        else:
                            self._readback.staged()
                return PendingStep(
                    step=step,
                    started=started,
                    kind="eager",
                    pending_tokens=pending_eager,
                    drawn_tokens=drawn_eager,
                    inputs=inputs,
                    logprobs=logprobs,
                    prompt_logprobs=prompt,
                    hidden=step_hidden,
                    draft_valid=draft_valid,
                    used_proposals=used_proposals,
                    disabled=disabled,
                )
        except BackendError as exc:
            if self._spec.feature_sink is not None:
                self._spec.feature_sink.clear()
            err = StepOutput(
                step_id=step.step_id, request_ids=step.request_ids, error=exc.to_info()
            )
            return PendingStep(step=step, started=started, kind="ready", ready_output=err)
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            if not _is_oom(exc):
                raise
            if self._spec.feature_sink is not None:
                self._spec.feature_sink.clear()
            self._builder.mark_stale()
            gc.collect()
            empty_cache()
            err = StepOutput(
                step_id=step.step_id,
                request_ids=step.request_ids,
                error=OutOfMemoryError(
                    f"step {step.step_id} ran out of device memory: {exc}"
                ).to_info(),
            )
            return PendingStep(step=step, started=started, kind="ready", ready_output=err)

    # -- asynchronous scheduling -------------------------------------------------------------

    def can_run_ahead(self, request_id: RequestId) -> bool:
        """Whether a request may run a step before its last token is on the host.

        A drafter reading model features, a penalty (its counts need every token) or an output
        constraint (its matcher must take the token before the next mask) requires the previous
        step to finish. With SealKV active, allowed for the 15/16 tokens that stay inside an
        already-allocated raw tail block.
        """
        if (
            self._spec.needs_hidden
            or bool(self._spec.feature_order)
            or request_id in self._penalties
            or request_id in self._constraints
            or request_id in self._reasoning_budgets
        ):
            return False
        if self._sealkv_manager is not None:
            return self._sealkv_manager.can_run_ahead_request(request_id)
        return True

    def launchable(self, step: StepInput) -> bool:
        """Whether :meth:`launch` can run ``step``: a plain decode step of requests that may
        run ahead, without images (hybrid GDN ``state_slots`` are safe in FIFO decode order)."""
        if not (
            step.mode is ForwardMode.DECODE
            and step.num_rows == step.num_requests
            and not step.images
            and self._verify_scratch is None
            and all(self.can_run_ahead(request_id) for request_id in step.request_ids)
        ):
            return False
        if self._sealkv_manager is not None:
            # Wave P3: Allow SealKV async overlap with captured CUDA Graphs when staying
            # inside already-allocated raw tail blocks (15/16 decode steps).
            return (
                self._graph is not None
                and self._graph.bucket_for(step) is not None
                and not self._needs_controls(step)
                and self._sealkv_manager.can_overlap_decode(step.request_ids, step.start_positions)
            )
        return True

    def launch(self, step: StepInput) -> LaunchedStep:
        """Queue a decode step on the device and return without waiting for its tokens.

        The step's placeholder tokens (:func:`~ayaka.scheduler.step.placeholder_token`) are
        taken from the sampled tokens of the step launched before it, on the device. Read the
        answer with :meth:`collect`, in launch order; at most two steps may be unread.

        Raises:
            EngineError: If the step is not :meth:`launchable`, or two steps are unread.
        """
        if not self.launchable(step):
            raise EngineError(f"step {step.step_id} cannot be launched without waiting")
        readback = self._readback
        readback.check_capacity()
        readback.wait_staged()
        if self._ring is not None:
            self._ring.wait_builder_h2d()
        logprobs: tuple[TokenLogprob | None, ...] = ()
        staged_fenced = False

        def _mark_staged() -> None:
            nonlocal staged_fenced
            readback.staged()
            staged_fenced = True

        try:
            with torch.inference_mode():
                try:
                    graph = self._graph
                    if (
                        graph is not None
                        and graph.bucket_for(step)
                        and not self._needs_controls(step)
                        and not (
                            self._sealkv_manager is not None
                            and self._sealkv_manager.has_cold_groups(step.request_ids)
                        )
                    ):
                        staged = graph.launch(step, staged_hook=_mark_staged)
                        count = staged.count
                    else:
                        inputs = self._builder.build(step, None)
                        _mark_staged()
                        count, drawn, _ = self._forward_logits(step, inputs)
                        logprobs = tuple(drawn)
                finally:
                    if not staged_fenced:
                        readback.staged()
                slot = readback.capture(self._builder, count)
        except BackendError as exc:
            readback.wait_staged()
            failed = StepOutput(
                step_id=step.step_id, request_ids=step.request_ids, error=exc.to_info()
            )
            return LaunchedStep(step=step, slot=-1, count=0, failed=failed)
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            if not _is_oom(exc):
                raise
            readback.wait_staged()
            self._builder.mark_stale()
            gc.collect()
            empty_cache()
            failed = StepOutput(
                step_id=step.step_id,
                request_ids=step.request_ids,
                error=OutOfMemoryError(
                    f"step {step.step_id} ran out of device memory: {exc}"
                ).to_info(),
            )
            return LaunchedStep(step=step, slot=-1, count=0, failed=failed)
        return LaunchedStep(step=step, slot=slot, count=count, logprobs=logprobs)

    def collect(self, launched: LaunchedStep) -> StepOutput:
        """Wait for a launched step's tokens and answer it, as :meth:`execute` would have."""
        if launched.failed is not None:
            return launched.failed
        step = launched.step
        tokens = self._readback.read(launched.slot, launched.count)
        return StepOutput(
            step_id=step.step_id,
            request_ids=step.request_ids,
            tokens=tuple((token,) for token in tokens),
            accepted=(0,) * step.num_requests,
            logprobs=tuple(None if entry is None else (entry,) for entry in launched.logprobs)
            if any(entry is not None for entry in launched.logprobs)
            else (),
        )

    def plan_layer_grouped_prefill(
        self,
        prompt_tokens: int,
        *,
        vram_kv_blocks_total: int,
        block_size: int = 16,
    ) -> LayerGroupedPrefillPlan:
        """Compute a :class:`LayerGroupedPrefillPlan` for this runner's model & KV layout."""
        layers = getattr(self._model, "layers", ())
        paged_ids = (
            tuple(sorted(self._sealkv_layer_id_to_idx))
            if self._sealkv_layer_id_to_idx
            else tuple(sorted(self._buffers))
        )
        return plan_layer_grouped_prefill(
            len(layers),
            paged_layer_ids=paged_ids,
            prompt_tokens=prompt_tokens,
            vram_kv_blocks_total=vram_kv_blocks_total,
            block_size=block_size,
        )

    def run_layer_grouped_prefill(
        self,
        token_ids: torch.Tensor,
        *,
        chunk_size: int,
        plan: LayerGroupedPrefillPlan,
        make_context: Callable[[int, int, int], ForwardContext],
        on_group_start: Callable[[LayerGroup], None] | None = None,
        on_group_complete: Callable[[LayerGroup], None] | None = None,
        stash_on_host: bool = True,
        max_pinned_stash_mb: int = 512,
    ) -> torch.Tensor:
        """Run layer-grouped prefill on ``self._model`` with reusable async host stash."""
        return run_layer_grouped_prefill(
            self._model,
            token_ids,
            chunk_size=chunk_size,
            plan=plan,
            make_context=make_context,
            on_group_start=on_group_start,
            on_group_complete=on_group_complete,
            stash_on_host=stash_on_host,
            max_pinned_stash_mb=max_pinned_stash_mb,
        )

    def _forward(
        self, step: StepInput, inputs: ModelInputs
    ) -> tuple[list[TokenId], list[TokenLogprob | None], torch.Tensor]:
        """Run the model over the rows and sample the logit rows."""
        count, logprobs, hidden = self._forward_logits(step, inputs)
        return (self._builder.read_sampled(count) if count else []), logprobs, hidden

    def _forward_logits(
        self, step: StepInput, inputs: ModelInputs
    ) -> tuple[int, list[TokenLogprob | None], torch.Tensor]:
        """Run the model over the rows and sample logit rows into ``inputs.sampled``."""
        if step.state_slots:
            for rid, slot in zip(step.request_ids, step.state_slots, strict=True):
                if slot > 0:
                    self._slot_by_request[rid] = slot
        if (
            step.mode in (ForwardMode.PREFILL, ForwardMode.MIXED)
            and self._verify_scratch is not None
            and self._verify_scratch.has_any_pending
        ):
            self.flush_verify_commits()
        prepare_prefill_states(step, self._state_pool, self._state_checkpoints)
        capture = (
            StateCheckpointCapture(boundaries=step.state_checkpoint_targets, snapshots={})
            if (
                step.mode is ForwardMode.PREFILL
                and self._state_pool is not None
                and self._state_checkpoints is not None
                and step.state_checkpoint_targets
                and any(step.state_checkpoint_targets)
            )
            else None
        )
        embeds, mrope_pos, rope_offsets, bidir_spans = prepare_multimodal_inputs(
            self._model, self._vision_cache, step, inputs, self._device
        )
        # Lazy encoders already emptied their weights. Keep their tower and checkpoint
        # attached so a second, uncached image can reload them.
        if (
            self._release_vision_after_prefill
            and step.mode is ForwardMode.PREFILL
            and step.images
            and self._model.vision_loaded()
        ):
            self._model.release_vision()
        verify_view = (
            self._verify_scratch.make_step_view() if self._verify_scratch is not None else None
        )
        sealkv_view = self._build_sealkv_view(step, inputs)
        on_layer_end = None
        if (
            sealkv_view is not None
            and sealkv_view.is_decode
            and sealkv_view.flashcore_pager is not None
        ):
            fc_pager = sealkv_view.flashcore_pager
            on_layer_end = make_flashcore_layer_end_hook(self._model, sealkv_view, fc_pager)
            if on_layer_end is not None:
                sealkv_view = replace(sealkv_view, flashcore_active=True)
                fc_pager.wake()
        context = self._context(
            inputs,
            capture,
            input_embeds=embeds,
            mrope_positions=mrope_pos,
            rope_position_offsets=rope_offsets,
            bidirectional_spans=bidir_spans,
            sealkv=sealkv_view,
            linear_verify=verify_view,
            on_layer_end=on_layer_end,
        )
        if (
            self.piecewise is not None
            and step.mode in (ForwardMode.PREFILL, ForwardMode.MIXED)
            and inputs.token_ids.numel()
            and context.feature_sink is None
            and embeds is None
            and verify_view is None
            and capture is None
            and not self._latent_buffers
        ):
            hidden = self.piecewise.forward(inputs.token_ids, context)
        else:
            hidden = self._model(inputs.token_ids, context)
        if verify_view is not None:
            verify_view.finish_flushes()
        # Seal completed middle blocks immediately after every prefill/mixed chunk so raw ring
        # blocks are reclaimed before the next chunk (prevents CapacityError on 8K-256K prompts).
        if self._sealkv_manager is not None and step.mode in (
            ForwardMode.PREFILL,
            ForwardMode.MIXED,
        ):
            for idx, rid in enumerate(step.request_ids):
                computed = step.start_positions[idx] + step.rows_per_request[idx]
                self._sealkv_manager.seal_eligible(rid, computed_tokens=computed)
        save_prefill_checkpoints(step, capture, self._state_pool, self._state_checkpoints)
        count = int(inputs.logit_rows.shape[0])
        if count == 0:
            return 0, [], hidden
        h_logits = hidden.index_select(0, inputs.logit_rows)
        draft_by_req = {
            step.request_ids[index]: inputs.draft_tokens[index]
            for index in range(step.num_requests)
            if inputs.draft_tokens[index]
        }
        pruned = self._model.pruned_head
        if pruned is not None:
            controls = build_controls(
                logit_rows(step, inputs.logit_counts),
                vocab_size=pruned.vocab_size,
                eos_token_ids=self._eos,
                penalties=self._penalties,
                device=self._device,
                constraints=self._constraints,
                reasoning_budgets=self._reasoning_budgets,
                draft_tokens=draft_by_req,
            )
            if self._try_pruned_logits(pruned, h_logits, step, inputs, controls):
                return count, ([] if controls is None else [None] * count), hidden
            logits = self._model.compute_logits(h_logits)
            logprobs = self._sampler.sample(logits, inputs.sampling, inputs.sampled, controls)
            return count, logprobs, hidden
        logits = self._model.compute_logits(h_logits)
        controls = build_controls(
            logit_rows(step, inputs.logit_counts),
            vocab_size=int(logits.shape[-1]),
            eos_token_ids=self._eos,
            penalties=self._penalties,
            device=self._device,
            constraints=self._constraints,
            reasoning_budgets=self._reasoning_budgets,
            draft_tokens=draft_by_req,
        )
        logprobs = self._sampler.sample(logits, inputs.sampling, inputs.sampled, controls)
        return count, logprobs, hidden

    def _try_pruned_logits(
        self,
        pruned: PrunedHead,
        h_logits: torch.Tensor,
        step: StepInput,
        inputs: ModelInputs,
        controls: LogitControls | None,
    ) -> bool:
        """Route eligible eager steps through full-spectrum :class:`PrunedHead` (B = 1..512+)."""
        if controls is not None and (
            controls.bias is not None
            or controls.penalties is not None
            or controls.any_raw_logprobs
            or controls.any_sampling_logprobs
        ):
            return False
        bitmask = None if controls is None else controls.bitmask
        sampling_ops = self._model.ops.sampling
        if inputs.sampling.all_greedy:
            pruned.argmax(h_logits, inputs.sampled, bitmask=bitmask)
            return True
        active_params = [
            params
            for params, n_rows in zip(step.sampling_params, inputs.logit_counts, strict=True)
            if n_rows > 0
        ]
        if not active_params:
            return False
        if all(p.temperature == 0.0 or (1 <= p.top_k <= 64) for p in active_params):
            max_k = max((p.top_k for p in active_params if p.temperature > 0.0), default=1)
            pruned.sample_topk(
                h_logits,
                inputs.sampling,
                inputs.sampled,
                sampling_ops=sampling_ops,
                bitmask=bitmask,
                k=max_k,
            )
            return True
        if all(
            p.temperature > 0.0 and p.top_k == 0 and p.top_p >= 1.0 and p.min_p > 0.0
            for p in active_params
        ):
            return pruned.sample_minp(
                h_logits,
                inputs.sampling,
                inputs.sampled,
                sampling_ops=sampling_ops,
                bitmask=bitmask,
                fallback=True,
            )
        count = int(h_logits.shape[0])
        if count * pruned.vocab_size * h_logits.element_size() > 64 * 1024 * 1024:
            pruned.dense_chunked_sample(
                h_logits,
                inputs.sampling,
                inputs.sampled,
                sampling_ops=sampling_ops,
                bitmask=bitmask,
            )
            return True
        return False

    def _notify_proposer(
        self,
        step: StepInput,
        output: StepOutput,
        hidden: torch.Tensor | None,
        *,
        from_graph: bool,
    ) -> None:
        self._spec.notify(
            step, output, hidden, self._graph if from_graph else None, builder=self._builder
        )

    def _needs_controls(self, step: StepInput) -> bool:
        """Whether a request of the step needs more than a structural mask: allowed ids, bias,
        penalties, logprobs or a ``min_tokens`` hold-back, now."""
        has_eos = bool(self._eos)
        return any(
            needs_controls(params, step.output_length(index), has_eos=has_eos)
            for index, params in enumerate(step.sampling_params)
        )

    def _structural_masks(self, step: StepInput) -> dict[int, NDArray[np.uint32]]:
        """The allowed tokens of decode-step requests with an active constraint or budget mask.

        By index in the step, which is also the row: a decode step has one row per request.
        """
        constraints = self._constraints
        budgets = self._reasoning_budgets
        masks: dict[int, NDArray[np.uint32]] = {}
        if not len(constraints) and not len(budgets):
            return masks
        for index, request_id in enumerate(step.request_ids):
            # An active grammar wins: a close marker forced into it would be refused, and the
            # matcher would end the output there.
            mask = constraints.mask(request_id) if len(constraints) else None
            if mask is None and len(budgets):
                mask = budgets.mask(request_id)
            if mask is not None:
                masks[index] = mask
        return masks

    def _build_sealkv_view(self, step: StepInput, inputs: ModelInputs) -> SealKVStepAdapter | None:
        mgr = self._sealkv_manager
        if mgr is None or not self._sealkv_layer_id_to_idx:
            return None
        for idx, rid in enumerate(step.request_ids):
            if not mgr.has_request(rid):
                mgr.admit(rid, step.tokens[idx])
        kv_lengths = [
            start + rows
            for start, rows in zip(step.start_positions, step.rows_per_request, strict=True)
        ]
        is_decode = step.mode is ForwardMode.DECODE and all(r == 1 for r in step.rows_per_request)
        return mgr.make_step_view(
            step.request_ids,
            self._sealkv_layer_id_to_idx,
            kv_lengths,
            inputs.attention.request_of_row,
            inputs.attention.positions,
            is_decode=is_decode,
            host_rows=step.rows_per_request,
        )

    def _context(
        self,
        inputs: ModelInputs,
        capture: StateCheckpointCapture | None = None,
        *,
        input_embeds: torch.Tensor | None = None,
        mrope_positions: torch.Tensor | None = None,
        rope_position_offsets: torch.Tensor | None = None,
        bidirectional_spans: tuple[tuple[int, int], ...] = (),
        sealkv: SealKVStepView | None = None,
        linear_verify: LinearVerifyStepView | None = None,
        on_layer_end: Callable[[int, torch.Tensor, torch.Tensor | None], None] | None = None,
    ) -> ForwardContext:
        layer_attention = {
            layer_id: meta
            for meta, layer_ids in zip(inputs.group_attentions, self._group_layers, strict=False)
            for layer_id in layer_ids
        }
        return ForwardContext(
            attention=inputs.attention,
            kv_buffers=self._buffers,
            layer_attention=layer_attention,
            latent_kv_buffers=self._latent_buffers,
            state_buffers=self._state_buffers,
            linear_attention=inputs.linear_attention,
            checkpoint_capture=capture,
            input_embeds=input_embeds,
            mrope_positions=mrope_positions,
            rope_position_offsets=rope_position_offsets,
            bidirectional_spans=bidirectional_spans,
            feature_sink=self._spec.feature_sink,
            sealkv=sealkv,
            linear_verify=linear_verify,
            on_layer_end=on_layer_end,
        )


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()
