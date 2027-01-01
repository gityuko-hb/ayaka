"""Decode steps through CUDA graphs: capture once per bucket, replay every step.

At small batch sizes most of a decode step is the time Python spends launching
kernels. :class:`GraphRunner` captures the whole step (the model's forward, the
logits and the sampler) once per *bucket* of requests and replays it, so a step
costs one launch.

::

    capture(bucket)                               at start-up, largest bucket first
        fixed metadata from ops.attention.graph_metadata, every request a padding request
        two eager runs (lazy kernel set-up and first allocations happen outside the graph)
        with the garbage collector paused: capture forward + logits + sampler, in one memory pool
        four variants per bucket: greedy (argmax only) or sampling (uniform + sample), each
        with or without a token mask applied to the logits before the draw

    run(step, masks)                              a decode step of at most the largest bucket
        InputBuilder.stage_decode: tokens and sampling parameters into the fixed buffers
        InputBuilder.stage_mask: the token masks of the constrained rows, one copy, when any
        ops.attention.update_graph_metadata: lengths, slots and block tables, outside the graph
        replay the smallest bucket that holds the step, in the variant the step needs
        read the sampled tokens back: the step's one device-to-host synchronisation

With paged experts (``--paged-expert-slots``) a decode step is several graphs: each ends where a
layer has routed its rows, the host stages the experts that are not on the device, and the next
graph starts with them (:class:`~ayaka.utils.split_graph.SplitGraph`). With the native library the
host side of a whole step is one call (:class:`~ayaka.memory.paged_replay.PagedReplay`).

Two kinds of step replay: a plain decode step, one row per request, and a verify step, whose draft
windows are laid out in a bucket of rows (:meth:`GraphRunner.run_verify`). A verify step of a model
with recurrent state leaves that state as it is; a small graph of its own commits the accepted rows
before the next step (:class:`~ayaka.execution.state_commit.StateCommitGraph`).

Prefill steps run eagerly (``ModelRunner`` decides), and so does a step with a row that needs more
than a token mask: bias, penalties, logprobs, allowed ids, ``min_tokens``. The mask is the
structural mask of an output constraint, computed on the host before the replay (it depends on the
token the last step drew); the graph only applies it. Every op family the graph calls must come
from a backend that declares it graph-safe; ``load_backend`` checks that when it is built with
``cuda_graph=True``.

This module imports torch. Import it through ``ayaka.execution``, which loads it on first use.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import torch

from ayaka.core.errors import ConfigError, EngineError
from ayaka.core.types import ForwardMode
from ayaka.execution.state_commit import StateCommitGraph
from ayaka.layers.context import FeatureSink, ForwardContext
from ayaka.layers.embedding.token import TokenEmbedding
from ayaka.layers.ffn.moe import paged_experts
from ayaka.layers.rope import RotaryEmbedding
from ayaka.sampling.logits import LogitControls
from ayaka.sampling.sampler import Sampler
from ayaka.scheduler.step import placeholder_row
from ayaka.utils.gc_control import paused_gc
from ayaka.utils.split_graph import SplitGraph

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import numpy as np
    from numpy.typing import NDArray

    from ayaka.core.types import TokenId
    from ayaka.execution.inputs import InputBuilder
    from ayaka.execution.staged import StagedDecode, StagedVerify
    from ayaka.kvcache.flashcore import FlashCorePager
    from ayaka.kvcache.sealkv_manager import (
        SealKVGraphBuffers,
        SealKVSessionManager,
        SealKVStepAdapter,
    )
    from ayaka.kvcache.state_verify import LinearVerifyScratch
    from ayaka.models.base import CausalLM
    from ayaka.ops.attention import AttentionMetadata
    from ayaka.ops.kvcache import KVBuffers, LatentKVBuffers
    from ayaka.ops.linear_attention import RecurrentStateBuffers
    from ayaka.scheduler.step import StepInput

__all__ = ["CapturedBucket", "GraphRunner", "make_flashcore_layer_end_hook"]


def make_flashcore_layer_end_hook(
    model: CausalLM,
    sealkv_view: SealKVStepAdapter,
    pager: FlashCorePager,
) -> Callable[[int, torch.Tensor, torch.Tensor | None], None] | None:
    """Build a CUDA-Graph-safe ``ForwardContext.on_layer_end`` hook for ``FlashCorePager``.

    Inspects the target layers in ``pager.schedule.paged_layers`` once at capture/step setup and
    returns ``None`` if any target layer lacks a recognizable attention projection, ensuring
    ``attend_layer`` is never activated without a matching ``L - d`` lookahead trigger.
    """
    layers = getattr(model, "layers", None)
    if layers is None or not pager.schedule.paged_layers:
        return None

    target_modules: dict[int, tuple[Any, Any]] = {}
    rotaries: dict[int, RotaryEmbedding | None] = {}
    for target in pager.schedule.paged_layers:
        if target < 0 or target >= len(layers):
            return None
        layer = layers[target]
        attn = getattr(layer, "attn", None)
        if attn is None:
            attn = getattr(layer, "self_attn", None)
        if attn is None or (not hasattr(attn, "q_proj") and not hasattr(attn, "qkv_proj")):
            return None
        norm = getattr(layer, "input_layernorm", None)
        target_modules[target] = (norm, attn)
        rotary = getattr(attn, "rotary", None)
        rotaries[target] = rotary if isinstance(rotary, RotaryEmbedding) else None

    idx_bt = (
        sealkv_view.index_block_table
        if sealkv_view.index_block_table is not None
        else sealkv_view.block_table
    )
    hbm_bt = sealkv_view.block_table
    kv_lens = sealkv_view.kv_lengths
    row_positions = sealkv_view.row_positions

    def _estimate_q(
        target: int, x: torch.Tensor, residual: torch.Tensor | None
    ) -> torch.Tensor | None:
        norm, attn = target_modules[target]
        # Never mutate x or residual in-place: the next layer consumes them via fused_add.
        h = x if residual is None else (x + residual)
        h_norm = norm(h) if norm is not None else h
        rows = int(h_norm.shape[0])
        if hasattr(attn, "q_proj"):
            q_raw = attn.q_proj(h_norm)
            if getattr(attn, "output_gate", False):
                q = (
                    q_raw.reshape(rows, attn.num_heads, 2 * attn.head_dim)
                    .chunk(2, dim=-1)[0]
                    .contiguous()
                )
            else:
                q = q_raw.reshape(rows, attn.num_heads, attn.head_dim).contiguous()
            q_norm = getattr(attn, "q_norm", None)
            if q_norm is not None:
                q = q_norm(q)
            return q
        q_width = attn.num_heads * attn.head_dim
        qkv = attn.qkv_proj(h_norm)
        q_flat = qkv[:, :q_width]
        qk_norm = getattr(attn, "qk_norm", None)
        q_norm = getattr(attn, "q_norm", None)
        if q_norm is not None and qk_norm == "full":
            q_flat = q_norm(q_flat.contiguous())
        q = q_flat.reshape(rows, attn.num_heads, attn.head_dim).contiguous()
        if q_norm is not None and qk_norm == "head":
            q = q_norm(q)
        return q

    def _tables(_target: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return idx_bt, hbm_bt, kv_lens

    def _cos_sin(target: int) -> torch.Tensor | None:
        rotary = rotaries.get(target)
        return None if rotary is None else rotary.rows(row_positions)[0]

    # Without a table ``_cos_sin`` returns a row for each position, in their order.
    tables = all(rotary is None or rotary.has_table for rotary in rotaries.values())

    def _positions() -> torch.Tensor:
        if tables:
            return row_positions
        return torch.arange(row_positions.shape[0], dtype=torch.int32, device=row_positions.device)

    return pager.make_layer_end_hook(
        q_estimator_for_layer=_estimate_q,
        block_tables_provider=_tables,
        cos_sin_cache_for_layer=_cos_sin,
        positions_provider=_positions,
    )


logger = logging.getLogger(__name__)

#: Eager runs before a capture: the first may set kernels up or allocate, the second must not.
_WARMUP_RUNS = 2
#: Minimum ``[bucket, vocab]`` logit bytes before CUDA graph buckets switch to Vocab-Tiled merge.
_VOCAB_TILED_MIN_LOGIT_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class CapturedBucket:
    """What capturing one bucket cost.

    Attributes:
        bucket: Requests the graphs run.
        bytes: Memory the allocator reserved for the bucket's graphs and inputs (every variant).
            It is the allocator's growth, what the memory ledger is checked against, not the drop
            of the driver's free memory, which under WSL2 can miss an allocation for a while.
        seconds: Wall time of the warm-up runs and every capture.
    """

    bucket: int
    bytes: int
    seconds: float


class GraphRunner:
    """Captures and replays decode steps of one model on one cache.

    Args:
        model: The model; its ``ops`` must have been loaded with ``cuda_graph=True``.
        builder: The runner's input builder, whose fixed buffers the graphs read and write.
        kv_buffers: The cache tensors of each layer, by layer id.
        buckets: Requests per graph, ascending; each at most the builder's capacity.
        verify_buckets: Rows per verify graph. None is captured for a step that has no captured
            form: latent or compressed KV, several KV groups, or recurrent state without
            ``verify_scratch`` or without the native kernels.
        verify_scratch: Where a verify step keeps the changes to the recurrent state.

    Raises:
        ConfigError: ``GRAPH_NEEDS_GRAPH_SAFE_OPS`` if the ops were not loaded for graphs,
            ``GRAPH_NEEDS_CUDA`` if the model is not on a GPU, ``GRAPH_BUCKETS_INVALID`` if no
            bucket fits the builder.
    """

    def __init__(
        self,
        model: CausalLM,
        builder: InputBuilder,
        kv_buffers: Mapping[int, KVBuffers],
        *,
        buckets: Sequence[int],
        latent_kv_buffers: Mapping[int, LatentKVBuffers] | None = None,
        state_buffers: Mapping[int, RecurrentStateBuffers] | None = None,
        group_layers: Sequence[tuple[int, ...]] | None = None,
        device: torch.device | str | None = None,
        verify_buckets: Sequence[int] = (),
        save_hidden: bool = False,
        feature_layer_ids: frozenset[int] = frozenset(),
        sealkv_manager: SealKVSessionManager | None = None,
        sealkv_layer_id_to_idx: Mapping[int, int] | None = None,
        verify_scratch: LinearVerifyScratch | None = None,
    ) -> None:
        if not model.ops.graph_safe:
            raise ConfigError(
                "device.cuda_graph",
                "GRAPH_NEEDS_GRAPH_SAFE_OPS",
                "the ops backend was not loaded with cuda_graph=True",
            )
        latent_map = dict(latent_kv_buffers or {})
        state_map = dict(state_buffers or {})
        if device is not None:
            resolved = torch.device(device)
        elif kv_buffers:
            resolved = next(iter(kv_buffers.values())).k.device
        elif latent_map:
            resolved = next(iter(latent_map.values())).ckv.device
        elif state_map:
            resolved = next(iter(state_map.values())).ssm_state.device
        else:
            resolved = next(model.parameters()).device
        if resolved.type != "cuda":
            raise ConfigError(
                "device.cuda_graph", "GRAPH_NEEDS_CUDA", f"CUDA graphs need a GPU, got {resolved}"
            )
        capacity = min(builder.max_rows, builder.max_requests)
        usable = tuple(sorted({bucket for bucket in buckets if 1 <= bucket <= capacity}))
        if not usable:
            raise ConfigError(
                "device.graph_buckets",
                "GRAPH_BUCKETS_INVALID",
                f"no bucket of {list(buckets)} fits the {capacity} requests a step can hold",
            )
        # A verify window is captured for one KV group of paged KV only: the staged verify step
        # carries one block table, and a latent cache has no verify kernel. Recurrent state needs
        # the native kernels, which read the windows on the device. Other models still verify draft
        # windows eagerly (or refuse speculation, see ``speculative.proposer``).
        state_capturable = not state_map or (
            verify_scratch is not None and model.ops.linear_attention.verify_graph_safe()
        )
        verify_capturable = (
            builder.num_groups == 1
            and not latent_map
            and state_capturable
            and sealkv_manager is None
        )
        verify_usable = tuple(
            sorted({bucket for bucket in verify_buckets if 2 <= bucket <= builder.max_rows})
            if verify_capturable
            else ()
        )
        self._model = model
        self._builder = builder
        self._kv_buffers = dict(kv_buffers)
        self._latent_kv_buffers = latent_map
        self._state_buffers = state_map
        self._group_layers = tuple(group_layers) if group_layers is not None else ()
        self._device = resolved
        self._buckets = usable
        self._verify_buckets = verify_usable
        self._sampler = Sampler(model.ops.sampling)
        self._words = (model.config.vocab_size + 31) // 32  # words of a token mask
        self._meta: dict[int, tuple[AttentionMetadata, ...]] = {}
        self._verify_meta: dict[int, AttentionMetadata] = {}
        # (bucket, greedy, masked)
        self._graphs: dict[tuple[int, bool, bool], torch.cuda.CUDAGraph | SplitGraph] = {}
        # (bucket, masked) for exact top_k <= 64 via PrunedHead / Vocab-Tiled merge
        self._pruned_topk_graphs: dict[tuple[int, bool], torch.cuda.CUDAGraph | SplitGraph] = {}
        # Paged experts: the host stages the routed ones between the graphs of a step.
        self._paged = paged_experts(model)
        # (bucket, greedy) for VERIFY steps
        self._verify_graphs: dict[tuple[int, bool], torch.cuda.CUDAGraph | SplitGraph] = {}
        self._verify_scratch = verify_scratch if state_map else None
        self._commit_graph: StateCommitGraph | None = None
        self._pool: Any = None
        max_cap = max([*usable, *verify_usable])
        hidden_size = model.config.hidden_size
        model_dtype = model.compute_dtype.torch_dtype
        self._hidden_buf: torch.Tensor | None = (
            torch.empty((max_cap, hidden_size), dtype=model_dtype, device=resolved)
            if save_hidden
            else None
        )
        self._feature_buffers: dict[int, torch.Tensor] = {
            lid: torch.empty((max_cap, hidden_size), dtype=model_dtype, device=resolved)
            for lid in feature_layer_ids
        }
        self._feature_sink: FeatureSink | None = (
            FeatureSink(layer_ids=feature_layer_ids, buffers=self._feature_buffers)
            if feature_layer_ids
            else None
        )
        embed = getattr(model, "embed_tokens", None)
        use_host_embeds = (
            resolved.type == "cuda" and isinstance(embed, TokenEmbedding) and embed.host_resident
        )
        self._host_embed_module: TokenEmbedding | None = (
            embed if use_host_embeds and isinstance(embed, TokenEmbedding) else None
        )
        self._graph_embeds: torch.Tensor | None = (
            torch.zeros((max_cap, hidden_size), dtype=embed.weight.dtype, device=resolved)
            if use_host_embeds and isinstance(embed, TokenEmbedding)
            else None
        )
        self._host_embeds: torch.Tensor | None = (
            torch.zeros((max_cap, hidden_size), dtype=embed.weight.dtype, pin_memory=True)
            if use_host_embeds and isinstance(embed, TokenEmbedding)
            else None
        )
        self._host_embed_event: Any = (
            torch.cuda.Event() if use_host_embeds and isinstance(embed, TokenEmbedding) else None
        )
        self._host_embed_pending = False
        self._sealkv_manager = sealkv_manager
        self._sealkv_layer_map: dict[int, int] = dict(sealkv_layer_id_to_idx or {})
        self._sealkv_graph_bufs: SealKVGraphBuffers | None = None
        if sealkv_manager is not None and self._sealkv_layer_map:
            from ayaka.kvcache.sealkv_manager import SealKVGraphBuffers

            self._sealkv_graph_bufs = SealKVGraphBuffers.allocate(
                max_batch=max(usable),
                max_blocks=builder.max_blocks,
                device=resolved,
            )
        self.replays = 0
        self.verify_replays = 0

    def hidden_view(self, num_rows: int) -> torch.Tensor | None:
        """View ``[num_rows, hidden_size]`` captured by the last decode or verify graph replay."""
        return None if self._hidden_buf is None else self._hidden_buf[:num_rows]

    def features_view(self, layer_ids: Sequence[int], num_rows: int) -> torch.Tensor | None:
        """Concatenated ``[num_rows, len(layer_ids) * hidden_size]`` features from last replay."""
        if not self._feature_buffers or not layer_ids:
            return None
        return torch.cat([self._feature_buffers[lid][:num_rows] for lid in layer_ids], dim=-1)

    @property
    def buckets(self) -> tuple[int, ...]:
        """The bucket sizes this runner captures, ascending."""
        return self._buckets

    @property
    def pool(self) -> Any:
        """Shared CUDA graph memory pool handle once :meth:`capture` has run."""
        return self._pool

    @property
    def verify_buckets(self) -> tuple[int, ...]:
        """The total-row bucket sizes captured for ``VERIFY`` steps, ascending."""
        return self._verify_buckets

    @property
    def max_verify_rows(self) -> int:
        """Largest verify step row count covered by captured graphs, or 0 if none."""
        return self._verify_buckets[-1] if self._verify_buckets else 0

    @property
    def captured(self) -> bool:
        """Whether :meth:`capture` has run."""
        return bool(self._graphs)

    def release(self) -> None:
        """Drop captured CUDA graphs, metadata, and buffer views to free device memory."""
        self._graphs.clear()
        self._pruned_topk_graphs.clear()
        self._meta.clear()
        self._verify_graphs.clear()
        self._verify_meta.clear()
        self._commit_graph = None
        self._kv_buffers.clear()
        self._latent_kv_buffers.clear()
        self._state_buffers.clear()
        self._pool = None

    def bucket_for(self, step: StepInput) -> int | None:
        """The smallest bucket that can replay ``step``, or ``None`` if it must run eagerly."""
        if step.mode is ForwardMode.DECODE:
            if not self._graphs or step.num_rows != step.num_requests:
                return None
            compatible = getattr(self._model.ops.attention, "decode_bucket_compatible", None)
            for bucket in self._buckets:
                if bucket >= step.num_requests and (
                    compatible is None or compatible(step.num_requests, bucket)
                ):
                    return bucket
            return None
        if step.mode is ForwardMode.VERIFY:
            if not self._verify_graphs:
                return None
            for bucket in self._verify_buckets:
                if bucket >= step.num_rows:
                    return bucket
            return None
        return None

    def capture(self) -> list[CapturedBucket]:
        """Capture every bucket, largest first, in one shared memory pool.

        Returns:
            What each bucket cost, in ascending bucket order.
        """
        attention = self._model.ops.attention
        builder = self._builder
        decode_metadata: Callable[..., AttentionMetadata] = attention.graph_metadata
        if builder.share_prefixes:
            decode_metadata = partial(decode_metadata, share_prefixes=True)
        results: list[CapturedBucket] = []
        self._pool = torch.cuda.graph_pool_handle()
        kept_buckets: list[int] = []
        for bucket in reversed(self._buckets):
            started = time.monotonic()
            torch.cuda.synchronize(self._device)
            before = torch.cuda.memory_reserved(self._device)
            try:
                metas = tuple(
                    decode_metadata(bucket, builder.max_blocks, builder.block_size, self._device)
                    for _ in range(builder.num_groups)
                )
                self._meta[bucket] = metas
                pruned_head = self._model.pruned_head
                use_pruned_bucket = (
                    pruned_head is not None
                    and bucket <= 4
                    and (bucket == 1 or pruned_head.max_batch >= 1)
                )
                use_vt_bucket = False
                if use_pruned_bucket and pruned_head is not None:
                    try:
                        pruned_head.ensure_batch(bucket, sampling=True)
                    except Exception:
                        use_pruned_bucket = False
                elif pruned_head is not None and bucket > 4:
                    from ayaka.ops.backends.cuda import kernels

                    logit_bytes = (
                        bucket
                        * pruned_head.vocab_size
                        * self._model.compute_dtype.torch_dtype.itemsize
                    )
                    if (
                        kernels.has_vocab_tiled_head()
                        and logit_bytes >= _VOCAB_TILED_MIN_LOGIT_BYTES
                    ):
                        pruned_head.ensure_vocab_tiled(
                            bucket,
                            dtype=self._model.compute_dtype.torch_dtype,
                            sampling=True,
                        )
                        use_vt_bucket = True
                for greedy in (True, False):
                    for masked in (False, True):
                        self._graphs[bucket, greedy, masked] = self._capture_one(
                            bucket, greedy, masked, metas
                        )
                if (use_pruned_bucket or use_vt_bucket) and pruned_head is not None:
                    for masked in (False, True):
                        self._pruned_topk_graphs[bucket, masked] = self._capture_one(
                            bucket, False, masked, metas, use_pruned_topk=True
                        )
                torch.cuda.synchronize(self._device)
                after = torch.cuda.memory_reserved(self._device)
                kept_buckets.append(bucket)
                results.append(
                    CapturedBucket(bucket, max(after - before, 0), time.monotonic() - started)
                )
            except torch.cuda.OutOfMemoryError as exc:
                if bucket == 1:
                    raise
                self._meta.pop(bucket, None)
                for greedy in (True, False):
                    for masked in (False, True):
                        self._graphs.pop((bucket, greedy, masked), None)
                for masked in (False, True):
                    self._pruned_topk_graphs.pop((bucket, masked), None)
                torch.cuda.empty_cache()
                logger.warning(
                    "dropping decode CUDA graph bucket %d due to out-of-memory: %s",
                    bucket,
                    exc,
                )
        self._buckets = tuple(sorted(kept_buckets))
        results.reverse()
        kept_verify: list[int] = []
        for vbucket in reversed(self._verify_buckets):
            started = time.monotonic()
            torch.cuda.synchronize(self._device)
            before = torch.cuda.memory_reserved(self._device)
            try:
                vmeta = attention.verify_graph_metadata(
                    vbucket,
                    builder.max_requests + 1,
                    builder.max_blocks,
                    builder.block_size,
                    self._device,
                )
                self._verify_meta[vbucket] = vmeta
                pruned_head = self._model.pruned_head
                if pruned_head is not None:
                    if vbucket <= 4:
                        try:
                            pruned_head.ensure_batch(vbucket, sampling=True)
                        except Exception:
                            logger.debug(
                                "skipping PrunedHead batch setup for verify bucket %d", vbucket
                            )
                    else:
                        from ayaka.ops.backends.cuda import kernels

                        v_logit_bytes = (
                            vbucket
                            * pruned_head.vocab_size
                            * self._model.compute_dtype.torch_dtype.itemsize
                        )
                        if (
                            kernels.has_vocab_tiled_head()
                            and v_logit_bytes >= _VOCAB_TILED_MIN_LOGIT_BYTES
                        ):
                            pruned_head.ensure_vocab_tiled(
                                vbucket,
                                dtype=self._model.compute_dtype.torch_dtype,
                                sampling=True,
                            )
                for greedy in (True, False):
                    self._verify_graphs[vbucket, greedy] = self._capture_verify(
                        vbucket, greedy, vmeta
                    )
                if self._verify_scratch is not None and self._commit_graph is None:
                    self._commit_graph = StateCommitGraph(
                        self._verify_scratch,
                        self._model.ops.linear_attention,
                        self._state_buffers,
                        max_requests=builder.max_requests,
                        max_rows=vbucket,
                        device=self._device,
                        pool=self._pool,
                    )
                torch.cuda.synchronize(self._device)
                after = torch.cuda.memory_reserved(self._device)
                kept_verify.append(vbucket)
                results.append(
                    CapturedBucket(vbucket, max(after - before, 0), time.monotonic() - started)
                )
            except torch.cuda.OutOfMemoryError as exc:
                self._verify_meta.pop(vbucket, None)
                self._verify_graphs.pop((vbucket, True), None)
                self._verify_graphs.pop((vbucket, False), None)
                torch.cuda.empty_cache()
                logger.warning(
                    "dropping verify CUDA graph bucket %d due to out-of-memory: %s",
                    vbucket,
                    exc,
                )
        self._verify_buckets = tuple(sorted(kept_verify))
        logger.info(
            "captured CUDA graphs for decode buckets %s and verify buckets %s: %d bytes in %.1fs",
            list(self._buckets),
            list(self._verify_buckets),
            sum(item.bytes for item in results),
            sum(item.seconds for item in results),
        )
        return results

    def _capture_verify(self, bucket: int, greedy: bool, meta: AttentionMetadata) -> Any:
        tokens, batch, sampled = self._builder.graph_views(bucket)
        batch = replace(batch, all_greedy=greedy)
        self._reset_verify_inputs(bucket)
        scratch = self._verify_scratch
        context = ForwardContext(
            attention=meta,
            kv_buffers=self._kv_buffers,
            state_buffers=self._state_buffers,
            linear_attention=(
                None if scratch is None else self._builder.graph_verify_linear_metadata(bucket)
            ),
            linear_verify=None if scratch is None else scratch.make_graph_view(),
            feature_sink=self._feature_sink,
            input_embeds=self._graph_embeds[:bucket] if self._graph_embeds is not None else None,
        )

        pruned = self._model.pruned_head
        use_pruned_verify_greedy = (
            pruned is not None and greedy and bucket <= 4 and pruned.max_batch >= bucket
        )
        use_vt_verify_greedy = False
        if pruned is not None and greedy and bucket > 4:
            from ayaka.ops.backends.cuda import kernels

            v_logit_bytes = (
                bucket * pruned.vocab_size * self._model.compute_dtype.torch_dtype.itemsize
            )
            use_vt_verify_greedy = (
                kernels.has_vocab_tiled_head() and v_logit_bytes >= _VOCAB_TILED_MIN_LOGIT_BYTES
            )

        def body() -> None:
            hidden = self._model(tokens, context)
            if self._hidden_buf is not None:
                self._hidden_buf[:bucket].copy_(hidden)
            if use_pruned_verify_greedy and pruned is not None:
                pruned.argmax(hidden, sampled)
                return
            if use_vt_verify_greedy and pruned is not None:
                pruned.vocab_tiled_argmax(hidden, sampled)
                return
            logits = self._model.compute_logits(hidden)
            self._sampler.sample(logits, batch, sampled, None)

        return self._capture_body(body, bucket)

    def _reset_verify_inputs(self, bucket: int) -> None:
        builder = self._builder
        rows = torch.zeros(builder.max_requests + 1, dtype=torch.int32)
        rows[0] = bucket
        lengths = torch.zeros(builder.max_requests + 1, dtype=torch.int32)
        table = torch.zeros((builder.max_requests + 1, builder.max_blocks), dtype=torch.int32)
        self._model.ops.attention.update_verify_graph_metadata(
            self._verify_meta[bucket], rows, lengths, table
        )
        if self._graph_embeds is not None:
            self._graph_embeds[:bucket].zero_()
        builder.reset_graph_inputs(bucket)

    def _capture_one(
        self,
        bucket: int,
        greedy: bool,
        masked: bool,
        metas: tuple[AttentionMetadata, ...],
        *,
        use_pruned_topk: bool = False,
    ) -> Any:
        tokens, batch, sampled = self._builder.graph_views(bucket)
        batch = replace(batch, all_greedy=greedy)
        layer_attention = {
            layer_id: meta
            for meta, layer_ids in zip(metas, self._group_layers, strict=False)
            for layer_id in layer_ids
        }
        linear_meta = self._builder.graph_linear_metadata(bucket) if self._state_buffers else None
        sealkv_view = (
            self._sealkv_manager.make_graph_view(
                self._sealkv_layer_map, self._sealkv_graph_bufs, bucket
            )
            if self._sealkv_manager is not None and self._sealkv_graph_bufs is not None
            else None
        )
        on_layer_end = None
        if sealkv_view is not None and sealkv_view.flashcore_pager is not None:
            fc_pager = sealkv_view.flashcore_pager
            on_layer_end = make_flashcore_layer_end_hook(self._model, sealkv_view, fc_pager)
            if on_layer_end is not None:
                sealkv_view = replace(sealkv_view, flashcore_active=True)
                fc_pager.wake()
        context = ForwardContext(
            attention=metas[0],
            kv_buffers=self._kv_buffers,
            layer_attention=layer_attention,
            latent_kv_buffers=self._latent_kv_buffers,
            state_buffers=self._state_buffers,
            linear_attention=linear_meta,
            feature_sink=self._feature_sink,
            sealkv=sealkv_view,
            input_embeds=self._graph_embeds[:bucket] if self._graph_embeds is not None else None,
            on_layer_end=on_layer_end,
        )
        # The same controls an eager step with only a structural mask builds, so the two draw
        # from the same float32 logits.
        controls = (
            LogitControls(
                bitmask=self._builder.graph_mask(bucket, self._words),
                bias=None,
                penalties=None,
                logprobs=(None,) * bucket,
            )
            if masked
            else None
        )

        pruned = self._model.pruned_head
        use_pruned_greedy = (
            pruned is not None
            and greedy
            and (bucket == 1 or (bucket <= 4 and pruned.max_batch >= bucket))
            and (not masked or pruned.max_batch >= bucket)
        )
        if use_pruned_greedy and pruned is not None and (masked or bucket > 1):
            from ayaka.ops.backends.cuda import kernels

            if not kernels.has_pruned_head():
                use_pruned_greedy = False
        use_vt_bucket = False
        if pruned is not None and bucket > 4:
            from ayaka.ops.backends.cuda import kernels

            logit_bytes = (
                bucket * pruned.vocab_size * self._model.compute_dtype.torch_dtype.itemsize
            )
            use_vt_bucket = (
                kernels.has_vocab_tiled_head() and logit_bytes >= _VOCAB_TILED_MIN_LOGIT_BYTES
            )
        pruned_topk = pruned if (use_pruned_topk and pruned is not None and bucket <= 4) else None
        vt_topk = pruned if (use_pruned_topk and pruned is not None and use_vt_bucket) else None
        sampling_ops = self._model.ops.sampling

        def body() -> None:
            hidden = self._model(tokens, context)
            if self._hidden_buf is not None:
                self._hidden_buf[:bucket].copy_(hidden)
            if use_pruned_greedy and pruned is not None:
                pruned.argmax(hidden, sampled, bitmask=controls.bitmask if controls else None)
                return
            if use_vt_bucket and greedy and pruned is not None:
                pruned.vocab_tiled_argmax(
                    hidden, sampled, bitmask=controls.bitmask if controls else None
                )
                return
            if pruned_topk is not None:
                pruned_topk.sample_topk(
                    hidden,
                    batch,
                    sampled,
                    sampling_ops=sampling_ops,
                    bitmask=controls.bitmask if controls else None,
                )
                return
            if vt_topk is not None:
                vt_topk.vocab_tiled_sample_topk(
                    hidden,
                    batch,
                    sampled,
                    sampling_ops=sampling_ops,
                    bitmask=controls.bitmask if controls else None,
                )
                return
            logits = self._model.compute_logits(hidden)
            self._sampler.sample(logits, batch, sampled, controls)

        self._reset_inputs(bucket)
        return self._capture_body(body, bucket)

    def _capture_body(self, body: Callable[[], None], rows: int) -> Any:
        """Capture ``body``, a step of ``rows`` rows, as one graph or split at paged experts."""
        if self._paged is None:
            self._warm_up(body)
            graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), paused_gc(), torch.cuda.graph(graph, pool=self._pool):
                body()
            return graph
        if self._paged.supports_monolithic():
            self._paged.graph_rows = rows
            self._warm_up(body)
            mono = self._paged.capture_monolithic(body, rows=rows, pool=self._pool)
            if mono is not None:
                return mono
        steps = SplitGraph(self._pool)
        self._paged.graph_split = steps.split
        self._paged.graph_rows = rows
        try:
            self._warm_up(body)
            with torch.inference_mode():
                steps.capture(body)
        finally:
            self._paged.graph_split = None
        steps.fuse(self._paged.native_replay)
        return steps

    def _warm_up(self, body: Callable[[], None]) -> None:
        side = _warmup_stream(self._device)
        side.wait_stream(torch.cuda.current_stream(self._device))
        with torch.inference_mode(), torch.cuda.stream(side):
            for _ in range(_WARMUP_RUNS):
                body()
        torch.cuda.current_stream(self._device).wait_stream(side)
        torch.cuda.synchronize(self._device)

    def _reset_inputs(self, bucket: int) -> None:
        """Fill a bucket's inputs with a valid all-padding step: what the capture runs on."""
        builder = self._builder
        lengths = torch.zeros(bucket, dtype=torch.int32)
        rows = torch.zeros((bucket, builder.max_blocks), dtype=torch.int32)
        for meta in self._meta[bucket]:
            self._model.ops.attention.update_graph_metadata(meta, lengths, rows)
        if self._sealkv_graph_bufs is not None:
            self._sealkv_graph_bufs.reset_for_capture(bucket)
        if self._graph_embeds is not None:
            self._graph_embeds[:bucket].zero_()
        builder.reset_graph_inputs(bucket)

    def _stage_host_embeds(self, count: int, bucket: int, *, gpu_chained: bool) -> None:
        embed = self._host_embed_module
        graph_embeds = self._graph_embeds
        host_embeds = self._host_embeds
        if embed is None or graph_embeds is None or host_embeds is None:
            return
        if self._host_embed_pending and self._host_embed_event is not None:
            # Ensure any prior non_blocking H2D copy finished reading the shared pinned buffer
            # before CPU overwrites it under async overlap.
            self._host_embed_event.synchronize()
            self._host_embed_pending = False
        if count > 0:
            tok_cpu = (
                self._builder.buffers["tokens"][:count].cpu()
                if gpu_chained
                else self._builder.host_tokens[:count]
            )
            torch.index_select(embed.weight, 0, tok_cpu, out=host_embeds[:count])
        if count < bucket:
            host_embeds[count:bucket].zero_()
        graph_embeds[:bucket].copy_(host_embeds[:bucket], non_blocking=True)
        if self._host_embed_event is not None:
            self._host_embed_event.record(torch.cuda.current_stream(graph_embeds.device))
            self._host_embed_pending = True

    def launch(
        self,
        step: StepInput,
        masks: Mapping[int, NDArray[np.uint32]] | None = None,
        *,
        staged_hook: Callable[[], None] | None = None,
        on_staged: Callable[[], None] | None = None,
    ) -> StagedDecode:
        """Write ``step`` into the graph's inputs and queue its replay; wait for nothing.

        Everything here is host work and asynchronous copies: the device is never read, so the
        step's only synchronisation is :meth:`run`'s read of the sampled tokens.

        Args:
            step: A decode step.
            masks: The allowed tokens, as ``uint32`` words, of the requests that have a
                constraint, by index in the step. Any entry replays a graph that applies the
                masks; every request without one allows every token.
            staged_hook: Called once the step's inputs are queued, before the replay.
            on_staged: Optional callback invoked on the compute stream after staging inputs
                and before graph replay (used for on-device token chaining and H2D events).

        Raises:
            EngineError: If no captured bucket can replay the step (check :meth:`bucket_for`).
            BackendError: If the backend refuses the step's metadata.
        """
        bucket = self.bucket_for(step)
        if bucket is None:
            raise EngineError(f"step {step.step_id} cannot be replayed by a decode graph")
        staged = self._builder.stage_decode(step, bucket)
        masked = bool(masks)
        if masks:
            self._builder.stage_mask(masks, bucket)
        group_rows = staged.group_block_rows or (staged.block_rows,)
        for meta, rows in zip(self._meta[bucket], group_rows, strict=True):
            self._model.ops.attention.update_graph_metadata(meta, staged.kv_lengths, rows)
        if self._sealkv_manager is not None and self._sealkv_graph_bufs is not None:
            if self._sealkv_manager.flashcore_pager is not None:
                self._sealkv_manager.flashcore_pager.wake()
            kv_lens = [start + 1 for start in step.start_positions]
            self._sealkv_manager.stage_graph_decode(
                step.request_ids,
                kv_lens,
                step.start_positions,
                bucket,
                self._sealkv_graph_bufs,
                slot=step.step_id & 1,
            )
        if staged_hook is not None:
            staged_hook()
        if on_staged is not None:
            on_staged()
        if self._graph_embeds is not None:
            gpu_chained = bool(step.prev_token_sources) or any(
                placeholder_row(known[0]) is not None for known in step.tokens if known
            )
            self._stage_host_embeds(staged.count, bucket, gpu_chained=gpu_chained)
        if self._paged is not None:
            self._paged.graph_rows = staged.count
        if staged.pruned_topk and (bucket, masked) in self._pruned_topk_graphs:
            self._pruned_topk_graphs[bucket, masked].replay()
        else:
            self._graphs[bucket, staged.all_greedy, masked].replay()
        self.replays += 1
        return staged

    def run(
        self, step: StepInput, masks: Mapping[int, NDArray[np.uint32]] | None = None
    ) -> list[TokenId]:
        """Replay ``step`` and return the token each of its requests drew, in step order.

        Raises:
            EngineError: If no captured bucket can replay the step (check :meth:`bucket_for`).
            BackendError: If the backend refuses the step's metadata.
        """
        staged = self.launch(step, masks)
        return self._builder.read_sampled(staged.count)

    def launch_verify(self, step: StepInput, drafts: Sequence[Sequence[TokenId]]) -> StagedVerify:
        """Stage a ``VERIFY`` step into a captured total-row bucket and queue its replay."""
        bucket = self.bucket_for(step)
        if bucket is None or step.mode is not ForwardMode.VERIFY:
            raise EngineError(f"verify step {step.step_id} cannot be replayed by a verify graph")
        staged = self._builder.stage_verify(step, drafts, bucket)
        self._model.ops.attention.update_verify_graph_metadata(
            self._verify_meta[bucket],
            staged.rows_per_request,
            staged.kv_lengths,
            staged.block_rows,
        )
        if self._graph_embeds is not None:
            self._stage_host_embeds(staged.num_rows, bucket, gpu_chained=False)
        if self._paged is not None:
            self._paged.graph_rows = staged.num_rows
        self._verify_graphs[bucket, staged.all_greedy].replay()
        self.verify_replays += 1
        return staged

    def commit_state(self) -> bool:
        """Queue the accepted rows of the last verify step; ``False`` if the caller must do it."""
        return self._commit_graph is not None and self._commit_graph.replay()

    def run_verify(
        self, step: StepInput, drafts: Sequence[Sequence[TokenId]]
    ) -> tuple[StagedVerify, list[TokenId]]:
        """Replay a ``VERIFY`` step and return ``(staged, sampled_tokens)`` in one D2H sync."""
        staged = self.launch_verify(step, drafts)
        return staged, self._builder.read_sampled(staged.num_rows)


#: The stream the warm-up runs of every capture on a device use, kept for the process.
_warmup_streams: dict[torch.device, torch.cuda.Stream] = {}


def _warmup_stream(device: torch.device) -> torch.cuda.Stream:
    """The one side stream the warm-up runs before every capture on ``device`` share.

    PyTorch gives every (cuBLAS handle, stream) pair a workspace from the caching allocator
    (8,519,680 bytes on an L4) and keeps it until the process exits, even after the stream is
    gone. A new stream per captured graph therefore left about 100 MiB behind every engine that
    captured graphs; one stream per device, like the capture stream PyTorch itself keeps, costs
    one workspace per device.
    """
    stream = _warmup_streams.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device)
        _warmup_streams[device] = stream
    return stream
