"""The start-up run of an engine: measure, capture the graphs, fill the ledger, reconcile it.

``startup_run`` is the last step of :func:`ayaka.engine.build.build_engine` on a GPU. It measures
what the model needs beyond its weights and the cache, captures the CUDA graphs (the decode buckets
and, when speculation is on, the verify windows) and checks the memory plan against the device.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from ayaka.core.errors import ConfigError
from ayaka.engine.profile import (
    WEIGHT_CACHE_BUFFERS,
    ProfileKey,
    StartupProfile,
    StartupReport,
    measure_startup,
    profile_save_issues,
    reconcile,
    save_profile,
    should_save_profile,
    warm_prefill_kernels,
)
from ayaka.memory.budget import MemoryBudget

if TYPE_CHECKING:
    from ayaka.configs.engine import EngineConfig
    from ayaka.device.context import Device
    from ayaka.execution.runner import ModelRunner
    from ayaka.kvcache.storage.pool import KVPool, LatentKVPool, RecurrentStatePool
    from ayaka.memory.budget import BudgetPlan

__all__ = ["captures_graphs_by_default", "sampled_rows", "startup_run", "verify_buckets"]

logger = logging.getLogger(__name__)


def _live_device_weights_bytes(runner: ModelRunner, device: Device, fallback: int) -> int:
    """Actual parameter + resident vision + expert-cache bytes allocated on ``device``."""
    model = getattr(runner, "model", None)
    if model is None or not hasattr(model, "parameters"):
        return fallback
    dev_type = device.torch_device.type
    total = sum(p.nbytes for p in model.parameters() if p.device.type == dev_type)
    if hasattr(model, "vision_loaded") and model.vision_loaded():
        total += int(model.vision_weight_bytes())
    if hasattr(model, "named_buffers"):
        total += sum(
            buf.nbytes
            for name, buf in model.named_buffers()
            if name in WEIGHT_CACHE_BUFFERS and buf.device.type == dev_type
        )
    return int(total)


def _can_reuse_cached_profile(
    cached: StartupProfile | None,
    *,
    key: ProfileKey,
    chunk_tokens: int,
    reprofile: bool,
) -> bool:
    if reprofile or cached is None:
        return False
    return cached.key == key and cached.activation_tokens >= chunk_tokens


def _build_budget(
    baseline: int,
    profile: StartupProfile,
    *,
    draft_bytes: int,
    state_bytes: int,
    lazy_workspace: bool,
) -> MemoryBudget:
    budget = MemoryBudget(baseline)
    budget.reserve("weights", min(profile.weights_bytes, budget.free_bytes))
    if draft_bytes > 0:
        budget.reserve("draft", min(draft_bytes, budget.free_bytes))
    budget.reserve("kv", min(profile.kv_bytes, budget.free_bytes))
    if state_bytes:
        budget.reserve("state", min(state_bytes, budget.free_bytes))
    budget.reserve("runtime", min(profile.runtime_bytes, budget.free_bytes))
    if lazy_workspace:
        # Cached-profile fast path skips dummy prefill, so cuBLAS/activation scratch is not
        # allocated yet; reserve the full workspace + sampling ceiling as lazy reserve.
        budget.reserve(
            "reserve",
            min(profile.sampling_peak_bytes + profile.workspace_bytes, budget.free_bytes),
        )
    else:
        retained = profile.workspace_bytes - profile.released_activation_bytes
        reserve = profile.sampling_peak_bytes + profile.released_activation_bytes
        budget.reserve("workspace", min(retained, budget.free_bytes))
        budget.reserve("reserve", min(reserve, budget.free_bytes))
    return budget


def captures_graphs_by_default(model: object) -> bool:
    """Whether decode steps of ``model`` are captured when the user did not say."""
    from ayaka.models.base import CausalLM

    return not isinstance(model, CausalLM) or model.graph_by_default


def startup_run(
    config: EngineConfig,
    runner: ModelRunner,
    pools: KVPool | LatentKVPool | Sequence[KVPool | LatentKVPool],
    *,
    state_pool: RecurrentStatePool | None = None,
    key: ProfileKey,
    plan: BudgetPlan,
    baseline: int,
    baseline_reserved: int,
    chunk_tokens: int,
    running: int,
    draft_bytes: int = 0,
    cached_profile: StartupProfile | None = None,
) -> StartupReport:
    """Measure (or reuse cached profile), capture graphs, fill the ledger and reconcile (GPU only).

    ``draft_bytes`` are the weights of a speculative drafter loaded beside the model: the ledger
    holds them apart from the model's own, so the reconciliation counts them once. When
    ``cached_profile`` matches ``key`` and covers ``chunk_tokens`` (and ``config.device.reprofile``
    is ``False``), the expensive dummy prefill measurement is skipped and verified against
    :func:`reconcile`; any mismatch automatically falls back to a live :func:`measure_startup`.
    """
    from ayaka.device.context import Device
    from ayaka.kvcache.sealkv import SEALKV_CODECS
    from ayaka.layers.ffn.moe import paged_graph_rows
    from ayaka.ops.kvcache import RAW_CODEC

    target = Device(config.device.device)
    buckets = tuple(bucket for bucket in config.device.graph_buckets if bucket <= running) or (1,)
    pool_seq = pools if isinstance(pools, Sequence) else (pools,)
    sealkv_bytes = getattr(runner, "sealkv_pool_bytes", 0)
    kv_total_bytes = sum(pool.nbytes for pool in pool_seq) + sealkv_bytes
    state_bytes = state_pool.nbytes if state_pool is not None else 0
    # Plain dummy prefill during startup measurement runs without a SealKVStepView; present the
    # minimal plain pool as RAW_CODEC so the attention store op succeeds without BackendError.
    measure_kv_buffers = {
        layer_id: (buf._replace(codec=RAW_CODEC) if buf.codec in SEALKV_CODECS else buf)
        for layer_id, buf in runner.kv_buffers.items()
    }

    def _run_live_measure() -> StartupProfile:
        return measure_startup(
            runner.model,
            measure_kv_buffers,
            key=key,
            device=target,
            baseline_bytes=baseline,
            baseline_reserved_bytes=baseline_reserved,
            kv_bytes=kv_total_bytes,
            extra_weights_bytes=draft_bytes,
            chunk_tokens=chunk_tokens,
            buckets=buckets,
            block_size=pool_seq[0].group.spec.block_size,
            usable_blocks=pool_seq[0].usable_blocks,
            latent_kv_buffers=getattr(runner, "latent_kv_buffers", {}),
            state_buffers=getattr(runner, "state_buffers", {}),
            group_layers=getattr(runner, "group_layers", ()),
            state_bytes=state_bytes,
            sampled_rows=sampled_rows(config, runner, running),
            draw=runner.draw_for_measurement,
        )

    reused_cached = _can_reuse_cached_profile(
        cached_profile,
        key=key,
        chunk_tokens=chunk_tokens,
        reprofile=config.device.reprofile,
    )
    if reused_cached and cached_profile is not None:
        pre_reading = target.memory()
        live_weights = _live_device_weights_bytes(runner, target, cached_profile.weights_bytes)
        live_reserved = max(pre_reading.reserved - baseline_reserved, 0)
        live_reused = max(
            live_weights + draft_bytes + kv_total_bytes + state_bytes - live_reserved, 0
        )
        profile = replace(
            cached_profile,
            weights_bytes=live_weights,
            kv_bytes=kv_total_bytes,
            reused_bytes=live_reused,
            graph_bytes=0,
        )
        budget = _build_budget(
            baseline, profile, draft_bytes=draft_bytes, state_bytes=state_bytes, lazy_workspace=True
        )
        pre_reconciliation = reconcile(
            budget,
            baseline_bytes=baseline,
            baseline_reserved_bytes=baseline_reserved,
            reading=pre_reading,
            reused_bytes=profile.reused_bytes,
        )
        if not pre_reconciliation.matches or pre_reading.free <= 0:
            logger.warning(
                "cached startup profile %s did not match pre-graph memory (diff=%d B, free=%d B); "
                "falling back to live startup measurement",
                key.digest(),
                pre_reconciliation.difference_bytes,
                pre_reading.free,
            )
            reused_cached = False
            profile = _run_live_measure()
            budget = _build_budget(
                baseline,
                profile,
                draft_bytes=draft_bytes,
                state_bytes=state_bytes,
                lazy_workspace=False,
            )
    else:
        profile = _run_live_measure()
        budget = _build_budget(
            baseline,
            profile,
            draft_bytes=draft_bytes,
            state_bytes=state_bytes,
            lazy_workspace=False,
        )

    captured = ()
    graph_skip_reason = next((reason for name, reason in plan.skipped if name == "graph"), None)
    paged = config.host_memory.paged_expert_slots > 0 or config.host_memory.places_weights
    limit = paged_graph_rows(runner.model) if paged else None
    if paged and runner.model.host_weight_parameters():
        limit = 0  # a packed expert is copied when a step routes to it, which a graph cannot do
    if limit is not None:
        buckets = tuple(bucket for bucket in buckets if bucket <= limit)
    if config.device.uses_cuda_graph and graph_skip_reason is not None:
        if config.device.cuda_graph is True:
            raise ConfigError(
                "device.cuda_graph",
                "GRAPH_INCOMPATIBLE",
                f"CUDA graphs cannot fit in the planned memory headroom ({graph_skip_reason}); "
                "pass --no-cuda-graph",
            )
        logger.warning("CUDA graphs are off: %s", graph_skip_reason)
    elif config.device.uses_cuda_graph and limit == 0:
        if config.device.cuda_graph is True:
            raise ConfigError(
                "device.cuda_graph",
                "GRAPH_INCOMPATIBLE",
                "CUDA graphs cannot be used with this paged expert configuration; "
                "pass --no-cuda-graph",
            )
        logger.info("CUDA graphs are off: the host has to act inside the layers of a step")
    elif config.device.cuda_graph is None and not captures_graphs_by_default(runner.model):
        logger.info(
            "decode steps run eagerly: CUDA graphs of %s are unverified; pass --cuda-graph to "
            "capture them anyway",
            type(runner.model).__name__,
        )
    elif config.device.uses_cuda_graph and buckets:
        windows = tuple(
            rows
            for rows in verify_buckets(config, runner, running)
            if limit is None or rows <= limit
        )
        captured = tuple(
            runner.capture_graphs(
                buckets,
                verify_buckets=windows,
                allow_eager_fallback=(config.device.cuda_graph is None),
            )
        )
        if config.device.cuda_graph is True and not captured:
            raise ConfigError(
                "device.cuda_graph",
                "GRAPH_BUCKETS_INVALID",
                "explicit cuda_graph=True requested, but no CUDA graph bucket was captured",
            )
        graph_bytes = sum(item.bytes for item in captured) + runner.extra_graph_bytes
        budget.reserve("graph", min(graph_bytes, budget.free_bytes))
        profile = replace(profile, graph_bytes=graph_bytes)
    target.synchronize()
    reading = target.memory()
    reconciliation = reconcile(
        budget,
        baseline_bytes=baseline,
        baseline_reserved_bytes=baseline_reserved,
        reading=reading,
        reused_bytes=profile.reused_bytes,
    )
    if reused_cached and not reconciliation.matches:
        logger.warning(
            "cached startup profile %s diverged after graph capture (diff=%d B); "
            "re-measuring startup profile",
            key.digest(),
            reconciliation.difference_bytes,
        )
        reused_cached = False
        graph_bytes = profile.graph_bytes
        profile = replace(_run_live_measure(), graph_bytes=graph_bytes)
        budget = _build_budget(
            baseline,
            profile,
            draft_bytes=draft_bytes,
            state_bytes=state_bytes,
            lazy_workspace=False,
        )
        if graph_bytes:
            budget.reserve("graph", min(graph_bytes, budget.free_bytes))
        target.synchronize()
        reading = target.memory()
        reconciliation = reconcile(
            budget,
            baseline_bytes=baseline,
            baseline_reserved_bytes=baseline_reserved,
            reading=reading,
            reused_bytes=profile.reused_bytes,
        )

    log = logger.info if reconciliation.matches else logger.warning
    log(
        "memory ledger %d bytes, allocator plus runtime %d bytes (difference %d, tolerance %d); "
        "the driver reports %d bytes lost since the baseline (diagnostic difference %d); "
        "plan: %d usable, %d headroom%s",
        reconciliation.ledger_bytes,
        reconciliation.measured_bytes,
        reconciliation.difference_bytes,
        reconciliation.tolerance_bytes,
        reconciliation.device_bytes,
        reconciliation.device_difference_bytes,
        plan.usable_bytes,
        plan.headroom_bytes,
        " [reused cached profile]" if reused_cached else "",
    )
    profile_to_save = (
        replace(profile, graph_bytes=cached_profile.graph_bytes)
        if (
            graph_skip_reason is not None
            and cached_profile is not None
            and cached_profile.graph_bytes > 0
            and profile.graph_bytes == 0
        )
        else profile
    )
    if not reused_cached:
        if should_save_profile(reconciliation, reading):
            save_profile(profile_to_save)
        else:
            issues = "; ".join(profile_save_issues(reconciliation, reading))
            logger.warning("skipping saving startup profile %s: %s", key.digest(), issues)
    elif (
        cached_profile is not None
        and profile_to_save.graph_bytes != cached_profile.graph_bytes
        and should_save_profile(reconciliation, reading)
    ):
        save_profile(profile_to_save)
    if reused_cached and (measure_kv_buffers or getattr(runner, "latent_kv_buffers", None)):
        import torch

        if isinstance(cast("object", runner.model), torch.nn.Module):
            warm_prefill_kernels(
                runner.model,
                measure_kv_buffers,
                device=target,
                chunk_tokens=chunk_tokens,
                block_size=pool_seq[0].group.spec.block_size,
                usable_blocks=pool_seq[0].usable_blocks,
                latent_kv_buffers=getattr(runner, "latent_kv_buffers", {}),
                state_buffers=getattr(runner, "state_buffers", {}),
                group_layers=getattr(runner, "group_layers", ()),
            )
    return StartupReport(
        profile=profile,
        budget=budget,
        reconciliation=reconciliation,
        graphs=captured,
        profile_reused=reused_cached,
    )


def sampled_rows(config: EngineConfig, runner: ModelRunner, running: int) -> int:
    """Most logit rows one step samples: a full verify window per request, else one per request.

    A prefill step samples only the last row of each request, so its chunk does not count.
    """
    if not config.speculative.enabled or runner.proposer is None:
        return running
    return min(runner.builder.max_rows, running * (1 + config.speculative.max_draft_tokens))


def verify_buckets(config: EngineConfig, runner: ModelRunner, running: int) -> tuple[int, ...]:
    """Total-row CUDA graph buckets to capture when speculative decoding is active.

    No bucket is captured beyond the first one that holds a full window of every running request
    (:func:`sampled_rows`), because no step could use it. Such a bucket is not free: the driver
    keeps memory for every kernel of a graph, also after the graph is destroyed, and the ``torch``
    backend's verify attention runs more kernels the more rows it has.

    A step wider than every bucket runs eagerly; the scratch of its draw is measured at start-up
    (:func:`sampled_rows`). Capturing the widest window instead would hold that scratch a second
    time in the graph pool: 545 MB for 8 requests of 16 rows on Qwen3-8B.
    """
    if not config.speculative.enabled or runner.proposer is None:
        return ()
    k = config.speculative.max_draft_tokens
    candidates = {2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 24, 32, 48, 64, 1 + k}
    # Include common full windows without increasing the peak graph scratch budget.
    if config.speculative.controller == "fixed":
        width = 1 + min(k, config.speculative.fixed_k)
        candidates.update(n * width for n in config.device.graph_buckets if n * width <= 64)
    usable = sorted(b for b in candidates if 2 <= b <= runner.builder.max_rows)
    widest = sampled_rows(config, runner, running)
    needed = [b for b in usable if b < widest]
    return tuple(needed + [b for b in usable if b >= widest][:1])
