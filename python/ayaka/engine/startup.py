"""The start-up run of an engine: measure, capture the graphs, fill the ledger, reconcile it.

``startup_run`` is the last step of :func:`ayaka.engine.build.build_engine` on a GPU. It measures
what the model needs beyond its weights and the cache, captures the CUDA graphs (the decode buckets
and, when speculation is on, the verify windows) and checks the memory plan against the device.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from ayaka.core.errors import ConfigError
from ayaka.engine.profile import (
    ProfileKey,
    StartupReport,
    measure_startup,
    profile_save_issues,
    reconcile,
    save_profile,
    should_save_profile,
)
from ayaka.memory.budget import MemoryBudget

if TYPE_CHECKING:
    from ayaka.configs.engine import EngineConfig
    from ayaka.execution.runner import ModelRunner
    from ayaka.kvcache.storage.pool import KVPool, LatentKVPool, RecurrentStatePool
    from ayaka.memory.budget import BudgetPlan

__all__ = ["sampled_rows", "startup_run", "verify_buckets"]

logger = logging.getLogger(__name__)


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
) -> StartupReport:
    """Measure, capture the graphs, fill the ledger and check it against the device (GPU only).

    ``draft_bytes`` are the weights of a speculative drafter loaded beside the model: the ledger
    holds them apart from the model's own, so the reconciliation counts them once.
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
    profile = measure_startup(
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
    budget = MemoryBudget(baseline)
    budget.reserve("weights", profile.weights_bytes)
    if draft_bytes > 0:
        budget.reserve("draft", min(draft_bytes, budget.free_bytes))
    budget.reserve("kv", profile.kv_bytes)
    if state_bytes:
        budget.reserve("state", min(state_bytes, budget.free_bytes))
    budget.reserve("runtime", min(profile.runtime_bytes, budget.free_bytes))
    # The prefill peak still counts toward capacity. Only retained workspace is live
    # after the allocator returns freed scratch to the driver.
    retained = profile.workspace_bytes - profile.released_activation_bytes
    reserve = profile.sampling_peak_bytes + profile.released_activation_bytes
    budget.reserve("workspace", min(retained, budget.free_bytes))
    budget.reserve("reserve", min(reserve, budget.free_bytes))
    captured = ()
    paged = config.host_memory.paged_expert_slots > 0
    limit = paged_graph_rows(runner.model) if paged else None
    if limit is not None:
        buckets = tuple(bucket for bucket in buckets if bucket <= limit)
    if config.device.uses_cuda_graph and limit == 0:
        if config.device.cuda_graph is True:
            raise ConfigError(
                "device.cuda_graph",
                "GRAPH_INCOMPATIBLE",
                "CUDA graphs cannot be used with this paged expert configuration; "
                "pass --no-cuda-graph",
            )
        logger.info("CUDA Graph disabled for dynamic paged expert transfers")
    elif config.device.uses_cuda_graph and buckets:
        windows = verify_buckets(config, runner, running) if limit is None else ()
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
    log = logger.info if reconciliation.matches else logger.warning
    log(
        "memory ledger %d bytes, allocator plus runtime %d bytes (difference %d, tolerance %d); "
        "the driver reports %d bytes lost since the baseline (diagnostic difference %d); "
        "plan: %d usable, %d headroom",
        reconciliation.ledger_bytes,
        reconciliation.measured_bytes,
        reconciliation.difference_bytes,
        reconciliation.tolerance_bytes,
        reconciliation.device_bytes,
        reconciliation.device_difference_bytes,
        plan.usable_bytes,
        plan.headroom_bytes,
    )
    if should_save_profile(reconciliation, reading):
        save_profile(profile)
    else:
        issues = "; ".join(profile_save_issues(reconciliation, reading))
        logger.warning("skipping saving startup profile %s: %s", key.digest(), issues)
    return StartupReport(
        profile=profile, budget=budget, reconciliation=reconciliation, graphs=captured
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
