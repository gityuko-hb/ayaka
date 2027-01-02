"""The one place that wires the packages of the engine together.

:func:`build_engine` takes an :class:`~ayaka.configs.engine.EngineConfig` and returns a running
:class:`~ayaka.engine.core.EngineCore`. The order is the order of the dependencies::

    free memory of the device         measured first, before anything is allocated
    device capabilities               the dtype and CUDA graphs the config asks for exist here
    ops backend                       from the config's backend list, for this device and dtype
                                      (graph-safe families only when CUDA graphs are on)
    memory plan                       plan_budget over the weights (the model built on the meta
                                      device: nothing read yet), the KV cost of the model and, on
                                      a GPU, the last start-up profile measured for this key;
                                      plan_engine stops here, which is what ``ayaka plan`` prints
    model                             load the weights
    KV cache                          tensors (KVPool), bookkeeping (KVCacheManager) and, unless
                                      the config turns it off, the prefix cache
    tokenizer                         checked against the model's vocabulary and context
    scheduler, runner, processors     and the engine that runs them, with the stat loggers
    start-up run (GPU only)           measure activations and runtime memory, capture the decode
                                      graphs, reserve it all in the ledger, compare the ledger with
                                      the device, save the profile for the next start-up

Nothing here is a decision of its own except one: the memory plan hands the whole pool to the KV
cache, which is right for a GPU that holds only this engine and wrong for the host's RAM, so on the
CPU the cache is sized for the requests that can run at once, not for all the free memory.

This module imports torch inside :func:`build_engine`, not at import, so importing the engine
package stays cheap and a command line that only prints help never loads it.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final, Literal

from ayaka.core.errors import CapacityError, ConfigError, ModelLoadError
from ayaka.device.capabilities import device_capabilities
from ayaka.engine._plan_helpers import (
    compute_budget,
    device_weights_bytes,
    free_device_bytes,
    library_versions,
    max_running,
    pruned_head_bytes,
    pruned_head_raw_bytes,
    reject_shared_prefix_reads,
    release_cached_device_memory,
    resolve_kv_codec,
    resolve_serving_model_config,
    rotary_buffer_bytes,
    should_offload_embed_to_host,
    should_offload_pruned_head_to_host,
    tokenizer_service,
)
from ayaka.engine.core import EngineCore
from ayaka.engine.input import InputProcessor
from ayaka.engine.output import OutputProcessor
from ayaka.engine.profile import ProfileKey, load_profile, pruned_head_cache_directory
from ayaka.engine.startup import startup_run
from ayaka.engine.weight_placement import (
    UNMEASURED_RUNTIME_BYTES,
    check_host_room,
    choose_host_rows,
    host_room_bytes,
    place_weights,
    placement_config,
    placement_units,
)
from ayaka.kvcache.manager import KVCacheManager
from ayaka.kvcache.prefix.hash_cache import HashPrefixCache
from ayaka.kvcache.prefix.hashing import ChainRoot
from ayaka.kvcache.state_slots import StateCheckpointStore, StateSlotPool
from ayaka.kvcache.storage.spec import KVGroup, KVSpec, LatentKVGroup, RecurrentStateGroup
from ayaka.memory.budget import DraftCost
from ayaka.memory.placement import WeightAccess
from ayaka.metrics.loggers import LoggingStatLogger, PrometheusStatLogger
from ayaka.metrics.manager import StatLoggerManager
from ayaka.ops.kvcache import RAW_CODEC
from ayaka.scheduler.scheduler import Scheduler
from ayaka.utils.math_utils import div_ceil

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from ayaka.configs.engine import EngineConfig
    from ayaka.configs.model import ModelConfig
    from ayaka.device.capabilities import DeviceCapabilities
    from ayaka.device.info import DeviceInfo
    from ayaka.engine.profile import StartupProfile
    from ayaka.engine.recorder import SessionRecorder
    from ayaka.execution.runner import ModelRunner
    from ayaka.kvcache.storage.pool import KVPool, LatentKVPool, RecurrentStatePool
    from ayaka.memory.budget import BudgetPlan
    from ayaka.memory.placement import WeightPlacement
    from ayaka.metrics.loggers import StatLogger
    from ayaka.ops.backend import OpsBackend
    from ayaka.scheduler.native import NativeScheduler
    from ayaka.tokenizers.contracts import LoadedTokenizer
    from ayaka.tokenizers.service import TokenizerService
    from ayaka.weights.quant import QuantFormat

__all__ = ["STATS_LOG_INTERVAL", "EnginePlan", "build_engine", "plan_engine"]

logger = logging.getLogger(__name__)

#: Seconds between two lines of the logging stat logger.
STATS_LOG_INTERVAL: Final = 10.0

#: Rows up to which the graphs of shared steps are captured at start-up with ``mixed_budget``.
_MIXED_GRAPH_ROWS: Final = 512


@dataclass(frozen=True, slots=True)
class EnginePlan:
    """What an engine would get on this machine, worked out without reading a weight.

    :func:`plan_engine` makes it and :func:`build_engine` builds from it, so ``ayaka plan`` and
    a real start-up print the same numbers from the same code.

    Attributes:
        directory: The checkpoint directory.
        device: The device.
        baseline_bytes: Its free memory, read before anything was allocated.
        capabilities: What the device can run.
        providers: Which backend serves each op family.
        model_config: The model's architecture.
        group: The KV cache group of the model.
        weights_bytes: Bytes of the weights as they sit on the device (8-bit weights and their
            scales for a quantized checkpoint), a shared tensor counted once.
        budget: The memory plan (the same function the engine uses, with the last start-up
            profile measured for this machine and model when there is one).
        kv_blocks: Logical block capacity including the padding block. With tiering,
            GPU scratch is tracked separately from the host-backed logical sequence.
        max_running: Requests that run at once.
        max_blocks_per_request: Blocks of one request's longest context.
        reserve_tokens: Tokens of KV one request must be able to hold.
        chunk_tokens: Most tokens one prefill step carries: the scheduler's budget, capped by
            what the memory headroom supports.
        profile_key: The key of the start-up profile.
        profiled: Whether a start-up profile measured before fed the plan.
        quantization: The label of the checkpoint's 8-bit recipe
            (:attr:`~ayaka.weights.quant.QuantFormat.name`), or ``None`` for 16- or 32-bit weights.
        stored_types: For a GGUF file, the tensors of each GGML type (its ``weights_bytes`` are
            the header's tensor sizes); ``None`` for a safetensors checkpoint.
        displaced_kv_blocks: KV blocks the loaded drafters take from plain decoding's plan.
        displaced_kv_basis: What ``displaced_kv_blocks`` counts: ``"plain profile"`` when plain
            decoding's own start-up profile was saved, so its verify-window graphs and sampling
            peak are in it; ``"draft only"`` when it was not, so only the drafters' weights and
            cache are; empty when no drafter is loaded.
        context_tokens: The longest sequence the engine serves when ``max_model_len`` caps the
            model's; 0 serves the model's whole context. Read :attr:`context`.
        placement: Which memory owns each weight, with ``host_memory.weight_placement="auto"``;
            ``weights_bytes`` then counts what the device holds, staging buffers included.
        host_room_bytes: Host RAM the placement could take when it was planned.
    """

    directory: Path
    device: DeviceInfo
    baseline_bytes: int
    capabilities: DeviceCapabilities
    providers: Mapping[str, str]
    model_config: ModelConfig
    group: KVGroup | LatentKVGroup
    weights_bytes: int
    budget: BudgetPlan
    kv_blocks: int
    max_running: int
    max_blocks_per_request: int
    reserve_tokens: int
    chunk_tokens: int
    profile_key: ProfileKey
    profiled: bool
    quantization: str | None = None
    stored_types: Mapping[str, int] | None = None
    groups: tuple[KVGroup | LatentKVGroup, ...] = ()
    state_group: RecurrentStateGroup | None = None
    kv_groups: int = 1
    state_bytes: int = 0
    latent_kv_bytes: int = 0
    vision_weights_bytes: int = 0
    vision_activation_bytes: int = 0
    vision_load: Literal["eager", "lazy"] = "eager"

    def __post_init__(self) -> None:
        if not self.groups:
            object.__setattr__(self, "groups", (self.group,))

    displaced_kv_blocks: int = 0
    displaced_kv_basis: str = ""
    context_tokens: int = 0
    sealkv_fixed_bytes: int = 0
    sealkv_tiered: bool = False
    sealkv_tiered_index_bytes: int = 0
    sealkv_tiered_total_groups: int = 0
    sealkv_tiered_scratch_blocks: int = 0
    host_cold_kv_bytes: int = 0
    embed_offloaded: bool = False
    head_offloaded: bool = False
    rotary_bytes: int = 0
    placement: WeightPlacement | None = field(default=None, repr=False)
    host_room_bytes: int = 0

    @property
    def context(self) -> int:
        """The longest sequence the engine serves: ``max_model_len``, or the model's context."""
        return self.context_tokens or self.model_config.context_length

    @property
    def block_size(self) -> int:
        """Tokens per KV block."""
        return self.group.spec.block_size

    @property
    def kv_bytes(self) -> int:
        """Bytes of the KV/latent-KV pools the engine allocates."""
        return (
            sum(
                (
                    self.sealkv_tiered_scratch_blocks
                    if self.sealkv_tiered and isinstance(group, KVGroup) and group.spec.is_sealkv
                    else self.kv_blocks
                )
                * group.spec.bytes_per_block()
                + group.spec.fixed_bytes()
                for group in (self.groups or (self.group,))
            )
            + self.sealkv_fixed_bytes
        )

    @property
    def max_context_tokens(self) -> int:
        """The longest context one request can reach here: the model's or the cache's limit."""
        return min(self.context, (self.kv_blocks - 1) * self.block_size)


def plan_engine(config: EngineConfig) -> EnginePlan:
    """Work out the memory plan of an engine without loading or allocating the model.

    Reads ``config.json`` and builds the model on torch's meta device, so the weights' size and
    the KV geometry come from the model's own code, then runs the planner the engine runs.

    Raises:
        As :func:`build_engine`, except that nothing is loaded; ``CapacityError`` when the plan
        does not fit.
    """
    plan, _, _, _ = _plan(config)
    return plan


@dataclass(frozen=True, slots=True)
class _Device:
    """The device as the plan found it, before the model was described."""

    info: DeviceInfo
    baseline: int
    baseline_reserved: int
    capabilities: DeviceCapabilities
    ops: OpsBackend
    initial_runtime_bytes: int


def _open_device(config: EngineConfig) -> _Device:
    """Read the free memory, check the device can run the config, and load the ops backend."""
    from ayaka.model_loader.loader import read_model_config
    from ayaka.ops.backend import load_backend

    device = config.device
    baseline_reserved = release_cached_device_memory(device)
    info, baseline = free_device_bytes(device)
    capabilities = device_capabilities(info)
    capabilities.check(device)
    logger.info("device: %s", capabilities.describe())
    ops = load_backend(
        device.backends,
        device=device.device_type,
        dtype=device.dtype,
        cuda_graph=device.uses_cuda_graph,
        head_dim=read_model_config(config.source).head_dim,
        compute_capability=info.compute_capability if info.is_cuda else None,
    )
    initial_runtime_bytes = 0
    if device.device_type == "cuda":
        # Cross-check the pre-start-up NVML baseline against CUDA's first reading. The difference
        # is the CUDA context, backend allocations and, under WSL2, the gap between the two
        # reporters; carry it into the cold plan so the first start does not over-commit VRAM.
        from ayaka.device.context import Device

        cuda_free = Device(device.device).memory().free
        initial_runtime_bytes = max(baseline - cuda_free, 0)
        logger.info(
            "device free cross-check: NVML %d bytes before the backend, CUDA %d bytes after it "
            "(%d bytes runtime gap)",
            baseline,
            cuda_free,
            initial_runtime_bytes,
        )
    return _Device(info, baseline, baseline_reserved, capabilities, ops, initial_runtime_bytes)


def _draft_groups(
    config: EngineConfig,
    model_config: ModelConfig,
    groups: tuple[KVGroup | LatentKVGroup, ...],
    *,
    quant: QuantFormat | None = None,
) -> tuple[tuple[KVGroup | LatentKVGroup, ...], tuple[DraftCost, ...]]:
    """The KV groups with the drafter's layers, and what the drafter costs the memory plan.

    MTP keeps its KV as one more layer of the model's single KV group; a DFlash drafter has its
    own weights and cache. With no drafter, the groups are unchanged and the costs empty.
    """
    spec = config.speculative
    dtype = config.device.dtype
    group = groups[0]
    if (
        spec.enabled
        and spec.method == "mtp"
        and model_config.num_nextn_predict_layers >= 1
        and len(groups) == 1
        and isinstance(group, KVGroup)
    ):
        from ayaka.models.qwen3_5_mtp import describe_qwen3_5_mtp_bytes, is_qwen3_5_architecture

        if is_qwen3_5_architecture(model_config.architecture):
            mtp_bytes = describe_qwen3_5_mtp_bytes(
                model_config,
                dtype=dtype,
                quant=quant,
                offload_experts=(config.host_memory.paged_expert_slots > 0),
            )
        else:
            from ayaka.models.mimo import describe_mimo_mtp_bytes

            mtp_bytes = describe_mimo_mtp_bytes(model_config, dtype=dtype)
        widened = KVGroup(
            layer_ids=(*group.layer_ids, model_config.num_layers),
            spec=replace(group.spec, num_layers=group.spec.num_layers + 1),
        )
        return (widened,), (DraftCost(name="mtp", fixed_bytes=mtp_bytes, bytes_per_kv_token=0),)
    if spec.enabled and spec.method == "dspark" and model_config.inkling is not None:
        from ayaka.model_loader.source import resolve_source
        from ayaka.models.inkling2_dspark import (
            Inkling2DSparkConfig,
            describe_dspark_bytes,
            describe_dspark_kv_bytes_per_token,
        )

        draft = Inkling2DSparkConfig.from_directory(resolve_source(config.source))
        if draft is None:
            return groups, ()
        weights = describe_dspark_bytes(draft, head_rows=model_config.vocab_size, dtype=dtype)
        per_token = describe_dspark_kv_bytes_per_token(draft, dtype=dtype)
        return groups, (
            DraftCost(name="dspark", fixed_bytes=weights, bytes_per_kv_token=per_token),
        )
    if spec.enabled and spec.method == "dflash" and spec.draft_model:
        from ayaka.configs.model_source import ModelSourceConfig
        from ayaka.model_loader.source import resolve_source
        from ayaka.models.dflash import (
            DFlashConfig,
            describe_dflash_bytes,
            describe_dflash_kv_bytes_per_token,
        )

        draft_dir = resolve_source(
            ModelSourceConfig(
                spec.draft_model, revision=config.source.revision, offline=config.source.offline
            )
        )
        dflash_cfg = DFlashConfig.from_directory(draft_dir)
        kv_per_tok = describe_dflash_kv_bytes_per_token(dflash_cfg, dtype=dtype)
        fixed = describe_dflash_bytes(dflash_cfg, dtype=dtype)
        bytes_per_request = 0
        if spec.draft_context_cap > 0:
            if config.scheduler.max_running is not None:
                fixed += spec.draft_context_cap * kv_per_tok * config.scheduler.max_running
            else:
                bytes_per_request = spec.draft_context_cap * kv_per_tok
            kv_per_tok = 0
        return groups, (
            DraftCost(
                name="dflash",
                fixed_bytes=fixed,
                bytes_per_kv_token=kv_per_tok,
                bytes_per_request=bytes_per_request,
            ),
        )
    return groups, ()


def _serving_context(
    config: EngineConfig, model_config: ModelConfig, groups: tuple[KVGroup | LatentKVGroup, ...]
) -> tuple[int, int]:
    """``(context, reserve_tokens)``: the longest sequence served and the KV one must hold.

    Raises:
        ConfigError: If ``max_model_len`` exceeds the model's context, or the reserve the context.
    """
    group = groups[0]
    context = model_config.context_length
    if (
        len(groups) == 1
        and isinstance(group.spec, KVSpec)
        and group.spec.window is None
        and context < model_config.max_position_embeddings
    ):
        logger.warning(
            "%s was trained on %d tokens but uses a %d-token sliding window, which this "
            "engine does not implement: serving at most %d tokens per request",
            model_config.architecture,
            model_config.max_position_embeddings,
            context,
            context,
        )
    if config.max_model_len is not None:
        if config.max_model_len > context:
            raise ConfigError(
                "engine.max_model_len",
                "MAX_MODEL_LEN_EXCEEDS_CONTEXT",
                f"max_model_len={config.max_model_len} exceeds the {context} tokens "
                f"{model_config.architecture} serves",
            )
        context = config.max_model_len
    reserve_tokens = config.cache.kv_reserve_tokens or context
    if reserve_tokens > context:
        raise ConfigError(
            "cache.kv_reserve_tokens",
            "RESERVE_EXCEEDS_CONTEXT",
            f"kv_reserve_tokens={reserve_tokens} exceeds the model context of {context} tokens",
        )
    return context, reserve_tokens


def _fingerprints(
    config: EngineConfig,
    model_config: ModelConfig,
    *,
    quant: str | None,
    kv_codec: str,
    drafts: Sequence[DraftCost],
    host_embed: bool = False,
) -> tuple[str, str]:
    """``(engine, plain)``: the model fingerprints of the start-up profile, with and without the
    drafters and verify windows."""
    base = model_config.fingerprint if quant is None else f"{model_config.fingerprint}+{quant}"
    plain = base if kv_codec == RAW_CODEC else f"{base}+kv:{kv_codec}"
    if model_config.has_vision:
        plain = f"{plain}+vision:{config.device.vision_load}"
    if config.host_memory.paged_expert_slots > 0:
        plain = f"{plain}+paged:{config.host_memory.paged_expert_slots}"
        if config.host_memory.paged_expert_lookahead > 0:
            plain = f"{plain}+ahead:{config.host_memory.paged_expert_lookahead}"
        if config.host_memory.paged_expert_host_threads > 0:
            plain = f"{plain}+host_experts:{config.host_memory.paged_expert_host_threads}"
    if host_embed:
        plain = f"{plain}+host_embed"
    if config.host_memory.places_weights:
        # What a start-up measures depends on how weights are copied, not on how many are owned.
        plain = f"{plain}+placed:file{int(config.host_memory.weight_file_tier)}"
        if config.host_memory.paged_expert_host_threads > 0:
            plain = f"{plain}+host_experts:{config.host_memory.paged_expert_host_threads}"
    engine = plain
    if drafts:
        engine += "+" + "+".join(cost.name for cost in drafts)
    if config.speculative.enabled:
        # Verify windows change the graphs and the widest sampling step a start-up measures,
        # weights or none: lookup must not share plain decoding's profile, nor k=4 share k=8's.
        engine += f"+spec:{config.speculative.method}:k{config.speculative.max_draft_tokens}"
    return engine, plain


def _resolve_dca_graphs(config: EngineConfig, model: ModelConfig) -> EngineConfig:
    """The DCA reference inspects request lengths on the host during every step."""
    if model.dual_chunk_attention is None or not config.device.uses_cuda_graph:
        return config
    if config.device.cuda_graph is True:
        raise ConfigError(
            "device.cuda_graph",
            "GRAPH_INCOMPATIBLE",
            "Dual Chunk Attention requires eager execution. Pass --no-cuda-graph.",
        )
    return replace(config, device=replace(config.device, cuda_graph=False))


def _resolve_sealkv_graphs(config: EngineConfig, model: ModelConfig) -> EngineConfig:
    """SealKV Tiered and Inkling 2 SealKV relative attention inspect lengths on the host."""
    if not config.device.uses_cuda_graph:
        return config
    from ayaka.kvcache.sealkv import SEALKV_CODECS

    needs_eager = config.cache.sealkv_tiered or (
        model.inkling is not None and config.cache.kv_dtype in SEALKV_CODECS
    )
    if not needs_eager:
        return config
    if config.device.cuda_graph is True:
        raise ConfigError(
            "device.cuda_graph",
            "GRAPH_INCOMPATIBLE",
            "SealKV Tiered / Inkling 2 SealKV attention requires eager execution. "
            "Pass --no-cuda-graph.",
        )
    return replace(config, device=replace(config.device, cuda_graph=False))


def _plan(config: EngineConfig) -> tuple[EnginePlan, OpsBackend, int, StartupProfile | None]:
    """The plan, the ops backend, pre-plan torch bytes, and any loaded start-up profile."""
    from ayaka.model_loader.loader import describe_model, read_model_config, stored_weights

    config = placement_config(config)
    raw_model_config = read_model_config(config.source)
    config = _resolve_dca_graphs(config, raw_model_config)
    config = _resolve_sealkv_graphs(config, raw_model_config)
    device = config.device
    found = _open_device(config)
    info, baseline, ops = found.info, found.baseline, found.ops
    initial_runtime_bytes = found.initial_runtime_bytes
    serving_model_config = resolve_serving_model_config(raw_model_config, config)
    override = None if serving_model_config == raw_model_config else serving_model_config
    directory, model = describe_model(config.source, device, ops=ops, config_override=override)
    model_config = model.config
    quant = model.quant_format
    if config.host_memory.mlp_vram_fraction < 1.0:
        from ayaka.layers.ffn.dense import GatedMLP
        from ayaka.layers.quantization.method import UNQUANTIZED

        for mod in model.modules():
            if (
                isinstance(mod, GatedMLP)
                and mod.gate_up_proj.bias is None
                and mod.down_proj.bias is None
                and (
                    mod.gate_up_proj.method is not UNQUANTIZED
                    or mod.down_proj.method is not UNQUANTIZED
                )
            ):
                raise ConfigError(
                    "host_memory.mlp_vram_fraction",
                    "QUANTIZED_MLP_SPLIT_UNSUPPORTED",
                    "mlp_vram_fraction < 1.0 is not supported for quantized GatedMLP layers; "
                    "set mlp_vram_fraction=1.0",
                )
    kv_codec, kv_scale = resolve_kv_codec(config)
    is_sealkv_codec = False
    if kv_codec != RAW_CODEC:
        from ayaka.kvcache.sealkv import SEALKV_CODECS

        is_sealkv_codec = kv_codec in SEALKV_CODECS
    if is_sealkv_codec and not model.supports_sealkv:
        raise ConfigError(
            "cache.kv_dtype",
            "SEALKV_UNSUPPORTED",
            f"SealKV ({kv_codec}) is not supported for {model_config.architecture}; "
            "use raw or fp8_e4m3 KV cache instead",
        )

    plain_groups = model.kv_specs(
        block_size=config.cache.block_size,
        layout=ops.kvcache.layout(),
        codec=kv_codec,
        kv_scale=kv_scale,
    )
    if not plain_groups:
        raise ModelLoadError(
            f"{model_config.architecture} declared zero KV cache groups",
            context={"groups": 0},
        )
    if is_sealkv_codec and (
        len(plain_groups) != 1
        or not isinstance(plain_groups[0], KVGroup)
        or plain_groups[0].loop_binding is not None
    ):
        raise ConfigError(
            "cache.kv_dtype",
            "SEALKV_UNSUPPORTED",
            f"SealKV ({kv_codec}) requires a single non-looped standard KV group; "
            f"{model_config.architecture} declared {len(plain_groups)} group(s)",
        )
    groups, draft_costs = _draft_groups(config, model_config, plain_groups, quant=quant)
    group = groups[0]
    state_group = model.state_spec()
    if state_group is not None and config.speculative.enabled:
        drafts = state_group.spec.with_draft_rows(config.speculative.max_draft_tokens)
        state_group = replace(state_group, spec=drafts)
    block_size = group.spec.block_size
    context, reserve_tokens = _serving_context(config, model_config, groups)
    placing = config.host_memory.places_weights
    if placing and config.cache.num_blocks is None:
        # The cache takes what the running requests need; the rest of the device is for weights.
        needed = (config.scheduler.max_running or 1) * div_ceil(reserve_tokens, block_size)
        config = replace(config, cache=replace(config.cache, num_blocks=1 + needed))
    embed_offloaded = should_offload_embed_to_host(model, config)
    model_fp, plain_fp = _fingerprints(
        config,
        model_config,
        quant=None if quant is None else quant.name,
        kv_codec=kv_codec,
        drafts=draft_costs,
        host_embed=embed_offloaded,
    )

    def profile_key(fingerprint: str) -> ProfileKey:
        jit_cache = ""
        if "flashinfer" in ops.providers.values():
            from ayaka.ops.backends.flashinfer import flashinfer_cache_directory

            jit_cache = str(flashinfer_cache_directory())
        return ProfileKey.build(
            device=f"{info.name} {found.capabilities.arch}",
            model=fingerprint,
            dtype=device.dtype.label,
            providers=ops.providers.items(),
            block_size=block_size,
            libraries=library_versions(ops.providers.values()),
            kv_dtype=config.cache.kv_dtype,
            jit_cache=jit_cache,
        )

    key = profile_key(model_fp)
    previous = load_profile(key) if device.device_type == "cuda" else None
    if previous is not None:
        if initial_runtime_bytes > previous.runtime_bytes:
            logger.warning(
                "saved startup profile measured %d bytes of runtime memory, below the %d-byte "
                "NVML/CUDA gap observed now; planning with %d bytes",
                previous.runtime_bytes,
                initial_runtime_bytes,
                initial_runtime_bytes,
            )
        logger.info(
            "planning with the startup profile measured before: %d bytes of runtime memory, "
            "%d activation bytes per token, %d bytes of graphs",
            previous.runtime_bytes,
            previous.activation_bytes_per_token,
            previous.graph_bytes,
        )
    stored = stored_weights(config.source)
    vision_weights = model.vision_weight_bytes()
    units = placement_units(model) if placing else ()
    movable_bytes = sum(unit.nbytes for unit in units if unit.access is not WeightAccess.ALWAYS)
    if placing:
        base_weights = sum(unit.nbytes for unit in units) - movable_bytes
        if previous is None:
            initial_runtime_bytes = max(initial_runtime_bytes, UNMEASURED_RUNTIME_BYTES)
    elif (
        config.host_memory.paged_expert_slots > 0
        or config.host_memory.mlp_vram_fraction < 1.0
        or embed_offloaded
        or stored is None
    ):
        base_weights = device_weights_bytes(model, config)
    else:
        base_weights = stored[0]
    ph_bytes = pruned_head_bytes(model, config)
    head_offloaded = should_offload_pruned_head_to_host(model, config)
    head_saved = pruned_head_raw_bytes(model, config) if head_offloaded else 0
    spill_head_bytes = (
        pruned_head_raw_bytes(model, config, weights_spill=True)
        if (
            not head_offloaded
            and config.host_memory.offload_head_to_host is None
            and placing
            and movable_bytes > 0
        )
        else 0
    )
    weights = max(base_weights - head_saved, 0) + (
        vision_weights if device.vision_load == "eager" else 0
    )
    weights += ph_bytes
    reject_shared_prefix_reads(model, config, groups)
    rotary_bytes = rotary_buffer_bytes(model)
    is_sealkv = isinstance(group, KVGroup) and group.spec.is_sealkv
    is_sealkv_tiered = is_sealkv and config.cache.sealkv_tiered
    sealkv_fixed = 0
    sealkv_tiered_index_bytes = 0
    sealkv_tiered_total_groups = 0
    tiered_scratch = 0
    host_cold_kv_bytes = 0

    def budget_for(
        planned: tuple[KVGroup | LatentKVGroup, ...],
        profile: StartupProfile | None,
        drafts: tuple[DraftCost, ...],
        *,
        extra_sealkv_fixed: int = 0,
        gpu_reserve_tokens: int = reserve_tokens,
        tiered_running: int | None = None,
    ) -> BudgetPlan:
        budget_config = config
        if tiered_running is not None:
            budget_config = replace(
                config, scheduler=replace(config.scheduler, max_running=tiered_running)
            )
        return compute_budget(
            budget_config,
            planned,
            state_group,
            weights,
            baseline,
            gpu_reserve_tokens,
            profile,
            initial_runtime_bytes=initial_runtime_bytes,
            drafts=drafts,
            sealkv_fixed_bytes=extra_sealkv_fixed,
            rotary_bytes=rotary_bytes,
            movable_bytes=movable_bytes,
        )

    placement: WeightPlacement | None = None
    host_room = 0

    def size_active_budget() -> BudgetPlan:
        nonlocal sealkv_fixed, sealkv_tiered_index_bytes, sealkv_tiered_total_groups
        nonlocal tiered_scratch, host_cold_kv_bytes
        if is_sealkv_tiered and isinstance(group, KVGroup):
            from ayaka.kvcache.sealkv import SealKVSpec, sealkv_fixed_device_bytes
            from ayaka.kvcache.sealkv_index import sealkv_tiered_index_entry_bytes
            from ayaka.kvcache.sealkv_tiered_memory import (
                SEALKV_TIERED_GROUP_TOKENS,
                SealKVTieredPlan,
                plan_sealkv_tiered_memory,
            )
            from ayaka.utils.host_info import host_available_bytes

            skv_spec = SealKVSpec.from_kv_spec(group.spec)
            dca = model_config.dual_chunk_attention
            if dca is not None and dca.chunk_len % SEALKV_TIERED_GROUP_TOKENS:
                raise ConfigError(
                    "model.dual_chunk_attention",
                    "DCA_GROUP_ALIGNMENT",
                    "SealKV Tiered requires DCA chunk_len to be a multiple of 128 tokens",
                )
            est_chunk = config.scheduler.max_tokens_per_step
            avail_gpu = max(
                0,
                int(baseline * config.cache.memory_ratio)
                - weights
                - rotary_bytes
                - initial_runtime_bytes,
            )
            avail_host = host_available_bytes()
            entry_bytes = sealkv_tiered_index_entry_bytes(
                skv_spec.head_dim, config.cache.sealkv_index_layout
            )

            def size_tiers(count: int) -> tuple[SealKVTieredPlan, int, int, BudgetPlan]:
                # Reprice both tiers for the same batch. The physical cache is scratch
                # for one step plus up to two incomplete groups per running request.
                scratch = count * (div_ceil(est_chunk, block_size) + 16)
                try:
                    tiers = plan_sealkv_tiered_memory(
                        skv_spec,
                        seq_len=context,
                        group_budget=config.cache.sealkv_group_budget,
                        index_entry_bytes=entry_bytes,
                        max_running=count,
                        chunk_tokens=est_chunk,
                        gpu_budget_bytes=avail_gpu,
                        host_budget_bytes=avail_host,
                    )
                except ValueError as exc:
                    raise CapacityError(
                        str(exc),
                        context={"what": "SealKV Tiered two-tier KV cache", "have": avail_gpu},
                    ) from exc
                fixed = (
                    sealkv_fixed_device_bytes(skv_spec, max_running=count, chunk_tokens=est_chunk)
                    + tiers.index_gpu_bytes
                    + tiers.staging_gpu_bytes
                    + tiers.directory_gpu_bytes
                )
                priced = budget_for(
                    groups,
                    previous,
                    draft_costs,
                    extra_sealkv_fixed=fixed,
                    gpu_reserve_tokens=(scratch - 1) * block_size,
                    tiered_running=count,
                )
                # The KV floor above already covers *all* count requests. Its
                # quotient in the generic planner counts batches, not sequences.
                return tiers, fixed, scratch, replace(priced, max_running=count)

            est_running = config.scheduler.max_running or 1
            sized = size_tiers(est_running)
            if config.scheduler.max_running is None:
                # One decode row costs at least one token of the step budget.
                _, _, per_request_scratch, first_budget = sized
                high = min(
                    est_chunk,
                    first_budget.max_chunk_tokens,
                    first_budget.kv_blocks[0] // per_request_scratch,
                )
                while est_running < high:
                    mid = (est_running + high + 1) // 2
                    try:
                        trial = size_tiers(mid)
                    except CapacityError:
                        high = mid - 1
                    else:
                        sized = trial
                        est_running = mid
            tiered_plan, sealkv_fixed, tiered_scratch, sized_budget = sized
            if tiered_plan.prefer_dense_gpu:
                logger.info(
                    "sealkv_tiered: dense SealKV fits GPU (%d MiB); "
                    "keeping tiered mode as requested",
                    tiered_plan.full_sealed_gpu_bytes // (1024 * 1024),
                )
            sealkv_tiered_index_bytes = tiered_plan.index_gpu_bytes
            sealkv_tiered_total_groups = tiered_plan.num_groups_per_req * est_running
            host_cold_kv_bytes = tiered_plan.total_host_bytes
            return sized_budget
        if is_sealkv and isinstance(group, KVGroup):
            from ayaka.kvcache.sealkv import SealKVSpec, sealkv_fixed_device_bytes

            skv_spec = SealKVSpec.from_kv_spec(group.spec)
            if config.scheduler.max_running is not None:
                est_running = config.scheduler.max_running
                est_chunk = config.scheduler.max_tokens_per_step
            else:
                probe = budget_for(groups, previous, draft_costs, extra_sealkv_fixed=0)
                est_running = max_running(config, probe.max_running)
                est_chunk = min(config.scheduler.max_tokens_per_step, probe.max_chunk_tokens)
            sealkv_fixed = sealkv_fixed_device_bytes(
                skv_spec, max_running=est_running, chunk_tokens=est_chunk
            )
            sized_budget = budget_for(
                groups, previous, draft_costs, extra_sealkv_fixed=sealkv_fixed
            )
            if config.scheduler.max_running is None:
                settled_running = max_running(config, sized_budget.max_running)
                settled_chunk = min(
                    config.scheduler.max_tokens_per_step, sized_budget.max_chunk_tokens
                )
                if settled_running != est_running or settled_chunk != est_chunk:
                    sealkv_fixed = sealkv_fixed_device_bytes(
                        skv_spec, max_running=settled_running, chunk_tokens=settled_chunk
                    )
                    sized_budget = budget_for(
                        groups, previous, draft_costs, extra_sealkv_fixed=sealkv_fixed
                    )
            return sized_budget
        return budget_for(groups, previous, draft_costs)

    try:
        try:
            budget = size_active_budget()
        except CapacityError:
            if spill_head_bytes <= 0:
                raise
            head_offloaded = True
            head_saved = spill_head_bytes
            weights = max(weights - head_saved, 0)
            budget = size_active_budget()
        else:
            if spill_head_bytes > 0 and budget.expert_bytes < movable_bytes:
                head_offloaded = True
                head_saved = spill_head_bytes
                weights = max(weights - head_saved, 0)
                budget = size_active_budget()
        if placing:
            host_room = host_room_bytes(config)
            device_cap = base_weights + budget.expert_bytes
            if head_offloaded:
                # During load_model + build_pruned_head, the raw head briefly coexists with
                # GPU-placed layers before offload_head_to_host() frees it (and before KV/graphs
                # allocate). Cap only against physical free VRAM minus index + allocator margin.
                load_margin = min(1024 * 1024 * 1024, baseline // 16)
                load_ceiling = max(baseline - ph_bytes - load_margin, base_weights)
                device_cap = min(device_cap, load_ceiling)
            placement = place_weights(
                config,
                units,
                device_bytes=device_cap,
                host_bytes=host_room,
            )
            weights += placement.device_total_bytes - base_weights
    except CapacityError as exc:
        # The facts a reader needs to choose a fix: what one token of KV and the weights cost.
        bytes_per_token = sum(g.spec.bytes_per_token() for g in groups)
        raise CapacityError(
            exc.message,
            context={
                **exc.context,
                "bytes_per_token": bytes_per_token,
                "weights_bytes": weights,
                "kv_reserve_tokens": reserve_tokens,
                "model_context": context,
            },
        ) from exc

    if any(name == "mtp" for name, _ in budget.skipped) and groups is not plain_groups:
        groups = plain_groups
        group = groups[0]
        budget = budget_for(groups, previous, ())
    # What the drafter displaces is measured against plain decoding: the plain engine's own
    # start-up profile, whose graphs and sampling peak have no verify windows, when one was saved.
    # Without it only the drafter's weights and cache can be priced, and the plan says so.
    displaced_blocks = 0
    displaced_basis = ""
    if budget.loaded_drafts:
        plain_previous = (
            load_profile(profile_key(plain_fp)) if device.device_type == "cuda" else None
        )
        try:
            plain_budget = budget_for(
                plain_groups, plain_previous if plain_previous is not None else previous, ()
            )
            displaced_blocks = max(plain_budget.kv_blocks[0] - budget.kv_blocks[0], 0)
            displaced_basis = "plain profile" if plain_previous is not None else "draft only"
        except CapacityError:
            displaced_blocks = 0

    max_blocks = div_ceil(context, block_size)
    running = max_running(config, budget.max_running)
    blocks = budget.kv_blocks[0]
    if is_sealkv_tiered:
        # Host groups back the full logical sequence, including pages no longer
        # resident in the bounded sealed GPU scratch pool.
        blocks = 1 + running * max_blocks
    elif config.cache.num_blocks is None:
        floor = 1 + div_ceil(reserve_tokens, block_size)
        blocks = min(blocks, max(1 + running * max_blocks, floor))
    latent_bytes = sum(
        blocks * g.spec.bytes_per_block() + g.spec.fixed_bytes()
        for g in groups
        if isinstance(g, LatentKVGroup)
    )
    plan = EnginePlan(
        directory=directory,
        device=info,
        baseline_bytes=baseline,
        capabilities=found.capabilities,
        providers={str(family): name for family, name in ops.providers.items()},
        model_config=model_config,
        group=group,
        groups=groups,
        state_group=state_group,
        weights_bytes=weights,
        budget=budget,
        kv_blocks=blocks,
        max_running=running,
        max_blocks_per_request=max_blocks,
        reserve_tokens=reserve_tokens,
        chunk_tokens=min(config.scheduler.max_tokens_per_step, budget.max_chunk_tokens),
        profile_key=key,
        profiled=previous is not None,
        quantization=None if quant is None else quant.name,
        stored_types=None if stored is None else stored[1],
        kv_groups=len(groups),
        state_bytes=budget.state_bytes,
        latent_kv_bytes=latent_bytes,
        vision_weights_bytes=vision_weights,
        vision_activation_bytes=model.vision_activation_bytes(),
        vision_load=device.vision_load,
        displaced_kv_blocks=displaced_blocks,
        displaced_kv_basis=displaced_basis,
        context_tokens=context if config.max_model_len is not None else 0,
        sealkv_fixed_bytes=sealkv_fixed,
        sealkv_tiered=is_sealkv_tiered,
        sealkv_tiered_index_bytes=sealkv_tiered_index_bytes,
        sealkv_tiered_total_groups=sealkv_tiered_total_groups,
        sealkv_tiered_scratch_blocks=tiered_scratch,
        host_cold_kv_bytes=host_cold_kv_bytes,
        embed_offloaded=embed_offloaded,
        head_offloaded=head_offloaded,
        rotary_bytes=rotary_bytes,
        placement=placement,
        host_room_bytes=host_room,
    )
    return plan, ops, found.baseline_reserved, previous


@dataclass(frozen=True, slots=True)
class _KVStorage:
    """The KV cache of an engine: its bookkeeping, its tensors and the recurrent state."""

    kv: KVCacheManager
    pools: list[KVPool | LatentKVPool]
    state_pool: RecurrentStatePool | None
    state_checkpoints: StateCheckpointStore | None


def _disk_prefix_identity(config: EngineConfig, plan: EnginePlan, group: KVGroup) -> str:
    """Build checkpoint/KV identity for L3 disk records (chunk size matters only for MoE)."""
    parts: list[object] = [
        plan.model_config.fingerprint,
        plan.model_config.rope_cache_signature(),
        group,
        plan.state_group,
        config.device.dtype.label,
        plan.quantization,
        config.cache.kv_dtype,
    ]
    if plan.model_config.is_moe:
        parts.append(plan.chunk_tokens)
    return repr(tuple(parts))


def _kv_storage(config: EngineConfig, plan: EnginePlan, *, mtp_active: bool) -> _KVStorage:
    """Allocate the KV cache the plan sized: the prefix cache, the block bookkeeping, the pools
    of every group, the recurrent state of a hybrid model and the host tier.

    Raises:
        UnsupportedFeatureError: If the host tier is asked for a latent (MLA) KV cache.
    """
    from ayaka.core.errors import UnsupportedFeatureError
    from ayaka.engine.memory_setup import configure_disk_kv, configure_host_kv
    from ayaka.kvcache.storage.pool import KVPool, LatentKVPool, RecurrentStatePool

    device = config.device
    group, groups, state_group = plan.group, plan.groups, plan.state_group
    running, blocks = plan.max_running, plan.kv_blocks
    prefix = None
    if config.cache.prefix_cache:
        prefix = HashPrefixCache(
            ChainRoot(
                model_id=f"{config.source.fingerprint}/{plan.model_config.fingerprint}",
                dtype=group.spec.dtype.label,
                codec=group.spec.codec,
                block_size=plan.block_size,
                lookahead=1 if mtp_active else 0,
                rope_signature=plan.model_config.rope_cache_signature(),
            )
        )
    state_slots: StateSlotPool | None = None
    state_checkpoints: StateCheckpointStore | None = None
    state_pool: RecurrentStatePool | None = None
    if state_group is not None:
        state_slots = StateSlotPool(running + 1)
        state_pool = RecurrentStatePool(state_group, running + 1, device=device.device)
        if prefix is not None:
            state_checkpoints = StateCheckpointStore(
                config.cache.state_checkpoint_max_bytes,
                stride_blocks=config.cache.state_checkpoint_stride,
                policy=config.cache.state_checkpoint_policy,
                slot_bytes=state_group.spec.bytes_per_slot(),
            )
    kv = KVCacheManager(
        groups,
        [blocks] * len(groups),
        max_requests=running,
        max_blocks_per_request=plan.max_blocks_per_request,
        prefix=prefix,
        state_slots=state_slots,
        state_checkpoints=state_checkpoints,
    )
    from ayaka.kvcache.sealkv import sealkv_plain_pool_blocks

    pools: list[KVPool | LatentKVPool] = [
        LatentKVPool(grp, blocks, device=device.device)
        if isinstance(grp, LatentKVGroup)
        else KVPool(
            grp,
            sealkv_plain_pool_blocks(plan.chunk_tokens) if grp.spec.is_sealkv else blocks,
            device=device.device,
        )
        for grp in groups
    ]
    kv_pools = [pool for pool in pools if isinstance(pool, KVPool)]
    is_sealkv = any(isinstance(grp, KVGroup) and grp.spec.is_sealkv for grp in groups)
    if len(kv_pools) == len(pools) and not is_sealkv:
        configure_host_kv(kv, kv_pools, config)
    elif not is_sealkv:
        if config.host_memory.enabled:
            raise UnsupportedFeatureError(
                "host KV tiering is not supported for MLA latent KV caches yet",
                context={"features": ("host_kv",)},
            )
        kv.attach_storage(pools)
    try:
        if config.host_memory.disk_kv_dir is not None and not (
            is_sealkv and config.host_memory.flashcore_arena
        ):
            from ayaka.kvcache.disk_prefix import DiskPrefix

            if (
                len(groups) != 1
                or not isinstance(group, KVGroup)
                or (state_group is not None and state_checkpoints is None)
                or plan.model_config.has_vision
                or config.speculative.enabled
                or kv.group_block_cap(0) is not None
                or not config.cache.prefix_cache
            ):
                raise UnsupportedFeatureError(
                    "disk KV requires prefix caching and a single full-attention text KV group "
                    "without vision or speculation",
                    context={"features": ("disk_kv",)},
                )
            disk = configure_disk_kv(config)
            if disk is not None:
                try:
                    identity = _disk_prefix_identity(config, plan, group)
                    disk_prefix = DiskPrefix(disk, plan.directory, identity)
                    kv.attach_disk(disk_prefix)
                    if state_group is not None and state_checkpoints is not None:
                        from ayaka.execution.prefill_states import (
                            decode_recurrent_state,
                            encode_recurrent_state,
                        )

                        spec = state_group.spec
                        state_checkpoints.attach_disk(
                            disk_prefix,
                            encoder=encode_recurrent_state,
                            decoder=lambda raw, _s=spec: decode_recurrent_state(raw, _s),
                        )
                except BaseException:
                    if kv.disk_prefix is None:
                        disk.close()
                    raise
    except BaseException:
        if kv.disk_prefix is not None:
            kv.disk_prefix.close()
        if kv.host_store is not None:
            kv.host_store.close()
        kv.detach_storage()
        raise
    return _KVStorage(kv, pools, state_pool, state_checkpoints)


def build_engine(
    config: EngineConfig,
    *,
    tokenizer: LoadedTokenizer | None = None,
    stat_loggers: Sequence[StatLogger] = (),
    recorder: SessionRecorder | None = None,
) -> EngineCore:
    """Build an engine: plan the memory, load the model, allocate the cache, and wire the loop.

    Args:
        config: Everything that describes the run.
        tokenizer: A tokenizer to use instead of loading the one the configuration names; for
            tests and for callers that already hold one.
        stat_loggers: Loggers that get every step besides the logging one (which writes a line
            every :data:`STATS_LOG_INTERVAL` seconds at INFO); the server passes its Prometheus
            logger.
        recorder: Writes every request the engine serves as token ids (``--record``); the engine
            owns it from now on and closes it when it shuts down.

    Returns:
        An engine ready to take requests. Call :meth:`~ayaka.engine.core.EngineCore.shutdown`
        when done.

    Raises:
        ConfigError: If the device cannot run the dtype or CUDA graphs the config asks for, the
            backend list cannot serve the device and dtype (graph-safe families included, with
            graphs on), the KV reserve exceeds the model context, or the tokenizer settings cannot
            work.
        CapabilityError: If torch, the requested GPU, the Hub client or a tokenizer package is
            missing.
        ModelLoadError: If the source cannot be resolved, the checkpoint does not match the model,
            the model needs more than one KV group, or the tokenizer cannot be loaded or does not
            match the model.
        CapacityError: If the weights and a context of KV do not fit the memory the config allows;
            raised by the plan, before a weight is read.
    """
    from ayaka.engine.memory_setup import configure_weight_offload
    from ayaka.engine.speculation import build_speculation
    from ayaka.execution.runner import ModelRunner
    from ayaka.model_loader.aypk_builder import AypkBuildHandle
    from ayaka.model_loader.loader import load_model

    config = placement_config(config)
    engine_plan, ops, baseline_reserved, cached_profile = _plan(config)
    config = _resolve_dca_graphs(config, engine_plan.model_config)
    device = config.device
    if engine_plan.placement is not None:
        check_host_room(config, engine_plan.placement)
    model_config = engine_plan.model_config
    group = engine_plan.group
    groups = engine_plan.groups
    state_group = engine_plan.state_group
    context = engine_plan.context
    plan = engine_plan.budget
    key = engine_plan.profile_key
    baseline = engine_plan.baseline_bytes
    running = engine_plan.max_running
    blocks = engine_plan.kv_blocks
    spec_cfg = config.speculative
    mtp_active = (
        spec_cfg.enabled
        and spec_cfg.method == "mtp"
        and model_config.num_nextn_predict_layers >= 1
        and "mtp" in plan.loaded_drafts
    )
    has_rope_override = (
        config.rope_scaling is not None or config.yarn_factor is not None or config.auto_yarn
    )
    model = load_model(
        config.source,
        device,
        ops=ops,
        offload_experts_to_cpu=(config.host_memory.paged_expert_slots > 0),
        offload_dense_mlp_to_cpu=(config.host_memory.mlp_vram_fraction < 1.0),
        offload_embed_to_cpu=engine_plan.embed_offloaded,
        expert_pin_mode=config.host_memory.expert_pin_mode,
        weight_residency=config.host_memory.weight_residency,
        config_override=engine_plan.model_config if has_rope_override else None,
        placement=engine_plan.placement,
    )
    raw_tee = getattr(model, "_aypk_build_handle", None)
    tee_handle: AypkBuildHandle | None = raw_tee if isinstance(raw_tee, AypkBuildHandle) else None
    if tee_handle is not None:
        # Pause background Tee-Pack disk writes while offload, tokenizer load, and startup warmup
        # read small files from disk so startup latency stays uncontended.
        tee_handle.pause()
    try:
        if device.pruned_head:
            model.build_pruned_head(
                cache_dir=pruned_head_cache_directory(),
                host_head=engine_plan.head_offloaded,
            )
            if engine_plan.head_offloaded:
                release_cached_device_memory(device)
        offload = configure_weight_offload(
            model,
            config,
            ops=ops,
            device=device.device,
            extra_layers=1 if (mtp_active and model_config.is_moe) else 0,
        )
        if engine_plan.placement is not None:
            choose_host_rows(model, config)
        logger.info(
            "memory plan: %d KV blocks fit across %d group(s), %d allocated for up to %d running "
            "requests (%d tokens each at most)",
            plan.kv_blocks[0],
            len(groups),
            blocks,
            running,
            engine_plan.max_context_tokens,
        )
        storage = _kv_storage(config, engine_plan, mtp_active=mtp_active)
    except BaseException:
        if tee_handle is not None:
            tee_handle.cancel()
        raise
    kv, pools, state_pool = storage.kv, storage.pools, storage.state_pool
    state_checkpoints = storage.state_checkpoints
    sealkv_manager = None
    service: TokenizerService | None = None
    runner: ModelRunner | None = None
    try:
        service = tokenizer_service(config, model_config.vocab_size, context, tokenizer)
        sealkv_active = isinstance(group, KVGroup) and group.spec.is_sealkv
        speculation = build_speculation(
            spec_cfg,
            device=device,
            model=model,
            ops=ops,
            engine_plan=engine_plan,
            pool=pools[0],
            group=group,
            mtp_active=mtp_active,
            source=config.source,
            has_recurrent_state=state_group is not None,
            recurrent_verify_supported=bool(
                state_group is not None
                and state_group.spec.supports_verify
                # SealKV's relative attention has no form for draft windows yet.
                and not (state_group.spec.ring and sealkv_active)
            ),
            paged_expert_pool=offload.paged_expert_pool,
            paged_pool_layer_id=offload.paged_moe_layers,
        )
        proposer, controller, lookahead = (
            speculation.proposer,
            speculation.controller,
            speculation.lookahead,
        )
        from ayaka.scheduler.backend import resolve_scheduler_backend

        backend_info = resolve_scheduler_backend(config.scheduler.backend)
        native_supported = (
            proposer is None
            and not model_config.has_vision
            and state_group is None
            and not sealkv_active
            and kv.host_store is None
            and kv.disk_prefix is None
            and config.scheduler.max_in_flight == 1
            # Its queue knows neither first-token targets nor the measured prefill speed,
            # its core does not report preemptions back to the admission gate, and it does
            # not yet take live MixedBudgetComposer observations or per-request tbt_slo_ms.
            and config.scheduler.policy != "slo_slack"
            and not config.scheduler.slo_admission
            and config.scheduler.step_composer != "mixed_budget"
            and not any(
                kv.loop_share_source(i) is not None or kv.coupled_group(i) is not None
                for i in range(len(kv.groups))
            )
        )
        scheduler: Scheduler | NativeScheduler
        if backend_info.requested == "rust" and backend_info.active == "rust" and native_supported:
            from ayaka.scheduler.native import NativeScheduler

            scheduler = NativeScheduler(
                config.scheduler,
                kv,
                max_model_len=context,
                max_chunk_tokens=engine_plan.chunk_tokens,
                eos_token_ids=service.eos_token_ids,
            )
            logger.info("scheduler backend: rust (ayaka_native.NativeSchedulerCore)")
        else:
            if (
                backend_info.requested == "rust"
                and backend_info.active == "rust"
                and not native_supported
            ):
                logger.info(
                    "scheduler backend 'rust' requested, falling back to python "
                    "(requires text-only standard KV without speculative/recurrent/sealkv/host_kv/"
                    "multi-in-flight/slo_slack/mixed_budget)"
                )
            scheduler = Scheduler(
                config.scheduler,
                kv,
                max_model_len=context,
                max_chunk_tokens=engine_plan.chunk_tokens,
                eos_token_ids=service.eos_token_ids,
            )
        max_rows = ModelRunner.required_rows(
            token_budget=scheduler.token_budget,
            max_running=scheduler.max_running,
            lookahead=lookahead,
        )
        sealkv_manager = None
        sealkv_layer_ids: tuple[int, ...] = ()
        if isinstance(group, KVGroup) and group.spec.is_sealkv:
            from ayaka.kvcache.lookahead_index import LookaheadCentroidIndex
            from ayaka.kvcache.sealkv import SealKVPool, SealKVSpec, sealkv_raw_ring_blocks
            from ayaka.kvcache.sealkv_manager import SealKVSessionManager

            sealkv_spec = SealKVSpec.from_kv_spec(group.spec)
            raw_cap = sealkv_raw_ring_blocks(sealkv_spec, running, scheduler.token_budget)
            if config.cache.sealkv_tiered:
                sealed_cap = engine_plan.sealkv_tiered_scratch_blocks
            else:
                sealed_cap = max(2, blocks)
            sealkv_pool = SealKVPool(
                sealkv_spec,
                num_raw_blocks=raw_cap,
                num_sealed_blocks=sealed_cap,
                device=device.device,
            )
            if device.device_type == "cuda":
                sealkv_pool.pin_sink_in_l2()
            rope_dim = int(sealkv_spec.head_dim * model_config.partial_rotary_factor)
            if rope_dim >= sealkv_spec.head_dim:
                rope_dim = 0
            if device.sphere_blocks > 0 or config.host_memory.flashcore_arena:
                per_kv = (
                    config.host_memory.flashcore_index_per_kv_head
                    if config.host_memory.flashcore_index_per_kv_head is not None
                    else (sealkv_spec.num_kv_heads <= 4)
                )
                sealkv_pool.enable_persistent_sphere_index(
                    per_kv_head=per_kv,
                    rope_dim=rope_dim,
                )
            centroid_index = LookaheadCentroidIndex(
                num_layers=sealkv_spec.num_layers,
                max_blocks=sealed_cap,
                num_kv_heads=sealkv_spec.num_kv_heads,
                head_dim=sealkv_spec.head_dim,
                device=device.device,
            )
            arena_log = None
            pinned_ring = None
            flashcore_pager = None
            if config.host_memory.disk_kv_dir is not None and config.host_memory.flashcore_arena:
                from pathlib import Path

                from ayaka.kvcache.flashcore import FlashCorePager, LookaheadSchedule

                arena_path = Path(config.host_memory.disk_kv_dir) / "flashcore_v2.arena"
                arena_bytes = max(4 * 1024 * 1024, config.host_memory.disk_kv_max_mb * 1024 * 1024)
                fc_schedule = LookaheadSchedule.from_model_config(
                    model_config,
                    paged_layer_ids=group.layer_ids,
                    override_lookahead=config.host_memory.flashcore_lookahead,
                )
                max_persistent = max(
                    sealed_cap, min(65536, running * engine_plan.max_blocks_per_request)
                )
                flashcore_pager = FlashCorePager(
                    sealkv_pool,
                    schedule=fc_schedule,
                    arena_path=arena_path,
                    arena_bytes=arena_bytes,
                    max_batch=running,
                    max_blocks=engine_plan.max_blocks_per_request,
                    top_k_blocks=config.host_memory.flashcore_top_k_blocks,
                    max_persistent_blocks=max_persistent,
                    index_per_kv_head=config.host_memory.flashcore_index_per_kv_head,
                    rope_dim=rope_dim,
                    verify_crc=config.host_memory.flashcore_verify_crc,
                )
                fc_stats = flashcore_pager.stats()
                logger.info(
                    "FlashCore v2 Pager enabled: family=%s d=%d banks=%d superpage=%dB "
                    "ring=%dB hugepages=%s backend=%s",
                    fc_stats.family,
                    fc_stats.lookahead,
                    fc_stats.num_banks,
                    fc_stats.superpage_bytes,
                    fc_stats.ring_total_bytes,
                    fc_stats.used_hugepages,
                    fc_stats.io_backend,
                )
            elif config.host_memory.disk_kv_dir is not None:
                from pathlib import Path

                from ayaka.kvcache.io_link import ARENA_PAGE_BYTES, ArenaSealLog
                from ayaka.memory.pinned_ring import ZeroBouncePinnedRing

                arena_root = Path(config.host_memory.disk_kv_dir) / "sealkv_arena"
                arena_bytes = max(4 * 1024 * 1024, config.host_memory.disk_kv_max_mb * 1024 * 1024)
                arena_log = ArenaSealLog(
                    arena_root,
                    max_bytes=arena_bytes,
                    enable_doorbell=(device.device_type == "cuda"),
                )
                sealed_block_payload = (
                    sealkv_spec.num_layers
                    * sealkv_spec.num_kv_heads
                    * (sealkv_spec.k_record_bytes + sealkv_spec.v_record_bytes)
                )
                slot_bytes = (
                    div_ceil(sealed_block_payload + 32, ARENA_PAGE_BYTES) * ARENA_PAGE_BYTES
                )
                pinned_ring = ZeroBouncePinnedRing(
                    num_slots=16,
                    slot_bytes=slot_bytes,
                    register_cuda=(device.device_type == "cuda"),
                )
                arena_log.register_pinned_ring(pinned_ring)
                logger.info(
                    "SealKV L3 Arena enabled: root=%s backend=%s doorbell=%s hugepages=%s",
                    arena_root,
                    arena_log.backend,
                    arena_log.io_link.has_doorbell,
                    pinned_ring.used_hugepages,
                )
            moe_chunk = (
                max(kv.block_size, scheduler.token_budget // kv.block_size * kv.block_size)
                if model_config.is_moe
                else 0
            )
            sealkv_manager = SealKVSessionManager(
                sealkv_pool,
                model_id=(
                    f"{config.source.fingerprint}/{model_config.fingerprint}"
                    f"/rope:{model_config.rope_cache_signature()}"
                    + (f"/moe-chunk-v2/{moe_chunk}" if moe_chunk else "")
                ),
                moe_chunk_tokens=moe_chunk,
                enable_prefix_cache=config.cache.prefix_cache,
                arena_log=arena_log,
                pinned_ring=pinned_ring,
                centroid_index=centroid_index,
                flashcore_pager=flashcore_pager,
                auto_spill_to_arena=(arena_log is not None or flashcore_pager is not None),
            )
            if config.cache.sealkv_tiered:
                from ayaka.kvcache.sealkv_groups import GroupDirectory
                from ayaka.kvcache.sealkv_host_tier import ActiveColdSlabStore
                from ayaka.kvcache.sealkv_index import GroupIndexPool

                cold_slot_cap = max(2, engine_plan.sealkv_tiered_total_groups + 1)
                tiered_dir = GroupDirectory(cold_slot_cap)
                tiered_host = ActiveColdSlabStore(
                    sealkv_spec,
                    max_slots=cold_slot_cap,
                    max_batch=max(1, running),
                    max_stage_groups=config.cache.sealkv_group_budget,
                    device=device.device,
                )
                tiered_idx = GroupIndexPool(
                    sealkv_spec,
                    max_slots=cold_slot_cap,
                    layout=config.cache.sealkv_index_layout,
                    device=device.device,
                )
                sealkv_manager.attach_tiered(
                    directory=tiered_dir,
                    host_store=tiered_host,
                    index_pool=tiered_idx,
                    group_budget=config.cache.sealkv_group_budget,
                    read_mode=config.cache.sealkv_read_mode,
                    guard_policy=config.cache.sealkv_guard_policy,
                    guard_eps=config.cache.sealkv_guard_eps,
                    dca=model_config.dual_chunk_attention,
                )
            kv.attach_sealkv(
                sealkv_manager,
                chunk_tokens=scheduler.token_budget,
                whole_chunks=model_config.is_moe,
            )
            if config.host_memory.enabled:
                from ayaka.engine.memory_setup import configure_host_kv

                configure_host_kv(kv, [sealkv_pool.raw_pool_view(group)], config)
            sealkv_layer_ids = group.layer_ids
        verify_scratch = None
        if state_group is not None and state_group.spec.supports_verify and proposer is not None:
            from ayaka.kvcache.state_verify import LinearVerifyScratch

            verify_scratch = LinearVerifyScratch(
                state_group.spec,
                # A prefill chunk may be wider than every draft window together.
                max_verify_rows=min(max_rows, scheduler.max_running * (1 + lookahead)),
                device=device.device,
                layer_ids=state_group.layer_ids,
            )
        runner = ModelRunner(
            model,
            pools,
            kv.table,
            max_rows=max_rows,
            device=device.device,
            eos_token_ids=service.eos_token_ids,
            state_pool=state_pool,
            state_checkpoints=state_checkpoints,
            sealkv_manager=sealkv_manager,
            sealkv_layer_ids=sealkv_layer_ids,
            piecewise_graph=device.piecewise_graph,
            sphere_blocks=device.sphere_blocks,
            share_prefixes=device.share_prefix_reads,
            verify_scratch=verify_scratch,
            release_vision_after_prefill=(device.vision_load == "lazy"),
            speculative=spec_cfg,
            proposer=proposer,
            controller=controller,
            max_in_flight=config.scheduler.max_in_flight,
        )
        startup = None
        if device.device_type == "cuda":
            startup = startup_run(
                config,
                runner,
                pools,
                state_pool=state_pool,
                key=key,
                plan=plan,
                baseline=baseline,
                baseline_reserved=baseline_reserved,
                chunk_tokens=scheduler.token_budget,
                running=scheduler.max_running,
                draft_bytes=speculation.draft_bytes,
                cached_profile=cached_profile,
            )
            if config.scheduler.step_composer == "mixed_budget" and runner.piecewise is not None:
                # The sizes that steps with a target are chosen from. Captured by the first step
                # that needs it, one would hold up the very requests it is meant to keep going.
                runner.piecewise.capture_up_to(_MIXED_GRAPH_ROWS)
        registered_collectors: list[tuple[Any, Any]] = []
        for stat_logger in stat_loggers:
            if isinstance(stat_logger, PrometheusStatLogger):
                from ayaka.engine.kv_metrics import KVCacheCollector

                collector = KVCacheCollector(kv)
                stat_logger.registry.register(collector)
                registered_collectors.append((stat_logger.registry, collector))
        try:
            engine = EngineCore(
                scheduler=scheduler,
                runner=runner,
                kv=kv,
                input_processor=InputProcessor(
                    service,
                    max_model_len=context,
                    vocab_size=model_config.vocab_size,
                    structured_backend=config.structured_backend,
                    vision=model_config.vision_spec,
                ),
                output_processor=OutputProcessor(service, abort=scheduler.abort),
                tokenizer=service,
                model_config=model_config,
                plan=plan,
                startup=startup,
                stats=StatLoggerManager(
                    loggers=(LoggingStatLogger(), *stat_loggers), log_interval=STATS_LOG_INTERVAL
                ),
                recorder=recorder,
                async_scheduling=config.scheduler.async_scheduling,
                device=device.device,
                dtype=device.dtype.label,
                backends=device.backends,
                cuda_graph=bool(startup and startup.graphs),
                metric_collectors=tuple(registered_collectors),
            )
            if tee_handle is not None:
                tee_handle.resume()
            return engine
        except BaseException:
            for registry, collector in registered_collectors:
                with contextlib.suppress(KeyError):
                    registry.unregister(collector)
            raise
    except BaseException:
        if tee_handle is not None:
            tee_handle.cancel()
        if runner is not None:
            with contextlib.suppress(Exception):
                runner.release_all_speculative()
            with contextlib.suppress(Exception):
                runner.release()
        if sealkv_manager is not None:
            sealkv_manager.close()
        if kv.disk_prefix is not None:
            kv.disk_prefix.close()
        if kv.host_store is not None:
            kv.host_store.close()
        kv.detach_storage()
        if service is not None:
            service.close()
        raise
