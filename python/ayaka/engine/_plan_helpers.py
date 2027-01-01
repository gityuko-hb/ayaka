"""Internal device probing, KV codec validation, and budget helpers for engine construction."""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Any, Final

from ayaka.core.errors import (
    AyakaError,
    BackendError,
    CapabilityError,
    CapacityError,
    ConfigError,
    ModelLoadError,
    UnsupportedFeatureError,
)
from ayaka.memory.budget import BudgetInputs, ExpertCost, KVCost, StateCost, plan_budget
from ayaka.ops.kvcache import FP8_E4M3_CODEC, RAW_CODEC
from ayaka.tokenizers.service import TokenizerService
from ayaka.utils.dtypes import DType
from ayaka.utils.math_utils import div_ceil

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ayaka.configs.device import DeviceConfig
    from ayaka.configs.engine import EngineConfig
    from ayaka.configs.model import ModelConfig
    from ayaka.device.info import DeviceInfo
    from ayaka.engine.profile import StartupProfile
    from ayaka.kvcache.storage.spec import KVGroup, LatentKVGroup, RecurrentStateGroup
    from ayaka.memory.budget import BudgetPlan, DraftCost
    from ayaka.models.base import CausalLM
    from ayaka.tokenizers.contracts import LoadedTokenizer

__all__ = [
    "compute_budget",
    "device_weights_bytes",
    "free_device_bytes",
    "library_versions",
    "max_running",
    "pruned_head_bytes",
    "pruned_head_raw_bytes",
    "reject_shared_prefix_reads",
    "release_cached_device_memory",
    "resolve_kv_codec",
    "resolve_serving_model_config",
    "rotary_buffer_bytes",
    "should_offload_embed_to_host",
    "should_offload_pruned_head_to_host",
    "tokenizer_service",
    "weights_bytes",
]

#: Requests that run at once on CPU when max_running is unset.
_HOST_MAX_RUNNING: Final = 8


def resolve_kv_codec(config: EngineConfig) -> tuple[str, float]:
    """Validate and resolve the KV cache storage codec and static FP8 scale."""
    mode = config.cache.kv_dtype
    if mode == "auto":
        return RAW_CODEC, 1.0
    if mode in ("sealkv_k4v4", "sealkv_k4v2", "sealkv_k2v2", "sealkv_v2_k4v2"):
        if config.device.device_type != "cuda" or config.device.dtype not in (
            DType.BF16,
            DType.FP16,
        ):
            raise ConfigError(
                "cache.kv_dtype",
                "SEALKV_UNSUPPORTED",
                f"--kv-dtype {mode} requires CUDA in fp16 or bf16 (got {config.device.device} / "
                f"{config.device.dtype.label})",
            )
        return mode, 1.0
    if config.device.device_type != "cuda" or config.device.dtype not in (DType.BF16, DType.FP16):
        raise ConfigError(
            "cache.kv_dtype",
            "FP8_KV_UNSUPPORTED",
            f"--kv-dtype fp8 requires CUDA in fp16 or bf16 (got {config.device.device} / "
            f"{config.device.dtype.label})",
        )
    return FP8_E4M3_CODEC, config.cache.kv_fp8_scale


def _state_cost(
    config: EngineConfig,
    state_group: RecurrentStateGroup | None,
    kv_costs: tuple[KVCost, ...],
    usable_pool_estimate: int,
    reserve_tokens: int,
    block_size: int,
) -> StateCost | None:
    if state_group is None:
        return None
    per_slot = state_group.spec.bytes_per_slot()
    if config.scheduler.max_running is not None:
        slots = config.scheduler.max_running + 1
    elif config.device.device_type == "cpu":
        slots = _HOST_MAX_RUNNING + 1
    else:
        kv_per_req = div_ceil(reserve_tokens, block_size) * sum(c.bytes_per_block for c in kv_costs)
        fit = max(1, usable_pool_estimate // max(kv_per_req + per_slot, 1))
        slots = min(fit, 32) + 1
    return StateCost(bytes_per_slot=per_slot, max_slots=slots)


def resolve_serving_model_config(model_config: ModelConfig, config: EngineConfig) -> ModelConfig:
    """Apply explicit YaRN / RoPE scaling extension to ``model_config`` when requested.

    Native RoPE remains the default when no extension is requested. Unsupported lengths
    without explicit scaling still raise :class:`ConfigError` in ``_serving_context``.
    """
    from ayaka.configs.model import RopeScaling, recommended_yarn_scaling

    if config.rope_scaling is not None:
        return model_config.with_rope_extension(
            config.rope_scaling,
            max_position_embeddings=config.max_model_len,
        )
    if config.yarn_factor is not None:
        scaling = RopeScaling(
            kind="yarn",
            factor=config.yarn_factor,
            original_max_position_embeddings=model_config.original_context_length,
        )
        return model_config.with_rope_extension(
            scaling,
            max_position_embeddings=config.max_model_len,
        )
    if config.auto_yarn and config.max_model_len is not None:
        if config.max_model_len <= model_config.context_length:
            return model_config
        scaling = recommended_yarn_scaling(
            model_config.original_context_length, config.max_model_len
        )
        if scaling is None:
            return model_config
        return model_config.with_rope_extension(
            scaling,
            max_position_embeddings=config.max_model_len,
        )
    return model_config


def rotary_buffer_bytes(model: CausalLM) -> int:
    """Total device bytes held by non-parameter :class:`RotaryEmbedding` cache buffers."""
    from ayaka.layers.rope import RotaryEmbedding

    seen: set[int] = set()
    total = 0
    for module in model.modules():
        if isinstance(module, RotaryEmbedding) and id(module.cache) not in seen:
            seen.add(id(module.cache))
            total += int(module.cache.numel() * module.cache.element_size())
    return total


def compute_budget(
    config: EngineConfig,
    groups: tuple[KVGroup | LatentKVGroup, ...],
    state_group: RecurrentStateGroup | None,
    weights: int,
    baseline: int,
    reserve_tokens: int,
    previous: StartupProfile | None,
    *,
    initial_runtime_bytes: int = 0,
    drafts: tuple[DraftCost, ...] = (),
    sealkv_fixed_bytes: int = 0,
    rotary_bytes: int = 0,
    movable_bytes: int = 0,
) -> BudgetPlan:
    """Compute the engine's memory budget from free memory, weights, and KV/state geometry.

    ``movable_bytes`` are weights that need not be on the device, on top of ``weights``. The plan
    gives them what the cache's floor leaves, counted in ``expert_bytes``.

    ``drafts`` are the speculative draft sources the plan should load when they fit: their
    weights and per-token cache come out of the memory the KV cache would otherwise take.
    """
    late_alloc_bytes = (
        max(previous.runtime_bytes, initial_runtime_bytes)
        if previous is not None
        else initial_runtime_bytes
    )
    kv_costs = tuple(
        KVCost(
            bytes_per_block=group.spec.bytes_per_block(),
            fixed_bytes=group.spec.fixed_bytes()
            + (sealkv_fixed_bytes if idx == 0 and getattr(group.spec, "is_sealkv", False) else 0),
            block_size=group.spec.block_size,
        )
        for idx, group in enumerate(groups)
    )
    approx_usable = max(
        0, int(baseline * config.cache.memory_ratio) - weights - late_alloc_bytes - rotary_bytes
    )
    state_cost = _state_cost(
        config, state_group, kv_costs, approx_usable, reserve_tokens, groups[0].spec.block_size
    )
    running_cap = (
        _HOST_MAX_RUNNING
        if config.scheduler.max_running is None and config.device.device_type == "cpu"
        else None
    )
    return plan_budget(
        BudgetInputs(
            baseline_bytes=baseline,
            memory_ratio=config.cache.memory_ratio,
            weights_bytes=weights,
            rotary_bytes=rotary_bytes,
            kv=kv_costs,
            state=state_cost,
            kv_reserve_tokens=reserve_tokens,
            kv_blocks_override=config.cache.num_blocks,
            max_running_cap=running_cap,
            allow_skip_graph=(config.device.cuda_graph is None),
            late_alloc_bytes=late_alloc_bytes,
            activation_bytes_per_token=previous.activation_bytes_per_token if previous else 0,
            # The widest sampling step's peak is kept free next to the workspace.
            activation_fixed_bytes=(
                max(previous.workspace_bytes - previous.activation_peak_bytes, 0)
                + previous.sampling_peak_bytes
                if previous
                else 0
            ),
            graph_bytes_estimate=(
                previous.graph_bytes if previous and config.device.uses_cuda_graph else 0
            ),
            drafts=drafts,
            expert=(
                ExpertCost(bytes_per_slot=1, min_slots=0, max_slots=movable_bytes)
                if movable_bytes > 0
                else None
            ),
        )
    )


def release_cached_device_memory(device: DeviceConfig) -> int:
    """Release cached torch allocator segments back to the driver before reading free memory."""
    torch = sys.modules.get("torch")
    if device.device_type != "cuda" or torch is None or not torch.cuda.is_initialized():
        return 0
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    return int(torch.cuda.memory_reserved(device.device_index or 0))


def library_versions(backends: Iterable[str]) -> dict[str, str]:
    """Versions of torch and kernel libraries the ops come from, for the profile key."""
    from importlib.metadata import PackageNotFoundError, version

    names = {"torch", "triton", *(f"{name}-python" for name in backends if name == "flashinfer")}
    found: dict[str, str] = {}
    for name in sorted(names):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            continue
    return found


def free_device_bytes(device: DeviceConfig) -> tuple[DeviceInfo, int]:
    """Return the configured device and its free memory before this engine takes any."""
    from ayaka.device.info import DeviceInfo, probe_devices

    wanted = device.device_index or 0
    for found in probe_devices():
        if found.kind == device.device_type and (found.kind == "cpu" or found.index == wanted):
            free = found.free_bytes
            if free <= 0 and found.kind == "cpu":
                free = _host_free_bytes_without_proc()
            if free <= 0:
                raise CapacityError(
                    f"cannot read the free memory of {device.device}; "
                    "without it the memory plan has nothing to divide",
                    context={"device": device.device},
                )
            return found, free
    if device.device_type == "cuda":
        # Fallback to PyTorch CUDA runtime when nvidia-ml-py (pynvml) is not installed
        # (common on Windows workstations with CUDA Toolkit + PyTorch).
        try:
            import torch

            if torch.cuda.is_available() and wanted < torch.cuda.device_count():
                free_b, total_b = torch.cuda.mem_get_info(wanted)
                get_props: Any = getattr(torch.cuda, "get_device_properties")  # noqa: B009
                props: Any = get_props(wanted)
                if free_b > 0:
                    return (
                        DeviceInfo(
                            kind="cuda",
                            index=wanted,
                            name=str(props.name),
                            total_bytes=int(total_b),
                            free_bytes=int(free_b),
                            compute_capability=(int(props.major), int(props.minor)),
                            num_sms=int(props.multi_processor_count),
                        ),
                        int(free_b),
                    )
        except Exception:  # noqa: S110 - fall through to CapabilityError
            pass
    raise CapabilityError(
        f"device.{device.device}",
        detail=f"no {device.device} device was found",
        remedy=(
            "check the NVIDIA driver and that nvidia-ml-py is installed (uv sync --extra cu130), "
            "or run on the CPU with device 'cpu'"
        ),
    )


def _host_free_bytes_without_proc() -> int:
    """Available RAM on hosts without ``/proc/meminfo``; 0 if unknown."""
    if sys.platform == "win32":
        import ctypes

        class _MemoryStatus(ctypes.Structure):
            _fields_ = (
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_phys", ctypes.c_ulonglong),
                ("avail_phys", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("avail_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("avail_virtual", ctypes.c_ulonglong),
                ("avail_extended_virtual", ctypes.c_ulonglong),
            )

        status = _MemoryStatus()
        status.length = ctypes.sizeof(_MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.avail_phys)
        return 0
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return 0


_HOST_EMBED_ARCHITECTURES: Final = frozenset(
    {
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
        "Gemma4ForCausalLM",
    }
)


def should_offload_embed_to_host(model: CausalLM, config: EngineConfig) -> bool:
    """Whether untied ``embed_tokens`` should live on CPU and stage embeddings per step."""
    if config.device.device_type == "cpu":
        return False
    pref = config.host_memory.offload_embed_to_host
    if pref is False or model.config.tie_word_embeddings:
        return False
    if model.config.architecture not in _HOST_EMBED_ARCHITECTURES:
        return False
    from ayaka.layers.embedding.token import TokenEmbedding

    if not isinstance(getattr(model, "embed_tokens", None), TokenEmbedding):
        return False
    return True if pref is True else config.host_memory.paged_expert_slots > 0


def weights_bytes(model: CausalLM) -> int:
    """Bytes of the model's parameters, a shared (tied) tensor counted once."""
    return sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())


def should_offload_pruned_head_to_host(
    model: CausalLM,
    config: EngineConfig,
    *,
    weights_spill: bool = False,
) -> bool:
    """Whether an untied output head should offload to pinned Host-UVA RAM for ``pruned_head``.

    When ``host_memory.offload_head_to_host`` is ``None`` (auto), offload only when VRAM is under
    weight pressure: explicit paged/fractionated experts, or ``weight_placement="auto"`` when
    movable weights would otherwise spill to host memory (``weights_spill=True``).
    """
    if not config.device.pruned_head or config.device.device_type != "cuda":
        return False
    if model.config.tie_word_embeddings:
        return False
    pref = config.host_memory.offload_head_to_host
    if pref is not None:
        return pref
    host_cfg = config.host_memory
    if host_cfg.paged_expert_slots > 0 or host_cfg.mlp_vram_fraction < 1.0:
        return True
    return host_cfg.places_weights and weights_spill


def pruned_head_raw_bytes(
    model: CausalLM,
    config: EngineConfig,
    *,
    weights_spill: bool = False,
) -> int:
    """Raw output-head tensor bytes freed on the device when Host-UVA head offload runs."""
    if not should_offload_pruned_head_to_host(model, config, weights_spill=weights_spill):
        return 0
    desc = model.pruned_head_descriptor()
    if desc is None:
        return 0
    total = int(desc.weight.numel() * desc.weight.element_size())
    if desc.scales is not None:
        total += int(desc.scales.numel() * desc.scales.element_size())
    if desc.zeros is not None:
        total += int(desc.zeros.numel() * desc.zeros.element_size())
    return total


def pruned_head_bytes(model: CausalLM, config: EngineConfig) -> int:
    """Device bytes of the index that ``device.pruned_head`` asks for; 0 without it.

    Raises:
        UnsupportedFeatureError: If the output head of the model cannot be indexed.
        BackendError: If the native kernels do not have the pruned head.
    """
    if not config.device.pruned_head:
        return 0
    from ayaka.layers.embedding.pruned import PrunedHead
    from ayaka.ops.backends.cuda import kernels

    weight_desc = model.pruned_head_descriptor()
    if weight_desc is None or not PrunedHead.supports_descriptor(weight_desc):
        head = (
            "none"
            if weight_desc is None
            else f"{weight_desc.weight.dtype} {list(weight_desc.weight.shape)}"
        )
        raise UnsupportedFeatureError(
            f"{model.config.architecture} has no output head that pruned_head can index: it needs "
            f"a supported weight whose width is at least 64 and a multiple of 32, and nothing "
            f"after the product (head: {head})",
            context={"features": ("pruned_head",)},
        )
    if not kernels.has_pruned_head():
        raise BackendError(
            "pruned_head needs the native CUDA kernels of this version; build them with "
            "`uv run python csrc/build_kernels.py`"
        )
    vocab, hidden = weight_desc.resolved_shape()
    return PrunedHead.index_bytes(vocab, hidden)


def reject_shared_prefix_reads(
    model: CausalLM, config: EngineConfig, groups: Sequence[KVGroup | LatentKVGroup]
) -> None:
    """Refuse ``device.share_prefix_reads`` where nothing would read anything together.

    Raises:
        UnsupportedFeatureError: If no layer keeps raw or FP8 keys and values on the device.
        BackendError: If the attention ops or the native library cannot do it.
    """
    if not config.device.share_prefix_reads:
        return
    from ayaka.kvcache.storage.spec import KVGroup as PagedGroup

    if all(not isinstance(group, PagedGroup) or group.spec.is_sealkv for group in groups):
        raise UnsupportedFeatureError(
            f"share_prefix_reads needs a raw or FP8 KV cache; {model.config.architecture} has "
            f"none with kv_dtype={config.cache.kv_dtype!r}",
            context={"features": ("share_prefix_reads",)},
        )
    available = getattr(model.ops.attention, "shares_prefixes", None)
    if available is None or not available():
        raise BackendError(
            "share_prefix_reads needs the attention of the cuda backend with the native kernels of "
            "this version: put cuda first in --backends and build them with "
            "`uv run python csrc/build_kernels.py`"
        )


def device_weights_bytes(model: CausalLM, config: EngineConfig) -> int:
    """VRAM-resident weight bytes after accounting for opt-in MoE/MLP/embed host offloading."""
    total = weights_bytes(model)
    host_cfg = config.host_memory
    offload_embed = should_offload_embed_to_host(model, config)
    if config.device.device_type == "cpu" or (
        host_cfg.paged_expert_slots == 0 and host_cfg.mlp_vram_fraction >= 1.0 and not offload_embed
    ):
        return total
    saved = 0
    pool_bytes = 0
    if offload_embed:
        from ayaka.layers.embedding.token import TokenEmbedding

        embed = getattr(model, "embed_tokens", None)
        if isinstance(embed, TokenEmbedding):
            saved += embed.weight.numel() * embed.weight.element_size()
    if host_cfg.paged_expert_slots > 0:
        packed = model.host_weight_parameters()
        saved += sum(p.numel() * p.element_size() for p in packed)
        pool_bytes += model.expert_cache_bytes(host_cfg.paged_expert_slots)

        from ayaka.layers.ffn.moe import MoEBlock

        moe_blocks = [m for m in model.modules() if isinstance(m, MoEBlock)]
        if moe_blocks:
            for blk in moe_blocks:
                saved += sum(p.numel() * p.element_size() for p in blk.experts.parameters())
            first = moe_blocks[0].experts
            is_fp8 = (
                model.quant_format is not None
                and model.config.architecture == "Qwen3_5MoeForConditionalGeneration"
            )
            elem = 1 if is_fp8 else first.gate_up_proj.element_size()
            per_slot = (2 * first.intermediate_size * first.hidden_size) + (
                first.hidden_size * first.intermediate_size
            )
            scale_bytes = 0
            if is_fp8:
                scale_bytes = (
                    (2 * first.intermediate_size // 128) * (first.hidden_size // 128)
                    + (first.hidden_size // 128) * (first.intermediate_size // 128)
                ) * 4
            # PagedExpertPool allocates (slots + 1) rows (incl. zero sentinel) plus slot_table.
            pool_bytes += (host_cfg.paged_expert_slots + 1) * (per_slot * elem + scale_bytes)
            pool_bytes += len(moe_blocks) * first.num_experts * 4
    if host_cfg.mlp_vram_fraction < 1.0:
        from ayaka.layers.ffn.dense import GatedMLP
        from ayaka.layers.quantization.method import UNQUANTIZED

        host_frac = max(0.0, min(1.0, 1.0 - host_cfg.mlp_vram_fraction))
        for mod in model.modules():
            if (
                isinstance(mod, GatedMLP)
                and mod.gate_up_proj.bias is None
                and mod.down_proj.bias is None
                and mod.gate_up_proj.method is UNQUANTIZED
                and mod.down_proj.method is UNQUANTIZED
            ):
                mlp_bytes = sum(p.numel() * p.element_size() for p in mod.parameters())
                saved += int(mlp_bytes * host_frac)
    return max(0, total - saved) + pool_bytes


def max_running(config: EngineConfig, planned: int) -> int:
    """Requests the cache is built for: config limit or planner capacity."""
    if config.scheduler.max_running is not None:
        return config.scheduler.max_running
    limit = max(1, planned)
    return min(limit, _HOST_MAX_RUNNING) if config.device.device_type == "cpu" else limit


def tokenizer_service(
    config: EngineConfig, vocab_size: int, context: int, loaded: LoadedTokenizer | None
) -> TokenizerService:
    """Build or validate the tokenizer service against the model's vocab/context."""
    tokenizer_config = config.tokenizer_config
    try:
        return TokenizerService(
            tokenizer_config, max_model_len=context, model_vocab_size=vocab_size, loaded=loaded
        )
    except AyakaError:
        raise
    except (OSError, ValueError) as exc:
        raise ModelLoadError(
            f"cannot use the tokenizer {str(tokenizer_config.tokenizer)!r}: {exc}",
            context={"tokenizer": str(tokenizer_config.tokenizer)},
        ) from exc
