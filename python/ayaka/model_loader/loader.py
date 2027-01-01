"""From a source to a model that is ready to run: build, check the checkpoint, stream the weights.

::

    resolve_source          model name -> directory                       (source.py)
    config.json             -> ModelConfig -> the model class             (ayaka.models.registry)
    build on "meta"         the architecture, with no memory behind it
    bind                    every checkpoint tensor against every parameter, headers only
    materialise             memory on the device, tied parameters tied again
    stream                  stripes of the files, several at a time: read, convert, copy into place

The checkpoint is checked against the model **before** any tensor is read and before any
device memory is allocated, so a wrong checkpoint fails in moments, and the error lists
everything that is wrong at once: parameters with no tensor, tensors no parameter claims,
parameters whose stored shape differs, parameters claimed twice, and stored dtypes that
cannot be converted. "Unexpected" tensors are what the engine does not model; "missing"
ones are what the checkpoint does not have. Either way nothing is skipped silently.

Each reader has one buffer (:mod:`ayaka.model_loader.stream`) and copies from it straight into
the parameters, converted to the compute dtype by that copy, so the process never holds a second
copy of the model.

The model, not the loader, knows its checkpoint's layout (names, transposed weights, later
fused projections): see :mod:`ayaka.models.base`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import logging
import re
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import torch

from ayaka.configs.model import ModelConfig
from ayaka.configs.model_source import RequestFormat
from ayaka.core.errors import ModelLoadError, UnsupportedFeatureError
from ayaka.layers.rope import RotaryEmbedding
from ayaka.model_loader.aypk_builder import TeePackWriter
from ayaka.model_loader.packer import (
    aypk_cache_path,
    load_model_from_aypk,
    pack_quant_tag,
)
from ayaka.model_loader.placed import ExpertSlabs, PlacedWeights
from ayaka.model_loader.source import resolve_source
from ayaka.model_loader.stream import for_each_with_buffer, read_bytes, stored_view
from ayaka.models._inkling_moe import InklingMoE
from ayaka.models.registry import resolve_model
from ayaka.ops.backend import load_backend
from ayaka.utils.dtypes import DType
from ayaka.utils.host_info import host_available_bytes, host_total_ram_bytes
from ayaka.utils.parsing import parse_json_strict
from ayaka.utils.shard_file import ShardFile
from ayaka.utils.torch_utils import resolve_device
from ayaka.weights.gguf import gguf_hf_config, read_gguf
from ayaka.weights.manifest import WeightManifest
from ayaka.weights.modelopt import precision_from_config, precision_from_names
from ayaka.weights.quant import read_quant_format
from ayaka.weights.quant_plan import ModuleQuantRule, QuantPlan
from ayaka.weights.safetensors import SafetensorsFile
from ayaka.weights.stripes import STRIPE_BYTES, plan_stripes, split_tensor

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    from ayaka.configs.device import DeviceConfig
    from ayaka.configs.host_memory import ExpertPinMode, WeightResidencyMode
    from ayaka.configs.model_source import DirectIoMode, ModelSourceConfig
    from ayaka.layers.ffn.moe import StackedExperts
    from ayaka.memory.placement import WeightPlacement
    from ayaka.models.base import CausalLM
    from ayaka.models.qwen3_5 import Qwen3_5ForConditionalGeneration
    from ayaka.ops.backend import OpsBackend
    from ayaka.weights.mapping import WeightMapping
    from ayaka.weights.quant import QuantFormat
    from ayaka.weights.stripes import Stripe, TensorPiece
    from ayaka.weights.tensor import TensorRef

__all__ = [
    "describe_model",
    "load_model",
    "load_weights",
    "read_model_config",
    "should_pin_host_experts",
    "stored_quant_format",
    "stored_weights",
]

logger = logging.getLogger(__name__)

_CONFIG_FILE: Final = "config.json"
_MODELOPT_FILE: Final = "hf_quant_config.json"
_CONFIG_LIMIT: Final = 16 * 2**20
#: Stored dtypes that a copy converts correctly. Quantised and 8-bit floating formats carry
#: scales that the copy would drop, so they load only into a parameter of their own dtype.
_PLAIN_FLOATS: Final = (DType.FP64, DType.FP32, DType.FP16, DType.BF16)
#: Most of the usable host RAM that ``expert_pin_mode="auto"`` page-locks for experts. The rest
#: stays for the page cache the checkpoint is read through and for the other processes.
_AUTO_PIN_MAX_FRACTION: Final = 0.65
#: What ``"auto"`` page-locks where the host does not say how much RAM it has.
_AUTO_PIN_MAX_UNKNOWN_HOST_BYTES: Final = 8 * 2**30
#: Minimum total payload before several threads read it (avoids tiny-model overhead).
_PARALLEL_STREAM_MIN_BYTES: Final = 64 * 2**20


#: Minimum total load size before ``direct_io="auto"`` enables O_DIRECT + cache eviction.
_DIRECT_IO_AUTO_MIN_BYTES: Final = 2**30


def resolve_direct_io(mode: DirectIoMode, total_bytes: int) -> tuple[bool, bool]:
    """Return ``(use_direct, drop_cache)`` for a load of ``total_bytes`` bytes."""
    if mode == "on":
        return (True, True)
    if mode == "off" or total_bytes < _DIRECT_IO_AUTO_MIN_BYTES:
        return (False, False)
    avail = host_available_bytes()
    if avail is None or total_bytes > int(avail * 0.5):
        return (True, True)
    return (False, False)


def should_pin_host_experts(
    total_host_bytes: int, target_is_cuda: bool, mode: ExpertPinMode
) -> bool:
    """Whether experts held in host RAM are page-locked as a whole.

    Page-locked experts are packed into one slab per layer and copied straight to the device. The
    others are copied through the pool's small pinned ring, which costs one more copy per miss.
    """
    if not target_is_cuda or total_host_bytes <= 0:
        return False
    if mode == "all":
        return True
    if mode == "staging":
        return False
    # A miss of a pageable expert goes through the staging ring, one more copy of its bytes. For a
    # model that misses thousands of experts per prompt this costs more than page-locking at start.
    limits = [b for b in (host_available_bytes(), host_total_ram_bytes()) if b is not None]
    if not limits:
        return total_host_bytes <= _AUTO_PIN_MAX_UNKNOWN_HOST_BYTES
    return total_host_bytes <= int(min(limits) * _AUTO_PIN_MAX_FRACTION)


def _collect_host_param_names(
    model: CausalLM,
    target: torch.device,
    *,
    offload_experts_to_cpu: bool,
    offload_dense_mlp_to_cpu: bool,
    offload_embed_to_cpu: bool = False,
) -> set[str]:
    names: set[str] = set()
    mod_list = list(cast("Iterable[tuple[str, torch.nn.Module]]", model.named_modules()))
    if offload_experts_to_cpu:
        from ayaka.layers.ffn.moe import MoEBlock

        for mod_name, module in mod_list:
            if isinstance(module, MoEBlock):
                prefix = f"{mod_name}.experts." if mod_name else "experts."
                for p_name, _ in module.experts.named_parameters():
                    names.add(f"{prefix}{p_name}")
    if offload_dense_mlp_to_cpu and target.type != "cpu":
        from ayaka.layers.ffn.dense import GatedMLP
        from ayaka.layers.quantization.method import UNQUANTIZED

        for mod_name, module in mod_list:
            if (
                isinstance(module, GatedMLP)
                and module.gate_up_proj.bias is None
                and module.down_proj.bias is None
                and module.gate_up_proj.method is UNQUANTIZED
                and module.down_proj.method is UNQUANTIZED
            ):
                prefix = f"{mod_name}." if mod_name else ""
                for p_name, _ in module.named_parameters():
                    names.add(f"{prefix}{p_name}")
    if offload_embed_to_cpu and target.type != "cpu" and not model.config.tie_word_embeddings:
        from ayaka.layers.embedding.token import TokenEmbedding

        embed = getattr(model, "embed_tokens", None)
        if isinstance(embed, TokenEmbedding):
            names.add("embed_tokens.weight")
    return names


def _materialize_model(
    model: CausalLM,
    target: torch.device,
    *,
    offload_experts_to_cpu: bool,
    offload_dense_mlp_to_cpu: bool,
    offload_embed_to_cpu: bool = False,
    expert_pin_mode: ExpertPinMode = "auto",
    zero_copy_host: bool = False,
    weight_residency: WeightResidencyMode = "auto",
) -> ExpertSlabs | None:
    """Materialise parameters on ``target``, keeping offloaded MoE/MLP/embed submodules on CPU.

    Returns the page-locked slabs that the experts are to be streamed into, or ``None`` when the
    experts have parameters of their own. The caller installs the slabs once they are filled.
    When ``zero_copy_host=True`` and ``expert_pin_mode`` leaves the host tensors pageable, skips
    allocating full CPU storage for those parameters so ``load_model_from_aypk`` can bind zero-copy
    ``mmap`` views. Page-locked ones get their memory: a paged pool is far slower without it.
    """
    if target.type == "cpu" and not (offload_experts_to_cpu and model.quant_format is not None):
        if zero_copy_host:
            for module in model.modules():
                for name, param in list(module.named_parameters(recurse=False)):
                    placeholder = (
                        torch.empty(param.shape, dtype=param.dtype, device="cpu")
                        if param.numel() == 0
                        else torch.empty((), dtype=param.dtype, device="cpu").expand(param.shape)
                    )
                    module.register_parameter(
                        name, torch.nn.Parameter(placeholder, requires_grad=False)
                    )
                for name, buf in list(module.named_buffers(recurse=False)):
                    module.register_buffer(name, torch.empty_like(buf, device="cpu"))
            return None
        model.to_empty(device=target)
        return None

    if not offload_experts_to_cpu and not offload_dense_mlp_to_cpu and not offload_embed_to_cpu:
        model.to_empty(device=target)
        return None

    from ayaka.utils.torch_memory import empty_host_tensor

    fp8_experts = (
        offload_experts_to_cpu
        and model.quant_format is not None
        and model.config.architecture == "Qwen3_5MoeForConditionalGeneration"
    )
    if fp8_experts and (model.config.hidden_size % 128 or model.config.moe_intermediate_size % 128):
        raise ModelLoadError("FP8 paging requires Qwen3.5 MoE with 128-aligned projections")

    host_params: set[int] = set()
    expert_host_params: set[int] = set()
    embed_host_params: set[int] = set()
    fp8_experts_mods: list[torch.nn.Module] = []
    routed_experts: list[StackedExperts] = []
    if offload_experts_to_cpu:
        from ayaka.layers.ffn.moe import MoEBlock

        for module in model.modules():
            if isinstance(module, MoEBlock):
                routed_experts.append(module.experts)
                if fp8_experts:
                    fp8_experts_mods.append(module.experts)
                for param in module.experts.parameters():
                    expert_host_params.add(id(param))
        if target.type != "cpu":
            # Packed experts have no slab to be repacked into: pin them where they are read.
            host_params.update(id(param) for param in model.host_weight_parameters())
    if offload_dense_mlp_to_cpu and target.type != "cpu":
        from ayaka.layers.ffn.dense import GatedMLP
        from ayaka.layers.quantization.method import UNQUANTIZED

        for module in model.modules():
            if (
                isinstance(module, GatedMLP)
                and module.gate_up_proj.bias is None
                and module.down_proj.bias is None
                and module.gate_up_proj.method is UNQUANTIZED
                and module.down_proj.method is UNQUANTIZED
            ):
                for param in module.parameters():
                    host_params.add(id(param))
    if offload_embed_to_cpu and target.type != "cpu" and not model.config.tie_word_embeddings:
        from ayaka.layers.embedding.token import TokenEmbedding

        embed = getattr(model, "embed_tokens", None)
        if isinstance(embed, TokenEmbedding):
            embed.host_resident = True
            embed_host_params.add(id(embed.weight))

    if not host_params and not expert_host_params and not embed_host_params:
        model.to_empty(device=target)
        return None

    total_host_bytes = sum(
        (
            param.numel()
            if fp8_experts and name in ("gate_up_proj", "down_proj")
            else param.numel() * param.element_size()
        )
        for module in model.modules()
        for name, param in module.named_parameters(recurse=False)
        if id(param) in host_params or id(param) in expert_host_params
    )
    if weight_residency in ("mmap", "prefetch") and zero_copy_host:
        pin_host = False
    elif weight_residency == "resident":
        pin_host = target.type == "cuda" and total_host_bytes > 0 and expert_pin_mode != "staging"
    else:
        pin_host = should_pin_host_experts(total_host_bytes, target.type == "cuda", expert_pin_mode)
    # Decided while the host RAM is still free: once the experts are read, they take up the very RAM
    # that the rule looks at. The pool pages the experts by this decision.
    for experts in routed_experts:
        experts.page_lock = pin_host
    # The formats a paged pool reads from a slab. Other quantized experts are expanded as they load.
    fill_slabs = pin_host and bool(routed_experts) and (fp8_experts or model.quant_format is None)
    logger.debug(
        "materialising %d bytes of host offloaded weights (pin_host=%s, mode=%s, zero_copy=%s)",
        total_host_bytes,
        pin_host,
        expert_pin_mode,
        zero_copy_host,
    )
    for module in model.modules():
        for name, param in list(module.named_parameters(recurse=False)):
            if id(param) in host_params or id(param) in expert_host_params:
                p_dtype = (
                    torch.float8_e4m3fn
                    if fp8_experts and name in ("gate_up_proj", "down_proj")
                    else param.dtype
                )
                if fill_slabs and id(param) in expert_host_params:
                    # No memory of its own: its rows go to the slab of the layer.
                    shell = torch.empty(param.shape, dtype=p_dtype, device="meta")
                    module.register_parameter(name, torch.nn.Parameter(shell, requires_grad=False))
                elif zero_copy_host and not pin_host:
                    # 0-byte strided placeholder on CPU with matching logical shape & dtype;
                    # replaced in place by zero-copy mmap view in load_model_from_aypk.
                    placeholder = torch.empty((), dtype=p_dtype, device="cpu").expand(param.shape)
                    module.register_parameter(
                        name, torch.nn.Parameter(placeholder, requires_grad=False)
                    )
                else:
                    tensor, _ = empty_host_tensor(
                        tuple(param.shape),
                        p_dtype,
                        pinned=pin_host and id(param) in host_params,
                        allow_pageable=True,
                    )
                    module.register_parameter(name, torch.nn.Parameter(tensor, requires_grad=False))
            elif id(param) in embed_host_params:
                if zero_copy_host:
                    placeholder = torch.empty((), dtype=param.dtype, device="cpu").expand(
                        param.shape
                    )
                    module.register_parameter(
                        name, torch.nn.Parameter(placeholder, requires_grad=False)
                    )
                else:
                    module.register_parameter(
                        name,
                        torch.nn.Parameter(
                            torch.empty(tuple(param.shape), dtype=param.dtype, device="cpu"),
                            requires_grad=False,
                        ),
                    )
            else:
                module.register_parameter(
                    name,
                    torch.nn.Parameter(torch.empty_like(param, device=target), requires_grad=False),
                )
        for name, buf in list(module.named_buffers(recurse=False)):
            module.register_buffer(name, torch.empty_like(buf, device=target))
    if fill_slabs:
        return ExpertSlabs(model)
    for exp_mod in fp8_experts_mods:
        for sname, pname in (("gate_up_scale", "gate_up_proj"), ("down_scale", "down_proj")):
            weight = exp_mod.get_parameter(pname)
            scale_t, _ = empty_host_tensor(
                (weight.shape[0] // 128, weight.shape[1] // 128),
                torch.float32,
                pinned=False,
                allow_pageable=True,
            )
            exp_mod.register_buffer(sname, scale_t)
    return None


def load_model(
    source: ModelSourceConfig,
    device: DeviceConfig,
    *,
    ops: OpsBackend | None = None,
    offload_experts_to_cpu: bool = False,
    offload_dense_mlp_to_cpu: bool = False,
    offload_embed_to_cpu: bool = False,
    expert_pin_mode: ExpertPinMode = "auto",
    weight_residency: WeightResidencyMode = "auto",
    max_workers: int | None = None,
    config_override: ModelConfig | None = None,
    placement: WeightPlacement | None = None,
) -> CausalLM:
    """Build the model a source describes and load its weights.

    Steps: resolve the source to a directory; read ``config.json`` and look its
    architecture up in the registry; build the model on the meta device; check the
    checkpoint against it; allocate on ``device``; tie shared parameters; stream the
    tensors in, converted to ``device.dtype``. The model is returned in evaluation mode.
    The architecture it was built from is ``model.config`` and its ops are ``model.ops``.

    Args:
        source: Where the model is. Only safetensors checkpoints are read: ``format`` may be
            ``AUTO`` or ``SAFETENSORS``.
        device: Where to put it and which compute dtype and ops backends to use.
        ops: The ops backend the model calls. Pass the one the rest of the engine uses so
            the model, the KV layout and the attention plan agree; ``None`` builds it from
            ``device.backends``.
        placement: Which memory owns each weight, planned from this model's units. It takes the
            place of the ``offload_*`` arguments and of the packed cache.

    Returns:
        The model, with every parameter materialised on the device and filled.

    Raises:
        ModelLoadError: If the format is not one this build reads, the source cannot be
            resolved, ``config.json`` is missing or invalid, the architecture is not
            registered, a file is corrupt, or the checkpoint does not match the model.
            The last lists every mismatch (see :func:`load_weights`).
        ConfigError: If ``device`` names a backend that cannot serve this device and dtype.
        CapabilityError: If torch, the requested GPU or ``huggingface_hub`` (for a repo id)
            is not available.
    """
    _require_readable_format(source)
    gguf = _gguf_path(source)
    if gguf is not None:
        raise ModelLoadError(
            f"{gguf}: running GGUF tensors is not implemented; `ayaka plan` reads the file's "
            "header and plans it, but the engine loads safetensors checkpoints only",
            context={"path": str(gguf), "format": "gguf"},
        )
    started = time.monotonic()
    directory = resolve_source(source)
    config, quant = _read_checkpoint_config(directory)
    if config_override is not None:
        config = config_override
    model_class = resolve_model(config.architecture)
    backend = ops or load_backend(
        device.backends, device=device.device_type, dtype=device.dtype, head_dim=config.head_dim
    )
    target = resolve_device(device.device, capability="model_loader")

    model = _on_meta(directory, model_class, config, quant, backend, device)
    loaded_from_pack = False
    pack_path: Path | None = None
    pack_sha: bytes | None = None
    if source.pack_cache != "off" and (placement is None or placement.is_resident):
        quant_tag = pack_quant_tag(quant, offload_experts=offload_experts_to_cpu)
        pack_path, pack_sha = aypk_cache_path(
            directory, compute_dtype=device.dtype, quant_tag=quant_tag
        )
        if pack_path.is_file():
            host_names = _collect_host_param_names(
                model,
                target,
                offload_experts_to_cpu=offload_experts_to_cpu,
                offload_dense_mlp_to_cpu=offload_dense_mlp_to_cpu,
                offload_embed_to_cpu=offload_embed_to_cpu,
            )
            # On CPU-only loads with pack_cache enabled, every row-major parameter can zero-copy.
            zc_names = (
                set[str]()
                if weight_residency == "resident"
                else (
                    host_names if target.type != "cpu" else {n for n, _ in model.named_parameters()}
                )
            )
            slabs, rejected = None, False
            try:
                slabs = _materialize_model(
                    model,
                    target,
                    offload_experts_to_cpu=offload_experts_to_cpu,
                    offload_dense_mlp_to_cpu=offload_dense_mlp_to_cpu,
                    offload_embed_to_cpu=offload_embed_to_cpu,
                    expert_pin_mode=expert_pin_mode,
                    zero_copy_host=bool(zc_names),
                    weight_residency=weight_residency,
                )
                model.tie_weights()
                load_model_from_aypk(
                    model,
                    pack_path,
                    expected_source_sha256=pack_sha,
                    zero_copy_host_params=zc_names,
                    pack_verify=source.pack_verify,
                    weight_residency=weight_residency,
                    direct_io=source.direct_io,
                )
                if slabs is not None:
                    slabs.install()
                model.tie_weights()
                model.initialize_buffers()
                loaded_from_pack = True
                logger.info("loaded packed AYPK01 cache %s", pack_path)
            except ModelLoadError as exc:
                if source.pack_cache == "require":
                    raise
                logger.warning(
                    "ignoring stale/invalid AYPK01 cache %s (%s); falling back to safetensors",
                    pack_path,
                    str(exc),  # a handler that keeps the record would keep the model through exc
                )
                rejected = True
                model = _on_meta(directory, model_class, config, quant, backend, device)
            if rejected:
                # The slabs of the refused file may be most of the RAM: free them before new ones.
                slabs = None
                gc.collect()
        elif source.pack_cache == "require":
            raise ModelLoadError(
                f"{directory}: pack_cache='require' but packed cache {pack_path} does not exist; "
                f"run `ayaka pack {directory} --dtype {device.dtype.label}` first",
                context={"path": str(pack_path)},
            )

    if placement is not None and not placement.is_resident:
        bound, manifest = _bind(model, directory)
        # A paged pool brings its own page-locked ring; packed experts are copied from the slab.
        packed = any(isinstance(module, InklingMoE) for module in model.modules())
        pin_host = packed and should_pin_host_experts(
            placement.host_bytes, target.type == "cuda", expert_pin_mode
        )
        placed = PlacedWeights(model, placement, bound, target, pin_host=pin_host)
        model.tie_weights()
        model.initialize_buffers()
        _stream(
            model, bound, manifest=manifest, max_workers=max_workers, direct_io=source.direct_io
        )
        placed.install()
    elif not loaded_from_pack:
        bound, manifest = _bind(model, directory)
        slabs = _materialize_model(
            model,
            target,
            offload_experts_to_cpu=offload_experts_to_cpu,
            offload_dense_mlp_to_cpu=offload_dense_mlp_to_cpu,
            offload_embed_to_cpu=offload_embed_to_cpu,
            expert_pin_mode=expert_pin_mode,
        )
        model.tie_weights()
        model.initialize_buffers()
        tee: TeePackWriter | None = None
        if source.pack_cache == "auto" and pack_path is not None and pack_sha is not None:
            try:
                tee = TeePackWriter(
                    model,
                    bound,
                    source_dir=directory,
                    output_path=pack_path,
                    source_sha256=pack_sha,
                    fsync=False,
                    expert_slab=True,
                )
            except (OSError, UnsupportedFeatureError) as exc:
                logger.warning("could not start AYPK01 Tee-Pack %s: %s", pack_path, exc)
        try:
            _stream(
                model,
                bound,
                manifest=manifest,
                max_workers=max_workers,
                tee=tee,
                direct_io=source.direct_io,
            )
        except BaseException:
            if tee is not None:
                tee.abort()
            raise
        if slabs is not None:
            slabs.install()
        if tee is not None:
            cast("Any", model)._aypk_build_handle = tee.finalize_from_model(model)
    model.finalize_weights()
    model.attach_vision_source(directory, lazy=(device.vision_load == "lazy"))
    model.eval()
    logger.info(
        "loaded %s from %s onto %s as %s in %.1fs",
        config.architecture,
        directory,
        target,
        device.dtype.label,
        time.monotonic() - started,
    )
    return model


def describe_model(
    source: ModelSourceConfig,
    device: DeviceConfig,
    *,
    ops: OpsBackend | None = None,
    config_override: ModelConfig | None = None,
) -> tuple[Path, CausalLM]:
    """The model a source describes, built on the meta device: shapes and code, no weights.

    The checkpoint's ``config.json`` is read and the model built as :func:`load_model` builds it,
    shared parameters tied, but nothing is allocated and no tensor is read, so a plan can ask the
    model for its size and its KV geometry before deciding whether to load it.

    Returns:
        The checkpoint directory and the model.

    Raises:
        As :func:`load_model`, except for errors that need the tensors.
    """
    _require_readable_format(source)
    gguf = _gguf_path(source)
    if gguf is not None:
        directory, config, quant = gguf, _gguf_config(gguf), None
    else:
        directory = resolve_source(source)
        config, quant = _read_checkpoint_config(directory)
    if config_override is not None:
        config = config_override
    model_class = resolve_model(config.architecture)
    backend = ops or load_backend(
        device.backends, device=device.device_type, dtype=device.dtype, head_dim=config.head_dim
    )
    model = _on_meta(directory, model_class, config, quant, backend, device)
    model.tie_weights()
    if quant is not None and device.device_type == "cpu":
        logger.warning(
            "%s weights (%s): running on CPU via dequantization fallback, "
            "which is slower than 16-bit weights",
            quant.name,
            quant.producer,
        )
    return directory, model


def read_model_config(source: ModelSourceConfig) -> ModelConfig:
    """The architecture a source describes, from its ``config.json``: nothing else is read.

    The engine reads it before choosing its ops backends, which depend on the head width.

    Raises:
        As :func:`describe_model`.
    """
    _require_readable_format(source)
    gguf = _gguf_path(source)
    if gguf is not None:
        return _gguf_config(gguf)
    return _read_checkpoint_config(resolve_source(source))[0]


def stored_weights(source: ModelSourceConfig) -> tuple[int, dict[str, int]] | None:
    """The bytes of a GGUF file's tensors and how many tensors each GGML type stores.

    A GGUF file mixes quantization types whose blocks have no PyTorch dtype, so its size comes
    from the tensor table (:attr:`~ayaka.weights.gguf.GGUFFile.weights_bytes`), not from a model.
    ``None`` for a safetensors checkpoint, whose weights are the model's parameters.

    Raises:
        ModelLoadError: If the GGUF header is not valid.
    """
    gguf = _gguf_path(source)
    if gguf is None:
        return None
    file = read_gguf(gguf)
    return file.weights_bytes, file.type_counts()


def _gguf_path(source: ModelSourceConfig) -> Path | None:
    """The file, when ``source.model`` names a local ``.gguf`` file and the format is ``auto``."""
    if source.format is not RequestFormat.AUTO:
        return None
    path = Path(source.model).expanduser()
    return path if path.suffix.lower() == ".gguf" and path.is_file() else None


def _gguf_config(path: Path) -> ModelConfig:
    return ModelConfig.from_hf_config(gguf_hf_config(read_gguf(path)))


def load_weights(model: CausalLM, directory: str | Path) -> None:
    """Fill a built model's parameters from the safetensors checkpoint in ``directory``.

    The model must already own memory (not be on the meta device) and have its shared
    parameters tied. The checkpoint is checked against the model first; nothing is read
    unless it matches.

    Raises:
        ModelLoadError: If ``directory`` holds no readable checkpoint (a corrupt or truncated
            file, an index naming absent shards), or the checkpoint does not match the model.
            One error lists, in full: ``missing`` (parameters with no tensor), ``unexpected``
            (tensors no parameter claims), ``wrong_shape``, ``ambiguous`` (parameters claimed
            by several tensors) and ``unsupported_dtype``. The same lists are in
            ``error.context``.
    """
    bound, manifest = _bind(model, Path(directory))
    _stream(model, bound, manifest=manifest)
    model.finalize_weights()


def _require_readable_format(source: ModelSourceConfig) -> None:
    if source.format in (RequestFormat.AUTO, RequestFormat.SAFETENSORS):
        return
    reason = (
        "pickle checkpoints are never read, because loading one can run arbitrary code"
        if source.format is RequestFormat.PT
        else "random weights are not implemented"
    )
    raise ModelLoadError(
        f"format {source.format.value!r} is not supported: {reason}; use a safetensors checkpoint",
        context={"format": source.format.value},
    )


def stored_quant_format(directory: Path) -> tuple[QuantFormat | None, bool]:
    """The quantization recipe a checkpoint declares, and whether its model routes experts."""
    config, quant = _read_checkpoint_config(directory)
    return quant, config.is_moe


def _read_checkpoint_config(directory: Path) -> tuple[ModelConfig, QuantFormat | None]:
    """The architecture and the quantization recipe that ``config.json`` describes."""
    raw = _read_json(directory / _CONFIG_FILE)
    return ModelConfig.from_hf_config(raw), read_quant_format(raw)


def _read_json(path: Path) -> Mapping[str, object]:
    """The JSON object in ``path``."""
    try:
        with path.open("rb") as handle:
            raw = handle.read(_CONFIG_LIMIT + 1)
    except OSError as exc:
        raise ModelLoadError(
            f"{path.parent}: cannot read {path.name}: {exc}", context={"path": str(path)}
        ) from exc
    if len(raw) > _CONFIG_LIMIT:
        raise ModelLoadError(
            f"{path}: larger than {_CONFIG_LIMIT} bytes", context={"path": str(path)}
        )
    try:
        document = parse_json_strict(raw.decode("utf-8"))
    except ValueError as exc:  # not UTF-8, not JSON, or a repeated key
        raise ModelLoadError(f"{path}: not valid JSON: {exc}", context={"path": str(path)}) from exc
    if not isinstance(document, dict):
        raise ModelLoadError(
            f"{path}: expected a JSON object, got {type(document).__name__}",
            context={"path": str(path)},
        )
    return cast("Mapping[str, object]", document)


def _on_meta(
    directory: Path,
    model_class: type[CausalLM],
    config: ModelConfig,
    quant: QuantFormat | None,
    ops: OpsBackend,
    device: DeviceConfig,
) -> CausalLM:
    """The model without storage, each module with the recipe its checkpoint tensors have."""
    plan = _plan_from_header(directory, model_class, config, quant)
    dtype = device.dtype
    if plan is None:
        model = model_class(config, ops=ops, dtype=dtype, device="meta", quant=quant)
    else:
        planned = cast("type[Qwen3_5ForConditionalGeneration]", model_class)
        model = planned(config, ops=ops, dtype=dtype, device="meta", quant=quant, quant_plan=plan)
    if not device.rope_table:
        for module in model.modules():
            if isinstance(module, RotaryEmbedding):
                module.drop_table()
    return model


def _plan_from_header(
    directory: Path,
    model_class: type[CausalLM],
    config: ModelConfig,
    quant: QuantFormat | None,
) -> QuantPlan | None:
    """The recipe of a packed 4-bit checkpoint, minus the modules it keeps in 16 bit.

    GPTQ and AWQ tools leave out the layers whose width they cannot pack, such as the per-head
    gates of a Gated DeltaNet layer, and ``config.json`` does not say so. The header does: such a
    module stores ``weight`` where the others store ``qweight``. ``None`` when the recipe needs no
    exception, the architecture has one recipe for all layers, or there are no tensors to look at.
    """
    if quant is not None and quant.producer == "modelopt":
        return _modelopt_plan(directory, model_class, config)
    if quant is None or quant.weight_name == "weight" or not model_class.per_module_quant:
        return None
    if not any(directory.glob("*.safetensors")):
        return None
    manifest = WeightManifest.from_directory(directory)
    mapping = model_class.weight_mapping(config)
    plain: set[str] = set()
    for name in manifest:
        module = name.removesuffix(".weight")
        if module == name or len(manifest[name].shape) != 2:
            continue
        if f"{module}.{quant.weight_name}" in manifest:
            continue
        target = mapping.target(name)
        if target is not None and target.endswith(".weight"):
            plain.add(target.removesuffix(".weight"))
    if not plain:
        return None
    rules = tuple(ModuleQuantRule(re.escape(module), None) for module in sorted(plain))
    return QuantPlan(default=quant, rules=rules)


def _modelopt_plan(directory: Path, model_class: type[CausalLM], config: ModelConfig) -> QuantPlan:
    """Which modules of a mixed-precision checkpoint are packed, and how.

    ``hf_quant_config.json`` says it for every tensor. The header has to agree, because a wrong
    entry would have the loader read the bytes of one format as another's; without the file, the
    header alone decides.
    """
    path = directory / _MODELOPT_FILE
    listed = precision_from_config(_read_json(path)) if path.is_file() else None
    stored: dict[str, QuantFormat] | None = None
    if any(directory.glob("*.safetensors")):
        stored = precision_from_names(WeightManifest.from_directory(directory))
    if listed is not None and stored is not None and listed != stored:
        differing = sorted(
            name for name in listed.keys() | stored.keys() if listed.get(name) != stored.get(name)
        )
        raise ModelLoadError(
            f"{path}: {len(differing)} tensors are not stored in the precision it lists, for "
            f"example {differing[0]}",
            context={"path": str(path), "tensors": tuple(differing)},
        )
    found = listed if listed is not None else stored
    if not found:
        raise ModelLoadError(
            f"{directory}: config.json names a modelopt checkpoint, but neither {_MODELOPT_FILE} "
            "nor a tensor says which weights are quantized",
            context={"path": str(directory)},
        )
    mapping = model_class.weight_mapping(config)
    rules: list[ModuleQuantRule] = []
    for name, fmt in found.items():
        target = mapping.target(name)
        if target is not None:
            rules.append(ModuleQuantRule(re.escape(target.removesuffix(".weight")), fmt))
    return QuantPlan(default=None, rules=tuple(rules))


def _bind(model: CausalLM, directory: Path) -> tuple[Mapping[str, TensorRef], WeightManifest]:
    """Match the checkpoint to the model from headers alone; raise one error for every problem."""
    manifest = WeightManifest.from_directory(directory)
    mapping = _mapping(model)
    model.adapt_checkpoint_specs(manifest.keys(), mapping)
    specs = {spec.name: spec for spec in model.checkpoint_specs()}
    bound = mapping.bind(manifest, specs.values())
    unsupported = {
        name: ref.dtype.label
        for name, ref in bound.items()
        if not _converts(ref.dtype, specs[name].dtype)
    }
    if unsupported:
        listed = ", ".join(
            f"{name} is {label}, expected {specs[name].dtype.label}"
            for name, label in list(unsupported.items())[:12]
        )
        raise ModelLoadError(
            f"checkpoint {directory} stores {len(unsupported)} tensors in a dtype this build "
            f"cannot load as {model.compute_dtype.label} weights"
            f"{_quant_label(model)}: {listed}",
            context={"unsupported_dtype": unsupported},
        )
    return bound, manifest


def _mapping(model: CausalLM) -> WeightMapping:
    """The model's names, plus the scales and the unused tensors of its quantization recipe."""
    mapping = type(model).weight_mapping(model.config)
    quant = model.quant_format
    if quant is None or quant.producer in ("mxfp4", "modelopt"):
        return mapping
    extra_suffixes: list[tuple[str, str]] = []
    if quant.weight_name != "weight":
        extra_suffixes.append((quant.weight_name, "weight"))
    extra_suffixes.append((quant.scale_name, "weight_scale"))
    if quant.zero_point_name is not None:
        extra_suffixes.append((quant.zero_point_name, "weight_zero_point"))
    return dataclasses.replace(
        mapping,
        suffixes=(*mapping.suffixes, *extra_suffixes),
        ignore=(*mapping.ignore, *(rf".*\.{re.escape(suffix)}" for suffix in quant.ignored)),
    )


def _converts(stored: DType, held: DType) -> bool:
    """Whether a stored dtype loads into a parameter of ``held``: a float copy, or the same 8 bits.

    An 8-bit tensor carries scales that a copy would drop, so it loads only into a parameter
    that holds it as is (a quantized weight), never into a 16-bit one.
    """
    if held in _PLAIN_FLOATS:
        return stored in _PLAIN_FLOATS
    return stored is held


def _quant_label(model: CausalLM) -> str:
    quant = model.quant_format
    return "" if quant is None else f" with {quant.producer} {quant.name} quantization"


def _collect_finalize_modules(
    model: CausalLM,
    stripes: list[Stripe],
    targets: Mapping[str, tuple[str, int, int] | None],
) -> tuple[dict[str, tuple[int, Any]], dict[int, int]]:
    """Map parameter names to CUDA W4A16 ``Linear`` modules and count pieces per module."""
    from ayaka.layers.linear import Linear
    from ayaka.layers.quantization.w4a16 import W4A16Method

    param_to_mod: dict[str, tuple[int, Linear]] = {}
    for mod_name, mod in cast("Iterable[tuple[str, torch.nn.Module]]", model.named_modules()):
        if not isinstance(mod, Linear):
            continue
        if not isinstance(mod.method, W4A16Method) or mod.weight_scale is None:
            continue
        if not mod.weight.is_cuda or mod._runtime_packing == "marlin":  # pyright: ignore[reportPrivateUsage]
            continue
        mod_id = id(mod)
        for suffix in ("weight", "weight_scale", "weight_zero_point"):
            pname = f"{mod_name}.{suffix}" if mod_name else suffix
            param_to_mod[pname] = (mod_id, mod)
            for part_name, _ in model.stored_parts(pname):
                param_to_mod[part_name] = (mod_id, mod)
    if not param_to_mod:
        return {}, {}
    remaining: dict[int, int] = {}
    for stripe in stripes:
        for piece in stripe.pieces:
            target = targets.get(piece.name)
            t_name = target[0] if target is not None else piece.name
            entry = param_to_mod.get(t_name)
            if entry is not None:
                remaining[entry[0]] = remaining.get(entry[0], 0) + 1
    return param_to_mod, remaining


def _stream(
    model: CausalLM,
    bound: Mapping[str, TensorRef],
    *,
    manifest: WeightManifest | None = None,
    max_workers: int | None = None,
    tee: TeePackWriter | None = None,
    direct_io: DirectIoMode = "auto",
) -> None:
    """Copy every bound tensor to the memory that owns it, reading several stripes at a time."""
    started = time.monotonic()
    for name, ref in bound.items():
        if ref.spec.numel == 0:
            model.load_weight(name, torch.empty(ref.shape, dtype=ref.dtype.torch_dtype))
    targets = {name: model.row_target(name) for name in bound}
    pieces = (
        piece
        for name, ref in bound.items()
        for piece in _wanted_pieces(model, name, ref, targets[name])
    )
    stripes = plan_stripes(pieces, limit=STRIPE_BYTES)
    sizes: dict[Path, int] = {}
    for path in {stripe.path for stripe in stripes}:
        with manifest.open_file(path) if manifest is not None else SafetensorsFile(path) as header:
            sizes[path] = header.size

    store = model.weight_store

    def copy_direct(piece: TensorPiece, memory: torch.Tensor, at: int) -> bool:
        target = targets[piece.name]
        if target is None or store is None or not store.holds(target[0]):
            return False
        dtype = cast("torch.dtype", piece.ref.dtype.torch_dtype)
        parameter, first, width = target
        row_bytes = width * dtype.itemsize
        store.write_raw_rows(
            parameter, first + piece.start // row_bytes, memory, at, piece.nbytes, dtype
        )
        return True

    def copy_other(piece: TensorPiece, memory: torch.Tensor, at: int) -> None:
        stored = memory[at : at + piece.nbytes]
        dtype = cast("torch.dtype", piece.ref.dtype.torch_dtype)
        target = targets[piece.name]
        if piece.is_whole or target is None:
            model.load_weight(piece.name, stored_view(stored, dtype, piece.ref.shape))
            return
        parameter, first, width = target
        row_bytes = width * dtype.itemsize
        rows = stored_view(stored, dtype, (piece.nbytes // row_bytes, width))
        model.write_rows(parameter, first + piece.start // row_bytes, rows)

    param_to_mod, finalize_remaining = _collect_finalize_modules(model, stripes, targets)
    finalize_stream: Any = None
    finalize_device: torch.device | None = None
    if finalize_remaining:
        first_mod = next(
            mod for mod_id, mod in param_to_mod.values() if mod_id in finalize_remaining
        )
        finalize_device = first_mod.weight.device
        if (
            finalize_device is not None
            and finalize_device.type == "cuda"
            and torch.cuda.is_available()
        ):
            finalize_stream = torch.cuda.Stream(device=finalize_device)

    # One thread copies non-store tensors while the others read. WeightStore writes copy straight
    # into their host slabs with memmove, so they run in parallel without contending on this lock.
    copying = threading.Lock()
    finalize_lock = threading.Lock()
    total = sum(stripe.nbytes for stripe in stripes)
    use_direct, drop_cache = resolve_direct_io(direct_io, total)
    if max_workers is None and total < _PARALLEL_STREAM_MIN_BYTES:
        max_workers = 1
    with contextlib.ExitStack() as stack:
        files = {
            path: stack.enter_context(
                ShardFile(path, size=sizes[path], direct=use_direct, drop_cache=drop_cache)
            )
            for path in sizes
        }

        def load(stripe: Stripe, buffer: torch.Tensor) -> None:
            memory = read_bytes(files[stripe.path], stripe.offset, stripe.nbytes, buffer)
            deferred: list[TensorPiece] = []
            for piece in stripe.pieces:
                at = piece.offset - stripe.offset
                if tee is not None and tee.accepts(piece.name, is_whole=piece.is_whole):
                    tee.submit_piece(
                        piece.name,
                        piece.ref.dtype,
                        memoryview(memory[at : at + piece.nbytes].numpy()),
                        piece_start=piece.start,
                        is_whole=piece.is_whole,
                    )
                if not copy_direct(piece, memory, at):
                    deferred.append(piece)
            to_finalize: list[tuple[Any, Any, Any]] = []
            if deferred:
                with copying:
                    for piece in deferred:
                        copy_other(piece, memory, piece.offset - stripe.offset)
                        if finalize_remaining:
                            target = targets.get(piece.name)
                            t_name = target[0] if target is not None else piece.name
                            entry = param_to_mod.get(t_name)
                            if entry is not None:
                                mod_id, mod = entry
                                left = finalize_remaining.get(mod_id, 0) - 1
                                finalize_remaining[mod_id] = left
                                if left == 0:
                                    if finalize_stream is not None and finalize_device is not None:
                                        copy_stream = torch.cuda.current_stream(finalize_device)
                                        ready_event = torch.cuda.Event()
                                        ready_event.record(copy_stream)
                                        to_finalize.append((mod, copy_stream, ready_event))
                                    else:
                                        to_finalize.append((mod, None, None))
            if to_finalize:
                with finalize_lock:
                    for mod, copy_stream, ready_event in to_finalize:
                        if (
                            finalize_stream is not None
                            and copy_stream is not None
                            and ready_event is not None
                        ):
                            for old_t in (mod.weight, mod.weight_scale, mod.weight_zero_point):
                                if old_t is not None and old_t.is_cuda:
                                    old_t.record_stream(finalize_stream)
                            with torch.cuda.stream(finalize_stream):
                                finalize_stream.wait_event(ready_event)
                                mod.finalize_weights()
                            for new_t in (mod.weight, mod.weight_scale, mod.weight_zero_point):
                                if new_t is not None and new_t.is_cuda:
                                    new_t.record_stream(copy_stream)
                        else:
                            mod.finalize_weights()

        workers = for_each_with_buffer(
            stripes,
            load,
            buffer_bytes=min(STRIPE_BYTES, max((stripe.nbytes for stripe in stripes), default=0)),
            page_locked=any(parameter.is_cuda for parameter in model.parameters()),
            max_workers=max_workers,
            direct=use_direct,
        )
    if finalize_stream is not None and finalize_device is not None:
        torch.cuda.current_stream(finalize_device).wait_stream(finalize_stream)
    backends = sorted({f.io_backend for f in files.values()})
    logger.debug(
        "copied %d tensors from %d file(s) in %d stripe(s) (%d reader(s), io=%s), "
        "%d bytes in %.2fs",
        len(bound),
        len(sizes),
        len(stripes),
        workers,
        ",".join(backends),
        total,
        time.monotonic() - started,
    )


def _wanted_pieces(
    model: CausalLM, name: str, ref: TensorRef, target: tuple[str, int, int] | None
) -> Iterator[TensorPiece]:
    """The pieces of a tensor to read: not the rows that a placement leaves in the file."""
    if target is None:
        yield from split_tensor(name, ref, row_bytes=None)
        return
    parameter, first, width = target
    row_bytes = width * cast("torch.dtype", ref.dtype.torch_dtype).itemsize
    store = model.weight_store
    held = store is not None and store.holds(parameter)
    for piece in split_tensor(name, ref, row_bytes=row_bytes, limit=STRIPE_BYTES):
        start, rows = first + piece.start // row_bytes, piece.nbytes // row_bytes
        if store is None or not held or store.wants_rows(parameter, start, rows):
            yield piece
