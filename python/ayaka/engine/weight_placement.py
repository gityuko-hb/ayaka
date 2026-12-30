"""Where the weights of an engine live: the memory this machine has, given to the planner.

:func:`~ayaka.memory.placement.plan_placement` decides from integers. This module collects them:
the units the model declares, the device memory the budget leaves for weights, and the host RAM
that is really free. ``ayaka plan`` and a start-up get their placement here, from the same code.
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

from ayaka.core.errors import CapacityError, ConfigError
from ayaka.memory.placement import PlacementLimits, WeightAccess, plan_placement
from ayaka.utils.host_info import host_headroom_bytes
from ayaka.utils.parsing import parse_json_strict

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayaka.configs.engine import EngineConfig
    from ayaka.memory.placement import WeightPlacement, WeightUnit
    from ayaka.models.base import CausalLM
    from ayaka.scheduler.roofline import HardwareProfile

__all__ = [
    "UNMEASURED_RUNTIME_BYTES",
    "check_host_room",
    "choose_host_rows",
    "host_room_bytes",
    "host_rows_for",
    "measured_ranking",
    "place_weights",
    "placement_config",
    "placement_units",
    "read_ranking",
]

logger = logging.getLogger(__name__)

_MIB: Final = 2**20
#: Rows beyond which the CPU is never tried: a prompt chunk always pays for its copy.
_MOST_HOST_ROWS: Final = 64
#: Device memory kept for what a start-up allocates late, until a profile has measured it.
UNMEASURED_RUNTIME_BYTES: Final = 768 * _MIB


def placement_config(config: EngineConfig) -> EngineConfig:
    """``config`` with what a placement decides filled in; unchanged when it places no weights.

    One request runs at a time unless the configuration says more: every weight copied for a step
    is memory the cache of a second request would take.
    """
    if not config.host_memory.places_weights:
        return config
    return replace(
        config,
        scheduler=replace(config.scheduler, max_running=config.scheduler.max_running or 1),
    )


def _supports_inkling_modelopt_placement(model: CausalLM) -> bool:
    """Whether ``model`` matches Inkling 2's ModelOpt NVFP4/MXFP8 expert-only recipe."""
    quant = model.quant_format
    if quant is None or quant.producer != "modelopt":
        return False
    if getattr(model.config, "inkling", None) is None:
        return False
    from ayaka.models._inkling_moe import InklingMoE
    from ayaka.weights.modelopt import MXFP8, NVFP4

    inkling_blocks = [module for module in model.modules() if isinstance(module, InklingMoE)]
    if not inkling_blocks:
        return False
    for moe in inkling_blocks:
        if moe.experts.gate_up.format not in (None, NVFP4, MXFP8):
            return False
        if moe.experts.down.format not in (None, NVFP4, MXFP8):
            return False
    return True


def placement_units(model: CausalLM) -> tuple[WeightUnit, ...]:
    """The units of ``model``, once it is known that they can be placed.

    Supports unquantized 16/32-bit checkpoints and quantized safetensors checkpoints:
    block-128x128 FP8, per-channel FP8, group INT4 W4A16 (group multiple of 32),
    MXFP4 block-32, NVFP4 block-16, and Inkling 2 ModelOpt NVFP4/MXFP8 experts.

    Raises:
        ConfigError: If the checkpoint uses an unsupported quantization recipe.
    """
    from ayaka.utils.dtypes import DType

    quant = model.quant_format
    supported = (
        quant is None
        or (
            quant.weight_dtype is DType.FP8_E4M3
            and (quant.block == (128, 128) or quant.scale_layout in ("channel", "tensor"))
        )
        or (quant.is_w4a16 and quant.group_size is not None and quant.group_size % 32 == 0)
        or quant.producer in ("mxfp4", "nvfp4")
        or _supports_inkling_modelopt_placement(model)
    )
    if quant is not None and not supported:
        raise ConfigError(
            "host_memory.weight_placement",
            "PLACEMENT_UNSUPPORTED",
            f"weight_placement='auto' places 16/32-bit, 128x128 FP8, per-channel FP8, "
            f"INT4 (g%32==0), MXFP4, and NVFP4 weights only; this checkpoint is {quant.name}",
        )
    return model.weight_units()


def host_room_bytes(config: EngineConfig, *, taken: int = 0) -> int:
    """Host RAM that weights may take now, after ``weight_ram_keep_mb``.

    Args:
        config: The configuration, which says how much RAM to keep.
        taken: Bytes of the kept RAM that the rest of the machine may already use.

    Raises:
        CapacityError: If the host does not say how much memory is free.
    """
    room = host_headroom_bytes()
    if room is None:
        raise CapacityError(
            "cannot read the free host RAM; without it weights cannot be placed there",
            context={"what": "host RAM", "tier": "host"},
        )
    return max(0, room + taken - config.host_memory.weight_ram_keep_mb * _MIB)


def place_weights(
    config: EngineConfig,
    units: Sequence[WeightUnit],
    *,
    device_bytes: int,
    host_bytes: int,
) -> WeightPlacement:
    """Plan an owner for every unit. ``device_bytes`` is what the budget leaves for weights.

    Raises:
        CapacityError: If the units do not fit; the message says which memory is short and, when
            the file tier would help, how to allow it.
    """
    limits = PlacementLimits(
        device_bytes=device_bytes,
        host_bytes=host_bytes,
        file_tier=config.host_memory.weight_file_tier,
    )
    source = config.host_memory.expert_ranking
    ranking = None if source is None else read_ranking(Path(source), units)
    try:
        placement = plan_placement(units, limits, ranking=ranking)
        if config.device.cuda_graph is True and placement.staging.block_buffers:
            raise ConfigError(
                "device.cuda_graph",
                "GRAPH_INCOMPATIBLE",
                "a dense layer that is copied to the device during a step cannot be captured in "
                "a CUDA graph; pass --no-cuda-graph",
            )
        return placement
    except CapacityError as exc:
        movable = any(unit.access in (WeightAccess.BLOCK, WeightAccess.ROUTED) for unit in units)
        if exc.context.get("tier") != "host" or limits.file_tier or not movable:
            raise
        raise CapacityError(
            f"{exc.message}; --weight-file-tier leaves what does not fit in the checkpoint file",
            context=exc.context,
        ) from exc


def read_ranking(path: Path, units: Sequence[WeightUnit]) -> dict[str, float]:
    """The numbers of an ``expert_ranking`` file; experts it leaves out rank last.

    Raises:
        ConfigError: If the file is not a JSON object of finite numbers, or it names something
            that is not an expert of this model.
    """

    def refuse(reason: str) -> ConfigError:
        return ConfigError("host_memory.expert_ranking", "INVALID_RANKING", f"{path}: {reason}")

    try:
        document = parse_json_strict(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise refuse(f"cannot read the ranking: {exc}") from exc
    if not isinstance(document, dict):
        raise refuse("the ranking must be a JSON object of expert names and numbers")
    experts = {unit.name for unit in units if unit.access is WeightAccess.ROUTED}
    ranking: dict[str, float] = {}
    for name, value in cast("dict[str, object]", document).items():
        if name not in experts:
            raise refuse(f"{name!r} is not an expert of this model")
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise refuse(f"the number of {name!r} must be finite, got {value!r}")
        ranking[name] = float(value)
    return ranking


def measured_ranking(model: CausalLM) -> dict[str, int]:
    """How many decode steps used each expert so far, in the form ``expert_ranking`` reads."""
    from ayaka.layers.ffn.moe import paged_experts

    pool, store = paged_experts(model), model.weight_store
    if pool is None or store is None:
        return {}
    uses = pool.uses()
    return {
        unit.name: uses[unit.layer, unit.index]
        for unit in store.routed_units()
        if (unit.layer, unit.index) in uses
    }


def check_host_room(config: EngineConfig, placement: WeightPlacement) -> None:
    """Read the free host RAM again, just before the weights are allocated.

    A plan with a file tier fills the RAM to the last byte, and the free RAM of a running machine
    is never the same twice. So the rest of the machine may have taken an eighth of what
    ``weight_ram_keep_mb`` leaves for it since the plan was made.

    Raises:
        CapacityError: If more than that of the RAM the plan counted on is gone.
    """
    taken = config.host_memory.weight_ram_keep_mb * _MIB // 8
    have, need = host_room_bytes(config, taken=taken), placement.host_total_bytes
    if need > have:
        raise CapacityError(
            f"host RAM for the weights: the plan needs {need} bytes, but only {have} are left "
            f"now, short {need - have}",
            context={
                "what": "host RAM for the weights",
                "tier": "host",
                "need": need,
                "have": have,
                "short": need - have,
            },
        )


def host_rows_for(profile: HardwareProfile, layer_bytes: int) -> int:
    """Most rows of a 16-bit layer of ``layer_bytes`` that the CPU runs faster than it is copied."""
    from ayaka.scheduler.roofline import OnlineRooflineSwitcher, SpilledSegment

    segment = SpilledSegment(nbytes=layer_bytes, bits=16.0, num_sync_points=2)
    rows = 0
    for count in range(1, _MOST_HOST_ROWS + 1):
        costs = OnlineRooflineSwitcher(profile).decide(segment, effective_rows=count)
        if costs.est_cpu_s >= costs.est_stream_s:
            break
        rows = count
    return rows


def choose_host_rows(model: CausalLM, config: EngineConfig) -> int:
    """Set how many rows the dense layers in host RAM run on the CPU, and return the number.

    ``mlp_host_rows=None`` measures this machine on the first such layer.
    """
    from ayaka.layers.ffn.streamed import StreamedGatedMLP

    layers = [
        module
        for module in model.modules()
        if isinstance(module, StreamedGatedMLP) and module.host_weights is not None
    ]
    rows = config.host_memory.mlp_host_rows
    if not layers:
        return 0
    if rows is None:
        from ayaka.engine.hardware_probe import measure_hardware
        from ayaka.utils.torch_memory import empty_host_tensor

        weights = layers[0].host_weights or ()
        matrix = max(weights, key=lambda tensor: tensor.nbytes)
        if matrix.element_size() == 1:
            # 8-bit weights (e.g. block FP8) cannot run CPU functional.linear directly and
            # stream over PCIe at half the byte volume of 16-bit weights.
            rows = 0
        else:
            staged, _ = empty_host_tensor(
                min(matrix.nbytes, 64 * _MIB), "uint8", pinned=True, allow_pageable=True
            )
            profile = measure_hardware(matrix, staged, config.device.device)
            rows = host_rows_for(profile, sum(tensor.nbytes for tensor in weights))
            logger.info(
                "measured this machine: %.1f GB/s to the device, %.1f GB/s read by the CPU's"
                " products, %.0f GFLOP/s; dense layers in host RAM run on the CPU up to %d rows",
                profile.pcie_bytes_per_second / 1e9,
                profile.host_bytes_per_second / 1e9,
                profile.cpu_flops_per_second / 1e9,
                rows,
            )
    for layer in layers:
        layer.host_rows = rows
    return rows
