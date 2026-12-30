"""``ayaka plan``: whether a model fits this machine, and how the memory would be divided.

The numbers come from :func:`~ayaka.engine.build.plan_engine`, the same code a start-up runs before
it loads a weight, so the plan printed here and the plan ``serve`` starts with are one plan. The
model is built on torch's meta device: ``config.json`` and the model's code give the weights' size
and the KV geometry, nothing is read from the weight files, nothing is allocated, and nothing is
downloaded (a repo id must already be in the Hub cache).

When the plan does not fit, the command says what is short, by how much, and three ways out with
their numbers. A speed is printed only from a measurement; there is none yet in this version.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from ayaka.utils.dtypes import DType
from ayaka.utils.math_utils import div_ceil

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ayaka.core.errors import CapacityError
    from ayaka.engine.build import EnginePlan
    from ayaka.entrypoints.cli.connect.tools import ToolRecord
    from ayaka.memory.placement import WeightPlacement

__all__ = [
    "PlanShortfall",
    "ToolFit",
    "plan_lines",
    "plan_report",
    "shortfall_lines",
    "shortfall_of",
    "tool_fit",
    "tool_fit_lines",
]

_MIB: Final = 2**20
#: Inkling 2 mixes two formats, which one recipe name cannot say.
_PACKED_EXPERTS: Final = "NVFP4 and MXFP8 experts"


def _mib(value: int) -> str:
    return f"{value / _MIB:,.0f} MiB"


def _kv_dtype_label(codec: str, compute_label: str) -> str:
    return compute_label if codec == "raw" else codec


def plan_report(plan: EnginePlan, model: str) -> dict[str, object]:
    """The plan as JSON-ready data, for ``--output json``."""
    budget = plan.budget
    spec = plan.group.spec
    return {
        "fits": True,
        "model": model,
        "architecture": plan.model_config.architecture,
        "directory": str(plan.directory),
        "device": {
            "name": plan.device.name,
            "kind": plan.device.kind,
            "description": plan.capabilities.describe(),
        },
        "memory": {
            "free_bytes": plan.baseline_bytes,
            "usable_bytes": budget.usable_bytes,
            "headroom_bytes": budget.headroom_bytes,
            "weights_bytes": plan.weights_bytes,
            "draft_bytes": budget.draft_bytes,
            "kv_bytes": plan.kv_bytes,
            "state_bytes": plan.state_bytes,
            "latent_kv_bytes": plan.latent_kv_bytes,
            "vision_weights_bytes": plan.vision_weights_bytes,
            "vision_activation_bytes": plan.vision_activation_bytes,
            "vision_load": plan.vision_load,
            "graph_bytes": budget.graph_bytes,
            "sealkv_tiered": plan.sealkv_tiered,
            "sealkv_tiered_index_bytes": plan.sealkv_tiered_index_bytes,
            "host_cold_kv_bytes": plan.host_cold_kv_bytes,
        },
        "drafts": {
            "loaded": list(budget.loaded_drafts),
            "skipped": list(budget.skipped),
            "displaced_kv_blocks": plan.displaced_kv_blocks,
            "displaced_kv_tokens": plan.displaced_kv_blocks * plan.block_size,
            "displaced_kv_basis": plan.displaced_kv_basis,
        },
        "kv": {
            "groups": plan.kv_groups,
            "blocks": plan.kv_blocks,
            "tiered_scratch_blocks": plan.sealkv_tiered_scratch_blocks,
            "fit_blocks": budget.kv_blocks[0],
            "block_size": plan.block_size,
            "dtype": _kv_dtype_label(spec.codec, spec.dtype.label),
            "bytes_per_token": spec.bytes_per_token(),
        },
        "context": {
            "max_tokens_per_request": plan.max_context_tokens,
            "model_context": plan.model_config.max_position_embeddings,
            "reserve_tokens": plan.reserve_tokens,
        },
        "quantization": plan.quantization,
        "gguf_types": None if plan.stored_types is None else dict(plan.stored_types),
        "max_running": plan.max_running,
        "chunk_tokens": plan.chunk_tokens,
        "ops": dict(plan.providers),
        "profiled": plan.profiled,
        "placement": None if plan.placement is None else _placement_report(plan, plan.placement),
        "speed": None,
    }


def _placement_report(plan: EnginePlan, placement: WeightPlacement) -> dict[str, object]:
    """What each memory owns, what is copied per token, and the RAM the plan could take."""
    from ayaka.memory.placement import WeightAccess, WeightTier

    staging = placement.staging
    routed = plan.model_config.experts_per_token
    return {
        "device_bytes": placement.device_bytes,
        "host_bytes": placement.host_bytes,
        "file_bytes": placement.file_bytes,
        "host_room_bytes": plan.host_room_bytes,
        "staging": {
            "layer_buffers": staging.block_buffers,
            "layer_buffer_bytes": staging.block_bytes,
            "expert_slots": staging.routed_slots,
            "expert_slot_bytes": staging.routed_bytes,
            "device_bytes": staging.device_bytes,
            "pinned_bytes": staging.pinned_bytes,
        },
        "units": {
            kind: {tier.value: len(placement.select(access, tier)) for tier in WeightTier}
            for kind, access in (
                ("dense_layers", WeightAccess.BLOCK),
                ("experts", WeightAccess.ROUTED),
                ("lookup_tables", WeightAccess.ROWS),
            )
        },
        "most_bytes_per_token": {
            "to_device": placement.step_bytes(
                WeightTier.HOST, WeightTier.FILE, routed_per_layer=routed
            ),
            "from_file": placement.step_bytes(WeightTier.FILE, routed_per_layer=routed),
        },
    }


def _placement_lines(plan: EnginePlan, placement: WeightPlacement) -> list[str]:
    from ayaka.memory.placement import WeightAccess, WeightTier

    staging = placement.staging
    parts: list[str] = []
    for label, access in (
        ("dense layers", WeightAccess.BLOCK),
        ("experts", WeightAccess.ROUTED),
        ("lookup tables", WeightAccess.ROWS),
    ):
        if total := len(placement.select(access)):
            counts = [
                f"{len(owned):,} {where}"
                for tier, where in (
                    (WeightTier.DEVICE, "on the GPU"),
                    (WeightTier.HOST, "in RAM"),
                    (WeightTier.FILE, "in the file"),
                )
                if (owned := placement.select(access, tier))
            ]
            noun = label if total != 1 else label.removesuffix("s")
            parts.append(f"{total:,} {noun}: {', '.join(counts)}")
    buffers: list[str] = []
    if staging.block_buffers:
        buffers.append(f"{staging.block_buffers} layer buffers of {_mib(staging.block_bytes)}")
    if staging.routed_slots:
        buffers.append(f"{staging.routed_slots} expert slots of {_mib(staging.routed_bytes)}")
    routed = plan.model_config.experts_per_token
    copied = placement.step_bytes(WeightTier.HOST, WeightTier.FILE, routed_per_layer=routed)
    read = placement.step_bytes(WeightTier.FILE, routed_per_layer=routed)
    return [
        f"placement  {parts[0] if parts else 'every weight is on the GPU'}",
        *(f"           {part}" for part in parts[1:]),
        f"  GPU      {_mib(placement.device_bytes)} of weights, "
        f"{_mib(staging.device_bytes)} of staging ({', '.join(buffers) or 'none needed'})",
        f"  RAM      {_mib(placement.host_bytes)} of weights, {_mib(staging.pinned_bytes)} "
        f"page-locked; {_mib(plan.host_room_bytes)} may be used",
        f"  file     {_mib(placement.file_bytes)} of weights read when a step needs them",
        f"  copies   at most {_mib(copied)} to the GPU per decoded token, "
        f"{_mib(read)} of it from the file",
    ]


def plan_lines(plan: EnginePlan, model: str) -> list[str]:
    """The plan as the table ``ayaka plan`` prints."""
    budget = plan.budget
    spec = plan.group.spec
    config = plan.model_config
    context = config.max_position_embeddings
    limit = "memory" if plan.max_context_tokens < context else "the model"
    reserve = budget.usable_bytes - plan.weights_bytes - budget.draft_bytes - plan.kv_bytes
    ops = ", ".join(f"{family}: {name}" for family, name in sorted(plan.providers.items()))
    if plan.stored_types is not None:
        types = ", ".join(f"{count} {name}" for name, count in plan.stored_types.items())
        weights = f"  weights  {_mib(plan.weights_bytes)} (GGUF tensors: {types})"
    elif plan.quantization is not None:
        packed = f"{plan.quantization} projections" if config.inkling is None else _PACKED_EXPERTS
        weights = f"  weights  {_mib(plan.weights_bytes)} ({packed}, the rest {spec.dtype.label})"
    else:
        weights = f"  weights  {_mib(plan.weights_bytes)} ({spec.dtype.label})"
    files = (
        f"files      {plan.directory} (GGUF header read; no tensor read, nothing downloaded)"
        if plan.stored_types is not None
        else f"files      {plan.directory} (config.json read; no weight read, nothing downloaded)"
    )
    kv_groups_note = f", {plan.kv_groups} groups" if plan.kv_groups > 1 else ""
    extra_mem: list[str] = []
    if plan.state_bytes > 0:
        extra_mem.append(
            f"  state    {_mib(plan.state_bytes)} ({plan.max_running + 1} recurrent state slots)"
        )
    if plan.latent_kv_bytes > 0:
        extra_mem.append(f"  latent   {_mib(plan.latent_kv_bytes)} (compressed MLA KV pool)")
    if plan.vision_weights_bytes > 0:
        extra_mem.append(
            f"  vision   {_mib(plan.vision_weights_bytes)} "
            f"({plan.vision_load}; ~{_mib(plan.vision_activation_bytes)} workspace per image)"
        )
    if plan.sealkv_tiered:
        extra_mem.append(
            f"  cold RAM {_mib(plan.host_cold_kv_bytes)} "
            f"(SealKV Tiered host slab store; GPU index {_mib(plan.sealkv_tiered_index_bytes)}, "
            f"{plan.sealkv_tiered_total_groups:,} cold groups)"
        )
    lines = [
        f"machine    {plan.capabilities.describe()}",
        f"model      {model}: {config.architecture}",
        files,
        f"memory     free {_mib(plan.baseline_bytes)}, usable {_mib(budget.usable_bytes)}"
        f", headroom {_mib(budget.headroom_bytes)}",
        weights,
        *(
            [
                f"  draft    {_mib(budget.draft_bytes)} ({', '.join(budget.loaded_drafts)}"
                + (
                    f"; displaces {plan.displaced_kv_blocks:,} KV blocks = "
                    f"{plan.displaced_kv_blocks * plan.block_size:,} tokens"
                    + (
                        " against plain decoding's start-up profile"
                        if plan.displaced_kv_basis == "plain profile"
                        else " by its weights and cache alone; run plain decoding once for the rest"
                    )
                    if plan.displaced_kv_blocks
                    else ""
                )
                + ")"
            ]
            if budget.draft_bytes > 0
            else []
        ),
        (
            f"  KV       {_mib(plan.kv_bytes)} on GPU, {plan.sealkv_tiered_scratch_blocks:,} "
            f"scratch blocks for {plan.kv_blocks - 1:,} logical blocks"
            if plan.sealkv_tiered
            else f"  KV       {_mib(plan.kv_bytes)} = {plan.kv_blocks - 1:,} blocks"
            f" of {plan.block_size}"
            f" tokens ({_kv_dtype_label(spec.codec, spec.dtype.label)},"
            f" {spec.bytes_per_token():,} bytes per token{kv_groups_note};"
            f" {budget.kv_blocks[0] - 1:,} would fit)"
        ),
        *extra_mem,
        *(_placement_lines(plan, plan.placement) if plan.placement is not None else []),
        f"  rest     {_mib(max(reserve, 0))} of the usable memory left for the runtime",
        f"context    up to {plan.max_context_tokens:,} tokens per request "
        f"(the model allows {context:,}; the limit is {limit})",
        f"running    {plan.max_running} requests at once, prefill steps of up to "
        f"{plan.chunk_tokens:,} tokens",
        f"ops        {ops}",
        "profile    "
        + (
            "start-up measured on this machine before: runtime, activations and graphs included"
            if plan.profiled
            else "not measured yet; the first start-up measures the runtime memory and saves it"
        ),
        "verdict    FITS.  Speed: not measured on this machine (run `ayaka bench`).",
    ]
    if plan.stored_types is not None:
        lines[-1] = (
            "verdict    FITS in memory, but running GGUF tensors is not implemented: the engine "
            "loads safetensors checkpoints only."
        )
    if plan.quantization is not None:
        from importlib.util import find_spec

        has_triton_pkg = find_spec("triton") is not None
        low_precision_compute = spec.dtype in (DType.FP16, DType.BF16)
        if plan.quantization.startswith("int4/"):
            if plan.capabilities.supports_w4a16_kernel and has_triton_pkg and low_precision_compute:
                detail = "4-bit group-quantized weights (W4A16 Triton/Marlin kernel)"
            elif plan.device.is_cuda:
                detail = "4-bit group-quantized weights (dequantized on GPU via PyTorch fallback)"
            else:
                detail = "4-bit group-quantized weights (dequantized on host)"
            lines.insert(-1, f"quantized  {plan.quantization}: {detail}")
        elif config.inkling is not None:
            lines.insert(
                -1,
                f"quantized  {_PACKED_EXPERTS} stay packed; a step unpacks each expert it routes "
                "to (no NVFP4 or MXFP8 kernel yet)",
            )
        elif plan.quantization.startswith("fp4_e2m1/"):
            lines.insert(
                -1,
                f"quantized  {plan.quantization}: 4-bit MXFP4 block-scaled weights",
            )
        elif plan.capabilities.supports_fp8_gemm and low_precision_compute:
            if "block-" in plan.quantization and not has_triton_pkg:
                lines.insert(
                    -1,
                    f"quantized  {plan.quantization}: weights stay 8 bit and are dequantized in "
                    "slices (install triton on Linux/WSL2 for block-FP8 kernels)",
                )
            else:
                lines.insert(
                    -1,
                    f"quantized  {plan.quantization}: weights stay 8 bit and run through native "
                    f"FP8 Tensor Core kernels on {plan.capabilities.arch}",
                )
        elif plan.capabilities.supports_w4a16_kernel and has_triton_pkg and low_precision_compute:
            lines.insert(
                -1,
                f"quantized  {plan.quantization}: weights stay 8 bit and run through weight-only "
                f"W8A16 kernels on {plan.capabilities.arch} (no native FP8 tensor cores)",
            )
        else:
            lines.insert(
                -1,
                f"quantized  {plan.quantization}: weights stay 8 bit and are dequantized in slices "
                "before each product, slower than 16-bit weights (no FP8 matrix kernel yet)",
            )
    return lines


@dataclass(frozen=True, slots=True)
class PlanShortfall:
    """What a plan that does not fit is missing, read from the planner's error."""

    what: str
    need: int
    have: int
    short: int
    bytes_per_token: int | None
    weights_bytes: int | None
    reserve_tokens: int | None
    model_context: int | None
    in_host_ram: bool = False


def shortfall_of(error: CapacityError) -> PlanShortfall:
    """The numbers of a capacity error from :func:`~ayaka.engine.build.plan_engine`."""
    context: Mapping[str, object] = error.context

    def number(key: str) -> int | None:
        value = context.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    return PlanShortfall(
        what=str(context.get("what", "memory")),
        need=number("need") or 0,
        have=number("have") or 0,
        short=number("short") or 0,
        bytes_per_token=number("bytes_per_token"),
        weights_bytes=number("weights_bytes"),
        reserve_tokens=number("kv_reserve_tokens"),
        model_context=number("model_context"),
        in_host_ram=context.get("tier") == "host",
    )


def shortfall_lines(shortfall: PlanShortfall) -> list[str]:
    """What is missing and three ways out, with their numbers."""
    lines = [
        f"verdict    DOES NOT FIT: {shortfall.what} needs {_mib(shortfall.need)}, "
        f"{_mib(shortfall.have)} is available, {_mib(shortfall.short)} short",
    ]
    if shortfall.in_host_ram:
        return [
            *lines,
            "  fix      leave weights in the checkpoint file: --weight-file-tier (each use is a "
            "disk read)",
            "  fix      more host RAM: a smaller --weight-ram-keep-mb, or close what else uses it",
            "  fix      more weights on the GPU: --memory-ratio closer to 1, or a shorter context",
        ]
    per_token = shortfall.bytes_per_token
    reserve = shortfall.reserve_tokens
    if per_token and reserve:
        fewer = reserve - div_ceil(shortfall.short, per_token)
        if fewer > 0:
            lines.append(
                f"  fix      a shorter context: --kv-reserve-tokens {fewer} "
                f"(each token of KV costs {per_token:,} bytes)"
            )
    lines.append(
        "  fix      a smaller model: its weights and its KV per token both shrink"
        + (
            f" (these weights take {_mib(shortfall.weights_bytes)})"
            if shortfall.weights_bytes
            else ""
        )
        + "; an FP8 checkpoint of the same model halves 16-bit weights"
    )
    lines.append(
        "  fix      more memory: --memory-ratio closer to 1, or close what else uses the device"
    )
    return lines


@dataclass(frozen=True, slots=True)
class ToolFit:
    """Whether one request on this plan holds a coding tool's fixed prompt and room to work.

    Attributes:
        tool: The tool.
        context_tokens: The tokens one request gets on this plan.
        floor_tokens: The tool's measured fixed prompt, or ``None`` when it was never measured.
        margin_tokens: What the tool needs beyond it (``ayaka connect`` step 7).
        measured: Where the floor comes from.
    """

    tool: str
    context_tokens: int
    floor_tokens: int | None
    margin_tokens: int
    measured: str | None

    @property
    def needed_tokens(self) -> int | None:
        """The tokens one request must hold, or ``None`` without a measured floor."""
        return None if self.floor_tokens is None else self.floor_tokens + self.margin_tokens

    @property
    def fits(self) -> bool | None:
        """Whether it fits; ``None`` when the floor was never measured."""
        needed = self.needed_tokens
        return None if needed is None else self.context_tokens >= needed


def tool_fit(plan: EnginePlan, record: ToolRecord) -> ToolFit:
    """The plan's context against the tool's measured floor, as ``ayaka connect --check`` does."""
    from ayaka.entrypoints.cli.connect.tools import CONTEXT_MARGIN_TOKENS

    return ToolFit(
        tool=record.name,
        context_tokens=plan.max_context_tokens,
        floor_tokens=record.min_context_tokens,
        margin_tokens=CONTEXT_MARGIN_TOKENS,
        measured=record.measured,
    )


def tool_fit_lines(fit: ToolFit) -> list[str]:
    """What ``ayaka plan --for TOOL`` adds to the plan."""
    needed = fit.needed_tokens
    if needed is None:
        return [f"for        {fit.tool}: not measured (ayaka connect {fit.tool} --observe)"]
    if fit.fits:
        return [
            f"for        {fit.tool}: FITS. {fit.context_tokens:,} tokens per request hold its "
            f"{fit.floor_tokens:,}-token fixed prompt and {fit.margin_tokens:,} to work "
            f"({fit.measured})"
        ]
    short = needed - fit.context_tokens
    return [
        f"for        {fit.tool}: DOES NOT FIT. It needs {needed:,} tokens per request "
        f"({fit.floor_tokens:,} fixed prompt + {fit.margin_tokens:,} to work; {fit.measured}); "
        f"this plan gives {fit.context_tokens:,}, {short:,} short",
        "           ways out: a model with a longer context; more memory for the KV cache "
        "(--memory-ratio, a smaller --max-running, a smaller dtype)",
    ]
