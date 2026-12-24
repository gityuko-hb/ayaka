"""The quantization recipe of a checkpoint: how its quantized weights and scales are stored.

A quantized checkpoint says how it was made in ``config.json`` ``quantization_config``.
:func:`read_quant_format` turns that block into a :class:`QuantFormat`, a data record that says
what the loader will find next to each quantized ``weight`` and how to read it back:

=======================  ========================================  =================================
Producer                 Stored next to each projection            Scale layout
=======================  ========================================  =================================
``fp8`` (Hugging Face)   ``X.weight``, ``X.weight_scale_inv``      one scale per ``[b0, b1]`` block
``compressed-tensors``   ``X.weight``, ``X.weight_scale`` (FP8)    per tensor, channel, or block
                         ``X.weight_packed``, ``X.weight_scale``   per group (INT4 W4A16)
                         (and ``X.weight_zero_point`` if asym)
``awq``                  ``X.qweight``, ``X.scales``, ``X.qzeros`` per group (INT4 W4A16, GEMM)
``gptq``                 ``X.qweight``, ``X.scales``, ``X.qzeros`` per group (INT4 W4A16)
=======================  ========================================  =================================

Only what Ayaka runs is accepted; anything else is refused with the reason, never misread.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, cast

from ayaka.core.errors import ModelLoadError
from ayaka.utils.dtypes import DType
from ayaka.weights.quant_plan import ModuleQuantRule, QuantPlan

__all__ = [
    "QuantFormat",
    "QuantProducer",
    "ScaleLayout",
    "qwen3_5_target13_quant_plan",
    "qwen3_6_moe_quant_plan",
    "read_quant_format",
]

type ScaleLayout = Literal["tensor", "channel", "block", "group"]
"""How many scales a weight has: one, one per output row, per ``[b0, b1]`` block, or per group."""

type QuantProducer = Literal["fp8", "compressed-tensors", "mxfp4", "awq", "gptq", "lut3"]

_LAYOUTS: Final[tuple[ScaleLayout, ...]] = ("tensor", "channel", "block", "group")
#: Modules a recipe may leave unquantized: the output head is not a decoder linear layer.
_UNQUANTIZED_OK: Final = frozenset({"lm_head"})
_COMPRESSED_FP8_FORMATS: Final = frozenset({"float-quantized", "naive-quantized"})
_COMPRESSED_INT4_FORMATS: Final = frozenset({"pack-quantized"})
_FP8: Final = frozenset({DType.FP8_E4M3, DType.FP8_E5M2})


@dataclass(frozen=True, slots=True)
class QuantFormat:
    """How a checkpoint stores its quantized linear weights.

    Attributes:
        producer: The tool that wrote the checkpoint: ``"fp8"``, ``"compressed-tensors"``,
            ``"mxfp4"``, ``"awq"`` or ``"gptq"``.
        weight_dtype: The logical stored dtype of every quantized weight.
        scale_layout: How the scales are laid out next to each weight.
        block: ``(rows, columns)`` of one scale block for the ``"block"`` layout, else ``None``.
        scale_name: The suffix the scale is stored under, in place of ``weight``.
        ignored: Suffixes stored next to a quantized weight that Ayaka does not use.
        group_size: Input elements per scale group for the ``"group"`` layout, else ``None``.
        weight_name: The checkpoint suffix holding the quantized weight (``"weight"``,
            ``"qweight"`` or ``"weight_packed"``).
        zero_point_name: The checkpoint suffix holding packed zero points (``"qzeros"`` or
            ``"weight_zero_point"``), or ``None`` for symmetric quantization.
        symmetric: Whether zero points are symmetric (no zero-point tensor needed).
        packing: Sub-byte packing layout (``"awq"``, ``"gptq"``, ``"packed_k"``) for INT4,
            else ``None``.
        zp_offset: Integer offset added to unpacked zero points (``1`` for GPTQ v1, ``0`` else).
    """

    producer: QuantProducer
    weight_dtype: DType
    scale_layout: ScaleLayout
    block: tuple[int, int] | None
    scale_name: str
    ignored: tuple[str, ...] = ()
    group_size: int | None = None
    weight_name: str = "weight"
    zero_point_name: str | None = None
    symmetric: bool = True
    packing: str | None = None
    zp_offset: int = 0
    rht_block_size: int | None = None
    rht_seed: int = 0x5A17

    def __post_init__(self) -> None:
        if self.scale_layout not in _LAYOUTS:
            raise ValueError(f"scale_layout must be one of {_LAYOUTS}, got {self.scale_layout!r}")
        if (self.block is not None) != (self.scale_layout == "block"):
            raise ValueError("block is given exactly when scale_layout is 'block'")
        if self.block is not None and min(self.block) < 1:
            raise ValueError(f"block sides must be positive, got {self.block}")
        if (self.group_size is not None) != (self.scale_layout == "group"):
            raise ValueError("group_size is given exactly when scale_layout is 'group'")
        if self.group_size is not None and self.group_size < 1:
            raise ValueError(f"group_size must be positive, got {self.group_size}")
        if self.producer == "mxfp4":
            if self.weight_dtype is not DType.FP4_E2M1:
                raise ValueError(
                    f"mxfp4 weight_dtype must be fp4_e2m1, got {self.weight_dtype.label}"
                )
        elif self.producer == "lut3":
            if self.weight_dtype is not DType.INT3:
                raise ValueError(f"lut3 weight_dtype must be int3, got {self.weight_dtype.label}")
        elif self.producer in ("awq", "gptq") or (
            self.producer == "compressed-tensors" and self.weight_dtype is DType.INT4
        ):
            if self.weight_dtype is not DType.INT4:
                raise ValueError(
                    f"{self.producer} weight_dtype must be int4, got {self.weight_dtype.label}"
                )
        elif self.weight_dtype not in _FP8:
            raise ValueError(f"weight_dtype must be an 8-bit float, got {self.weight_dtype.label}")
        if self.rht_block_size is not None:
            if not self.is_lut3:
                raise ValueError("rht_block_size is only supported for lut3 quantization")
            bs = self.rht_block_size
            if bs < 32 or (bs & (bs - 1)) != 0:
                raise ValueError(f"rht_block_size must be a power of 2 >= 32, got {bs}")
            if self.group_size is not None and self.group_size % bs != 0:
                raise ValueError(
                    f"rht_block_size ({bs}) must divide group_size ({self.group_size})"
                )

    @property
    def bits(self) -> int:
        """Bits per stored weight element (the scales are not counted)."""
        return self.weight_dtype.bits

    @property
    def is_lut3(self) -> bool:
        """Whether this format is 3-bit LUT-3 weight / 16-bit activation quantization."""
        return self.weight_dtype is DType.INT3

    @property
    def is_w4a16(self) -> bool:
        """Whether this format is 4-bit integer weight / 16-bit activation quantization."""
        return self.weight_dtype is DType.INT4

    @property
    def name(self) -> str:
        """Short label, e.g. ``fp8_e4m3/block-128x128`` or ``int3/rht_lut3-b128-g128``."""
        if self.is_lut3 and self.rht_block_size is not None:
            return f"{self.weight_dtype.label}/rht_lut3-b{self.rht_block_size}-g{self.group_size}"
        if self.is_lut3 or self.is_w4a16:
            kind = self.packing or self.producer
            return f"{self.weight_dtype.label}/{kind}-g{self.group_size}"
        if self.block is None:
            return f"{self.weight_dtype.label}/{self.scale_layout}"
        return f"{self.weight_dtype.label}/block-{self.block[0]}x{self.block[1]}"


def read_quant_format(config: Mapping[str, object]) -> QuantFormat | None:
    """The recipe of a checkpoint, from its ``config.json``; ``None`` when it is not quantized.

    Args:
        config: The parsed ``config.json``.

    Raises:
        ModelLoadError: If ``quantization_config`` names a method or a variant this build does
            not run. The message says which field and why.
    """
    raw = config.get("quantization_config")
    if raw is None:
        return None
    block = _mapping(raw, "quantization_config")
    method = block.get("quant_method")
    match method:
        case "fp8":
            if config.get("architectures") == ["Qwen3_5MoeForConditionalGeneration"]:
                # Text projections need block scales. Routing gates and the ignored
                # vision tower may remain in their original dtype.
                exclusions = block.get("modules_to_not_convert")
                if exclusions is not None:
                    if not isinstance(exclusions, list):
                        raise _refused("modules_to_not_convert must be a list")
                    for name in cast("list[object]", exclusions):
                        if not isinstance(name, str) or not name:
                            raise _refused("expected a non-empty module name")
                        if "visual" not in name.split(".") and name.endswith(
                            ("_proj", "in_proj_qkv", "in_proj_z")
                        ):
                            raise _refused(f"Qwen3.5 MoE requires block FP8 for {name}")
                block = {
                    key: value for key, value in block.items() if key != "modules_to_not_convert"
                }
            return _hf_fp8(block)
        case "compressed-tensors":
            return _compressed_tensors(block)
        case "awq":
            return _awq(block)
        case "gptq":
            return _gptq(block)
        case "mxfp4":
            return QuantFormat(
                producer="mxfp4",
                weight_dtype=DType.FP4_E2M1,
                scale_layout="block",
                block=(1, 32),
                scale_name="scales",
            )
        case "lut3":
            group_size = _positive_int(block.get("group_size", 128), "group_size")
            if group_size % 32 != 0:
                raise _refused(f"lut3 group_size must be a multiple of 32, got {group_size}")
            raw_rht = block.get("rht_block_size")
            rht_block_size: int | None = None
            if raw_rht is not None:
                rht_block_size = _positive_int(raw_rht, "rht_block_size")
                if rht_block_size < 32 or (rht_block_size & (rht_block_size - 1)) != 0:
                    raise _refused(
                        f"lut3 rht_block_size must be a power of 2 >= 32, got {rht_block_size}"
                    )
                if group_size % rht_block_size != 0:
                    raise _refused(
                        f"lut3 rht_block_size ({rht_block_size}) must divide "
                        f"group_size ({group_size})"
                    )
            raw_seed = block.get("rht_seed", 0x5A17)
            rht_seed = _positive_int(raw_seed, "rht_seed")
            return QuantFormat(
                producer="lut3",
                weight_dtype=DType.INT3,
                scale_layout="group",
                block=None,
                scale_name="weight_scale",
                group_size=group_size,
                weight_name="weight",
                zero_point_name="weight_zero_point",
                symmetric=True,
                packing="lut3",
                rht_block_size=rht_block_size,
                rht_seed=rht_seed,
            )
        case _:
            raise _refused(
                f"quant_method {method!r} is not supported (supported: 'fp8', "
                "'compressed-tensors', 'awq', 'gptq', 'mxfp4', 'lut3')"
            )


def _hf_fp8(block: Mapping[str, object]) -> QuantFormat:
    if block.get("fmt", "e4m3") != "e4m3":
        raise _refused(f"fp8 fmt {block.get('fmt')!r} is not supported, only 'e4m3'")
    if block.get("activation_scheme", "dynamic") != "dynamic":
        raise _refused(
            f"fp8 activation_scheme {block.get('activation_scheme')!r} is not supported, "
            "only 'dynamic'"
        )
    _require_only_head_unquantized(block.get("modules_to_not_convert"), "modules_to_not_convert")
    size = block.get("weight_block_size")
    if size is None:
        raise _refused("fp8 without weight_block_size (one scale per tensor) is not supported")
    sides = _sides(size, "weight_block_size")
    return QuantFormat(
        producer="fp8",
        weight_dtype=DType.FP8_E4M3,
        scale_layout="block",
        block=sides,
        scale_name="weight_scale_inv",
    )


def _awq(block: Mapping[str, object]) -> QuantFormat:
    bits = block.get("bits")
    if bits != 4:
        raise _refused(f"awq bits {bits!r} is not supported, only 4")
    version = str(block.get("version", "gemm")).lower()
    if version != "gemm":
        raise _refused(f"awq version {version!r} is not supported, only 'gemm'")
    group_size = _positive_int(block.get("group_size", 128), "group_size")
    _require_only_head_unquantized(block.get("modules_to_not_convert"), "modules_to_not_convert")
    zero_point = bool(block.get("zero_point", True))
    return QuantFormat(
        producer="awq",
        weight_dtype=DType.INT4,
        scale_layout="group",
        block=None,
        scale_name="scales",
        group_size=group_size,
        weight_name="qweight",
        zero_point_name="qzeros" if zero_point else None,
        symmetric=not zero_point,
        packing="awq",
        zp_offset=0,
    )


def _gptq(block: Mapping[str, object]) -> QuantFormat:
    bits = block.get("bits")
    if bits != 4:
        raise _refused(f"gptq bits {bits!r} is not supported, only 4")
    if block.get("desc_act") is True:
        raise _refused("gptq desc_act=True (activation reordering) is not supported")
    group_size = _positive_int(block.get("group_size", 128), "group_size")
    _require_only_head_unquantized(block.get("modules_to_not_convert"), "modules_to_not_convert")
    sym = bool(block.get("sym", False))
    checkpoint_format = str(block.get("checkpoint_format", "gptq")).lower()
    zp_offset = 0 if checkpoint_format == "gptq_v2" else 1
    return QuantFormat(
        producer="gptq",
        weight_dtype=DType.INT4,
        scale_layout="group",
        block=None,
        scale_name="scales",
        ignored=("g_idx", "qzeros") if sym else ("g_idx",),
        group_size=group_size,
        weight_name="qweight",
        zero_point_name=None if sym else "qzeros",
        symmetric=sym,
        packing="gptq",
        zp_offset=zp_offset,
    )


def _compressed_tensors(block: Mapping[str, object]) -> QuantFormat:
    fmt = block.get("format")
    if fmt not in _COMPRESSED_FP8_FORMATS and fmt not in _COMPRESSED_INT4_FORMATS:
        supported = sorted(_COMPRESSED_FP8_FORMATS | _COMPRESSED_INT4_FORMATS)
        raise _refused(
            f"compressed-tensors format {fmt!r} is not supported (supported: {supported})"
        )
    status = block.get("quantization_status", "compressed")
    if status != "compressed":
        raise _refused(f"compressed-tensors quantization_status {status!r} is not 'compressed'")
    if block.get("kv_cache_scheme") is not None:
        raise _refused("a compressed-tensors kv_cache_scheme is not supported")
    _require_only_head_unquantized(block.get("ignore"), "ignore")
    groups = _mapping(block.get("config_groups"), "config_groups")
    if len(groups) != 1:
        raise _refused(f"config_groups has {len(groups)} groups; one recipe for every layer only")
    [group_value] = groups.values()
    group = _mapping(group_value, "config_groups group")
    targets = group.get("targets")
    if targets != ["Linear"]:
        raise _refused(f"config_groups targets {targets!r} are not ['Linear']")
    if group.get("output_activations") is not None:
        raise _refused("quantized output activations are not supported")
    weights = _mapping(group.get("weights"), "weights")

    if fmt in _COMPRESSED_INT4_FORMATS:
        return _compressed_tensors_int4(group, weights)

    problems: list[str] = []
    if weights.get("type") != "float":
        problems.append(f"type is {weights.get('type')!r}, not 'float'")
    if weights.get("num_bits") != 8:
        problems.append(f"num_bits is {weights.get('num_bits')!r}, not 8")
    if weights.get("symmetric") is not True:
        problems.append("the weights are not symmetric")
    if weights.get("dynamic") not in (None, False):
        problems.append("the weight scales are dynamic")
    if problems:
        raise _refused("compressed-tensors weights: " + "; ".join(problems))
    strategy = weights.get("strategy")
    sides: tuple[int, int] | None = None
    layout: ScaleLayout
    match strategy:
        case "tensor":
            layout = "tensor"
        case "channel":
            layout = "channel"
        case "block":
            layout = "block"
            sides = _sides(weights.get("block_structure"), "block_structure")
        case _:
            raise _refused(
                f"compressed-tensors weight strategy {strategy!r} is not supported "
                "(supported: 'tensor', 'channel', 'block')"
            )
    activations = group.get("input_activations")
    static_inputs = isinstance(activations, Mapping) and not cast(
        "Mapping[str, object]", activations
    ).get("dynamic", False)
    return QuantFormat(
        producer="compressed-tensors",
        weight_dtype=DType.FP8_E4M3,
        scale_layout=layout,
        block=sides,
        scale_name="weight_scale",
        ignored=("input_scale",) if static_inputs else (),
    )


def _compressed_tensors_int4(
    group: Mapping[str, object], weights: Mapping[str, object]
) -> QuantFormat:
    problems: list[str] = []
    if group.get("input_activations") is not None:
        problems.append("quantized input_activations (W4A8) are not supported")
    if weights.get("type") != "int":
        problems.append(f"type is {weights.get('type')!r}, not 'int'")
    if weights.get("num_bits") != 4:
        problems.append(f"num_bits is {weights.get('num_bits')!r}, not 4")
    if weights.get("dynamic") not in (None, False):
        problems.append("the weight scales are dynamic")
    if weights.get("strategy") != "group":
        problems.append(f"strategy is {weights.get('strategy')!r}, not 'group'")
    actorder = weights.get("actorder")
    if actorder not in (None, False, "static"):
        problems.append(f"actorder {actorder!r} is not supported")
    if weights.get("symmetric") is False:
        problems.append("asymmetric weight_zero_point is not supported yet")
    if problems:
        raise _refused("compressed-tensors int4 weights: " + "; ".join(problems))
    group_size = _positive_int(weights.get("group_size", 128), "group_size")
    return QuantFormat(
        producer="compressed-tensors",
        weight_dtype=DType.INT4,
        scale_layout="group",
        block=None,
        scale_name="weight_scale",
        ignored=("weight_shape",),
        group_size=group_size,
        weight_name="weight_packed",
        zero_point_name=None,
        symmetric=True,
        packing="packed_k",
        zp_offset=0,
    )


def _require_only_head_unquantized(value: object, field: str) -> None:
    if value is None:
        return
    if not isinstance(value, Sequence) or isinstance(value, str):
        raise _refused(f"{field} must be a list of module names, got {value!r}")
    names = {str(item) for item in cast("Sequence[object]", value)}
    extra = sorted(names - _UNQUANTIZED_OK)
    if extra:
        raise _refused(
            f"{field} leaves {extra} in 16 bit; only the output head may stay unquantized"
        )


def _positive_int(value: object, field: str) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    raise _refused(f"{field} must be a positive integer, got {value!r}")


def _sides(value: object, field: str) -> tuple[int, int]:
    if (
        isinstance(value, Sequence)
        and not isinstance(value, str)
        and len(cast("Sequence[object]", value)) == 2
    ):
        rows, columns = cast("Sequence[object]", value)
        if (
            isinstance(rows, int)
            and isinstance(columns, int)
            and not isinstance(rows, bool)
            and not isinstance(columns, bool)
            and rows > 0
            and columns > 0
        ):
            return rows, columns
    raise _refused(f"{field} must be two positive integers, got {value!r}")


def _mapping(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise _refused(f"{field} must be an object, got {type(value).__name__}")
    return cast("Mapping[str, object]", value)


def _refused(reason: str) -> ModelLoadError:
    return ModelLoadError(
        f"quantization_config: {reason}", context={"field": "quantization_config"}
    )


def qwen3_5_target13_quant_plan(
    *, group_size: int = 128, rht_block_size: int | None = None
) -> QuantPlan:
    """Sensitivity-aware ``target-13`` plan fitting Qwen3.8-27B (~25.6B active) in <=13 GB VRAM.

    - Keeps GDN decay/update gates (``in_proj_a``, ``in_proj_b``) in BF16 (0.1% noise
      on alpha causes ~22% state drift; BF16 costs only ~51 MB across 48 layers).
    - Keeps ``in_proj_qkv``, ``in_proj_z``, ``out_proj``, full attention ``q/k/v/o``
      and untied ``lm_head`` at 4-bit group (W4A16) or higher (caller may override to FP8).
    - Quantizes dense FFN ``gate_up_proj`` and ``down_proj`` (61.6% of total params) to
      3-bit LUT-3 (or Block-RHT LUT-3 when ``rht_block_size`` is set, e.g. 128).
    """
    lut3 = QuantFormat(
        producer="lut3",
        weight_dtype=DType.INT3,
        scale_layout="group",
        block=None,
        scale_name="weight_scale",
        group_size=group_size,
        weight_name="weight",
        zero_point_name="weight_zero_point",
        symmetric=True,
        packing="lut3",
        rht_block_size=rht_block_size,
    )
    w4 = QuantFormat(
        producer="compressed-tensors",
        weight_dtype=DType.INT4,
        scale_layout="group",
        block=None,
        scale_name="weight_scale",
        group_size=group_size,
        weight_name="weight_packed",
        zero_point_name=None,
        symmetric=True,
        packing="packed_k",
    )
    return QuantPlan(
        default=w4,
        rules=(
            # Protect ultra-sensitive GDN decay/update gates in compute dtype (BF16).
            ModuleQuantRule(r".*\.attn\.in_proj_(a|b)$", None),
            # Dense FFN (largest parameter share) -> 3-bit LUT-3 / RHT-LUT3.
            ModuleQuantRule(r".*\.mlp\.(gate_up|down)_proj$", lut3),
            # Untied lm_head -> W4A16 (or FP8 via custom plan) on GPU.
            ModuleQuantRule(r"^lm_head$", w4),
        ),
    )


def qwen3_6_moe_quant_plan(
    *,
    expert_mode: Literal["rht_lut3", "w4a16", "fp8"] = "rht_lut3",
    group_size: int = 128,
    rht_block_size: int = 128,
) -> QuantPlan:
    """Unified sensitivity-aware plan for Qwen3.6-35B-A3B MoE (30 GDN + 10 full attn, 256E).

    - Protects GDN decay/update gates (``in_proj_a``, ``in_proj_b``) and MoE routing gates
      (``mlp.gate``, ``mlp.shared_expert_gate``) in BF16 (<0.2% of model bytes).
    - Keeps attention, GDN projections, shared experts, and ``lm_head`` in W4A16 (or FP8).
    - Quantizes the 32.2B routed experts (~92% of total bytes) to ``rht_lut3`` (~11.7 GiB),
      ``w4a16`` (~15.5 GiB), or ``fp8`` (~30.0 GiB).
    """
    w4 = QuantFormat(
        producer="compressed-tensors",
        weight_dtype=DType.INT4,
        scale_layout="group",
        block=None,
        scale_name="weight_scale",
        group_size=group_size,
        weight_name="weight_packed",
        zero_point_name=None,
        symmetric=True,
        packing="packed_k",
    )
    fp8 = QuantFormat(
        producer="fp8",
        weight_dtype=DType.FP8_E4M3,
        scale_layout="block",
        block=(128, 128),
        scale_name="weight_scale_inv",
    )
    if expert_mode == "rht_lut3":
        expert_fmt = QuantFormat(
            producer="lut3",
            weight_dtype=DType.INT3,
            scale_layout="group",
            block=None,
            scale_name="weight_scale",
            group_size=group_size,
            weight_name="weight",
            zero_point_name="weight_zero_point",
            symmetric=True,
            packing="lut3",
            rht_block_size=rht_block_size,
        )
        default_fmt = w4
    elif expert_mode == "w4a16":
        expert_fmt = w4
        default_fmt = w4
    elif expert_mode == "fp8":
        expert_fmt = fp8
        default_fmt = fp8
    else:
        raise ValueError(f"expert_mode must be 'rht_lut3', 'w4a16', or 'fp8', got {expert_mode!r}")
    return QuantPlan(
        default=default_fmt,
        rules=(
            ModuleQuantRule(r".*\.attn\.in_proj_(a|b)$", None),
            ModuleQuantRule(r".*\.mlp\.(gate|shared_expert_gate)$", None),
            ModuleQuantRule(r".*\.mlp\.experts\.(gate_up_proj|down_proj)$", expert_fmt),
            ModuleQuantRule(r"^lm_head$", default_fmt),
        ),
    )
