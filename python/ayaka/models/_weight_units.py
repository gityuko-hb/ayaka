"""The placement units of a model, read off the kinds of module it is built of.

===============================  =======================  ======================================
Module                           Unit                     Access
===============================  =======================  ======================================
``MoEBlock.experts``             one expert               ``ROUTED``
``GatedMLP`` without a bias      the whole layer          ``BLOCK``
``TokenEmbedding``, not tied     the table                ``ROWS``
everything else                  one parameter            ``ALWAYS``
===============================  =======================  ======================================

A gated MLP inside a ``MoEBlock`` is a shared expert, which every token reads.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, cast

from ayaka.layers.embedding.token import TokenEmbedding
from ayaka.layers.ffn.dense import GatedMLP
from ayaka.layers.ffn.moe import MoEBlock
from ayaka.memory.expert_format import ExpertWeightFormat, expert_weight_format_from_quant
from ayaka.memory.placement import WeightAccess, WeightSlice, WeightUnit
from ayaka.utils.dtypes import DType

if TYPE_CHECKING:
    from collections.abc import Iterable

    import torch
    from torch import nn

    from ayaka.models.base import CausalLM
    from ayaka.weights.quant import QuantFormat

__all__ = ["module_weight_units"]


def _expert_quant_for_block(model: CausalLM, prefix: str) -> QuantFormat | None:
    """Resolve the quantization recipe of ``prefix``'s experts (supports mixed ``QuantPlan``)."""
    plan = getattr(model, "quant_plan", None)
    if plan is not None:
        return cast("QuantFormat | None", plan.format_for(f"{prefix}.experts"))
    return model.quant_format


def _supports_placed_quant(quant: QuantFormat | None) -> bool:
    if quant is None:
        return True
    if quant.weight_dtype is DType.FP8_E4M3:
        return quant.block == (128, 128) or quant.scale_layout in ("channel", "tensor")
    if quant.is_w4a16:
        return quant.group_size is not None and quant.group_size % 32 == 0
    return quant.producer in ("mxfp4", "nvfp4")


def module_weight_units(model: CausalLM) -> tuple[WeightUnit, ...]:
    """Units that cover every parameter of ``model`` exactly once, a tied one included once.

    Supports unquantized 16/32-bit models as well as quantized checkpoints (block-128x128 FP8,
    per-channel FP8, group INT4 W4A16, MXFP4 block-32, NVFP4 block-16, and mixed ``QuantPlan``
    recipes), bundling each expert's weights, scales, and optional zero points into one slab.
    """
    parameters: dict[str, torch.Tensor] = dict(model.named_parameters())
    units: list[WeightUnit] = []
    quant = model.quant_format
    has_plan = getattr(model, "quant_plan", None) is not None
    if has_plan or _supports_placed_quant(quant):
        modules = list(cast("Iterable[tuple[str, nn.Module]]", model.named_modules()))
        units += _routed_expert_units(model, modules, parameters)
        units += _block_units(modules, parameters, model.every_token_modules())
        units += _table_units(model, modules, parameters)
    covered = {part.parameter for unit in units for part in unit.slices}
    units += [
        WeightUnit(name, WeightAccess.ALWAYS, (_rows(name, tensor),))
        for name, tensor in parameters.items()
        if name not in covered
    ]
    return tuple(units)


def _rows(name: str, tensor: torch.Tensor, start: int = 0, rows: int | None = None) -> WeightSlice:
    count = int(tensor.shape[0]) if rows is None else rows
    width = tensor.numel() // max(int(tensor.shape[0]), 1)
    return WeightSlice(name, start, count, count * width * tensor.element_size())


def _routed_expert_units(
    model: CausalLM,
    modules: Iterable[tuple[str, nn.Module]],
    parameters: dict[str, torch.Tensor],
) -> list[WeightUnit]:
    """Emit format-polymorphic ``ROUTED`` units matching ``PagedExpertPool``'s slab layout."""
    units: list[WeightUnit] = []
    blocks = [(name, module) for name, module in modules if isinstance(module, MoEBlock)]
    comp_bytes = 4 if model.compute_dtype is DType.FP32 else 2
    for layer, (name, block) in enumerate(blocks):
        block_quant = _expert_quant_for_block(model, name)
        if not _supports_placed_quant(block_quant):
            continue
        wfmt, group_size, _ = expert_weight_format_from_quant(block_quant, model.compute_dtype)
        num_e = block.experts.num_experts
        hidden = block.experts.hidden_size
        inner = block.experts.intermediate_size
        gu_name = f"{name}.experts.gate_up_proj"
        dn_name = f"{name}.experts.down_proj"
        if gu_name not in parameters or dn_name not in parameters:
            continue
        if wfmt.is_float:
            gu_t, dn_t = parameters[gu_name], parameters[dn_name]
            gu_rows = int(gu_t.shape[0]) // num_e
            dn_rows = int(dn_t.shape[0]) // num_e
            for expert in range(num_e):
                slices = (
                    _rows(gu_name, gu_t, expert * gu_rows, gu_rows),
                    _rows(dn_name, dn_t, expert * dn_rows, dn_rows),
                )
                units.append(
                    WeightUnit(
                        f"{name}.experts.{expert}", WeightAccess.ROUTED, slices, layer, expert
                    )
                )
            continue

        gus_name = f"{name}.experts.gate_up_scale"
        dns_name = f"{name}.experts.down_scale"
        guz_name = f"{name}.experts.gate_up_zp"
        dnz_name = f"{name}.experts.down_zp"
        gu_rows = 2 * inner
        dn_rows = hidden

        if wfmt is ExpertWeightFormat.FP8_BLOCK128:
            if hidden % 128 or inner % 128:
                continue
            gu_w_bytes, dn_w_bytes = gu_rows * hidden, dn_rows * inner
            gus_rows, gus_bytes = gu_rows // 128, (gu_rows // 128) * (hidden // 128) * 4
            dns_rows, dns_bytes = dn_rows // 128, (dn_rows // 128) * (inner // 128) * 4
            guz_rows = dnz_rows = guz_bytes = dnz_bytes = 0
        elif wfmt is ExpertWeightFormat.FP8_CHANNEL:
            if hidden % 16 or inner % 16:
                continue
            gu_w_bytes, dn_w_bytes = gu_rows * hidden, dn_rows * inner
            gus_rows, gus_bytes = gu_rows, gu_rows * 4
            dns_rows, dns_bytes = dn_rows, dn_rows * 4
            guz_rows = dnz_rows = guz_bytes = dnz_bytes = 0
        elif wfmt in (ExpertWeightFormat.INT4_G128_SYM, ExpertWeightFormat.INT4_G128_ASYM):
            if group_size <= 0 or group_size % 32 or hidden % group_size or inner % group_size:
                continue
            gu_w_bytes, dn_w_bytes = gu_rows * (hidden // 2), dn_rows * (inner // 2)
            gus_rows, gus_bytes = gu_rows, gu_rows * (hidden // group_size) * comp_bytes
            dns_rows, dns_bytes = dn_rows, dn_rows * (inner // group_size) * comp_bytes
            if wfmt is ExpertWeightFormat.INT4_G128_ASYM:
                guz_rows, guz_bytes = gu_rows, gu_rows * (hidden // group_size)
                dnz_rows, dnz_bytes = dn_rows, dn_rows * (inner // group_size)
            else:
                guz_rows = dnz_rows = guz_bytes = dnz_bytes = 0
        elif wfmt is ExpertWeightFormat.MXFP4_BLK32:
            if hidden % 32 or inner % 32:
                continue
            gu_w_bytes, dn_w_bytes = gu_rows * (hidden // 2), dn_rows * (inner // 2)
            gus_rows, gus_bytes = gu_rows, gu_rows * (hidden // 32)
            dns_rows, dns_bytes = dn_rows, dn_rows * (inner // 32)
            guz_rows = dnz_rows = guz_bytes = dnz_bytes = 0
        else:  # NVFP4_BLK16
            if hidden % 32 or inner % 32:
                continue
            gu_w_bytes, dn_w_bytes = gu_rows * (hidden // 2), dn_rows * (inner // 2)
            gus_rows, gus_bytes = gu_rows, gu_rows * (hidden // 16)
            dns_rows, dns_bytes = dn_rows, dn_rows * (inner // 16)
            guz_rows = dnz_rows = guz_bytes = dnz_bytes = 0

        for expert in range(num_e):
            parts: list[WeightSlice] = [
                WeightSlice(gu_name, expert * gu_rows, gu_rows, gu_w_bytes),
                WeightSlice(dn_name, expert * dn_rows, dn_rows, dn_w_bytes),
                WeightSlice(gus_name, expert * gus_rows, gus_rows, gus_bytes),
                WeightSlice(dns_name, expert * dns_rows, dns_rows, dns_bytes),
            ]
            if guz_bytes > 0 and dnz_bytes > 0:
                parts.append(WeightSlice(guz_name, expert * guz_rows, guz_rows, guz_bytes))
                parts.append(WeightSlice(dnz_name, expert * dnz_rows, dnz_rows, dnz_bytes))
            units.append(
                WeightUnit(
                    f"{name}.experts.{expert}",
                    WeightAccess.ROUTED,
                    tuple(parts),
                    layer,
                    expert,
                    pooled=True,
                )
            )
    return units


def _block_units(
    modules: Iterable[tuple[str, nn.Module]],
    parameters: dict[str, torch.Tensor],
    every_token: frozenset[str],
) -> list[WeightUnit]:
    named = list(modules)
    routed = tuple(f"{name}." for name, module in named if isinstance(module, MoEBlock))
    units: list[WeightUnit] = []
    for name, module in named:
        if (
            not isinstance(module, GatedMLP)
            or module.gate_up_proj.bias is not None
            or module.down_proj.bias is not None
            or name in every_token
            or name.startswith(routed)
        ):
            continue
        matrices: list[str] = []
        for part in ("gate_up_proj", "down_proj"):
            matrices.append(f"{name}.{part}.weight")
            scale = f"{name}.{part}.weight_scale"
            if scale in parameters:
                matrices.append(scale)
        slices = tuple(_rows(parameter, parameters[parameter]) for parameter in matrices)
        units.append(WeightUnit(name, WeightAccess.BLOCK, slices, layer=len(units)))
    return units


def _table_units(
    model: CausalLM, modules: Iterable[tuple[str, nn.Module]], parameters: dict[str, torch.Tensor]
) -> list[WeightUnit]:
    # named_parameters() lists a tied tensor once; count its owners to tell a tied table.
    owners = Counter(
        id(tensor) for module in model.modules() for tensor in module.parameters(recurse=False)
    )
    units: list[WeightUnit] = []
    for name, module in modules:
        if not isinstance(module, TokenEmbedding) or owners[id(module.weight)] != 1:
            continue
        parameter = f"{name}.weight"
        units.append(
            WeightUnit(
                name,
                WeightAccess.ROWS,
                (_rows(parameter, parameters[parameter]),),
                layer=len(units),
            )
        )
    return units
