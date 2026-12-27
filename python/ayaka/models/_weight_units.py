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
from ayaka.memory.placement import WeightAccess, WeightSlice, WeightUnit

if TYPE_CHECKING:
    from collections.abc import Iterable

    import torch
    from torch import nn

    from ayaka.models.base import CausalLM

__all__ = ["module_weight_units"]


def module_weight_units(model: CausalLM) -> tuple[WeightUnit, ...]:
    """Units that cover every parameter of ``model`` exactly once, a tied one included once.

    Unquantized models split experts (``ROUTED``), dense MLPs (``BLOCK``), and untied embeddings
    (``ROWS``). Block-128x128 FP8 checkpoints also split ``ROUTED`` experts (bundling each
    expert's FP8 weights and FP32 block scales into one contiguous slab) and untied ``ROWS``
    embeddings; other quantized recipes keep every parameter ``ALWAYS``.
    """
    parameters: dict[str, torch.Tensor] = dict(model.named_parameters())
    units: list[WeightUnit] = []
    quant = model.quant_format
    if quant is None:
        modules = list(cast("Iterable[tuple[str, nn.Module]]", model.named_modules()))
        units += _expert_units(modules, parameters)
        units += _block_units(modules, parameters, model.every_token_modules())
        units += _table_units(model, modules, parameters)
    elif quant.producer == "fp8" and quant.block == (128, 128):
        modules = list(cast("Iterable[tuple[str, nn.Module]]", model.named_modules()))
        units += _fp8_expert_units(modules, parameters)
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


def _expert_units(
    modules: Iterable[tuple[str, nn.Module]], parameters: dict[str, torch.Tensor]
) -> list[WeightUnit]:
    units: list[WeightUnit] = []
    blocks = [(name, module) for name, module in modules if isinstance(module, MoEBlock)]
    for layer, (name, block) in enumerate(blocks):
        matrices = [f"{name}.experts.{part}" for part in ("gate_up_proj", "down_proj")]
        for expert in range(block.experts.num_experts):
            slices: list[WeightSlice] = []
            for parameter in matrices:
                tensor = parameters[parameter]
                rows = int(tensor.shape[0]) // block.experts.num_experts
                slices.append(_rows(parameter, tensor, expert * rows, rows))
            units.append(
                WeightUnit(
                    f"{name}.experts.{expert}", WeightAccess.ROUTED, tuple(slices), layer, expert
                )
            )
    return units


def _fp8_expert_units(
    modules: Iterable[tuple[str, nn.Module]], parameters: dict[str, torch.Tensor]
) -> list[WeightUnit]:
    """Emit block-128x128 FP8 ``ROUTED`` units matching ``PagedExpertPool``'s 4-slice slab."""
    units: list[WeightUnit] = []
    blocks = [(name, module) for name, module in modules if isinstance(module, MoEBlock)]
    for layer, (name, block) in enumerate(blocks):
        num_e = block.experts.num_experts
        hidden = block.experts.hidden_size
        inner = block.experts.intermediate_size
        if hidden % 128 or inner % 128:
            continue
        gu_name = f"{name}.experts.gate_up_proj"
        dn_name = f"{name}.experts.down_proj"
        gus_name = f"{name}.experts.gate_up_scale"
        dns_name = f"{name}.experts.down_scale"
        if gu_name not in parameters or dn_name not in parameters:
            continue
        gu_rows = 2 * inner
        dn_rows = hidden
        gus_rows = gu_rows // 128
        gus_cols = hidden // 128
        dns_rows = dn_rows // 128
        dns_cols = inner // 128
        for expert in range(num_e):
            slices = (
                WeightSlice(gu_name, expert * gu_rows, gu_rows, gu_rows * hidden),
                WeightSlice(dn_name, expert * dn_rows, dn_rows, dn_rows * inner),
                WeightSlice(gus_name, expert * gus_rows, gus_rows, gus_rows * gus_cols * 4),
                WeightSlice(dns_name, expert * dns_rows, dns_rows, dns_rows * dns_cols * 4),
            )
            # The model's own parameters would hold the expert in the type it computes in.
            unit = f"{name}.experts.{expert}"
            units.append(WeightUnit(unit, WeightAccess.ROUTED, slices, layer, expert, pooled=True))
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
