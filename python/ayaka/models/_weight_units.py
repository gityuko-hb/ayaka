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

    The weights of a quantized checkpoint keep their scales in parameters of their own and are
    not split into experts or blocks: they are all ``ALWAYS``.
    """
    parameters: dict[str, torch.Tensor] = dict(model.named_parameters())
    units: list[WeightUnit] = []
    if model.quant_format is None:
        modules = list(cast("Iterable[tuple[str, nn.Module]]", model.named_modules()))
        units += _expert_units(modules, parameters)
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
        matrices = [f"{name}.{part}.weight" for part in ("gate_up_proj", "down_proj")]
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
