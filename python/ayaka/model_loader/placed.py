"""Give each weight of a model the memory its placement chose, before and after the load.

::

    PlacedWeights(...)    memory for what the device owns, for lookup tables in host RAM, and the
                          weight store and expert pool behind everything else
    _stream(...)          the checkpoint is copied straight to those owners, once
    install()             the layers read their weights through the staging buffers

Nothing here asks which model it is: the units say which parameters move together, and the
modules that own them are the shared ones.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

import torch
from torch import nn

from ayaka.core.errors import ModelLoadError, UnsupportedFeatureError
from ayaka.layers.embedding.token import TokenEmbedding
from ayaka.layers.ffn.dense import GatedMLP
from ayaka.layers.ffn.moe import MoEBlock
from ayaka.layers.ffn.streamed import StreamedGatedMLP
from ayaka.memory.expert_pool import PagedExpertPool
from ayaka.memory.placement import WeightAccess, WeightTier
from ayaka.memory.staging import BlockStager
from ayaka.memory.weight_store import FileRows, WeightStore

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from ayaka.memory.placement import WeightPlacement
    from ayaka.models.base import CausalLM
    from ayaka.weights.tensor import TensorRef

__all__ = ["PlacedWeights"]

logger = logging.getLogger(__name__)


class _StoredExperts:
    """The experts of a weight store under the layer and expert numbers a pool uses."""

    def __init__(self, store: WeightStore, names: Mapping[tuple[int, int], str]) -> None:
        self._store = store
        self._names = names

    def read_expert(self, layer_idx: int, expert_id: int, memory: torch.Tensor) -> None:
        self._store.read_into(self._names[layer_idx, expert_id], memory)

    def host_layer_ptrs(
        self, layer_idx: int, num_experts: int, owned: Mapping[tuple[int, int], int]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]] | None:
        """Per-expert RAM slab pointers for ``layer_idx``, or ``None`` if any expert is in file."""
        ptrs = torch.zeros(num_experts, dtype=torch.int64)
        owners: list[torch.Tensor] = []
        for eid in range(num_experts):
            key = (layer_idx, eid)
            if key in owned:
                continue
            slab = self._store.host_slab(self._names[key])
            if slab is None:
                return None
            ptrs[eid] = slab.data_ptr()
            owners.append(slab)
        return ptrs, tuple(owners)


class PlacedWeights:
    """A model on the meta device, and the memory of its weights as ``placement`` divides it.

    Args:
        model: Built on the meta device and checked against the checkpoint.
        placement: Planned from ``model.weight_units()``.
        bound: The checkpoint tensor behind each name of ``model.checkpoint_specs()``.
        target: The compute device.

    Raises:
        ModelLoadError: If the placement was planned for another model.
        UnsupportedFeatureError: If the experts of the model differ in size between layers.
    """

    def __init__(
        self,
        model: CausalLM,
        placement: WeightPlacement,
        bound: Mapping[str, TensorRef],
        target: torch.device,
    ) -> None:
        self._model = model
        self._placement = placement
        self._target = target
        self._modules = dict(cast("Iterable[tuple[str, nn.Module]]", model.named_modules()))
        parameters: dict[str, torch.Tensor] = dict(model.named_parameters())
        if tuple(placement.units) != model.weight_units():
            raise ModelLoadError("the weight placement was planned for another model")
        quant = model.quant_format
        self._fp8_experts = bool(
            quant is not None and quant.producer == "fp8" and quant.block == (128, 128)
        )
        store_tensors = _store_tensor_specs(
            self._modules, parameters, fp8_experts=self._fp8_experts
        )
        in_files = {
            part.parameter
            for access in (WeightAccess.BLOCK, WeightAccess.ROUTED)
            for unit, _ in placement.select(access, WeightTier.FILE)
            for part in unit.slices
        }
        files = {name: _file_rows(model, name, store_tensors[name], bound) for name in in_files}
        self.store = WeightStore(placement, store_tensors, files)
        self._allocate(parameters)
        self._pool = self._build_pool(parameters)
        model.weight_store = self.store

    def _allocate(self, parameters: Mapping[str, torch.Tensor]) -> None:
        """Memory for every parameter that is not in the store, and for the buffers."""
        on_host = {
            part.parameter
            for unit, _ in self._placement.select(WeightAccess.ROWS, WeightTier.HOST)
            for part in unit.slices
        }
        for prefix, module in self._modules.items():
            for local, parameter in list(module.named_parameters(recurse=False)):
                name = f"{prefix}.{local}" if prefix else local
                if self.store.holds(name):
                    continue
                device = torch.device("cpu") if name in on_host else self._target
                if name in on_host and isinstance(module, TokenEmbedding):
                    module.host_resident = True
                module.register_parameter(
                    local,
                    nn.Parameter(torch.empty_like(parameter, device=device), requires_grad=False),
                )
            for local, buffer in list(module.named_buffers(recurse=False)):
                module.register_buffer(local, torch.empty_like(buffer, device=self._target))

    def _build_pool(self, parameters: Mapping[str, torch.Tensor]) -> PagedExpertPool | None:
        """The pool whose slots own the experts of the device, wired to the store for the rest."""
        staging = self._placement.staging
        if not staging.routed_slots:
            return None
        blocks = [module for module in self._modules.values() if isinstance(module, MoEBlock)]
        shapes = {
            (b.experts.num_experts, b.experts.hidden_size, b.experts.intermediate_size)
            for b in blocks
        }
        if len(shapes) != 1:
            raise UnsupportedFeatureError(
                "a weight placement needs experts of one size in every layer",
                context={"features": ("weight_placement",), "sizes": sorted(shapes)},
            )
        ((experts, hidden, inner),) = shapes
        units = self._placement.select(WeightAccess.ROUTED)
        names = {(unit.layer, unit.index): unit.name for unit, _ in units}
        owned = [(unit.layer, unit.index) for unit, tier in units if tier is WeightTier.DEVICE]
        pool = PagedExpertPool(
            slots=len(owned) + staging.routed_slots,
            num_layers=len(blocks),
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=inner,
            dtype=(
                self._model.compute_dtype.torch_dtype
                if self._fp8_experts
                else parameters[units[0][0].slices[0].parameter].dtype
            ),
            device=self._target,
            use_pure_cache=False,
            fp8=self._fp8_experts,
            contiguous=True,
        )
        for key, memory in pool.attach_source(_StoredExperts(self.store, names), owned).items():
            self.store.claim(names[key], memory)
        return pool

    def install(self) -> None:
        """Make the layers read their weights where the placement put them. Call after the load."""
        model, staging = self._model, self._placement.staging
        staged = [
            unit.name
            for unit, _ in self._placement.select(
                WeightAccess.BLOCK, WeightTier.HOST, WeightTier.FILE
            )
        ]
        if staged:
            stager = BlockStager(
                self.store,
                staged,
                buffers=staging.block_buffers,
                buffer_bytes=staging.block_bytes,
                device=self._target,
            )
            model.register_buffer("_weight_stage_cache", stager.memory, persistent=False)
            for position, name in enumerate(staged):
                parent, _, child = name.rpartition(".")
                mlp = self._modules[name]
                if not isinstance(mlp, GatedMLP):
                    raise ModelLoadError(f"{name} is not a gated MLP and cannot be streamed")
                layer = StreamedGatedMLP(
                    mlp, stager, position, host_weights=self.store.host_views(name)
                )
                setattr(self._modules[parent], child, layer)
        pool = self._pool
        if pool is not None:
            blocks = [module for module in self._modules.values() if isinstance(module, MoEBlock)]
            for layer, block in enumerate(blocks):
                block.attach_paged_pool(pool, layer_id=layer)
            for name, buffer in (
                ("_expert_gate_up_cache", pool.gate_up),
                ("_expert_down_cache", pool.down),
                ("_expert_slot_table_cache", pool.slot_table),
            ):
                model.register_buffer(name, buffer, persistent=False)
            if pool.gate_up_scale is not None and pool.down_scale is not None:
                model.register_buffer(
                    "_expert_gate_up_scale_cache", pool.gate_up_scale, persistent=False
                )
                model.register_buffer("_expert_down_scale_cache", pool.down_scale, persistent=False)
        logger.info(
            "weights placed: %d bytes on %s with %d of staging, %d in host RAM, %d in the file",
            self._placement.device_bytes,
            self._target,
            staging.device_bytes,
            self._placement.host_bytes,
            self._placement.file_bytes,
        )


def _store_tensor_specs(
    modules: Mapping[str, nn.Module],
    parameters: Mapping[str, torch.Tensor],
    *,
    fp8_experts: bool,
) -> dict[str, torch.Tensor]:
    """Meta tensor specs passed to ``WeightStore`` (adds FP8 expert weight & scale layouts)."""
    specs: dict[str, torch.Tensor] = dict(parameters)
    if not fp8_experts:
        return specs
    for prefix, module in modules.items():
        if not isinstance(module, MoEBlock):
            continue
        num_e = module.experts.num_experts
        hidden = module.experts.hidden_size
        inner = module.experts.intermediate_size
        if hidden % 128 or inner % 128:
            continue
        gu_name = f"{prefix}.experts.gate_up_proj"
        dn_name = f"{prefix}.experts.down_proj"
        specs[gu_name] = torch.empty(
            (num_e * 2 * inner, hidden), dtype=torch.float8_e4m3fn, device="meta"
        )
        specs[dn_name] = torch.empty(
            (num_e * hidden, inner), dtype=torch.float8_e4m3fn, device="meta"
        )
        specs[f"{prefix}.experts.gate_up_scale"] = torch.empty(
            (num_e * (2 * inner // 128), hidden // 128), dtype=torch.float32, device="meta"
        )
        specs[f"{prefix}.experts.down_scale"] = torch.empty(
            (num_e * (hidden // 128), inner // 128), dtype=torch.float32, device="meta"
        )
    return specs


def _file_rows(
    model: CausalLM, name: str, parameter: torch.Tensor, bound: Mapping[str, TensorRef]
) -> tuple[FileRows, ...]:
    """Where the checkpoint stores the rows of ``name``: whole, or in the parts it is fused from."""
    if name.endswith((".experts.gate_up_scale", ".experts.down_scale")):
        weight_name = name.removesuffix("_scale") + "_proj"
        weight_parts = model.stored_parts(weight_name)
        if weight_parts:
            parts = tuple((f"{part}_scale", rows // 128) for part, rows in weight_parts)
        else:
            parts = ((f"{weight_name}_scale", int(parameter.shape[0])),)
    else:
        parts = model.stored_parts(name) or ((name, int(parameter.shape[0])),)
    ranges: list[FileRows] = []
    start = 0
    for part, rows in parts:
        ref = bound[part]
        actual_rows = int(ref.shape[0]) if name.endswith(".weight_scale") else rows
        ranges.append(
            FileRows(
                path=ref.path,
                offset=ref.offset,
                start=start,
                rows=actual_rows,
                row_bytes=ref.nbytes // actual_rows,
                dtype=cast("torch.dtype", ref.dtype.torch_dtype),
            )
        )
        start += actual_rows
    return tuple(ranges)
