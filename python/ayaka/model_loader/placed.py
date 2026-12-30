"""Give each weight of a model the memory its placement chose, before and after the load.

::

    PlacedWeights(...)    memory for what the device owns, for lookup tables in host RAM, and the
                          weight store and expert pool behind everything else
    _stream(...)          the checkpoint is copied straight to those owners, once
    install()             the layers read their weights through the staging buffers

:class:`ExpertSlabs` does the same for a paged pool that keeps every expert in host RAM.

Nothing here asks which model it is: the units say which parameters move together, and the
modules that own them are the shared ones. Format-polymorphic across FP32, BF16, FP16,
FP8 (block-128 & channel), INT4 (group sym/asym), MXFP4 (block-32), and NVFP4 (block-16).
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
from ayaka.memory.expert_format import (
    ExpertWeightFormat,
    compute_expert_slab_layout,
    expert_weight_format_from_quant,
)
from ayaka.memory.expert_pool import PagedExpertPool, alloc_pinned_slab, expert_slab_views
from ayaka.memory.packed_experts import PackedExpertCache, split_slots
from ayaka.memory.placement import StagingPlan, WeightAccess, WeightPlacement, WeightTier
from ayaka.memory.staging import BlockStager
from ayaka.memory.weight_store import FileRows, WeightStore
from ayaka.models._inkling_moe import InklingMoE

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from ayaka.models.base import CausalLM
    from ayaka.weights.quant import QuantFormat
    from ayaka.weights.tensor import TensorRef

__all__ = ["ExpertSlabs", "PlacedWeights"]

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


def _block_expert_quant(model: CausalLM, prefix: str) -> QuantFormat | None:
    plan = getattr(model, "quant_plan", None)
    if plan is not None:
        return cast("QuantFormat | None", plan.format_for(f"{prefix}.experts"))
    return model.quant_format


def _expert_format(
    model: CausalLM, modules: Mapping[str, nn.Module], parameters: Mapping[str, torch.Tensor]
) -> tuple[ExpertWeightFormat, int, int]:
    """The ``(format, group size, zero-point offset)`` that the experts of every layer share."""
    blocks = [prefix for prefix, module in modules.items() if isinstance(module, MoEBlock)]
    if not blocks:
        if any(isinstance(module, InklingMoE) for module in modules.values()):
            return expert_weight_format_from_quant(None, model.compute_dtype)
        return expert_weight_format_from_quant(model.quant_format, model.compute_dtype)
    resolved: set[tuple[ExpertWeightFormat, int, int]] = set()
    for prefix in blocks:
        q = _block_expert_quant(model, prefix)
        if q is None:
            param = parameters.get(f"{prefix}.experts.gate_up_proj")
            comp = param.dtype if param is not None else model.compute_dtype
            resolved.add(expert_weight_format_from_quant(None, comp))
        else:
            resolved.add(expert_weight_format_from_quant(q, model.compute_dtype))
    if len(resolved) != 1:
        raise UnsupportedFeatureError(
            "a shared PagedExpertPool requires experts of one format across MoE layers",
            context={
                "features": ("weight_placement",),
                "formats": [r[0].name for r in resolved],
            },
        )
    return next(iter(resolved))


class ExpertSlabs:
    """The experts of a model in host RAM, one slab per layer that the checkpoint fills directly.

    A paged pool copies an expert from a slab laid out like its slots. Building that slab here,
    before the load, means that no expert is read into a matrix first and copied into it later.
    The model must be on the meta device as far as its experts go. Until :meth:`install`, its
    ``weight_store`` takes their rows.

    Args:
        model: Its experts are unquantized or in block FP8, the formats a paged pool takes from
            host RAM.
        allocate: Makes the ``[experts, bytes]`` slab of a layer; page-locked by default.

    Raises:
        ModelLoadError: If the units of the model do not cover every expert.
    """

    def __init__(
        self,
        model: CausalLM,
        *,
        allocate: Callable[[int, int], torch.Tensor] = alloc_pinned_slab,
    ) -> None:
        modules = dict(cast("Iterable[tuple[str, nn.Module]]", model.named_modules()))
        parameters: dict[str, torch.Tensor] = dict(model.named_parameters())
        self._model = model
        self._blocks = [module for module in modules.values() if isinstance(module, MoEBlock)]
        self._format, _, _ = _expert_format(model, modules, parameters)
        units = tuple(unit for unit in model.weight_units() if unit.access is WeightAccess.ROUTED)
        if len(units) != sum(block.experts.num_experts for block in self._blocks):
            raise ModelLoadError("the weight units of the model do not cover all of its experts")
        placement = WeightPlacement(
            units=units,
            tiers=(WeightTier.HOST,) * len(units),
            staging=StagingPlan(),
            device_bytes=0,
            host_bytes=sum(unit.slab_bytes for unit in units),
            file_bytes=0,
        )
        specs = _store_tensor_specs(model, modules, parameters)
        self._store = WeightStore(placement, specs, allocate=allocate)
        model.weight_store = self._store

    def install(self) -> None:
        """Give each block its slab, and the model back its ordinary way to load a weight."""
        for layer, block in enumerate(self._blocks):
            experts = block.experts
            layout = compute_expert_slab_layout(
                experts.hidden_size,
                experts.intermediate_size,
                self._format,
                self._model.compute_dtype,
            )
            slab = self._store.layer_slab(WeightAccess.ROUTED, layer)
            shape = (experts.num_experts, layout.slab_bytes)
            if slab is None or tuple(slab.shape) != shape:
                raise ModelLoadError(
                    f"the experts of MoE layer {layer} do not fill a slab of {list(shape)} bytes",
                    context={"layer": layer},
                )
            gate_up, down, gate_up_scale, down_scale, _, _ = expert_slab_views(
                slab, experts.num_experts, layout
            )
            scales = (
                None if gate_up_scale is None or down_scale is None else (gate_up_scale, down_scale)
            )
            experts.apply_packed_slab(slab, (gate_up, down), scales)
        self._model.weight_store = None


class PlacedWeights:
    """A model on the meta device, and the memory of its weights as ``placement`` divides it.

    Args:
        model: Built on the meta device and checked against the checkpoint.
        placement: Planned from ``model.weight_units()``.
        bound: The checkpoint tensor behind each name of ``model.checkpoint_specs()``.
        target: The compute device.
        pin_host: Whether the units in host RAM are page-locked, so that a copy to the device
            neither waits nor goes through a second buffer.

    Raises:
        ModelLoadError: If the placement was planned for another model.
        UnsupportedFeatureError: If experts differ in size or format between layers.
    """

    def __init__(
        self,
        model: CausalLM,
        placement: WeightPlacement,
        bound: Mapping[str, TensorRef],
        target: torch.device,
        *,
        pin_host: bool = False,
    ) -> None:
        self._model = model
        self._placement = placement
        self._target = target
        self._modules = dict(cast("Iterable[tuple[str, nn.Module]]", model.named_modules()))
        parameters: dict[str, torch.Tensor] = dict(model.named_parameters())
        if tuple(placement.units) != model.weight_units():
            raise ModelLoadError("the weight placement was planned for another model")
        self._expert_format, self._expert_group_size, self._expert_zp_offset = _expert_format(
            model, self._modules, parameters
        )
        store_tensors = _store_tensor_specs(
            model,
            self._modules,
            parameters,
        )
        in_files = {
            part.parameter
            for access in (WeightAccess.BLOCK, WeightAccess.ROUTED)
            for unit, _ in placement.select(access, WeightTier.FILE)
            for part in unit.slices
        }
        files = {name: _file_rows(model, name, store_tensors[name], bound) for name in in_files}
        self.store = WeightStore(
            placement, store_tensors, files, allocate=alloc_pinned_slab if pin_host else None
        )
        self._allocate(parameters)
        self._pool = self._build_pool(parameters)
        self._inkling_cache = self._build_inkling_cache()
        model.weight_store = self.store

    def _allocate(self, parameters: Mapping[str, torch.Tensor]) -> None:
        """Memory for every parameter that is not in the store, and for the buffers."""
        del parameters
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
        if not blocks:
            return None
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
        pool_dtype = (
            cast("torch.dtype", self._model.compute_dtype.torch_dtype)
            if not self._expert_format.is_float
            else parameters[units[0][0].slices[0].parameter].dtype
        )
        pool = PagedExpertPool(
            slots=len(owned) + staging.routed_slots,
            num_layers=len(blocks),
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=inner,
            dtype=pool_dtype,
            device=self._target,
            use_pure_cache=False,
            contiguous=True,
            weight_format=self._expert_format,
            group_size=self._expert_group_size or None,
            zp_offset=self._expert_zp_offset,
        )
        for key, memory in pool.attach_source(_StoredExperts(self.store, names), owned).items():
            self.store.claim(names[key], memory)
        return pool

    def _build_inkling_cache(self) -> PackedExpertCache | None:
        """Build a 3-tier ``PackedExpertCache`` (owned DEVICE + HOST + FILE) for Inkling 2."""
        staging = self._placement.staging
        if not staging.routed_slots:
            return None
        inkling_blocks = [
            module for module in self._modules.values() if isinstance(module, InklingMoE)
        ]
        if not inkling_blocks:
            return None
        sizes: dict[int, int] = {}
        for moe in inkling_blocks:
            size = moe.experts.expert_bytes()
            sizes[size] = sizes.get(size, 0) + 1
        schedule = getattr(self._model, "schedule", None)
        layer_order = (
            [int(run.layer_id) for run in schedule]
            if schedule is not None
            else [int(moe.experts.layer_id) for moe in inkling_blocks]
        )
        cache = PackedExpertCache(
            split_slots(staging.routed_slots, sizes), self._target, layer_order=layer_order
        )
        units = self._placement.select(WeightAccess.ROUTED)
        names = {(unit.layer, unit.index): unit.name for unit, _ in units}
        owned = [
            ((unit.layer, unit.index), unit.slab_bytes)
            for unit, tier in units
            if tier is WeightTier.DEVICE
        ]
        for key, memory in cache.attach_store(self.store, names, owned).items():
            self.store.claim(names[key], memory)
        return cache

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
            if pool.gate_up_zp is not None and pool.down_zp is not None:
                model.register_buffer("_expert_gate_up_zp_cache", pool.gate_up_zp, persistent=False)
                model.register_buffer("_expert_down_zp_cache", pool.down_zp, persistent=False)
        inkling_cache = self._inkling_cache
        if inkling_cache is not None:
            for module in self._modules.values():
                if isinstance(module, InklingMoE):
                    module.experts.attach_cache(inkling_cache)
            inkling_cache.register_on(model)
        logger.info(
            "weights placed (%s): %d bytes on %s (%d staging, %d host RAM, %d file)",
            self._expert_format.name,
            self._placement.device_bytes,
            self._target,
            staging.device_bytes,
            self._placement.host_bytes,
            self._placement.file_bytes,
        )


def _store_tensor_specs(
    model: CausalLM,
    modules: Mapping[str, nn.Module],
    parameters: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Meta tensor specs for ``WeightStore`` (adds quantized expert weight/scale/zp layouts)."""
    specs: dict[str, torch.Tensor] = dict(parameters)
    comp_torch = cast("torch.dtype", model.compute_dtype.torch_dtype)
    for prefix, module in modules.items():
        if not isinstance(module, MoEBlock):
            continue
        q = _block_expert_quant(model, prefix)
        if q is None:
            continue
        wfmt, group_size, _ = expert_weight_format_from_quant(q, model.compute_dtype)
        if wfmt.is_float:
            continue
        num_e = module.experts.num_experts
        hidden = module.experts.hidden_size
        inner = module.experts.intermediate_size
        gu_name = f"{prefix}.experts.gate_up_proj"
        dn_name = f"{prefix}.experts.down_proj"
        gus_name = f"{prefix}.experts.gate_up_scale"
        dns_name = f"{prefix}.experts.down_scale"
        if wfmt is ExpertWeightFormat.FP8_BLOCK128:
            if hidden % 128 or inner % 128:
                continue
            specs[gu_name] = torch.empty(
                (num_e * 2 * inner, hidden), dtype=torch.float8_e4m3fn, device="meta"
            )
            specs[dn_name] = torch.empty(
                (num_e * hidden, inner), dtype=torch.float8_e4m3fn, device="meta"
            )
            specs[gus_name] = torch.empty(
                (num_e * (2 * inner // 128), hidden // 128), dtype=torch.float32, device="meta"
            )
            specs[dns_name] = torch.empty(
                (num_e * (hidden // 128), inner // 128), dtype=torch.float32, device="meta"
            )
        elif wfmt is ExpertWeightFormat.FP8_CHANNEL:
            if hidden % 16 or inner % 16:
                continue
            specs[gu_name] = torch.empty(
                (num_e * 2 * inner, hidden), dtype=torch.float8_e4m3fn, device="meta"
            )
            specs[dn_name] = torch.empty(
                (num_e * hidden, inner), dtype=torch.float8_e4m3fn, device="meta"
            )
            specs[gus_name] = torch.empty(
                (num_e * 2 * inner, 1), dtype=torch.float32, device="meta"
            )
            specs[dns_name] = torch.empty((num_e * hidden, 1), dtype=torch.float32, device="meta")
        elif wfmt in (ExpertWeightFormat.INT4_G128_SYM, ExpertWeightFormat.INT4_G128_ASYM):
            if group_size <= 0 or group_size % 32 or hidden % group_size or inner % group_size:
                continue
            specs[gu_name] = torch.empty(
                (num_e * 2 * inner, hidden // 8), dtype=torch.int32, device="meta"
            )
            specs[dn_name] = torch.empty(
                (num_e * hidden, inner // 8), dtype=torch.int32, device="meta"
            )
            specs[gus_name] = torch.empty(
                (num_e * 2 * inner, hidden // group_size), dtype=comp_torch, device="meta"
            )
            specs[dns_name] = torch.empty(
                (num_e * hidden, inner // group_size), dtype=comp_torch, device="meta"
            )
            if wfmt is ExpertWeightFormat.INT4_G128_ASYM:
                specs[f"{prefix}.experts.gate_up_zp"] = torch.empty(
                    (num_e * 2 * inner, hidden // group_size), dtype=torch.uint8, device="meta"
                )
                specs[f"{prefix}.experts.down_zp"] = torch.empty(
                    (num_e * hidden, inner // group_size), dtype=torch.uint8, device="meta"
                )
        elif wfmt is ExpertWeightFormat.MXFP4_BLK32:
            if hidden % 32 or inner % 32:
                continue
            specs[gu_name] = torch.empty(
                (num_e * 2 * inner, hidden // 2), dtype=torch.uint8, device="meta"
            )
            specs[dn_name] = torch.empty(
                (num_e * hidden, inner // 2), dtype=torch.uint8, device="meta"
            )
            specs[gus_name] = torch.empty(
                (num_e * 2 * inner, hidden // 32), dtype=torch.uint8, device="meta"
            )
            specs[dns_name] = torch.empty(
                (num_e * hidden, inner // 32), dtype=torch.uint8, device="meta"
            )
        elif wfmt is ExpertWeightFormat.NVFP4_BLK16:
            if hidden % 32 or inner % 32:
                continue
            specs[gu_name] = torch.empty(
                (num_e * 2 * inner, hidden // 2), dtype=torch.uint8, device="meta"
            )
            specs[dn_name] = torch.empty(
                (num_e * hidden, inner // 2), dtype=torch.uint8, device="meta"
            )
            specs[gus_name] = torch.empty(
                (num_e * 2 * inner, hidden // 16), dtype=torch.uint8, device="meta"
            )
            specs[dns_name] = torch.empty(
                (num_e * hidden, inner // 16), dtype=torch.uint8, device="meta"
            )
    return specs


def _file_rows(
    model: CausalLM, name: str, parameter: torch.Tensor, bound: Mapping[str, TensorRef]
) -> tuple[FileRows, ...]:
    """Where the checkpoint stores the rows of ``name``: whole, or in the parts it is fused from."""
    if name.endswith((".experts.gate_up_scale", ".experts.down_scale")):
        weight_name = name.removesuffix("_scale") + "_proj"
        weight_parts = model.stored_parts(weight_name)
        quant = model.quant_format
        is_block128 = quant is not None and quant.block == (128, 128)
        if weight_parts:
            parts = tuple(
                (f"{part}_scale", rows // 128 if is_block128 else rows)
                for part, rows in weight_parts
            )
        else:
            parts = ((f"{weight_name}_scale", int(parameter.shape[0])),)
    elif name.endswith((".experts.gate_up_zp", ".experts.down_zp")):
        weight_name = name.removesuffix("_zp") + "_proj"
        weight_parts = model.stored_parts(weight_name)
        if weight_parts:
            parts = tuple((f"{part}_zero_point", rows) for part, rows in weight_parts)
        else:
            parts = ((f"{weight_name}_zero_point", int(parameter.shape[0])),)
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
