"""Where every tensor of an ``AYPK01`` pack goes in a model, before and after it has memory there.

::

    find_pack_targets    looks at the model and at the table of the file, and changes neither
    bind_pack_targets    maps what stays in the file and gives the rest its memory
    PackCopy.write       takes the rows that were read

The first step raises for everything in the file that does not fit the model. A pack that is refused
there leaves the model as it was. Whoever reads the file needs only the entries and ``write``.
"""

from __future__ import annotations

import ctypes
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import torch

from ayaka.core.errors import ModelLoadError
from ayaka.layers.ffn.moe import MoEBlock
from ayaka.memory.expert_format import ExpertWeightFormat
from ayaka.memory.expert_pool import alloc_pinned_slab, expert_slab_views
from ayaka.memory.placement import WeightAccess
from ayaka.model_loader.aypk_builder import (
    PACKED_BUFFERS,
    expands_experts,
    model_moe_slab_specs,
    validate_expert_slab_spec,
    validate_packed_int4_spec,
)
from ayaka.model_loader.stream import stored_view
from ayaka.utils.dtypes import DType
from ayaka.weights.aypk import AYPK_LAYOUT_EXPERT_SLAB, AYPK_LAYOUT_PACKED_INT4

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Sequence
    from pathlib import Path

    from ayaka.configs.host_memory import WeightResidencyMode
    from ayaka.layers.ffn.moe import StackedExperts
    from ayaka.memory.expert_format import ExpertSlabLayout
    from ayaka.memory.weight_store import WeightStore
    from ayaka.model_loader.aypk_builder import MoeSlabInfo
    from ayaka.models.base import CausalLM
    from ayaka.weights.aypk import AypkFile, AypkTensorEntry

__all__ = [
    "BoundPack",
    "PackCopy",
    "PackPlace",
    "PackTarget",
    "bind_pack_targets",
    "find_pack_targets",
]

_UNWRITABLE: Final = "The given buffer is not writable"

#: ``tensor``: the parameter or buffer of that name. ``store``: the rows of the model's
#: ``WeightStore``. ``slab``: the experts of a layer in host RAM. ``matrices``: experts that have
#: parameters of their own. ``mapped``, ``mapped_slab``: nothing is copied, the file is the memory.
type PackPlace = Literal["tensor", "store", "slab", "matrices", "mapped", "mapped_slab"]


@dataclass(frozen=True, slots=True)
class PackTarget:
    """What one entry of the file is for. ``tensor`` or ``experts`` may not have memory yet."""

    entry: AypkTensorEntry
    place: PackPlace
    tensor: torch.Tensor | None = None
    experts: StackedExperts | None = None
    slab: MoeSlabInfo | None = None


class PackCopy:
    """Takes the rows of one entry to ``tensor``, in any order and from several threads."""

    def __init__(self, entry: AypkTensorEntry, tensor: torch.Tensor) -> None:
        self.entry = entry
        self._tensor = tensor
        self._dtype = cast("torch.dtype", entry.dtype.torch_dtype)

    @property
    def on_device(self) -> bool:
        """Whether the rows leave host RAM, so that reading them into page-locked memory helps."""
        return self._tensor.is_cuda

    def write(self, first: int, memory: torch.Tensor) -> None:
        """Copy whole rows, from row ``first``, out of ``memory``, a ``uint8`` vector in RAM."""
        entry, target = self.entry, self._tensor
        if not entry.shape:
            rows, piece = target, stored_view(memory, self._dtype, ())
        else:
            row_bytes = entry.nbytes // entry.shape[0]
            count = memory.numel() // row_bytes
            rows = target[first : first + count]
            piece = stored_view(memory, self._dtype, (count, *entry.shape[1:]))
        if target.device.type == "cpu" and target.dtype == self._dtype and target.is_contiguous():
            ctypes.memmove(rows.data_ptr(), piece.data_ptr(), memory.numel())
        else:
            rows.copy_(piece)

    def finish(self) -> None:
        """Called once every row was written and the checksum holds.

        Raises:
            ModelLoadError: If the rows cannot be weights.
        """


class _StoreCopy(PackCopy):
    def __init__(self, entry: AypkTensorEntry, store: WeightStore) -> None:
        super().__init__(entry, torch.empty(0))
        self._store = store

    def write(self, first: int, memory: torch.Tensor) -> None:
        self._store.write_raw_rows(self.entry.name, first, memory, 0, memory.numel(), self._dtype)


class _ExpertCopy(PackCopy):
    """Slab rows into the matrices of experts that are not offloaded, or not in the slab's dtype."""

    def __init__(
        self,
        entry: AypkTensorEntry,
        experts: StackedExperts,
        layout: ExpertSlabLayout,
        *,
        path: Path | None = None,
    ) -> None:
        super().__init__(entry, experts.gate_up_proj)
        self._matrices = experts.stacked()
        self._layout = layout
        self._path = path
        self._has_gu_scales = layout.gate_up_scale_at < 0
        self._has_down_scales = layout.down_scale_at < 0

    def write(self, first: int, memory: torch.Tensor) -> None:
        count = memory.numel() // self._layout.slab_bytes
        # Check scales on CPU before transferring to device to avoid per-chunk GPU syncs.
        if not (self._has_gu_scales and self._has_down_scales):
            cpu_rows = memory.clone() if memory.storage_offset() else memory
            _, _, cpu_gu_s, cpu_dn_s, _, _ = expert_slab_views(cpu_rows, count, self._layout)
            if not self._has_gu_scales and cpu_gu_s is not None and bool(cpu_gu_s.any()):
                self._has_gu_scales = True
            if not self._has_down_scales and cpu_dn_s is not None and bool(cpu_dn_s.any()):
                self._has_down_scales = True
        # The views below count from the start of a storage, so the rows need one of their own.
        rows = memory.to(self._tensor.device, copy=True)
        gate_up, down, gate_up_scale, down_scale, _, _ = expert_slab_views(
            rows, count, self._layout
        )
        for matrix, part, scale in zip(
            self._matrices, (gate_up, down), (gate_up_scale, down_scale), strict=True
        ):
            if scale is not None:
                if self._layout.format is not ExpertWeightFormat.FP8_BLOCK128:
                    raise ModelLoadError(
                        f"unsupported quantized expert slab format {self._layout.format.name} "
                        f"for resident experts in {self.entry.name}",
                        context={"parameter": self.entry.name},
                    )
                r, c = part.shape[1], part.shape[2]
                expanded = part.to(torch.float32).view(count, r // 128, 128, c // 128, 128)
                expanded.mul_(scale[:, :, None, :, None])
                part = expanded.view(count, r, c)
            matrix[first : first + count].copy_(part)

    def finish(self) -> None:
        if not (self._has_gu_scales and self._has_down_scales):
            prefix = f"{self._path}: " if self._path is not None else ""
            context: dict[str, object] = {"parameter": self.entry.name}
            if self._path is not None:
                context["path"] = str(self._path)
            raise ModelLoadError(
                f"{prefix}every scale of {self.entry.name} is zero; the file was written wrong",
                context=context,
            )


@dataclass(slots=True)
class BoundPack:
    """What is left to read, and what the mapping of the file holds."""

    copies: list[PackCopy] = field(default_factory=list[PackCopy])
    mapped: list[AypkTensorEntry] = field(default_factory=list["AypkTensorEntry"])
    #: ``(MoE layer, offset in the file, bytes of an expert)`` of every mapped slab.
    slab_regions: list[tuple[int, int, int]] = field(default_factory=list[tuple[int, int, int]])


def _find_slabs(model: CausalLM, aypk: AypkFile) -> dict[str, tuple[MoeSlabInfo, StackedExperts]]:
    """The expert slab of every MoE layer, or nothing if the file stores experts as matrices."""
    infos = model_moe_slab_specs(model)
    entries = {
        entry.name: entry
        for entry in aypk.tensors.values()
        if entry.layout == AYPK_LAYOUT_EXPERT_SLAB
    }
    if not any(info.slab_name in entries for info in infos):
        return {}
    validate_expert_slab_spec(aypk.path, aypk.metadata, infos[0].layout)
    blocks = [module for module in model.modules() if isinstance(module, MoEBlock)]
    for info in infos:
        entry = entries.get(info.slab_name)
        if entry is None:
            raise ModelLoadError(
                f"{aypk.path}: missing AYPK_LAYOUT_EXPERT_SLAB entry {info.slab_name!r}",
                context={"path": str(aypk.path), "parameter": info.slab_name},
            )
        shape = (info.num_experts, info.layout.slab_bytes)
        if entry.shape != shape or entry.dtype is not DType.UINT8:
            raise ModelLoadError(
                f"{aypk.path}: {info.slab_name} has shape {list(entry.shape)} "
                f"{entry.dtype.label}, expected {list(shape)} uint8",
                context={"path": str(aypk.path), "parameter": info.slab_name},
            )
    return {info.slab_name: (info, blocks[info.layer_idx].experts) for info in infos}


def find_pack_targets(
    model: CausalLM,
    aypk: AypkFile,
    *,
    zero_copy: Collection[str] = (),
    weight_residency: WeightResidencyMode = "auto",
) -> list[PackTarget]:
    """Decide for every entry the model has a use for where it goes, in the order of the file.

    Args:
        model: Built and materialised, or with placeholders for what is to be mapped.
        aypk: The file. Only its table is used.
        zero_copy: Parameters in host RAM that may be views of the mapped file.
        weight_residency: Whether expert slabs are mapped or copied.

    Raises:
        ModelLoadError: If the file lacks something the model needs, or stores it in another
            shape, layout or quantization.
    """
    if any(entry.layout == AYPK_LAYOUT_PACKED_INT4 for entry in aypk.tensors.values()):
        validate_packed_int4_spec(aypk.path, aypk.metadata, model)
    tensors: dict[str, torch.Tensor] = dict(model.named_parameters())
    # The scales of 8-bit experts are buffers. Without them the weights would load and be wrong.
    tensors |= {name: b for name, b in model.named_buffers() if name.endswith(PACKED_BUFFERS)}
    store = model.weight_store
    in_store = frozenset[str]() if store is None else store.parameters
    slabs = _find_slabs(model, aypk)
    in_slabs = {name for info, _ in slabs.values() for name in info.owned_names}

    missing = sorted((tensors.keys() | in_store) - in_slabs - aypk.tensors.keys())
    if missing:
        raise ModelLoadError(
            f"{aypk.path}: missing {len(missing)} parameter(s): {missing[:8]}",
            context={"missing": missing},
        )

    def slab_place(info: MoeSlabInfo, experts: StackedExperts) -> PackPlace:
        # A slab is host RAM in the format of the pack. Experts that are not offloaded live on the
        # device, and those of a CPU model can use a slab only if it is in the compute dtype.
        in_ram = experts.gate_up_proj.device.type in ("cpu", "meta")
        if store is None and (not in_ram or expands_experts(experts, info.layout)):
            return "matrices"
        if weight_residency == "auto":
            may_map = not info.owned_names.isdisjoint(zero_copy) and not experts.page_lock
        else:
            may_map = weight_residency in ("mmap", "prefetch")
        return "mapped_slab" if may_map else "slab"

    targets: list[PackTarget] = []
    for entry in sorted(aypk.tensors.values(), key=lambda entry: entry.offset):
        if entry.name in slabs:
            info, experts = slabs[entry.name]
            place = slab_place(info, experts)
            targets.append(PackTarget(entry, place, experts=experts, slab=info))
            continue
        if entry.name in in_slabs:
            continue
        if entry.name in in_store:  # the store knows the shape and where the rows go
            if entry.nbytes:
                targets.append(PackTarget(entry, "store"))
            continue
        tensor = tensors.get(entry.name)
        if tensor is None:
            continue
        if tuple(tensor.shape) != entry.shape:
            raise ModelLoadError(
                f"{aypk.path}: {entry.name} shape {list(entry.shape)} disagrees with "
                f"expected {list(tensor.shape)}",
                context={"parameter": entry.name},
            )
        if entry.nbytes == 0:
            continue
        maps = (
            isinstance(tensor, torch.nn.Parameter)
            and entry.name in zero_copy
            and tensor.device.type == "cpu"
            and not tensor.is_pinned()
            and tensor.dtype == entry.dtype.torch_dtype
        )
        targets.append(PackTarget(entry, "mapped" if maps else "tensor", tensor=tensor))
    return targets


def _replace_parameter(
    model: torch.nn.Module, name: str, tensor: torch.Tensor
) -> torch.nn.Parameter:
    owner, _, local = name.rpartition(".")
    parameter = torch.nn.Parameter(tensor, requires_grad=False)
    model.get_submodule(owner).register_parameter(local, parameter)
    return parameter


def _with_memory(module: torch.nn.Module, name: str, tensor: torch.Tensor) -> torch.Tensor:
    """``tensor``, or the parameter that replaces it if it was a placeholder for mapped weights."""
    if tensor.untyped_storage().nbytes() >= tensor.nbytes:
        return tensor
    memory = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
    return _replace_parameter(module, name, memory)


def _use_slab(experts: StackedExperts, slab: torch.Tensor, info: MoeSlabInfo) -> None:
    gate_up, down, gate_up_scale, down_scale, _, _ = expert_slab_views(
        slab, info.num_experts, info.layout
    )
    scales = None
    if gate_up_scale is not None and down_scale is not None:
        scales = (gate_up_scale, down_scale)
    experts.apply_packed_slab(slab, (gate_up, down), scales)


def bind_pack_targets(
    model: CausalLM,
    aypk: AypkFile,
    targets: Sequence[PackTarget],
    *,
    weight_residency: WeightResidencyMode = "auto",
) -> BoundPack:
    """Give every target its memory: a view of the mapped file, or a place for rows to be read.

    The model is not usable until every :class:`PackCopy` was written. ``aypk`` is mapped if any
    target stays in the file, and the mapping must then outlive the model.
    """
    bound = BoundPack()
    store = model.weight_store

    # Validate upfront before mutating any model parameters or slabs.
    if store is not None:
        for target in targets:
            if (
                target.place == "slab"
                and target.slab is not None
                and store.layer_slab(WeightAccess.ROUTED, target.slab.layer_idx) is None
            ):
                raise ModelLoadError(
                    f"{aypk.path}: WeightStore has no slab for MoE layer {target.slab.layer_idx}"
                )
    if any(target.place in ("mapped", "mapped_slab") for target in targets):
        aypk.map(random=weight_residency != "prefetch")

    def mapped(entry: AypkTensorEntry) -> torch.Tensor:
        bound.mapped.append(entry)
        view = torch.frombuffer(
            aypk.read(entry.name), dtype=cast("torch.dtype", entry.dtype.torch_dtype)
        )
        return view.reshape(entry.shape)

    def slab_copy(entry: AypkTensorEntry, experts: StackedExperts, info: MoeSlabInfo) -> PackCopy:
        if store is None:
            slab = alloc_pinned_slab(info.num_experts, info.layout.slab_bytes)
            _use_slab(experts, slab, info)
            return PackCopy(entry, slab)
        own = store.layer_slab(WeightAccess.ROUTED, info.layer_idx)
        if own is None:
            raise ModelLoadError(
                f"{aypk.path}: WeightStore has no slab for MoE layer {info.layer_idx}"
            )
        return PackCopy(entry, own)

    with torch.no_grad(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_UNWRITABLE, category=UserWarning)
        for target in targets:
            entry, tensor, experts, info = (
                target.entry,
                target.tensor,
                target.experts,
                target.slab,
            )
            if target.place == "store":
                bound.copies.append(_StoreCopy(entry, cast("WeightStore", store)))
            elif tensor is not None:
                if target.place == "mapped":
                    _replace_parameter(model, entry.name, mapped(entry))
                else:
                    bound.copies.append(PackCopy(entry, _with_memory(model, entry.name, tensor)))
            elif experts is not None and info is not None:
                if target.place == "mapped_slab":
                    _use_slab(experts, mapped(entry), info)
                    bound.slab_regions.append(
                        (info.layer_idx, entry.offset, info.layout.slab_bytes)
                    )
                elif target.place == "slab":
                    bound.copies.append(slab_copy(entry, experts, info))
                else:
                    parameters = cast(
                        "Iterable[tuple[str, Any]]", list(experts.named_parameters(recurse=False))
                    )
                    for name, matrix in parameters:
                        _with_memory(experts, name, matrix)
                    bound.copies.append(_ExpertCopy(entry, experts, info.layout, path=aypk.path))
    return bound
