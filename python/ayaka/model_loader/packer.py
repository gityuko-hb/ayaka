"""Offline-once checkpoint packer and zero-copy ``AYPK01`` fast loader."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import time
import warnings
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import torch

from ayaka.configs.device import DeviceConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.core.errors import ModelLoadError
from ayaka.memory.expert_pool import expert_slab_views
from ayaka.model_loader.aypk_builder import expands_experts
from ayaka.model_loader.stream import for_each_with_buffer, read_bytes, stored_view
from ayaka.utils.dtypes import DType
from ayaka.utils.mmap_utils import MmapLease, advise_normal, advise_willneed
from ayaka.utils.shard_file import ShardFile
from ayaka.weights.aypk import (
    AYPK_LAYOUT_EXPERT_SLAB,
    AYPK_LAYOUT_PACKED_INT4,
    AYPK_LAYOUT_RHT_LUT3,
    AYPK_LAYOUT_ROW_MAJOR,
    AYPK_LAYOUT_STACKED_3D,
    AypkFile,
    compute_source_fingerprint,
    packed_cache_directory,
    write_aypk,
)
from ayaka.weights.stripes import STRIPE_BYTES

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable

    from ayaka.configs.host_memory import WeightResidencyMode
    from ayaka.configs.model_source import DirectIoMode, PackVerifyMode
    from ayaka.layers.ffn.moe import StackedExperts
    from ayaka.memory.expert_format import ExpertSlabLayout
    from ayaka.memory.weight_store import WeightStore
    from ayaka.models.base import CausalLM
    from ayaka.weights.aypk import AypkPayload, AypkTensorEntry
    from ayaka.weights.quant import QuantFormat

__all__ = [
    "PACK_QUANT_MODES",
    "PackQuantMode",
    "PackReport",
    "aypk_cache_path",
    "load_model_from_aypk",
    "pack_checkpoint",
    "pack_loaded_model",
    "pack_quant_tag",
]

type PackQuantMode = Literal["none", "rht-lut3"]
PACK_QUANT_MODES: Final[tuple[PackQuantMode, ...]] = ("none", "rht-lut3")
#: Name endings of the buffers that hold checkpoint data; every other buffer is computed.
_PACKED_BUFFERS: Final = ("_scale", "lut3_codebook")

logger = logging.getLogger(__name__)
_UNWRITABLE: Final = "The given buffer is not writable"

_TORCH_TO_DTYPE: Final[dict[torch.dtype, DType]] = {
    torch.float64: DType.FP64,
    torch.float32: DType.FP32,
    torch.float16: DType.FP16,
    torch.bfloat16: DType.BF16,
    torch.float8_e4m3fn: DType.FP8_E4M3,
    torch.float8_e5m2: DType.FP8_E5M2,
    torch.int64: DType.INT64,
    torch.int32: DType.INT32,
    torch.int8: DType.INT8,
    torch.uint8: DType.UINT8,
    torch.bool: DType.BOOL,
}


@dataclass(frozen=True, slots=True)
class PackReport:
    """Summary returned by :func:`pack_checkpoint`."""

    source_dir: Path
    output_path: Path
    source_sha256_hex: str
    tensor_count: int
    total_bytes: int
    elapsed_seconds: float
    quant_mode: PackQuantMode


def aypk_cache_path(
    directory: Path,
    *,
    compute_dtype: DType,
    quant_tag: str = "none",
    cache_dir: Path | None = None,
) -> tuple[Path, bytes]:
    """Deterministic local cache path and 32-byte source SHA-256 for ``directory``."""
    sha = compute_source_fingerprint(
        directory, compute_dtype=compute_dtype.label, quant_tag=quant_tag
    )
    folder = cache_dir or packed_cache_directory()
    return folder / f"{sha.hex()[:24]}.ayaka", sha


def pack_quant_tag(quant: QuantFormat | None, *, offload_experts: bool) -> str:
    """The part of the cache key that says how the weights of a quantized checkpoint are held.

    Paged experts stay in the checkpoint's 8 bits and resident ones are expanded, so the two do not
    share a file. ``ayaka pack`` and the loader must both take the tag from here.
    """
    if quant is None:
        return "none"
    return f"{quant.producer}:{quant.name}:offload={int(offload_experts)}"


def _tensor_entry(
    name: str, tensor: torch.Tensor, layout: int, *, stacked: bool = False
) -> tuple[str, DType, tuple[int, ...], int, AypkPayload]:
    """One entry of the packed file; its bytes are read only when the writer asks for them.

    ``stacked`` says that ``tensor`` is ``[experts, rows, columns]`` of a matrix stored by rows.
    """
    dtype = _TORCH_TO_DTYPE.get(tensor.dtype)
    if dtype is None:
        raise ModelLoadError(f"cannot pack tensor of unsupported dtype {tensor.dtype}")

    def payload() -> memoryview:
        host = tensor.detach().cpu().contiguous()
        if host.numel() == 0:
            return memoryview(b"")
        # A view of the tensor's own memory, flat: nothing is copied for a tensor on the CPU.
        return memoryview(host.reshape(-1).view(torch.uint8).numpy())

    shape = tuple(int(d) for d in tensor.shape)
    if stacked:
        shape = (shape[0] * shape[1], *shape[2:])
    return name, dtype, shape, layout, payload


def _slab_tensors(model: CausalLM) -> dict[str, torch.Tensor]:
    """The experts that live in a slab, by parameter and buffer name, each as the matrix it was.

    Their parameters are empty. These are strided views of the slab: nothing is copied here.
    """
    from ayaka.layers.ffn.moe import MoEBlock

    found: dict[str, torch.Tensor] = {}
    for prefix, module in cast("Iterable[tuple[str, torch.nn.Module]]", model.named_modules()):
        if not isinstance(module, MoEBlock) or module.experts.host_slab is None:
            continue
        gate_up, down = module.experts.stacked()
        found[f"{prefix}.experts.gate_up_proj"] = gate_up
        found[f"{prefix}.experts.down_proj"] = down
        if module.experts.packed_scales is not None:
            gate_up_scale, down_scale = module.experts.packed_scales
            found[f"{prefix}.experts.gate_up_scale"] = gate_up_scale
            found[f"{prefix}.experts.down_scale"] = down_scale
    return found


def pack_loaded_model(
    model: CausalLM,
    *,
    source_dir: Path,
    output_path: Path,
    source_sha256: bytes,
    quant_mode: PackQuantMode = "none",
    fsync: bool = True,
) -> PackReport:
    """Serialize a loaded ``CausalLM``'s parameters & persistent buffers into ``AYPK01``."""
    started = time.monotonic()
    seen_storage: set[int] = set()
    entries: list[tuple[str, DType, tuple[int, ...], int, AypkPayload]] = []

    in_slabs = _slab_tensors(model)
    for name, tensor in in_slabs.items():
        layout = AYPK_LAYOUT_ROW_MAJOR if name.endswith("_scale") else AYPK_LAYOUT_STACKED_3D
        entries.append(_tensor_entry(name, tensor, layout, stacked=True))
    for name, param in model.named_parameters():
        if name in in_slabs:
            continue
        # Preserve tied weights once under their canonical first name.
        if id(param) in seen_storage:
            continue
        seen_storage.add(id(param))
        layout = (
            AYPK_LAYOUT_RHT_LUT3
            if quant_mode == "rht-lut3" and ".mlp.experts." in name and param.dtype == torch.int32
            else (AYPK_LAYOUT_STACKED_3D if ".mlp.experts." in name else AYPK_LAYOUT_ROW_MAJOR)
        )
        entries.append(_tensor_entry(name, param, layout))

    # Also persist non-ephemeral scale / codebook buffers (e.g. FP8 or LUT3 expert scales).
    for name, buf in model.named_buffers():
        if not name.endswith(_PACKED_BUFFERS) or name in in_slabs or id(buf) in seen_storage:
            continue
        seen_storage.add(id(buf))
        entries.append(_tensor_entry(name, buf, AYPK_LAYOUT_ROW_MAJOR))

    total_bytes = write_aypk(
        output_path,
        entries,
        source_sha256=source_sha256,
        metadata={
            "architecture": model.config.architecture,
            "compute_dtype": model.compute_dtype.label,
            "quant_mode": quant_mode,
        },
        fsync=fsync,
        compute_crc=True,
    )
    elapsed = time.monotonic() - started
    logger.info(
        "packed %s -> %s (%d tensors, %d bytes) in %.2fs",
        source_dir,
        output_path,
        len(entries),
        total_bytes,
        elapsed,
    )
    return PackReport(
        source_dir=source_dir,
        output_path=output_path,
        source_sha256_hex=source_sha256.hex(),
        tensor_count=len(entries),
        total_bytes=total_bytes,
        elapsed_seconds=elapsed,
        quant_mode=quant_mode,
    )


def pack_checkpoint(
    source_dir: str | Path,
    output_path: str | Path | None = None,
    *,
    compute_dtype: DType = DType.BF16,
    quant_mode: PackQuantMode = "none",
    fsync: bool = True,
    offload_experts: bool | None = None,
    expert_slab: bool = True,
) -> PackReport:
    """Pack a safetensors checkpoint into an ``AYPK01`` file.

    When ``quant_mode == "none"``, streams directly from the ``meta`` model via
    :func:`~ayaka.model_loader.aypk_builder.start_aypk_build` (bounded temp RAM <= 2 GiB, emitting
    ``AYPK_LAYOUT_EXPERT_SLAB = 5`` when ``expert_slab=True``).
    """
    from ayaka.model_loader.loader import load_model, stored_quant_format

    src_path = Path(source_dir)
    quant, is_moe = stored_quant_format(src_path)
    if offload_experts is None:
        offload_experts = is_moe and quant is not None and quant.producer == "fp8"
    if quant_mode not in PACK_QUANT_MODES:
        raise ValueError(f"quant_mode must be one of {list(PACK_QUANT_MODES)}, got {quant_mode!r}")

    if quant_mode == "none":
        from ayaka.model_loader.aypk_builder import start_aypk_build

        return start_aypk_build(
            src_path,
            output_path,
            compute_dtype=compute_dtype,
            fsync=fsync,
            expert_slab=expert_slab,
            offload_experts=offload_experts,
        ).wait()

    model = load_model(
        ModelSourceConfig(str(src_path), offline=True, pack_cache="off"),
        DeviceConfig(device="cpu", dtype=compute_dtype),
        offload_experts_to_cpu=offload_experts,
    )
    if quant_mode == "rht-lut3":
        from ayaka.layers.ffn.moe import MoEBlock, StackedExperts
        from ayaka.weights.quant import QuantFormat

        if not hasattr(StackedExperts, "quantize_to_lut3"):
            raise ModelLoadError(
                "quant_mode='rht-lut3' requires RHT-LUT3 MoE quantization support",
                context={"quant_mode": quant_mode},
            )
        recipe_ctor: Any = QuantFormat
        recipe = recipe_ctor(
            producer="lut3",
            weight_dtype=DType.INT3,
            scale_layout="group",
            block=None,
            scale_name="weight_scale",
            group_size=128,
            weight_name="weight",
            zero_point_name="weight_zero_point",
            symmetric=True,
            packing="lut3",
            rht_block_size=128,
        )
        for mod in model.modules():
            if isinstance(mod, MoEBlock):
                cast("Any", mod.experts).quantize_to_lut3(recipe, refine_iters=2)

    default_path, sha = aypk_cache_path(src_path, compute_dtype=compute_dtype, quant_tag=quant_mode)
    dest = Path(output_path) if output_path is not None else default_path
    return pack_loaded_model(
        model,
        source_dir=src_path,
        output_path=dest,
        source_sha256=sha,
        quant_mode=quant_mode,
        fsync=fsync,
    )


def _set_parameter_by_name(model: torch.nn.Module, qualname: str, tensor: torch.Tensor) -> None:
    parts = qualname.split(".")
    owner: torch.nn.Module = model
    for attr in parts[:-1]:
        owner = getattr(owner, attr)
    owner.register_parameter(parts[-1], torch.nn.Parameter(tensor, requires_grad=False))


def load_model_from_aypk(
    model: CausalLM,
    aypk_path: Path,
    *,
    expected_source_sha256: bytes | None = None,
    zero_copy_host_params: Collection[str] = (),
    pack_verify: PackVerifyMode = "auto",
    weight_residency: WeightResidencyMode = "auto",
    direct_io: DirectIoMode = "auto",
) -> MmapLease | None:
    """Fill a materialized ``CausalLM`` directly from an ``AYPK01`` file.

    ``pack_verify`` controls CRC32 checks: ``"auto"`` checks every copied tensor, ``"header"``
    skips payload checksums, and ``"full"`` verifies every tensor including zero-copy ``mmap``
    views before returning the lease. ``weight_residency`` chooses random-access ``mmap``
    (``"mmap"``) or bounded sliding-window read-ahead (``"prefetch"``). ``direct_io`` selects
    4 KiB-aligned direct reads (``"auto"``, ``"on"``, or ``"off"``) for copied payloads.
    The returned :class:`~ayaka.utils.mmap_utils.MmapLease` keeps the mapping alive until shutdown.

    Raises:
        ModelLoadError: If the file does not fit the model or a checksum does not match.
    """
    zero_copy_set = set(zero_copy_host_params)
    aypk = AypkFile(aypk_path, expected_source_sha256=expected_source_sha256)
    slab_regions: list[tuple[int, int, int]] = []
    try:
        mapped = _fill_from_aypk(
            model,
            aypk,
            zero_copy_set,
            pack_verify=pack_verify,
            weight_residency=weight_residency,
            direct_io=direct_io,
            slab_regions_out=slab_regions,
        )
        if mapped:
            if pack_verify == "full":
                logger.info("%s: verified checksums of %d mapped bytes", aypk_path, mapped)
            else:
                logger.info(
                    "%s: %d bytes stay mapped from the file, without a check of their checksums",
                    aypk_path,
                    mapped,
                )
            detached = aypk.detach_mapping()
            lease = MmapLease([detached])
            for layer_idx, base_offset, slab_bytes in slab_regions:
                lease.register_expert_slab_region(layer_idx, detached, base_offset, slab_bytes)
            cast("Any", model)._aypk_mmap_lease = lease
            return lease
        aypk.close()
        return None
    except BaseException:
        with contextlib.suppress(BufferError):
            aypk.close()
        raise


def _verify_mapped_entries(aypk: AypkFile, entries: list[AypkTensorEntry]) -> None:
    """Verify CRC32 of mapped entries in parallel over positioned reads."""
    if not aypk.has_checksums or not entries:
        return
    with ShardFile(aypk.path, size=aypk.size, mtime_ns=aypk.mtime_ns) as file:

        def check(entry: AypkTensorEntry, buffer: torch.Tensor) -> None:
            checksum = 0
            pos = 0
            while pos < entry.nbytes:
                take = min(buffer.numel(), entry.nbytes - pos)
                memory = read_bytes(file, entry.offset + pos, take, buffer)
                checksum = zlib.crc32(memoryview(memory.numpy()), checksum)
                pos += take
            if (checksum & 0xFFFFFFFF) != entry.crc32:
                raise ModelLoadError(
                    f"{aypk.path}: the bytes of {entry.name} do not match their checksum",
                    context={"path": str(aypk.path), "parameter": entry.name},
                )

        for_each_with_buffer(
            entries,
            check,
            buffer_bytes=min(STRIPE_BYTES, max(entry.nbytes for entry in entries)),
            page_locked=False,
        )


def _own_expert_matrices(experts: StackedExperts, layout: ExpertSlabLayout) -> bool:
    """Whether the experts compute from matrices of their own, and give those memory if so.

    A slab is host RAM in the format of the pack. Experts that are not offloaded live on the device
    in the compute dtype, and those of a CPU model can use a slab only if it has that dtype.
    """
    if experts.gate_up_proj.device.type in ("cpu", "meta") and not expands_experts(experts, layout):
        return False
    for name, matrix in list(experts.named_parameters(recurse=False)):
        if matrix.untyped_storage().nbytes() < matrix.nbytes:  # a placeholder for mapped weights
            memory = torch.empty(matrix.shape, dtype=matrix.dtype, device=matrix.device)
            experts.register_parameter(name, torch.nn.Parameter(memory, requires_grad=False))
    return True


def _write_expert_matrices(
    experts: StackedExperts, layout: ExpertSlabLayout, first: int, memory: torch.Tensor
) -> bool:
    """Copy the slab rows in ``memory``, the experts from ``first``, into their matrices.

    Returns whether the rows can be right: scales that are all zero leave nothing of the weights.
    """
    count = memory.numel() // layout.slab_bytes
    matrices = experts.stacked()
    # The views below count from the start of a storage, so the rows need one of their own.
    rows = memory.to(matrices[0].device, copy=True)
    gate_up, down, gate_up_scale, down_scale, _, _ = expert_slab_views(rows, count, layout)
    plausible = gate_up_scale is None
    for matrix, part, scale in zip(
        matrices, (gate_up, down), (gate_up_scale, down_scale), strict=True
    ):
        if scale is not None:
            plausible = plausible or bool(scale.any())
            blocks = scale.repeat_interleave(128, 1).repeat_interleave(128, 2)
            part = part.to(torch.float32) * blocks
        matrix[first : first + count].copy_(part)
    return plausible


def _fill_from_aypk(
    model: CausalLM,
    aypk: AypkFile,
    zero_copy_set: set[str],
    *,
    pack_verify: PackVerifyMode = "auto",
    weight_residency: WeightResidencyMode = "auto",
    direct_io: DirectIoMode = "auto",
    slab_regions_out: list[tuple[int, int, int]] | None = None,
) -> int:
    """Copy or map every tensor of ``aypk`` that ``model`` has; the bytes that were mapped."""
    from ayaka.layers.ffn.moe import MoEBlock
    from ayaka.memory.expert_pool import alloc_pinned_slab
    from ayaka.memory.placement import WeightAccess
    from ayaka.model_loader.aypk_builder import (
        _MoeSlabInfo,  # pyright: ignore[reportPrivateUsage]
        model_moe_slab_specs,
        validate_expert_slab_spec,
        validate_packed_int4_spec,
    )

    if any(e.layout == AYPK_LAYOUT_PACKED_INT4 for e in aypk.tensors.values()):
        validate_packed_int4_spec(aypk.path, aypk.metadata, model)

    targets: dict[str, torch.Tensor] = dict(model.named_parameters())
    # The scales of 8-bit experts are buffers. Without them the weights would load and be wrong.
    targets |= {n: b for n, b in model.named_buffers() if n.endswith(_PACKED_BUFFERS)}
    store = model.weight_store
    in_store = frozenset[str]() if store is None else store.parameters

    slab_infos = model_moe_slab_specs(model)
    has_slab_entries = bool(slab_infos) and any(
        (e := aypk.tensors.get(info.slab_name)) is not None and e.layout == AYPK_LAYOUT_EXPERT_SLAB
        for info in slab_infos
    )
    slab_by_name: dict[str, _MoeSlabInfo] = {}
    slab_owned: set[str] = set()
    moe_blocks: list[MoEBlock] = []
    if has_slab_entries:
        validate_expert_slab_spec(aypk.path, aypk.metadata, slab_infos[0].layout)
        moe_blocks = [m for m in model.modules() if isinstance(m, MoEBlock)]
        for info in slab_infos:
            entry = aypk.tensors.get(info.slab_name)
            if entry is None or entry.layout != AYPK_LAYOUT_EXPERT_SLAB:
                raise ModelLoadError(
                    f"{aypk.path}: missing AYPK_LAYOUT_EXPERT_SLAB entry {info.slab_name!r}",
                    context={"path": str(aypk.path), "parameter": info.slab_name},
                )
            want_shape = (info.num_experts, info.layout.slab_bytes)
            if tuple(entry.shape) != want_shape or entry.dtype is not DType.UINT8:
                raise ModelLoadError(
                    f"{aypk.path}: {info.slab_name} has shape {list(entry.shape)} "
                    f"{entry.dtype.label}, expected {list(want_shape)} uint8",
                    context={"path": str(aypk.path), "parameter": info.slab_name},
                )
            slab_by_name[info.slab_name] = info
            slab_owned.update(info.owned_names)

    required = (targets.keys() | in_store).difference(slab_owned)
    missing = sorted(required.difference(aypk.tensors))
    if missing:
        raise ModelLoadError(
            f"{aypk.path}: missing {len(missing)} parameter(s): {missing[:8]}",
            context={"missing": missing},
        )
    copies: list[tuple[AypkTensorEntry, torch.Tensor | None]] = []
    matrices: dict[str, tuple[StackedExperts, ExpertSlabLayout]] = {}
    mapped_entries: list[AypkTensorEntry] = []
    mapped = 0
    verify_crc = pack_verify != "header"
    with torch.no_grad(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_UNWRITABLE, category=UserWarning)
        for entry in sorted(aypk.tensors.values(), key=lambda e: e.offset):
            if entry.name in slab_by_name:
                info = slab_by_name[entry.name]
                block: MoEBlock = moe_blocks[info.layer_idx]
                if store is None and _own_expert_matrices(block.experts, info.layout):
                    matrices[entry.name] = (block.experts, info.layout)
                    copies.append((entry, block.experts.gate_up_proj))
                    continue
                use_mmap = weight_residency in ("mmap", "prefetch") or (
                    weight_residency == "auto"
                    and bool(info.owned_names & zero_copy_set)
                    and not block.experts.page_lock
                )
                if use_mmap:
                    aypk.map(random=(weight_residency != "prefetch"))
                    slab_view = torch.frombuffer(aypk.read(entry.name), dtype=torch.uint8).reshape(
                        info.num_experts, info.layout.slab_bytes
                    )
                    gu_v, dn_v, gus_v, dns_v, _, _ = expert_slab_views(
                        slab_view, info.num_experts, info.layout
                    )
                    scales = None if gus_v is None or dns_v is None else (gus_v, dns_v)
                    block.experts.apply_packed_slab(slab_view, (gu_v, dn_v), scales)
                    mapped += entry.nbytes
                    mapped_entries.append(entry)
                    if slab_regions_out is not None:
                        slab_regions_out.append(
                            (info.layer_idx, entry.offset, info.layout.slab_bytes)
                        )
                    continue
                if store is not None:
                    dest_slab = store.layer_slab(WeightAccess.ROUTED, info.layer_idx)
                    if dest_slab is None:
                        raise ModelLoadError(
                            f"{aypk.path}: WeightStore has no slab for MoE layer {info.layer_idx}"
                        )
                else:
                    dest_slab = alloc_pinned_slab(info.num_experts, info.layout.slab_bytes)
                    gu_v, dn_v, gus_v, dns_v, _, _ = expert_slab_views(
                        dest_slab, info.num_experts, info.layout
                    )
                    scales = None if gus_v is None or dns_v is None else (gus_v, dns_v)
                    block.experts.apply_packed_slab(dest_slab, (gu_v, dn_v), scales)
                copies.append((entry, dest_slab))
                continue
            if entry.name in slab_owned:
                continue
            target = targets.get(entry.name)
            if entry.name in in_store:
                target = None  # the store knows where its rows go
            elif target is None:
                continue
            elif tuple(target.shape) != entry.shape:
                raise ModelLoadError(
                    f"{aypk.path}: {entry.name} shape {list(entry.shape)} disagrees with "
                    f"expected {list(target.shape)}",
                    context={"parameter": entry.name},
                )
            if entry.nbytes == 0:
                continue
            stored = cast("torch.dtype", entry.dtype.torch_dtype)
            if (
                target is not None
                and isinstance(target, torch.nn.Parameter)
                and entry.name in zero_copy_set
                and target.device.type == "cpu"
                and not target.is_pinned()
            ):
                if target.dtype == stored:
                    aypk.map(random=(weight_residency != "prefetch"))
                    view = torch.frombuffer(aypk.read(entry.name), dtype=stored)
                    _set_parameter_by_name(model, entry.name, view.reshape(entry.shape))
                    mapped += entry.nbytes
                    mapped_entries.append(entry)
                    continue
                # Converted, so it needs memory: the parameter may be a placeholder without any.
                target = torch.empty(entry.shape, dtype=target.dtype)
                _set_parameter_by_name(model, entry.name, target)
            copies.append((entry, target))

    if mapped_entries and pack_verify == "full":
        _verify_mapped_entries(aypk, mapped_entries)
    if mapped_entries and weight_residency == "prefetch":
        mapping = aypk.mapping()
        for entry in mapped_entries[:4]:
            advise_willneed(mapping, entry.offset, entry.nbytes)
        advise_normal(mapping)

    from ayaka.model_loader.loader import resolve_direct_io

    copy_bytes = sum(entry.nbytes for entry, _ in copies)
    use_direct, drop_cache = resolve_direct_io(direct_io, copy_bytes)
    with ShardFile(
        aypk.path,
        size=aypk.size,
        mtime_ns=aypk.mtime_ns,
        direct=use_direct,
        drop_cache=drop_cache,
    ) as file:

        def copy(item: tuple[AypkTensorEntry, torch.Tensor | None], buffer: torch.Tensor) -> None:
            entry, target = item
            stored = cast("torch.dtype", entry.dtype.torch_dtype)
            rows = entry.shape[0] if entry.shape else 1
            row_bytes = entry.nbytes // rows
            step = max(1, buffer.numel() // row_bytes)
            plausible = entry.name not in matrices
            checksum = 0
            for first in range(0, rows, step):
                count = min(step, rows - first)
                offset = entry.offset + first * row_bytes
                memory = read_bytes(file, offset, count * row_bytes, buffer)
                if verify_crc:
                    checksum = zlib.crc32(memoryview(memory.numpy()), checksum)
                if entry.name in matrices:
                    right = _write_expert_matrices(*matrices[entry.name], first, memory)
                    plausible = plausible or right
                elif target is None:
                    cast("WeightStore", store).write_raw_rows(
                        entry.name, first, memory, 0, memory.numel(), stored
                    )
                elif entry.shape:
                    piece = stored_view(memory, stored, (count, *entry.shape[1:]))
                    if (
                        target.device.type == "cpu"
                        and target.dtype == stored
                        and target.is_contiguous()
                        and piece.is_contiguous()
                    ):
                        ctypes.memmove(
                            target.data_ptr() + first * row_bytes,
                            piece.data_ptr(),
                            count * row_bytes,
                        )
                    else:
                        target[first : first + count].copy_(piece)
                else:
                    piece = stored_view(memory, stored, ())
                    if (
                        target.device.type == "cpu"
                        and target.dtype == stored
                        and target.is_contiguous()
                        and piece.is_contiguous()
                    ):
                        ctypes.memmove(target.data_ptr(), piece.data_ptr(), entry.nbytes)
                    else:
                        target.copy_(piece)
            if verify_crc and aypk.has_checksums and (checksum & 0xFFFFFFFF) != entry.crc32:
                raise ModelLoadError(
                    f"{aypk.path}: the bytes of {entry.name} do not match their checksum",
                    context={"path": str(aypk.path), "parameter": entry.name},
                )
            if not plausible:  # earlier versions wrote this for FP8 experts on the device
                raise ModelLoadError(
                    f"{aypk.path}: every scale of {entry.name} is zero; the file was written wrong",
                    context={"path": str(aypk.path), "parameter": entry.name},
                )

        for_each_with_buffer(
            copies,
            copy,
            buffer_bytes=min(STRIPE_BYTES, max((entry.nbytes for entry, _ in copies), default=0)),
            page_locked=any(target is not None and target.is_cuda for _, target in copies),
            direct=use_direct,
        )
    return mapped
