"""Offline-once checkpoint packer and zero-copy ``AYPK01`` fast loader."""

from __future__ import annotations

import contextlib
import logging
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import torch

from ayaka.configs.device import DeviceConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.core.errors import ModelLoadError
from ayaka.utils.dtypes import DType
from ayaka.utils.mmap_utils import MmapLease
from ayaka.weights.aypk import (
    AYPK_LAYOUT_RHT_LUT3,
    AYPK_LAYOUT_ROW_MAJOR,
    AYPK_LAYOUT_STACKED_3D,
    AypkFile,
    compute_source_fingerprint,
    packed_cache_directory,
    write_aypk,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable

    from ayaka.models.base import CausalLM
    from ayaka.weights.aypk import AypkPayload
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
) -> PackReport:
    """Load a safetensors checkpoint once on CPU and pack it into an ``AYPK01`` file.

    ``offload_experts`` packs the experts of a quantized MoE checkpoint the way an engine with
    ``paged_expert_slots`` holds them (8 bit); ``None`` does so for every FP8 MoE checkpoint. The
    file is found again only by an engine that holds them the same way.
    """
    from ayaka.model_loader.loader import load_model, stored_quant_format

    src_path = Path(source_dir)
    quant, is_moe = stored_quant_format(src_path)
    if offload_experts is None:
        offload_experts = is_moe and quant is not None and quant.producer == "fp8"
    if quant_mode not in PACK_QUANT_MODES:
        raise ValueError(f"quant_mode must be one of {list(PACK_QUANT_MODES)}, got {quant_mode!r}")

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

    tag = pack_quant_tag(quant, offload_experts=offload_experts)
    default_path, sha = aypk_cache_path(
        src_path, compute_dtype=compute_dtype, quant_tag=tag if quant_mode == "none" else quant_mode
    )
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
) -> MmapLease | None:
    """Fill a materialized ``CausalLM`` directly from an ``AYPK01`` file.

    Parameters named in ``zero_copy_host_params`` whose stored dtype and shape match the CPU
    parameter are bound as zero-copy read-only ``mmap`` views (0 bytes copied), returning an
    :class:`~ayaka.utils.mmap_utils.MmapLease` that keeps the mapping alive until shutdown.
    """
    zero_copy_set = set(zero_copy_host_params)
    aypk = AypkFile(aypk_path, expected_source_sha256=expected_source_sha256)
    used_zero_copy = False
    try:
        param_map = dict(model.named_parameters())
        buf_map = dict(model.named_buffers())
        # The scales of 8-bit experts are buffers. Without them the weights would load and be wrong.
        expected = set(param_map) | {n for n in buf_map if n.endswith(_PACKED_BUFFERS)}
        missing = sorted(expected.difference(aypk.tensors))
        if missing:
            raise ModelLoadError(
                f"{aypk_path}: missing {len(missing)} parameter(s): {missing[:8]}",
                context={"missing": missing},
            )
        ordered = sorted(aypk.tensors.values(), key=lambda e: e.offset)
        with torch.no_grad(), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=_UNWRITABLE, category=UserWarning)
            for entry in ordered:
                target_t: torch.Tensor | None = param_map.get(entry.name)
                is_param = target_t is not None
                if target_t is None:
                    target_t = buf_map.get(entry.name)
                if target_t is None:
                    continue
                stored_dt = cast("torch.dtype", entry.dtype.torch_dtype)
                if tuple(target_t.shape) != entry.shape:
                    raise ModelLoadError(
                        f"{aypk_path}: {entry.name} shape {list(entry.shape)} disagrees with "
                        f"expected {list(target_t.shape)}",
                        context={"parameter": entry.name},
                    )
                if entry.nbytes == 0:
                    continue
                view = aypk.read(entry.name)
                src = torch.frombuffer(view, dtype=stored_dt).reshape(entry.shape)
                if (
                    is_param
                    and entry.name in zero_copy_set
                    and target_t.device.type == "cpu"
                    and not target_t.is_pinned()
                ):
                    if target_t.dtype == stored_dt:
                        _set_parameter_by_name(model, entry.name, src)
                        used_zero_copy = True
                    else:
                        converted = src.to(dtype=target_t.dtype)
                        del src
                        view.release()
                        _set_parameter_by_name(model, entry.name, converted)
                else:
                    target_t.copy_(src)
                    del src
                    view.release()
        if used_zero_copy:
            lease = MmapLease([aypk.detach_mapping()])
            cast("Any", model)._aypk_mmap_lease = lease
            return lease
        aypk.close()
        return None
    except BaseException:
        with contextlib.suppress(BufferError):
            aypk.close()
        raise
