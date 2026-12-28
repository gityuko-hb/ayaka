"""Collective Multi-Level Parallel Weight Loader (TP / PP / EP / DP) over ``CollectiveOps``.

Implements Owner-Reads-Once checkpoint loading across all 4 parallelism dimensions:

- **Pipeline Parallelism (PP):** Each ``pp_rank`` filters the header manifest before reading so
  it only loads layers inside its stage (``PPx`` lower disk traffic).
- **Tensor Parallelism (TP):** Non-expert tensors are assigned round-robin to ``tp_rank`` owners
  in file order (works identically for single-file and sharded safetensors); each owner reads its
  assigned tensors once and scatters ``col_parallel`` (dim 0) / ``row_parallel`` (dim 1) slices
  or broadcasts ``replicated`` tensors across ``tp_group``.
- **Expert Parallelism (EP):** Each ``ep_rank`` reads only its owned expert byte range
  ``[e_start, e_end)`` directly from safetensors or ``AYPK_LAYOUT_EXPERT_SLAB = 5`` files
  (zero redundant disk reads).
- **Data Parallelism (DP):** Within a DP replica group, ``dp_rank == 0`` reads from disk once
  and distributes local shards to ``dp_rank > 0`` via ``dp_group``.

Testable on CPU / 1 GPU via :class:`~ayaka.distributed.groups.EmulatedFabric`.
"""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import torch

from ayaka.core.errors import ModelLoadError
from ayaka.model_loader.loader import resolve_direct_io
from ayaka.utils.shard_file import ShardFile
from ayaka.weights.aypk import AYPK_LAYOUT_EXPERT_SLAB, AypkFile
from ayaka.weights.manifest import WeightManifest

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ayaka.configs.model_source import DirectIoMode
    from ayaka.distributed.groups import ParallelTopology, RankCoords
    from ayaka.ops.collectives import CollectiveOps
    from ayaka.utils.dtypes import DType

__all__ = [
    "CollectiveLoadStats",
    "ParallelLoadContext",
    "ShardMode",
    "TensorShardSpec",
    "collective_load_aypk_expert_slabs",
    "collective_load_safetensors",
    "infer_shard_spec",
]

type ShardMode = Literal["replicated", "col_parallel", "row_parallel", "expert_parallel"]

_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h)\.(\d+)\.")
_COL_SUFFIXES = (
    ".q_proj.weight",
    ".k_proj.weight",
    ".v_proj.weight",
    ".qkv_proj.weight",
    ".gate_proj.weight",
    ".up_proj.weight",
    ".gate_up_proj.weight",
    ".q_proj.bias",
    ".k_proj.bias",
    ".v_proj.bias",
    ".qkv_proj.bias",
    ".gate_proj.bias",
    ".up_proj.bias",
    ".gate_up_proj.bias",
)
_ROW_SUFFIXES = (
    ".o_proj.weight",
    ".down_proj.weight",
)


@dataclass(frozen=True, slots=True)
class TensorShardSpec:
    """How one checkpoint tensor is partitioned across TP / EP / PP ranks."""

    name: str
    mode: ShardMode = "replicated"
    layer_id: int | None = None
    num_experts: int | None = None


@dataclass(frozen=True, slots=True)
class CollectiveLoadStats:
    """Accounting of bytes read from disk and tensors loaded/received by this rank."""

    bytes_read: int
    tensors_loaded: int
    tensors_received: int
    tensors_skipped_pp: int


@dataclass(frozen=True, slots=True)
class ParallelLoadContext:
    """Rank-local parallelism coordinates and collective groups for weight loading."""

    topology: ParallelTopology
    coords: RankCoords
    tp_group: CollectiveOps | None = None
    ep_group: CollectiveOps | None = None
    dp_group: CollectiveOps | None = None
    num_layers: int = 0

    def pp_layer_range(self) -> tuple[int, int]:
        """Contiguous ``[start, end)`` layer range owned by this rank's pipeline stage."""
        pp_size = self.topology.pp_size
        if pp_size <= 1 or self.num_layers <= 0:
            return (0, self.num_layers)
        base, rem = divmod(self.num_layers, pp_size)
        rank = self.coords.pp_rank
        start = rank * base + min(rank, rem)
        count = base + (1 if rank < rem else 0)
        return (start, start + count)

    def owns_layer(self, layer_id: int | None, name: str) -> bool:
        """Whether this pipeline stage owns tensor ``name`` (at ``layer_id`` if per-layer)."""
        pp_size = self.topology.pp_size
        if pp_size <= 1:
            return True
        if layer_id is not None:
            start, end = self.pp_layer_range()
            return start <= layer_id < end
        if any(tok in name for tok in ("embed_tokens", "wte", "wpe")):
            return self.coords.pp_rank == 0
        if any(tok in name for tok in ("lm_head", "norm.", "ln_f.")):
            return self.coords.pp_rank == pp_size - 1
        return True

    def ep_expert_range(self, num_experts: int) -> tuple[int, int]:
        """Contiguous ``[e_start, e_end)`` expert slice owned by this rank."""
        ep_size = self.topology.ep_size
        if ep_size <= 1:
            return (0, num_experts)
        if num_experts % ep_size != 0:
            raise ModelLoadError(
                f"num_experts ({num_experts}) must be divisible by ep_size ({ep_size})",
                context={"num_experts": num_experts, "ep_size": ep_size},
            )
        per_rank = num_experts // ep_size
        start = self.coords.ep_rank * per_rank
        return (start, start + per_rank)


def infer_shard_spec(
    name: str,
    *,
    default_mode: ShardMode = "replicated",
    num_experts: int | None = None,
) -> TensorShardSpec:
    """Infer a standard Megatron/TP/EP/PP :class:`TensorShardSpec` from a tensor name."""
    match = _LAYER_RE.search(name)
    layer_id = int(match.group(1)) if match is not None else None
    if ".experts." in name:
        return TensorShardSpec(
            name=name, mode="expert_parallel", layer_id=layer_id, num_experts=num_experts
        )
    if name.endswith(_COL_SUFFIXES):
        return TensorShardSpec(name=name, mode="col_parallel", layer_id=layer_id)
    if name.endswith(_ROW_SUFFIXES):
        return TensorShardSpec(name=name, mode="row_parallel", layer_id=layer_id)
    return TensorShardSpec(name=name, mode=default_mode, layer_id=layer_id)


def _local_shape(
    full_shape: tuple[int, ...],
    spec: TensorShardSpec,
    ctx: ParallelLoadContext,
) -> tuple[int, ...]:
    tp = ctx.topology.tp_size
    if spec.mode == "col_parallel" and tp > 1:
        if not full_shape or full_shape[0] % tp != 0:
            raise ModelLoadError(
                f"{spec.name}: shape {list(full_shape)} dim 0 not divisible by tp_size={tp}"
            )
        return (full_shape[0] // tp, *full_shape[1:])
    if spec.mode == "row_parallel" and tp > 1:
        if len(full_shape) < 2 or full_shape[1] % tp != 0:
            raise ModelLoadError(
                f"{spec.name}: shape {list(full_shape)} dim 1 not divisible by tp_size={tp}"
            )
        return (full_shape[0], full_shape[1] // tp, *full_shape[2:])
    if spec.mode == "expert_parallel" and ctx.topology.ep_size > 1:
        ep = ctx.topology.ep_size
        if not full_shape or full_shape[0] % ep != 0:
            raise ModelLoadError(
                f"{spec.name}: shape {list(full_shape)} dim 0 not divisible by ep_size={ep}"
            )
        return (full_shape[0] // ep, *full_shape[1:])
    return full_shape


def _slice_for_tp_rank(
    full: torch.Tensor,
    mode: ShardMode,
    rank: int,
    tp_size: int,
) -> torch.Tensor:
    if tp_size <= 1 or mode == "replicated":
        return full
    if mode == "col_parallel":
        chunk = int(full.shape[0]) // tp_size
        return full[rank * chunk : (rank + 1) * chunk].contiguous()
    if mode == "row_parallel":
        chunk = int(full.shape[1]) // tp_size
        return full[:, rank * chunk : (rank + 1) * chunk].contiguous()
    return full


def _read_tensor_slice(
    shard: ShardFile,
    offset: int,
    nbytes: int,
    stored_dtype: torch.dtype,
    shape: tuple[int, ...],
    target_dtype: torch.dtype,
    target_device: torch.device,
) -> torch.Tensor:
    buf = torch.empty(nbytes, dtype=torch.uint8)
    shard.read_into(memoryview(buf.numpy()), offset)
    tensor = buf.view(stored_dtype).view(shape)
    if target_dtype != stored_dtype or target_device.type != "cpu":
        return tensor.to(device=target_device, dtype=target_dtype, non_blocking=False).contiguous()
    return tensor


def collective_load_safetensors(
    source_dir: str | Path,
    specs: Mapping[str, TensorShardSpec],
    ctx: ParallelLoadContext,
    *,
    dtype: DType | None = None,
    device: torch.device | str = "cpu",
    direct_io: DirectIoMode = "auto",
) -> tuple[dict[str, torch.Tensor], CollectiveLoadStats]:
    """Load safetensors checkpoint cooperatively across TP / PP / EP / DP ranks.

    Returns ``(local_tensors, stats)`` where each rank holds only its PP stage layers,
    TP weight slices, and EP expert slices, while reading each file stripe at most once
    across the participating ranks.
    """
    manifest = WeightManifest.from_directory(source_dir)
    target_device = torch.device(device)
    target_torch_dtype = cast(
        "torch.dtype | None", dtype.torch_dtype if dtype is not None else None
    )

    owned_items: list[tuple[str, TensorShardSpec]] = []
    skipped_pp = 0
    for name in sorted(specs, key=lambda n: (str(manifest[n].path), manifest[n].offset)):
        if name not in manifest:
            raise ModelLoadError(
                f"{source_dir}: missing tensor {name!r} requested by collective loader",
                context={"parameter": name},
            )
        spec = specs[name]
        if not ctx.owns_layer(spec.layer_id, name):
            skipped_pp += 1
            continue
        owned_items.append((name, spec))

    result: dict[str, torch.Tensor] = {}
    bytes_read = 0
    tensors_received = 0

    dp_size = ctx.topology.dp_size
    dp_group = ctx.dp_group
    is_dp_replica = dp_size > 1 and dp_group is not None and ctx.coords.dp_rank > 0

    if is_dp_replica and dp_group is not None:
        for name, spec in owned_items:
            ref = manifest[name]
            t_dtype = target_torch_dtype or cast("torch.dtype", ref.dtype.torch_dtype)
            lshape = _local_shape(ref.shape, spec, ctx)
            template = torch.empty(lshape, dtype=t_dtype, device=target_device)
            result[name] = dp_group.recv(0, like=template)
            tensors_received += 1
        return result, CollectiveLoadStats(
            bytes_read=0,
            tensors_loaded=len(result),
            tensors_received=tensors_received,
            tensors_skipped_pp=skipped_pp,
        )

    tp_size = ctx.topology.tp_size
    tp_rank = ctx.coords.tp_rank
    tp_group = ctx.tp_group
    ep_size = ctx.topology.ep_size
    total_owned_bytes = sum(manifest[n].nbytes for n, _ in owned_items)
    use_direct, drop_cache = resolve_direct_io(direct_io, total_owned_bytes)

    comm_stream = (
        torch.cuda.Stream(device=target_device)
        if target_device.type == "cuda" and torch.cuda.is_available() and tp_size > 1
        else None
    )

    with contextlib.ExitStack() as stack:
        open_files: dict[Path, ShardFile] = {}

        def get_file(path: Path) -> ShardFile:
            sf = open_files.get(path)
            if sf is None:
                with manifest.open_file(path) as hdr:
                    fsize = hdr.size
                sf = stack.enter_context(
                    ShardFile(path, size=fsize, direct=use_direct, drop_cache=drop_cache)
                )
                open_files[path] = sf
            return sf

        tp_idx = 0
        for name, spec in owned_items:
            ref = manifest[name]
            stored_dt = cast("torch.dtype", ref.dtype.torch_dtype)
            out_dt = target_torch_dtype or stored_dt

            if spec.mode == "expert_parallel" and ep_size > 1:
                num_e = spec.num_experts or (int(ref.shape[0]) if ref.shape else ep_size)
                e_start, e_end = ctx.ep_expert_range(num_e)
                local_shape = _local_shape(ref.shape, spec, ctx)
                e_bytes = ref.nbytes // num_e
                slice_offset = ref.offset + e_start * e_bytes
                slice_nbytes = (e_end - e_start) * e_bytes
                tensor = _read_tensor_slice(
                    get_file(ref.path),
                    slice_offset,
                    slice_nbytes,
                    stored_dt,
                    local_shape,
                    out_dt,
                    target_device,
                )
                bytes_read += slice_nbytes
                result[name] = tensor
                continue

            if tp_size <= 1 or tp_group is None:
                tensor = _read_tensor_slice(
                    get_file(ref.path),
                    ref.offset,
                    ref.nbytes,
                    stored_dt,
                    ref.shape,
                    out_dt,
                    target_device,
                )
                bytes_read += ref.nbytes
                result[name] = tensor
                continue

            owner = tp_idx % tp_size
            tp_idx += 1
            if tp_rank == owner:
                full = _read_tensor_slice(
                    get_file(ref.path),
                    ref.offset,
                    ref.nbytes,
                    stored_dt,
                    ref.shape,
                    out_dt,
                    target_device,
                )
                bytes_read += ref.nbytes
                if comm_stream is not None:
                    ready = torch.cuda.Event()
                    ready.record(torch.cuda.current_stream(target_device))
                    with torch.cuda.stream(comm_stream):
                        comm_stream.wait_event(ready)
                        for peer in range(tp_size):
                            if peer != tp_rank:
                                tp_group.send(
                                    _slice_for_tp_rank(full, spec.mode, peer, tp_size), peer
                                )
                else:
                    for peer in range(tp_size):
                        if peer != tp_rank:
                            tp_group.send(_slice_for_tp_rank(full, spec.mode, peer, tp_size), peer)
                result[name] = _slice_for_tp_rank(full, spec.mode, tp_rank, tp_size)
            else:
                lshape = _local_shape(ref.shape, spec, ctx)
                template = torch.empty(lshape, dtype=out_dt, device=target_device)
                result[name] = tp_group.recv(owner, like=template)
                tensors_received += 1

    if comm_stream is not None:
        torch.cuda.current_stream(target_device).wait_stream(comm_stream)

    if dp_size > 1 and dp_group is not None and ctx.coords.dp_rank == 0:
        for name, _spec in owned_items:
            local_t = result[name]
            for dst_dp in range(1, dp_size):
                dp_group.send(local_t, dst_dp)

    return result, CollectiveLoadStats(
        bytes_read=bytes_read,
        tensors_loaded=len(result),
        tensors_received=tensors_received,
        tensors_skipped_pp=skipped_pp,
    )


def collective_load_aypk_expert_slabs(
    aypk_path: str | Path,
    ctx: ParallelLoadContext,
    *,
    direct_io: DirectIoMode = "auto",
) -> tuple[dict[str, torch.Tensor], CollectiveLoadStats]:
    """Read each rank's ``[e_start, e_end)`` expert slice from ``AYPK_LAYOUT_EXPERT_SLAB``.

    Combines PP layer filtering with EP byte-range slicing so each rank reads strictly
    ``1 / (pp_size * ep_size)`` of the MoE slabs with zero communication and zero wasted bytes.
    """
    path = Path(aypk_path)
    with AypkFile(path) as aypk:
        slab_entries = sorted(
            (e for e in aypk.tensors.values() if e.layout == AYPK_LAYOUT_EXPERT_SLAB),
            key=lambda e: e.offset,
        )
        file_size = aypk.size

    owned: list[tuple[int | None, str, int, int, int, int]] = []
    skipped_pp = 0
    for entry in slab_entries:
        match = _LAYER_RE.search(entry.name)
        layer_id = int(match.group(1)) if match is not None else None
        if not ctx.owns_layer(layer_id, entry.name):
            skipped_pp += 1
            continue
        if len(entry.shape) != 2:
            raise ModelLoadError(
                f"{path}: AYPK_LAYOUT_EXPERT_SLAB entry {entry.name!r} expected 2D shape, "
                f"got {list(entry.shape)}"
            )
        num_e, slab_bytes = int(entry.shape[0]), int(entry.shape[1])
        e_start, e_end = ctx.ep_expert_range(num_e)
        owned.append((layer_id, entry.name, entry.offset, slab_bytes, e_start, e_end))

    total_bytes = sum((e_end - e_start) * sb for _, _, _, sb, e_start, e_end in owned)
    use_direct, drop_cache = resolve_direct_io(direct_io, total_bytes)
    result: dict[str, torch.Tensor] = {}
    bytes_read = 0
    with ShardFile(path, size=file_size, direct=use_direct, drop_cache=drop_cache) as sf:
        for _layer_id, name, base_off, slab_bytes, e_start, e_end in owned:
            local_e = e_end - e_start
            nbytes = local_e * slab_bytes
            slab = torch.empty((local_e, slab_bytes), dtype=torch.uint8)
            sf.read_into(memoryview(slab.reshape(-1).numpy()), base_off + e_start * slab_bytes)
            result[name] = slab
            bytes_read += nbytes

    return result, CollectiveLoadStats(
        bytes_read=bytes_read,
        tensors_loaded=len(result),
        tensors_received=0,
        tensors_skipped_pp=skipped_pp,
    )
