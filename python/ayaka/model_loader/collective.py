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
- **Data Parallelism (DP):** Only ranks with identical local shards share disk reads.
  Experts may differ within a DP group when EP spans multiple TP groups.

Testable on CPU / 1 GPU via :class:`~ayaka.distributed.groups.EmulatedFabric`.
"""

from __future__ import annotations

import contextlib
import math
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import torch

from ayaka.core.errors import ModelLoadError
from ayaka.model_loader.loader import resolve_direct_io
from ayaka.utils.dtypes import DType
from ayaka.utils.shard_file import ShardFile
from ayaka.weights.aypk import AYPK_LAYOUT_EXPERT_SLAB, AypkFile
from ayaka.weights.manifest import WeightManifest
from ayaka.weights.stripes import STRIPE_BYTES

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Protocol

    from ayaka.configs.model_source import DirectIoMode, PackVerifyMode
    from ayaka.ops.collectives import CollectiveOps
    from ayaka.weights.aypk import AypkTensorEntry

    class _Topology(Protocol):
        @property
        def tp_size(self) -> int: ...
        @property
        def pp_size(self) -> int: ...
        @property
        def ep_size(self) -> int: ...
        @property
        def dp_size(self) -> int: ...

    class _Coords(Protocol):
        @property
        def tp_rank(self) -> int: ...
        @property
        def pp_rank(self) -> int: ...
        @property
        def ep_rank(self) -> int: ...
        @property
        def dp_rank(self) -> int: ...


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
_EXPERT_RE = re.compile(r"^((?:.*\.)?experts\.)(\d+)\.")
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
    # Fused projections default to equal Q,K,V widths. GQA checkpoints supply
    # their three row counts and, for replicated KV heads, the head dimension.
    qkv_widths: tuple[int, int, int] | None = None
    head_dim: int | None = None


@dataclass(frozen=True, slots=True)
class CollectiveLoadStats:
    """Accounting of bytes read from disk and tensors loaded/received by this rank.

    ``bytes_read`` counts what the rank keeps or sends on. ``bytes_read_to_verify`` counts what it
    read besides, only because a checksum covers it.
    """

    bytes_read: int
    tensors_loaded: int
    tensors_received: int
    tensors_skipped_pp: int
    bytes_read_to_verify: int = 0


@dataclass(frozen=True, slots=True)
class ParallelLoadContext:
    """Rank-local parallelism coordinates and collective groups for weight loading."""

    topology: _Topology
    coords: _Coords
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
    qkv_widths: tuple[int, int, int] | None = None,
    head_dim: int | None = None,
) -> TensorShardSpec:
    """Infer a standard Megatron/TP/EP/PP :class:`TensorShardSpec` from a tensor name."""
    match = _LAYER_RE.search(name)
    layer_id = int(match.group(1)) if match is not None else None
    if ".experts." in name or name.startswith("experts."):
        return TensorShardSpec(
            name=name, mode="expert_parallel", layer_id=layer_id, num_experts=num_experts
        )
    if name.endswith(_COL_SUFFIXES):
        return TensorShardSpec(
            name=name,
            mode="col_parallel",
            layer_id=layer_id,
            qkv_widths=qkv_widths,
            head_dim=head_dim,
        )
    if name.endswith(_ROW_SUFFIXES):
        return TensorShardSpec(name=name, mode="row_parallel", layer_id=layer_id)
    return TensorShardSpec(name=name, mode=default_mode, layer_id=layer_id)


def _column_slices(rows: int, spec: TensorShardSpec, tp: int, rank: int) -> list[tuple[int, int]]:
    """Return (start, length) for each component, preserving the local fusion order."""
    widths: tuple[int, ...] = (rows,)
    if spec.name.endswith((".gate_up_proj.weight", ".gate_up_proj.bias")):
        widths = (rows // 2,) * 2
    elif spec.name.endswith((".qkv_proj.weight", ".qkv_proj.bias")):
        widths = spec.qkv_widths or (rows // 3,) * 3
    if sum(widths) != rows or min(widths) <= 0:
        raise ModelLoadError(f"{spec.name}: invalid component widths {widths} for {rows} rows")
    result: list[tuple[int, int]] = []
    offset = 0
    for i, width in enumerate(widths):
        unit = spec.head_dim if len(widths) == 3 and spec.head_dim is not None else 1
        if unit <= 0 or width % unit:
            raise ModelLoadError(f"{spec.name}: invalid head dimension {unit} for width {width}")
        heads = width // unit
        if len(widths) == 3 and i > 0 and spec.head_dim and heads < tp and tp % heads == 0:
            result.append((offset + (rank // (tp // heads)) * unit, unit))
        elif heads % tp == 0:
            result.append((offset + rank * (width // tp), width // tp))
        else:
            raise ModelLoadError(
                f"{spec.name}: component width {width} cannot be sharded over TP={tp}"
            )
        offset += width
    return result


def _local_shape(
    full_shape: tuple[int, ...],
    spec: TensorShardSpec,
    ctx: ParallelLoadContext,
) -> tuple[int, ...]:
    tp = ctx.topology.tp_size if ctx.tp_group is not None else 1
    if spec.mode == "col_parallel" and tp > 1:
        if not full_shape:
            raise ModelLoadError(f"{spec.name}: expected a column axis")
        slices = _column_slices(full_shape[0], spec, tp, ctx.coords.tp_rank)
        return (sum(length for _, length in slices), *full_shape[1:])
    if spec.mode == "row_parallel" and tp > 1:
        if len(full_shape) < 2 or full_shape[1] % tp != 0:
            raise ModelLoadError(
                f"{spec.name}: shape {list(full_shape)} dim 1 not divisible by tp_size={tp}"
            )
        return (full_shape[0], full_shape[1] // tp, *full_shape[2:])
    if spec.mode == "expert_parallel" and ctx.topology.ep_size > 1:
        ep = ctx.topology.ep_size
        if _EXPERT_RE.match(spec.name):
            return full_shape
        if (
            not full_shape
            or not full_shape[0]
            or full_shape[0] % ep
            or (spec.num_experts is not None and spec.num_experts != full_shape[0])
        ):
            raise ModelLoadError(
                f"{spec.name}: invalid expert axis {full_shape} for num_experts and EP={ep}"
            )
        return (full_shape[0] // ep, *full_shape[1:])
    return full_shape


def _slice_for_tp_rank(
    full: torch.Tensor,
    spec: TensorShardSpec,
    rank: int,
    tp_size: int,
) -> torch.Tensor:
    if tp_size <= 1 or spec.mode == "replicated":
        return full
    if spec.mode == "col_parallel":
        slices = _column_slices(full.shape[0], spec, tp_size, rank)
        # contiguous() may alias the owner's full allocation, even for a narrow slice.
        return torch.cat([full.narrow(0, start, size) for start, size in slices], dim=0)
    if spec.mode == "row_parallel":
        chunk = int(full.shape[1]) // tp_size
        return full.narrow(1, rank * chunk, chunk).clone(memory_format=torch.contiguous_format)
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
    expert_counts: dict[str, int] = {}
    if ctx.topology.ep_size > 1:
        for key in manifest:
            if match := _EXPERT_RE.match(key):
                prefix = match[1]
                expert_counts[prefix] = max(expert_counts.get(prefix, 0), int(match[2]) + 1)
    for name in specs:
        if name not in manifest:
            raise ModelLoadError(
                f"{source_dir}: missing tensor {name!r} requested by collective loader",
                context={"parameter": name},
            )
        spec = specs[name]
        if not ctx.owns_layer(spec.layer_id, name):
            skipped_pp += 1
            continue
        if (
            spec.mode == "expert_parallel"
            and ctx.topology.ep_size > 1
            and (match := _EXPERT_RE.match(name))
        ):
            count = expert_counts[match[1]] if spec.num_experts is None else spec.num_experts
            if int(match[2]) >= count:
                raise ModelLoadError(f"{name}: expert index exceeds num_experts={count}")
            start, stop = ctx.ep_expert_range(count)
            if not start <= int(match[2]) < stop:
                continue
        _local_shape(manifest[name].shape, spec, ctx)
        owned_items.append((name, spec))
    owned_items.sort(key=lambda item: (str(manifest[item[0]].path), manifest[item[0]].offset))

    result: dict[str, torch.Tensor] = {}
    bytes_read = 0
    tensors_received = 0

    dp_size = ctx.topology.dp_size
    dp_group = ctx.dp_group
    tp_size = ctx.topology.tp_size
    tp_rank = ctx.coords.tp_rank
    tp_group = ctx.tp_group
    ep_size = ctx.topology.ep_size
    total_owned_bytes = sum(manifest[n].nbytes for n, _ in owned_items)
    use_direct, drop_cache = resolve_direct_io(direct_io, total_owned_bytes)

    # ep_rank = (dp_rank * tp_size + tp_rank) % ep_size at fixed TP rank.
    ep_period = ep_size // math.gcd(tp_size, ep_size)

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

            is_expert = spec.mode == "expert_parallel" and ep_size > 1
            period = ep_period if is_expert else 1
            dp_owner = ctx.coords.dp_rank % period
            local_shape = _local_shape(ref.shape, spec, ctx)
            if dp_group is not None and ctx.coords.dp_rank != dp_owner:
                template = torch.empty(local_shape, dtype=out_dt, device=target_device)
                result[name] = dp_group.recv(dp_owner, like=template)
                tensors_received += 1
                continue

            if is_expert or tp_size == 1 or tp_group is None:
                offset, nbytes = ref.offset, ref.nbytes
                if is_expert and not _EXPERT_RE.match(name):
                    nbytes //= ep_size
                    offset += ctx.coords.ep_rank * nbytes
                result[name] = _read_tensor_slice(
                    get_file(ref.path),
                    offset,
                    nbytes,
                    stored_dt,
                    local_shape,
                    out_dt,
                    target_device,
                )
                bytes_read += nbytes
            else:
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
                    for peer in range(tp_size):
                        if peer != tp_rank:
                            tp_group.send(_slice_for_tp_rank(full, spec, peer, tp_size), peer)
                    result[name] = _slice_for_tp_rank(full, spec, tp_rank, tp_size)
                    del full
                else:
                    template = torch.empty(local_shape, dtype=out_dt, device=target_device)
                    result[name] = tp_group.recv(owner, like=template)
                    tensors_received += 1

            if dp_group is not None:
                for peer in range(dp_owner + period, dp_size, period):
                    dp_group.send(result[name], peer)

    return result, CollectiveLoadStats(
        bytes_read=bytes_read,
        tensors_loaded=len(result),
        tensors_received=tensors_received,
        tensors_skipped_pp=skipped_pp,
    )


def _read_slab_slice(
    file: ShardFile, entry: AypkTensorEntry, start: int, stop: int, *, verify: bool
) -> tuple[torch.Tensor, int]:
    """Bytes ``[start, stop)`` of ``entry``, and how many others were read for its checksum.

    The checksum covers the whole entry, so ``verify`` reads the whole entry: the slice into its
    own memory, the rest through one small buffer. What is checked is what is returned.
    """
    kept = torch.empty(stop - start, dtype=torch.uint8)
    spans = [(start, stop)]
    if verify:
        spans = [(0, start), (start, stop), (stop, entry.nbytes)]
    others = entry.nbytes - kept.numel() if verify else 0
    scratch = torch.empty(min(STRIPE_BYTES, others), dtype=torch.uint8)
    checksum = 0
    for first, last in spans:
        for at in range(first, last, STRIPE_BYTES):
            count = min(STRIPE_BYTES, last - at)
            own = first == start and last == stop
            piece = kept[at - start : at - start + count] if own else scratch[:count]
            view = memoryview(piece.numpy())
            try:
                file.read_into(view, entry.offset + at)
            except OSError as exc:
                raise ModelLoadError(
                    f"{file.path}: cannot read {count} bytes of {entry.name}: {exc}",
                    context={"path": str(file.path), "parameter": entry.name},
                ) from exc
            if verify:
                checksum = zlib.crc32(view, checksum)
    if verify and checksum != entry.crc32:
        raise ModelLoadError(
            f"{file.path}: the bytes of {entry.name} do not match their checksum",
            context={"path": str(file.path), "parameter": entry.name},
        )
    return kept, others


def collective_load_aypk_expert_slabs(
    aypk_path: str | Path,
    ctx: ParallelLoadContext,
    *,
    pack_verify: PackVerifyMode = "auto",
    direct_io: DirectIoMode = "auto",
) -> tuple[dict[str, torch.Tensor], CollectiveLoadStats]:
    """Keep each rank's ``[e_start, e_end)`` expert slice of every ``AYPK_LAYOUT_EXPERT_SLAB``.

    Combines PP layer filtering with EP byte-range slicing, without communication. A pack stores
    one checksum per slab, so a rank reads the other experts of its layers too, to check it, and
    refuses a slab that is broken anywhere. ``pack_verify="header"`` skips that, and the rank then
    reads only ``1 / (pp_size * ep_size)`` of the slabs. A pack without checksums is not checked.

    This compares no slab layout with a model (``expert_slab_spec``): the caller has to.

    Raises:
        ModelLoadError: If an entry is no ``uint8`` matrix of experts, its experts do not divide
            over the ranks, its bytes do not match their checksum, or the file changed.
    """
    path = Path(aypk_path)
    with AypkFile(path) as aypk:
        slab_entries = sorted(
            (e for e in aypk.tensors.values() if e.layout == AYPK_LAYOUT_EXPERT_SLAB),
            key=lambda e: e.offset,
        )
    verify = pack_verify != "header" and aypk.has_checksums

    owned: list[tuple[AypkTensorEntry, int, int]] = []
    skipped_pp = 0
    for entry in slab_entries:
        match = _LAYER_RE.search(entry.name)
        layer_id = int(match.group(1)) if match is not None else None
        if not ctx.owns_layer(layer_id, entry.name):
            skipped_pp += 1
            continue
        if len(entry.shape) != 2 or entry.dtype is not DType.UINT8:
            raise ModelLoadError(
                f"{path}: expert slab {entry.name!r} must be a uint8 matrix, got "
                f"{entry.dtype.label} {list(entry.shape)}",
                context={"path": str(path), "parameter": entry.name},
            )
        owned.append((entry, *ctx.ep_expert_range(entry.shape[0])))

    total_bytes = sum(
        entry.nbytes if verify else (stop - start) * entry.shape[1] for entry, start, stop in owned
    )
    use_direct, drop_cache = resolve_direct_io(direct_io, total_bytes)
    result: dict[str, torch.Tensor] = {}
    bytes_read = to_verify = 0
    with ShardFile(
        path,
        size=aypk.size,
        mtime_ns=aypk.mtime_ns,
        direct=use_direct,
        drop_cache=drop_cache,
    ) as file:
        for entry, start, stop in owned:
            slab_bytes = entry.shape[1]
            kept, others = _read_slab_slice(
                file, entry, start * slab_bytes, stop * slab_bytes, verify=verify
            )
            result[entry.name] = kept.view(stop - start, slab_bytes)
            bytes_read += kept.numel()
            to_verify += others

    return result, CollectiveLoadStats(
        bytes_read=bytes_read,
        tensors_loaded=len(result),
        tensors_received=0,
        tensors_skipped_pp=skipped_pp,
        bytes_read_to_verify=to_verify,
    )
