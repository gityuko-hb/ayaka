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
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import torch

from ayaka.core.errors import ModelLoadError
from ayaka.layers.parallel import partition_gqa_heads
from ayaka.model_loader.loader import resolve_direct_io
from ayaka.utils.shard_file import ShardFile
from ayaka.weights.aypk import AYPK_LAYOUT_EXPERT_SLAB, AypkFile
from ayaka.weights.manifest import WeightManifest

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Protocol

    from ayaka.configs.model_source import DirectIoMode
    from ayaka.ops.collectives import CollectiveOps
    from ayaka.utils.dtypes import DType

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
    """How one checkpoint tensor is partitioned across TP / EP / PP ranks.

    A query, key or value projection is divided between heads, never inside one. Keys and values
    need ``num_kv_heads`` or ``head_dim`` for that: with fewer KV heads than TP ranks, several
    ranks hold the same head. ``num_q_heads`` is also what tells a query projection that stores a
    gate after the rows of each head, which makes its heads ``2 * head_dim`` rows.

    Attributes:
        name: The checkpoint tensor.
        mode: The axis that is divided.
        layer_id: The layer of the whole model that it belongs to.
        num_experts: Experts of the whole layer, for an expert tensor.
        qkv_widths: Rows of Q, K and V in a fused projection. ``None`` takes them from
            ``num_kv_heads`` and ``head_dim``, and without ``num_kv_heads`` as three equal parts,
            which only fits equal head counts.
        head_dim: Rows of one KV head, and of one Q head without a gate.
        num_q_heads: Query heads of the whole layer.
        num_kv_heads: Key and value heads of the whole layer.
    """

    name: str
    mode: ShardMode = "replicated"
    layer_id: int | None = None
    num_experts: int | None = None
    qkv_widths: tuple[int, int, int] | None = None
    head_dim: int | None = None
    num_q_heads: int | None = None
    num_kv_heads: int | None = None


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
    num_q_heads: int | None = None,
    num_kv_heads: int | None = None,
) -> TensorShardSpec:
    """Infer a standard Megatron/TP/EP/PP :class:`TensorShardSpec` from a tensor name.

    A name does not say how many heads a projection has. Pass the counts of the model's config, or
    loading separate keys and values over several TP ranks is refused. A query projection that
    stores a gate after each head needs ``num_q_heads``: with ``head_dim`` alone its rows look like
    twice as many heads, and a rank could get a head without its gate.
    """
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
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
        )
    if name.endswith(_ROW_SUFFIXES):
        return TensorShardSpec(name=name, mode="row_parallel", layer_id=layer_id)
    return TensorShardSpec(name=name, mode=default_mode, layer_id=layer_id)


def _rows_per_head(spec: TensorShardSpec, width: int, *, query: bool) -> int | None:
    """Rows of one head in a component of ``width`` rows; ``None`` if ``spec`` does not say."""
    heads = spec.num_q_heads if query else spec.num_kv_heads
    if heads is None:
        if spec.head_dim is None:
            return None
        rows = spec.head_dim
    else:
        rows = width // heads if heads > 0 else 0
    gated = query and heads is not None and spec.head_dim is not None and rows == 2 * spec.head_dim
    if (
        rows <= 0
        or width % rows
        or (heads is not None and rows * heads != width)
        or (spec.head_dim is not None and rows != spec.head_dim and not gated)
    ):
        raise ModelLoadError(
            f"{spec.name}: {width} rows do not hold whole heads (head dimension {spec.head_dim}, "
            f"{heads} {'query' if query else 'key/value'} heads)",
            context={"parameter": spec.name},
        )
    return rows


def _even_slice(
    width: int, unit: int, spec: TensorShardSpec, tp: int, rank: int
) -> tuple[int, int]:
    count = width // unit
    if count % tp:
        raise ModelLoadError(
            f"{spec.name}: component width {width} cannot be sharded over TP={tp}",
            context={"parameter": spec.name},
        )
    return rank * (count // tp) * unit, (count // tp) * unit


def _key_value_slice(width: int, spec: TensorShardSpec, tp: int, rank: int) -> tuple[int, int]:
    """The KV heads of ``rank``, as :func:`partition_gqa_heads` gives them to the attention."""
    unit = _rows_per_head(spec, width, query=False)
    if unit is None:
        raise ModelLoadError(
            f"{spec.name}: dividing keys or values over TP={tp} needs num_kv_heads or head_dim",
            context={"parameter": spec.name},
        )
    try:
        part = partition_gqa_heads(
            tp if spec.num_q_heads is None else spec.num_q_heads,
            width // unit,
            tp_size=tp,
            tp_rank=rank,
        )
    except ValueError as exc:
        raise ModelLoadError(f"{spec.name}: {exc}", context={"parameter": spec.name}) from exc
    return part.kv_head_start * unit, part.local_kv_heads * unit


def _qkv_widths(rows: int, spec: TensorShardSpec) -> tuple[int, int, int]:
    if spec.qkv_widths is not None:
        return spec.qkv_widths
    if spec.num_kv_heads is None:
        return (rows // 3, rows // 3, rows // 3)
    if spec.head_dim is None:  # the rows left for Q may hold a gate, so they do not tell it
        raise ModelLoadError(
            f"{spec.name}: the widths of Q, K and V need qkv_widths, or head_dim with num_kv_heads",
            context={"parameter": spec.name},
        )
    keys = spec.num_kv_heads * spec.head_dim
    return (rows - 2 * keys, keys, keys)


def _column_slices(rows: int, spec: TensorShardSpec, tp: int, rank: int) -> list[tuple[int, int]]:
    """Return (start, length) for each component, preserving the local fusion order."""
    projection = spec.name.rpartition(".")[0].rpartition(".")[2]
    widths: tuple[int, ...] = (rows,)
    if projection == "gate_up_proj":
        widths = (rows // 2,) * 2
    elif projection == "qkv_proj":
        widths = _qkv_widths(rows, spec)
    if sum(widths) != rows or min(widths) <= 0:
        raise ModelLoadError(f"{spec.name}: invalid component widths {widths} for {rows} rows")
    # Three equal parts of which nothing else is known are divided by rows. Once the Q heads are
    # counted, K and V need their own count: equal widths do not mean equally many heads.
    uncounted = len(set(widths)) == 1 and (
        spec.num_q_heads is None and spec.num_kv_heads is None and spec.head_dim is None
    )
    result: list[tuple[int, int]] = []
    offset = 0
    for i, width in enumerate(widths):
        fused = projection == "qkv_proj"
        if projection == "q_proj" or (fused and i == 0):
            unit = _rows_per_head(spec, width, query=True) or 1
            start, size = _even_slice(width, unit, spec, tp, rank)
        elif projection in ("k_proj", "v_proj") or (fused and not uncounted):
            start, size = _key_value_slice(width, spec, tp, rank)
        else:
            start, size = _even_slice(width, 1, spec, tp, rank)
        result.append((offset + start, size))
        offset += width
    return result


def _tp_size(spec: TensorShardSpec, ctx: ParallelLoadContext) -> int:
    """The ranks that divide the tensor: one unless its mode is a TP one."""
    if spec.mode not in ("col_parallel", "row_parallel") or ctx.topology.tp_size == 1:
        return 1
    if ctx.tp_group is None:
        raise ModelLoadError(
            f"{spec.name}: is divided over TP={ctx.topology.tp_size}, but there is no TP group",
            context={"parameter": spec.name},
        )
    return ctx.topology.tp_size


def _check_groups(ctx: ParallelLoadContext) -> None:
    """Refuse groups whose size or order is not the one of the topology, before anything is sent."""
    for axis, group, size, rank in (
        ("TP", ctx.tp_group, ctx.topology.tp_size, ctx.coords.tp_rank),
        ("DP", ctx.dp_group, ctx.topology.dp_size, ctx.coords.dp_rank),
    ):
        if group is not None and (group.world_size, group.rank) != (size, rank):
            raise ModelLoadError(
                f"the {axis} group has rank {group.rank} of {group.world_size}, but the topology "
                f"puts this process at rank {rank} of {size}",
                context={"axis": axis},
            )


def _local_shape(
    full_shape: tuple[int, ...],
    spec: TensorShardSpec,
    ctx: ParallelLoadContext,
) -> tuple[int, ...]:
    tp = _tp_size(spec, ctx)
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
    _check_groups(ctx)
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
