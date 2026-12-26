"""Offline Ayaka checkpoints. CPU conversion, packed tensor-only reload and explicit aliases."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from ayaka.layers.quantization.lut2 import dequantize_lut2, quantize_lut2
from ayaka.layers.quantization.lut3 import dequantize_lut3_weights, quantize_lut3_weights
from ayaka.weights.quant_plan import (
    ModuleQuantRule,
    QuantChoice,
    QuantPlan,
    profile_format,
    quant_bytes,
    sensitivity,
    solve_quant_plan,
)
from ayaka.weights.safetensors import SafetensorsFile

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from ayaka.memory.budget import WeightBudget

__all__ = [
    "CheckpointReport",
    "measure_cuda_load",
    "quantize_checkpoint",
    "read_checkpoint",
    "read_quant_plan",
    "reload_checkpoint",
]


@dataclass(frozen=True, slots=True)
class CheckpointReport:
    """Byte counts for packed tensors. Use measure_cuda_load for allocator overhead."""

    plan: QuantPlan
    file_bytes: int
    resident_bytes: int
    peak_load_bytes: int
    unique_weights: int
    routes: dict[str, int]

    @property
    def bpw(self) -> float:
        return 8 * self.resident_bytes / self.unique_weights


def read_checkpoint(path: Path) -> dict[str, Tensor]:
    """Read local SafeTensors shards. Never unpickle model objects."""
    result: dict[str, Tensor] = {}
    for shard in sorted(path.glob("*.safetensors")) if path.is_dir() else [path]:
        with SafetensorsFile(shard) as file:
            for name, ref in file.tensors.items():
                if name in result:
                    raise ValueError(f"duplicate tensor {name}")
                with file.read(name) as view:
                    result[name] = torch.frombuffer(
                        bytearray(view), dtype=ref.dtype.torch_dtype
                    ).reshape(ref.shape)
    if not result:
        raise ValueError("no tensors found")
    config = path / "config.json"
    if config.is_file() and json.loads(config.read_text(encoding="utf8")).get(
        "tie_word_embeddings"
    ):
        for prefix in ("model.", ""):
            embed = prefix + "embed_tokens.weight"
            if embed in result and "lm_head.weight" in result:
                if not torch.equal(result[embed], result["lm_head.weight"]):
                    raise ValueError("inconsistent tied embeddings")
                result["lm_head.weight"] = result[embed]
    return result


def _pack(w: Tensor, bits: int) -> tuple[Tensor, ...]:
    if bits == 16:
        return (w.contiguous(),)
    if bits == 8:
        scale = w.float().abs().amax(1, keepdim=True) / 448
        scale = torch.where(scale > 0, scale, 1.0)
        return ((w.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale)
    if bits == 4:
        groups = w.float().reshape(w.shape[0], -1, 128)
        scale = (groups.abs().amax(-1) / 7).to(w.dtype)
        safe = torch.where(scale > 0, scale, 1.0).float()
        q = ((groups / safe[..., None]).round().clamp(-7, 7).int() + 8).reshape(w.shape[0], -1, 8)
        shifts = torch.arange(8, device=w.device, dtype=torch.int32) * 4
        return ((q << shifts).sum(-1, dtype=torch.int32), scale)
    if bits == 3:
        return quantize_lut3_weights(w)
    if bits == 2:
        return quantize_lut2(w)
    raise ValueError("unsupported precision")


def _restore(t: tuple[Tensor, ...], bits: int) -> Tensor:
    if bits == 16:
        return t[0]
    if bits == 8:
        return (t[0].float() * t[1]).bfloat16()
    if bits == 4:
        shifts = torch.arange(8, device=t[0].device, dtype=torch.int32) * 4
        q = ((t[0][..., None] >> shifts) & 15) - 8
        return (
            (q.reshape(t[0].size(0), -1, 128) * t[1][..., None].float()).flatten(1).to(t[1].dtype)
        )
    if bits == 3:
        return dequantize_lut3_weights(t[0], t[1], t[2])
    if bits == 2:
        return dequantize_lut2(*t)
    raise ValueError("unsupported precision")


def _stride(nbytes: int) -> int:
    # Align every view for 128-bit loads, including short scales and bias vectors.
    return (nbytes + 15) // 16 * 16


def _allocation_unit() -> int:
    """Observe the allocator rounding in the idle conversion process."""
    torch.cuda.init()
    before = torch.cuda.memory_allocated()
    tiny = torch.empty(1, dtype=torch.uint8, device="cuda")
    unit = torch.cuda.memory_allocated() - before
    del tiny
    return max(1, unit)


def _recipe(bits: int, group: tuple[Tensor, ...]) -> dict[str, str | int]:
    """A versioned, explicit layout contract, independent of future profile defaults."""
    layout, scale, group_size, table = {
        16: ("bf16", "none", 0, "none"),
        8: ("e4m3fn", "fp32-row", 0, "none"),
        4: ("int4-offset8-lsb-k", "bf16-group", 128, "none"),
        3: ("lut3-32x3-lsb-k", "bf16-group", 128, "scalar8-f32-v1"),
        2: ("lut2-byte4-k", "bf16-group", 128, "vector256x4-bf16-v1"),
    }[bits]
    return {
        "format": f"A{bits}",
        "layout": layout,
        "group": group_size,
        "scale": scale,
        "codebook": table,
        "rotation": "none",
        "fallback": "torch",
        "bytes": sum(t.nbytes for t in group),
    }


def _checkpoint_id(
    manifest: Mapping[str, tuple[int, tuple[int, ...], int]],
    aliases: Mapping[str, str],
    tensors: Mapping[str, Tensor],
) -> str:
    """Identify the ordered packed checkpoint, including ties and tensor contents."""
    digest = hashlib.sha256(json.dumps([list(manifest.items()), sorted(aliases.items())]).encode())
    for tensor in tensors.values():
        # The byte view borrows the contiguous CPU storage, even for large embeddings.
        raw = tensor.detach().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(raw))
    return digest.hexdigest()


def quantize_checkpoint(
    weights: Mapping[str, Tensor],
    output: Path,
    *,
    quant: str | None = None,
    budget: WeightBudget | None = None,
    calibration: Mapping[str, Tensor] | None = None,
    min_routes: int = 16,
    fit_cuda_arena: bool = False,
) -> CheckpointReport:
    """Write a packed archive. Without X, rank eligible modules by squared weight error.

    Calibration keys are parameter names. Each expert receives only its routed rows.
    Non-matrices, embeddings and output heads stay BF16. Input must be dense floating point.
    """
    if not weights or (quant is None and budget is None):
        raise ValueError("provide weights and a profile or a VRAM budget")
    if quant is not None and quant not in ("A16", "A8", "A4", "A3", "A2"):
        raise ValueError(f"unsupported profile {quant}")
    floor = int(quant[1:]) if quant else 0
    unit = _allocation_unit() if fit_cuda_arena else 1
    unique: dict[str, Tensor] = {}
    aliases: dict[str, str] = {}
    owners: dict[tuple[object, ...], str] = {}
    for name, w in weights.items():
        if (
            not name
            or not w.is_floating_point()
            or not w.numel()
            or not torch.isfinite(w).all().item()
        ):
            raise ValueError(f"invalid input tensor {name}")
        key = (w.device, w.dtype, w.data_ptr(), tuple(w.shape), tuple(w.stride()))
        if key in owners:
            aliases[name] = owners[key]
        else:
            owners[key] = name
            unique[name] = w.detach().cpu().bfloat16()
            if not torch.isfinite(unique[name]).all().item():
                raise ValueError(f"input out of BF16 range for {name}")
    routes: dict[str, int] = {}
    groups: dict[str, tuple[QuantChoice, ...]] = {}
    for name, w in unique.items():
        x = calibration.get(name) if calibration is not None else None
        expert = "experts." in name
        count = (0 if x is None else x.size(0)) if expert else None
        if count is not None:
            routes[name] = count
        fixed = (
            w.ndim != 2
            or not name.endswith(".weight")
            or "embed" in name
            or "lm_head" in name
            or name in aliases.values()
        )
        if fixed or (count is not None and count < min_routes):
            cost = _stride(w.nbytes) if fit_cuda_arena else w.nbytes
            groups[name] = (QuantChoice(None, cost, 0.0, count),)
            continue
        bits_list = [b for b in (16, 8, 4, 3, 2) if b >= floor] if budget else [floor]
        options: list[QuantChoice] = []
        for bits in bits_list:
            fmt = profile_format(bits)
            if bits < 8 and w.size(1) % 128:
                if budget:
                    continue
                raise ValueError(f"unsupported packed shape for {name}")
            ledger = quant_bytes(w.size(0), w.size(1), fmt)
            size = ledger.total
            if fit_cuda_arena:
                size = sum(
                    _stride(b) for b in (ledger.payload, ledger.scales, ledger.table, ledger.zeros)
                )
            loss = 0.0
            if budget and fmt:
                restored = _restore(_pack(w, bits), bits)
                loss = (
                    sensitivity(w, restored, x.cpu())
                    if x is not None
                    else float((w.float() - restored.float()).square().sum().item())
                )
            options.append(QuantChoice(fmt, size, loss, count))
        groups[name] = tuple(options)
    available = budget.available if budget else sum(group[0].nbytes for group in groups.values())
    if fit_cuda_arena and budget:
        minimum = sum(min(c.nbytes for c in group) for group in groups.values())
        need = ((minimum + unit - 1) // unit) * unit
        if need > available:
            raise ValueError(
                f"need {need} bytes, available {available}, short by {need - available} bytes"
            )
        available -= available % unit
    plan = solve_quant_plan(groups, available, floor=floor, min_routes=min_routes)
    plan.validate({name: tuple(w.shape) for name, w in unique.items()})
    tensors: dict[str, Tensor] = {}
    manifest: dict[str, tuple[int, tuple[int, ...], int]] = {}
    recipes: dict[str, dict[str, str | int]] = {}
    for i, (name, w) in enumerate(unique.items()):
        recipe = plan.format_for(name)
        bits = recipe.bits if recipe else 16
        packed = _pack(w, bits)
        actual = sum(_stride(t.nbytes) if fit_cuda_arena else t.nbytes for t in packed)
        if actual != next(c.nbytes for c in groups[name] if c.bits == bits):
            raise ValueError("packed byte count mismatch")
        manifest[name] = (bits, tuple(w.shape), len(packed))
        recipes[name] = _recipe(bits, packed)
        tensors.update(
            {
                f"{i}.{j}": tensor.clone(memory_format=torch.contiguous_format)
                if bits == 16
                else tensor.contiguous()
                for j, tensor in enumerate(packed)
            }
        )
    resident = sum(t.nbytes for t in tensors.values())
    with output.open("xb") as handle:
        torch.save(
            {
                "version": plan.version,
                "checkpoint_id": _checkpoint_id(manifest, aliases, tensors),
                "manifest": manifest,
                "recipes": recipes,
                "aliases": aliases,
                "tensors": tensors,
            },
            handle,
        )
    # Packed load copies directly from CPU, with no temporary GPU tensor.
    return CheckpointReport(
        plan,
        output.stat().st_size,
        resident,
        resident,
        sum(w.numel() for w in unique.values()),
        routes,
    )


def _check_layout(bits: int, shape: tuple[int, ...], group: tuple[Tensor, ...]) -> None:
    """Reject layout substitutions even if the total number of bytes is identical."""
    fmt = profile_format(bits)
    if any(d <= 0 for d in shape) or (fmt and len(shape) != 2):
        raise ValueError("invalid packed checkpoint shape")
    layout: tuple[tuple[torch.dtype, tuple[int, ...]], ...]
    bf = torch.bfloat16
    if fmt is None:
        layout = ((bf, shape),)
    else:
        n, k = shape
        quant_bytes(n, k, fmt)
        if bits == 8:
            layout = ((torch.float8_e4m3fn, shape), (torch.float32, (n, 1)))
        elif bits == 4:
            layout = ((torch.int32, (n, k // 8)), (bf, (n, k // 128)))
        elif bits == 3:
            layout = ((torch.int32, (n, 3 * (k // 32))), (bf, (n, k // 128)), (torch.float32, (8,)))
        else:
            layout = ((torch.uint8, (n, k // 4)), (bf, (n, k // 128)), (bf, (256, 4)))
    if len(group) != len(layout) or any(
        t.dtype != dtype or tuple(t.shape) != dims or not t.is_contiguous()
        for t, (dtype, dims) in zip(group, layout, strict=True)
    ):
        raise ValueError("invalid packed checkpoint layout")


def _read_archive(path: Path) -> tuple[dict[str, tuple[int, tuple[Tensor, ...]]], dict[str, str]]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["version"] != 1:
        raise ValueError("unsupported QuantPlan version")
    manifest = cast("dict[str,tuple[int,tuple[int,...],int]]", data["manifest"])
    tensors = cast("dict[str,Tensor]", data["tensors"])
    aliases = cast("dict[str,str]", data["aliases"])
    recipes = cast("dict[str,dict[str,str|int]] | None", data.get("recipes"))
    if (recipes is None) != ("checkpoint_id" not in data):
        raise ValueError("incomplete checkpoint metadata")
    if recipes is not None and recipes.keys() != manifest.keys():
        raise ValueError("invalid checkpoint recipe names")
    if not manifest or any(a in manifest or b not in manifest for a, b in aliases.items()):
        raise ValueError("invalid checkpoint manifest or aliases")
    result: dict[str, tuple[int, tuple[Tensor, ...]]] = {}
    for i, (name, (bits, shape, n)) in enumerate(manifest.items()):
        if not name or not 1 <= n <= 3:
            raise ValueError("invalid checkpoint record")
        try:
            group = tuple(tensors[f"{i}.{j}"] for j in range(n))
        except KeyError as exc:
            raise ValueError("missing checkpoint tensor") from exc
        _check_layout(bits, shape, group)
        if recipes is not None and recipes[name] != _recipe(bits, group):
            raise ValueError("invalid checkpoint recipe")
        result[name] = (bits, group)
    if sum(len(g) for _, g in result.values()) != len(tensors):
        raise ValueError("unexpected checkpoint tensor")
    if recipes is not None and data["checkpoint_id"] != _checkpoint_id(manifest, aliases, tensors):
        raise ValueError("packed checkpoint identity mismatch")
    return result, aliases


def read_quant_plan(path: Path) -> QuantPlan:
    """Rebuild exact per-weight rules from the versioned archive, including BF16 exceptions."""
    entries, _ = _read_archive(path)
    return QuantPlan(
        rules=tuple(
            ModuleQuantRule(re.escape(name), profile_format(bits))
            for name, (bits, _) in entries.items()
        )
    )


def reload_checkpoint(
    path: Path, *, device: str = "cpu", dense: bool = False
) -> dict[str, tuple[Tensor, ...]]:
    """Validate the complete CPU archive before copying any tensors to the target."""
    entries, aliases = _read_archive(path)
    result: dict[str, tuple[Tensor, ...]] = {}
    if not dense and torch.device(device).type == "cuda":
        # One device allocation avoids per-tensor rounding and transient device copies.
        size = sum(_stride(t.nbytes) for _, group in entries.values() for t in group)
        arena = torch.empty(size, device=device, dtype=torch.uint8)
        offset = 0
        for name, (_, group) in entries.items():
            views: list[Tensor] = []
            for t in group:
                view = arena.narrow(0, offset, t.nbytes).view(t.dtype).view(t.shape)
                views.append(view.copy_(t))
                offset += _stride(t.nbytes)
            result[name] = tuple(views)
    else:
        result = {
            name: (
                (_restore(group, bits).to(device),) if dense else tuple(t.to(device) for t in group)
            )
            for name, (bits, group) in entries.items()
        }
    for alias, source in aliases.items():
        result[alias] = result[source]
    return result


def measure_cuda_load(path: Path) -> tuple[int, int]:
    """Measure allocated and peak deltas for a packed load in an idle offline CUDA process.

    Resets process peak counters. Does not include context, cached blocks or serving buffers.
    """
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    loaded = reload_checkpoint(path, device="cuda")
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated() - before
    peak = torch.cuda.max_memory_allocated() - before
    del loaded
    return resident, peak
