"""Isolate K4/V2 record geometry on Qwen2.5-0.5B with WikiText-2.

The same BF16 projections, rotary embedding, paged kernels, window policy,
chunk size and graph are used for all arms. Load the local checkpoint and
raw test split only. No network, engine scheduling or sampling in timings.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import functional

from ayaka.kvcache.sealkv import SEALKV_K4V2_CODEC, SEALKV_V2_K4V2_CODEC, SealKVPool, SealKVSpec
from ayaka.ops.backends.cuda import kernels
from ayaka.utils.dtypes import DType

if TYPE_CHECKING:
    from collections.abc import Callable

    from pair_experiments import GroupedRecords


def timings(fn: Callable[[], None], iters: int, reciprocal: bool = False) -> dict[str, object]:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            fn()
        for _ in range(10):
            graph.replay()
        runs = []
        for _ in range(7):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(iters):
                graph.replay()
            b.record()
            b.synchronize()
            ms = a.elapsed_time(b) / iters
            runs.append(1000 / ms if reciprocal else 1000 * ms)
    return {"runs": runs, "median": statistics.median(runs), "low": min(runs), "high": max(runs)}


class Qwen:
    """Layerwise teacher forcing. Never let an early query see a future sealed mean."""

    def __init__(self, root: Path, length: int, chunk: int) -> None:
        self.variant = ""
        self.grouped: GroupedRecords | None = None
        self.metrics = []
        self.weights = load_file(str(root / "model.safetensors"), device="cuda:0")
        self.embed = self.weights["model.embed_tokens.weight"]
        if not (self.embed.shape == (151936, 896) and self.embed.dtype == torch.bfloat16):
            raise RuntimeError("benchmark precondition failed")
        self.length = length
        positions = torch.arange(length, device="cuda", dtype=torch.int32)
        inv = 1.0 / (1e6 ** (torch.arange(0, 64, 2, device="cuda").float() / 64))
        angles = (positions[:, None] * inv).repeat(1, 2)
        self.cos = angles.cos()[:, None].bfloat16()
        self.sin = angles.sin()[:, None].bfloat16()
        self.blocks = length // 16
        self.to_seal = torch.arange(9, self.blocks - 16, device="cuda", dtype=torch.int32)
        self.chunk = chunk
        self.positions = positions
        self.lens = positions.new_tensor([length])
        self.rows = torch.zeros_like(positions)
        self.raw = torch.arange(1, self.blocks + 1, device="cuda", dtype=torch.int32)[None, :]
        self.plans = []
        for start in range(0, length, chunk):
            stop = start + chunk
            # Freeze the raw window at the start of this chunk.
            table = self.raw.clone()
            table[:, 8 : max(8, start // 16 - 16)] *= -1
            self.plans.append((slice(start, stop), table))
        self.final = self.raw.clone()
        self.final[:, 8:-17] *= -1
        self.qkv = []
        for layer in range(24):
            root_key = f"model.layers.{layer}.self_attn."
            self.qkv.append(
                tuple(
                    torch.cat([self.weights.pop(root_key + p + "_proj." + k) for p in "qkv"])
                    for k in ("weight", "bias")
                )
            )

    def fold_values(self, signs: Tensor) -> None:
        """Modify V/O once, before the first raw page of the folded arm is written."""
        from pair_experiments import fold_vo

        angles = torch.arange(32, device=signs.device) * 2.39996323
        for layer, (w, b) in enumerate(self.qkv):
            key = f"model.layers.{layer}.self_attn.o_proj.weight"
            wv, bv, wo = fold_vo(
                w[-128:], b[-128:], self.weights[key], signs, angles, linear_gqa=True
            )
            if bv is None:
                raise RuntimeError("missing Qwen V bias")
            w[-128:].copy_(wv)
            b[-128:].copy_(bv)
            self.weights[key] = wo

    def forward(
        self,
        tokens: Tensor,
        pool: SealKVPool,
        *,
        raw: bool,
        decode: bool = False,
        measure: bool = False,
    ) -> tuple[Tensor, Tensor]:
        x = functional.embedding(tokens, self.embed)
        cos, sin = self.cos[-len(tokens) :], self.sin[-len(tokens) :]
        errors = torch.zeros(2, device="cuda", dtype=torch.float64)

        def rotate(y: Tensor) -> Tensor:
            lo, hi = y.chunk(2, -1)
            return y * cos + torch.cat((-hi, lo), dim=-1) * sin

        def norm(y: Tensor, name: str) -> Tensor:
            return (
                functional.rms_norm(y.float(), (896,), eps=1e-6).bfloat16()
                * self.weights[name + ".weight"]
            )

        for layer, (w, b) in enumerate(self.qkv):
            base = f"model.layers.{layer}."
            z = norm(x, base + "input_layernorm")
            q, k, v = functional.linear(z, w, b).view(-1, 18, 64).split((14, 2, 2), dim=1)
            q, k = rotate(q), rotate(k)
            buf = pool.buffers(layer)
            out = torch.empty_like(q)
            if decode:
                buf.raw_k[-1, -1].copy_(k[0])
                buf.raw_v[-1, -1].copy_(v[0])
                pool.decode_attend(
                    layer,
                    q,
                    self.raw if raw else self.final,
                    self.lens,
                    out,
                    scale=0.125,
                    num_splits=1,
                )
            else:
                buf.raw_k[1 : self.blocks + 1].view_as(k).copy_(k)
                buf.raw_v[1 : self.blocks + 1].view_as(v).copy_(v)
                if not raw or measure:
                    if self.variant:
                        from pair_experiments import trial

                        pk, pv = {"quad": (6, 6), "split": (7, 5)}.get(self.variant, (8, 4))
                        for data, p, is_k in ((buf.raw_k, pk, True), (buf.raw_v, pv, False)):
                            ids = self.to_seal.long()
                            original = data[ids]
                            if self.grouped is None:
                                restored, stats = trial(original, buf.signs, p, is_k, self.variant)
                            else:
                                role = int(not is_k)
                                self.grouped.write(layer, role, ids, original)
                                restored = self.grouped.read(layer, role, ids)
                                stats = original.new_zeros(3, dtype=torch.float32)
                                if measure:
                                    stats[0] = (
                                        (
                                            restored.float().norm(dim=-1)
                                            - original.float().norm(dim=-1)
                                        )
                                        .abs()
                                        .mean()
                                    )
                            data[ids + self.blocks] = restored
                            if measure:
                                self.metrics.append(stats)
                    else:
                        pool.seal_blocks(layer, self.to_seal, self.to_seal)
                for sl, table in self.plans:
                    if self.variant:
                        table = torch.where(table < 0, self.blocks - table, table)
                    pool.ragged_attend(
                        layer,
                        q[sl],
                        self.raw if raw else table,
                        self.lens,
                        self.rows[sl],
                        self.positions[sl],
                        out[sl],
                        scale=0.125,
                    )
                    if measure and sl.start > 384:
                        compressed = torch.empty_like(out[sl])
                        pool.ragged_attend(
                            layer,
                            q[sl],
                            table,
                            self.lens,
                            self.rows[sl],
                            self.positions[sl],
                            compressed,
                            scale=0.125,
                        )
                        errors[0] += (compressed.float() - out[sl].float()).square().sum()
                        errors[1] += out[sl].float().square().sum()
            x = x + functional.linear(
                out.flatten(1), self.weights[base + "self_attn.o_proj.weight"]
            )
            z = norm(x, base + "post_attention_layernorm")
            mlp = base + "mlp."
            gate = functional.silu(functional.linear(z, self.weights[mlp + "gate_proj.weight"]))
            up = functional.linear(z, self.weights[mlp + "up_proj.weight"])
            x = x + functional.linear(gate * up, self.weights[mlp + "down_proj.weight"])
        return norm(x, "model.norm"), errors


@torch.inference_mode()
def main() -> None:
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument(
        "--extended", action="store_true", help="compare grouping and V/O folding separately"
    )
    parser.add_argument("--windows", type=int, default=1)
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--chunk", type=int, default=128)
    args = parser.parse_args()
    if args.length % args.chunk or args.chunk % 16 or args.length <= 384 + args.chunk:
        parser.error("need aligned chunks and at least one chunk after the raw window")
    if not (kernels.has_sealkv_pairs()):
        raise RuntimeError("benchmark precondition failed")
    root = args.directory / "qwen"
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokens = tokenizer.encode(
        (args.directory / "wikitext-2-raw-test.txt").read_text(encoding="utf8"),
        add_special_tokens=False,
    ).ids
    ids = torch.tensor(tokens, device="cuda")
    model = Qwen(root, args.length, args.chunk)
    windows = args.windows or len(tokens) // args.length
    if not (0 < windows <= len(tokens) // args.length):
        raise RuntimeError("benchmark precondition failed")
    print(
        json.dumps(
            {
                "windows": windows,
                "length": args.length,
                "chunk": args.chunk,
                "tokens": len(tokens),
                "scored": windows * (args.length - 1),
            }
        ),
        flush=True,
    )
    if args.ablate or args.extended:
        from pair_experiments import GroupedRecords, LayerGroups

        variants = (
            "exact",
            "rotation",
            "scale",
            "rot_scale",
            "rot_scale_re",
            "rot_lsq",
            "rot_knorm",
            "cand4",
            "quad",
            "split",
        )
        if args.extended:
            variants = ("exact", "grouped", "rotation", "folded")
        for variant in variants:
            model.variant = variant
            model.metrics.clear()
            spec = SealKVSpec(24, 2, 64, DType.BF16, codec=SEALKV_V2_K4V2_CODEC)
            pool = SealKVPool(spec, 2 * model.blocks + 1, model.blocks + 1, device="cuda")
            signs = pool.buffers(0).signs
            model.grouped = None
            if variant == "grouped":
                groups = LayerGroups(((8, 4), (7, 5), (6, 6)) * 8)
                model.grouped = GroupedRecords(groups, signs, spec.seed, 2, model.blocks + 1)
            if variant == "folded":
                model.fold_values(signs)
            _, err = model.forward(ids[: args.length], pool, raw=True, measure=True)
            stats = torch.stack(model.metrics).reshape(24, 2, 3).mean(0)
            nll = torch.zeros((), device="cuda", dtype=torch.float64)
            for x in ids[: windows * args.length].split(args.length):
                y, _ = model.forward(x, pool, raw=False)
                for part, target in zip(y[:-1].split(64), x[1:].split(64), strict=True):
                    nll += functional.cross_entropy(
                        functional.linear(part, model.embed).float(), target, reduction="sum"
                    )
            print(
                json.dumps(
                    {
                        "variant": variant,
                        "attention_l2": math.sqrt((err[0] / err[1]).item()),
                        "ppl": math.exp(nll.item() / (windows * (args.length - 1))),
                        "k_norm_miss_mse": stats[0].tolist(),
                        "v_norm_miss_mse": stats[1].tolist(),
                    }
                ),
                flush=True,
            )
        return
    for mode in ("raw", SEALKV_K4V2_CODEC, SEALKV_V2_K4V2_CODEC):
        raw = mode == "raw"
        spec = SealKVSpec(24, 2, 64, DType.BF16, codec=SEALKV_K4V2_CODEC if raw else mode)
        pool = SealKVPool(spec, model.blocks + 1, model.blocks + 1, device="cuda")
        x = ids[: args.length]
        _, err = model.forward(x, pool, raw=True, measure=not raw)
        if not raw and not (err[1].item() > 0):
            raise RuntimeError("benchmark precondition failed")

        def decode(x: Tensor = x, pool: SealKVPool = pool, raw: bool = raw) -> None:
            y, _ = model.forward(x[-1:], pool, raw=raw, decode=True)
            functional.linear(y, model.embed).argmax(-1)

        def seal(pool: SealKVPool = pool) -> None:
            pool.seal_blocks_all_layers(model.to_seal, model.to_seal)

        speed = timings(decode, 12, True)
        latency = timings(seal, 100) if not raw else None
        nll = torch.zeros((), device="cuda", dtype=torch.float64)
        for i, x in enumerate(ids[: windows * args.length].split(args.length)):
            y, _ = model.forward(x, pool, raw=raw)
            for part, target in zip(y[:-1].split(64), x[1:].split(64), strict=True):
                nll += functional.cross_entropy(
                    functional.linear(part, model.embed).float(), target, reduction="sum"
                )
            if (i + 1) % 16 == 0:
                print(mode, i + 1, math.exp(nll.item() / ((i + 1) * (args.length - 1))), flush=True)
        print(
            json.dumps(
                {
                    "mode": mode,
                    "attention_l2": 0 if raw else math.sqrt((err[0] / err[1]).item()),
                    "ppl": math.exp(nll.item() / (windows * (args.length - 1))),
                    "seal_us": latency,
                    "decode_tps": speed,
                    "blocks": model.to_seal.numel(),
                    "peak": torch.cuda.max_memory_allocated(),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
