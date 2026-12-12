"""Compare eager fused and cached decode on identical synthetic weights and routes.

Run with uv run python -m benchmarks.memory.bench_expert_pool. This measures MoE
blocks alone. All resident weights are retained as a correctness reference.
"""

from __future__ import annotations

import argparse
from functools import partial
from typing import Any

import torch
from benchmarks._machine import machine, write
from benchmarks.memory._timing import positive, summary, timings_us

from ayaka.layers.ffn.moe import MoEBlock
from ayaka.memory.expert_pool import ExpertPool
from ayaka.ops.backend import load_backend
from ayaka.utils.dtypes import DType


@torch.inference_mode()
def run(args: argparse.Namespace) -> dict[str, Any]:
    cuda = args.device == "cuda"
    dtype = torch.bfloat16 if cuda else torch.float32
    ops = load_backend(["torch"], device=args.device, dtype=DType.BF16 if cuda else DType.FP32)
    generator = torch.Generator().manual_seed(args.seed)

    def block(pool: ExpertPool | None) -> MoEBlock:
        return MoEBlock(
            args.hidden,
            args.inner,
            args.experts,
            args.top_k,
            renormalize=True,
            ops=ops,
            dtype=dtype,
            device=args.device,
            expert_pool=pool,
        )

    resident = [block(None) for _ in range(args.layers)]
    for layer in resident:
        for p in layer.parameters():
            p.copy_(torch.randn(p.shape, generator=generator) / p.shape[-1] ** 0.5)
    inputs = torch.randn(args.tokens, 1, args.hidden, generator=generator).to(
        device=args.device, dtype=dtype
    )

    def replay(layers: list[MoEBlock]) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        for x in inputs:
            for layer in layers:
                x = layer(x)
                outputs.append(x)
        return outputs

    baseline = replay(resident)
    measurements: list[dict[str, Any]] = []
    for capacity in args.slots:
        pool = ExpertPool(capacity, args.hidden, args.inner, dtype=dtype, device=args.device)
        cached = [block(pool) for _ in resident]
        for src, dst in zip(resident, cached, strict=True):
            dst.load_state_dict(src.state_dict())
        for actual, expected in zip(replay(cached), baseline, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        cold_bytes = pool.uploaded_bytes
        hits, misses = pool.hits, pool.misses
        replay(cached)
        hits, misses = pool.hits - hits, pool.misses - misses
        times = timings_us(
            {"fused": partial(replay, resident), "offload": partial(replay, cached)},
            repeats=args.repeats,
            steps=1,
            cuda=cuda,
        )
        measurements.append(
            {
                "slots": capacity,
                "slot_bytes": pool.bytes_per_slot,
                "cold_weight_bytes": cold_bytes,
                "warm_hit_rate": hits / (hits + misses),
                "warm_weight_bytes_per_token": misses * pool.bytes_per_slot / args.tokens,
                "us_per_token": {
                    name: summary([us / args.tokens for us in runs]) for name, runs in times.items()
                },
            }
        )
    return {"machine": machine(), "config": vars(args), "dtype": str(dtype), "runs": measurements}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--layers", type=positive, default=2)
    parser.add_argument("--experts", type=positive, default=16)
    parser.add_argument("--top-k", type=positive, default=4)
    parser.add_argument("--hidden", type=positive, default=2048)
    parser.add_argument("--inner", type=positive, default=1024)
    parser.add_argument("--tokens", type=positive, default=8)
    parser.add_argument("--slots", nargs="+", type=positive, default=[4, 16, 32])
    parser.add_argument("--repeats", type=positive, default=7)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--out")
    args = parser.parse_args()
    write(run(args), args.out)


if __name__ == "__main__":
    main()
