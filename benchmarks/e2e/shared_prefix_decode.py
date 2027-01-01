"""Decode speed of requests that share a long beginning, with or without ``share_prefix_reads``.

Every request is the same ``--common`` tokens of source code and a question of its own; the prefix
cache keeps the common part once. The time of a run with 2 new tokens is taken off that of a run
with ``--tokens`` more, which leaves the decode steps. One process measures one setting, and
``--json`` also keeps the greedy tokens, to compare two of them.

    uv run python benchmarks/e2e/shared_prefix_decode.py Qwen/Qwen3-8B-FP8
    uv run python benchmarks/e2e/shared_prefix_decode.py Qwen/Qwen3-8B-FP8 --share
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _machine import machine, write

from ayaka.configs.cache import CacheConfig
from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.params import SamplingParams
from ayaka.engine.llm import LLM
from ayaka.utils.dtypes import DType

ENGINE = Path(__file__).resolve().parents[2] / "python" / "ayaka" / "engine"


def _prompts(tokenizer: Any, common: int, count: int) -> list[tuple[int, ...]]:
    text = "\n".join(path.read_text(encoding="utf-8") for path in sorted(ENGINE.glob("*.py")))
    beginning = tokenizer.encode(text)[:common]
    if len(beginning) < common:
        raise SystemExit(f"the source code has only {len(beginning)} tokens")
    ask = "\n\nQuestion {0}: what does function number {0} in this file do? Answer in detail:"
    return [(*beginning, *tokenizer.encode(ask.format(index))) for index in range(count)]


def main() -> None:
    def numbers(text: str) -> tuple[int, ...]:
        return tuple(int(part) for part in text.split(","))

    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("model")
    parser.add_argument("--share", action="store_true", help="turn share_prefix_reads on")
    parser.add_argument("--kv-dtype", choices=("auto", "fp8"), default="auto")
    parser.add_argument("--backends", default="cuda,triton,torch")
    parser.add_argument("--requests", type=numbers, default=(1, 8, 16))
    parser.add_argument("--common", type=int, default=16000)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--json")
    args = parser.parse_args()

    most = max(args.requests)
    config = EngineConfig(
        source=ModelSourceConfig(args.model),
        device=DeviceConfig(
            device="cuda",
            dtype=DType.BF16,
            backends=tuple(args.backends.split(",")),
            graph_buckets=tuple(sorted({1, *args.requests})),
            share_prefix_reads=args.share,
        ),
        cache=CacheConfig(kv_dtype=args.kv_dtype, kv_reserve_tokens=args.common + 4096),
        scheduler=SchedulerConfig(max_running=most, max_tokens_per_step=2048),
    )
    from transformers import AutoTokenizer  # type: ignore[import-untyped]

    tokenizer: Any = AutoTokenizer.from_pretrained(args.model)  # type: ignore[no-untyped-call]
    prompts = _prompts(tokenizer, args.common, most)
    results: list[dict[str, Any]] = []
    with LLM.from_config(config) as llm:

        def run(count: int, tokens: int) -> tuple[float, list[list[int]]]:
            params = SamplingParams(max_tokens=tokens, temperature=0.0, ignore_eos=True)
            start = time.perf_counter()
            outputs = llm.generate(prompts[:count], params)
            seconds = time.perf_counter() - start
            return seconds, [[int(t) for t in out.outputs[0].token_ids] for out in outputs]

        run(1, 2)  # fills the prefix cache
        run(most, 2)
        for count in args.requests:
            rates: list[float] = []
            tokens: list[list[int]] = []
            for _ in range(args.rounds):
                short, _ = run(count, 2)
                long, tokens = run(count, 2 + args.tokens)
                rates.append(args.tokens * count / (long - short))
            results.append({"requests": count, "tokens_per_second": rates, "tokens": tokens})
            shown = ", ".join(f"{rate:.1f}" for rate in rates)
            print(f"{count} requests, share {args.share}: {shown} tok/s together", flush=True)
    if args.json:
        write({"machine": machine(), "settings": vars(args), "results": results}, args.json)


if __name__ == "__main__":
    main()
