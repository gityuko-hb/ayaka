"""What a few prompt tokens cost the requests that are decoding.

One request decodes. A second one brings a long prompt, which is computed ``n`` tokens at a time,
and the gaps between the tokens of the first request are measured. ``--composer`` says how the
prompt tokens reach the device:

* ``strict_split``: in a prefill step of their own, one between every two decode steps;
* ``mixed_budget``: in the step that also carries the decode row.

``n = 0`` is the first request alone. The chunk size is set from outside, so neither composer's own
choice of it plays a part. One process measures one way of running the engine; compare several:

    uv run python benchmarks/engine/mixed_step_costs.py --model Qwen/Qwen3-8B \
        --composer strict_split
    uv run python benchmarks/engine/mixed_step_costs.py --model Qwen/Qwen3-8B \
        --composer mixed_budget --graph piecewise
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _machine import machine, write

from ayaka.configs.cache import CacheConfig
from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.params import SamplingParams
from ayaka.core.request import GenerateRequest
from ayaka.core.types import RequestId
from ayaka.engine.build import build_engine
from ayaka.scheduler import composer as composer_module
from ayaka.scheduler import scheduler as scheduler_module
from ayaka.utils.dtypes import DType

if TYPE_CHECKING:
    from ayaka.engine.core import EngineCore

#: Gaps left out after the chunk size changed: the first steps of a size may capture a graph.
_SETTLE = 4


def _engine(args: argparse.Namespace) -> EngineCore:
    return build_engine(
        EngineConfig(
            source=ModelSourceConfig(args.model),
            device=DeviceConfig(
                device="cuda",
                dtype=DType.from_str(args.dtype),
                backends=tuple(args.backends.split(",")),
                cuda_graph=False if args.graph == "none" else None,
                piecewise_graph=args.graph == "piecewise",
            ),
            cache=CacheConfig(block_size=16, memory_ratio=args.memory_ratio),
            scheduler=SchedulerConfig(
                max_running=args.decoding + 1,
                max_tokens_per_step=args.max_tokens_per_step,
                max_consecutive_prefills=1,
                step_composer=args.composer,
                # Far above any step: the chunk is what the token budget leaves.
                tpot_slo_ms=1e9 if args.composer == "mixed_budget" else None,
            ),
            max_model_len=args.max_model_len,
        )
    )


def _request(name: str, tokens: int, output: int, rng: random.Random) -> GenerateRequest:
    return GenerateRequest(
        request_id=RequestId(name),
        prompt=tuple(rng.randint(1000, 20_000) for _ in range(tokens)),
        sampling=SamplingParams(temperature=0.0, max_tokens=output, ignore_eos=True),
    )


def _limit(scheduler: Any, tokens: int) -> None:
    """Set the token budget of a step, and what is left of it after running out of memory."""
    scheduler._budget = scheduler._effective_budget = tokens


def _gaps(engine: EngineCore, chunk: int, count: int, args: argparse.Namespace) -> list[float]:
    """Milliseconds between the tokens of the first request while ``chunk`` tokens go along."""
    scheduler: Any = engine.scheduler
    prefill = RequestId(f"prompt-{chunk}")
    if chunk:
        rng = random.Random(chunk)  # noqa: S311  # prompts, not security
        engine.add_request(
            _request(prefill, min(chunk * (count + _SETTLE + 4), args.longest_prompt), 1, rng),
            stream=True,
        )
        _limit(scheduler, chunk + (args.decoding if args.composer == "mixed_budget" else 0))
    gaps: list[float] = []
    last = None
    while len(gaps) < count + _SETTLE:
        outputs = engine.step()
        now = time.perf_counter()
        if any(out.request_id == "decode-0" and out.outputs[0].token_ids for out in outputs):
            if last is not None:
                gaps.append(1000.0 * (now - last))
            last = now
        if chunk and scheduler.get(prefill) is None:
            break  # the prompt is done; what follows is not this chunk size any more
    if chunk:
        engine.abort(prefill)
        _limit(scheduler, args.max_tokens_per_step)
        for _ in range(3):
            engine.step()
    return gaps[_SETTLE:-1]


def main(argv: list[str] | None = None) -> int:
    """Measure one way of running the engine and print one row per chunk size."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--backends", default="cuda,torch")
    parser.add_argument(
        "--composer", choices=("strict_split", "mixed_budget"), default="mixed_budget"
    )
    parser.add_argument("--graph", choices=("decode", "piecewise", "none"), default="decode")
    parser.add_argument("--chunks", default="16,32,64,128,256,512")
    parser.add_argument("--gaps", type=int, default=40, help="gaps measured per chunk size")
    parser.add_argument("--decoding", type=int, default=1, help="requests that decode")
    parser.add_argument("--prompt", type=int, default=1024, help="their prompt tokens")
    parser.add_argument("--longest-prompt", type=int, default=12_288)
    parser.add_argument("--max-tokens-per-step", type=int, default=8192)
    parser.add_argument("--max-model-len", type=int, default=16_384)
    parser.add_argument("--memory-ratio", type=float, default=0.9)
    parser.add_argument("--out")
    args = parser.parse_args(argv)

    # Chunks of exactly the size asked for: the planners round them down to whole blocks.
    for module in (composer_module, scheduler_module):
        vars(module)["next_chunk"] = lambda length, computed, budget, *_: min(
            length - computed, budget
        )
    engine = _engine(args)
    rows: list[dict[str, Any]] = []
    try:
        rng = random.Random(0)  # noqa: S311  # prompts, not security
        for index in range(args.decoding):
            output = args.max_model_len - args.prompt
            engine.add_request(_request(f"decode-{index}", args.prompt, output, rng), stream=True)
        for _ in range(args.decoding + 8):
            engine.step()
        # The run without a prompt is measured first and last: the decoding request grows.
        for chunk in (0, *(int(c) for c in args.chunks.split(",") if c), 0):
            gaps = sorted(_gaps(engine, chunk, args.gaps, args))
            row = {
                "chunk": chunk,
                "gaps": len(gaps),
                "p50_ms": round(statistics.median(gaps), 2),
                "p99_ms": round(gaps[min(len(gaps) - 1, int(0.99 * len(gaps)))], 2),
            }
            rows.append(row)
            print(json.dumps(row), file=sys.stderr, flush=True)
    finally:
        engine.shutdown()
    result = {"settings": {k: str(v) for k, v in vars(args).items()}, "rows": rows}
    write({**result, "machine": machine()}, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
