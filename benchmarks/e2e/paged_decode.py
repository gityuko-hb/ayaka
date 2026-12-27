"""Decode speed after a long prompt, with the experts of an MoE model paged from host memory.

One engine loads the model once and serves ``--repeat`` prompts one after the other. Each prompt is
``--prompt-tokens`` tokens of real text (``--text``, one or more UTF-8 files; every prompt starts
at another place). The decode speed is taken between the first and the last token of a greedy answer
of ``--tokens`` tokens, so it holds no prefill. Every row also has what the expert pool did during
the decode, per token. ``--drafts N`` drafts with the model's own prediction layer.

    uv run python benchmarks/e2e/paged_decode.py --model Qwen/Qwen3.6-35B-A3B-FP8 \
        --text book.txt --prompt-tokens 32768 --slots 5500 --host-threads 5 --drafts 2
"""

from __future__ import annotations

import argparse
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
from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.configs.speculative import SpeculativeConfig
from ayaka.core.params import SamplingParams
from ayaka.core.request import GenerateRequest
from ayaka.core.types import RequestId
from ayaka.engine.build import build_engine
from ayaka.layers.ffn.moe import paged_experts
from ayaka.model_loader.source import resolve_source
from ayaka.utils.dtypes import DType
from tokenizers import Tokenizer

if TYPE_CHECKING:
    from ayaka.engine.core import EngineCore

_POOL = ("misses", "hits", "evictions", "uploaded_bytes")
_REPLAY = ("runs", "host_experts", "admitted", "wait_seconds", "compute_seconds", "host_seconds")


def _counters(engine: EngineCore) -> dict[str, float]:
    pool = paged_experts(engine.runner.model)
    if pool is None:
        return {}
    stats = pool.stats()
    counters = {name: float(getattr(stats, name)) for name in _POOL}
    # A commit without the native replay is the "before" of a comparison.
    if hasattr(pool, "replay_stats"):
        replay = pool.replay_stats()
        counters |= {name: float(getattr(replay, name)) for name in _REPLAY}
    return counters


def _measure(engine: EngineCore, name: str, prompt: tuple[int, ...], tokens: int) -> dict[str, Any]:
    """Serve one prompt; the speed and the counters from its first token to its last."""
    params = SamplingParams(temperature=0.0, max_tokens=tokens, ignore_eos=True)
    request = GenerateRequest(request_id=RequestId(name), prompt=prompt, sampling=params)
    engine.add_request(request, stream=True)
    started = time.perf_counter()
    first = last = 0.0
    before: dict[str, float] = {}
    count = at_first = steps = 0
    ids: tuple[int, ...] = ()
    while engine.has_unfinished:
        for output in engine.step():
            if output.error is not None:
                raise RuntimeError(f"the request failed: {output.error}")
            ids += tuple(output.outputs[0].token_ids)  # only the tokens of this step
            count = len(ids)
        last = time.perf_counter()
        if at_first:
            steps += 1
        elif count:
            first, at_first, before = last, count, _counters(engine)
    drawn = count - at_first
    after = _counters(engine)
    return {
        "ttft_ms": round((first - started) * 1e3, 1),
        "tokens_per_s": round(drawn / (last - first), 2),
        "ms_per_token": round((last - first) / drawn * 1e3, 3),
        "tokens_per_step": round(drawn / steps, 3),
        "per_token": {name: round((after[name] - before[name]) / drawn, 6) for name in after},
        "ids": ids,
    }


def _config(args: argparse.Namespace) -> EngineConfig:
    context = args.prompt_tokens + args.tokens + 64
    options = {
        "paged_expert_lookahead": args.lookahead,
        "paged_expert_host_threads": args.host_threads,
        "expert_pin_mode": args.expert_pin_mode,
    }
    return EngineConfig(
        source=ModelSourceConfig(args.model, offline=args.offline),
        max_model_len=context,
        device=DeviceConfig(
            device="cuda",
            dtype=DType.BF16,
            backends=tuple(args.backends.split(",")),
            cuda_graph=True,
            graph_buckets=(1,),
            pruned_head=args.pruned_head,
        ),
        cache=CacheConfig(
            memory_ratio=args.memory_ratio,
            kv_reserve_tokens=context,
            prefix_cache=False,
            kv_dtype=args.kv_dtype,
        ),
        scheduler=SchedulerConfig(max_running=1, max_tokens_per_step=args.chunk),
        host_memory=HostMemoryConfig(
            paged_expert_slots=args.slots,
            expert_host_compute_max_rows=0,
            **{name: value for name, value in options.items() if value},
        ),
        speculative=SpeculativeConfig(
            enabled=args.drafts > 0,
            method="mtp",
            controller="fixed",
            max_draft_tokens=max(1, args.drafts),
            fixed_k=max(1, args.drafts),
            mtp_depth=max(1, args.drafts),
            mtp_vocab_limit=args.draft_vocab,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Decode speed with paged experts.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--offline", action="store_true", help="use the local Hub cache only")
    parser.add_argument("--text", type=Path, nargs="+", required=True, help="UTF-8 text files")
    parser.add_argument("--prompt-tokens", type=int, default=32768)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--slots", type=int, required=True, help="experts kept in VRAM")
    parser.add_argument("--host-threads", type=int, default=0, help="threads that run experts")
    parser.add_argument("--lookahead", type=int, default=0, help="layers to copy experts ahead")
    parser.add_argument("--expert-pin-mode", choices=("auto", "staging", "all"), default="all")
    parser.add_argument("--drafts", type=int, default=0, help="tokens the prediction layer drafts")
    parser.add_argument("--draft-vocab", type=int, default=0, help="rows of the draft head, 0: all")
    parser.add_argument("--pruned-head", action="store_true", help="index the output head")
    parser.add_argument("--kv-dtype", default="auto")
    parser.add_argument("--chunk", type=int, default=2048, help="prompt tokens per step")
    parser.add_argument("--memory-ratio", type=float, default=0.95)
    parser.add_argument("--backends", default="flashinfer,torch")
    parser.add_argument("--out")
    args = parser.parse_args()

    config = _config(args)
    # Not the engine's tokenizer service: it refuses a text longer than the context.
    vocabulary = Tokenizer.from_file(str(resolve_source(config.source) / "tokenizer.json"))
    text = "\n".join(path.read_text(encoding="utf-8") for path in args.text)
    ids = vocabulary.encode(text, add_special_tokens=False).ids
    spare = len(ids) - args.prompt_tokens
    if spare < args.repeat:
        parser.error(f"--text has {len(ids)} tokens, too few for the prompts")
    starts = [index * spare // args.repeat for index in range(args.repeat)]
    engine = build_engine(config)
    try:
        _measure(engine, "warm-up", tuple(ids[-512:]), 32)
        runs = [
            _measure(engine, f"run-{i}", tuple(ids[at : at + args.prompt_tokens]), args.tokens)
            for i, at in enumerate(starts)
        ]
        speeds = [run["tokens_per_s"] for run in runs]
        for run in runs:
            print({key: value for key, value in run.items() if key != "ids"}, file=sys.stderr)
        write(
            {
                "benchmark": "e2e/paged_decode",
                "options": {k: v for k, v in vars(args).items() if k not in ("text", "out")},
                "median_tokens_per_s": statistics.median(speeds),
                "lowest": min(speeds),
                "highest": max(speeds),
                "machine": machine(),
                "runs": runs,
            },
            args.out,
        )
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
