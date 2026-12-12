"""What the engine options of #156 change on the GPU of this machine, run by run.

Three workloads, each comparing the configs it is about. Every config builds its engine once per
pass, and passes alternate the configs (A B C D, A B C D, ...) so clock and thermal drift spread
over all of them. Every round is kept in the output, not only the medians.

``steady``
    ``N`` greedy requests of ``--tokens`` tokens start together, for each ``N`` of
    ``--concurrency``. Configs: the output thread and asynchronous scheduling, each off and on.
    Records the wall time of each round, the time to first token and the time per output token
    of every request, and the median schedule, step and output seconds of the engine's cycles.
    The token ids of every request are compared with the first config's: they must be equal.
``staggered``
    ``--concurrency``'s largest ``N`` requests decode while ``--arrivals`` requests with long
    prompts arrive one by one. Configs: mixed batches off and on. Records the time to first token
    of the arrivals and the time per output token of the decoding requests.
``shared-prefix``
    ``--groups`` long shared prefixes, requests interleaved across them, more requests than
    ``--max-running``. Configs: the ``fcfs`` and ``cache_aware`` queue policies. Records the time
    to first token, the share of prompt tokens read from the prefix cache, and the wall time.

Usage::

    uv run python benchmarks/e2e/engine_overlap.py Qwen/Qwen3-1.7B steady out.json
    uv run python benchmarks/e2e/engine_overlap.py Qwen/Qwen3-8B staggered out.json --passes 3
    # on main, the baseline of the "both off" config:
    uv run python benchmarks/e2e/engine_overlap.py Qwen/Qwen3-1.7B steady base.json \
        --configs "both off"
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import gc
import inspect
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _machine import machine, write

from ayaka.configs.cache import CacheConfig
from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import ConfigError
from ayaka.core.params import SamplingParams
from ayaka.core.request import GenerateRequest
from ayaka.core.types import RequestId
from ayaka.engine.async_llm import AsyncLLM
from ayaka.engine.build import build_engine
from ayaka.utils.dtypes import DType

if TYPE_CHECKING:
    from ayaka.metrics.stats import IterationStats

SENTENCE = (
    "write a short python function that parses a csv file and explains each step clearly "
    "then add tests for the empty file the quoted comma and the trailing newline cases"
)
WORDS = SENTENCE.split()


def text(seed: int, words: int) -> str:
    return " ".join(WORDS[(seed * 7 + k) % len(WORDS)] for k in range(words))


@dataclass(frozen=True)
class Config:
    name: str
    output_thread: bool | None = None
    async_scheduling: bool = False
    mixed_batches: bool = False
    policy: str = "fcfs"


CONFIGS: dict[str, tuple[Config, ...]] = {
    "steady": (
        Config("both off", output_thread=False),
        Config("output thread", output_thread=True),
        Config("async scheduling", output_thread=False, async_scheduling=True),
        Config("both on", output_thread=True, async_scheduling=True),
    ),
    "staggered": (Config("mixed off"), Config("mixed on", mixed_batches=True)),
    "shared-prefix": (Config("fcfs"), Config("cache_aware", policy="cache_aware")),
}


@dataclass
class Cycles:
    """A stat logger that keeps the host and step times of every engine cycle that ran a step."""

    schedule: list[float] = field(default_factory=list)
    step: list[float] = field(default_factory=list)
    output: list[float] = field(default_factory=list)

    def record(self, stats: IterationStats) -> None:
        if stats.step_seconds > 0:
            self.step.append(stats.step_seconds)
            schedule = getattr(stats, "schedule_seconds", None)
            if schedule is not None:
                self.schedule.append(schedule)
            output = getattr(stats, "output_seconds", None)
            if output is not None:
                self.output.append(output)

    def log(self) -> None:
        return None

    def reset(self) -> None:
        self.schedule.clear()
        self.step.clear()
        self.output.clear()

    def medians_ms(self) -> dict[str, float | None]:
        def med(xs: list[float]) -> float | None:
            return round(statistics.median(xs) * 1e3, 4) if xs else None

        return {
            "schedule_ms": med(self.schedule),
            "step_ms": med(self.step),
            "output_ms": med(self.output),
            "cycles": len(self.step),
        }


@dataclass
class Done:
    ttft: float
    tpot: float
    tokens: int
    prompt_tokens: int
    cached_tokens: int
    ids: tuple[int, ...]


async def generate(llm: AsyncLLM, rid: str, prompt: str, tokens: int) -> Done:
    sampling = SamplingParams(max_tokens=tokens, temperature=0.0, ignore_eos=True)
    started = time.perf_counter()
    first: float | None = None
    stream = await llm.add(
        GenerateRequest(request_id=RequestId(rid), prompt=prompt, sampling=sampling)
    )
    last = None
    ids: list[int] = []
    async for out in stream:
        if out.outputs and out.outputs[0].token_ids:
            if first is None:
                first = time.perf_counter()
            ids.extend(out.outputs[0].token_ids)
        last = out
    end = time.perf_counter()
    if last is None or not last.finished:
        raise RuntimeError(f"request {rid} ended without a finished output")
    if last.error is not None:
        raise RuntimeError(f"request {rid} failed: {last.error}")
    if len(ids) != tokens or last.usage.completion_tokens != tokens:
        raise RuntimeError(
            f"request {rid} expected {tokens} tokens, got {len(ids)} streamed "
            f"and {last.usage.completion_tokens} reported"
        )
    ttft = (first or end) - started
    tpot = (end - (first or end)) / max(len(ids) - 1, 1)
    return Done(
        ttft, tpot, len(ids), last.usage.prompt_tokens, last.usage.cached_tokens, tuple(ids)
    )


def _has_field(cls: type, name: str) -> bool:
    return name in {f.name for f in dataclasses.fields(cls)}


def engine_config(args: argparse.Namespace, cfg: Config) -> EngineConfig:
    """The config. Options at their default are not passed, so ``main`` before #156 runs too."""
    scheduler: dict[str, Any] = {"max_running": args.max_running}
    for name, value, default in (
        ("policy", cfg.policy, "fcfs"),
        ("mixed_batches", cfg.mixed_batches, False),
        ("async_scheduling", cfg.async_scheduling, False),
    ):
        if value != default:
            if not _has_field(SchedulerConfig, name):
                raise SystemExit(
                    f"this checkout has no SchedulerConfig.{name}: run {cfg.name} on the #156 PRs"
                )
            scheduler[name] = value
    extra: dict[str, Any] = {}
    if _has_field(EngineConfig, "max_model_len"):
        extra["max_model_len"] = args.max_model_len
    try:
        sched = SchedulerConfig(**scheduler)
    except ConfigError as exc:
        raise SystemExit(f"{cfg.name}: {exc} (run it on the #156 PRs)") from exc
    return EngineConfig(
        source=ModelSourceConfig(args.model, offline=True),
        device=DeviceConfig(
            device="cuda", dtype=DType.from_str(args.dtype), backends=tuple(args.backends)
        ),
        cache=CacheConfig(kv_reserve_tokens=args.kv_reserve_tokens),
        scheduler=sched,
        **extra,
    )


def make_llm(engine: Any, cfg: Config) -> AsyncLLM:
    """``AsyncLLM`` with the output thread on or off; before #167 it has no thread and no switch."""
    if cfg.output_thread is None:
        return AsyncLLM(engine)
    if "output_thread" in inspect.signature(AsyncLLM.__init__).parameters:
        return AsyncLLM(engine, output_thread=cfg.output_thread)
    if cfg.output_thread:
        raise SystemExit(f"this checkout has no output thread: run {cfg.name} on the #156 PRs")
    return AsyncLLM(engine)


def ms(xs: list[float]) -> list[float]:
    return [round(x * 1e3, 3) for x in xs]


async def steady(llm: AsyncLLM, args: argparse.Namespace, cycles: Cycles) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for n in args.concurrency:
        walls: list[float] = []
        ttft: list[float] = []
        tpot: list[float] = []
        ids: list[tuple[int, ...]] = []
        cycles.reset()
        for r in range(args.rounds):
            t = time.perf_counter()
            done = await asyncio.gather(
                *(generate(llm, f"c{n}r{r}i{i}", text(i, 24), args.tokens) for i in range(n))
            )
            walls.append(time.perf_counter() - t)
            ttft += [d.ttft for d in done]
            tpot += [d.tpot for d in done]
            ids.extend(d.ids for d in done)
        rows[str(n)] = {
            "wall_ms": ms(walls),
            "ttft_ms": ms(ttft),
            "tpot_ms": ms(tpot),
            "cycles": cycles.medians_ms(),
            "ids": [list(x) for x in ids],
        }
    return rows


async def staggered(llm: AsyncLLM, args: argparse.Namespace, cycles: Cycles) -> dict[str, Any]:
    decoders = max(args.concurrency)
    rounds: list[dict[str, Any]] = []
    for r in range(args.rounds):
        cycles.reset()
        running = [
            asyncio.ensure_future(generate(llm, f"r{r}d{i}", text(i, 24), args.tokens * 4))
            for i in range(decoders)
        ]
        await asyncio.sleep(args.arrival_gap)
        arrivals: list[Done] = []
        for a in range(args.arrivals):
            arrivals.append(await generate(llm, f"r{r}a{a}", text(100 + a, args.long_words), 8))
            await asyncio.sleep(args.arrival_gap)
        done = await asyncio.gather(*running)
        rounds.append(
            {
                "arrival_ttft_ms": ms([d.ttft for d in arrivals]),
                "decoder_tpot_ms": ms([d.tpot for d in done]),
                "cycles": cycles.medians_ms(),
            }
        )
    return {"rounds": rounds}


async def shared_prefix(llm: AsyncLLM, args: argparse.Namespace, cycles: Cycles) -> dict[str, Any]:
    rounds: list[dict[str, Any]] = []
    for r in range(args.rounds):
        cycles.reset()
        prefixes = [text(1000 * (r + 1) + g, args.long_words) for g in range(args.groups)]
        n = max(args.concurrency)
        t = time.perf_counter()
        done = await asyncio.gather(
            *(
                generate(llm, f"r{r}i{i}", f"{prefixes[i % args.groups]} (question {i})", 16)
                for i in range(n)
            )
        )
        wall = time.perf_counter() - t
        prompt = sum(d.prompt_tokens for d in done)
        rounds.append(
            {
                "wall_ms": round(wall * 1e3, 3),
                "ttft_ms": ms([d.ttft for d in done]),
                "cached_share": round(sum(d.cached_tokens for d in done) / max(prompt, 1), 4),
                "cycles": cycles.medians_ms(),
            }
        )
    return {"rounds": rounds}


WORKLOADS = {"steady": steady, "staggered": staggered, "shared-prefix": shared_prefix}


def run(args: argparse.Namespace, cfg: Config) -> dict[str, Any]:
    cycles = Cycles()
    engine = build_engine(engine_config(args, cfg), stat_loggers=(cycles,))
    llm = make_llm(engine, cfg)

    async def main() -> dict[str, Any]:
        llm.start()
        try:
            await asyncio.gather(*(generate(llm, f"warm{i}", text(i, 24), 16) for i in range(8)))
            return await WORKLOADS[args.workload](llm, args, cycles)
        finally:
            await llm.shutdown(0.0)

    result = asyncio.run(main())
    gc.collect()
    torch.cuda.empty_cache()
    return result


def summary(workload: str, results: dict[str, list[dict[str, Any]]]) -> list[str]:
    """One line per config (and concurrency): medians over every pass and round."""

    def med(xs: list[float]) -> float:
        return statistics.median(xs) if xs else float("nan")

    lines: list[str] = []
    names = list(results)
    if workload == "steady":
        first = results[names[0]][0]
        for n in first:
            base = med([w for p in results[names[0]] for w in p[n]["wall_ms"]])
            for name in names:
                walls = [w for p in results[name] for w in p[n]["wall_ms"]]
                same = all(p[n]["ids"] == first[n]["ids"] for p in results[name])
                lines.append(
                    f"N={n:>3} {name:<17} wall median {med(walls):9.1f} ms "
                    f"({100 * (med(walls) / base - 1):+5.1f}% vs {names[0]}), n={len(walls)}, "
                    f"same ids: {same}"
                )
    else:
        key = "arrival_ttft_ms" if workload == "staggered" else "ttft_ms"
        for name in names:
            values = [v for p in results[name] for rnd in p["rounds"] for v in rnd[key]]
            lines.append(f"{name:<12} {key} median {med(values):9.1f} ms, n={len(values)}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("workload", choices=tuple(WORKLOADS))
    parser.add_argument("out", nargs="?")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument(
        "--concurrency", type=lambda s: [int(x) for x in s.split(",")], default=[1, 8, 32]
    )
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--max-running", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--kv-reserve-tokens", type=int, default=None)
    parser.add_argument("--backends", nargs="+", default=["flashinfer", "torch"])
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--arrivals", type=int, default=8)
    parser.add_argument("--arrival-gap", type=float, default=0.25, help="seconds")
    parser.add_argument("--long-words", type=int, default=1200)
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument(
        "--configs",
        help="comma-separated config names to run (default: all of the workload's); on main "
        "before #156 only 'both off' (steady), 'mixed off' and 'fcfs' can run",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("this benchmark needs a CUDA GPU")

    configs = CONFIGS[args.workload]
    if args.configs:
        wanted = [c.strip() for c in args.configs.split(",")]
        configs = tuple(c for c in configs if c.name in wanted)
        if len(configs) != len(wanted):
            raise SystemExit(f"--configs names one of {[c.name for c in CONFIGS[args.workload]]}")
    results: dict[str, list[dict[str, Any]]] = {c.name: [] for c in configs}
    for p in range(args.passes):
        for cfg in configs:
            results[cfg.name].append(run(args, cfg))
            print(f"pass {p + 1}/{args.passes} {cfg.name} done", file=sys.stderr, flush=True)
    lines = summary(args.workload, results)
    print("\n".join(lines), file=sys.stderr)
    write(
        {
            "machine": machine(),
            "model": args.model,
            "workload": args.workload,
            "settings": {k: v for k, v in vars(args).items() if k not in ("model", "out")},
            "configs": [asdict(c) for c in configs],
            "summary": lines,
            "results": results,
        },
        args.out,
    )


if __name__ == "__main__":
    main()
