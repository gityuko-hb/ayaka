"""What admission by predicted first-token time does to an interactive client under load.

One client sends short chat-sized prompts one after the other. Around it, ``--background`` clients
send long prompts of priority -1 in a closed loop, and a refused one waits for as long as the
refusal says. Three kinds of run, on one loaded engine:

* ``solo``: the interactive client alone;
* ``off``: everybody, nothing refused;
* ``on``: everybody, with ``slo_admission``.

``off`` and ``on`` alternate. The engine is built with the gate and the gate is taken out for the
runs without it, so that the model is loaded once; nothing else differs. Requests go through
``AsyncLLM``, as the server's do, without HTTP.

Every run reports the first-token times and the gaps between tokens of the interactive client, how
many requests of either kind met the target, how many were refused, and how many ended with a
timeout after the engine had computed something for them. With the gate, the prediction made for
each admitted request is kept next to what came true.

    uv run python benchmarks/serving/slo_burst.py --model Qwen/Qwen3-8B --rounds 5 --out out.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _machine import machine, write

from ayaka.configs.cache import CacheConfig
from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import OverloadedError
from ayaka.core.params import SamplingParams
from ayaka.core.request import GenerateRequest
from ayaka.core.types import FinishReason, RequestId
from ayaka.engine.async_llm import AsyncLLM
from ayaka.engine.build import build_engine
from ayaka.utils.dtypes import DType

if TYPE_CHECKING:
    from ayaka.engine.core import EngineCore


@dataclass(slots=True)
class Served:
    """One request as its client saw it."""

    kind: str
    prompt: int
    ttft: float | None = None
    gaps: list[float] = field(default_factory=list[float])
    refused: str | None = None
    retry_after: int = 0
    timed_out: bool = False
    predicted: float | None = None


class Bench:
    """The engine, the predictions its scheduler makes, and the clients."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.engine: EngineCore = build_engine(
            EngineConfig(
                source=ModelSourceConfig(args.model),
                device=DeviceConfig(
                    device="cuda",
                    dtype=DType.from_str(args.dtype),
                    backends=tuple(args.backends.split(",")),
                    cuda_graph=False if args.no_cuda_graph else None,
                    piecewise_graph=args.piecewise_graph,
                ),
                cache=CacheConfig(block_size=16, memory_ratio=args.memory_ratio),
                scheduler=SchedulerConfig(
                    policy="priority",
                    max_running=args.max_running,
                    max_tokens_per_step=args.max_tokens_per_step,
                    slo_admission=True,
                    default_ttft_slo_ms=args.ttft_slo_ms,
                    step_composer=args.step_composer,
                    tpot_slo_ms=args.tpot_slo_ms,
                ),
                max_model_len=args.max_model_len,
            )
        )
        self.contents = random.Random(1)  # noqa: S311  # prompts, not security
        self.scheduler: Any = self.engine.scheduler
        self.gate: Any = self.scheduler._gate
        self.predicted: dict[str, float] = {}
        self._admit = self.gate.admit
        self.gate.admit = self._recording
        self.words = self._plain_tokens()
        self.serial = 0

    def _recording(self, request_id: str, load: Any, **options: Any) -> None:
        # What the formula says, also for requests the gate lets pass without looking.
        prediction = self.gate.policy.predict(load)
        if prediction is not None:
            self.predicted[request_id] = prediction[0]
        self._admit(request_id, load, **options)

    def prompt(self, tokens: int) -> tuple[int, ...]:
        """Random words, never the same twice: no run finds its prompts in the prefix cache."""
        return tuple(self.contents.choices(self.words, k=tokens))

    def _plain_tokens(self) -> list[int]:
        """Ids whose text is ASCII, so that no prompt ends inside a character."""
        tokenizer = self.engine.tokenizer.tokenizer
        if tokenizer is None:
            raise SystemExit("the engine needs a tokenizer")
        ids = range(1000, 20_000)
        return [i for i in ids if tokenizer.decode([i]).strip().isascii()]

    async def ask(
        self,
        llm: AsyncLLM,
        kind: str,
        prompt: tuple[int, ...],
        *,
        priority: int,
        output: int,
        tbt_slo_ms: float | None = None,
    ) -> Served:
        """Send one request and read its stream to the end."""
        self.serial += 1
        served = Served(kind, len(prompt))
        name = RequestId(f"{kind}-{self.serial}")
        sent = time.perf_counter()
        try:
            stream = await llm.add(
                GenerateRequest(
                    request_id=name,
                    prompt=prompt,
                    sampling=SamplingParams(temperature=0.0, max_tokens=output, ignore_eos=True),
                    priority=priority,
                    tbt_slo_ms=tbt_slo_ms,
                    timeout_s=self.args.timeout,
                )
            )
        except OverloadedError as exc:
            served.refused = str(exc.context.get("reason", "queue_full"))
            served.retry_after = int(str(exc.context.get("retry_after_s", 1)))
            return served
        served.predicted = self.predicted.pop(name, None)
        last = sent
        async for out in stream:
            now = time.perf_counter()
            if any(part.token_ids for part in out.outputs):
                if served.ttft is None:
                    served.ttft = now - sent
                else:
                    served.gaps.append(now - last)
                last = now
            if any(part.finish_reason is FinishReason.TIMEOUT for part in out.outputs):
                served.timed_out = True
        return served

    async def run(self, llm: AsyncLLM, mode: str, seed: int) -> dict[str, Any]:
        """One run of ``--seconds``; clients finish the request they are in."""
        gate = self.gate if mode == "on" else None
        self.scheduler._gate = gate
        self.scheduler._roster._gate = gate
        if gate is not None:
            gate.policy._refusing = {False: False, True: False}
        rng = random.Random(seed)  # noqa: S311  # a workload, not security
        records: list[Served] = []
        ends = time.perf_counter() + self.args.seconds

        async def interactive() -> None:
            while time.perf_counter() < ends:
                prompt = self.prompt(rng.randint(*self.args.interactive_prompt))
                served = await self.ask(
                    llm,
                    "interactive",
                    prompt,
                    priority=0,
                    output=self.args.interactive_output,
                    tbt_slo_ms=self.args.interactive_tbt_slo_ms,
                )
                records.append(served)
                await asyncio.sleep(served.retry_after or self.args.think)

        async def background(index: int) -> None:
            own = random.Random(f"{seed}:{index}")  # noqa: S311
            while time.perf_counter() < ends:
                prompt = self.prompt(own.randint(*self.args.background_prompt))
                served = await self.ask(
                    llm, "background", prompt, priority=-1, output=self.args.background_output
                )
                records.append(served)
                if served.retry_after:
                    await asyncio.sleep(served.retry_after)

        started = time.perf_counter()
        others = 0 if mode == "solo" else self.args.background
        await asyncio.gather(interactive(), *(background(i) for i in range(others)))
        return {"mode": mode, "seed": seed, **self.summary(records, time.perf_counter() - started)}

    def summary(self, records: list[Served], seconds: float) -> dict[str, Any]:
        """The numbers of one run."""
        target = self.args.ttft_slo_ms / 1000.0
        result: dict[str, Any] = {"seconds": round(seconds, 1)}
        for kind in ("interactive", "background"):
            mine = [r for r in records if r.kind == kind]
            answered = [r for r in mine if r.ttft is not None]
            first = sorted(r.ttft for r in answered if r.ttft is not None)
            gaps = sorted(gap for r in answered for gap in r.gaps)
            result[kind] = {
                "sent": len(mine),
                "refused": sum(r.refused is not None for r in mine),
                "met_target": sum(t <= target for t in first),
                "late": sum(t > target for t in first),
                "timed_out": sum(r.timed_out for r in mine),
                "timed_out_after_compute": sum(r.timed_out and r.ttft is not None for r in mine),
                "ttft_p50_ms": _ms(first, 0.50),
                "ttft_p99_ms": _ms(first, 0.99),
                "itl_p50_ms": _ms(gaps, 0.50),
                "itl_p99_ms": _ms(gaps, 0.99),
            }
        result["predictions"] = [
            [r.prompt, round(r.predicted, 4), round(r.ttft, 4)]
            for r in records
            if r.predicted is not None and r.ttft is not None
        ]
        return result

    async def warm_up(self, llm: AsyncLLM) -> None:
        """Enough prefills for the estimates, and one of every length the runs use."""
        self.scheduler._gate = None
        self.scheduler._roster._gate = None
        for tokens in (512, 1024, 2048, 4096, 8192, 512, 1024, 2048, 4096, 8192):
            if tokens < self.args.max_model_len:
                await self.ask(llm, "warm", self.prompt(tokens), priority=0, output=16)


def _ms(ordered: list[float], share: float) -> float | None:
    if not ordered:
        return None
    return round(1000 * ordered[min(len(ordered) - 1, int(share * len(ordered)))], 1)


def prediction_error(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """How far the predictions of the admitted requests were from what came true."""
    pairs = [pair for run in runs for pair in run["predictions"]]
    if not pairs:
        return {"requests": 0}
    errors = sorted(abs(predicted - actual) / actual for _, predicted, actual in pairs)
    signed = [(predicted - actual) / actual for _, predicted, actual in pairs]
    return {
        "requests": len(pairs),
        "median": round(errors[len(errors) // 2], 3),
        "p90": round(errors[int(0.9 * len(errors))], 3),
        "median_signed": round(statistics.median(signed), 3),
    }


async def measure(bench: Bench) -> list[dict[str, Any]]:
    """``--rounds`` of solo, off and on, the last two in alternating order."""
    llm = AsyncLLM(bench.engine)
    llm.start()
    runs: list[dict[str, Any]] = []
    try:
        await bench.warm_up(llm)
        for index in range(bench.args.rounds):
            order = ("solo", "off", "on") if index % 2 == 0 else ("solo", "on", "off")
            for mode in (m for m in order if m in bench.args.modes.split(",")):
                run = await bench.run(llm, mode, seed=index)
                runs.append(run)
                shown = {k: v for k, v in run.items() if k != "predictions"}
                print(json.dumps(shown), file=sys.stderr, flush=True)
    finally:
        await llm.shutdown()
    return runs


def _span(text: str) -> tuple[int, int]:
    low, _, high = text.partition("-")
    return int(low), int(high or low)


def main(argv: list[str] | None = None) -> int:
    """Load the model, run the rounds and write the result."""
    parser = argparse.ArgumentParser(description="Interactive latency under a background burst.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--backends", default="cuda,torch")
    parser.add_argument("--memory-ratio", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=10_240)
    parser.add_argument("--max-running", type=int, default=5)
    parser.add_argument("--max-tokens-per-step", type=int, default=8192)
    parser.add_argument("--modes", default="solo,off,on", help="which kinds of run to do")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=45.0)
    parser.add_argument("--ttft-slo-ms", type=float, default=3000.0)
    parser.add_argument(
        "--step-composer", choices=("strict_split", "mixed_budget"), default="strict_split"
    )
    parser.add_argument("--tpot-slo-ms", type=float, default=None)
    parser.add_argument("--interactive-tbt-slo-ms", type=float, default=None)
    parser.add_argument("--piecewise-graph", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--background", type=int, default=4)
    parser.add_argument("--background-prompt", type=_span, default=(4096, 8192))
    parser.add_argument("--background-output", type=int, default=128)
    parser.add_argument("--interactive-prompt", type=_span, default=(512, 1536))
    parser.add_argument("--interactive-output", type=int, default=64)
    parser.add_argument("--think", type=float, default=0.5)
    parser.add_argument("--out")
    args = parser.parse_args(argv)

    bench = Bench(args)
    runs = asyncio.run(measure(bench))
    settings = {k: v for k, v in vars(args).items() if k != "out"}
    result: dict[str, Any] = {
        "benchmark": "slo_burst",
        "machine": machine(),
        "settings": settings,
        "estimates": {
            "prefill_us_per_token": 1e6
            * (bench.scheduler.latency.prefill_seconds_per_token or 0.0),
            "decode_step_ms": 1e3 * (bench.scheduler.latency.decode_step_seconds or 0.0),
            "service_s": bench.scheduler.latency.service_seconds,
        },
        "prediction_error": {
            mode: prediction_error([run for run in runs if run["mode"] == mode])
            for mode in ("solo", "off", "on")
        },
        "runs": runs,
    }
    print(json.dumps({k: result[k] for k in ("estimates", "prediction_error")}, indent=2))
    if args.out:
        write(result, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
