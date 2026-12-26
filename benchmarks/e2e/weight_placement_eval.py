"""Run a checkpoint larger than the device on placed weights, and record what happened.

One process measures one start-up of one checkpoint: it checks the revision, plans, compares the
plan with the memory that is free, loads, and then serves each ``--runs`` entry (prompt tokens +
output tokens) ``--repeats`` times. Every number in the JSON it writes was measured in that
process; the input and output token ids are in it, so another run can be compared token by token.

    uv run python -m benchmarks.e2e.weight_placement_eval /path/to/snapshot \\
        --expect-revision 81a287ca484a5e71148f5beb7f367bb5286d70f9 \\
        --runs 128+16,512+64,3968+128 --chunk 128 --output benchmarks/results/run.json

Run it twice for two independent start-ups. Exit the process before changing the checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import statistics
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

import torch
from benchmarks._machine import machine

from ayaka.configs.cache import CacheConfig
from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.params import SamplingParams
from ayaka.core.request import GenerateRequest
from ayaka.core.types import RequestId
from ayaka.engine import build
from ayaka.engine.weight_placement import measured_ranking
from ayaka.entrypoints.cli._plan import plan_lines, plan_report
from ayaka.layers.ffn.moe import paged_experts
from ayaka.model_loader import loader
from ayaka.utils.dtypes import DType
from ayaka.utils.host_info import host_available_bytes

_MIB: Final = 2**20
_ROOT: Final = Path(__file__).resolve().parents[2]


def _status(field: str) -> int:
    """A ``VmRSS``-like line of this process, in bytes."""
    for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1]) * 1024
    return 0


def _prompt_ids(tokenizer: Any, count: int, seed: int) -> tuple[int, ...]:
    """``count`` tokens of this repository's own English text, from an offset ``seed`` picks."""
    names = ("README.md", "CONTRIBUTING.md", "docs/INSTALL.md", "docs/AI_REFERENCE.md")
    text = "\n\n".join((_ROOT / name).read_text(encoding="utf-8") for name in names)
    ids = list(tokenizer.encode(text))
    start = (seed * 997) % max(1, len(ids) - count)
    if len(ids) < start + count:
        raise SystemExit(f"the prompt text has only {len(ids)} tokens")
    return tuple(int(token) for token in ids[start : start + count])


class _Logits:
    """Counts NaN and infinity in every logit of the run, and keeps the last ``keep`` rows.

    A decode step replayed as a CUDA graph runs no Python. So this has to be on the model before
    its graphs are captured, and does everything with operators on the device: they are captured
    with the step and run again in every replay.
    """

    def __init__(self, model: Any, keep: int) -> None:
        self._bad = torch.zeros((), dtype=torch.int64, device="cuda")
        self._calls = torch.zeros(1, dtype=torch.int64, device="cuda")
        self._rows: torch.Tensor | None = None
        self._keep = keep
        self._compute = model.compute_logits
        model.compute_logits = self

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self._compute(hidden)
        self._bad += (~torch.isfinite(logits)).sum()
        if self._keep:
            if self._rows is None:
                self._rows = torch.zeros(
                    (self._keep, logits.shape[-1]), dtype=logits.dtype, device=logits.device
                )
            self._rows.index_copy_(0, self._calls % self._keep, logits[-1:])
        self._calls += 1
        return logits

    def bad(self) -> int:
        return int(self._bad.item())

    def calls(self) -> int:
        """How many rows of logits were computed, replayed steps included."""
        return int(self._calls.item())

    def last(self, count: int) -> torch.Tensor:
        """The last ``count`` rows, oldest first."""
        if self._rows is None or count > self._keep:
            raise RuntimeError(f"{count} rows of logits were not kept")
        end = self.calls()
        order = torch.arange(end - count, end, device=self._rows.device) % self._keep
        return self._rows[order].float().cpu()


def _build(config: EngineConfig, keep: int) -> tuple[Any, _Logits]:
    """The engine, with the check of the logits on its model from before the first step."""
    probes: list[_Logits] = []
    load = loader.load_model

    def load_and_watch(*args: Any, **kwargs: Any) -> Any:
        loaded = load(*args, **kwargs)
        probes.append(_Logits(getattr(loaded, "model", loaded), keep))
        return loaded

    loader.load_model = load_and_watch
    try:
        engine = build.build_engine(config)
    finally:
        loader.load_model = load
    return engine, probes[0]


def _counters(model: Any) -> dict[str, float]:
    """What the placement copied so far."""
    counters: dict[str, float] = {}
    if model.weight_store is not None:
        counters |= asdict(model.weight_store.stats)
    pool = paged_experts(model)
    if pool is not None:
        stats = pool.stats()
        counters |= {
            "expert_hits": stats.hits,
            "expert_hits_owned": stats.owned_hits,
            "expert_misses": stats.misses,
            "expert_host_calls": stats.host_compute_calls,
        }
        if hasattr(pool, "replay_stats"):
            replay = pool.replay_stats()
            counters |= {
                "replay_runs": replay.runs,
                "replay_host_experts": replay.host_experts,
                "replay_wait_seconds": replay.wait_seconds,
                "replay_compute_seconds": replay.compute_seconds,
                "replay_host_seconds": replay.host_seconds,
            }
    stage = getattr(model, "_weight_stage_cache", None)
    if stage is not None:
        counters["layer_buffers"] = int(stage.shape[0])
    return counters


def _serve(
    engine: Any, name: str, prompt: tuple[int, ...], tokens: int, *, cancel_after: int = 0
) -> dict[str, Any]:
    """One request, step by step. ``cancel_after`` aborts it once that many tokens arrived."""
    model = engine.runner.model
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = _counters(model)
    at_first: dict[str, float] = {}
    request = GenerateRequest(
        request_id=RequestId(name),
        prompt=prompt,
        prefix_cache=False,
        sampling=SamplingParams(temperature=0.0, max_tokens=tokens, ignore_eos=True),
    )
    started = time.perf_counter()
    engine.add_request(request, stream=True)
    output: list[int] = []
    arrivals: list[float] = []
    reason = None
    low_ram = host_available_bytes() or 0
    while engine.has_unfinished:
        outputs = engine.step()
        now = time.perf_counter()
        for item in outputs:
            if item.error is not None:
                raise RuntimeError(f"{name}: {item.error}")
            for completion in item.outputs:
                if completion.token_ids:
                    if not arrivals:
                        at_first = _counters(model)
                    output.extend(int(token) for token in completion.token_ids)
                    arrivals.append(now)
                if completion.finish_reason is not None:
                    reason = completion.finish_reason.value
        if cancel_after and len(output) >= cancel_after:
            engine.abort(RequestId(name))
            cancel_after = 0
            reason = "cancelled by the harness"
        low_ram = min(low_ram, host_available_bytes() or low_ram)
    after = _counters(model)
    gaps = [late - early for early, late in itertools.pairwise(arrivals)]
    decode_seconds = arrivals[-1] - arrivals[0] if len(arrivals) > 1 else 0.0
    ttft = arrivals[0] - started if arrivals else None
    return {
        "name": name,
        "prompt_tokens": len(prompt),
        "output_tokens": len(output),
        "finish_reason": reason,
        "ttft_seconds": ttft,
        "prefill_tokens_per_second": None if ttft is None else len(prompt) / ttft,
        "decode_tokens_per_second": len(gaps) / decode_seconds if decode_seconds else None,
        "itl_p50_ms": statistics.median(gaps) * 1e3 if gaps else None,
        "itl_p95_ms": sorted(gaps)[max(0, -(-95 * len(gaps) // 100) - 1)] * 1e3 if gaps else None,
        "prefill_counters": {k: v - before.get(k, 0) for k, v in at_first.items()},
        "decode_counters": {k: v - at_first.get(k, 0) for k, v in after.items()},
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "lowest_available_ram_bytes": low_ram,
        "output_ids": output,
    }


def _config(args: argparse.Namespace) -> EngineConfig:
    return EngineConfig(
        source=ModelSourceConfig(args.model, offline=True),
        device=DeviceConfig(
            device="cuda",
            dtype=DType.BF16,
            backends=("torch",),
            vision_load="lazy",
            cuda_graph=False if args.no_cuda_graph else None,
        ),
        cache=CacheConfig(memory_ratio=args.memory_ratio, prefix_cache=False),
        scheduler=SchedulerConfig(max_running=1, max_tokens_per_step=args.chunk),
        host_memory=HostMemoryConfig(
            weight_placement="auto",
            weight_file_tier=args.file_tier,
            weight_ram_keep_mb=args.ram_keep_mb,
            expert_ranking=args.expert_ranking,
            mlp_host_rows=None if args.mlp_host_rows == "auto" else int(args.mlp_host_rows),
            paged_expert_host_threads=args.host_threads,
        ),
        max_model_len=args.max_model_len,
    )


def _parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("model", help="directory of the snapshot; nothing is downloaded")
    parser.add_argument("--expect-revision", help="refuse a snapshot directory of another name")
    parser.add_argument("--runs", default="128+16,512+64,3968+128")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--memory-ratio", type=float, default=0.90)
    parser.add_argument("--file-tier", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true", help="decode eagerly")
    parser.add_argument("--ram-keep-mb", type=int, default=4096)
    parser.add_argument("--expert-ranking", metavar="FILE", help="which experts the GPU owns")
    parser.add_argument(
        "--save-ranking", type=Path, metavar="FILE", help="write how often each expert was used"
    )
    parser.add_argument("--mlp-host-rows", default="0", metavar="N", help="a count, or auto")
    parser.add_argument(
        "--host-threads",
        type=int,
        default=0,
        help="CPU threads evaluating missing RAM-owned FP8 experts in CUDA graphs",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-cancel", action="store_true", help="skip the cancelled request")
    parser.add_argument(
        "--save-logits", action="store_true", help="for benchmarks.e2e.layerwise_reference"
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse(argv)
    revision = Path(args.model).resolve().name
    if args.expect_revision and revision != args.expect_revision:
        raise SystemExit(f"{args.model} is revision {revision}, not {args.expect_revision}")
    config = _config(args)
    plan = build.plan_engine(config)
    print("\n".join(plan_lines(plan, args.model)), flush=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],  # noqa: S607
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    report: dict[str, Any] = {
        "machine": machine(),
        "commit": head.stdout.strip(),
        "revision": revision,
        "arguments": {k: str(v) for k, v in vars(args).items()},
        "plan": plan_report(plan, args.model),
        "requests": [],
    }

    def save() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")

    started = time.perf_counter()
    longest = max(int(run.partition("+")[2]) for run in args.runs.split(","))
    engine, logits = _build(config, longest if args.save_logits else 0)
    report["start_seconds"] = time.perf_counter() - started
    print(f"started in {report['start_seconds']:.1f} s", flush=True)
    try:
        for run in args.runs.split(","):
            prompt_tokens, _, output_tokens = run.partition("+")
            prompt = _prompt_ids(engine.tokenizer.tokenizer, int(prompt_tokens), args.seed)
            digest = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
            for repeat in range(args.repeats):
                result = _serve(engine, f"{run}#{repeat}", prompt, int(output_tokens))
                result["prompt_sha256"] = digest
                report["requests"].append(result)
                print(
                    f"{result['name']:>14}: ttft {result['ttft_seconds']:.2f} s, "
                    f"decode {result['decode_tokens_per_second'] or 0:.3f} tok/s, "
                    f"p95 {result['itl_p95_ms'] or 0:.0f} ms, "
                    f"peak {result['peak_reserved_bytes'] / _MIB:,.0f} MiB reserved",
                    flush=True,
                )
                save()
            report.setdefault("prompt_ids", {})[run] = prompt
        if args.save_logits:
            # A repeat of its own: reading logits back would spoil the timings above.
            requests = report["requests"]
            for index in range(0, len(requests), args.repeats):
                recorded = requests[index]
                prompt = report["prompt_ids"][recorded["name"].partition("#")[0]]
                calls = logits.calls()
                again = _serve(engine, "logits", prompt, recorded["output_tokens"])
                same = again["output_ids"] == recorded["output_ids"]
                # A prefill in chunks computes logits for its last row only, once per request.
                if logits.calls() - calls != recorded["output_tokens"]:
                    raise RuntimeError(f"{logits.calls() - calls} rows of logits, one per token")
                rows = logits.last(recorded["output_tokens"])
                torch.save(rows, args.output.with_suffix(f".{index}.pt"))
                print(f"saved logits of {recorded['name']}; same tokens: {same}", flush=True)
        if not args.no_cancel:
            first = report["requests"][0]
            run = args.runs.split(",")[0]
            prompt = report["prompt_ids"][run]
            _serve(engine, "cancelled", prompt, first["output_tokens"], cancel_after=2)
            again = _serve(engine, "after-cancel", prompt, first["output_tokens"])
            report["same_after_cancel"] = again["output_ids"] == first["output_ids"]
            print(f"same tokens after a cancelled request: {report['same_after_cancel']}")
        if args.save_ranking is not None:
            ranking = measured_ranking(engine.runner.model)
            args.save_ranking.write_text(json.dumps(ranking, indent=0), encoding="utf-8")
        report["non_finite_logits"] = logits.bad()
        report["host"] = {"rss_bytes": _status("VmRSS"), "peak_rss_bytes": _status("VmHWM")}
        free, total = torch.cuda.mem_get_info()
        report["device"] = {"driver_free_bytes": free, "driver_total_bytes": total}
        save()
        print(f"non-finite logits: {report['non_finite_logits']}; wrote {args.output}")
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
