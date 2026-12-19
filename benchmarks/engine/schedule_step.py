"""CPU planning boundary for the Python scheduler and optional ayaka_native.

Run from the checkout with PYTHONPATH pointing at the compiled extension.
The timer includes argument conversion and constructing the returned plan.
Admission, plan inspection, updates and event draining are outside the timer.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.scheduler.native import NativeScheduler
from ayaka.scheduler.scheduler import Scheduler
from ayaka.scheduler.step import StepOutput

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "_support"))
from fake_runner import make_kv, make_request


def measure(
    n: int, case: str, native: bool, repeats: int, *, adapter: bool = False
) -> dict[str, object]:
    prefix = case in ("cold", "warm")
    mixed = case == "mixed"
    pressure = case == "pressure"
    prompt = 256 if prefix else 16
    budget = n * prompt
    blocks = 4 * n + 1 if pressure else 128 * n + 1
    extra = {str(i): 4 for i in range(n)} if case == "verify" else None
    samples = []
    shapes = set()
    preemptions = set()
    high = 0.999 if pressure else 0.80

    def run_trial(trial: int) -> None:
        engine: Any
        if native:
            core_cls = importlib.import_module("ayaka_native").NativeSchedulerCore

            engine = core_cls(
                [blocks],
                4,
                n,
                128,
                n * 2,
                budget,
                tpot_slo_ms=10000,
                pressure_high=high,
                max_consecutive_prefills=1 if pressure else 2,
                composer="mixed_budget" if mixed else "strict_split",
                prefix_model_id="fake" if prefix else None,
                prefix_dtype="fp32",
            )
        else:
            engine = (NativeScheduler if adapter else Scheduler)(
                SchedulerConfig(
                    max_running=n,
                    max_tokens_per_step=budget,
                    max_waiting=2 * n,
                    mixed_batches=mixed,
                    pressure_high=high,
                    max_consecutive_prefills=1 if pressure else 2,
                    pressure_critical=1.0,
                ),
                make_kv(blocks, max_requests=n, max_blocks=128, prefix=prefix),
            )

        def add(start: int, stop: int, limit: int) -> None:
            for i in range(start, stop):
                req = make_request(i, prompt, max_tokens=limit)
                req = replace(req, prompt_token_ids=(i + 100, *req.prompt_token_ids[1:]))
                if native:
                    engine.add_request(
                        str(i),
                        np.asarray(req.prompt_token_ids, dtype=np.uint32),
                        limit,
                        prefix_cache=prefix,
                    )
                else:
                    engine.add_request(req)

        def step(timed: bool) -> None:
            start = perf_counter_ns()
            plan = engine.schedule_step(0, extra) if native else engine.schedule(extra)
            elapsed = perf_counter_ns() - start
            if plan is None:
                raise RuntimeError((case, n, native, "empty plan"))
            if native:
                entries = plan.entries
                rows = [e.rows for e in entries]
                need = [e.need_logits for e in entries]
                engine.update_step(plan.step_id, [[8] if v else [] for v in need], 0)
            else:
                rows = plan.rows_per_request
                need = plan.need_logits
                engine.update(
                    StepOutput(
                        step_id=plan.step_id,
                        request_ids=plan.request_ids,
                        tokens=tuple((8,) if v else () for v in need),
                    )
                )
                engine.take_events()
            if timed and trial >= 3:
                shapes.add((len(rows), sum(rows)))
                state = engine.snapshot() if native else engine
                preemptions.add(state.num_preempted)
                samples.append(elapsed / 1000)

        if case == "warm":
            add(0, n, 1)
            step(False)
        count = n // 2 if mixed else n
        add(0, count, 32)
        if not prefix:
            step(False)
        if mixed:
            add(count, n, 32)
        step(True)

    for trial in range(repeats + 3):
        run_trial(trial)
    return {
        "backend": "rust-core" if native else "rust-adapter" if adapter else "python",
        "case": case,
        "n": n,
        "shapes": sorted(shapes),
        "preempted": sorted(preemptions),
        "us": np.percentile(samples, [50, 95, 99]).tolist(),
        "steps_s": 1e6 / np.mean(samples),
        "runs": samples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    for size in (1, 4, 16, 64, 256):
        for scenario in ("decode", "verify", "cold", "warm", "mixed", "pressure"):
            if size == 1 and scenario in ("mixed", "pressure"):
                continue
            if args.native and scenario != "verify":
                print(
                    json.dumps(measure(size, scenario, False, args.repeats, adapter=True)),
                    flush=True,
                )
            for rust in range(1 + args.native):
                print(json.dumps(measure(size, scenario, bool(rust), args.repeats)), flush=True)
