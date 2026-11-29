"""What a speculative drafter takes from the KV cache: the plan, the running engine, the plan again.

For each arm (plain decoding first, then the drafter), in a fresh start-up profile directory
(``--shared-profiles``: one directory for every arm, so the drafter's plans see plain decoding's):

1. ``plan_engine`` cold, which is what ``ayaka plan`` prints (no profile saved yet);
2. the engine that plan builds: the KV blocks it allocated, the drafter's bytes in its ledger and
   whether its start-up reconciliation matched the device;
3. ``plan_engine`` again, planning from the profile that start-up saved, which is what the next
   ``ayaka plan`` or ``ayaka serve`` on this machine gets.

Every arm uses the same ``kv_reserve_tokens`` and requests at once, so the KV tokens of the arm
against plain decoding are what the drafter displaces, and the cold plan against the running
engine is how well ``ayaka plan`` predicts it.

Usage::

    uv run python benchmarks/e2e/spec_memory_plan_check.py XiaomiMiMo/MiMo-7B-RL out.json \\
        --arm mtp=method:mtp,controller:fixed,fixed_k:1,max_draft_tokens:1
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _machine import machine, write

from ayaka.configs.cache import CacheConfig
from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.configs.speculative import SpeculativeConfig
from ayaka.engine.build import plan_engine
from ayaka.engine.llm import LLM
from ayaka.utils.dtypes import DType

_SWEEP = Path(__file__).resolve().parent / "speculative_sweep.py"


def _parse_arm(text: str) -> tuple[str, SpeculativeConfig]:
    spec = importlib.util.spec_from_file_location("speculative_sweep", _SWEEP)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {_SWEEP}")
    sweep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep)
    return sweep._parse_arm(text)  # the sweep's own arm syntax


def _plan_row(config: EngineConfig) -> dict[str, Any]:
    plan = plan_engine(config)
    return {
        "kv_blocks": plan.kv_blocks,
        "kv_tokens": plan.kv_blocks * plan.block_size,
        "max_running": plan.max_running,
        "max_context_tokens": plan.max_context_tokens,
        "displaced_kv_blocks": plan.displaced_kv_blocks,
        "displaced_kv_basis": plan.displaced_kv_basis,
        "loaded_drafts": list(plan.budget.loaded_drafts),
        "skipped_drafts": [list(item) for item in plan.budget.skipped],
        "profiled": plan.profiled,
    }


def _arm(
    model: str, spec: SpeculativeConfig, args: argparse.Namespace, shared: str | None
) -> dict[str, Any]:
    config = EngineConfig(
        source=ModelSourceConfig(model, offline=True),
        device=DeviceConfig(
            device="cuda", dtype=DType.BF16, backends=("flashinfer", "torch"), cuda_graph=True
        ),
        cache=CacheConfig(kv_reserve_tokens=args.kv_reserve),
        scheduler=SchedulerConfig(max_running=args.max_running),
        speculative=spec,
    )
    with tempfile.TemporaryDirectory(prefix="ayaka-profile-") as fresh:
        os.environ["AYAKA_CACHE_DIR"] = shared or fresh
        cold = _plan_row(config)
        with LLM.from_config(config) as llm:
            engine = llm.engine
            startup = engine.startup
            # An idle engine has every usable block free: its KV capacity as allocated.
            built: dict[str, Any] = {
                "kv_blocks": engine.kv.free_blocks,
                "kv_tokens": engine.kv.free_blocks * engine.kv.block_size,
                "max_context_tokens": engine.kv.max_context_tokens,
                "planned_kv_blocks": list(engine.plan.kv_blocks),
                "draft_bytes": engine.plan.draft_bytes,
                "proposer": type(engine.runner.proposer).__name__
                if engine.runner.proposer is not None
                else None,
            }
            if startup is not None:
                rec = startup.reconciliation
                built["ledger"] = {str(k): v for k, v in startup.budget.snapshot().items()}
                built["reconciliation"] = {
                    "matches": rec.matches,
                    "difference_bytes": rec.difference_bytes,
                    "tolerance_bytes": rec.tolerance_bytes,
                }
        gc.collect()
        torch.cuda.empty_cache()
        warm = _plan_row(config)
    return {"plan_cold": cold, "engine": built, "plan_warm": warm}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("out")
    parser.add_argument("--arm", action="append", default=[], help="name=field:value,...")
    parser.add_argument("--kv-reserve", type=int, default=2048)
    parser.add_argument("--max-running", type=int, default=8)
    parser.add_argument(
        "--shared-profiles",
        action="store_true",
        help="run every arm in one profile directory, plain first, so a drafter's warm plan sees "
        "the profile plain decoding saved (what a machine that ran plain decoding once has)",
    )
    args = parser.parse_args()
    arms = [("plain", SpeculativeConfig()), *(_parse_arm(text) for text in args.arm)]
    with tempfile.TemporaryDirectory(prefix="ayaka-profiles-") as shared:
        directory = shared if args.shared_profiles else None
        results = {name: _arm(args.model, spec, args, directory) for name, spec in arms}
    plain = results["plain"]
    for name, row in results.items():
        for stage in ("plan_cold", "engine", "plan_warm"):
            base = plain[stage]["kv_tokens"]
            row[stage]["kv_tokens_vs_plain"] = row[stage]["kv_tokens"] - base
            row[stage]["kv_ratio_vs_plain"] = round(row[stage]["kv_tokens"] / base, 4)
        print(
            name, {stage: row[stage]["kv_tokens"] for stage in ("plan_cold", "engine", "plan_warm")}
        )
    write(
        {
            "machine": machine(),
            "model": args.model,
            "kv_reserve_tokens": args.kv_reserve,
            "max_running": args.max_running,
            "shared_profiles": args.shared_profiles,
            "arms": {name: spec.method if spec.enabled else "off" for name, spec in arms},
            "results": results,
        },
        args.out,
    )


if __name__ == "__main__":
    main()
