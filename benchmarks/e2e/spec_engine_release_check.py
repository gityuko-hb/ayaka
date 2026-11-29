"""What a closed engine leaves on the GPU, and what the next engine's plan then has to work with.

The speculative sweep builds a plain engine, closes it and builds the arm's engine in the same
process. This script does the same with the sweep's engine settings and records, at each point,
the device's free memory, what the torch allocator holds and reserves, and the next plan's budget,
so a plan refused after a close can be told from one refused on a clean device.

Usage::

    uv run python benchmarks/e2e/spec_engine_release_check.py Qwen/Qwen3-8B out.json
"""

from __future__ import annotations

import gc
import sys
from dataclasses import asdict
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
from ayaka.configs.tokenizer import TokenizerConfig
from ayaka.core.errors import CapacityError
from ayaka.core.params import SamplingParams
from ayaka.engine.build import plan_engine
from ayaka.engine.llm import LLM
from ayaka.model_loader.source import resolve_source
from ayaka.utils.dtypes import DType

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-8B"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "release.json")


def config(snapshot: Path, speculative: SpeculativeConfig) -> EngineConfig:
    """The speculative sweep's engine: 1,024 blocks, 8,192 reserved tokens, four requests."""
    return EngineConfig(
        source=ModelSourceConfig(MODEL, offline=True),
        tokenizer=TokenizerConfig(tokenizer=str(snapshot), offline=True, skip_tokenizer_init=True),
        device=DeviceConfig(
            device="cuda", dtype=DType.BF16, backends=("flashinfer", "torch"), cuda_graph=True
        ),
        cache=CacheConfig(
            block_size=16, num_blocks=1024, kv_reserve_tokens=8192, prefix_cache=False
        ),
        scheduler=SchedulerConfig(max_running=4, max_tokens_per_step=512),
        speculative=speculative,
    )


def reading(label: str) -> dict[str, Any]:
    free, total = torch.cuda.mem_get_info()
    return {
        "point": label,
        "device_free_bytes": free,
        "device_total_bytes": total,
        "torch_allocated_bytes": torch.cuda.memory_allocated(),
        "torch_reserved_bytes": torch.cuda.memory_reserved(),
    }


def plan_row(cfg: EngineConfig) -> dict[str, Any]:
    try:
        plan = plan_engine(cfg)
    except CapacityError as exc:
        return {"refused": exc.message, "context": {k: str(v) for k, v in exc.context.items()}}
    budget = asdict(plan.budget)
    return {
        "kv_blocks": plan.kv_blocks,
        "profiled": plan.profiled,
        "profile_model": plan.profile_key.model,
        "budget": {k: v for k, v in budget.items() if isinstance(v, int)},
    }


def main() -> None:
    snapshot = resolve_source(ModelSourceConfig(MODEL, offline=True))
    lookup = SpeculativeConfig(enabled=True, method="lookup", controller="cost", max_draft_tokens=8)
    rows: list[dict[str, Any]] = [reading("start")]
    plans: dict[str, Any] = {"lookup_on_a_clean_device": plan_row(config(snapshot, lookup))}
    rows.append(reading("after the clean plan"))
    with LLM.from_config(config(snapshot, SpeculativeConfig())) as llm:
        llm.generate((1, 2, 3, 4), SamplingParams(temperature=0.0, max_tokens=8))
        rows.append(reading("plain engine running"))
    rows.append(reading("plain engine closed"))
    plans["lookup_after_close"] = plan_row(config(snapshot, lookup))
    gc.collect()
    torch.cuda.empty_cache()
    rows.append(reading("after gc.collect and empty_cache"))
    plans["lookup_after_gc"] = plan_row(config(snapshot, lookup))
    write({"machine": machine(), "model": MODEL, "readings": rows, "plans": plans}, str(OUT))
    for row in rows:
        print(row)
    for name, row in plans.items():
        print(name, row.get("refused") or (row["kv_blocks"], row["profiled"]))


if __name__ == "__main__":
    main()
