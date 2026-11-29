"""Start-up of an engine whose config does not name ``cuda_graph``, on the GPU of this machine.

Builds the engine twice from a ``DeviceConfig(device="cuda")`` without ``cuda_graph`` (the
default, which captures graphs on a GPU) and with ``cuda_graph=False``, at ``max_running`` 8 so
every default bucket (1, 2, 4, 8) can be captured, and records for each: the buckets captured,
their bytes and seconds, and the start-up memory reconciliation (ledger against the allocator).
A greedy generation of the same prompt checks that both give the same ids.

Usage::

    uv run python benchmarks/e2e/cuda_graph_default_check.py Qwen/Qwen3-1.7B out.json [RESERVE]
"""

from __future__ import annotations

import gc
import sys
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
from ayaka.core.params import SamplingParams
from ayaka.engine.llm import LLM
from ayaka.utils.dtypes import DType

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-1.7B"
OUT = sys.argv[2] if len(sys.argv) > 2 else None
# Tokens one request must be able to hold; the model's whole context when not given, which on a
# 24 GB card does not fit beside an 8B model's bf16 weights.
RESERVE = int(sys.argv[3]) if len(sys.argv) > 3 else None
PROMPT = "Explain in three sentences why the sky is blue."


def _start(cuda_graph: bool | None) -> dict[str, Any]:
    device = DeviceConfig(device="cuda", dtype=DType.BF16, backends=("flashinfer", "torch"))
    if cuda_graph is not None:
        device = DeviceConfig(
            device="cuda", dtype=DType.BF16, backends=("flashinfer", "torch"), cuda_graph=False
        )
    config = EngineConfig(
        source=ModelSourceConfig(MODEL, offline=True),
        device=device,
        cache=CacheConfig(kv_reserve_tokens=RESERVE),
        scheduler=SchedulerConfig(max_running=8),
    )
    with LLM.from_config(config) as llm:
        startup = llm.engine.startup
        if startup is None:
            raise SystemExit("the engine ran no start-up measurement: is the device a GPU?")
        rec = startup.reconciliation
        out = llm.generate(PROMPT, SamplingParams(temperature=0.0, max_tokens=64))
        row: dict[str, Any] = {
            "config_cuda_graph": device.cuda_graph,
            "uses_cuda_graph": device.uses_cuda_graph,
            "graph_buckets_config": list(device.graph_buckets),
            "captured": [
                {"bucket": g.bucket, "bytes": g.bytes, "seconds": round(g.seconds, 3)}
                for g in startup.graphs
            ],
            "graph_bytes": startup.profile.graph_bytes,
            "reconciliation": {
                "matches": rec.matches,
                "ledger_bytes": rec.ledger_bytes,
                "measured_bytes": rec.measured_bytes,
                "difference_bytes": rec.difference_bytes,
                "tolerance_bytes": rec.tolerance_bytes,
                "device_bytes": rec.device_bytes,
                "device_difference_bytes": rec.device_difference_bytes,
            },
            "replays": llm.engine.runner.graph.replays if llm.engine.runner.graph else 0,
            "ids": list(out.outputs[0].token_ids),
        }
    gc.collect()
    torch.cuda.empty_cache()
    return row


def main() -> None:
    default = _start(None)
    eager = _start(False)
    write(
        {
            "machine": machine(),
            "model": MODEL,
            "kv_reserve_tokens": RESERVE,
            "default": default,
            "no_cuda_graph": eager,
            "same_ids": default["ids"] == eager["ids"],
        },
        OUT,
    )


if __name__ == "__main__":
    main()
