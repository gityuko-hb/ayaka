"""End-to-end A/B/B/A benchmark comparing overlap depth ``max_in_flight`` in {1, 2, 3, 4}.

Measures decode throughput (tok/s), p50/p99 inter-token latency (ITL), and exact greedy parity
against ``max_in_flight=1`` across configurable depths and batch sizes.

    uv run python benchmarks/e2e/overlap_depth.py --model /path/to/model \
        --depths 1 2 3 4 --batch 1 4 8 --tokens 129 \
        --out benchmarks/results/<date>-<machine>/overlap_depth.json
"""

from __future__ import annotations

import argparse
import gc
import statistics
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
from ayaka.core.request import GenerateRequest
from ayaka.core.types import RequestId
from ayaka.engine.llm import LLM
from ayaka.utils.dtypes import DType

PROMPT = "The history of the printing press begins"


def _measure_run(
    llm: LLM, batch: int, tokens: int
) -> tuple[float, list[float], tuple[tuple[int, ...], ...]]:
    params = SamplingParams(temperature=0.0, max_tokens=tokens, ignore_eos=True)
    engine = llm.engine
    for i in range(batch):
        engine.add_request(
            GenerateRequest(request_id=RequestId(f"b{i}"), prompt=PROMPT, sampling=params),
            stream=True,
        )
    last_ts: dict[RequestId, float] = {}
    itls_ms: list[float] = []
    emitted: dict[RequestId, list[int]] = {}
    started = time.perf_counter()
    while engine.has_unfinished:
        outputs = engine.step()
        now = time.perf_counter()
        for out in outputs:
            if out.error is not None:
                raise RuntimeError(f"request {out.request_id} failed: {out.error}")
            toks = out.outputs[0].token_ids if out.outputs else ()
            if toks:
                emitted.setdefault(out.request_id, []).extend(toks)
                prev = last_ts.get(out.request_id)
                if prev is not None:
                    itls_ms.append((now - prev) * 1000.0)
                last_ts[out.request_id] = now
    elapsed = time.perf_counter() - started
    ordered = tuple(tuple(emitted[RequestId(f"b{i}")]) for i in range(batch))
    return elapsed, itls_ms, ordered


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, round((pct / 100.0) * (len(ordered) - 1)))
    return ordered[idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="Overlap scheduling depth benchmark (D=1..4).")
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--backends", nargs="+", default=["flashinfer", "torch"])
    parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--tokens", type=int, default=129)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--out")
    args = parser.parse_args()

    dtype = DType.from_str(args.dtype)
    rows: list[dict[str, Any]] = []
    baselines: dict[int, tuple[tuple[int, ...], ...]] = {}

    for depth in args.depths:
        config = EngineConfig(
            source=ModelSourceConfig(args.model, offline=True),
            device=DeviceConfig(
                device=args.device,
                dtype=dtype,
                backends=tuple(args.backends),
                cuda_graph=args.cuda_graph,
            ),
            cache=CacheConfig(block_size=16, kv_reserve_tokens=2048),
            scheduler=SchedulerConfig(
                max_running=max(args.batch),
                max_tokens_per_step=512,
                max_in_flight=depth,
            ),
        )
        with LLM.from_config(config) as llm:
            for batch in args.batch:
                # Warm-up run
                _measure_run(llm, batch, 8)
                totals_s: list[float] = []
                all_itls: list[float] = []
                parity_ok = True
                for _ in range(args.repeat):
                    elapsed, itls_ms, seqs = _measure_run(llm, batch, args.tokens)
                    totals_s.append(elapsed)
                    all_itls.extend(itls_ms)
                    if depth == 1 and batch not in baselines:
                        baselines[batch] = seqs
                    elif batch in baselines and seqs != baselines[batch]:
                        parity_ok = False
                median_s = statistics.median(totals_s)
                rows.append(
                    {
                        "max_in_flight": depth,
                        "batch": batch,
                        "tokens_per_request": args.tokens,
                        "median_seconds": round(median_s, 6),
                        "tok_per_sec": round((batch * args.tokens) / median_s, 2),
                        "itl_p50_ms": round(_percentile(all_itls, 50.0), 3),
                        "itl_p99_ms": round(_percentile(all_itls, 99.0), 3),
                        "exact_parity_vs_d1": parity_ok,
                        "runs_seconds": [round(t, 6) for t in totals_s],
                    }
                )
        gc.collect()

    payload = {
        "machine": machine(),
        "model": args.model,
        "device": args.device,
        "dtype": args.dtype,
        "cuda_graph": args.cuda_graph,
        "rows": rows,
    }
    if args.out:
        write(Path(args.out), payload)
    else:
        for row in rows:
            print(row)


if __name__ == "__main__":
    main()
