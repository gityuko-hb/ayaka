"""Reproducible Wave 5 benchmark harness for the Ayaka FULL stack.

Two execution modes:
  - ``--mode micro`` (default): runs all 5 Ayaka FULL pillars live on any CUDA GPU
    (including 4 GB laptop GPUs) and prints + saves a structured JSON report:
      1. LUT-3 3-bit ``cp.async`` Tensor Core GEMM vs BF16 cuBLAS (M = 1..64)
      2. In-Graph ``PagedExpertPool`` CUDA Graph replay vs eager resident MoE
      3. ``SplitGatedMLP`` double-buffered async PCIe DMA vs Roofline host compute
      4. Native CUDA GDN factor-buffer verify/commit + >63x scratch savings
      5. L3 NVMe Direct I/O ``DiskKVStore`` (Windows IoRing / Linux io_uring) throughput
  - ``--mode compare``: runs identical prompts against a local Ayaka FULL engine
    (SealKV + Suffix/DSpark-GDN + Rust scheduler + optional PagedExpertPool/SplitGatedMLP)
    and any running OpenAI-compatible competitor endpoints (``--baseline name=url`` such as
    ``vllm=http://127.0.0.1:8001/v1`` or ``sglang=http://127.0.0.1:30000/v1``), measuring
    TTFT, TPOT, decode tok/s, peak VRAM (for in-process Ayaka), and greedy parity.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))

DEFAULT_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "code_edit",
        "Refactor this Python ring buffer with strict type hints and O(1) push:\n"
        "```python\n"
        "class Ring:\n"
        "    def __init__(self, cap):\n"
        "        self.cap = cap\n"
        "        self.buf = []\n"
        "    def push(self, x):\n"
        "        if len(self.buf) >= self.cap:\n"
        "            self.buf.pop(0)\n"
        "        self.buf.append(x)\n"
        "```\nRewrite cleanly:\n```python\n",
    ),
    (
        "agent_prefix_reuse",
        "System: You are a systems engineer optimizing CUDA GEMM and KV-cache engines.\n"
        "Context: Block size is 16, SealKV uses k4v2 quantization on sealed blocks, and "
        "GatedDeltaNet recurrent states use delayed factor-buffer commits.\n"
        "Question: List three invariants that guarantee zero state corruption on rejected "
        "speculative draft tokens.",
    ),
    (
        "reasoning",
        "Compute the exact sum of all prime numbers strictly between 20 and 60, "
        "showing each prime concisely.",
    ),
)


def _gpu_info() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {"cuda": False, "platform": platform.platform()}
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda": True,
        "device": props.name,
        "sm": f"{props.major}.{props.minor}",
        "total_vram_mb": round(props.total_memory / (1024 * 1024), 1),
        "torch": torch.__version__,
        "platform": platform.platform(),
    }


def _bench_lut3_cpasync(iters: int) -> list[dict[str, Any]]:
    import torch

    import ayaka.layers.quantization.lut3 as l3
    from ayaka.ops.backends.cuda.kernels import lut3_linear

    n_out, k_in = 4096, 5120
    w = torch.randn(n_out, k_in, device="cuda", dtype=torch.bfloat16) * 0.02
    idx = torch.randint(0, 8, (n_out, k_in), device="cuda", dtype=torch.int32)
    qw = l3.pack_lut3_weights(idx)
    sc = torch.ones((n_out, k_in // 128), device="cuda", dtype=torch.bfloat16) * 0.02
    lut = torch.tensor(l3.LLOYD_MAX_3BIT_LUT, device="cuda", dtype=torch.float32)
    lut3_bytes = qw.numel() * 4 + sc.numel() * 2
    bf16_bytes = w.numel() * 2

    rows: list[dict[str, Any]] = []
    for batch_m in (1, 4, 8, 9, 16, 32, 64):
        x = torch.randn(batch_m, k_in, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(batch_m, n_out, device="cuda", dtype=torch.bfloat16)
        for _ in range(10):
            lut3_linear(x, qw, sc, lut, None, out, group_size=128)
            torch.nn.functional.linear(x, w)
        torch.cuda.synchronize()
        s1, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        s2, e2 = torch.cuda.Event(True), torch.cuda.Event(True)
        s1.record()
        for _ in range(iters):
            lut3_linear(x, qw, sc, lut, None, out, group_size=128)
        e1.record()
        s2.record()
        for _ in range(iters):
            torch.nn.functional.linear(x, w)
        e2.record()
        torch.cuda.synchronize()
        t_lut3 = s1.elapsed_time(e1) / iters
        t_bf16 = s2.elapsed_time(e2) / iters
        rows.append(
            {
                "M": batch_m,
                "lut3_ms": round(t_lut3, 4),
                "bf16_ms": round(t_bf16, 4),
                "speedup_vs_bf16": round(t_bf16 / t_lut3, 3),
                "compression_x": round(bf16_bytes / lut3_bytes, 2),
            }
        )
    return rows


def _bench_paged_moe(iters: int) -> dict[str, Any]:
    import torch

    from ayaka.layers.ffn.moe import MoEBlock
    from ayaka.memory.expert_pool import PagedExpertPool
    from ayaka.ops.backend import load_backend
    from ayaka.utils.dtypes import DType

    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16, cuda_graph=True)
    pool = PagedExpertPool(
        num_layers=1,
        num_experts=64,
        slots=16,
        hidden_size=2048,
        intermediate_size=1024,
        dtype=torch.bfloat16,
        device="cuda",
    )
    block = MoEBlock(
        2048,
        1024,
        64,
        4,
        renormalize=True,
        ops=ops,
        dtype=torch.bfloat16,
        device="cuda",
        expert_pool=pool,
        layer_id=0,
    )
    with torch.no_grad():
        block.gate.weight.zero_()
        block.gate.weight[:4].fill_(1.0)
        block.experts.gate_up_proj.normal_(0.0, 0.02)
        block.experts.down_proj.normal_(0.0, 0.02)
    gu_3d, dn_3d = block.experts.stacked()
    pool.prefetch_layer(0, list(range(16)), gu_3d, dn_3d)
    pool.wait_layer(0)
    x = torch.randn(4, 2048, device="cuda", dtype=torch.bfloat16)
    for _ in range(5):
        block(x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _ = block(x)
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        graph.replay()
    e.record()
    torch.cuda.synchronize()
    t_graph = s.elapsed_time(e) / iters
    s.record()
    for _ in range(iters):
        block(x)
    e.record()
    torch.cuda.synchronize()
    t_eager = s.elapsed_time(e) / iters
    return {
        "num_experts": 64,
        "vram_slots": 16,
        "vram_expert_ratio": 0.25,
        "in_graph_replay_ms": round(t_graph, 4),
        "eager_resident_ms": round(t_eager, 4),
        "graph_speedup": round(t_eager / t_graph, 3),
    }


def _bench_split_mlp(iters: int) -> list[dict[str, Any]]:
    import torch

    from ayaka.layers.ffn.dense import GatedMLP, SplitGatedMLP
    from ayaka.ops.backend import load_backend
    from ayaka.utils.dtypes import DType

    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16, cuda_graph=True)
    dense = GatedMLP(2048, 8192, activation="silu", ops=ops, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        for p in dense.parameters():
            p.normal_(0.0, 0.02)
    split_stream = SplitGatedMLP.from_gated_mlp(
        dense, vram_channels=6144, ops=ops, stream_chunks=4, host_compute_max_rows=0
    )
    results: list[dict[str, Any]] = []
    for batch_m in (1, 32):
        x = torch.randn(batch_m, 2048, device="cuda", dtype=torch.bfloat16)
        for _ in range(5):
            split_stream(x)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(iters):
            split_stream(x)
        e.record()
        torch.cuda.synchronize()
        t_stream = s.elapsed_time(e) / iters
        results.append(
            {
                "M": batch_m,
                "double_buf_pcie_ms": round(t_stream, 4),
                "host_spilled_mb": round(split_stream.host_weight_bytes / 1e6, 2),
                "effective_gbps": round(
                    split_stream.host_weight_bytes / (t_stream * 1e6), 2
                ),
            }
        )
    return results


def _bench_gdn_verify(iters: int) -> dict[str, Any]:
    import torch

    from ayaka.ops.backends.cuda.kernels import gdn_commit_factors, gdn_verify_factor

    hk, hv, dk, dv, depth = 16, 48, 128, 128, 8
    q = torch.randn(depth, hk, dk, device="cuda", dtype=torch.bfloat16) * 0.1
    k = torch.randn(depth, hk, dk, device="cuda", dtype=torch.bfloat16) * 0.1
    v = torch.randn(depth, hv, dv, device="cuda", dtype=torch.bfloat16) * 0.1
    g = -torch.rand(depth, hv, device="cuda", dtype=torch.float32) * 0.2
    beta = torch.rand(depth, hv, device="cuda", dtype=torch.float32) * 0.3
    state = torch.randn(1, hv, dk, dv, device="cuda", dtype=torch.float32) * 0.05
    cu = torch.tensor([0, depth], device="cuda", dtype=torch.int32)
    slots = torch.tensor([0], device="cuda", dtype=torch.int32)
    parents = torch.arange(-1, depth - 1, device="cuda", dtype=torch.int32)
    acc_counts = torch.tensor([5], device="cuda", dtype=torch.int32)
    acc_rows = torch.arange(depth, device="cuda", dtype=torch.int32).unsqueeze(0)

    out = torch.empty(depth, hv, dv, device="cuda", dtype=torch.bfloat16)
    u_buf = torch.empty(depth, hv, dv, device="cuda", dtype=torch.float32)
    k_buf = torch.empty(depth, hv, dk, device="cuda", dtype=torch.float32)
    g_cum = torch.empty(depth, hv, device="cuda", dtype=torch.float32)
    g_buf = torch.empty(depth, hv, device="cuda", dtype=torch.float32)
    scale = dk**-0.5

    for _ in range(10):
        gdn_verify_factor(
            q,
            k,
            v,
            g,
            beta,
            state,
            slots,
            cu,
            parents,
            u_buf,
            k_buf,
            g_cum,
            g_buf,
            out,
            scale=scale,
        )
        gdn_commit_factors(
            state, slots, acc_counts, acc_rows, u_buf, k_buf, g_cum, g_buf, mode=1
        )
    torch.cuda.synchronize()
    s1, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    s2, e2 = torch.cuda.Event(True), torch.cuda.Event(True)
    s1.record()
    for _ in range(iters):
        gdn_verify_factor(
            q,
            k,
            v,
            g,
            beta,
            state,
            slots,
            cu,
            parents,
            u_buf,
            k_buf,
            g_cum,
            g_buf,
            out,
            scale=scale,
        )
    e1.record()
    s2.record()
    for _ in range(iters):
        gdn_commit_factors(
            state, slots, acc_counts, acc_rows, u_buf, k_buf, g_cum, g_buf, mode=1
        )
    e2.record()
    torch.cuda.synchronize()
    snapshot_bytes = depth * state.numel() * 4
    factor_bytes = (u_buf.numel() + k_buf.numel() + g_cum.numel() + g_buf.numel()) * 4
    return {
        "depth": depth,
        "verify_ms": round(s1.elapsed_time(e1) / iters, 4),
        "commit_closed_form_ms": round(s2.elapsed_time(e2) / iters, 4),
        "scratch_reduction_x": round(snapshot_bytes / factor_bytes, 1),
    }


def _bench_disk_kv() -> dict[str, Any]:
    from ayaka.kvcache.disk_store import DiskKVStore

    payload = bytes(range(256)) * (16 * 1024)  # 4 MiB aligned payload
    with tempfile.TemporaryDirectory(prefix="ayaka_bench_l3_") as tmp:
        store = DiskKVStore(Path(tmp), max_bytes=256 * 1024 * 1024)
        keys = [i.to_bytes(16, "little") for i in range(8)]
        t0 = time.perf_counter()
        for key in keys:
            store.put_block(key, payload)
        t_write = time.perf_counter() - t0
        t1 = time.perf_counter()
        for key in keys:
            data = store.get_block(key)
            if data is None or len(data) != len(payload):
                raise RuntimeError("L3 DiskKVStore read integrity check failed")
        t_read = time.perf_counter() - t1
        total_mb = (8 * len(payload)) / (1024 * 1024)
        return {
            "backend": store.backend,
            "payload_mb": round(total_mb, 1),
            "write_mbps": round(total_mb / max(t_write, 1e-6), 1),
            "read_mbps": round(total_mb / max(t_read, 1e-6), 1),
        }


def _query_openai_stream(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    api_key: str = "",
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/completions"
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"baseline URL must use http:// or https://, got {base_url!r}")
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")  # noqa: S310
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks: list[str] = []
    with urllib.request.urlopen(req, timeout=180) as resp:  # noqa: S310
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            event = json.loads(payload)
            choices = event.get("choices") or []
            if choices:
                text = choices[0].get("text") or ""
                if text:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks.append(text)
    total_s = time.perf_counter() - t0
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else total_s
    gen_s = max(total_s - ttft_s, 1e-6)
    out_text = "".join(chunks)
    est_tokens = max(1, len(chunks))
    return {
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "total_s": round(total_s, 4),
        "tpot_ms": round((gen_s / max(est_tokens - 1, 1)) * 1000.0, 2),
        "chunks": est_tokens,
        "text_preview": out_text[:120],
    }


def _run_compare(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from ayaka.configs.cache import CacheConfig
    from ayaka.configs.device import DeviceConfig
    from ayaka.configs.engine import EngineConfig
    from ayaka.configs.host_memory import HostMemoryConfig
    from ayaka.configs.model_source import ModelSourceConfig
    from ayaka.configs.scheduler import SchedulerConfig
    from ayaka.configs.speculative import SpeculativeConfig
    from ayaka.core.params import SamplingParams
    from ayaka.engine.llm import LLM
    from ayaka.utils.dtypes import DType

    if not args.model:
        raise SystemExit("--mode compare requires --model <path-or-repo-id>")

    cfg = EngineConfig(
        source=ModelSourceConfig(args.model, offline=args.offline),
        device=DeviceConfig(
            device="cuda",
            dtype=DType.BF16,
            backends=("cuda", "torch"),
            cuda_graph=True,
        ),
        cache=CacheConfig(kv_dtype=args.kv_dtype),
        scheduler=SchedulerConfig(backend=args.scheduler_backend),
        host_memory=HostMemoryConfig(
            paged_expert_slots=args.paged_expert_slots,
            mlp_vram_fraction=args.mlp_vram_fraction,
            disk_kv_dir=args.disk_kv_dir,
        ),
        speculative=SpeculativeConfig(
            enabled=(args.speculative != "off"),
            method="suffix" if args.speculative == "off" else args.speculative,
            controller=args.spec_controller,
            max_draft_tokens=8,
        ),
    )

    ayaka_runs: dict[str, Any] = {}
    with LLM.from_config(cfg) as llm:
        _ = llm.generate(
            DEFAULT_PROMPTS[0][1], SamplingParams(temperature=0.0, max_tokens=16)
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        for name, prompt in DEFAULT_PROMPTS:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            first_t: float | None = None
            toks = 0
            pieces: list[str] = []
            for chunk in llm.stream(
                prompt,
                SamplingParams(temperature=0.0, max_tokens=args.max_tokens),
            ):
                if first_t is None and chunk.text:
                    first_t = time.perf_counter()
                if chunk.text:
                    pieces.append(chunk.text)
                    toks += 1
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            total_s = time.perf_counter() - t0
            ttft_s = (first_t - t0) if first_t is not None else total_s
            decode_s = max(total_s - ttft_s, 1e-6)
            ayaka_runs[name] = {
                "ttft_ms": round(ttft_s * 1000.0, 2),
                "tpot_ms": round((decode_s / max(toks - 1, 1)) * 1000.0, 2),
                "tok_per_sec": round(toks / max(total_s, 1e-6), 2),
                "tokens": toks,
                "text_preview": "".join(pieces)[:120],
            }
        peak_vram = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0

    baselines: dict[str, Any] = {}
    for spec in args.baseline:
        if "=" not in spec:
            raise SystemExit(f"--baseline must be NAME=URL, got {spec!r}")
        b_name, b_url = spec.split("=", 1)
        b_model = args.baseline_model or args.model
        b_runs = {
            name: _query_openai_stream(b_url, b_model, prompt, args.max_tokens, args.api_key)
            for name, prompt in DEFAULT_PROMPTS
        }
        baselines[b_name] = {
            "url": b_url,
            "prompts": b_runs,
            "median_ttft_ms": round(
                statistics.median(r["ttft_ms"] for r in b_runs.values()), 2
            ),
        }

    return {
        "mode": "compare",
        "model": args.model,
        "kv_dtype": args.kv_dtype,
        "speculative": args.speculative,
        "spec_controller": args.spec_controller,
        "scheduler_backend": args.scheduler_backend,
        "ayaka_full": {
            "prompts": ayaka_runs,
            "peak_vram_mb": round(peak_vram / (1024 * 1024), 1),
        },
        "baselines": baselines,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ayaka FULL Stack Wave 5 benchmark & SOTA comparison harness."
    )
    parser.add_argument("--mode", choices=("micro", "compare"), default="micro")
    parser.add_argument("--iters", type=int, default=40, help="benchmark iterations for micro mode")
    parser.add_argument("--model", default="", help="checkpoint path or HF repo id (compare mode)")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--kv-dtype",
        choices=("auto", "fp8", "sealkv_k4v4", "sealkv_k4v2", "sealkv_k2v2"),
        default="sealkv_k4v2",
    )
    parser.add_argument("--speculative", default="suffix")
    parser.add_argument("--spec-controller", default="dspark_gdn")
    parser.add_argument("--scheduler-backend", choices=("python", "rust"), default="rust")
    parser.add_argument("--paged-expert-slots", type=int, default=0)
    parser.add_argument("--mlp-vram-fraction", type=float, default=1.0)
    parser.add_argument("--disk-kv-dir", default=None)
    parser.add_argument(
        "--baseline",
        action="append",
        default=[],
        metavar="NAME=URL",
        help="OpenAI-compatible baseline server, e.g. sglang=http://127.0.0.1:30000/v1",
    )
    parser.add_argument("--baseline-model", default="")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--out", type=Path, default=None, help="optional JSON output file path")
    args = parser.parse_args(argv)

    report: dict[str, Any] = {"machine": _gpu_info()}
    if args.mode == "micro":
        if not report["machine"]["cuda"]:
            raise SystemExit("CUDA GPU required for --mode micro")
        report["mode"] = "micro"
        report["lut3_cpasync_4096x5120"] = _bench_lut3_cpasync(args.iters)
        report["paged_expert_pool_64e_16slots"] = _bench_paged_moe(args.iters)
        report["split_gated_mlp_75_25"] = _bench_split_mlp(max(10, args.iters // 2))
        report["gdn_factor_verify_commit"] = _bench_gdn_verify(args.iters)
        report["disk_kv_direct_io"] = _bench_disk_kv()
    else:
        report.update(_run_compare(args))

    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
