"""Single-layer 1,000,000-token CUDA benchmark for Ayaka SealKV Tiered fused kernels.

Reproduces the Qwen2.5-7B-Instruct-1M single-layer shape (Hq=28, Hkv=4, D=128, 1M tokens)
on an RTX 3050 4 GB GPU using Ayaka's production ``ActiveColdSlabStore``, ``GroupIndexPool``,
and ``TieredSealKVExecutor`` backed by the compiled CUDA kernels
(``sealkv_tiered_index_kernel.cu`` + ``sealkv_tiered_decode.cu``).

Output JSON is written under ``benchmarks/results/sealkv-v3/`` (gitignored).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from ayaka.core.types import KVLayoutKind
from ayaka.kvcache.sealkv import (
    SEALKV_BLOCK_SIZE,
    SealKVPool,
    SealKVSpec,
)
from ayaka.kvcache.sealkv_host_tier import ActiveColdSlabStore
from ayaka.kvcache.sealkv_index import GroupIndexPool, TieredSealKVExecutor
from ayaka.kvcache.sealkv_tiered_memory import (
    SEALKV_TIERED_GROUP_BLOCKS,
    SEALKV_TIERED_GROUP_TOKENS,
)
from ayaka.ops.backends.cuda import kernels as cuda_kernels
from ayaka.ops.sealkv_tiered import partial_from_scores
from ayaka.utils.dtypes import DType


def _populate_1m_layer(
    spec: SealKVSpec,
    host_store: ActiveColdSlabStore,
    index_pool: GroupIndexPool,
    pool: SealKVPool,
    *,
    num_groups: int,
    seed: int,
    build_chunk_groups: int = 128,
    regime: str = "mixed",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Synthesize and seal ``num_groups`` (128-token) groups into RAM + GPU index.

    ``mixed`` regime (matches original 1M probe):
      - KV head 0: diffuse / uniform isotropic keys (stress-tests per-head fallback)
      - KV head 1: clustered keys (distinct group centers)
      - KV head 2: needle-in-a-haystack sparse spikes
      - KV head 3: multi-cluster + moderate variance
    ``structured`` regime:
      - All 4 KV heads have realistic LLM attention concentration (sink + clusters/needles).
    """
    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    h_kv = spec.num_kv_heads
    d = spec.head_dim

    # Build a deterministic query [1, 28, 128]
    q_raw = torch.randn((1, 28, d), generator=gen, dtype=torch.float32)
    q_raw = q_raw / q_raw.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6) * math.sqrt(d)
    dir_sink = torch.randn((d,), generator=gen, dtype=torch.float32)
    dir_sink = dir_sink / dir_sink.norm()
    dir_cluster = torch.randn((d,), generator=gen, dtype=torch.float32)
    dir_cluster = dir_cluster / dir_cluster.norm()
    dir_needle = torch.randn((d,), generator=gen, dtype=torch.float32)
    dir_needle = dir_needle / dir_needle.norm()
    dir_multi = torch.randn((d,), generator=gen, dtype=torch.float32)
    dir_multi = dir_multi / dir_multi.norm()

    if regime == "structured":
        for qh in range(0, 7):
            q_raw[0, qh] = dir_sink * math.sqrt(d) * 0.90 + q_raw[0, qh] * 0.10
    for qh in range(7, 14):
        q_raw[0, qh] = dir_cluster * math.sqrt(d) * 0.90 + q_raw[0, qh] * 0.10
    for qh in range(14, 21):
        q_raw[0, qh] = dir_needle * math.sqrt(d) * 0.92 + q_raw[0, qh] * 0.08
    for qh in range(21, 28):
        q_raw[0, qh] = dir_multi * math.sqrt(d) * 0.88 + q_raw[0, qh] * 0.12

    q = q_raw.to(device=dev, dtype=torch.bfloat16)

    # Hot 64 tokens (sink + recent window)
    hot_k = (torch.randn((64, h_kv, d), generator=gen, dtype=torch.float32) * 0.25).to(dev)
    hot_v = (torch.randn((64, h_kv, d), generator=gen, dtype=torch.float32) * 0.40).to(dev)
    if regime == "structured":
        hot_k[:16, 0, :] = dir_sink.to(dev) * 15.0 + hot_k[:16, 0, :] * 0.1

    # Pre-choose spike / cluster target groups (realistic LLM logit separation > ln(1e6)=13.8)
    sink_groups = set(range(0, 12))
    cluster_groups = set(range(100, 120))
    needle_groups = {3141, 6283}
    multi_groups = set(range(500, 524)) | set(range(4000, 4024))

    raw_k_buf = pool.buffers(0).raw_k
    raw_v_buf = pool.buffers(0).raw_v
    signs = pool.signs_tensor
    sk_all = pool.sealed_k_tensor
    sv_all = pool.sealed_v_tensor

    t0 = time.perf_counter()
    ds = dir_sink.to(dev)
    dc = dir_cluster.to(dev)
    dn = dir_needle.to(dev)
    dm = dir_multi.to(dev)
    for g0 in range(0, num_groups, build_chunk_groups):
        g_cnt = min(build_chunk_groups, num_groups - g0)
        n_blks = g_cnt * SEALKV_TIERED_GROUP_BLOCKS
        # Background keys: realistic low intra-group radius (~2.5) with zero mean alignment
        k_chunk = (
            torch.randn(
                (g_cnt, SEALKV_TIERED_GROUP_TOKENS, h_kv, d), device=dev, dtype=torch.float32
            )
            * 0.20
        )
        v_chunk = (
            torch.randn(
                (g_cnt, SEALKV_TIERED_GROUP_TOKENS, h_kv, d), device=dev, dtype=torch.float32
            )
            * 0.40
        )

        for off in range(g_cnt):
            gid = g0 + off
            if regime == "structured" and gid in sink_groups:
                k_chunk[off, :, 0, :] = ds * 14.0 + k_chunk[off, :, 0, :] * 0.20
                v_chunk[off, :, 0, :] += 1.2
            if gid in cluster_groups:
                k_chunk[off, :, 1, :] = dc * 14.0 + k_chunk[off, :, 1, :] * 0.20
                v_chunk[off, :, 1, :] += 1.5
            if gid in needle_groups:
                k_chunk[off, 7, 2, :] = dn * 22.0
                v_chunk[off, 7, 2, :] = 3.0
            if gid in multi_groups:
                k_chunk[off, :, 3, :] = dm * 13.5 + k_chunk[off, :, 3, :] * 0.20
                v_chunk[off, :, 3, :] -= 1.0

        # Copy into raw pool blocks 1..n_blks, seal into sealed blocks 1..n_blks
        raw_k_buf[1 : 1 + n_blks].copy_(
            k_chunk.reshape(n_blks, SEALKV_BLOCK_SIZE, h_kv, d).to(torch.bfloat16)
        )
        raw_v_buf[1 : 1 + n_blks].copy_(
            v_chunk.reshape(n_blks, SEALKV_BLOCK_SIZE, h_kv, d).to(torch.bfloat16)
        )
        ids = torch.arange(1, 1 + n_blks, dtype=torch.int32, device=dev)
        pool.seal_blocks_all_layers(ids, ids)

        blk_ids = ids.reshape(g_cnt, SEALKV_TIERED_GROUP_BLOCKS)
        slots = list(range(1 + g0, 1 + g0 + g_cnt))
        index_pool.build_from_sealed(0, slots, sk_all[0], sv_all[0], signs, blk_ids)
        ev = host_store.store_groups_all_layers(slots, sk_all, sv_all, blk_ids)
        if ev is not None:
            ev.synchronize()

    torch.cuda.synchronize()
    return q, hot_k, hot_v, time.perf_counter() - t0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="1M-token single-layer CUDA benchmark for SealKV Tiered"
    )
    parser.add_argument("--context", type=int, default=1_000_000)
    parser.add_argument("--budget", type=int, default=64)
    parser.add_argument("--eps", type=float, default=0.05)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument(
        "--codec", choices=("sealkv_k4v2", "sealkv_k4v4", "sealkv_v2_k4v2"), default="sealkv_k4v2"
    )
    parser.add_argument("--regime", choices=("mixed", "structured"), default="mixed")
    parser.add_argument(
        "--out", type=Path, default=Path("benchmarks/results/sealkv-v3/cuda_1m_layer_bench.json")
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")
    if not cuda_kernels.has_sealkv_tiered():
        raise SystemExit("Compiled ayaka_cuda_kernels with SealKV Tiered symbols required")

    torch.cuda.reset_peak_memory_stats()
    num_groups = (args.context - 64) // SEALKV_TIERED_GROUP_TOKENS
    actual_context = 64 + num_groups * SEALKV_TIERED_GROUP_TOKENS
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=4,
        head_dim=128,
        dtype=DType.BF16,
        layout=KVLayoutKind.NHD,
        codec=args.codec,
        sink_blocks=4,
        window_blocks=4,
    )
    chunk_groups = 128
    pool = SealKVPool(
        spec,
        num_raw_blocks=1 + chunk_groups * SEALKV_TIERED_GROUP_BLOCKS,
        num_sealed_blocks=1 + chunk_groups * SEALKV_TIERED_GROUP_BLOCKS,
        device="cuda",
    )
    max_slots = num_groups + 1
    host_store = ActiveColdSlabStore(
        spec,
        max_slots=max_slots,
        max_batch=1,
        max_stage_groups=max(args.budget, 128),
        device="cuda",
    )
    index_pool = GroupIndexPool(spec, max_slots=max_slots, layout="guard_box4", device="cuda")
    q, hot_k, hot_v, build_s = _populate_1m_layer(
        spec,
        host_store,
        index_pool,
        pool,
        num_groups=num_groups,
        seed=2026,
        build_chunk_groups=chunk_groups,
        regime=args.regime,
    )

    # Free temporary build pool so steady-state VRAM reflects inference residency cleanly
    signs = pool.signs_tensor.clone()
    del pool
    torch.cuda.empty_cache()

    gpu_after_populate_mb = torch.cuda.memory_allocated() / (1024**2)
    executor = TieredSealKVExecutor(spec, host_store, index_pool, signs)
    scale = 1.0 / math.sqrt(spec.head_dim)

    # Compute hot partial once
    h_q = int(q.shape[1])
    group_sz = h_q // spec.num_kv_heads
    q_f = q.float().reshape(1, spec.num_kv_heads, group_sz, spec.head_dim) * scale
    s_hot = torch.einsum("bhgd,thd->bhgt", q_f, hot_k).reshape(1, h_q, 64)
    v_hot = hot_v.repeat_interleave(group_sz, dim=1).transpose(0, 1).unsqueeze(0).contiguous()
    hot_partial = partial_from_scores(s_hot, v_hot)
    candidate_slots = torch.arange(1, num_groups + 1, dtype=torch.int32, device="cuda").unsqueeze(0)

    modes: list[tuple[str, str, str]] = [
        ("full", "full", "calibrated"),
        ("drop", "drop", "calibrated"),
        ("tail", "tail", "calibrated"),
        ("guard_calibrated", "guard", "calibrated"),
        ("guard_certified", "guard", "certified"),
    ]

    ref_out: torch.Tensor | None = None
    results: dict[str, Any] = {}
    for label, mode, policy in modes:
        # Warmup
        out, st = executor.attend_layer(
            0,
            q,
            hot_partial,
            candidate_slots,
            budget=args.budget,
            scale=scale,
            mode=mode,  # type: ignore[arg-type]
            guard_policy=policy,  # type: ignore[arg-type]
            eps=args.eps,
        )
        torch.cuda.synchronize()
        if label == "full":
            ref_out = out.float().clone()

        times_ms: list[float] = []
        last_st = st
        for _ in range(args.reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out, last_st = executor.attend_layer(
                0,
                q,
                hot_partial,
                candidate_slots,
                budget=args.budget,
                scale=scale,
                mode=mode,  # type: ignore[arg-type]
                guard_policy=policy,  # type: ignore[arg-type]
                eps=args.eps,
            )
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        if ref_out is None:
            raise RuntimeError("full reference must run first")
        l2_err = (out.float() - ref_out).square().sum(dim=-1).sqrt()
        results[label] = {
            "median_ms": round(statistics.median(times_ms), 3),
            "min_ms": round(min(times_ms), 3),
            "max_ms": round(max(times_ms), 3),
            "max_l2_err": float(l2_err.max().item()),
            "mean_l2_err": float(l2_err.mean().item()),
            "groups_total": last_st.groups_total,
            "groups_read_max": last_st.groups_read_max,
            "escalations": last_st.escalations,
            "full_fallback": last_st.full_fallback,
            "max_mass_hi": last_st.max_mass_hi,
            "max_est_miss": last_st.max_est_miss,
            "max_err_tail_hi": last_st.max_err_tail_hi,
        }

    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    payload = {
        "device": torch.cuda.get_device_name(0),
        "codec": args.codec,
        "regime": args.regime,
        "context_tokens": actual_context,
        "num_groups": num_groups,
        "q_heads": 28,
        "kv_heads": 4,
        "head_dim": 128,
        "budget_groups": args.budget,
        "eps": args.eps,
        "build_seconds": round(build_s, 3),
        "cold_ram_mb": round(host_store.stats().host_cold_bytes / (1024**2), 2),
        "gpu_index_mb": round(index_pool.nbytes / (1024**2), 2),
        "gpu_after_populate_mb": round(gpu_after_populate_mb, 2),
        "cuda_peak_allocated_mb": round(peak_mb, 2),
        "modes": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
