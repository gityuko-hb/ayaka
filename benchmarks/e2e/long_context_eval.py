"""Reproducible long-context evaluation, coding-agent, and competitive benchmark harness.

Supports these deterministic modes:
- ``audit-memory``: LC3 KV breakdown + LC5 unified Pareto frontier across GPUs and 128K-1M.
- ``checkpoint-sweep``: LC4 fixed-stride vs adaptive recurrent state copy traffic & evictions.
- ``boundary``: LC1/LC2 exact ``T-1``/``T``/``T+1`` + ``T-N`` input / ``N`` output GPU/CPU test.
- ``quality``: LC9 seeded multi-needle, conflicting-update, and cross-file dependency tasks.
  ``--chat-template`` asks them as a user turn, which an instruction-tuned model needs to stop after
  the answer; ``--reasoning-effort`` sets its thinking.
- ``logits``: teacher-forced full-vocabulary logits of the same prompts with the answer appended,
  written to ``--logits-dir``; ``compare-logits`` turns two such directories into KL divergences.
- ``coding-agent``: LC10 multi-turn repo session with 90%, 95%, and 99% prefix reuse.
- ``compare``: LC11 paired alternating sequential engine benchmark with bootstrap 95% CI.

All raw run manifests go to ``benchmarks/results/`` (gitignored). Never modifies repository files.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import inspect
import json
import math
import os
import platform
import random
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import time
import urllib.request
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ayaka.configs.cache import CacheConfig, KVDtypeMode
from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.configs.model import ModelConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import ContextLengthError, InvalidRequestError
from ayaka.core.params import SamplingParams
from ayaka.core.request import GenerateRequest
from ayaka.core.types import RequestId
from ayaka.engine.long_context_planner import (
    LONG_CONTEXT_MODES,
    estimate_kv_breakdown,
    estimate_recurrent_state_slot_bytes,
    pareto_frontier,
    plan_long_context_configurations,
    select_operating_mode,
)
from ayaka.kvcache.state_slots import StateCheckpointStore
from ayaka.utils.dtypes import COMPUTE_DTYPES
from ayaka.utils.math_utils import div_ceil

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

type StateCheckpointPolicy = Literal["fixed", "adaptive"]
type QualitySuiteKind = Literal["core", "extended"]

_CORE_TASK_KINDS = ("multi_needle", "conflicting_update", "cross_file_dependency")
_EXTENDED_ONLY_TASK_KINDS = (
    "mrcr_ordered_copy",
    "nolima_semantic",
    "numeric_table_copy",
    "negation_state_tracking",
)
_EXACT_COPY_TASK_KINDS = frozenset({"multi_needle", "mrcr_ordered_copy", "numeric_table_copy"})
_NOLIMA_BRIDGES: tuple[tuple[str, str], ...] = (
    (
        "at the landmark famous for displaying the Mona Lisa",
        "to the famous art museum in Paris",
    ),
    (
        "beside the snow-capped volcanic cone dominating Honshu",
        "near the tallest mountain in Japan",
    ),
    (
        "inside the observatory studying the fourth orb from the Sun",
        "at the facility tracking the Red Planet",
    ),
    (
        "in the cold chamber calibrated to the freezing point of pure water",
        "in the vault held at zero degrees Celsius",
    ),
    (
        "within the conservatory honoring the deaf master who wrote the Ninth Symphony",
        "at the hall dedicated to Ludwig van Beethoven",
    ),
)
_ORDINALS = ("first", "second", "third", "fourth", "fifth")

_GIB = 1024**3
_MIB = 1024**2
_DTYPES = {d.label: d for d in COMPUTE_DTYPES}
_TARGET_LENGTHS = (131_072, 262_144, 524_288, 1_000_000)


def qwen36_35b_a3b_config() -> ModelConfig:
    """Official Qwen/Qwen3.6-35B-A3B geometry (30 GDN + 10 full attention, 256E top-8)."""
    return ModelConfig.from_hf_config(
        {
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "tie_word_embeddings": False,
            "text_config": {
                "vocab_size": 248320,
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "full_attention_interval": 4,
                "layer_types": [
                    "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)
                ],
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "partial_rotary_factor": 0.25,
                "rope_theta": 10_000_000.0,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 262144,
            },
        }
    )


def qwen38_27b_config() -> ModelConfig:
    """Official Qwen/Qwen3.8-27B dense geometry (48 GDN + 16 full attention)."""
    return ModelConfig.from_hf_config(
        {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "tie_word_embeddings": False,
            "text_config": {
                "vocab_size": 248320,
                "hidden_size": 5120,
                "intermediate_size": 17408,
                "num_hidden_layers": 64,
                "full_attention_interval": 4,
                "layer_types": [
                    "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(64)
                ],
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "partial_rotary_factor": 0.25,
                "rope_theta": 10_000_000.0,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 262144,
            },
        }
    )


def decode_rate_tps(committed_tokens: int, first_token_s: float, last_token_s: float) -> float:
    """Standard decode rate ``(N - 1) / (t_last - t_first)`` for ``N > 1``."""
    if committed_tokens <= 1:
        return 0.0
    elapsed = last_token_s - first_token_s
    return (committed_tokens - 1) / elapsed if elapsed > 0.0 else 0.0


def paired_ratio_bootstrap_ci(
    candidate: list[float],
    baseline: list[float],
    *,
    resamples: int = 4000,
    seed: int = 2026,
) -> dict[str, float]:
    """Compute paired median ratio and 95% percentile bootstrap CI over matched rounds."""
    if len(candidate) != len(baseline) or not candidate:
        raise ValueError("candidate and baseline must be non-empty lists of equal length")
    ratios = [c / b for c, b in zip(candidate, baseline, strict=True) if b > 0.0]
    if not ratios:
        raise ValueError("baseline values must be positive")
    point = statistics.median(ratios)
    rng = random.Random(seed)  # noqa: S311 - deterministic benchmark bootstrap resampling
    n = len(ratios)
    boot = sorted(
        statistics.median(ratios[rng.randrange(n)] for _ in range(n)) for _ in range(resamples)
    )
    lo = boot[max(0, int(0.025 * resamples))]
    hi = boot[min(resamples - 1, int(0.975 * resamples))]
    return {
        "n_pairs": float(n),
        "median_ratio": point,
        "ci95_low": lo,
        "ci95_high": hi,
        "significant_win": 1.0 if lo > 1.0 else 0.0,
    }


@dataclass(frozen=True, slots=True)
class QualityCase:
    """One deterministic long-context quality evaluation prompt and expected answer."""

    case_id: str
    task_kind: str
    seed: int
    depth_fraction: float
    prompt: str
    expected_answer: str


def build_quality_suite(
    target_chars: int,
    *,
    seeds: tuple[int, ...] = (11, 23, 37),
) -> list[QualityCase]:
    """Build multi-needle, conflicting-update, and cross-file code dependency cases."""
    cases: list[QualityCase] = []
    depths = (0.10, 0.30, 0.50, 0.70, 0.90)
    filler_line = (
        "Log entry: worker routine heartbeat confirmed telemetry checksum nominal across shard.\n"
    )
    for seed in seeds:
        rng = random.Random(seed)  # noqa: S311 - deterministic synthetic benchmark generator
        # 1. Multi-needle retrieval with distractors across 5 depths.
        needles = [
            (d, f"KEY_{seed}_{i}", f"{rng.randint(100000, 999999)}") for i, d in enumerate(depths)
        ]
        target_depth, target_key, target_val = needles[seed % len(needles)]
        chunks: list[str] = ["System archive log:\n"]
        total_lines = max(20, target_chars // len(filler_line))
        insert_map = {
            max(1, min(total_lines - 1, int(d * total_lines))): (k, v) for d, k, v in needles
        }
        for line_idx in range(total_lines):
            if line_idx in insert_map:
                k, v = insert_map[line_idx]
                chunks.append(f"RECORD {k} = {v}\n")
            elif line_idx % 17 == 0:
                chunks.append(f"DISTRACTOR KEY_{seed}_X = {rng.randint(100000, 999999)}\n")
            else:
                chunks.append(filler_line)
        chunks.append(
            f"\nQuestion: What is the exact numeric value assigned to {target_key}? "
            "Answer with ONLY the digits.\nAnswer:"
        )
        cases.append(
            QualityCase(
                case_id=f"multi_needle_s{seed}",
                task_kind="multi_needle",
                seed=seed,
                depth_fraction=target_depth,
                prompt="".join(chunks),
                expected_answer=target_val,
            )
        )

        # 2. Conflicting update resolution (3 chronological updates; final value must win).
        v_old = str(rng.randint(1000, 4999))
        v_mid = str(rng.randint(5000, 7999))
        v_new = str(rng.randint(8000, 9999))
        u_lines = max(24, target_chars // len(filler_line))
        u_parts: list[str] = ["Configuration revision history:\n"]
        for line_idx in range(u_lines):
            if line_idx == u_lines // 6:
                u_parts.append(f"UPDATE v1: DEPLOY_PORT = {v_old}\n")
            elif line_idx == u_lines // 2:
                u_parts.append(f"UPDATE v2: DEPLOY_PORT = {v_mid}\n")
            elif line_idx == (5 * u_lines) // 6:
                u_parts.append(f"UPDATE v3 (FINAL): DEPLOY_PORT = {v_new}\n")
            else:
                u_parts.append(filler_line)
        u_parts.append(
            "\nQuestion: What is the FINAL value of DEPLOY_PORT? Answer with ONLY the digits.\n"
            "Answer:"
        )
        cases.append(
            QualityCase(
                case_id=f"conflict_update_s{seed}",
                task_kind="conflicting_update",
                seed=seed,
                depth_fraction=5.0 / 6.0,
                prompt="".join(u_parts),
                expected_answer=v_new,
            )
        )

        # 3. Cross-file repository dependency reasoning.
        base_num = rng.randint(10, 45)
        offset_num = rng.randint(5, 30)
        expected_sum = str(base_num + offset_num)
        c_lines = max(24, target_chars // len(filler_line))
        c_parts: list[str] = ["Repository snapshot:\n"]
        for line_idx in range(c_lines):
            if line_idx == c_lines // 5:
                c_parts.append(f"# file: src/constants.py\nBASE_LIMIT = {base_num}\n")
            elif line_idx == (3 * c_lines) // 5:
                c_parts.append(
                    f"# file: src/config.py\nfrom constants import BASE_LIMIT\n"
                    f"EXTRA_LIMIT = {offset_num}\n"
                    "TOTAL_LIMIT = BASE_LIMIT + EXTRA_LIMIT\n"
                )
            else:
                c_parts.append(f"# file: src/mod_{line_idx}.py\nVALUE_{line_idx} = {line_idx}\n")
        c_parts.append(
            "\nQuestion: What integer does TOTAL_LIMIT evaluate to in src/config.py? "
            "Answer with ONLY the integer.\nAnswer:"
        )
        cases.append(
            QualityCase(
                case_id=f"cross_file_code_s{seed}",
                task_kind="cross_file_dependency",
                seed=seed,
                depth_fraction=0.60,
                prompt="".join(c_parts),
                expected_answer=expected_sum,
            )
        )
    return cases


def build_extended_quality_suite(
    target_chars: int,
    *,
    seeds: tuple[int, ...] = (11, 23, 37),
) -> list[QualityCase]:
    """Build the core suite plus 4 long-context failure probes beyond SWE-bench.

    Adds:
    - ``mrcr_ordered_copy``: near-duplicate needles differentiated by occurrence order (exposes
      K-quantization noise and coarse block summaries).
    - ``nolima_semantic``: zero lexical overlap between needle clue and query (exposes lexical-only
      sparse routing).
    - ``numeric_table_copy``: exact multi-field JSON copy from scattered ledger rows (exposes V2
      quantization corruption and structured-output drift).
    - ``negation_state_tracking``: chronological policy overrides and explicit revocations across
      depth (exposes recurrent state drift and mid-context sparse eviction).
    """
    cases = build_quality_suite(target_chars, seeds=seeds)
    depths = (0.08, 0.28, 0.50, 0.72, 0.90)
    filler_line = (
        "Archive entry: periodic telemetry audit confirmed nominal checksum across storage shard.\n"
    )
    total_lines = max(30, target_chars // len(filler_line))

    for seed in seeds:
        rng = random.Random(seed + 1009)  # noqa: S311 - deterministic synthetic benchmark generator

        # 4. MRCR-lite: 5 near-duplicate memos for the same topic; retrieve the k-th verbatim.
        topic = f"ORION_AUDIT_{seed}"
        payloads = [
            f"{chr(65 + (seed + i) % 26)}{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"
            for i in range(len(depths))
        ]
        target_occ = seed % len(depths)
        mrcr_positions = {
            max(1, min(total_lines - 1, int(d * total_lines))): i for i, d in enumerate(depths)
        }
        m_parts: list[str] = ["Multi-round compliance archive:\n"]
        for line_idx in range(total_lines):
            if line_idx in mrcr_positions:
                occ = mrcr_positions[line_idx]
                m_parts.append(f"MEMO TOPIC={topic} STATUS=RECORDED PAYLOAD={payloads[occ]}\n")
            elif line_idx % 19 == 0:
                decoy = f"Z{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"
                m_parts.append(f"MEMO TOPIC=LYRA_AUDIT_{seed} STATUS=RECORDED PAYLOAD={decoy}\n")
            else:
                m_parts.append(filler_line)
        m_parts.append(
            f"\nQuestion: What is the exact PAYLOAD of the {_ORDINALS[target_occ]} "
            f"MEMO with TOPIC={topic} in chronological order? Answer with ONLY the payload.\n"
            "Answer:"
        )
        cases.append(
            QualityCase(
                case_id=f"mrcr_ordered_s{seed}",
                task_kind="mrcr_ordered_copy",
                seed=seed,
                depth_fraction=depths[target_occ],
                prompt="".join(m_parts),
                expected_answer=payloads[target_occ],
            )
        )

        # 5. NoLiMa-lite: zero lexical overlap between planted clue and question.
        bridge_idx = seed % len(_NOLIMA_BRIDGES)
        needle_clue, query_phrase = _NOLIMA_BRIDGES[bridge_idx]
        target_depth_nl = depths[(seed + 2) % len(depths)]
        target_line_nl = max(1, min(total_lines - 1, int(target_depth_nl * total_lines)))
        parcel_id = f"PX{rng.randint(10000, 99999)}"
        n_parts: list[str] = ["Dispatch logbook:\n"]
        for line_idx in range(total_lines):
            if line_idx == target_line_nl:
                n_parts.append(
                    f"Courier note: sealed crate {parcel_id} was deposited {needle_clue}.\n"
                )
            elif line_idx % 23 == 0:
                decoy_id = f"PX{rng.randint(10000, 99999)}"
                n_parts.append(
                    f"Courier note: routine crate {decoy_id} cleared customs at "
                    f"Pier {line_idx % 9}.\n"
                )
            else:
                n_parts.append(filler_line)
        n_parts.append(
            f"\nQuestion: Which identifier corresponds to the item sent {query_phrase}? "
            "Answer with ONLY the identifier.\nAnswer:"
        )
        cases.append(
            QualityCase(
                case_id=f"nolima_semantic_s{seed}",
                task_kind="nolima_semantic",
                seed=seed,
                depth_fraction=target_depth_nl,
                prompt="".join(n_parts),
                expected_answer=parcel_id,
            )
        )

        # 6. Numeric table exact-copy JSON (V2 quantization & structured output stress test).
        quarters = ("Q1_FY26", "Q2_FY26", "Q3_FY26", "Q4_FY26")
        q_depths = (0.15, 0.38, 0.62, 0.85)
        rows_data: list[dict[str, Any]] = []
        for q_label in quarters:
            rev = f"{rng.randint(100, 999)}.{rng.randint(10, 99)}"
            margin = rng.randint(1100, 4800)
            audit = f"A{rng.randint(100, 999)}{chr(65 + rng.randrange(26))}"
            rows_data.append(
                {
                    "quarter": q_label,
                    "revenue_musd": rev,
                    "margin_bps": margin,
                    "audit_id": audit,
                }
            )
        target_q_idx = (seed + 1) % len(quarters)
        target_row = rows_data[target_q_idx]
        q_insert = {
            max(1, min(total_lines - 1, int(d * total_lines))): rows_data[i]
            for i, d in enumerate(q_depths)
        }
        t_parts: list[str] = ["Consolidated financial filing:\n"]
        for line_idx in range(total_lines):
            if line_idx in q_insert:
                r = q_insert[line_idx]
                t_parts.append(
                    f"LEDGER_ROW period={r['quarter']} revenue_musd={r['revenue_musd']} "
                    f"margin_bps={r['margin_bps']} audit_id={r['audit_id']}\n"
                )
            elif line_idx % 21 == 0:
                t_parts.append(
                    f"LEDGER_ROW period=Q{(line_idx % 4) + 1}_FY24 "
                    f"revenue_musd={rng.randint(100, 999)}.{rng.randint(10, 99)} "
                    f"margin_bps={rng.randint(1100, 4800)} audit_id=H{rng.randint(100, 999)}Z\n"
                )
            else:
                t_parts.append(filler_line)
        t_parts.append(
            f"\nQuestion: Extract the LEDGER_ROW for period={target_row['quarter']} as compact "
            'JSON with keys "quarter", "revenue_musd", "margin_bps", "audit_id". '
            "Write revenue_musd as a string and margin_bps as a number.\nAnswer:"
        )
        cases.append(
            QualityCase(
                case_id=f"numeric_table_s{seed}",
                task_kind="numeric_table_copy",
                seed=seed,
                depth_fraction=q_depths[target_q_idx],
                prompt="".join(t_parts),
                expected_answer=json.dumps(target_row, separators=(",", ":")),
            )
        )

        # 7. Sequential state tracking with explicit negations/revocations across depth.
        flag_name = f"GATE_POLICY_{seed}"
        rev_lines = [max(1, min(total_lines - 1, int(d * total_lines))) for d in depths]
        final_enabled = (seed % 2) == 0
        final_limit = rng.randint(200, 899)
        events = [
            (rev_lines[0], f"POLICY {flag_name}: ENABLE limit={rng.randint(10, 99)}"),
            (rev_lines[1], f"POLICY {flag_name}: REVOKE (NOT enabled; limit=0)"),
            (rev_lines[2], f"POLICY {flag_name}: REINSTATE ENABLE limit={rng.randint(100, 199)}"),
            (
                rev_lines[3],
                f"POLICY {flag_name}: OVERRIDE ENABLE limit={final_limit}"
                if final_enabled
                else f"POLICY {flag_name}: REVOKE (DISABLED; supersede all prior grants, limit=0)",
            ),
            (
                rev_lines[4],
                f"POLICY {flag_name}: AUDIT NOTE confirm previous directive stands unchanged"
                if final_enabled
                else f"POLICY {flag_name}: AUDIT NOTE confirm revocation remains in effect",
            ),
        ]
        ev_map = dict(events)
        s_parts: list[str] = ["Access control changelog:\n"]
        for line_idx in range(total_lines):
            if line_idx in ev_map:
                s_parts.append(ev_map[line_idx] + "\n")
            elif line_idx % 25 == 0:
                s_parts.append(
                    f"POLICY OTHER_GATE_{line_idx % 7}: ENABLE limit={rng.randint(10, 99)}\n"
                )
            else:
                s_parts.append(filler_line)
        expected_state = f"ENABLED:{final_limit}" if final_enabled else "DISABLED:0"
        s_parts.append(
            f"\nQuestion: After applying every directive and revocation in order, what is the "
            f"final state of {flag_name}? Format strictly as ENABLED:<limit> or DISABLED:0.\n"
            "Answer:"
        )
        cases.append(
            QualityCase(
                case_id=f"negation_state_s{seed}",
                task_kind="negation_state_tracking",
                seed=seed,
                depth_fraction=depths[3],
                prompt="".join(s_parts),
                expected_answer=expected_state,
            )
        )
    return cases


def fit_quality_suite(
    target_tokens: int,
    count_tokens: Callable[[str], int],
    *,
    seeds: tuple[int, ...] = (11, 23, 37),
    fill: float = 0.97,
    suite: QualitySuiteKind = "core",
) -> list[QualityCase]:
    """Build the suite so that every prompt takes ``fill`` to 1.0 of ``target_tokens``.

    The filler of each task kind differs in characters per token, so each kind is sized on its own.
    """
    builder = build_extended_quality_suite if suite == "extended" else build_quality_suite
    kinds = (
        _CORE_TASK_KINDS + _EXTENDED_ONLY_TASK_KINDS if suite == "extended" else _CORE_TASK_KINDS
    )
    fitted: list[QualityCase] = []
    for kind in kinds:
        # A token is at least one character, so the first try always fits; then scale it up.
        chars = max(512, target_tokens)
        best: list[QualityCase] = []
        for _ in range(8):
            cases = [c for c in builder(chars, seeds=seeds) if c.task_kind == kind]
            longest = max(count_tokens(c.prompt) for c in cases)
            if longest <= target_tokens:
                best = cases
                if longest >= fill * target_tokens:
                    break
            chars = max(512, int(chars * 0.985 * target_tokens / longest))
        if not best:
            raise ValueError(f"no {kind} prompt fits {target_tokens} tokens")
        fitted.extend(best)
    return fitted


def mcnemar_exact_p(
    baseline_hits: Sequence[bool],
    candidate_hits: Sequence[bool],
) -> dict[str, float]:
    """Exact two-sided binomial McNemar test on paired binary exact-match outcomes."""
    if len(baseline_hits) != len(candidate_hits) or not baseline_hits:
        raise ValueError("baseline_hits and candidate_hits must be non-empty of equal length")
    n = len(baseline_hits)
    b_only = sum(1 for b, c in zip(baseline_hits, candidate_hits, strict=True) if b and not c)
    c_only = sum(1 for b, c in zip(baseline_hits, candidate_hits, strict=True) if c and not b)
    disc = b_only + c_only
    if disc == 0:
        p_val = 1.0
    else:
        k = min(b_only, c_only)
        tail = sum(math.comb(disc, i) for i in range(k + 1)) / (2**disc)
        p_val = min(1.0, 2.0 * tail)
    base_acc = sum(1 for x in baseline_hits if x) / n
    cand_acc = sum(1 for x in candidate_hits if x) / n
    return {
        "n_pairs": float(n),
        "baseline_acc": round(base_acc, 4),
        "candidate_acc": round(cand_acc, 4),
        "delta_pp": round((cand_acc - base_acc) * 100.0, 3),
        "baseline_only": float(b_only),
        "candidate_only": float(c_only),
        "p_value": round(p_val, 6),
    }


def paired_accuracy_bootstrap_ci(
    baseline_hits: Sequence[bool],
    candidate_hits: Sequence[bool],
    *,
    resamples: int = 4000,
    seed: int = 2026,
) -> dict[str, float]:
    """Paired bootstrap 95% CI on accuracy difference ``(candidate - baseline) * 100`` (pp)."""
    if len(baseline_hits) != len(candidate_hits) or not baseline_hits:
        raise ValueError("baseline_hits and candidate_hits must be non-empty of equal length")
    diffs = [
        (100.0 if c else 0.0) - (100.0 if b else 0.0)
        for b, c in zip(baseline_hits, candidate_hits, strict=True)
    ]
    n = len(diffs)
    point = sum(diffs) / n
    rng = random.Random(seed)  # noqa: S311 - deterministic benchmark bootstrap resampling
    boot = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo = boot[max(0, int(0.025 * resamples))]
    hi = boot[min(resamples - 1, int(0.975 * resamples))]
    return {
        "n_pairs": float(n),
        "delta_pp": round(point, 3),
        "ci95_low_pp": round(lo, 3),
        "ci95_high_pp": round(hi, 3),
    }


def summarize_length_depth_matrix(
    rows: Sequence[dict[str, Any]],
    *,
    depth_bins: int = 5,
    effective_retention_ratio: float = 0.90,
) -> dict[str, Any]:
    """Build stratified Length x Depth accuracy breakdown and effective context length."""
    by_task: dict[str, list[dict[str, Any]]] = {}
    by_depth: dict[str, list[dict[str, Any]]] = {}
    by_length: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_task.setdefault(str(row["task_kind"]), []).append(row)
        depth = float(row.get("depth_fraction", 0.0))
        bin_idx = min(depth_bins - 1, max(0, int(depth * depth_bins)))
        lo_pct = round(100 * bin_idx / depth_bins)
        hi_pct = round(100 * (bin_idx + 1) / depth_bins)
        by_depth.setdefault(f"{lo_pct:02d}-{hi_pct:02d}%", []).append(row)
        if "context_len" in row and row["context_len"] is not None:
            by_length.setdefault(int(row["context_len"]), []).append(row)

    def _acc(items: Sequence[dict[str, Any]]) -> float:
        return round(sum(1 for r in items if bool(r["exact_match"])) / max(len(items), 1), 4)

    length_summary = {
        str(length): {"count": len(items), "accuracy": _acc(items)}
        for length, items in sorted(by_length.items())
    }
    effective_context_len: int | None = None
    if by_length:
        sorted_lengths = sorted(by_length)
        short_acc = _acc(by_length[sorted_lengths[0]])
        floor = short_acc * effective_retention_ratio
        for length in sorted_lengths:
            if _acc(by_length[length]) >= floor and short_acc > 0.0:
                effective_context_len = length
            else:
                break

    return {
        "overall_accuracy": _acc(rows),
        "by_task": {k: {"count": len(v), "accuracy": _acc(v)} for k, v in sorted(by_task.items())},
        "by_depth_bin": {
            k: {"count": len(v), "accuracy": _acc(v)} for k, v in sorted(by_depth.items())
        },
        "by_context_len": length_summary,
        "effective_context_len": effective_context_len,
    }


def _index_quality_cases(
    report: dict[str, Any],
) -> tuple[dict[tuple[int | None, str], dict[str, Any]], list[dict[str, Any]]]:
    default_len = report.get("context_len")
    indexed: dict[tuple[int | None, str], dict[str, Any]] = {}
    duplicates: list[dict[str, Any]] = []
    for case in report.get("cases", []):
        ctx_raw = case.get("context_len", default_len)
        ctx_len = None if ctx_raw is None else int(ctx_raw)
        key = (ctx_len, str(case["case_id"]))
        if key in indexed:
            duplicates.append({"context_len": ctx_len, "case_id": key[1]})
        else:
            indexed[key] = case
    return indexed, duplicates


def _is_failed_quality_case(case: dict[str, Any]) -> bool:
    status = case.get("status")
    if status is not None and str(status) not in ("ok", "completed"):
        return True
    if bool(case.get("timed_out")):
        return True
    return bool(case.get("error"))


def _case_key_dict(key: tuple[int | None, str]) -> dict[str, Any]:
    return {"context_len": key[0], "case_id": key[1]}


def compare_quality_reports(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    *,
    max_drop_pp: float = 1.0,
    exact_copy_max_drop_pp: float = 0.5,
) -> dict[str, Any]:
    """Compare candidate quality against R0/R1 baseline with paired statistical gates."""
    base_cases, dup_base = _index_quality_cases(baseline_report)
    cand_cases, dup_cand = _index_quality_cases(candidate_report)
    missing_keys = sorted(set(base_cases) - set(cand_cases), key=lambda k: (k[0] or 0, k[1]))
    unexpected_keys = sorted(set(cand_cases) - set(base_cases), key=lambda k: (k[0] or 0, k[1]))
    shared_keys = sorted(set(base_cases) & set(cand_cases), key=lambda k: (k[0] or 0, k[1]))
    if not shared_keys:
        raise ValueError(
            "baseline and candidate reports have no overlapping (context_len, case_id)"
        )

    metadata_mismatches: list[dict[str, Any]] = []
    baseline_failed: list[dict[str, Any]] = []
    candidate_failed: list[dict[str, Any]] = []
    for k in shared_keys:
        bc = base_cases[k]
        cc = cand_cases[k]
        for field in (
            "task_kind",
            "context_len",
            "expected",
            "expected_answer",
            "prompt_sha256",
            "seed",
            "depth_fraction",
        ):
            if field in bc and field in cc and bc[field] != cc[field]:
                metadata_mismatches.append(
                    {
                        **_case_key_dict(k),
                        "field": field,
                        "baseline": bc[field],
                        "candidate": cc[field],
                    }
                )
        if _is_failed_quality_case(bc):
            baseline_failed.append(_case_key_dict(k))
        if _is_failed_quality_case(cc):
            candidate_failed.append(_case_key_dict(k))

    integrity_errors: list[str] = []
    if dup_base:
        integrity_errors.append(f"duplicate baseline cases: {dup_base}")
    if dup_cand:
        integrity_errors.append(f"duplicate candidate cases: {dup_cand}")
    if missing_keys:
        integrity_errors.append(
            f"missing candidate cases: {[_case_key_dict(k) for k in missing_keys]}"
        )
    if unexpected_keys:
        integrity_errors.append(
            f"unexpected candidate cases: {[_case_key_dict(k) for k in unexpected_keys]}"
        )
    if metadata_mismatches:
        integrity_errors.append(f"metadata mismatches: {metadata_mismatches}")
    if baseline_failed:
        integrity_errors.append(f"baseline failed/timed-out cases: {baseline_failed}")
    if candidate_failed:
        integrity_errors.append(f"candidate failed/timed-out cases: {candidate_failed}")
    integrity_ok = not integrity_errors

    base_hits = [
        bool(base_cases[k]["exact_match"]) and not _is_failed_quality_case(base_cases[k])
        for k in shared_keys
    ]
    cand_hits = [
        bool(cand_cases[k]["exact_match"]) and not _is_failed_quality_case(cand_cases[k])
        for k in shared_keys
    ]
    overall_mc = mcnemar_exact_p(base_hits, cand_hits)
    overall_ci = paired_accuracy_bootstrap_ci(base_hits, cand_hits)

    by_task: dict[str, dict[str, Any]] = {}
    task_names = sorted({str(base_cases[k]["task_kind"]) for k in shared_keys})
    exact_copy_failures: list[str] = []
    json_schema_breaks = 0
    for task in task_names:
        keys_t = [k for k in shared_keys if str(base_cases[k]["task_kind"]) == task]
        bh = [
            bool(base_cases[k]["exact_match"]) and not _is_failed_quality_case(base_cases[k])
            for k in keys_t
        ]
        ch = [
            bool(cand_cases[k]["exact_match"]) and not _is_failed_quality_case(cand_cases[k])
            for k in keys_t
        ]
        mc = mcnemar_exact_p(bh, ch)
        ci = paired_accuracy_bootstrap_ci(bh, ch)
        by_task[task] = {"mcnemar": mc, "bootstrap_ci": ci}
        if task in _EXACT_COPY_TASK_KINDS and mc["delta_pp"] < -exact_copy_max_drop_pp:
            exact_copy_failures.append(task)
        if task == "numeric_table_copy":
            for k in keys_t:
                if bool(base_cases[k].get("json_valid", True)) and (
                    not bool(cand_cases[k].get("json_valid", True))
                    or _is_failed_quality_case(cand_cases[k])
                ):
                    json_schema_breaks += 1

    passed = (
        integrity_ok
        and overall_mc["delta_pp"] >= -max_drop_pp
        and not exact_copy_failures
        and json_schema_breaks == 0
    )
    return {
        "mode": "compare-quality",
        "n_shared_cases": len(shared_keys),
        "integrity_ok": integrity_ok,
        "integrity_errors": integrity_errors,
        "duplicate_baseline_cases": dup_base,
        "duplicate_candidate_cases": dup_cand,
        "missing_cases": [_case_key_dict(k) for k in missing_keys],
        "unexpected_cases": [_case_key_dict(k) for k in unexpected_keys],
        "metadata_mismatches": metadata_mismatches,
        "baseline_failed_cases": baseline_failed,
        "candidate_failed_cases": candidate_failed,
        "max_drop_pp": max_drop_pp,
        "exact_copy_max_drop_pp": exact_copy_max_drop_pp,
        "overall_mcnemar": overall_mc,
        "overall_bootstrap_ci": overall_ci,
        "by_task": by_task,
        "exact_copy_gate_failures": exact_copy_failures,
        "json_schema_breaks": json_schema_breaks,
        "passed": passed,
    }


def _host_env_manifest() -> dict[str, Any]:
    git_sha = "unknown"
    git_bin = shutil.which("git")
    if git_bin is not None:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            git_sha = subprocess.check_output(  # noqa: S603 - fixed git rev-parse arguments
                [git_bin, "rev-parse", "--short", "HEAD"],
                cwd=str(Path(__file__).resolve().parent),
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
    info: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_sha": git_sha,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_mib"] = int(props.total_memory // _MIB)
            info["gpu_cc"] = f"{props.major}.{props.minor}"
    except Exception:
        info["torch"] = "unavailable"
    return info


def _device_vram_bytes() -> int | None:
    """Free memory of the current CUDA device, or ``None`` without one.

    A 24 GB card with ECC on (an L4) offers about 22 GiB: a plan for ``24 * GiB`` overfills it.
    """
    try:
        import torch
    except ImportError:
        return None
    return int(torch.cuda.mem_get_info()[0]) if torch.cuda.is_available() else None


def run_audit_memory() -> dict[str, Any]:
    """Compute exact LC3 KV tables & LC5 Pareto/mode plans across GPUs and 128K-1M."""
    models = {
        "Qwen3.6-35B-A3B": (qwen36_35b_a3b_config(), 8.0, 8.0),
        "Qwen3.8-27B-BF16": (qwen38_27b_config(), 16.0, 16.0),
        "Qwen3.8-27B-FP8": (qwen38_27b_config(), 8.0, 8.0),
        "Qwen3.8-27B-INT4": (qwen38_27b_config(), 4.5, 4.5),
    }
    kv_tables: dict[str, Any] = {}
    for label, (cfg, _, _) in models.items():
        if label.startswith("Qwen3.8-27B-") and label != "Qwen3.8-27B-BF16":
            continue
        base_label = "Qwen3.8-27B" if label.startswith("Qwen3.8-27B") else label
        kv_tables[base_label] = {
            "state_slot_mib": estimate_recurrent_state_slot_bytes(cfg) / _MIB,
            "contexts": {},
        }
        for ctx in _TARGET_LENGTHS:
            kv_tables[base_label]["contexts"][str(ctx)] = {}
            for codec in ("auto", "fp8", "sealkv_k4v4", "sealkv_k4v2", "sealkv_k2v2"):
                bd = estimate_kv_breakdown(cfg, ctx, codec=codec, chunk_tokens=2048, max_running=1)
                kv_tables[base_label]["contexts"][str(ctx)][codec] = {
                    "theoretical_gib": round(bd.theoretical_kv_payload_bytes / _GIB, 4),
                    "total_device_kv_gib": round(bd.total_device_kv_bytes / _GIB, 4),
                    "compressed_storage_gib": round(bd.compressed_block_storage_bytes / _GIB, 4),
                    "metadata_gib": round(bd.quantization_metadata_bytes / _GIB, 4),
                    "raw_sink_mib": round(bd.raw_sink_bytes / _MIB, 2),
                    "raw_window_mib": round(bd.raw_window_bytes / _MIB, 2),
                    "inflight_mib": round(bd.inflight_prefill_bytes / _MIB, 2),
                    "alignment_mib": round(bd.alignment_overhead_bytes / _MIB, 2),
                    "effective_bits_per_value": round(bd.effective_bits_per_value, 3),
                }

    gpu_tiers_gb = (4, 6, 8, 12, 16, 24, 48)
    tiers = [(f"{gb}GB", gb * _GIB) for gb in gpu_tiers_gb]
    if (measured := _device_vram_bytes()) is not None:
        tiers.append(("this_gpu", measured))
    unified_plans: dict[str, Any] = {}
    for label, (cfg, non_exp_b, exp_b) in models.items():
        unified_plans[label] = {}
        for tier, vram_bytes in tiers:
            vram_gb = vram_bytes / _GIB
            host_gb = 16 if vram_gb <= 8 else (64 if vram_gb <= 24 else 128)
            tier_map: dict[str, Any] = {}
            for ctx in _TARGET_LENGTHS:
                cands = plan_long_context_configurations(
                    cfg,
                    vram_bytes=vram_bytes,
                    host_ram_bytes=host_gb * _GIB,
                    target_context=ctx,
                    non_expert_bits=non_exp_b,
                    expert_bits=exp_b,
                    chunk_sizes=(1024, 2048),
                    max_running_options=(1,),
                )
                front = pareto_frontier(cands)
                modes = {}
                for m in LONG_CONTEXT_MODES:
                    sel = select_operating_mode(cands, m)
                    modes[m] = (
                        None
                        if sel is None
                        else {
                            "kv_codec": sel.kv_codec,
                            "chunk_tokens": sel.chunk_tokens,
                            "expert_slots": sel.expert_slots,
                            "expert_residency": round(sel.expert_residency_ratio, 3),
                            "vram_total_gib": round(sel.vram_total_bytes / _GIB, 3),
                            "vram_kv_gib": round(sel.vram_kv_bytes / _GIB, 3),
                            "vram_rotary_mib": round(sel.vram_rotary_bytes / _MIB, 1),
                            "vram_state_mib": round(sel.vram_state_bytes / _MIB, 1),
                            "host_ram_gib": round(sel.host_ram_total_bytes / _GIB, 3),
                            "yarn_factor": sel.yarn_factor,
                        }
                    )
                tier_map[str(ctx)] = {
                    "feasible_count": sum(1 for c in cands if c.feasible),
                    "pareto_count": len(front),
                    "limiting_reasons": sorted(
                        {c.limiting_budget for c in cands if not c.feasible}
                    ),
                    "modes": modes,
                }
            unified_plans[label][tier] = tier_map

    return {
        "mode": "audit-memory",
        "environment": _host_env_manifest(),
        "kv_tables": kv_tables,
        "unified_plans": unified_plans,
    }


def _plan_blocks_fallback(
    prompt_blocks: int, *, budget_bytes: int, slot_bytes: int, stride: int, policy: str
) -> list[int]:
    if budget_bytes <= 0 or slot_bytes > budget_bytes or prompt_blocks <= 0:
        return []
    if policy == "fixed":
        blocks = [idx for idx in range(prompt_blocks) if (idx + 1) % stride == 0]
        tail = prompt_blocks - 2
        if tail >= 0 and tail not in blocks:
            blocks.append(tail)
        return sorted(blocks)
    cap = budget_bytes // slot_bytes
    if cap <= 0:
        return []
    tail = prompt_blocks - 2
    if cap == 1:
        return [tail] if tail >= 0 else []
    selected: list[int] = []
    if prompt_blocks > stride + 2:
        selected.append(stride - 1)
    if cap > 2 and tail > 0:
        interior_slots = cap - 2
        budget_stride = max(stride, div_ceil(max(1, prompt_blocks - 2), interior_slots + 1))
        for idx in range(prompt_blocks - 2):
            pos1 = idx + 1
            if idx in selected:
                continue
            if pos1 < 4 * stride:
                depth_stride = stride
            elif pos1 < 16 * stride:
                depth_stride = stride * 4
            elif pos1 < 64 * stride:
                depth_stride = stride * 16
            else:
                depth_stride = stride * 64
            if pos1 % max(depth_stride, budget_stride) == 0:
                selected.append(idx)
    if tail >= 0 and tail not in selected:
        selected.append(tail)
    return sorted(selected)


def run_checkpoint_sweep() -> dict[str, Any]:
    """Compare fixed strides vs adaptive recurrent checkpointing at 128K-1M tokens."""
    models = {
        "Qwen3.6-35B-A3B": int(61.875 * _MIB),
        "Qwen3.8-27B": int(147.75 * _MIB),
    }
    native_adaptive = "policy" in inspect.signature(StateCheckpointStore.__init__).parameters
    results: dict[str, Any] = {}
    for model_name, slot_bytes in models.items():
        results[model_name] = {}
        for budget_mib in (512, 2048):
            budget_bytes = budget_mib * _MIB
            b_key = f"{budget_mib}MiB"
            results[model_name][b_key] = {}
            for ctx in _TARGET_LENGTHS:
                prompt_blocks = ctx // 16
                ctx_rows: list[dict[str, Any]] = []
                for policy, stride in (
                    ("fixed", 1),
                    ("fixed", 16),
                    ("fixed", 64),
                    ("fixed", 256),
                    ("fixed", 1024),
                    ("adaptive", 64),
                ):
                    if native_adaptive:
                        store: Any = StateCheckpointStore(
                            budget_bytes,
                            stride_blocks=stride,
                            **{"policy": policy, "slot_bytes": slot_bytes},
                        )
                        plan = store.plan_prompt_checkpoints(prompt_blocks)
                        for idx in plan:
                            store.put(
                                idx.to_bytes(16, "little"),
                                b"",
                                slot_bytes,
                                priority=(1 if idx == prompt_blocks - 2 else 0),
                            )
                        st = store.stats()
                        created = st.checkpoints_created
                        retained = st.checkpoints_retained
                        evictions = st.evictions
                        bytes_copied = st.bytes_copied
                        retained_bytes = st.current_bytes
                    else:
                        store = StateCheckpointStore(budget_bytes, stride_blocks=stride)
                        plan = _plan_blocks_fallback(
                            prompt_blocks,
                            budget_bytes=budget_bytes,
                            slot_bytes=slot_bytes,
                            stride=stride,
                            policy=policy,
                        )
                        created = 0
                        for idx in plan:
                            if store.put(idx.to_bytes(16, "little"), b"", slot_bytes):
                                created += 1
                        retained = store.count
                        evictions = store.evictions
                        bytes_copied = created * slot_bytes
                        retained_bytes = store.current_bytes
                    ctx_rows.append(
                        {
                            "policy": policy,
                            "stride_blocks": stride,
                            "checkpoints_created": created,
                            "checkpoints_retained": retained,
                            "evictions": evictions,
                            "bytes_copied_gib": round(bytes_copied / _GIB, 4),
                            "retained_mib": round(retained_bytes / _MIB, 2),
                        }
                    )
                results[model_name][b_key][str(ctx)] = ctx_rows
    return {
        "mode": "checkpoint-sweep",
        "environment": _host_env_manifest(),
        "results": results,
    }


def _quality_engine(args: argparse.Namespace, *, tokenizer: Any = None) -> Any:
    """The engine of the ``quality`` and ``logits`` modes, as the flags describe it."""
    scaling = str(args.rope_scaling or "")
    yarn = scaling.split(":", 1)[1] if scaling.startswith("yarn:") else ""
    cache: dict[str, Any] = {}
    if args.sealkv_tiered:
        cache = {
            "sealkv_tiered": True,
            "sealkv_read_mode": args.sealkv_read_mode,
            "sealkv_group_budget": args.sealkv_group_budget,
        }
    return _build_engine_for_eval(
        args.model,
        device=args.device,
        dtype_label=args.dtype,
        backends=tuple(b.strip() for b in args.backends.split(",") if b.strip()),
        kv_dtype=args.kv_dtype,
        max_model_len=int(args.context_len),
        max_tokens_per_step=args.chunk_tokens,
        yarn_auto=yarn == "auto",
        yarn_factor=float(yarn) if yarn and yarn != "auto" else None,
        paged_expert_slots=args.paged_expert_slots,
        cuda_graph=args.cuda_graph,
        prefix_cache=False,
        state_policy=args.state_checkpoint_policy,
        memory_ratio=args.memory_ratio,
        extra_cache=cache,
        tokenizer=tokenizer,
    )


def _build_engine_for_eval(
    model_path: str,
    *,
    device: str,
    dtype_label: str,
    backends: tuple[str, ...],
    kv_dtype: KVDtypeMode,
    max_model_len: int,
    max_tokens_per_step: int,
    yarn_auto: bool,
    yarn_factor: float | None,
    paged_expert_slots: int,
    cuda_graph: bool | None,
    prefix_cache: bool,
    state_policy: StateCheckpointPolicy,
    memory_ratio: float,
    extra_cache: dict[str, Any] | None = None,
    tokenizer: Any = None,
) -> Any:
    from ayaka.engine.build import build_engine

    cache_fields = {f.name for f in dataclasses.fields(CacheConfig)}
    cache_kwargs: dict[str, Any] = {
        "block_size": 16,
        "memory_ratio": memory_ratio,
        "kv_reserve_tokens": max_model_len,
        "prefix_cache": prefix_cache,
        "kv_dtype": kv_dtype,
        **(extra_cache or {}),
    }
    if "state_checkpoint_policy" in cache_fields:
        cache_kwargs["state_checkpoint_policy"] = state_policy

    engine_fields = {f.name for f in dataclasses.fields(EngineConfig)}
    engine_kwargs: dict[str, Any] = {
        "source": ModelSourceConfig(model_path, offline=True),
        "device": DeviceConfig(
            device=device,
            dtype=_DTYPES[dtype_label],
            backends=backends,
            cuda_graph=cuda_graph,
        ),
        "cache": CacheConfig(**cache_kwargs),
        "scheduler": SchedulerConfig(max_running=1, max_tokens_per_step=max_tokens_per_step),
        "host_memory": HostMemoryConfig(paged_expert_slots=paged_expert_slots),
        "max_model_len": max_model_len,
    }
    if "yarn_factor" in engine_fields:
        engine_kwargs["yarn_factor"] = yarn_factor
    elif yarn_factor is not None:
        raise ValueError(
            "--rope-scaling yarn:<factor> requires YaRN extension support in EngineConfig"
        )
    if "auto_yarn" in engine_fields:
        engine_kwargs["auto_yarn"] = yarn_auto
    elif yarn_auto:
        raise ValueError("--rope-scaling yarn:auto requires YaRN extension support in EngineConfig")

    cfg = EngineConfig(**engine_kwargs)
    return build_engine(cfg, tokenizer=tokenizer)


def _run_prompt_timed(
    engine: Any,
    req_id: str,
    *,
    prompt: str | tuple[int, ...],
    max_tokens: int,
    ignore_eos: bool,
    prefix_cache: bool,
    skip_special_tokens: bool = True,
) -> dict[str, Any]:
    import torch

    if engine.info.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    req = GenerateRequest(
        request_id=RequestId(req_id),
        prompt=prompt,
        prefix_cache=prefix_cache,
        sampling=SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            ignore_eos=ignore_eos,
            skip_special_tokens=skip_special_tokens,
        ),
    )
    t_start = time.perf_counter()
    engine.add_request(req, stream=True)
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    out_ids: list[int] = []
    out_text: list[str] = []
    final_usage: Any = None
    finish_reason = None
    while engine.has_unfinished:
        outputs = engine.step()
        now = time.perf_counter()
        for out in outputs:
            if out.request_id != RequestId(req_id):
                continue
            if out.error is not None:
                raise RuntimeError(f"generation error: {out.error}")
            if out.outputs:
                comp = out.outputs[0]
                if comp.token_ids:
                    if first_tok_t is None:
                        first_tok_t = now
                    last_tok_t = now
                    out_ids.extend(int(t) for t in comp.token_ids)
                if comp.text:
                    out_text.append(comp.text)
                if comp.finish_reason is not None:
                    finish_reason = comp.finish_reason.value
            if out.finished:
                final_usage = out.usage
    if engine.info.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_alloc = int(torch.cuda.max_memory_allocated())
        peak_res = int(torch.cuda.max_memory_reserved())
    else:
        peak_alloc = 0
        peak_res = 0
    t_end = time.perf_counter()
    ttft_ms = ((first_tok_t - t_start) * 1000.0) if first_tok_t is not None else 0.0
    dec_tps = (
        decode_rate_tps(len(out_ids), first_tok_t, last_tok_t)
        if first_tok_t is not None and last_tok_t is not None
        else 0.0
    )
    prompt_toks = final_usage.prompt_tokens if final_usage is not None else 0
    cached_toks = final_usage.cached_tokens if final_usage is not None else 0
    prefill_toks = max(0, prompt_toks - cached_toks)
    prefill_tps = (prefill_toks / (ttft_ms / 1000.0)) if ttft_ms > 0.0 else 0.0
    return {
        "request_id": req_id,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "computed_prefill_tokens": prefill_toks,
        "committed_output_tokens": len(out_ids),
        "finish_reason": finish_reason,
        "ttft_ms": round(ttft_ms, 2),
        "prefill_tok_per_sec": round(prefill_tps, 2),
        "decode_tok_per_sec": round(dec_tps, 2),
        "wall_ms": round((t_end - t_start) * 1000.0, 2),
        "peak_allocated_mib": round(peak_alloc / _MIB, 2),
        "peak_reserved_mib": round(peak_res / _MIB, 2),
        "token_ids": out_ids,
        "text": "".join(out_text),
    }


def run_boundary_eval(args: argparse.Namespace, *, tokenizer: Any = None) -> dict[str, Any]:
    """Run controlled exact T-1, T (T-out input + out committed), and T+1 boundary tests."""
    target_len = int(args.context_len)
    out_tokens = int(args.output_tokens)
    in_tokens = target_len - out_tokens
    if in_tokens < 1:
        raise ValueError("context_len must be > output_tokens")

    engine = _build_engine_for_eval(
        args.model,
        device=args.device,
        dtype_label=args.dtype,
        backends=tuple(b.strip() for b in args.backends.split(",") if b.strip()),
        kv_dtype=args.kv_dtype,
        max_model_len=target_len,
        max_tokens_per_step=args.chunk_tokens,
        yarn_auto=(args.rope_scaling == "yarn:auto"),
        yarn_factor=(
            float(args.rope_scaling.split(":", 1)[1])
            if args.rope_scaling
            and args.rope_scaling.startswith("yarn:")
            and args.rope_scaling != "yarn:auto"
            else None
        ),
        paged_expert_slots=args.paged_expert_slots,
        cuda_graph=args.cuda_graph,
        prefix_cache=True,
        state_policy=args.state_checkpoint_policy,
        memory_ratio=args.memory_ratio,
        tokenizer=tokenizer,
    )
    try:
        # Build non-repetitive deterministic token stream inside safe vocab range.
        vocab = engine.model_config.vocab_size
        lo = 32 if vocab <= 300 else 100
        span = max(32, min(vocab - lo - 10, 10000))
        base_ids = [lo + ((i * 7919 + 17) % span) for i in range(in_tokens)]
        t_minus_1 = _run_prompt_timed(
            engine,
            "boundary-t-1",
            prompt=tuple(base_ids[:-1]),
            max_tokens=out_tokens,
            ignore_eos=True,
            prefix_cache=False,
        )
        t_exact = _run_prompt_timed(
            engine,
            "boundary-t-exact",
            prompt=tuple(base_ids),
            max_tokens=out_tokens,
            ignore_eos=True,
            prefix_cache=False,
        )
        t_plus_1_rejected = False
        t_plus_1_error = ""
        try:
            engine.add_request(
                GenerateRequest(
                    request_id=RequestId("boundary-t-plus-1"),
                    prompt=tuple(base_ids),
                    sampling=SamplingParams(temperature=0.0, max_tokens=out_tokens + 1),
                )
            )
        except InvalidRequestError as exc:
            t_plus_1_rejected = True
            t_plus_1_error = str(exc)

        bd = estimate_kv_breakdown(
            engine.model_config,
            target_len,
            compute_dtype=_DTYPES[args.dtype],
            codec=args.kv_dtype,
            chunk_tokens=args.chunk_tokens,
        )
        return {
            "mode": "boundary",
            "environment": _host_env_manifest(),
            "model": args.model,
            "architecture": engine.model_config.architecture,
            "original_context": getattr(
                engine.model_config,
                "original_context_length",
                engine.model_config.max_position_embeddings,
            ),
            "serving_context": target_len,
            "rope_scaling": (
                None
                if engine.model_config.rope_scaling is None
                else (
                    engine.model_config.rope_scaling.cache_tag()
                    if hasattr(engine.model_config.rope_scaling, "cache_tag")
                    else repr(engine.model_config.rope_scaling)
                )
            ),
            "kv_dtype": args.kv_dtype,
            "planner_kv_mib": round(bd.total_device_kv_bytes / _MIB, 2),
            "t_minus_1": {k: v for k, v in t_minus_1.items() if k not in ("token_ids", "text")},
            "t_exact": {k: v for k, v in t_exact.items() if k not in ("token_ids", "text")},
            "t_plus_1_rejected": t_plus_1_rejected,
            "t_plus_1_error": t_plus_1_error,
            "passed": (
                t_exact["prompt_tokens"] == in_tokens
                and t_exact["committed_output_tokens"] == out_tokens
                and t_minus_1["committed_output_tokens"] == out_tokens
                and t_plus_1_rejected
            ),
        }
    finally:
        engine.shutdown()


def run_coding_agent_eval(args: argparse.Namespace, *, tokenizer: Any = None) -> dict[str, Any]:
    """Measure cold repo ingestion vs 90%, 95%, and 99% warm prefix reuse turns + parity."""
    target_len = int(args.context_len)
    out_tokens = int(args.output_tokens)
    prompt_len = target_len - out_tokens
    engine = _build_engine_for_eval(
        args.model,
        device=args.device,
        dtype_label=args.dtype,
        backends=tuple(b.strip() for b in args.backends.split(",") if b.strip()),
        kv_dtype=args.kv_dtype,
        max_model_len=target_len,
        max_tokens_per_step=args.chunk_tokens,
        yarn_auto=(args.rope_scaling == "yarn:auto"),
        yarn_factor=(
            float(args.rope_scaling.split(":", 1)[1])
            if args.rope_scaling
            and args.rope_scaling.startswith("yarn:")
            and args.rope_scaling != "yarn:auto"
            else None
        ),
        paged_expert_slots=args.paged_expert_slots,
        cuda_graph=args.cuda_graph,
        prefix_cache=True,
        state_policy=args.state_checkpoint_policy,
        memory_ratio=args.memory_ratio,
        tokenizer=tokenizer,
    )
    try:
        vocab = engine.model_config.vocab_size
        lo = 32 if vocab <= 300 else 120
        span = max(32, min(vocab - lo - 10, 12000))
        append_suffix_len = min(128, max(16, (prompt_len // 16) * 16 // 8))
        repo_len = max(32, ((prompt_len - append_suffix_len) // 16) * 16)
        repo_tokens = tuple(lo + ((i * 65537 + 31) % span) for i in range(repo_len))
        cold = _run_prompt_timed(
            engine,
            "agent-cold-ingest",
            prompt=repo_tokens,
            max_tokens=out_tokens,
            ignore_eos=True,
            prefix_cache=True,
        )
        # Build all turn prompts in descending prefix-reuse order and run ALL warm turns before
        # cold parity references so cold uncached runs never evict the hot repository prefix.
        turn_specs: list[tuple[str, int, tuple[int, ...]]] = []
        append_suffix = tuple(lo + (((i + 100) * 4099) % span) for i in range(append_suffix_len))
        turn_specs.append(("append_128", 100, repo_tokens + append_suffix))
        for pct in (99, 95, 90):
            keep = (repo_len * pct // 100) // 16 * 16
            keep = max(16, min(repo_len - 16, keep))
            suffix_len = repo_len - keep
            suffix = tuple(lo + (((i + pct) * 4099) % span) for i in range(suffix_len))
            turn_specs.append((f"reuse_{pct}", pct, repo_tokens[:keep] + suffix))

        warm_results: list[tuple[str, int, tuple[int, ...], dict[str, Any]]] = []
        for label, pct, turn_prompt in turn_specs:
            warm = _run_prompt_timed(
                engine,
                f"agent-warm-{label}",
                prompt=turn_prompt,
                max_tokens=out_tokens,
                ignore_eos=True,
                prefix_cache=True,
            )
            warm_results.append((label, pct, turn_prompt, warm))

        turns: list[dict[str, Any]] = []
        for label, pct, turn_prompt, warm in warm_results:
            ref = _run_prompt_timed(
                engine,
                f"agent-cold-ref-{label}",
                prompt=turn_prompt,
                max_tokens=out_tokens,
                ignore_eos=True,
                prefix_cache=False,
            )
            turns.append(
                {
                    "turn": label,
                    "target_reuse_pct": pct,
                    "actual_reuse_pct": round(100.0 * warm["cached_tokens"] / len(turn_prompt), 2),
                    "cached_tokens": warm["cached_tokens"],
                    "incremental_prefill_tokens": warm["computed_prefill_tokens"],
                    "warm_ttft_ms": warm["ttft_ms"],
                    "cold_ref_ttft_ms": ref["ttft_ms"],
                    "ttft_speedup": round(ref["ttft_ms"] / max(warm["ttft_ms"], 1e-3), 2),
                    "decode_tok_per_sec": warm["decode_tok_per_sec"],
                    "greedy_parity": warm["token_ids"] == ref["token_ids"],
                }
            )
        return {
            "mode": "coding-agent",
            "environment": _host_env_manifest(),
            "model": args.model,
            "context_len": target_len,
            "kv_dtype": args.kv_dtype,
            "cold_ingest": {k: v for k, v in cold.items() if k not in ("token_ids", "text")},
            "turns": turns,
        }
    finally:
        engine.shutdown()


_FENCE_RE = re.compile(r"^```(?:json)?\s*\n(.*?)\n```$", re.IGNORECASE | re.DOTALL)


#: Inkling 2 writes messages; only those of kind ``content_text`` are the answer.
_MESSAGE_KINDS = ("<|content_text|>", "<|content_thinking|>", "<|content_invoke_tool_json|>")
_TEXT_MESSAGE_RE = re.compile(
    r"<\|content_text\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)", re.DOTALL
)


def answer_of_messages(raw_text: str) -> str:
    """The answer text of output decoded with its special tokens.

    Output in Inkling 2's message format loses its markers and its reasoning; an output cut off
    while reasoning has no answer. Any other text is returned as it is.
    """
    if not any(kind in raw_text for kind in _MESSAGE_KINDS):
        return raw_text
    return "".join(_TEXT_MESSAGE_RE.findall(raw_text))


def _text_ids(service: Any, text: str, *, add_special_tokens: bool = True) -> tuple[int, ...]:
    """Token ids of plain text, which the tokenizer service takes as a :class:`TextInput`."""
    from ayaka.tokenizers.contracts import TextInput

    return tuple(service.encode(TextInput(text, add_special_tokens=add_special_tokens)).token_ids)


class _Prompts:
    """Turns a case into prompt token ids: the bare text, or one user turn of a chat."""

    def __init__(self, engine: Any, args: argparse.Namespace) -> None:
        self._service = engine.tokenizer
        self._effort = args.reasoning_effort
        self._renderer: Any = None
        if args.chat_template:
            from ayaka.entrypoints.render.selection import PromptRenderer

            self._renderer = PromptRenderer(self._service, model_name=Path(args.model).name)
        elif self._effort is not None:
            raise ValueError("--reasoning-effort needs --chat-template")

    @property
    def chat(self) -> bool:
        return self._renderer is not None

    def ids(self, text: str) -> tuple[int, ...]:
        if self._renderer is None:
            return _text_ids(self._service, text)
        from ayaka.entrypoints.conversation import ConversationBuilder
        from ayaka.entrypoints.render.reasoning import ThinkingRequest, parse_reasoning_effort
        from ayaka.entrypoints.render.selection import RenderRequest

        effort = None if self._effort is None else parse_reasoning_effort(self._effort)
        builder = ConversationBuilder()
        builder.user(text)
        request = RenderRequest(builder.build(), thinking=ThinkingRequest(effort=effort))
        return tuple(self._renderer.render(request, vouch=False).token_ids)

    def answer(self, output: str) -> str:
        """What the model answered, without the tokens that end its turn or mark its messages."""
        if self._renderer is None:
            return output
        text = answer_of_messages(output).rstrip()
        ends = tuple(tok for tok in self._service.tokenizer.all_special_tokens if tok)
        while ends and text.endswith(ends):
            text = text.removesuffix(next(end for end in ends if text.endswith(end))).rstrip()
        return text

    def count(self, text: str) -> int:
        """The length of the prompt for ``text``, also of one that the model cannot take."""
        try:
            return len(self.ids(text))
        except ContextLengthError as exc:
            return exc.prompt_tokens


def _seeds(args: argparse.Namespace) -> tuple[int, ...]:
    return tuple(int(seed) for seed in str(args.seeds).split(","))


def _extract_final_answer(output_text: str) -> str:
    """Strip a completed ``<think>...</think>`` prefix and an optional outer markdown fence."""
    text = output_text.strip()
    close_tag = "</think>"
    last_close = text.rfind(close_tag)
    if last_close != -1:
        after = text[last_close + len(close_tag) :]
        if "<think>" not in after:
            text = after.strip()
    m = _FENCE_RE.match(text)
    if m is not None:
        text = m.group(1).strip()
    return text


def _strict_json_equal(actual: object, expected: object) -> bool:
    """Strict structural JSON equality that distinguishes ``bool`` from ``int``."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict) and isinstance(actual, dict):
        return set(actual) == set(expected) and all(
            _strict_json_equal(actual[k], expected[k]) for k in expected
        )
    if isinstance(expected, list) and isinstance(actual, list):
        return len(actual) == len(expected) and all(
            _strict_json_equal(a, e) for a, e in zip(actual, expected, strict=True)
        )
    return bool(actual == expected)


def _score_quality_case(case: QualityCase, output_text: str) -> tuple[bool, bool | None]:
    """Strictly score one quality case; return ``(exact_match, json_valid_or_none)``."""
    final_text = _extract_final_answer(output_text)
    if case.task_kind == "numeric_table_copy":
        expected_obj = json.loads(case.expected_answer)
        try:
            parsed = json.loads(final_text)
        except json.JSONDecodeError:
            return False, False
        if not isinstance(parsed, dict):
            return False, False
        return _strict_json_equal(parsed, expected_obj), True
    return (final_text == case.expected_answer.strip()), None


def score_quality_case_relaxed(case: QualityCase, output_text: str) -> bool:
    """Diagnostic substring/embedded-JSON match (never used for exact-copy gates)."""
    final_text = _extract_final_answer(output_text)
    if case.task_kind == "numeric_table_copy":
        expected_obj = json.loads(case.expected_answer)
        start = final_text.find("{")
        end = final_text.rfind("}")
        if start == -1 or end < start:
            return False
        try:
            parsed = json.loads(final_text[start : end + 1])
        except json.JSONDecodeError:
            return False
        return isinstance(parsed, dict) and _strict_json_equal(parsed, expected_obj)
    return case.expected_answer.strip() in final_text


def run_quality_eval(args: argparse.Namespace, *, tokenizer: Any = None) -> dict[str, Any]:
    """Run deterministic long-context quality tasks with Length x Depth stratification."""
    target_len = int(args.context_len)
    suite: QualitySuiteKind = getattr(args, "suite", "core")
    engine = _quality_engine(args, tokenizer=tokenizer)
    try:
        prompts = _Prompts(engine, args)
        budget = int(args.answer_tokens)
        cases = fit_quality_suite(
            target_len - max(128, budget),
            prompts.count,
            seeds=_seeds(args),
            suite=suite,
        )
        rows: list[dict[str, Any]] = []
        for case in cases:
            max_out = budget or (96 if case.task_kind == "numeric_table_copy" else 24)
            res = _run_prompt_timed(
                engine,
                case.case_id,
                prompt=prompts.ids(case.prompt),
                max_tokens=max_out,
                ignore_eos=False,
                prefix_cache=False,
                skip_special_tokens=not prompts.chat,
            )
            answer = prompts.answer(res["text"])
            hit, json_valid = _score_quality_case(case, answer)
            relaxed_hit = score_quality_case_relaxed(case, answer)
            row: dict[str, Any] = {
                "case_id": case.case_id,
                "task_kind": case.task_kind,
                "seed": case.seed,
                "context_len": target_len,
                "depth_fraction": case.depth_fraction,
                "prompt_tokens": res["prompt_tokens"],
                "prompt_sha256": hashlib.sha256(case.prompt.encode("utf-8")).hexdigest(),
                "expected": case.expected_answer,
                "expected_answer": case.expected_answer,
                "output_text": res["text"],
                "output_snippet": answer.strip()[:128],
                "output_tokens": res["committed_output_tokens"],
                "finish_reason": res["finish_reason"],
                "status": "ok",
                "exact_match": hit,
                "relaxed_match": relaxed_hit,
                "ttft_ms": res["ttft_ms"],
                "decode_tok_per_sec": res["decode_tok_per_sec"],
            }
            if json_valid is not None:
                row["json_valid"] = json_valid
            rows.append(row)
        by_task: dict[str, float] = {}
        for kind in sorted({r["task_kind"] for r in rows}):
            sub = [r for r in rows if r["task_kind"] == kind]
            by_task[kind] = round(sum(1 for r in sub if r["exact_match"]) / len(sub), 3)
        overall = round(sum(1 for r in rows if r["exact_match"]) / max(len(rows), 1), 3)
        return {
            "mode": "quality",
            "suite": suite,
            "environment": _host_env_manifest(),
            "model": args.model,
            "context_len": target_len,
            "kv_dtype": args.kv_dtype,
            "sealkv_tiered": args.sealkv_read_mode if args.sealkv_tiered else None,
            "chat_template": prompts.chat,
            "reasoning_effort": args.reasoning_effort,
            "seeds": list(_seeds(args)),
            "overall_accuracy": overall,
            "accuracy_by_task": by_task,
            "length_depth_matrix": summarize_length_depth_matrix(rows),
            "cases": rows,
        }
    finally:
        engine.shutdown()


def run_logits_dump(args: argparse.Namespace, *, tokenizer: Any = None) -> dict[str, Any]:
    """Write the teacher-forced logits of the quality prompts, each followed by its answer.

    The answer tokens repeat facts from far back in the prompt, so the rows that predict them are
    the ones a lossy KV cache can spoil; they are all kept. Of the other rows every
    ``--logits-stride``-th is kept. One engine fills the card, so two configurations are compared
    from files (``compare-logits``).
    """
    import tempfile

    import numpy as np
    from numpy.lib.format import open_memmap

    from ayaka.execution import prompt_logprobs

    stride = int(args.logits_stride)
    if stride < 1:
        raise ValueError(f"--logits-stride must be at least 1, got {stride}")
    out_dir: Path = args.logits_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = _quality_engine(args, tokenizer=tokenizer)
    try:
        prompts = _Prompts(engine, args)
        cases = fit_quality_suite(
            int(args.context_len) - 128,
            prompts.count,
            seeds=_seeds(args),
            suite=args.suite,
        )
        prompt_rows = prompt_logprobs._request_logprobs
        manifest: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix=".logits-stage-", dir=out_dir) as stage_str:
            stage_dir = Path(stage_str)
            staged_files: list[str] = []
            for case in cases:
                question = prompts.ids(case.prompt)
                answer = _text_ids(engine.tokenizer, case.expected_answer, add_special_tokens=False)
                if not question:
                    raise ValueError(f"{case.case_id}: encoded prompt is empty")
                if not answer:
                    raise ValueError(f"{case.case_id}: encoded expected answer is empty")
                ids = question + answer
                # Row r predicts token r + 1.
                critical = set(range(len(question) - 1, len(ids) - 1))
                keep = sorted(critical | set(range(0, len(ids) - 1, stride)))
                stage_path = stage_dir / f"{case.case_id}.npy"
                sink: Any = None
                written = 0
                seen = 0

                def recording(
                    model: Any,
                    hidden: Any,
                    keep: list[int] = keep,
                    stage_path: Path = stage_path,
                    case_id: str = case.case_id,
                    **kw: Any,
                ) -> Any:
                    """Rows ``seen`` onwards of the prompt; drawn tokens are excluded."""
                    nonlocal seen, sink, written
                    offset, count = kw["offset"], len(kw["targets"])
                    here = [offset + r - seen for r in keep if seen <= r < seen + count]
                    if here:
                        vocab_size = int(kw["vocab_size"])
                        if sink is None:
                            sink = open_memmap(
                                stage_path,
                                mode="w+",
                                dtype=np.float32,
                                shape=(len(keep), vocab_size),
                            )
                        elif sink.shape[1] != vocab_size:
                            raise RuntimeError(
                                f"{case_id}: vocab size changed from {sink.shape[1]} "
                                f"to {vocab_size}"
                            )
                        chunk = (
                            model.compute_logits(hidden[here])[:, :vocab_size].float().cpu().numpy()
                        )
                        end = written + len(chunk)
                        if end > len(keep):
                            raise RuntimeError(
                                f"{case_id}: recorded {end} logit rows, wanted {len(keep)}"
                            )
                        sink[written:end] = chunk
                        written = end
                    seen += count
                    return prompt_rows(model, hidden, **kw)

                prompt_logprobs._request_logprobs = recording
                try:
                    engine.add_request(
                        GenerateRequest(
                            request_id=RequestId(case.case_id),
                            prompt=ids,
                            prefix_cache=False,
                            sampling=SamplingParams(
                                temperature=0.0, max_tokens=1, prompt_logprobs=0
                            ),
                        )
                    )
                    while engine.has_unfinished:
                        for output in engine.step():
                            if output.error is not None:
                                raise RuntimeError(f"generation error: {output.error}")
                finally:
                    prompt_logprobs._request_logprobs = prompt_rows
                    if sink is not None:
                        sink.flush()
                        del sink
                if written != len(keep):
                    raise RuntimeError(f"{case.case_id}: {written} logit rows, wanted {len(keep)}")
                staged_files.append(f"{case.case_id}.npy")
                manifest.append(
                    {
                        "case_id": case.case_id,
                        "task_kind": case.task_kind,
                        "prompt_sha256": hashlib.sha256(np.asarray(ids).tobytes()).hexdigest(),
                        "rows": keep,
                        "critical": sorted(critical),
                    }
                )
            report = {
                "mode": "logits",
                "environment": _host_env_manifest(),
                "model": args.model,
                "context_len": int(args.context_len),
                "kv_dtype": args.kv_dtype,
                "sealkv_tiered": args.sealkv_read_mode if args.sealkv_tiered else None,
                "chat_template": prompts.chat,
                "cases": manifest,
            }
            stage_manifest = stage_dir / "manifest.json"
            stage_manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
            for name in staged_files:
                (stage_dir / name).replace(out_dir / name)
            stage_manifest.replace(out_dir / "manifest.json")
        return report
    finally:
        engine.shutdown()


def _kl_rows(
    baseline: Any, candidate: Any, *, chunk_bytes: int = 64 * 1024 * 1024
) -> tuple[Any, Any]:
    """Per row, ``KL(baseline || candidate)`` in nats and whether the top token agrees."""
    import numpy as np
    import torch

    if baseline.ndim != 2 or candidate.ndim != 2:
        raise ValueError(
            f"expected 2D logit arrays, got baseline {baseline.shape} "
            f"and candidate {candidate.shape}"
        )
    if baseline.shape != candidate.shape:
        raise ValueError(
            f"logit shape mismatch: baseline {baseline.shape} vs candidate {candidate.shape}"
        )
    rows, vocab = baseline.shape
    if rows == 0 or vocab == 0:
        raise ValueError(f"logit arrays must be non-empty, got shape {baseline.shape}")

    chunk_rows = max(1, min(rows, chunk_bytes // max(vocab * 8, 1)))
    kl_out = np.empty(rows, dtype=np.float64)
    agree_out = np.empty(rows, dtype=np.bool_)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        base_raw = torch.from_numpy(np.array(baseline[start:stop], dtype=np.float64, copy=True))
        cand_raw = torch.from_numpy(np.array(candidate[start:stop], dtype=np.float64, copy=True))
        if not bool(torch.isfinite(base_raw).all()) or not bool(torch.isfinite(cand_raw).all()):
            raise ValueError(f"non-finite logits encountered in rows [{start}, {stop})")
        base = base_raw.log_softmax(-1)
        cand = cand_raw.log_softmax(-1)
        kl = (base.exp() * (base - cand)).sum(-1).clamp_min(0.0)
        kl_out[start:stop] = kl.numpy()
        agree_out[start:stop] = (base.argmax(-1) == cand.argmax(-1)).numpy()
    return kl_out, agree_out


def compare_logit_dumps(baseline_dir: Path, candidate_dir: Path) -> dict[str, Any]:
    """Full-vocabulary KL of two ``logits`` directories, for the answer rows and for the others."""
    import numpy as np

    base, cand = (
        json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        for d in (baseline_dir, candidate_dir)
    )
    if base["cases"] != cand["cases"]:
        raise ValueError("the two directories hold different prompts or rows")
    if not base["cases"]:
        raise ValueError("manifest contains no cases")
    parts: dict[str, list[tuple[Any, Any]]] = {"critical": [], "other": []}
    by_task: dict[str, list[Any]] = {}
    expected_vocab: int | None = None
    for case in base["cases"]:
        name = f"{case['case_id']}.npy"
        base_arr = np.load(baseline_dir / name, mmap_mode="r")
        cand_arr = np.load(candidate_dir / name, mmap_mode="r")
        try:
            if base_arr.ndim != 2 or cand_arr.ndim != 2:
                raise ValueError(
                    f"{name}: expected 2D logit arrays, got {base_arr.shape} and {cand_arr.shape}"
                )
            if base_arr.shape != cand_arr.shape:
                raise ValueError(
                    f"{name}: shape mismatch baseline {base_arr.shape} "
                    f"vs candidate {cand_arr.shape}"
                )
            if base_arr.shape[0] != len(case["rows"]):
                raise ValueError(
                    f"{name}: array has {base_arr.shape[0]} rows, "
                    f"manifest lists {len(case['rows'])}"
                )
            if base_arr.shape[1] == 0:
                raise ValueError(f"{name}: vocabulary dimension is empty")
            if expected_vocab is None:
                expected_vocab = int(base_arr.shape[1])
            elif int(base_arr.shape[1]) != expected_vocab:
                raise ValueError(
                    f"{name}: vocabulary size {base_arr.shape[1]} "
                    f"differs from earlier {expected_vocab}"
                )
            rows_arr = np.asarray(case["rows"])
            crit_arr = np.asarray(case["critical"])
            if not set(crit_arr.tolist()).issubset(set(rows_arr.tolist())):
                raise ValueError(f"{name}: critical rows are not a subset of recorded rows")
            kl, agree = _kl_rows(base_arr, cand_arr)
        finally:
            del base_arr, cand_arr
        critical = np.isin(rows_arr, crit_arr)
        parts["critical"].append((kl[critical], agree[critical]))
        parts["other"].append((kl[~critical], agree[~critical]))
        by_task.setdefault(case["task_kind"], []).append(kl[critical])

    def summary(pairs: list[tuple[Any, Any]]) -> dict[str, float | int]:
        kl = np.concatenate([k for k, _ in pairs]) if pairs else np.empty(0, dtype=np.float64)
        agree = np.concatenate([a for _, a in pairs]) if pairs else np.empty(0, dtype=np.bool_)
        if len(kl) == 0:
            return {
                "rows": 0,
                "mean_kl": 0.0,
                "p95_kl": 0.0,
                "max_kl": 0.0,
                "top1_agreement": 1.0,
            }
        return {
            "rows": len(kl),
            "mean_kl": float(kl.mean()),
            "p95_kl": float(np.quantile(kl, 0.95)),
            "max_kl": float(kl.max()),
            "top1_agreement": float(agree.mean()),
        }

    return {
        "mode": "compare-logits",
        "baseline": {k: base[k] for k in ("kv_dtype", "sealkv_tiered", "context_len")},
        "candidate": {k: cand[k] for k in ("kv_dtype", "sealkv_tiered", "context_len")},
        "cases": len(base["cases"]),
        "critical": summary(parts["critical"]),
        "other": summary(parts["other"]),
        "critical_mean_kl_by_task": {
            kind: float(np.concatenate(rows).mean()) for kind, rows in sorted(by_task.items())
        },
    }


def _http_stream_completion(
    base_url: str, model_name: str, prompt: str, max_tokens: int, timeout_s: float
) -> dict[str, Any]:
    """Time one SSE streaming request against an OpenAI-compatible ``/v1/completions`` endpoint.

    The rate uses the server's ``usage.completion_tokens``: an event may carry several tokens
    (speculative decoding, coalescing) or none that is visible, so events are not tokens.
    """
    url = base_url.rstrip("/") + "/v1/completions"
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"endpoint URL must use http:// or https://, got {base_url!r}")
    payload = json.dumps(
        {
            "model": model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    req = urllib.request.Request(  # noqa: S310 - scheme validated above
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    first_t: float | None = None
    last_t: float | None = None
    chunks = 0
    usage: dict[str, Any] = {}
    text_parts: list[str] = []
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - scheme validated above
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            data = json.loads(body)
            usage = data.get("usage") or usage
            delta = (data.get("choices") or [{}])[0].get("text", "")
            if delta:
                now = time.perf_counter()
                if first_t is None:
                    first_t = now
                last_t = now
                chunks += 1
                text_parts.append(delta)
    t_end = time.perf_counter()
    tokens = int(usage.get("completion_tokens") or 0)
    if tokens == 0:
        raise ValueError(f"{base_url} reported no usage.completion_tokens; cannot count tokens")
    ttft_ms = ((first_t - t0) * 1000.0) if first_t is not None else 0.0
    dec_tps = (
        decode_rate_tps(tokens, first_t, last_t)
        if first_t is not None and last_t is not None
        else 0.0
    )
    return {
        "chunks": chunks,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": tokens,
        "ttft_ms": round(ttft_ms, 2),
        "decode_tok_per_sec": round(dec_tps, 2),
        "wall_ms": round((t_end - t0) * 1000.0, 2),
        "text_sha256": hashlib.sha256("".join(text_parts).encode("utf-8")).hexdigest()[:16],
    }


@contextlib.contextmanager
def _served(command: str, base_url: str, model_name: str, timeout_s: float) -> Iterator[None]:
    """Run ``command`` until the block ends, once the server answers a completion.

    An empty command means the server is managed by the caller.
    """
    if not command:
        yield
        return
    proc = subprocess.Popen(shlex.split(command), start_new_session=True)  # noqa: S603 - the user's own command
    try:
        deadline = time.monotonic() + timeout_s
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with {proc.returncode}: {command}")
            try:
                _http_stream_completion(base_url, model_name, "Hello", 2, timeout_s)
                break
            except (OSError, ValueError):
                if time.monotonic() > deadline:
                    raise
                time.sleep(1.0)
        yield
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def run_compare_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Paired alternating HTTP race (Ayaka vs Strata/Seppia/vLLM), one engine at a time.

    With ``--ayaka-cmd`` and ``--competitor-cmd`` every round starts and stops the servers in turn,
    so two engines that each fill the card can be compared. Each round uses a new prompt, sent to
    both engines, so a prefix cache cannot answer it.
    """
    if not args.ayaka_url or not args.competitor_url:
        raise ValueError("--ayaka-url and --competitor-url are required for --mode compare")
    if bool(args.ayaka_cmd) != bool(args.competitor_cmd):
        raise ValueError("--ayaka-cmd and --competitor-cmd go together")
    rounds = max(5, int(args.rounds))
    body = "def solve(x):\n    return x * 2 + 1\n" * max(1, int(args.context_len) // 16)
    engines = {
        "ayaka": (args.ayaka_cmd, args.ayaka_url, args.model),
        "competitor": (
            args.competitor_cmd,
            args.competitor_url,
            args.competitor_model or args.model,
        ),
    }
    runs: dict[str, list[dict[str, Any]]] = {"ayaka": [], "competitor": []}
    for idx in range(rounds):
        for who in ("ayaka", "competitor") if idx % 2 == 0 else ("competitor", "ayaka"):
            command, url, model = engines[who]
            with _served(command, url, model, args.timeout):
                if command or idx == 0:
                    _http_stream_completion(
                        url, model, f"# warm-up {idx}\n{body}", 16, args.timeout
                    )
                runs[who].append(
                    _http_stream_completion(
                        url, model, f"# round {idx}\n{body}", args.output_tokens, args.timeout
                    )
                )
    dec_ci = paired_ratio_bootstrap_ci(
        [r["decode_tok_per_sec"] for r in runs["ayaka"]],
        [r["decode_tok_per_sec"] for r in runs["competitor"]],
    )
    ttft_ci = paired_ratio_bootstrap_ci(
        [r["ttft_ms"] for r in runs["competitor"]],
        [r["ttft_ms"] for r in runs["ayaka"]],
    )
    return {
        "mode": "compare",
        "environment": _host_env_manifest(),
        "competitor_name": args.competitor_name,
        "rounds": rounds,
        "ayaka_runs": runs["ayaka"],
        "competitor_runs": runs["competitor"],
        "decode_speedup_ci95": dec_ci,
        "ttft_speedup_ci95": ttft_ci,
        "verdict": "WIN" if dec_ci["significant_win"] > 0.5 else "INCONCLUSIVE_OR_LOSS",
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ayaka long-context evaluation and benchmark harness.")
    p.add_argument(
        "--mode",
        choices=(
            "audit-memory",
            "checkpoint-sweep",
            "boundary",
            "coding-agent",
            "quality",
            "compare-quality",
            "logits",
            "compare-logits",
            "compare",
        ),
        required=True,
    )
    p.add_argument("--model", default="", help="Local checkpoint directory or served model name.")
    p.add_argument("--device", default="cuda", help="cpu, cuda, or cuda:N")
    p.add_argument("--dtype", choices=sorted(_DTYPES), default="bf16")
    p.add_argument("--backends", default="torch")
    p.add_argument(
        "--kv-dtype",
        choices=("auto", "fp8", "sealkv_k4v4", "sealkv_k4v2", "sealkv_k2v2", "sealkv_v2_k4v2"),
        default="auto",
    )
    p.add_argument(
        "--suite",
        choices=("core", "extended"),
        default="core",
        help="Quality task suite for --mode quality (extended adds MRCR/NoLiMa/JSON/negation).",
    )
    p.add_argument(
        "--chat-template",
        action="store_true",
        help="Ask the quality tasks as a user turn, rendered with the model's chat template.",
    )
    p.add_argument(
        "--reasoning-effort",
        default=None,
        help="Effort level for the chat template (none, low, ...); the template's own by default.",
    )
    p.add_argument(
        "--answer-tokens",
        type=int,
        default=0,
        help="Output limit per quality task, thinking included; 0 keeps 24, or 96 for tables.",
    )
    p.add_argument("--sealkv-tiered", action="store_true", help="Keep cold SealKV groups in RAM.")
    p.add_argument("--sealkv-read-mode", choices=("full", "guard", "tail"), default="full")
    p.add_argument("--sealkv-group-budget", type=int, default=16)
    p.add_argument("--logits-dir", type=Path, default=None, help="Where --mode logits writes.")
    p.add_argument("--logits-stride", type=int, default=16, help="Keep every n-th other row.")
    p.add_argument("--baseline-dir", type=Path, default=None, help="For --mode compare-logits.")
    p.add_argument("--candidate-dir", type=Path, default=None, help="For --mode compare-logits.")
    p.add_argument("--baseline-report", type=Path, default=None)
    p.add_argument("--candidate-report", type=Path, default=None)
    p.add_argument("--max-drop-pp", type=float, default=1.0)
    p.add_argument("--exact-copy-max-drop-pp", type=float, default=0.5)
    p.add_argument("--context-len", type=int, default=8192)
    p.add_argument("--output-tokens", type=int, default=64)
    p.add_argument("--chunk-tokens", type=int, default=2048)
    p.add_argument("--rope-scaling", default=None, help="yarn:auto, yarn:2.0, or yarn:4.0")
    p.add_argument("--paged-expert-slots", type=int, default=0)
    p.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--state-checkpoint-policy", choices=("adaptive", "fixed"), default="adaptive")
    p.add_argument("--memory-ratio", type=float, default=0.88)
    p.add_argument("--ayaka-url", default="")
    p.add_argument("--competitor-url", default="")
    p.add_argument("--competitor-name", default="competitor")
    p.add_argument("--competitor-model", default="")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--seeds", default="11,23,37", help="Comma-separated seeds of --mode quality.")
    p.add_argument("--ayaka-cmd", default="", help="Start Ayaka with this command for each round.")
    p.add_argument("--competitor-cmd", default="", help="Start the competitor the same way.")
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument(
        "--out", type=Path, default=None, help="Output JSON path under benchmarks/results/"
    )
    args = p.parse_args(argv)
    if args.logits_stride < 1:
        p.error("--logits-stride must be at least 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.mode == "audit-memory":
        report = run_audit_memory()
    elif args.mode == "checkpoint-sweep":
        report = run_checkpoint_sweep()
    elif args.mode == "boundary":
        report = run_boundary_eval(args)
    elif args.mode == "coding-agent":
        report = run_coding_agent_eval(args)
    elif args.mode == "quality":
        report = run_quality_eval(args)
    elif args.mode == "logits":
        if args.logits_dir is None:
            raise ValueError("--logits-dir is required for --mode logits")
        report = run_logits_dump(args)
    elif args.mode == "compare-logits":
        if args.baseline_dir is None or args.candidate_dir is None:
            raise ValueError("--baseline-dir and --candidate-dir are required for compare-logits")
        report = compare_logit_dumps(args.baseline_dir, args.candidate_dir)
    elif args.mode == "compare-quality":
        if args.baseline_report is None or args.candidate_report is None:
            raise ValueError(
                "--baseline-report and --candidate-report are required for --mode compare-quality"
            )
        base_data = json.loads(args.baseline_report.read_text(encoding="utf-8"))
        cand_data = json.loads(args.candidate_report.read_text(encoding="utf-8"))
        report = compare_quality_reports(
            base_data,
            cand_data,
            max_drop_pp=float(args.max_drop_pp),
            exact_copy_max_drop_pp=float(args.exact_copy_max_drop_pp),
        )
    else:
        report = run_compare_eval(args)

    text = json.dumps(report, indent=2, default=asdict)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
