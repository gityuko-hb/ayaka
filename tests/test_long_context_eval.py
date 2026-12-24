"""Unit tests for the reproducible long-context evaluation & benchmark harness."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit


def _load_harness() -> Any:
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "e2e" / "long_context_eval.py"
    spec = importlib.util.spec_from_file_location("long_context_eval", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_audit_memory_and_checkpoint_sweep_reports() -> None:
    mod = _load_harness()
    audit = mod.run_audit_memory()
    assert audit["mode"] == "audit-memory"
    q36_1m = audit["kv_tables"]["Qwen3.6-35B-A3B"]["contexts"]["1000000"]
    assert 19.0 < q36_1m["auto"]["theoretical_gib"] < 19.2
    assert 4.0 < q36_1m["sealkv_k4v2"]["total_device_kv_gib"] < 4.2
    assert 2.8 < q36_1m["sealkv_k2v2"]["total_device_kv_gib"] < 3.0
    l4_1m = audit["unified_plans"]["Qwen3.6-35B-A3B"]["24GB"]["1000000"]
    assert l4_1m["feasible_count"] >= 1
    assert l4_1m["modes"]["long_context"] is not None

    sweep = mod.run_checkpoint_sweep()
    rows = sweep["results"]["Qwen3.6-35B-A3B"]["512MiB"]["1000000"]
    by_key = {(r["policy"], r["stride_blocks"]): r for r in rows}
    assert by_key[("adaptive", 64)]["evictions"] == 0
    assert by_key[("adaptive", 64)]["bytes_copied_gib"] < 0.52
    assert by_key[("fixed", 64)]["bytes_copied_gib"] > 50.0


def test_decode_rate_bootstrap_ci_and_quality_suite_builder() -> None:
    mod = _load_harness()
    assert mod.decode_rate_tps(129, 1.0, 3.0) == pytest.approx(64.0)
    assert mod.decode_rate_tps(1, 1.0, 2.0) == 0.0

    ci = mod.paired_ratio_bootstrap_ci(
        [75.0, 76.0, 74.0, 77.0, 75.5], [60.0, 61.0, 59.5, 60.5, 60.0]
    )
    assert ci["median_ratio"] > 1.2
    assert ci["ci95_low"] > 1.0
    assert ci["significant_win"] == 1.0

    cases = mod.build_quality_suite(4096, seeds=(11, 23))
    assert len(cases) == 6
    assert {c.task_kind for c in cases} == {
        "multi_needle",
        "conflicting_update",
        "cross_file_dependency",
    }
    for case in cases:
        assert case.expected_answer.isdigit()
