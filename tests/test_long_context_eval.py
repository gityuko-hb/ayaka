"""Unit tests for the reproducible long-context evaluation & benchmark harness."""

from __future__ import annotations

import contextlib
import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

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


def test_quality_prompts_fill_the_target_whatever_a_token_costs() -> None:
    mod = _load_harness()

    def count(text: str) -> int:
        # Digits and punctuation cost a token each, words one: the filler of the kinds differs.
        return sum(1 if part.isalpha() else len(part) for part in text.split())

    cases = mod.fit_quality_suite(4000, count, seeds=(11,))
    assert [c.task_kind for c in cases] == [
        "multi_needle",
        "conflicting_update",
        "cross_file_dependency",
    ]
    for case in cases:
        assert 0.97 * 4000 <= count(case.prompt) <= 4000
        assert case.expected_answer in case.prompt or case.task_kind == "cross_file_dependency"


def test_compare_gives_each_engine_the_card_and_counts_reported_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_harness()
    log: list[tuple[str, str]] = []

    @contextlib.contextmanager
    def served(command: str, url: str, model: str, timeout_s: float) -> Iterator[None]:
        log.append(("start", command))
        yield
        log.append(("stop", command))

    def request(url: str, model: str, prompt: str, tokens: int, timeout_s: float) -> dict[str, Any]:
        log.append((url, prompt.partition("\n")[0]))
        return {"decode_tok_per_sec": 2.0 if url == "http://a" else 1.0, "ttft_ms": 1.0}

    monkeypatch.setattr(mod, "_served", served)
    monkeypatch.setattr(mod, "_http_stream_completion", request)
    args = mod._parse_args(
        [
            "--mode",
            "compare",
            "--model",
            "m",
            "--ayaka-url",
            "http://a",
            "--competitor-url",
            "http://c",
            "--ayaka-cmd",
            "run-a",
            "--competitor-cmd",
            "run-c",
        ]
    )
    report = mod.run_compare_eval(args)
    assert report["decode_speedup_ci95"]["median_ratio"] == 2.0
    order = [name for event, name in log if event == "start"]
    assert order[:4] == ["run-a", "run-c", "run-c", "run-a"]
    running = 0
    for event, _ in log:
        running += {"start": 1, "stop": -1}.get(event, 0)
        assert running <= 1
    assert len({p for u, p in log if u == "http://a" and p.startswith("# round")}) == 5


def test_compare_rejects_a_server_that_reports_no_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_harness()
    events = [b'data: {"choices": [{"text": "a"}]}\n', b"data: [DONE]\n"]
    monkeypatch.setattr(
        mod.urllib.request, "urlopen", lambda *_a, **_k: contextlib.nullcontext(iter(events))
    )
    with pytest.raises(ValueError, match="usage"):
        mod._http_stream_completion("http://x", "m", "p", 4, 1.0)


def test_extended_quality_suite_covers_all_7_probes_and_scoring() -> None:
    mod = _load_harness()

    def count(text: str) -> int:
        return sum(1 if part.isalpha() else len(part) for part in text.split())

    cases = mod.fit_quality_suite(4000, count, seeds=(11, 24), suite="extended")
    kinds = {c.task_kind for c in cases}
    assert kinds == {
        "multi_needle",
        "conflicting_update",
        "cross_file_dependency",
        "mrcr_ordered_copy",
        "nolima_semantic",
        "numeric_table_copy",
        "negation_state_tracking",
    }
    assert len(cases) == 14
    for case in cases:
        assert 0.97 * 4000 <= count(case.prompt) <= 4000
        hit, json_valid = mod._score_quality_case(case, case.expected_answer)
        assert hit is True
        if case.task_kind == "numeric_table_copy":
            assert json_valid is True
            bad_hit, bad_json = mod._score_quality_case(case, "{not valid json")
            assert bad_hit is False
            assert bad_json is False
        else:
            assert json_valid is None


def test_length_depth_matrix_mcnemar_and_quality_comparison_gates() -> None:
    mod = _load_harness()
    rows = [
        {
            "case_id": "a1",
            "task_kind": "multi_needle",
            "context_len": 8192,
            "depth_fraction": 0.10,
            "exact_match": True,
        },
        {
            "case_id": "a2",
            "task_kind": "numeric_table_copy",
            "context_len": 8192,
            "depth_fraction": 0.50,
            "exact_match": True,
            "json_valid": True,
        },
        {
            "case_id": "b1",
            "task_kind": "multi_needle",
            "context_len": 131072,
            "depth_fraction": 0.10,
            "exact_match": True,
        },
        {
            "case_id": "b2",
            "task_kind": "numeric_table_copy",
            "context_len": 131072,
            "depth_fraction": 0.90,
            "exact_match": True,
            "json_valid": True,
        },
        {
            "case_id": "c1",
            "task_kind": "multi_needle",
            "context_len": 1048576,
            "depth_fraction": 0.50,
            "exact_match": False,
        },
        {
            "case_id": "c2",
            "task_kind": "numeric_table_copy",
            "context_len": 1048576,
            "depth_fraction": 0.90,
            "exact_match": False,
            "json_valid": False,
        },
    ]
    mat = mod.summarize_length_depth_matrix(rows)
    assert mat["effective_context_len"] == 131072
    assert mat["by_context_len"]["8192"]["accuracy"] == 1.0
    assert mat["by_context_len"]["1048576"]["accuracy"] == 0.0
    assert "00-20%" in mat["by_depth_bin"]

    # McNemar exact test & quality comparison gate catch exact-copy + JSON schema regressions
    mc_same = mod.mcnemar_exact_p([True, True, False, True], [True, True, False, True])
    assert mc_same["p_value"] == 1.0
    assert mc_same["delta_pp"] == 0.0

    base_rep = {"context_len": 131072, "cases": rows[:4]}
    cand_bad_rows = [dict(r) for r in rows[:4]]
    cand_bad_rows[3]["exact_match"] = False
    cand_bad_rows[3]["json_valid"] = False
    cand_rep = {"context_len": 131072, "cases": cand_bad_rows}
    cmp = mod.compare_quality_reports(
        base_rep, cand_rep, max_drop_pp=1.0, exact_copy_max_drop_pp=0.5
    )
    assert cmp["passed"] is False
    assert "numeric_table_copy" in cmp["exact_copy_gate_failures"]
    assert cmp["json_schema_breaks"] == 1


def test_quant_kl_long_range_critical_token_metrics() -> None:
    torch = pytest.importorskip("torch")
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "e2e" / "quant_kl.py"
    spec = importlib.util.spec_from_file_location("quant_kl_mod", path)
    assert spec is not None
    assert spec.loader is not None
    qkl = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = qkl
    spec.loader.exec_module(qkl)

    # 10 queries over 100 keys: 9 local tokens attend locally, 1 critical token attends to key 0.
    attn = torch.zeros((2, 10, 100), dtype=torch.float32)
    for qi in range(10):
        pos = 90 + qi
        if qi == 9:
            attn[:, qi, 0] = 0.85
            attn[:, qi, pos] = 0.15
        else:
            attn[:, qi, pos] = 1.0
    mask = qkl.select_long_range_critical_mask(attn, local_window=16, mass_threshold=0.5)
    assert mask.tolist() == [False] * 9 + [True]

    # Easy local tokens have zero KL; the single remote needle token flips top-1 and has high KL!
    ref_logits = torch.zeros((10, 8), dtype=torch.float32)
    ref_logits[:, 0] = 6.0
    ref_logits[:, 1] = 2.0
    cand_logits = ref_logits.clone()
    cand_logits[9, 0] = 1.0
    cand_logits[9, 1] = 6.0  # margin flip on the long-range critical token!

    ref_lp = torch.log_softmax(ref_logits, dim=-1)
    cand_lp = torch.log_softmax(cand_logits, dim=-1)
    metrics = qkl.compute_long_range_kl_metrics(ref_lp, cand_lp, long_range_mask=mask)

    assert metrics["top1_agreement"] == pytest.approx(0.9)
    assert metrics["margin_flip_rate"] == pytest.approx(0.1)
    crit = metrics["critical_long_range"]
    assert crit["count"] == 1.0
    assert crit["top1_agreement"] == 0.0
    assert crit["margin_flip_rate"] == 1.0
    assert crit["mean_kl_nats"] > metrics["mean_kl_nats"] * 5.0


def test_compare_quality_reports_rejects_incomplete_or_mismatched_reports() -> None:
    mod = _load_harness()
    cases = [
        {
            "case_id": str(i),
            "task_kind": "negation_state_tracking",
            "exact_match": True,
            "context_len": 4096,
        }
        for i in range(5)
    ]
    cmp_missing = mod.compare_quality_reports({"cases": cases}, {"cases": cases[:1]})
    assert cmp_missing["integrity_ok"] is False
    assert cmp_missing["passed"] is False
    assert len(cmp_missing["missing_cases"]) == 4

    cmp_unexpected = mod.compare_quality_reports({"cases": cases[:2]}, {"cases": cases[:3]})
    assert cmp_unexpected["integrity_ok"] is False
    assert cmp_unexpected["passed"] is False
    assert len(cmp_unexpected["unexpected_cases"]) == 1

    cmp_dup = mod.compare_quality_reports(
        {"cases": cases[:2]}, {"cases": [cases[0], cases[0], cases[1]]}
    )
    assert cmp_dup["integrity_ok"] is False
    assert cmp_dup["passed"] is False
    assert len(cmp_dup["duplicate_candidate_cases"]) == 1

    mismatch_cand = [dict(c) for c in cases[:2]]
    mismatch_cand[0]["task_kind"] = "multi_needle"
    cmp_meta = mod.compare_quality_reports({"cases": cases[:2]}, {"cases": mismatch_cand})
    assert cmp_meta["integrity_ok"] is False
    assert cmp_meta["passed"] is False
    assert cmp_meta["metadata_mismatches"]

    failed_cand = [dict(c) for c in cases[:2]]
    failed_cand[1]["status"] = "timeout"
    cmp_fail = mod.compare_quality_reports({"cases": cases[:2]}, {"cases": failed_cand})
    assert cmp_fail["integrity_ok"] is False
    assert cmp_fail["passed"] is False
    assert len(cmp_fail["candidate_failed_cases"]) == 1


def test_score_quality_case_is_strict_and_separates_relaxed() -> None:
    mod = _load_harness()
    c_neg = mod.QualityCase("17", "negation_state_tracking", 17, 0.5, "", "DISABLED:0")
    matched, valid = mod._score_quality_case(c_neg, "DISABLED:0 was wrong. Final answer ENABLED:12")
    assert matched is False
    assert valid is None
    assert (
        mod.score_quality_case_relaxed(c_neg, "DISABLED:0 was wrong. Final answer ENABLED:12")
        is True
    )

    # Completed <think>...</think> reasoning block is stripped cleanly.
    assert mod._score_quality_case(c_neg, "<think>checking policy</think>\nDISABLED:0") == (
        True,
        None,
    )

    c_json = mod.QualityCase("18", "numeric_table_copy", 18, 0.5, "", '{"x":1}')
    assert mod._score_quality_case(c_json, '{"x":1} trailing junk') == (False, False)
    assert mod._score_quality_case(c_json, '{"x":true}') == (False, True)
    assert mod._score_quality_case(c_json, '```json\n{"x":1}\n```') == (True, True)
    assert mod._score_quality_case(c_json, '{"x":1}') == (True, True)
