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
