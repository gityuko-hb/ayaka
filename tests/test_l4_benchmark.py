"""Exercise the L4 job matrix and reports without GitHub, CUDA or model weights."""

from __future__ import annotations

import csv
import json
import runpy
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit
bench = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks/e2e/bench_l4_prs.py"))


def test_matrix_and_ssd_pairing() -> None:
    tasks = bench["plan"]()
    names = [bench["key"](t) for t in tasks]
    assert len(tasks) == len(set(names)) == 124
    for ref in ["main", *"ABCDEFGH"]:
        for model in ("dense", "moe"):
            assert {
                t["codec"]
                for t in tasks
                if t["ref"] == ref and t["mode"] == "infer" and t["model"] == model
            } == {"auto", "fp8", "sealkv_k4v4", "sealkv_k4v2", "sealkv_k2v2"}
    assert names.count("A-dispatch") == names.count("main-dispatch") == 1
    assert sum(t["mode"] == "tests" for t in tasks) == 8
    for i, task in enumerate(tasks):
        if task["mode"] == "restart":
            assert tasks[i - 1] == {**task, "mode": "cold"}


def sample(speed: int, ids: list[int]) -> dict[str, Any]:
    return {
        "status": "OK",
        "peak_mib": 12,
        "prompts": [[1, 2, 3]],
        "rows": [
            {
                "ttft_ms": 2.0,
                "decode_tps": speed,
                "e2e_ms": 4,
                "ids": ids,
                "cached": 0,
                "replays": 0,
            }
            for _ in range(2)
        ],
    }


def test_deltas_use_same_model_and_codec() -> None:
    case = {"mode": "infer", "ref": "H", "model": "moe", "codec": "fp8"}
    data = {
        "H-infer-moe-fp8": sample(9, [2, 3]),
        "main-infer-moe-auto": sample(50, [3, 4]),
        "H-infer-moe-auto": sample(10, [2, 3]),
    }
    summarize = bench["summarize"]
    assert summarize(case, data)["status"] == "NO_BASE"
    data["main-infer-moe-fp8"] = sample(6, [2, 4])
    result = summarize(case, data)
    assert result["status"] == "DIFF"
    assert result["main_decode_pct"] == 50
    assert result["main_id_diff"] == 2
    assert result["auto_id_diff"] == 0
    assert result["main_id_total"] == 4


def test_restart_needs_reuse_and_matching_tokens() -> None:
    task = {"ref": "H", "mode": "restart", "model": "dense", "codec": "auto"}
    restart = sample(2, [1, 2])
    restart["store"] = {"hits": 4, "writes": 0}
    data = {"H-cold-dense-auto": sample(2, [1, 2]), "H-restart-dense-auto": restart}
    summarize = bench["summarize"]
    assert summarize(task, data)["status"] == "NO_REUSE"
    restart["rows"][0]["cached"] = 128
    assert summarize(task, data)["status"] == "NO_REUSE"
    restart["rows"][0]["cached"] = 512
    assert summarize(task, data)["status"] == "OK"
    restart["rows"][0]["ids"] = [2, 3]
    assert summarize(task, data)["status"] == "MISMATCH"


def test_partial_report_retains_errors(tmp_path: Path) -> None:
    meta = {"started": "test", "env": {}, "settings": {}, "models": {}, "shas": {"main": "example"}}
    results = {"A-tests": {"status": "ERROR"}, "main-infer-dense-auto": sample(2, [2, 4])}
    assert bench["report"](tmp_path, meta, results) == 1
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf8"))
    assert "A-tests" in summary["attention"]
    assert "main-infer-dense-auto" not in summary["attention"]
    assert "PENDING" in (tmp_path / "report.md").read_text(encoding="utf8")
    with (tmp_path / "summary.csv").open(encoding="utf8") as f:
        assert len(list(csv.DictReader(f))) == 124


def test_run_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse
    import hashlib

    root = tmp_path / "run"
    globals_ = bench["run"].__globals__
    meta = {
        "started": "test",
        "env": {},
        "settings": {"allow_other_gpu": False},
        "models": {m: {"path": m, "source": "local", "sha256": "mock"} for m in ("dense", "moe")},
        "shas": {},
        "script_sha256": hashlib.sha256(bench["SCRIPT"].read_bytes()).hexdigest(),
    }

    def setup(path: Path, args: argparse.Namespace) -> dict[str, Any]:
        bench["save"](path / "manifest.json", meta)
        return meta

    calls: list[str] = []

    def invoke(job: dict[str, Any], *args: Any) -> dict[str, Any]:
        mode = job["mode"]
        if mode == "prepare":
            return meta.copy()
        name = bench["key"](job)
        calls.append(name)
        if name == "A-infer-moe-auto" and calls.count(name) == 1:
            raise RuntimeError("exercise failed worker")
        if mode == "dispatch":
            return {"env": {}, "pairs": [{"mixed_ms": 2, "warm_ms": 1, "mismatch": False}]}
        data = sample(10, [1, 2])
        data["env"] = {}
        if mode in ("cold", "restart"):
            assert job["length"] == 513
            data["rows"] = data["rows"][:1]
            data["store"] = {"writes": 1, "hits": int(mode == "restart")}
            if mode == "restart":
                data["rows"][0]["cached"] = 512
        return data

    monkeypatch.setitem(globals_, "setup", setup)
    monkeypatch.setitem(globals_, "run_tests", lambda *args: {"counts": {"tests": 1, "skipped": 0}})
    monkeypatch.setitem(globals_, "invoke", invoke)
    args = argparse.Namespace(out=root, plan=False, resume=False, timeout=60)
    assert bench["run"](args) == 1
    assert len(calls) == 116
    args.resume = True
    assert bench["run"](args) == 0
    assert len(calls) == 117
    assert calls[-1] == "A-infer-moe-auto"
    assert json.loads((root / "summary.json").read_text(encoding="utf8"))["attention"] == []
