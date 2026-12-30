"""Unit tests for the autonomous end-to-end agentic task evaluation harness."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

pytestmark = pytest.mark.unit


def _load_module(name: str, rel_path: str) -> Any:
    path = Path(__file__).resolve().parents[1] / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _valid_voxel_html() -> str:
    return """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Voxel Pagoda Garden</title></head>
<body>
<canvas id="scene" width="800" height="600"></canvas>
<script>
const canvas = document.getElementById("scene");
const ctx = canvas.getContext("2d");
const GRID = 22;
let yaw = 0.65;
let pitch = 0.48;
let dragging = false;
let lastX = 0;
let lastY = 0;

function buildGardenVoxels() {
  const voxels = [];
  for (let x = 0; x < GRID; x++) {
    for (let z = 0; z < GRID; z++) {
      const inPond = x >= 4 && x <= 9 && z >= 5 && z <= 10;
      voxels.push({ x, y: 0, z, kind: inPond ? "water" : "grass" });
    }
  }
  // Two lily pads on the pond
  voxels.push({ x: 6, y: 1, z: 7, kind: "lily" });
  voxels.push({ x: 8, y: 1, z: 9, kind: "lily" });
  // Four trees (brown trunks + green canopy)
  const treeSpots = [[2, 3], [2, 18], [18, 3], [18, 17]];
  for (const [tx, tz] of treeSpots) {
    voxels.push({ x: tx, y: 1, z: tz, kind: "trunk" });
    voxels.push({ x: tx, y: 2, z: tz, kind: "canopy" });
  }
  // Three-tier pagoda with red roof and top spire
  for (let tier = 0; tier < 3; tier++) {
    voxels.push({ x: 14, y: 1 + tier * 2, z: 14, kind: "pagoda_wall" });
    voxels.push({ x: 14, y: 2 + tier * 2, z: 14, kind: "pagoda_roof" });
  }
  voxels.push({ x: 14, y: 7, z: 14, kind: "spire" });
  return voxels;
}

function render() {
  const voxels = buildGardenVoxels();
  voxels.sort((a, b) => (a.x + a.z - a.y) - (b.x + b.z - b.y));
  if (ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (const v of voxels) {
      const sx = (v.x - v.z) * Math.cos(yaw) * 12 + canvas.width / 2;
      const sy = (v.x + v.z) * Math.sin(pitch) * 6 - v.y * 12 + canvas.height / 2;
      ctx.fillRect(sx, sy, 10, 10);
    }
  }
}

canvas.addEventListener("mousedown", (e) => {
  dragging = true;
  lastX = e.clientX;
  lastY = e.clientY;
});
window.addEventListener("mousemove", (e) => {
  if (!dragging) return;
  yaw += (e.clientX - lastX) * 0.01;
  pitch = Math.max(0.2, Math.min(1.2, pitch + (e.clientY - lastY) * 0.01));
  lastX = e.clientX;
  lastY = e.clientY;
  render();
});
window.addEventListener("mouseup", () => { dragging = false; });
render();
</script>
</body>
</html>
"""


@contextlib.contextmanager
def _fake_openai_server(
    handler_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> Iterator[str]:
    """Run a local OpenAI-compatible ``/v1/chat/completions`` server for deterministic tests."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            reply = handler_fn(body)

            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                delta: dict[str, Any] = {}
                if reply.get("content"):
                    delta["content"] = reply["content"]
                if reply.get("tool_calls"):
                    delta["tool_calls"] = [
                        {"index": i, **tc} for i, tc in enumerate(reply["tool_calls"])
                    ]
                frame1 = {"choices": [{"index": 0, "delta": delta}]}
                frame2 = {"choices": [], "usage": reply.get("usage", {})}
                self.wfile.write(f"data: {json.dumps(frame1)}\n\n".encode())
                self.wfile.write(f"data: {json.dumps(frame2)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                payload = {
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": reply.get("content", ""),
                                **(
                                    {"tool_calls": reply["tool_calls"]}
                                    if reply.get("tool_calls")
                                    else {}
                                ),
                            },
                        }
                    ],
                    "usage": reply.get("usage", {}),
                }
                encoded = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def _tc(call_id: str, name: str, args: dict[str, Any] | str) -> dict[str, Any]:
    arg_str = args if isinstance(args, str) else json.dumps(args)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arg_str}}


def _solve_filings_text(text: str) -> dict[str, Any]:
    pat = re.compile(
        r"FILING quarter=(\S+) revenue_musd=([0-9.\-]+) "
        r"expenses_musd=([0-9.\-]+) reported_net_musd=([0-9.\-]+)"
    )
    details: dict[str, dict[str, float]] = {}
    for m in pat.finditer(text):
        q, rev_s, exp_s, rep_s = m.groups()
        exp_net = round(float(rev_s) - float(exp_s), 2)
        rep_net = round(float(rep_s), 2)
        delta = round(rep_net - exp_net, 2)
        if abs(delta) > 1e-4:
            details[q] = {
                "expected_net_musd": exp_net,
                "reported_net_musd": rep_net,
                "delta_musd": delta,
            }
    quarters = sorted(details)
    total_abs = round(sum(abs(details[q]["delta_musd"]) for q in quarters), 2)
    return {
        "anomaly_count": len(quarters),
        "anomalous_quarters": quarters,
        "total_abs_discrepancy_musd": total_abs,
        "details": details,
    }


def _make_scripted_agent(*, degraded: bool) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Deterministic scripted agent solving Groups A-D cleanly (or with planted regressions)."""

    def _reply(body: dict[str, Any]) -> dict[str, Any]:
        msgs: list[dict[str, Any]] = body["messages"]
        first_user = next(m["content"] for m in msgs if m["role"] == "user")
        last_msg = msgs[-1]
        n_assistant = sum(1 for m in msgs if m["role"] == "assistant")
        usage = {
            "prompt_tokens": 500 + n_assistant * 200,
            "prompt_tokens_details": {"cached_tokens": 400 + n_assistant * 150},
            "completion_tokens": 80,
        }

        # Group A: Interactive voxel pagoda garden
        if "voxel pagoda garden" in first_user:
            if n_assistant == 0:
                return {
                    "content": "<think>Write self-contained voxel pagoda.</think>",
                    "tool_calls": [
                        _tc(
                            "a1",
                            "write_file",
                            {"path": "index.html", "content": _valid_voxel_html()},
                        )
                    ],
                    "usage": usage,
                }
            return {"content": "Wrote and verified index.html.", "usage": usage}

        # Group B: Multi-file bugfix repo
        if "Three cross-file bugs" in first_user:
            if degraded and n_assistant == 0:
                # Degraded candidate emits an invalid JSON tool call first -> extra turn!
                return {
                    "content": "",
                    "tool_calls": [_tc("b_bad", "write_file", "{not valid json")],
                    "usage": usage,
                }
            step = n_assistant - (1 if degraded else 0)
            if step == 0:
                billing_body = (
                    "    return subtotal_cents - discount_cents\n"
                    if degraded
                    else (
                        "    taxable = max(0, subtotal_cents - discount_cents)\n"
                        "    tax = (taxable * tax_bps + 5_000) // 10_000\n"
                        "    return taxable + tax\n"
                    )
                )
                billing_src = (
                    "def compute_invoice_total(\n"
                    "    subtotal_cents: int, tax_bps: int, discount_cents: int = 0\n"
                    ") -> int:\n" + billing_body
                )
                return {
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "b1",
                            "write_file",
                            {
                                "path": "src/cache_keys.py",
                                "content": (
                                    "def normalize_cache_key("
                                    "endpoint: str, params: dict[str, str]) -> str:\n"
                                    "    ep = endpoint.strip()\n"
                                    "    items = sorted(\n"
                                    "        (k.strip().lower(), v.strip()) "
                                    "for k, v in params.items()\n"
                                    "    )\n"
                                    '    pairs = "&".join(f"{k}={v}" for k, v in items)\n'
                                    '    return f"{ep}?{pairs}"\n'
                                ),
                            },
                        ),
                        _tc(
                            "b2",
                            "write_file",
                            {
                                "path": "src/paginator.py",
                                "content": (
                                    "def paginate_items("
                                    "items: list[object], page: int, page_size: int"
                                    ") -> list[object]:\n"
                                    "    if page_size <= 0:\n"
                                    '        raise ValueError("page_size must be positive")\n'
                                    "    if page < 1:\n"
                                    "        return []\n"
                                    "    start = (page - 1) * page_size\n"
                                    "    return items[start : start + page_size]\n"
                                ),
                            },
                        ),
                        _tc(
                            "b3",
                            "write_file",
                            {"path": "src/billing.py", "content": billing_src},
                        ),
                    ],
                    "usage": usage,
                }
            if step == 1:
                return {
                    "content": "",
                    "tool_calls": [_tc("b4", "run_cmd", {"command": "pytest -q"})],
                    "usage": usage,
                }
            return {"content": "Fixed all bugs and verified tests.", "usage": usage}

        # Group C: Long-horizon stateful constraints
        if "5 mandatory rules" in first_user:
            if last_msg["role"] == "tool":
                return {"content": "Completed turn module.", "usage": usage}
            user_text = str(last_msg["content"])
            if "Final Task:" in user_text:
                if degraded:
                    # Forgets Rule 1 header & Rule 3 error prefix + leaves <think> unclosed!
                    code = (
                        "MODULE_SCHEMA_VERSION = 1\n\n"
                        "def ak_summarize(values: list[float]) -> dict[str, float]:\n"
                        "    if not values:\n"
                        '        raise ValueError("empty input")\n'
                        "    total = sum(values)\n"
                        '    return {"count": len(values), "sum": total, '
                        '"mean": total / len(values)}\n'
                    )
                    return {
                        "content": "<think>Forgetting header and leaving think open",
                        "tool_calls": [
                            _tc(
                                "cf", "write_file", {"path": "src/final_report.py", "content": code}
                            )
                        ],
                        "usage": usage,
                    }
                code = (
                    "# AYAKA-POLICY: STRICT-V1\n"
                    "MODULE_SCHEMA_VERSION = 1\n\n"
                    "def ak_summarize(values: list[float]) -> dict[str, float]:\n"
                    "    if not values:\n"
                    '        raise ValueError("[AK_ERR] values must not be empty")\n'
                    "    total = sum(values)\n"
                    '    return {"count": len(values), "sum": total, '
                    '"mean": total / len(values)}\n'
                )
                return {
                    "content": "",
                    "tool_calls": [
                        _tc("cf", "write_file", {"path": "src/final_report.py", "content": code})
                    ],
                    "usage": usage,
                }
            m_step = re.search(r"src/(step_\d+\.py)", user_text)
            rel_file = f"src/{m_step.group(1)}" if m_step else "src/step_01.py"
            fn_name = "ak_" + rel_file.split("/")[1].replace(".py", "")
            code = (
                "# AYAKA-POLICY: STRICT-V1\n"
                "MODULE_SCHEMA_VERSION = 1\n\n"
                f"def {fn_name}(x: int) -> int:\n"
                "    if x < 0:\n"
                '        raise ValueError("[AK_ERR] negative input")\n'
                "    return x + 1\n"
            )
            return {
                "content": "",
                "tool_calls": [
                    _tc(f"c_{n_assistant}", "write_file", {"path": rel_file, "content": code})
                ],
                "usage": usage,
            }

        # Group D: Long-document financial audit (supports both pure-KV and tool modes)
        if "audit_report.json" in first_user:
            if degraded:
                # Infinite identical tool-call loop -> caught by loop detector!
                return {
                    "content": "",
                    "tool_calls": [_tc(f"d_loop_{n_assistant}", "list_files", {"subdir": "."})],
                    "usage": usage,
                }
            if "CONSOLIDATED MULTI-YEAR FINANCIAL ARCHIVE" in first_user:
                if n_assistant == 0:
                    solved = _solve_filings_text(first_user)
                    return {
                        "content": "",
                        "tool_calls": [
                            _tc(
                                "d1",
                                "write_file",
                                {"path": "audit_report.json", "content": json.dumps(solved)},
                            )
                        ],
                        "usage": usage,
                    }
                return {"content": "Completed pure-KV audit.", "usage": usage}
            if n_assistant == 0:
                return {
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "d1",
                            "read_file",
                            {"path": "data/filings.txt", "start_line": 1, "end_line": 1000},
                        )
                    ],
                    "usage": usage,
                }
            if n_assistant == 1:
                solved = _solve_filings_text(str(last_msg["content"]))
                return {
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "d2",
                            "write_file",
                            {"path": "audit_report.json", "content": json.dumps(solved)},
                        )
                    ],
                    "usage": usage,
                }
            return {"content": "Completed financial audit.", "usage": usage}

        return {"content": "Done.", "usage": usage}

    return _reply


def test_sandbox_rejects_path_traversal_and_disallowed_commands(tmp_path: Path) -> None:
    mod = _load_module("agent_task_eval", "benchmarks/e2e/agent_task_eval.py")
    sb = mod.SandboxWorkspace(tmp_path, isolation_mode="trusted_local")

    assert "ERROR:" in sb.execute_tool("read_file", {"path": "../outside.txt"})
    assert "ERROR:" in sb.execute_tool("write_file", {"path": "/etc/passwd", "content": "x"})
    assert "not allowed" in sb.execute_tool("run_cmd", {"command": "rm -rf ."})

    ok, _args, err = mod.validate_tool_call("write_file", "{bad", ("write_file",))
    assert not ok
    assert "invalid JSON" in err

    ok2, _args2, err2 = mod.validate_tool_call(
        "run_cmd", '{"command":"python -V"}', ("write_file",)
    )
    assert not ok2
    assert "disallowed" in err2


def test_strict_isolation_fails_closed_and_trusted_local_strips_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_module("agent_task_eval", "benchmarks/e2e/agent_task_eval.py")
    monkeypatch.setenv("GH_TOKEN", "dummy_gh_token_value")
    monkeypatch.setenv("HF_TOKEN", "dummy_hf_token_value")
    monkeypatch.setenv("TEST_DUMMY_SECRET", "dummy_secret_value")

    # Strict mode must fail closed when no OS isolator is available.
    monkeypatch.setattr(mod, "_detect_os_isolator", lambda: None)
    strict_sb = mod.SandboxWorkspace(tmp_path / "strict")
    strict_out = strict_sb.execute_tool("run_cmd", {"command": "python -c 'print(1)'"})
    assert strict_out.startswith("ERROR:")
    assert "bubblewrap" in strict_out

    # trusted_local strips secrets from the subprocess environment.
    local_sb = mod.SandboxWorkspace(tmp_path / "local", isolation_mode="trusted_local")
    out = local_sb.execute_tool(
        "run_cmd",
        {
            "command": (
                'python -c "import os; print([k for k in '
                "('GH_TOKEN','HF_TOKEN','TEST_DUMMY_SECRET') if k in os.environ])\""
            )
        },
    )
    assert "EXIT 0" in out
    assert "[]" in out


def test_group_b_verifier_handles_timeout_and_malformed_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_module("agent_task_eval", "benchmarks/e2e/agent_task_eval.py")
    task_b = mod.build_task_suite(("multifile_bugfix_repo",), repo_files=4)[0]
    ws = tmp_path / "b_ws"
    state = task_b.setup_workspace(ws)
    state["_isolation_mode"] = "trusted_local"

    monkeypatch.setattr(
        mod,
        "_run_isolated_subprocess",
        lambda *_a, **_k: mod.IsolatedCmdResult(-1, "", "timed out", timed_out=True),
    )
    res_to = task_b.verify_workspace(ws, state)
    assert res_to.passed is False
    assert res_to.details.get("timed_out") is True

    monkeypatch.setattr(
        mod,
        "_run_isolated_subprocess",
        lambda *_a, **_k: mod.IsolatedCmdResult(0, "not-valid-json\n", ""),
    )
    res_bad = task_b.verify_workspace(ws, state)
    assert res_bad.passed is False
    assert "malformed verifier JSON" in str(res_bad.details.get("error", ""))


def test_run_agent_suite_isolates_task_failures_and_writes_incremental(tmp_path: Path) -> None:
    mod = _load_module("agent_task_eval", "benchmarks/e2e/agent_task_eval.py")

    def _boom_verify(_ws: Path, _state: dict[str, Any]) -> Any:
        raise TimeoutError("simulated verifier hang")

    bad_task = mod.AgentTaskSpec(
        task_id="T_timeout",
        group="multifile_bugfix_repo",
        user_turns=("Say ok.",),
        allowed_tools=(),
        max_agent_steps=2,
        setup_workspace=lambda _ws: {},
        verify_workspace=_boom_verify,
    )
    good_task = mod.AgentTaskSpec(
        task_id="T_ok",
        group="long_doc_financial_audit",
        user_turns=("Say ok.",),
        allowed_tools=(),
        max_agent_steps=2,
        setup_workspace=lambda _ws: {},
        verify_workspace=lambda _ws, _st: mod.VerifierResult(True, {"ok": True}),
    )
    out_path = tmp_path / "suite_incremental.json"
    with _fake_openai_server(_make_scripted_agent(degraded=False)) as url:
        rep = mod.run_agent_suite(
            [bad_task, good_task],
            base_url=url,
            model="fake",
            workspace_parent=tmp_path,
            isolation_mode="trusted_local",
            incremental_out=out_path,
        )
    assert out_path.is_file()
    assert rep["summary"]["tasks_requested"] == 2
    assert rep["summary"]["tasks_total"] == 2
    assert rep["summary"]["tasks_passed"] == 1
    assert rep["summary"]["tasks_errored"] == 1
    by_id = {t["task_id"]: t for t in rep["tasks"]}
    assert by_id["T_timeout"]["status"] == "timeout"
    assert by_id["T_timeout"]["passed"] is False
    assert by_id["T_ok"]["passed"] is True

    # compare_agent_runs rejects missing/unexpected/duplicate/errored tasks.
    cmp_missing = mod.compare_agent_runs(
        {
            "tasks": [
                {
                    "task_id": "a",
                    "group": "g",
                    "passed": True,
                    "total_wall_s": 1.0,
                    "total_steps": 1,
                    "total_completion_tokens": 10,
                },
                {
                    "task_id": "b",
                    "group": "g",
                    "passed": True,
                    "total_wall_s": 1.0,
                    "total_steps": 1,
                    "total_completion_tokens": 10,
                },
            ]
        },
        {
            "tasks": [
                {
                    "task_id": "a",
                    "group": "g",
                    "passed": True,
                    "total_wall_s": 1.0,
                    "total_steps": 1,
                    "total_completion_tokens": 10,
                }
            ]
        },
    )
    assert cmp_missing["integrity_ok"] is False
    assert cmp_missing["passed"] is False
    assert cmp_missing["missing_tasks"] == ["b"]


def test_full_4_group_autonomous_suite_and_paired_divergence_export(tmp_path: Path) -> None:
    mod = _load_module("agent_task_eval", "benchmarks/e2e/agent_task_eval.py")
    qkl = _load_module("quant_kl_compat", "benchmarks/e2e/quant_kl.py")

    tasks = mod.build_task_suite(repo_files=8, horizon_turns=4, filler_kb=1, doc_kb=6)

    with _fake_openai_server(_make_scripted_agent(degraded=False)) as url_r0:
        r0 = mod.run_agent_suite(
            tasks,
            base_url=url_r0,
            model="r0-bf16",
            stream=True,
            workspace_parent=tmp_path,
            isolation_mode="trusted_local",
        )

    assert r0["summary"]["tasks_total"] == 4
    assert r0["summary"]["tasks_passed"] == 4
    assert r0["summary"]["pass_rate"] == 1.0
    assert r0["summary"]["tool_valid_rate"] == 1.0
    assert r0["summary"]["unclosed_think_count"] == 0
    assert r0["summary"]["loop_abort_count"] == 0
    assert r0["summary"]["constraint_retention_mean"] == 1.0
    assert r0["summary"]["prefix_cache_hit_ratio"] > 0.5

    with _fake_openai_server(_make_scripted_agent(degraded=True)) as url_cand:
        cand = mod.run_agent_suite(
            tasks,
            base_url=url_cand,
            model="cand-sealkv",
            stream=False,
            workspace_parent=tmp_path,
            isolation_mode="trusted_local",
        )

    assert cand["summary"]["tasks_passed"] == 1  # only Group A passed
    assert cand["summary"]["tool_valid_rate"] < 1.0
    assert cand["summary"]["unclosed_think_count"] == 1
    assert cand["summary"]["loop_abort_count"] == 1
    assert cand["summary"]["constraint_retention_mean"] == pytest.approx(0.6)

    div_jsonl = tmp_path / "divergences.jsonl"
    cmp = mod.compare_agent_runs(r0, cand, export_divergence_prompts=div_jsonl)
    sc = cmp["scorecard"]
    assert sc["1_task_pass_rate"]["delta_pp"] == pytest.approx(-75.0)
    assert len(sc["1_task_pass_rate"]["regressed_tasks"]) == 3
    assert sc["3_turn_and_token_efficiency"]["turn_overhead_ratio"] > 1.0
    assert sc["4_tool_and_reasoning_hygiene"]["candidate_unclosed_think"] == 1
    assert sc["4_tool_and_reasoning_hygiene"]["candidate_loop_aborts"] == 1
    assert cmp["exported_regression_prompts"] == 3

    # Exported JSONL plugs directly into benchmarks/e2e/quant_kl.py --prompts-file!
    loaded_prompts = qkl._load_prompt_texts(div_jsonl)
    assert len(loaded_prompts) == 3
    assert any("Three cross-file bugs" in p for p in loaded_prompts)


def test_group_d_pure_kv_mode_disables_read_and_shell_tools(tmp_path: Path) -> None:
    mod = _load_module("agent_task_eval", "benchmarks/e2e/agent_task_eval.py")
    tasks = mod.build_task_suite(
        ("long_doc_financial_audit",),
        doc_kb=6,
        pure_kv=True,
    )
    assert tasks[0].allowed_tools == ("write_file",)
    with _fake_openai_server(_make_scripted_agent(degraded=False)) as url:
        rep = mod.run_agent_suite(
            tasks,
            base_url=url,
            model="r0-pure-kv",
            stream=True,
            workspace_parent=tmp_path,
            isolation_mode="trusted_local",
        )
    assert rep["summary"]["tasks_passed"] == 1
    assert rep["tasks"][0]["verifier_details"]["pure_kv"] is True
